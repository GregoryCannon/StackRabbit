#ifndef DEBUG_PRECOMPUTE_HPP
#define DEBUG_PRECOMPUTE_HPP

#include <chrono>
#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>

// Expects main.cpp and debug_ground_truth.hpp to be included before this file.

namespace debug_pre {

struct ParsedPrecomputePipe {
  GameState gameState{};
  const Piece *curPiece = nullptr;
  std::string inputFrameTimeline;
  int expectimaxDepth = 0;
  int stageBreadths[MAX_EXPECTIMAX_DEPTH] = {};
  int numStageBreadths = 0;
  bool hasTimeBudget = false;
  int timeBudgetMs = 0;
  AggressionLevel aggressionLevel = SAFE;
  int dasCharge = -1;
  int reactionTime = 0;
};

// Strictly parses a 12-field precompute engine pipe string ('|'-delimited).
inline bool parsePrecomputeDebugPipe(const std::string &pipeStr, ParsedPrecomputePipe &out,
                                     std::string &errorOut) {
  if (pipeStr.size() < 201 || pipeStr[200] != '|') {
    errorOut = "Error: invalid board string (expected 200 characters of 0/1).";
    return false;
  }
  for (int i = 0; i < 200; i++) {
    if (pipeStr[i] != '0' && pipeStr[i] != '1') {
      errorOut = "Error: invalid board string (expected 200 characters of 0/1).";
      return false;
    }
  }

  std::vector<std::string> fields;
  size_t pos = 201;
  while (pos < pipeStr.size()) {
    size_t bar = pipeStr.find('|', pos);
    if (bar == std::string::npos) {
      fields.push_back(pipeStr.substr(pos));
      break;
    }
    fields.push_back(pipeStr.substr(pos, bar - pos));
    pos = bar + 1;
  }

  // Skip optional second board if present.
  size_t off = 0;
  if (!fields.empty() && fields[0].size() == 200) {
    bool allBits = true;
    for (char c : fields[0]) {
      if (c != '0' && c != '1') {
        allBits = false;
        break;
      }
    }
    if (allBits) {
      off = 1;
    }
  }

  if (fields.size() - off < 11) {
    errorOut = "Error: incomplete precompute pipe string (expected 11 fields after board).";
    return false;
  }

  const std::string &levelStr = fields[off + 0];
  const std::string &linesStr = fields[off + 1];
  const std::string &curPieceStr = fields[off + 2];
  const std::string &timelineStr = fields[off + 4];
  const std::string &depthStr = fields[off + 5];
  const std::string &breadthsStr = fields[off + 6];
  const std::string &timeBudgetStr = fields[off + 7];
  const std::string &aggroStr = fields[off + 8];
  const std::string &dasStr = fields[off + 9];
  const std::string &rtStr = fields[off + 10];

  int level = 0;
  if (!parseStrictInt(levelStr, level) || level < 18) {
    errorOut = "Error: invalid or unsupported level: " + levelStr;
    return false;
  }
  int lines = 0;
  if (!parseStrictInt(linesStr, lines) || lines < 0) {
    errorOut = "Error: invalid lines value: " + linesStr;
    return false;
  }
  int curIdx = 0;
  if (!parseStrictInt(curPieceStr, curIdx)) {
    errorOut = "Error: invalid currentPiece value: " + curPieceStr;
    return false;
  }
  if (curIdx < 0 || curIdx > 6) {
    errorOut = "Error: unknown current piece: " + curPieceStr;
    return false;
  }
  if (timelineStr.empty()
      || timelineStr.find_first_not_of("X.") != std::string::npos
      || timelineStr.find('X') == std::string::npos) {
    errorOut = "Error: invalid inputFrameTimeline: " + timelineStr;
    return false;
  }
  int expectimaxDepth = 0;
  if (!parseStrictInt(depthStr, expectimaxDepth)) {
    errorOut = "Error: invalid expectimaxDepth value (expected an integer 0-"
               + std::to_string(MAX_EXPECTIMAX_DEPTH)
               + "): "
               + depthStr;
    return false;
  }
  if (expectimaxDepth < 0 || expectimaxDepth > MAX_EXPECTIMAX_DEPTH) {
    errorOut = "Error: invalid expectimaxDepth (expected 0-"
               + std::to_string(MAX_EXPECTIMAX_DEPTH)
               + "): "
               + depthStr;
    return false;
  }
  int stageBreadths[MAX_EXPECTIMAX_DEPTH] = {};
  int numStageBreadths = 0;
  if (!parseStageBreadthsField(breadthsStr, expectimaxDepth, stageBreadths, numStageBreadths,
                               errorOut)) {
    return false;
  }
  bool hasTimeBudget = false;
  int timeBudgetMs = 0;
  if (!parseTimeBudgetField(timeBudgetStr, expectimaxDepth, hasTimeBudget, timeBudgetMs,
                            errorOut)) {
    return false;
  }
  AggressionLevel aggro = SAFE;
  if (aggroStr == "safe") {
    aggro = SAFE;
  } else if (aggroStr == "aggro") {
    aggro = AGGRO;
  } else if (aggroStr == "hyper") {
    aggro = HYPER;
  } else {
    errorOut = "Error: invalid aggressionLevel (expected safe, aggro, or hyper): " + aggroStr;
    return false;
  }
  int dasCharge = -1;
  if (!parseStrictInt(dasStr, dasCharge)) {
    errorOut = "Error: invalid dasCharge value: " + dasStr;
    return false;
  }
  if (dasCharge < -1 || dasCharge > 16) {
    errorOut = "Error: illegal DAS charge (expected -1 or 0-16): " + dasStr;
    return false;
  }
  int reactionTime = 0;
  if (!parseStrictInt(rtStr, reactionTime)) {
    errorOut = "Error: invalid reactionTime value: " + rtStr;
    return false;
  }
  if (reactionTime < 0 || reactionTime > 60) {
    errorOut = "Error: invalid reactionTime (expected 0-60): " + rtStr;
    return false;
  }

  out.gameState = {};
  out.gameState.level = level;
  out.gameState.lines = lines;
  encodeBoard(pipeStr.c_str(), out.gameState.board);
  getSurfaceArray(out.gameState.board, out.gameState.surfaceArray);
  auto holes = updateSurfaceAndHoles(out.gameState.surfaceArray, out.gameState.board, 9, false);
  out.gameState.numTrueHoles = holes.first;
  out.gameState.numPartialHoles = holes.second;
  out.curPiece = &PIECE_LIST[curIdx];
  out.inputFrameTimeline = timelineStr;
  out.expectimaxDepth = expectimaxDepth;
  out.numStageBreadths = numStageBreadths;
  for (int i = 0; i < MAX_EXPECTIMAX_DEPTH; ++i) {
    out.stageBreadths[i] = stageBreadths[i];
  }
  out.hasTimeBudget = hasTimeBudget;
  out.timeBudgetMs = timeBudgetMs;
  out.aggressionLevel = aggro;
  out.dasCharge = dasCharge;
  out.reactionTime = reactionTime;
  return true;
}

// Runs preparePrecomputeState + collapseAndFormatPrecompute + analyzePrecomputeCollapse
// and serializes the full phantom collapse breakdown as JSON.
inline std::string runDebugPrecompute(const std::string &enginePipe,
                                      const EngineTimingContext *timing = nullptr) {
  const auto started = std::chrono::steady_clock::now();

  ParsedPrecomputePipe req;
  std::string parseError;
  if (!parsePrecomputeDebugPipe(enginePipe, req, parseError)) {
    return parseError;
  }

  const bool useDas = req.dasCharge >= 0;
  std::string eqTimelineStorage;
  char const *contextTimeline = req.inputFrameTimeline.c_str();
  if (useDas) {
    eqTimelineStorage = getDasEquivalentInputTimeline(req.inputFrameTimeline.c_str());
    contextTimeline = eqTimelineStorage.c_str();
  }
  const PieceRangeContext contexts[4] = {
      getPieceRangeContext(contextTimeline, 1, /* gravityDoubled= */ true),
      getPieceRangeContext(contextTimeline, 1, /* gravityDoubled= */ false),
      getPieceRangeContext(contextTimeline, 2, /* gravityDoubled= */ false),
      getPieceRangeContext(contextTimeline, 3, /* gravityDoubled= */ false),
  };
  const EvalContext evalContext = getEvalContext(req.gameState, contexts,
                                                 /* useTestWeights= */ false, req.aggressionLevel);
  auto holes2 = updateSurfaceAndHoles(req.gameState.surfaceArray, req.gameState.board,
                                      evalContext.countWellHoles ? -1 : evalContext.wellColumn,
                                      evalContext.aiMode == DIG);
  req.gameState.numTrueHoles = holes2.first;
  req.gameState.numPartialHoles = holes2.second;

  const bool leafMode = useLeafValueMode(&evalContext);
  const LineoutPlayoutParams lo = lineoutParamsForSearch(req.expectimaxDepth, req.stageBreadths,
                                                         req.numStageBreadths, req.hasTimeBudget);
  const int searchDepthArg = leafMode ? req.expectimaxDepth : lo.playoutLength;
  const int legacyPlayoutCount = leafMode ? 0 : lo.playoutCount;
  const int legacyBreadth =
      leafMode ? (req.numStageBreadths > 0 ? req.stageBreadths[0] : 12) : lo.pruningBreadth;

  SearchBudget effectiveBudget{};
  if (req.hasTimeBudget) {
    const auto anchor =
        (timing != nullptr && timing->hasRequestReceived) ? timing->requestReceived : started;
    const double calRate = timing != nullptr ? timing->calibratedMovesPerMs7T : 0.0;
    effectiveBudget = SearchBudget::fromDeadline(
        req.timeBudgetMs, anchor + std::chrono::milliseconds(req.timeBudgetMs), calRate);
  } else if (leafMode) {
    effectiveBudget = SearchBudget::fromFixedDepth(req.stageBreadths, req.numStageBreadths);
  } else {
    effectiveBudget = SearchBudget::fromPlayoutCount(legacyBreadth, legacyPlayoutCount);
  }
  effectiveBudget.setStageBreadths(req.stageBreadths, req.numStageBreadths);
  if (timing != nullptr) {
    effectiveBudget.cancelFlag = timing->cancelFlag;
    effectiveBudget.observedMovesPerMsOut = timing->observedMovesPerMsOut;
  }

  const PrecomputeState preState = preparePrecomputeState(
      req.gameState, req.curPiece, req.inputFrameTimeline.c_str(), req.dasCharge, req.reactionTime,
      legacyBreadth, legacyPlayoutCount, searchDepthArg, &evalContext, contexts, &effectiveBudget);
  const std::string responseStr =
      collapseAndFormatPrecompute(preState, req.gameState.board, req.curPiece, req.gameState.level,
                                  req.gameState.lines, SHOULD_PUSHDOWN);
  const std::vector<PrecomputePhantomBreakdown> phantoms =
      analyzePrecomputeCollapse(preState, req.curPiece);

  const double elapsedMs =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();

  static const char *PIECE_NAMES[7] = {"I", "O", "L", "J", "T", "S", "Z"};
  std::ostringstream out;
  out << "{";
  out << "\"aiMode\":\"" << debug_gt::aiModeName(evalContext.aiMode) << "\",";
  out << "\"useDas\":" << (preState.useDAS ? "true" : "false") << ",";
  out << "\"usedNoNextBoxPath\":" << (preState.usedNoNextBoxPath ? "true" : "false") << ",";
  out << "\"reactionTime\":" << preState.reactionTime << ",";
  out << "\"elapsedMs\":" << debug_gt::fmtDouble(elapsedMs, 1) << ",";
  out << "\"response\":\"" << debug_gt::jsonEscape(responseStr) << "\",";
  out << "\"totalPhantoms\":" << phantoms.size() << ",";

  out << "\"phantoms\":[";
  for (size_t i = 0; i < phantoms.size(); i++) {
    if (i > 0) {
      out << ",";
    }
    const PrecomputePhantomBreakdown &ph = phantoms[i];
    out
        << "{\"phantomIndex\":"
        << ph.phantomIndex
        << ",\"isWinner\":"
        << (ph.isWinner ? "true" : "false")
        << ",\"hasInitialPlacement\":"
        << (ph.hasInitialPlacement ? "true" : "false")
        << ",\"defaultKey\":\""
        << debug_gt::jsonEscape(ph.defaultKey)
        << "\""
        << ",\"rot\":"
        << ph.rot
        << ",\"x\":"
        << ph.x
        << ",\"y\":"
        << ph.y
        << ",\"relRot\":"
        << ph.relRot
        << ",\"relX\":"
        << ph.relX
        << ",\"relY\":"
        << ph.relY
        << ",\"dasChargeAfter\":"
        << ph.dasChargeAfter
        << ",\"linesCleared\":"
        << ph.linesCleared
        << ",\"inputPrefix\":\""
        << debug_gt::jsonEscape(ph.inputPrefix)
        << "\""
        << ",\"numAdjustments\":"
        << ph.numAdjustments
        << ",\"adjustmentKeys\":[";
    for (size_t j = 0; j < ph.adjustmentKeys.size(); j++) {
      if (j > 0) {
        out << ",";
      }
      out << "\"" << debug_gt::jsonEscape(ph.adjustmentKeys[j]) << "\"";
    }
    const int dec = preState.useTeqUnits ? 4 : 2;
    out
        << "],\"weightedAvg\":"
        << debug_gt::fmtDouble(ph.weightedAvg, dec)
        << ",\"noAdjWeightedAvg\":"
        << (ph.hasNoAdjAvg ? debug_gt::fmtDouble(ph.noAdjWeightedAvg, dec) : "null")
        << ",\"byPiece\":{";
    for (int p = 0; p < 7; p++) {
      if (p > 0) {
        out << ",";
      }
      out << "\"" << PIECE_NAMES[p] << "\":";
      const PrecomputePieceBreakdown &pb = ph.byPiece[p];
      if (!pb.valid) {
        out << "null";
      } else {
        out
            << "{\"key\":\""
            << debug_gt::jsonEscape(pb.key)
            << "\""
            << ",\"isContinue\":"
            << (pb.isContinue ? "true" : "false")
            << ",\"rot\":"
            << pb.rot
            << ",\"x\":"
            << pb.x
            << ",\"y\":"
            << pb.y
            << ",\"relRot\":"
            << pb.relRot
            << ",\"relX\":"
            << pb.relX
            << ",\"relY\":"
            << pb.relY
            << ",\"rawLockValue\":"
            << debug_gt::fmtDouble(pb.rawLockValue, dec)
            << ",\"dasPenalty\":"
            << debug_gt::fmtDouble(pb.dasPenalty, dec)
            << ",\"dasBucket\":\""
            << pb.dasBucket
            << "\""
            << ",\"inputCost\":"
            << debug_gt::fmtDouble(pb.inputCost, dec)
            << ",\"totalValue\":"
            << debug_gt::fmtDouble(pb.totalValue, dec)
            << ",\"dasChargeAfter\":"
            << pb.dasChargeAfter
            << ",\"linesCleared\":"
            << pb.linesCleared
            << "}";
      }
    }
    out << "}}";
  }
  out << "]}";
  return out.str();
}

} // namespace debug_pre

#endif
