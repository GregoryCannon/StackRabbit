/**
 * FOR MORE CONTEXT, SEE src/wasm/README.md
 */

#include "main.cpp"
#include "types.hpp"

#undef NONE
#include <emscripten/bind.h>

std::string wasmGetLockValueLookup(std::string inputStr) {
  const char *cInputStr = inputStr.c_str();
  return mainProcess(cInputStr, GET_LOCK_VALUE_LOOKUP);
}

std::string wasmGetMove(std::string inputStr) {
  const char *cInputStr = inputStr.c_str();
  return mainProcess(cInputStr, GET_MOVE);
}

std::string wasmGetTopMoves(std::string inputStr) {
  const char *cInputStr = inputStr.c_str();
  return mainProcess(cInputStr, GET_TOP_MOVES);
}

std::string wasmGetTopMovesHybrid(std::string inputStr) {
  const char *cInputStr = inputStr.c_str();
  return mainProcess(cInputStr, GET_TOP_MOVES_HYBRID);
}

std::string wasmRateMove(std::string inputStr) {
  const char *cInputStr = inputStr.c_str();
  return mainProcess(cInputStr, RATE_MOVE);
}

static double wasmCalibratedMovesPerMs = 0.0;

std::string wasmPrecomputeJson(std::string inputStr) {
  const char *cInputStr = inputStr.c_str();
  double observedMovesPerMs = 0.0;
  EngineTimingContext timing{};
  timing.calibratedMovesPerMs7T = wasmCalibratedMovesPerMs;
  timing.calibratedMovesPerMs1T = wasmCalibratedMovesPerMs;
  timing.observedMovesPerMsOut = &observedMovesPerMs;
  std::string result = mainProcess(cInputStr, PRECOMPUTE_JSON, &timing);
  if (observedMovesPerMs > 0.0) {
    wasmCalibratedMovesPerMs = wasmCalibratedMovesPerMs > 0.0
                                   ? (0.5 * wasmCalibratedMovesPerMs + 0.5 * observedMovesPerMs)
                                   : observedMovesPerMs;
  }
  return result;
}

std::string wasmBfsMoveSearch(std::string boardStr, int level, int pieceIndex, int dpadCooldown,
                              int rotCooldown, bool returnInputSequences) {
  return bfsMoveSearchJson(boardStr, level, pieceIndex, dpadCooldown, rotCooldown,
                           returnInputSequences);
}

EMSCRIPTEN_BINDINGS(my_module) {
  emscripten::function("getLockValueLookup", &wasmGetLockValueLookup);
  emscripten::function("getMove", &wasmGetMove);
  emscripten::function("getTopMoves", &wasmGetTopMoves);
  emscripten::function("getTopMovesHybrid", &wasmGetTopMovesHybrid);
  emscripten::function("rateMove", &wasmRateMove);
  emscripten::function("precomputeJson", &wasmPrecomputeJson);
  emscripten::function("bfsMoveSearch", &wasmBfsMoveSearch);
}
