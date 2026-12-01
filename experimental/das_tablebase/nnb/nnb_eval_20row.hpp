#ifndef DAS_TABLEBASE_NNB_EVAL_20ROW_HPP
#define DAS_TABLEBASE_NNB_EVAL_20ROW_HPP

// Read-only 1-ply eval.cpp adapter for 10 Hz Level 19/18 No-Next-Box seeding and baseline
// benchmarking. Includes ../eval_adapter.hpp strictly read-only.

#include "../eval_adapter.hpp"

#include <string_view>
#include <vector>

namespace das::nnb {

inline bool parseAggroLevel(std::string_view s, AggressionLevel &out) noexcept {
  if (s == "safe") {
    out = SAFE;
    return true;
  }
  if (s == "aggro") {
    out = AGGRO;
    return true;
  }
  if (s == "hyper") {
    out = HYPER;
    return true;
  }
  return false;
}

inline const char *aggroLevelName(AggressionLevel aggro) noexcept {
  switch (aggro) {
  case SAFE:
    return "safe";
  case HYPER:
    return "hyper";
  case AGGRO:
  default:
    return "aggro";
  }
}

struct Eval1PlyResult {
  bool hasMove = false;
  LockPlacement bestMove{};
  int linesCleared = 0;
  GameState afterState{};
};

// Fast 1-ply eval.cpp move selector (10 Hz pure DAS, no next-box lookahead).
// Note: fastEval() already includes getLineClearFactor() for the placement.
inline Eval1PlyResult
chooseEval1PlyMove10Hz(const GameState &state, int curPieceIdx, const BackendContexts &bc,
                       AggressionLevel aggro, bool stationaryLevel,
                       std::vector<LockPlacement> &movesBuf,
                       std::vector<std::pair<float, LockPlacement>> *scoredOut = nullptr) {
  Eval1PlyResult res{};
  if (scoredOut != nullptr) {
    scoredOut->clear();
  }
  const EvalContext ctx = getEvalContext(state, bc.lookup, false, aggro);
  movesBuf.clear();
  fastMoveSearch(state, &PIECE_LIST[curPieceIdx], ctx.pieceRangeContext.inputFrameTimeline,
                 movesBuf);
  if (movesBuf.empty()) {
    return res;
  }

  float bestScore = FLOAT_MIN;
  bool foundAny = false;
  LockPlacement bestMove = movesBuf[0];
  GameState bestAfter{};

  if (scoredOut != nullptr) {
    scoredOut->reserve(movesBuf.size());
  }

  for (const LockPlacement &m : movesBuf) {
    GameState after = advanceGameState(state, m, &ctx);
    if (stationaryLevel) {
      after.level = state.level;
    }
    const float sc = fastEval(state, after, m, &ctx, nullptr);
    if (scoredOut != nullptr) {
      scoredOut->emplace_back(sc, m);
    }
    if (!foundAny || sc > bestScore) {
      foundAny = true;
      bestScore = sc;
      bestMove = m;
      bestAfter = after;
    }
  }

  if (!foundAny) {
    return res;
  }
  const int cleared = bestAfter.lines - state.lines;
  const int nextLines = stationaryLevel ? state.lines : bestAfter.lines;
  const int nextLevel = stationaryLevel ? state.level : bestAfter.level;
  res.hasMove = true;
  res.bestMove = bestMove;
  res.linesCleared = cleared;
  res.afterState =
      board20ToGameState(gameStateToBoard20(bestAfter), nextLevel, nextLines, bc, aggro);
  return res;
}

} // namespace das::nnb

#endif // DAS_TABLEBASE_NNB_EVAL_20ROW_HPP
