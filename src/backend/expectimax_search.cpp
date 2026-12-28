#include "expectimax_search.hpp"
#include "eval_context.hpp"
#include "move_result.hpp"
#include "move_search.hpp"
#include "utils.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#ifndef __EMSCRIPTEN__
#include <thread>
#endif
#include <utility>

namespace {

inline uint64_t splitmix64Mix(uint64_t x) {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31);
}

inline uint64_t hashLeafMemoKey(const uint16_t rows[LEAF_ROWS], int evalPIdx, int prevPiece) {
  uint64_t h = 0x9E3779B97F4A7C15ULL
               ^ (static_cast<uint64_t>(evalPIdx + 1) << 8)
               ^ static_cast<uint64_t>(prevPiece + 2);
  for (int i = 0; i < 5; ++i) {
    const uint64_t pack = static_cast<uint64_t>(rows[i * 4 + 0])
                          | (static_cast<uint64_t>(rows[i * 4 + 1]) << 16)
                          | (static_cast<uint64_t>(rows[i * 4 + 2]) << 32)
                          | (static_cast<uint64_t>(rows[i * 4 + 3]) << 48);
    h = splitmix64Mix(h ^ pack);
  }
  return h;
}

static const uint32_t EXP_BOARD_KEY_MASK = FULL_ROW | ALL_TUCK_SETUP_BITS;

inline uint64_t hashBoardState32(const uint32_t board[20], int lines, int level) {
  uint64_t h =
      0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(lines) << 16) ^ static_cast<uint64_t>(level);
  for (int i = 0; i < 10; ++i) {
    const uint64_t pack =
        static_cast<uint64_t>(board[i * 2 + 0]) | (static_cast<uint64_t>(board[i * 2 + 1]) << 32);
    h = splitmix64Mix(h ^ pack);
  }
  return h;
}

inline uint64_t hashResultingState16(const GameState &st) {
  uint64_t h = 0x9E3779B97F4A7C15ULL
               ^ (static_cast<uint64_t>(st.lines) << 16)
               ^ static_cast<uint64_t>(st.level);
  for (int i = 0; i < 5; ++i) {
    const uint64_t pack = static_cast<uint64_t>(st.board[i * 4 + 0] & 0x3FFU)
                          | (static_cast<uint64_t>(st.board[i * 4 + 1] & 0x3FFU) << 16)
                          | (static_cast<uint64_t>(st.board[i * 4 + 2] & 0x3FFU) << 32)
                          | (static_cast<uint64_t>(st.board[i * 4 + 3] & 0x3FFU) << 48);
    h = splitmix64Mix(h ^ pack);
  }
  return h;
}

inline bool sameResultingState16(const GameState &a, const GameState &b) {
  if (a.lines != b.lines || a.level != b.level) {
    return false;
  }
  for (int r = 0; r < 20; ++r) {
    if ((a.board[r] & 0x3FFU) != (b.board[r] & 0x3FFU)) {
      return false;
    }
  }
  return true;
}

struct ExpPhysicsLookup {
  const PieceRangeContext *prc;
  LeafPhysicsContext leaf[4];
};

inline ExpPhysicsLookup buildExpPhysicsLookup(const PieceRangeContext prc[4]) {
  ExpPhysicsLookup pl{};
  pl.prc = prc;
  for (int i = 0; i < 4; ++i) {
    pl.leaf[i] = makeLeafPhysicsContext(prc[i]);
  }
  return pl;
}

struct ExpNodeVal {
  float v = 0.0f;
  float s = 0.0f;
  float a = 0.0f;
};

struct CompactMove {
  int8_t x = 0;
  int8_t y = 0;
  int8_t rot = 0;
  char tuck = NO_TUCK_NOTATION;
};

inline CompactMove packMove(const LockPlacement &lp) {
  return {static_cast<int8_t>(lp.x), static_cast<int8_t>(lp.y),
          static_cast<int8_t>(lp.rotationIndex), lp.tuckInput};
}

inline LockPlacement unpackMove(const CompactMove &cm, int pieceIdx) {
  return {static_cast<int>(cm.x), static_cast<int>(cm.y), static_cast<int>(cm.rot), -1, cm.tuck,
          &PIECE_LIST[pieceIdx]};
}

// Lossless transposition cache entry for 7-piece leaf-1 best moves and rewards, enabling TT
// reuse in Stages 2, 3, and 4 even while populating Ply2Cache/Ply3Cache for deeper stages.
struct Exp1MemoEntry {
  uint32_t board[20];
  int lines;
  int level;
  uint8_t aliveMask;
  ExpNodeVal best[7];
  float bestRew[7];
  CompactMove bestMove[7];
};

struct Ply1Cache {
  bool alive[7] = {};
  bool crossedStop[7] = {};
  ExpNodeVal best[7] = {};
  float bestRew[7] = {};
  GameState nextState[7];
};

struct Ply2Cache {
  bool alive[7][7] = {};
  ExpNodeVal best[7][7] = {};
  float bestRew[7][7] = {};
  LockPlacement bestMove[7][7] = {};
};

struct Ply3Cache {
  bool alive[7][7][7] = {};
  ExpNodeVal best[7][7][7] = {};
  float bestRew[7][7][7] = {};
  LockPlacement bestMove[7][7][7] = {};
};

inline bool isExpCancelled(const ExpectimaxConfig &cfg) {
  return cfg.cancelFlag != nullptr && cfg.cancelFlag->load(std::memory_order_relaxed);
}

inline bool isExpCancelledOrExpired(const ExpectimaxConfig &cfg) {
  if (isExpCancelled(cfg)) {
    return true;
  }
  if (cfg.hasDeadline && std::chrono::steady_clock::now() >= cfg.deadline) {
    return true;
  }
  return false;
}

inline double remainingDeadlineMs(const ExpectimaxConfig &cfg) {
  if (!cfg.hasDeadline) {
    return 1e9;
  }
  const auto now = std::chrono::steady_clock::now();
  return std::chrono::duration<double, std::milli>(cfg.deadline - now).count();
}

inline ExpNodeVal evalLeafNode(const GameState &st, int prevPiece, AiMode origAiMode,
                               bool lineoutAt29, const ExpPhysicsLookup &pl, float lamRoot) {
  if (lineoutAt29 && st.lines >= 230) {
    return {lamRoot, 1.0f, 0.0f};
  }
  const bool crossedLineout = (origAiMode != LINEOUT && getAiMode(st, pl.prc) == LINEOUT);
  const int evalLevel = crossedLineout ? 28 : st.level;
  const int pIdx = leafPrcIndexForLevel(evalLevel);
  const LeafEvalSA sa = evalLeafValueSA(st.board, pl.leaf[pIdx], prevPiece);
  return {combineLeafSA(sa.survival, sa.advantage, lamRoot), sa.survival, sa.advantage};
}

bool evalPureLeafBestMove(const GameState &gs, int pieceIdx, int rootLevel, float rhoRoot,
                          float lamRoot, AggressionLevel aggro, AiMode origAiMode, bool lineoutAt29,
                          const ExpPhysicsLookup &pl, std::vector<LockPlacement> &placements,
                          ExpNodeVal &outBest, float &outBestReward, GameState *outNextState,
                          bool *outCrossedStop, LockPlacement *outBestMove = nullptr) {
  const int gsPIdx = leafPrcIndexForLevel(gs.level);
  placements.clear();
  const Piece *piece = &PIECE_LIST[pieceIdx];
  fastMoveSearch(gs, piece, pl.prc[gsPIdx].inputFrameTimeline, placements);
  if (placements.empty()) {
    outBest = {0.0f, 0.0f, 0.0f};
    outBestReward = 0.0f;
    if (outCrossedStop != nullptr) {
      *outCrossedStop = false;
    }
    return false;
  }

  const bool alreadyLineout = (origAiMode != LINEOUT && getAiMode(gs, pl.prc) == LINEOUT);
  const int baseEvalLevel = alreadyLineout ? 28 : gs.level;
  const int basePIdx = leafPrcIndexForLevel(baseEvalLevel);
  unsigned int tmpBoard[20];
  float bestTot = -1e30f;
  float bestS = 0.0f;
  float bestA = 0.0f;
  float bestRew = 0.0f;
  int bestIdx = 0;

  for (int i = 0; i < static_cast<int>(placements.size()); ++i) {
    const LockPlacement &lp = placements[static_cast<size_t>(i)];
    const int lc = getNewBoardAndLinesCleared(gs.board, lp, tmpBoard);
    const int postLines = gs.lines + lc;
    const int postLevel = getLevelAfterLineClears(gs.level, gs.lines, lc);
    float leafV = 0.0f;
    float leafS = 0.0f;
    float leafA = 0.0f;
    if (lineoutAt29 && postLines >= 230) {
      leafV = lamRoot;
      leafS = 1.0f;
      leafA = 0.0f;
    } else {
      int evalPIdx = basePIdx;
      if (postLevel != gs.level || (ALWAYS_LINEOUT_29 && postLines > 226)) {
        const bool nowLineout = (origAiMode != LINEOUT
                                 && ((ALWAYS_LINEOUT_29 && postLines > 226)
                                     || pl.prc[leafPrcIndexForLevel(postLevel)].max5TapHeight < 4
                                     || ALWAYS_LINEOUT));
        evalPIdx = leafPrcIndexForLevel(nowLineout ? 28 : postLevel);
      }
      const LeafEvalSA sa = evalLeafValueSA(tmpBoard, pl.leaf[evalPIdx], pieceIdx);
      leafS = sa.survival;
      leafA = sa.advantage;
      leafV = combineLeafSA(leafS, leafA, lamRoot);
    }
    const float rew = clearRewardTeq(lc, gs.lines, postLevel, rootLevel, rhoRoot, lineoutAt29);
    const float tot = rew + leafV;
    if (tot > bestTot) {
      bestTot = tot;
      bestS = leafS;
      bestA = rew + leafA;
      bestRew = rew;
      bestIdx = i;
    }
  }

  outBest = {bestTot, bestS, bestA};
  outBestReward = bestRew;
  if (outBestMove != nullptr) {
    *outBestMove = placements[static_cast<size_t>(bestIdx)];
  }
  if (outNextState != nullptr) {
    const EvalContext ctx = getEvalContext(gs, pl.prc, /* useTestWeights= */ false, aggro);
    *outNextState = advanceGameState(gs, placements[static_cast<size_t>(bestIdx)], &ctx);
    if (outCrossedStop != nullptr) {
      const bool crossedLineout =
          (origAiMode != LINEOUT && getAiMode(*outNextState, pl.prc) == LINEOUT);
      const bool crossed230 = (lineoutAt29 && outNextState->lines >= 230);
      *outCrossedStop = crossedLineout || crossed230;
    }
  }
  return true;
}

// Evaluates all 7 next pieces on `st` with lossless TT memoization and optional per-piece output
// capture (used by Stages 2 and 3 to populate Ply2Cache/Ply3Cache without disabling the TT).
ExpNodeVal evalLeafExp1Memo(const GameState &st, int prevPiece, int rootLevel, float rhoRoot,
                            float lamRoot, AggressionLevel aggro, AiMode origAiMode,
                            bool lineoutAt29, const ExpPhysicsLookup &pl,
                            std::vector<LockPlacement> &placements,
                            std::unordered_map<uint64_t, Exp1MemoEntry> *tt,
                            const ExpectimaxConfig &cfg, bool *outAlive7 = nullptr,
                            ExpNodeVal *outBest7 = nullptr, float *outRew7 = nullptr,
                            LockPlacement *outMove7 = nullptr) {
  auto writeEntryOutputs = [&](const Exp1MemoEntry &ent) -> ExpNodeVal {
    ExpNodeVal expVal{};
    for (int p = 0; p < 7; ++p) {
      const float w = nesPieceTransitionProb(prevPiece, p);
      expVal.v += w * ent.best[p].v;
      expVal.s += w * ent.best[p].s;
      expVal.a += w * ent.best[p].a;
      if (outAlive7 != nullptr) {
        outAlive7[p] = ((ent.aliveMask >> p) & 1U) != 0U;
        outBest7[p] = ent.best[p];
        outRew7[p] = ent.bestRew[p];
        outMove7[p] = unpackMove(ent.bestMove[p], p);
      }
    }
    return expVal;
  };

  uint32_t keyBoard[20];
  uint64_t h = 0;
  if (tt != nullptr) {
    for (int r = 0; r < 20; ++r) {
      keyBoard[r] = st.board[r] & EXP_BOARD_KEY_MASK;
    }
    h = hashBoardState32(keyBoard, st.lines, st.level);
    auto it = tt->find(h);
    if (it != tt->end()
        && it->second.lines == st.lines
        && it->second.level == st.level
        && std::memcmp(it->second.board, keyBoard, sizeof(keyBoard)) == 0) {
      return writeEntryOutputs(it->second);
    }
  }

  Exp1MemoEntry ent{};
  if (tt != nullptr) {
    std::memcpy(ent.board, keyBoard, sizeof(keyBoard));
    ent.lines = st.lines;
    ent.level = st.level;
  }
  ent.aliveMask = 0U;
  for (int p = 0; p < 7; ++p) {
    if (isExpCancelledOrExpired(cfg)) {
      return {0.0f, 0.0f, 0.0f};
    }
    ExpNodeVal b{};
    float bRew = 0.0f;
    LockPlacement bestLp{};
    const bool ok =
        evalPureLeafBestMove(st, p, rootLevel, rhoRoot, lamRoot, aggro, origAiMode, lineoutAt29, pl,
                             placements, b, bRew, nullptr, nullptr, &bestLp);
    if (ok) {
      ent.aliveMask |= static_cast<uint8_t>(1U << p);
      ent.bestMove[p] = packMove(bestLp);
    }
    ent.best[p] = b;
    ent.bestRew[p] = bRew;
  }
  if (tt != nullptr) {
    tt->emplace(h, ent);
  }
  return writeEntryOutputs(ent);
}

ExpNodeVal runPureLeafExp1Slice(const GameState &state0, int p1, int lastPieceIdx, int rootLevel,
                                float rhoRoot, float lamRoot, AggressionLevel aggro,
                                AiMode origAiMode, bool lineoutAt29, const ExpPhysicsLookup &pl,
                                std::vector<LockPlacement> &placements, Ply1Cache *outCache) {
  const bool stopNow = (origAiMode != LINEOUT && getAiMode(state0, pl.prc) == LINEOUT)
                       || (lineoutAt29 && state0.lines >= 230);
  if (stopNow) {
    const ExpNodeVal nv = evalLeafNode(state0, lastPieceIdx, origAiMode, lineoutAt29, pl, lamRoot);
    if (outCache != nullptr) {
      outCache->alive[p1] = true;
      outCache->crossedStop[p1] = true;
      outCache->best[p1] = nv;
      outCache->bestRew[p1] = 0.0f;
    }
    return nv;
  }
  ExpNodeVal best{};
  float bestRew = 0.0f;
  bool crossed = false;
  const bool ok = evalPureLeafBestMove(state0, p1, rootLevel, rhoRoot, lamRoot, aggro, origAiMode,
                                       lineoutAt29, pl, placements, best, bestRew,
                                       outCache != nullptr ? &outCache->nextState[p1] : nullptr,
                                       outCache != nullptr ? &crossed : nullptr);
  if (outCache != nullptr) {
    outCache->alive[p1] = ok;
    outCache->crossedStop[p1] = crossed;
    outCache->best[p1] = best;
    outCache->bestRew[p1] = bestRew;
  }
  return best;
}

ExpNodeVal runPureLeafExp2Slice(const Ply1Cache &c1, int p1, int rootLevel, float rhoRoot,
                                float lamRoot, AggressionLevel aggro, AiMode origAiMode,
                                bool lineoutAt29, const ExpPhysicsLookup &pl,
                                std::vector<LockPlacement> &placements, Ply2Cache *outCache2,
                                std::unordered_map<uint64_t, Exp1MemoEntry> *tt,
                                const ExpectimaxConfig &cfg) {
  if (!c1.alive[p1]) {
    return {0.0f, 0.0f, 0.0f};
  }
  if (c1.crossedStop[p1]) {
    return c1.best[p1];
  }
  const ExpNodeVal p2Exp = evalLeafExp1Memo(
      c1.nextState[p1], p1, rootLevel, rhoRoot, lamRoot, aggro, origAiMode, lineoutAt29, pl,
      placements, tt, cfg, outCache2 != nullptr ? outCache2->alive[p1] : nullptr,
      outCache2 != nullptr ? outCache2->best[p1] : nullptr,
      outCache2 != nullptr ? outCache2->bestRew[p1] : nullptr,
      outCache2 != nullptr ? outCache2->bestMove[p1] : nullptr);
  return {c1.bestRew[p1] + p2Exp.v, p2Exp.s, c1.bestRew[p1] + p2Exp.a};
}

ExpNodeVal runPureLeafExp3Slice(const Ply1Cache &c1, const Ply2Cache &c2, int p1, int rootLevel,
                                float rhoRoot, float lamRoot, AggressionLevel aggro,
                                AiMode origAiMode, bool lineoutAt29, const ExpPhysicsLookup &pl,
                                std::vector<LockPlacement> &placements, Ply3Cache *outCache3,
                                std::unordered_map<uint64_t, Exp1MemoEntry> *tt,
                                const ExpectimaxConfig &cfg) {
  if (!c1.alive[p1]) {
    return {0.0f, 0.0f, 0.0f};
  }
  if (c1.crossedStop[p1]) {
    return c1.best[p1];
  }
  const EvalContext ctx1 =
      getEvalContext(c1.nextState[p1], pl.prc, /* useTestWeights= */ false, aggro);
  ExpNodeVal p2Exp{};
  for (int p2 = 0; p2 < 7; ++p2) {
    if (isExpCancelledOrExpired(cfg)) {
      return {0.0f, 0.0f, 0.0f};
    }
    const float w2 = nesPieceTransitionProb(p1, p2);
    if (!c2.alive[p1][p2]) {
      continue;
    }
    const GameState st2 = advanceGameState(c1.nextState[p1], c2.bestMove[p1][p2], &ctx1);
    const bool crossedStop2 = (origAiMode != LINEOUT && getAiMode(st2, pl.prc) == LINEOUT)
                              || (lineoutAt29 && st2.lines >= 230);
    if (crossedStop2) {
      p2Exp.v += w2 * c2.best[p1][p2].v;
      p2Exp.s += w2 * c2.best[p1][p2].s;
      p2Exp.a += w2 * c2.best[p1][p2].a;
      continue;
    }
    const ExpNodeVal p3Exp = evalLeafExp1Memo(
        st2, p2, rootLevel, rhoRoot, lamRoot, aggro, origAiMode, lineoutAt29, pl, placements, tt,
        cfg, outCache3 != nullptr ? outCache3->alive[p1][p2] : nullptr,
        outCache3 != nullptr ? outCache3->best[p1][p2] : nullptr,
        outCache3 != nullptr ? outCache3->bestRew[p1][p2] : nullptr,
        outCache3 != nullptr ? outCache3->bestMove[p1][p2] : nullptr);
    p2Exp.v += w2 * (c2.bestRew[p1][p2] + p3Exp.v);
    p2Exp.s += w2 * p3Exp.s;
    p2Exp.a += w2 * (c2.bestRew[p1][p2] + p3Exp.a);
  }
  return {c1.bestRew[p1] + p2Exp.v, p2Exp.s, c1.bestRew[p1] + p2Exp.a};
}

ExpNodeVal runPureLeafExp4Slice(const Ply1Cache &c1, const Ply2Cache &c2, const Ply3Cache &c3,
                                int p1, int rootLevel, float rhoRoot, float lamRoot,
                                AggressionLevel aggro, AiMode origAiMode, bool lineoutAt29,
                                const ExpPhysicsLookup &pl, std::vector<LockPlacement> &placements,
                                std::unordered_map<uint64_t, Exp1MemoEntry> *tt,
                                const ExpectimaxConfig &cfg) {
  if (!c1.alive[p1]) {
    return {0.0f, 0.0f, 0.0f};
  }
  if (c1.crossedStop[p1]) {
    return c1.best[p1];
  }
  const EvalContext ctx1 =
      getEvalContext(c1.nextState[p1], pl.prc, /* useTestWeights= */ false, aggro);
  ExpNodeVal p2Exp{};
  for (int p2 = 0; p2 < 7; ++p2) {
    if (isExpCancelledOrExpired(cfg)) {
      return {0.0f, 0.0f, 0.0f};
    }
    const float w2 = nesPieceTransitionProb(p1, p2);
    if (!c2.alive[p1][p2]) {
      continue;
    }
    const GameState st2 = advanceGameState(c1.nextState[p1], c2.bestMove[p1][p2], &ctx1);
    const bool crossedStop2 = (origAiMode != LINEOUT && getAiMode(st2, pl.prc) == LINEOUT)
                              || (lineoutAt29 && st2.lines >= 230);
    if (crossedStop2) {
      p2Exp.v += w2 * c2.best[p1][p2].v;
      p2Exp.s += w2 * c2.best[p1][p2].s;
      p2Exp.a += w2 * c2.best[p1][p2].a;
      continue;
    }
    const EvalContext ctx2 = getEvalContext(st2, pl.prc, /* useTestWeights= */ false, aggro);
    ExpNodeVal p3Exp{};
    for (int p3 = 0; p3 < 7; ++p3) {
      if (isExpCancelledOrExpired(cfg)) {
        return {0.0f, 0.0f, 0.0f};
      }
      const float w3 = nesPieceTransitionProb(p2, p3);
      if (!c3.alive[p1][p2][p3]) {
        continue;
      }
      const GameState st3 = advanceGameState(st2, c3.bestMove[p1][p2][p3], &ctx2);
      const bool crossedStop3 = (origAiMode != LINEOUT && getAiMode(st3, pl.prc) == LINEOUT)
                                || (lineoutAt29 && st3.lines >= 230);
      if (crossedStop3) {
        p3Exp.v += w3 * c3.best[p1][p2][p3].v;
        p3Exp.s += w3 * c3.best[p1][p2][p3].s;
        p3Exp.a += w3 * c3.best[p1][p2][p3].a;
        continue;
      }
      const ExpNodeVal p4Exp = evalLeafExp1Memo(st3, p3, rootLevel, rhoRoot, lamRoot, aggro,
                                                origAiMode, lineoutAt29, pl, placements, tt, cfg);
      p3Exp.v += w3 * (c3.bestRew[p1][p2][p3] + p4Exp.v);
      p3Exp.s += w3 * p4Exp.s;
      p3Exp.a += w3 * (c3.bestRew[p1][p2][p3] + p4Exp.a);
    }
    p2Exp.v += w2 * (c2.bestRew[p1][p2] + p3Exp.v);
    p2Exp.s += w2 * p3Exp.s;
    p2Exp.a += w2 * (c2.bestRew[p1][p2] + p3Exp.a);
  }
  return {c1.bestRew[p1] + p2Exp.v, p2Exp.s, c1.bestRew[p1] + p2Exp.a};
}

template <typename Fn> void runSevenSlices(bool parallel7T, Fn &&work) {
#ifdef __EMSCRIPTEN__
  (void)parallel7T;
  for (int p1 = 0; p1 < 7; ++p1) {
    work(p1);
  }
#else
  if (!parallel7T) {
    for (int p1 = 0; p1 < 7; ++p1) {
      work(p1);
    }
    return;
  }
  struct ThreadJoinGuard {
    std::thread (&threads)[6];
    ~ThreadJoinGuard() {
      for (std::thread &t : threads) {
        if (t.joinable()) {
          t.join();
        }
      }
    }
  };
  std::exception_ptr errors[7] = {};
  std::thread threads[6];
  {
    ThreadJoinGuard joinGuard{threads};
    for (int i = 0; i < 6; ++i) {
      const int p1 = i + 1;
      threads[i] = std::thread([p1, &work, &errors]() {
        try {
          work(p1);
        } catch (...) {
          errors[p1] = std::current_exception();
        }
      });
    }
    try {
      work(0);
    } catch (...) {
      errors[0] = std::current_exception();
    }
  }
  for (int p1 = 0; p1 < 7; ++p1) {
    if (errors[p1]) {
      std::rethrow_exception(errors[p1]);
    }
  }
#endif
}

struct UniqueRootGroup {
  int repIndex = 0;
  int nextSameHash = -1;
  float bestImmReward = 0.0f;
  float stage0BestTotal = 0.0f;
  ExpNodeVal futureVal{};
  int deepestStage = 0;
  int naturalDeepestStage = 0; // Deepest stage reached via natural ranking (not forcedEvalIndices)
  bool forced = false;
};

} // namespace

float leafInterpRho(int max5TapHeight) {
  const float r6 = 0.5534f;
  const float r10 = 0.7560f;
  const float r14 = 0.8507f;
  if (max5TapHeight <= 6) {
    return r6;
  }
  if (max5TapHeight >= 14) {
    return r14;
  }
  if (max5TapHeight <= 10) {
    const float t = static_cast<float>(max5TapHeight - 6) * 0.25f;
    return (1.0f - t) * r6 + t * r10;
  }
  const float t = static_cast<float>(max5TapHeight - 10) * 0.25f;
  return (1.0f - t) * r10 + t * r14;
}

float computeProductionLambda(int rootLevel, bool hasNextBox, AggressionLevel aggressionLevel) {
  float baseLam = 7.0f;
  if (!hasNextBox) {
    baseLam = (rootLevel == 18) ? 25.0f : 14.0f;
  }
  if (aggressionLevel == SAFE) {
    return baseLam * 1.35f;
  }
  if (aggressionLevel == HYPER) {
    return baseLam * 0.70f;
  }
  return baseLam;
}

int nesPointsForLineClear(int linesCleared, int postLevel) {
  static const int BASE_POINTS[5] = {0, 40, 100, 300, 1200};
  if (linesCleared <= 0 || linesCleared > 4) {
    return 0;
  }
  return BASE_POINTS[linesCleared] * (postLevel + 1);
}

float clearRewardTeq(int linesCleared, int oldLines, int postLevel, int rootLevel, float rhoRoot,
                     bool lineoutAt29) {
  if (linesCleared <= 0) {
    return 0.0f;
  }
  const float pts = static_cast<float>(nesPointsForLineClear(linesCleared, postLevel));
  const float rootTet = 1200.0f * static_cast<float>(rootLevel + 1);
  int oppLines = linesCleared;
  if (lineoutAt29 && (oldLines + linesCleared) > 230) {
    oppLines = std::max(0, 230 - oldLines);
  }
  return (pts / rootTet) - (rhoRoot * 0.25f) * static_cast<float>(oppLines);
}

float nesPieceTransitionProb(int prevPieceIdx, int nextPieceIdx) {
  if (prevPieceIdx < 0 || prevPieceIdx >= 7) {
    return 1.0f / 7.0f;
  }
  return (nextPieceIdx == prevPieceIdx) ? (1.0f / 28.0f) : (9.0f / 56.0f);
}

int leafPrcIndexForLevel(int level) { return isGravityDoubled(level) ? 0 : getGravity(level); }

LeafEvalSA evalStateLeafSA(const GameState &state, int prevPiece, AiMode origAiMode,
                           bool lineoutAt29, const EvalContext *evalContext,
                           const PieceRangeContext *pieceRangeContextLookup, LeafEvalMemoMap *memo,
                           bool *outCacheHit) {
  if (outCacheHit != nullptr) {
    *outCacheHit = false;
  }
  if (lineoutAt29 && state.lines >= 230) {
    return {1.0f, 0.0f};
  }
  int evalPIdx = leafPrcIndexForLevel(state.level);
  const PieceRangeContext *prcPtr =
      evalContext != nullptr ? &evalContext->pieceRangeContext : nullptr;
  if (pieceRangeContextLookup != nullptr) {
    const bool crossedLineout =
        (origAiMode != LINEOUT && getAiMode(state, pieceRangeContextLookup) == LINEOUT);
    const int evalLevel = crossedLineout ? 28 : state.level;
    evalPIdx = leafPrcIndexForLevel(evalLevel);
    prcPtr = &pieceRangeContextLookup[evalPIdx];
  }
  if (prcPtr == nullptr) {
    return {0.0f, 0.0f};
  }

  if (memo != nullptr) {
    uint16_t rows[LEAF_ROWS];
    for (int r = 0; r < LEAF_ROWS; ++r) {
      rows[r] = static_cast<uint16_t>(state.board[r] & 0x3FFU);
    }
    const uint64_t h = hashLeafMemoKey(rows, evalPIdx, prevPiece);
    auto it = memo->find(h);
    if (it != memo->end()
        && it->second.evalPIdx == evalPIdx
        && it->second.prevPiece == prevPiece
        && std::memcmp(it->second.rows, rows, sizeof(rows)) == 0) {
      if (outCacheHit != nullptr) {
        *outCacheHit = true;
      }
      return it->second.sa;
    }
    const LeafEvalSA sa = evalLeafValueSA(state.board, *prcPtr, prevPiece);
    LeafEvalMemoEntry ent{};
    std::memcpy(ent.rows, rows, sizeof(rows));
    ent.evalPIdx = evalPIdx;
    ent.prevPiece = prevPiece;
    ent.sa = sa;
    memo->emplace(h, ent);
    return sa;
  }
  return evalLeafValueSA(state.board, *prcPtr, prevPiece);
}

std::string formatLeafExplanation(float survivalChance, float advantageTeq, float immediateReward,
                                  float lambdaRoot) {
  char buf[128];
  std::snprintf(buf, sizeof(buf), "S=%.2f%%;A=%+.3fTeq;rew=%+.3fTeq;lambda=%.2f",
                static_cast<double>(survivalChance) * 100.0, static_cast<double>(advantageTeq),
                static_cast<double>(immediateReward), static_cast<double>(lambdaRoot));
  return std::string(buf);
}

static bool parsePositiveDigitsOnly(const std::string &s, int &outVal) {
  if (s.empty()) {
    return false;
  }
  long long acc = 0;
  for (char c : s) {
    if (c < '0' || c > '9') {
      return false;
    }
    acc = acc * 10 + (c - '0');
    if (acc > 1000000000LL) {
      return false;
    }
  }
  outVal = static_cast<int>(acc);
  return true;
}

static inline int maxBreadthForStage(int stageIdx) {
  static const int kMaxByStage[MAX_EXPECTIMAX_DEPTH] = {MAX_STAGE_BREADTH_1, MAX_STAGE_BREADTH_2,
                                                        MAX_STAGE_BREADTH_3, MAX_STAGE_BREADTH_4};
  return (stageIdx >= 0 && stageIdx < MAX_EXPECTIMAX_DEPTH) ? kMaxByStage[stageIdx] : 1;
}

bool parseStageBreadthsField(const std::string &arg, int expectimaxDepth,
                             int outBreadths[MAX_EXPECTIMAX_DEPTH], int &outCount,
                             std::string &errorOut) {
  outCount = 0;
  for (int i = 0; i < MAX_EXPECTIMAX_DEPTH; ++i) {
    outBreadths[i] = 0;
  }
  if (expectimaxDepth < 0 || expectimaxDepth > MAX_EXPECTIMAX_DEPTH) {
    errorOut = "Error: invalid expectimaxDepth (expected 0-"
               + std::to_string(MAX_EXPECTIMAX_DEPTH)
               + "): "
               + std::to_string(expectimaxDepth);
    return false;
  }
  if (arg.empty()) {
    return true;
  }
  if (expectimaxDepth == 0) {
    errorOut = "Error: stageBreadths must be empty when expectimaxDepth is 0.";
    return false;
  }
  int parsed[MAX_EXPECTIMAX_DEPTH + 1] = {};
  int count = 0;
  size_t pos = 0;
  while (true) {
    size_t sep = arg.find('x', pos);
    const std::string token =
        (sep == std::string::npos) ? arg.substr(pos) : arg.substr(pos, sep - pos);
    int val = 0;
    if (!parsePositiveDigitsOnly(token, val) || val < 1) {
      errorOut = "Error: invalid stageBreadths value (expected 'x'-separated positive integers, "
                 "e.g. 12x4): "
                 + arg;
      return false;
    }
    if (count < MAX_EXPECTIMAX_DEPTH + 1) {
      parsed[count] = val;
    }
    count++;
    if (sep == std::string::npos) {
      break;
    }
    pos = sep + 1;
  }
  if (count != expectimaxDepth) {
    errorOut = "Error: stageBreadths length ("
               + std::to_string(count)
               + ") must match expectimaxDepth ("
               + std::to_string(expectimaxDepth)
               + ").";
    return false;
  }
  for (int i = 0; i < count; ++i) {
    const int stageMax = maxBreadthForStage(i);
    if (parsed[i] > stageMax) {
      errorOut = "Error: stageBreadths["
                 + std::to_string(i)
                 + "] exceeds max "
                 + std::to_string(stageMax)
                 + ": "
                 + arg;
      return false;
    }
    if (i > 0 && parsed[i] > parsed[i - 1]) {
      errorOut = "Error: stageBreadths must be non-increasing: " + arg;
      return false;
    }
  }
  outCount = count;
  for (int i = 0; i < count; ++i) {
    outBreadths[i] = parsed[i];
  }
  return true;
}

bool parseTimeBudgetField(const std::string &arg, int expectimaxDepth, bool &outHasTimeBudget,
                          int &outTimeBudgetMs, std::string &errorOut) {
  outHasTimeBudget = false;
  outTimeBudgetMs = 0;
  if (arg.empty()) {
    return true;
  }
  int val = 0;
  if (!parsePositiveDigitsOnly(arg, val) || val < 1 || val > MAX_TIME_BUDGET_MS) {
    errorOut = "Error: invalid timeBudgetMs value (omit for fixed depth, or pass a positive "
               "integer 1-"
               + std::to_string(MAX_TIME_BUDGET_MS)
               + "): "
               + arg;
    return false;
  }
  if (expectimaxDepth == 0) {
    errorOut = "Error: timeBudgetMs cannot be set when expectimaxDepth is 0.";
    return false;
  }
  outHasTimeBudget = true;
  outTimeBudgetMs = val;
  return true;
}

ExpectimaxConfig buildExpectimaxConfig(const SearchBudget &budget, int expectimaxDepth,
                                       bool parallel7T) {
  ExpectimaxConfig cfg{};
  cfg.parallel7T = parallel7T;
  cfg.cancelFlag = budget.cancelFlag;

  const int clampedDepth = std::max(0, std::min(expectimaxDepth, MAX_EXPECTIMAX_DEPTH));
  if (clampedDepth <= 0) {
    cfg.depth = 0;
    return cfg;
  }

  // Calibrated default stage breadths (1T: 12->4->2->2; 7T: 12->6->3->2).
  if (parallel7T) {
    cfg.b1 = 12;
    cfg.b2 = 6;
    cfg.b3 = 3;
    cfg.b4 = 2;
  } else {
    cfg.b1 = 12;
    cfg.b2 = 4;
    cfg.b3 = 2;
    cfg.b4 = 2;
  }

  // Explicit per-stage breadth overrides from wire/API.
  if (budget.numStageBreadths > 0) {
    cfg.b1 = std::max(1, std::min(budget.stageBreadths[0], MAX_STAGE_BREADTH_1));
    if (budget.numStageBreadths >= 2) {
      cfg.b2 =
          std::max(1, std::min(budget.stageBreadths[1], std::min(cfg.b1, MAX_STAGE_BREADTH_2)));
    } else {
      cfg.b2 = std::min(cfg.b2, cfg.b1);
    }
    if (budget.numStageBreadths >= 3) {
      cfg.b3 =
          std::max(1, std::min(budget.stageBreadths[2], std::min(cfg.b2, MAX_STAGE_BREADTH_3)));
    } else {
      cfg.b3 = std::min(cfg.b3, cfg.b2);
    }
    if (budget.numStageBreadths >= 4) {
      cfg.b4 =
          std::max(1, std::min(budget.stageBreadths[3], std::min(cfg.b3, MAX_STAGE_BREADTH_4)));
    } else {
      cfg.b4 = std::min(cfg.b4, cfg.b3);
    }
  } else if (budget.mode == BUDGET_PLAYOUT_COUNT && budget.pruningBreadth > 0) {
    // Internal C++ callers that omit stageBreadths may pass a smaller fixed b1 cap.
    cfg.b1 = std::max(1, std::min(budget.pruningBreadth, 12));
    cfg.b2 = std::min(cfg.b2, cfg.b1);
    cfg.b3 = std::min(cfg.b3, cfg.b2);
    cfg.b4 = std::min(cfg.b4, cfg.b3);
  }

  if (budget.mode == BUDGET_TIME_MS) {
    cfg.hasDeadline = budget.hasDeadline;
    cfg.deadline = budget.deadline;
    cfg.timeBudgetMs = budget.timeBudgetMs;
    if (budget.timeBudgetMs <= 0) {
      cfg.depth = 0;
      return cfg;
    }
    cfg.depth = clampedDepth;
    if (!cfg.hasDeadline) {
      int autoDepth = clampedDepth;
      if (parallel7T) {
        if (budget.timeBudgetMs < 15) {
          autoDepth = 1;
        } else if (budget.timeBudgetMs < 40) {
          autoDepth = 2;
        } else if (budget.timeBudgetMs < 110) {
          autoDepth = 3;
        } else {
          autoDepth = 4;
        }
      } else {
        if (budget.timeBudgetMs < 15) {
          autoDepth = 0;
        } else if (budget.timeBudgetMs < 60) {
          autoDepth = 1;
        } else if (budget.timeBudgetMs < 150) {
          autoDepth = 2;
        } else {
          autoDepth = 3;
        }
      }
      cfg.depth = std::min(clampedDepth, autoDepth);
    }
    return cfg;
  }

  if (budget.mode == BUDGET_PLAYOUT_COUNT
      && (budget.playoutCount <= 0 || budget.pruningBreadth <= 0)) {
    cfg.depth = 0;
    return cfg;
  }

  cfg.depth = clampedDepth;
  return cfg;
}

std::vector<ExpectimaxEvalResult> evaluatePossibilitiesExpectimax(
    const GameState &rootState, const std::vector<Possibility> &possibilities,
    const Piece *lastSeenPiece, bool hasNextBox, const EvalContext *evalContext,
    const PieceRangeContext pieceRangeContextLookup[4], const ExpectimaxConfig &cfg,
    const std::vector<int> *forcedEvalIndices, LeafEvalMemoMap *externalStage0Memo) {
  const size_t numPoss = possibilities.size();
  std::vector<ExpectimaxEvalResult> results(numPoss);
  if (numPoss == 0
      || lastSeenPiece == nullptr
      || evalContext == nullptr
      || pieceRangeContextLookup == nullptr) {
    return results;
  }

  const ExpPhysicsLookup pl = buildExpPhysicsLookup(pieceRangeContextLookup);
  const float rhoRoot = leafInterpRho(evalContext->pieceRangeContext.max5TapHeight);
  const float lamRoot =
      computeProductionLambda(rootState.level, hasNextBox, evalContext->aggressionLevel);
  const AiMode origAiMode = evalContext->aiMode;
  const bool lineoutAt29 = evalContext->lineoutAt29;
  const AggressionLevel aggro = evalContext->aggressionLevel;
  const int lastSeenIdx = lastSeenPiece->index;

  // Stage 0a: deduplicate identical resulting (board, lines, level) states first using a flat
  // intrusive hash table so we allocate zero per-bucket vectors and evaluate leafValue_1 at most
  // once per unique state.
  size_t hashSize = 16;
  while (hashSize < numPoss * 2) {
    hashSize <<= 1;
  }
  const size_t hashMask = hashSize - 1;
  std::vector<int> hashHead(hashSize, -1);
  std::vector<int> possToGroup(numPoss, 0);
  std::vector<UniqueRootGroup> groups;
  groups.reserve(numPoss);

  for (size_t i = 0; i < numPoss; ++i) {
    const Possibility &p = possibilities[i];
    const size_t slot = static_cast<size_t>(hashResultingState16(p.resultingState)) & hashMask;
    int gIdx = -1;
    for (int cur = hashHead[slot]; cur >= 0; cur = groups[static_cast<size_t>(cur)].nextSameHash) {
      if (sameResultingState16(
              possibilities[static_cast<size_t>(groups[static_cast<size_t>(cur)].repIndex)]
                  .resultingState,
              p.resultingState)) {
        gIdx = cur;
        break;
      }
    }
    const float effImm = p.immediateReward + p.tiebreakBias;
    if (gIdx < 0) {
      gIdx = static_cast<int>(groups.size());
      UniqueRootGroup g;
      g.repIndex = static_cast<int>(i);
      g.nextSameHash = hashHead[slot];
      g.bestImmReward = effImm;
      hashHead[slot] = gIdx;
      groups.push_back(g);
    } else if (effImm > groups[static_cast<size_t>(gIdx)].bestImmReward) {
      groups[static_cast<size_t>(gIdx)].bestImmReward = effImm;
      groups[static_cast<size_t>(gIdx)].repIndex = static_cast<int>(i);
    }
    possToGroup[i] = gIdx;
  }

  if (forcedEvalIndices != nullptr) {
    for (int idx : *forcedEvalIndices) {
      if (idx >= 0 && idx < static_cast<int>(numPoss)) {
        groups[static_cast<size_t>(possToGroup[static_cast<size_t>(idx)])].forced = true;
      }
    }
  }

  // Stage 0b: evaluate leafValue_1 once per unique group (consulting externalStage0Memo if
  // provided, e.g. from DAS penalty buckets) with periodic cancel checks and live timing.
  const auto t0Start = std::chrono::steady_clock::now();
  int newLeafEvals = 0;
  for (size_t gIdx = 0; gIdx < groups.size(); ++gIdx) {
    if ((gIdx & 15U) == 0U && isExpCancelled(cfg)) {
      return results;
    }
    UniqueRootGroup &g = groups[gIdx];
    const GameState &st = possibilities[static_cast<size_t>(g.repIndex)].resultingState;
    bool hit = false;
    const LeafEvalSA sa = evalStateLeafSA(st, lastSeenIdx, origAiMode, lineoutAt29, evalContext,
                                          pieceRangeContextLookup, externalStage0Memo, &hit);
    if (!hit) {
      newLeafEvals++;
    }
    const float leafV = combineLeafSA(sa.survival, sa.advantage, lamRoot);
    g.futureVal = {leafV, sa.survival, sa.advantage};
    g.stage0BestTotal = g.bestImmReward + leafV;
    g.deepestStage = 0;
    g.naturalDeepestStage = 0;
  }
  const double t0Ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0Start).count();
  const double msPerLeafEval =
      (newLeafEvals >= 8) ? std::max(0.0005, t0Ms / static_cast<double>(newLeafEvals)) : 0.002;

  for (size_t i = 0; i < numPoss; ++i) {
    const Possibility &p = possibilities[i];
    const UniqueRootGroup &g = groups[static_cast<size_t>(possToGroup[i])];
    ExpectimaxEvalResult &res = results[i];
    res.immediateReward = p.immediateReward;
    res.shallowScore = p.immediateReward + p.tiebreakBias + g.futureVal.v;
    res.totalScore = res.shallowScore;
    res.survivalChance = g.futureVal.s;
    res.advantageTeq = p.immediateReward + g.futureVal.a;
    res.lambdaRoot = lamRoot;
    res.evaluatedStage = 0;
  }

  if (cfg.depth <= 0 || groups.empty() || isExpCancelledOrExpired(cfg)) {
    return results;
  }

  // Sort unique groups descending by Stage-0 best total score.
  std::vector<int> rankedGroups(groups.size());
  for (size_t i = 0; i < groups.size(); ++i) {
    rankedGroups[i] = static_cast<int>(i);
  }
  std::stable_sort(rankedGroups.begin(), rankedGroups.end(), [&](int a, int b) {
    return groups[static_cast<size_t>(a)].stage0BestTotal
           > groups[static_cast<size_t>(b)].stage0BestTotal;
  });

  // Select Stage-1 candidates: top b1 unique groups (natural) plus any forced groups.
  std::vector<int> s1Groups;
  s1Groups.reserve(static_cast<size_t>(std::min(static_cast<int>(groups.size()), cfg.b1 + 2)));
  std::vector<uint8_t> inS1(groups.size(), 0);
  const int topB1 = std::min(static_cast<int>(rankedGroups.size()), std::max(1, cfg.b1));
  for (int i = 0; i < topB1; ++i) {
    const int gIdx = rankedGroups[static_cast<size_t>(i)];
    s1Groups.push_back(gIdx);
    inS1[static_cast<size_t>(gIdx)] = 1;
  }
  const int s1NaturalCount = static_cast<int>(s1Groups.size());
  for (int gIdx : rankedGroups) {
    if (groups[static_cast<size_t>(gIdx)].forced && !inS1[static_cast<size_t>(gIdx)]) {
      s1Groups.push_back(gIdx);
      inS1[static_cast<size_t>(gIdx)] = 1;
    }
  }

  const int n1 = static_cast<int>(s1Groups.size());
  const bool useParallel7T = cfg.parallel7T && n1 > 1;

  // Dynamic Stage-1 deadline check using measured Stage-0 msPerLeafEval.
  if (cfg.hasDeadline) {
    const double est1LeafEvals = static_cast<double>(n1) * (useParallel7T ? 34.0 : 161.0);
    const double est1Ms = std::max(useParallel7T ? 2.0 : 4.0, est1LeafEvals * msPerLeafEval);
    if (remainingDeadlineMs(cfg) < est1Ms * 1.15) {
      return results;
    }
  }

  // Top-down per-stage monotonicity shift: keeps completedStage exact (shift 0), preserves
  // within-stage gaps, and guarantees no lower-depth group can outrank a naturally promoted
  // deeper-stage finalist due to shallower-horizon optimism.
  auto commitResultsFromGroups = [&](int completedStage) {
    float stageShift[5] = {};
    float floorAbove = 1e30f;
    bool hasFloor = false;
    for (const UniqueRootGroup &g : groups) {
      if (g.naturalDeepestStage >= completedStage) {
        const float tot = g.bestImmReward + g.futureVal.v;
        if (!hasFloor || tot < floorAbove) {
          floorAbove = tot;
          hasFloor = true;
        }
      }
    }
    if (!hasFloor) {
      for (const UniqueRootGroup &g : groups) {
        if (g.deepestStage >= completedStage) {
          const float tot = g.bestImmReward + g.futureVal.v;
          if (!hasFloor || tot < floorAbove) {
            floorAbove = tot;
            hasFloor = true;
          }
        }
      }
    }

    for (int s = completedStage - 1; s >= 0; --s) {
      float maxAtS = -1e30f;
      float minNaturalAtS = 1e30f;
      bool hasAtS = false;
      bool hasNaturalAtS = false;
      for (const UniqueRootGroup &g : groups) {
        if (g.deepestStage == s) {
          const float tot = g.bestImmReward + g.futureVal.v;
          if (!hasAtS || tot > maxAtS) {
            maxAtS = tot;
            hasAtS = true;
          }
          if (g.naturalDeepestStage >= s && (!hasNaturalAtS || tot < minNaturalAtS)) {
            minNaturalAtS = tot;
            hasNaturalAtS = true;
          }
        }
      }
      const float minStageGap = 1e-3f;
      if (hasAtS && hasFloor && maxAtS > floorAbove - minStageGap) {
        // 1e-3f strictly survives %.4f wire rounding and -0.0005 Teq shift costs.
        stageShift[s] = (maxAtS - floorAbove) + minStageGap;
      }
      if (hasNaturalAtS) {
        const float shiftedMin = minNaturalAtS - stageShift[s];
        floorAbove = hasFloor ? std::min(floorAbove, shiftedMin) : shiftedMin;
        hasFloor = true;
      }
    }

    for (size_t i = 0; i < numPoss; ++i) {
      const UniqueRootGroup &g = groups[static_cast<size_t>(possToGroup[i])];
      const float shift = stageShift[g.deepestStage];
      ExpectimaxEvalResult &res = results[i];
      res.totalScore = res.immediateReward + possibilities[i].tiebreakBias + g.futureVal.v - shift;
      res.survivalChance = g.futureVal.s;
      res.advantageTeq = res.immediateReward + g.futureVal.a;
      res.evaluatedStage = g.deepestStage;
    }
  };

  const bool needCache1 = (cfg.depth >= 2);
  std::vector<Ply1Cache> caches1(needCache1 ? static_cast<size_t>(n1) : 0U);
  std::array<std::vector<ExpNodeVal>, 7> stage1ByPiece;
  for (auto &vec : stage1ByPiece) {
    vec.resize(static_cast<size_t>(n1));
  }

  const auto t1Start = std::chrono::steady_clock::now();
  runSevenSlices(useParallel7T, [&](int p1) {
    std::vector<LockPlacement> plVec;
    plVec.reserve(40);
    auto &outSlice = stage1ByPiece[static_cast<size_t>(p1)];
    for (int i = 0; i < n1; ++i) {
      if (isExpCancelledOrExpired(cfg)) {
        return;
      }
      const UniqueRootGroup &g = groups[static_cast<size_t>(s1Groups[static_cast<size_t>(i)])];
      const GameState &st0 = possibilities[static_cast<size_t>(g.repIndex)].resultingState;
      outSlice[static_cast<size_t>(i)] = runPureLeafExp1Slice(
          st0, p1, lastSeenIdx, rootState.level, rhoRoot, lamRoot, aggro, origAiMode, lineoutAt29,
          pl, plVec, needCache1 ? &caches1[static_cast<size_t>(i)] : nullptr);
    }
  });
  if (isExpCancelledOrExpired(cfg)) {
    return results;
  }
  const double t1Ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1Start).count();

  std::vector<std::pair<float, int>> stage1Rank(static_cast<size_t>(n1));
  for (int i = 0; i < n1; ++i) {
    UniqueRootGroup &g = groups[static_cast<size_t>(s1Groups[static_cast<size_t>(i)])];
    ExpNodeVal expV{};
    for (int p1 = 0; p1 < 7; ++p1) {
      const float w1 = nesPieceTransitionProb(lastSeenIdx, p1);
      const ExpNodeVal &sv = stage1ByPiece[static_cast<size_t>(p1)][static_cast<size_t>(i)];
      expV.v += w1 * sv.v;
      expV.s += w1 * sv.s;
      expV.a += w1 * sv.a;
    }
    g.futureVal = expV;
    g.deepestStage = 1;
    if (i < s1NaturalCount) {
      g.naturalDeepestStage = 1;
    }
    stage1Rank[static_cast<size_t>(i)] = {g.bestImmReward + expV.v, i};
  }
  std::stable_sort(stage1Rank.begin(), stage1Rank.end(),
                   [](const std::pair<float, int> &a, const std::pair<float, int> &b) {
                     return a.first > b.first;
                   });
  commitResultsFromGroups(1);

  if (cfg.depth <= 1 || n1 <= 1) {
    return results;
  }

  // Build Stage-2 finalist list (top b2 natural from Stage 1 + any forced groups).
  std::vector<int> s2Pos;
  s2Pos.reserve(static_cast<size_t>(std::min(n1, cfg.b2 + 2)));
  std::vector<uint8_t> inS2(static_cast<size_t>(n1), 0);
  const int topB2 = std::min(n1, std::max(1, cfg.b2));
  for (int k = 0; k < topB2; ++k) {
    const int i1 = stage1Rank[static_cast<size_t>(k)].second;
    s2Pos.push_back(i1);
    inS2[static_cast<size_t>(i1)] = 1;
  }
  const int s2NaturalCount = static_cast<int>(s2Pos.size());
  for (int k = topB2; k < n1; ++k) {
    const int i1 = stage1Rank[static_cast<size_t>(k)].second;
    if (groups[static_cast<size_t>(s1Groups[static_cast<size_t>(i1)])].forced
        && !inS2[static_cast<size_t>(i1)]) {
      s2Pos.push_back(i1);
      inS2[static_cast<size_t>(i1)] = 1;
    }
  }
  const int n2 = static_cast<int>(s2Pos.size());
  if (n2 <= 1) {
    return results;
  }

  const double est2Ms = std::max(
      8.0, t1Ms * (static_cast<double>(n2) / std::max(1, n1)) * (useParallel7T ? 4.8 : 6.2));
  if (cfg.hasDeadline && remainingDeadlineMs(cfg) < est2Ms * 1.15) {
    return results;
  }

  const int plannedN3 = std::min(n2, std::max(1, cfg.b3));
  const double est3FromT1Ms = est2Ms * (static_cast<double>(plannedN3) / std::max(1, n2)) * 5.8;
  const bool mayRunStage3 =
      (cfg.depth >= 3)
      && (!cfg.hasDeadline || remainingDeadlineMs(cfg) >= (est2Ms + est3FromT1Ms) * 1.05);
  std::vector<Ply2Cache> caches2(mayRunStage3 ? static_cast<size_t>(n2) : 0U);
  std::array<std::vector<ExpNodeVal>, 7> stage2ByPiece;
  for (auto &vec : stage2ByPiece) {
    vec.resize(static_cast<size_t>(n2));
  }

  // Single-threaded path shares one TT across p1 = 0..6; 7T path uses stack-local TT per thread.
  std::unordered_map<uint64_t, Exp1MemoEntry> sharedTT;
  if (!useParallel7T) {
    sharedTT.reserve(static_cast<size_t>(std::max(64, n2 * 16)));
  }

  const auto t2Start = std::chrono::steady_clock::now();
  runSevenSlices(useParallel7T, [&](int p1) {
    std::vector<LockPlacement> plVec;
    plVec.reserve(40);
    std::unordered_map<uint64_t, Exp1MemoEntry> threadTT;
    std::unordered_map<uint64_t, Exp1MemoEntry> *tt = &sharedTT;
    if (useParallel7T) {
      threadTT.reserve(static_cast<size_t>(std::max(32, n2 * 4)));
      tt = &threadTT;
    }
    auto &outSlice = stage2ByPiece[static_cast<size_t>(p1)];
    for (int k = 0; k < n2; ++k) {
      if (isExpCancelledOrExpired(cfg)) {
        return;
      }
      const int i1 = s2Pos[static_cast<size_t>(k)];
      outSlice[static_cast<size_t>(k)] =
          runPureLeafExp2Slice(caches1[static_cast<size_t>(i1)], p1, rootState.level, rhoRoot,
                               lamRoot, aggro, origAiMode, lineoutAt29, pl, plVec,
                               mayRunStage3 ? &caches2[static_cast<size_t>(k)] : nullptr, tt, cfg);
    }
  });
  if (isExpCancelledOrExpired(cfg)) {
    return results;
  }
  const double t2Ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t2Start).count();

  std::vector<std::pair<float, int>> stage2Rank(static_cast<size_t>(n2));
  for (int k = 0; k < n2; ++k) {
    const int i1 = s2Pos[static_cast<size_t>(k)];
    UniqueRootGroup &g = groups[static_cast<size_t>(s1Groups[static_cast<size_t>(i1)])];
    ExpNodeVal expV{};
    for (int p1 = 0; p1 < 7; ++p1) {
      const float w1 = nesPieceTransitionProb(lastSeenIdx, p1);
      const ExpNodeVal &sv = stage2ByPiece[static_cast<size_t>(p1)][static_cast<size_t>(k)];
      expV.v += w1 * sv.v;
      expV.s += w1 * sv.s;
      expV.a += w1 * sv.a;
    }
    g.futureVal = expV;
    g.deepestStage = 2;
    if (k < s2NaturalCount) {
      g.naturalDeepestStage = 2;
    }
    stage2Rank[static_cast<size_t>(k)] = {g.bestImmReward + expV.v, k};
  }
  std::stable_sort(stage2Rank.begin(), stage2Rank.end(),
                   [](const std::pair<float, int> &a, const std::pair<float, int> &b) {
                     return a.first > b.first;
                   });
  commitResultsFromGroups(2);

  if (!mayRunStage3 || cfg.depth <= 2) {
    return results;
  }

  // Build Stage-3 finalist list (top b3 natural from Stage 2 + any forced groups).
  std::vector<int> s3Pos;
  s3Pos.reserve(static_cast<size_t>(std::min(n2, cfg.b3 + 2)));
  std::vector<uint8_t> inS3(static_cast<size_t>(n2), 0);
  const int topB3 = std::min(n2, std::max(1, cfg.b3));
  for (int m = 0; m < topB3; ++m) {
    const int k2 = stage2Rank[static_cast<size_t>(m)].second;
    s3Pos.push_back(k2);
    inS3[static_cast<size_t>(k2)] = 1;
  }
  const int s3NaturalCount = static_cast<int>(s3Pos.size());
  for (int m = topB3; m < n2; ++m) {
    const int k2 = stage2Rank[static_cast<size_t>(m)].second;
    const int i1 = s2Pos[static_cast<size_t>(k2)];
    if (groups[static_cast<size_t>(s1Groups[static_cast<size_t>(i1)])].forced
        && !inS3[static_cast<size_t>(k2)]) {
      s3Pos.push_back(k2);
      inS3[static_cast<size_t>(k2)] = 1;
    }
  }
  const int n3 = static_cast<int>(s3Pos.size());
  if (n3 <= 1) {
    return results;
  }

  const double est3Ms = std::max(12.0, t2Ms * (static_cast<double>(n3) / std::max(1, n2)) * 5.8);
  if (cfg.hasDeadline && remainingDeadlineMs(cfg) < est3Ms * 1.15) {
    return results;
  }

  const int plannedN4 = std::min(n3, std::max(1, cfg.b4));
  const double est4FromT2Ms = est3Ms * (static_cast<double>(plannedN4) / std::max(1, n3)) * 6.2;
  const bool mayRunStage4 =
      (cfg.depth >= 4)
      && (!cfg.hasDeadline || remainingDeadlineMs(cfg) >= (est3Ms + est4FromT2Ms) * 1.05);
  std::vector<Ply3Cache> caches3(mayRunStage4 ? static_cast<size_t>(n3) : 0U);
  std::array<std::vector<ExpNodeVal>, 7> stage3ByPiece;
  for (auto &vec : stage3ByPiece) {
    vec.resize(static_cast<size_t>(n3));
  }

  if (!useParallel7T) {
    sharedTT.reserve(sharedTT.size() + static_cast<size_t>(std::max(128, n3 * 64)));
  }

  const auto t3Start = std::chrono::steady_clock::now();
  runSevenSlices(useParallel7T, [&](int p1) {
    std::vector<LockPlacement> plVec;
    plVec.reserve(40);
    std::unordered_map<uint64_t, Exp1MemoEntry> threadTT;
    std::unordered_map<uint64_t, Exp1MemoEntry> *tt = &sharedTT;
    if (useParallel7T) {
      threadTT.reserve(static_cast<size_t>(std::max(64, n3 * 16)));
      tt = &threadTT;
    }
    auto &outSlice = stage3ByPiece[static_cast<size_t>(p1)];
    for (int m = 0; m < n3; ++m) {
      if (isExpCancelledOrExpired(cfg)) {
        return;
      }
      const int k2 = s3Pos[static_cast<size_t>(m)];
      const int i1 = s2Pos[static_cast<size_t>(k2)];
      outSlice[static_cast<size_t>(m)] = runPureLeafExp3Slice(
          caches1[static_cast<size_t>(i1)], caches2[static_cast<size_t>(k2)], p1, rootState.level,
          rhoRoot, lamRoot, aggro, origAiMode, lineoutAt29, pl, plVec,
          mayRunStage4 ? &caches3[static_cast<size_t>(m)] : nullptr, tt, cfg);
    }
  });
  if (isExpCancelledOrExpired(cfg)) {
    return results;
  }
  const double t3Ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t3Start).count();

  std::vector<std::pair<float, int>> stage3Rank(static_cast<size_t>(n3));
  for (int m = 0; m < n3; ++m) {
    const int k2 = s3Pos[static_cast<size_t>(m)];
    const int i1 = s2Pos[static_cast<size_t>(k2)];
    UniqueRootGroup &g = groups[static_cast<size_t>(s1Groups[static_cast<size_t>(i1)])];
    ExpNodeVal expV{};
    for (int p1 = 0; p1 < 7; ++p1) {
      const float w1 = nesPieceTransitionProb(lastSeenIdx, p1);
      const ExpNodeVal &sv = stage3ByPiece[static_cast<size_t>(p1)][static_cast<size_t>(m)];
      expV.v += w1 * sv.v;
      expV.s += w1 * sv.s;
      expV.a += w1 * sv.a;
    }
    g.futureVal = expV;
    g.deepestStage = 3;
    if (m < s3NaturalCount) {
      g.naturalDeepestStage = 3;
    }
    stage3Rank[static_cast<size_t>(m)] = {g.bestImmReward + expV.v, m};
  }
  std::stable_sort(stage3Rank.begin(), stage3Rank.end(),
                   [](const std::pair<float, int> &a, const std::pair<float, int> &b) {
                     return a.first > b.first;
                   });
  commitResultsFromGroups(3);

  if (!mayRunStage4 || cfg.depth <= 3) {
    return results;
  }

  // Stage 4 finalists (7-thread NNB precompute).
  std::vector<int> s4Pos;
  s4Pos.reserve(static_cast<size_t>(std::min(n3, cfg.b4 + 2)));
  std::vector<uint8_t> inS4(static_cast<size_t>(n3), 0);
  const int topB4 = std::min(n3, std::max(1, cfg.b4));
  for (int q = 0; q < topB4; ++q) {
    const int m3 = stage3Rank[static_cast<size_t>(q)].second;
    s4Pos.push_back(m3);
    inS4[static_cast<size_t>(m3)] = 1;
  }
  const int s4NaturalCount = static_cast<int>(s4Pos.size());
  for (int q = topB4; q < n3; ++q) {
    const int m3 = stage3Rank[static_cast<size_t>(q)].second;
    const int k2 = s3Pos[static_cast<size_t>(m3)];
    const int i1 = s2Pos[static_cast<size_t>(k2)];
    if (groups[static_cast<size_t>(s1Groups[static_cast<size_t>(i1)])].forced
        && !inS4[static_cast<size_t>(m3)]) {
      s4Pos.push_back(m3);
      inS4[static_cast<size_t>(m3)] = 1;
    }
  }
  const int n4 = static_cast<int>(s4Pos.size());
  if (n4 <= 1) {
    return results;
  }

  if (cfg.hasDeadline) {
    const double est4Ms = std::max(18.0, t3Ms * (static_cast<double>(n4) / std::max(1, n3)) * 6.2);
    if (remainingDeadlineMs(cfg) < est4Ms * 1.15) {
      return results;
    }
  }

  if (!useParallel7T) {
    sharedTT.reserve(sharedTT.size() + static_cast<size_t>(std::max(256, n4 * 256)));
  }

  std::array<std::vector<ExpNodeVal>, 7> stage4ByPiece;
  for (auto &vec : stage4ByPiece) {
    vec.resize(static_cast<size_t>(n4));
  }
  runSevenSlices(useParallel7T, [&](int p1) {
    std::vector<LockPlacement> plVec;
    plVec.reserve(40);
    std::unordered_map<uint64_t, Exp1MemoEntry> threadTT;
    std::unordered_map<uint64_t, Exp1MemoEntry> *tt = &sharedTT;
    if (useParallel7T) {
      threadTT.reserve(static_cast<size_t>(std::max(128, n4 * 64)));
      tt = &threadTT;
    }
    auto &outSlice = stage4ByPiece[static_cast<size_t>(p1)];
    for (int q = 0; q < n4; ++q) {
      if (isExpCancelledOrExpired(cfg)) {
        return;
      }
      const int m3 = s4Pos[static_cast<size_t>(q)];
      const int k2 = s3Pos[static_cast<size_t>(m3)];
      const int i1 = s2Pos[static_cast<size_t>(k2)];
      outSlice[static_cast<size_t>(q)] =
          runPureLeafExp4Slice(caches1[static_cast<size_t>(i1)], caches2[static_cast<size_t>(k2)],
                               caches3[static_cast<size_t>(m3)], p1, rootState.level, rhoRoot,
                               lamRoot, aggro, origAiMode, lineoutAt29, pl, plVec, tt, cfg);
    }
  });
  if (isExpCancelledOrExpired(cfg)) {
    return results;
  }

  for (int q = 0; q < n4; ++q) {
    const int m3 = s4Pos[static_cast<size_t>(q)];
    const int k2 = s3Pos[static_cast<size_t>(m3)];
    const int i1 = s2Pos[static_cast<size_t>(k2)];
    UniqueRootGroup &g = groups[static_cast<size_t>(s1Groups[static_cast<size_t>(i1)])];
    ExpNodeVal expV{};
    for (int p1 = 0; p1 < 7; ++p1) {
      const float w1 = nesPieceTransitionProb(lastSeenIdx, p1);
      const ExpNodeVal &sv = stage4ByPiece[static_cast<size_t>(p1)][static_cast<size_t>(q)];
      expV.v += w1 * sv.v;
      expV.s += w1 * sv.s;
      expV.a += w1 * sv.a;
    }
    g.futureVal = expV;
    g.deepestStage = 4;
    if (q < s4NaturalCount) {
      g.naturalDeepestStage = 4;
    }
  }
  commitResultsFromGroups(4);

  return results;
}

void buildLeafPreviewPlayouts(const GameState &resultingState, float immediateReward,
                              float shallowScore, int lastSeenPieceIdx, int rootLevel,
                              int previewLength, const EvalContext *evalContext,
                              const PieceRangeContext pieceRangeContextLookup[4], bool hasNextBox,
                              OUT PlayoutData outPlayouts[7], const ExpectimaxConfig *cfg) {
  if (previewLength <= 0
      || evalContext == nullptr
      || pieceRangeContextLookup == nullptr
      || (cfg != nullptr && isExpCancelledOrExpired(*cfg))) {
    PlayoutData base{};
    base.totalScore = shallowScore;
    std::memcpy(base.resultingBoard, resultingState.board, sizeof(base.resultingBoard));
    for (int i = 0; i < 7; ++i) {
      outPlayouts[i] = base;
    }
    return;
  }

  const ExpPhysicsLookup pl = buildExpPhysicsLookup(pieceRangeContextLookup);
  const float rhoRoot = leafInterpRho(evalContext->pieceRangeContext.max5TapHeight);
  const float lamRoot =
      computeProductionLambda(rootLevel, hasNextBox, evalContext->aggressionLevel);
  const AiMode origAiMode = evalContext->aiMode;
  const bool lineoutAt29 = evalContext->lineoutAt29;
  const AggressionLevel aggro = evalContext->aggressionLevel;
  const int steps = std::min(previewLength, 6);

  const uint8_t *seqTable = (lastSeenPieceIdx >= 0 && lastSeenPieceIdx < 7)
                                ? canonicalPieceSequencesForLastPiece[lastSeenPieceIdx]
                                : canonicalSequencesNoLastPieceKnown;

  // Memoize step 0 by piece index across the 7 traces to avoid duplicate root-step NN evals.
  struct Step0Memo {
    bool computed = false;
    bool alive = false;
    bool crossed = false;
    ExpNodeVal best{};
    float bestRew = 0.0f;
    LockPlacement bestLp{};
    GameState nextGs{};
  };
  Step0Memo step0Cache[7];

  std::vector<LockPlacement> placements;
  placements.reserve(40);
  PlayoutData traces[7];

  for (int t = 0; t < 7; ++t) {
    const uint8_t *seq = seqTable + t * SEQUENCE_LENGTH;
    GameState gs = resultingState;
    float totalRew = immediateReward;
    float finalScore = immediateReward;
    PlayoutData pd{};
    pd.placements.reserve(static_cast<size_t>(steps));

    bool terminated = false;
    for (int step = 0; step < steps; ++step) {
      if (cfg != nullptr && isExpCancelledOrExpired(*cfg)) {
        const ExpNodeVal nv = evalLeafNode(gs, step == 0 ? lastSeenPieceIdx : seq[step - 1],
                                           origAiMode, lineoutAt29, pl, lamRoot);
        finalScore = totalRew + nv.v;
        terminated = true;
        break;
      }
      if ((origAiMode != LINEOUT && getAiMode(gs, pl.prc) == LINEOUT)
          || (lineoutAt29 && gs.lines >= 230)) {
        const ExpNodeVal nv = evalLeafNode(gs, step == 0 ? lastSeenPieceIdx : seq[step - 1],
                                           origAiMode, lineoutAt29, pl, lamRoot);
        finalScore = totalRew + nv.v;
        terminated = true;
        break;
      }

      const int pieceIdx = seq[step];
      ExpNodeVal best{};
      float bestRew = 0.0f;
      LockPlacement bestLp{};
      GameState nextGs{};
      bool crossed = false;
      bool alive = false;
      if (step == 0 && pieceIdx >= 0 && pieceIdx < 7) {
        Step0Memo &m = step0Cache[pieceIdx];
        if (!m.computed) {
          m.alive = evalPureLeafBestMove(gs, pieceIdx, rootLevel, rhoRoot, lamRoot, aggro,
                                         origAiMode, lineoutAt29, pl, placements, m.best, m.bestRew,
                                         &m.nextGs, &m.crossed, &m.bestLp);
          m.computed = true;
        }
        alive = m.alive;
        best = m.best;
        bestRew = m.bestRew;
        bestLp = m.bestLp;
        nextGs = m.nextGs;
        crossed = m.crossed;
      } else {
        alive = evalPureLeafBestMove(gs, pieceIdx, rootLevel, rhoRoot, lamRoot, aggro, origAiMode,
                                     lineoutAt29, pl, placements, best, bestRew, &nextGs, &crossed,
                                     &bestLp);
      }
      if (!alive) {
        finalScore = totalRew;
        terminated = true;
        break;
      }
      pd.pieceSequence.push_back(getPieceChar(pieceIdx));
      pd.placements.push_back({bestLp.x, bestLp.y, bestLp.rotationIndex});
      totalRew += bestRew;
      gs = nextGs;
      if (step == steps - 1 || crossed) {
        finalScore = totalRew + (best.v - bestRew);
        terminated = true;
        break;
      }
    }
    if (!terminated) {
      const ExpNodeVal nv = evalLeafNode(gs, seq[steps - 1], origAiMode, lineoutAt29, pl, lamRoot);
      finalScore = totalRew + nv.v;
    }
    pd.totalScore = finalScore;
    std::memcpy(pd.resultingBoard, gs.board, sizeof(pd.resultingBoard));
    traces[t] = std::move(pd);
  }

  std::stable_sort(traces, traces + 7, [](const PlayoutData &a, const PlayoutData &b) {
    return a.totalScore > b.totalScore;
  });
  for (int i = 0; i < 7; ++i) {
    outPlayouts[i] = std::move(traces[i]);
  }
}
