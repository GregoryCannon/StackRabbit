// Phase 2 Step 2.3: Paired 2x2 causal factorial ablation, playout-depth sweep, and lambda
// calibration harness on seed = 30,000,000 across all 11 speed/level regimes (src/ untouched).
//
// Arms:
//   - prod       : (Old fastEval Policy,  Old fastEval Leaf)
//   - fp_oldleaf : (New fastPolicy_1,     Old fastEval Leaf)
//   - oldfp_mlp  : (Old fastEval Policy,  New leafValue_1)
//   - both       : (New fastPolicy_1,     New leafValue_1)
//
// Compile:
//   clang++ -O3 -std=c++20 -Wall -Wextra -Werror -pthread \
//     -Isrc/backend -Isrc/data -Iexperimental/das_tablebase \
//     experimental/cpp_distill/bench_distill_ablation.cpp \
//     -o build/cpp_distill/bench_distill_ablation

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-parameter"
#pragma clang diagnostic ignored "-Wunused-variable"
#pragma clang diagnostic ignored "-Wsign-compare"
#pragma clang diagnostic ignored "-Wmissing-field-initializers"
#pragma clang diagnostic ignored "-Wignored-qualifiers"
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wunused-variable"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#pragma GCC diagnostic ignored "-Wignored-qualifiers"
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
#include "../das_tablebase/eval_adapter.hpp"
#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

#include "fast_policy_model.hpp"
#include "leaf_value_model.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

enum class ArmKind { Prod, FpOldLeaf, OldFpMlp, Both, FpOnly, MlpRollout };

struct RegimeSpec {
  const char *name;
  const char *timeline;
  int startLevel;
  int maxLines;
  bool stationaryLevel;
  bool hasNextBox;
  AggressionLevel aggro;
};

enum class LambdaMode { Legacy, Flat, RemExact };

struct SearchConfig {
  std::string name;
  int playoutCount = 49;
  int playoutLength = 2;
  int pruningBreadth = 20; // >=0 legacy, -1 tournament, -2 pure leafValue expectimax
  int expDepth = 1;        // 1 = exp1, 2 = exp2, 3 = exp3, 4 = exp4
  int expB1 = 12;          // root candidates evaluated with 7-piece exp1
  int expB2 = 4;           // finalists expanded with 7x7 exp2 (reusing ply-1 states)
  int expB3 = 2;           // finalists expanded with 7x7x7 exp3 (reusing ply-2 states)
  int expB4 = 2;           // finalists expanded with 7^4 exp4 (reusing ply-3 states)
  int moveThreads = 1;     // 1 = single-threaded per move; 7 = p1-parallel expectimax across 7 threads
  float expMargin2 = -1.0f; // >=0 enables adaptive Stage 2 within margin of Stage-1 leader
  float expMargin3 = -1.0f; // >=0 enables adaptive Stage 3 within margin of Stage-2 leader
  LambdaMode lambdaMode = LambdaMode::Legacy;
  float lambdaScale = 1.0f;
  float lambdaOverride = -1.0f;
  float lambdaL6 = 10.8684f;
  float lambdaL10 = 10.8684f;
  float lambdaL14 = 10.8684f;
  float remScale = 1.0f;
  float ksBonus = 0.0f;
  float lambdaFloor = 0.5f;
  float lambdaCeil = 1000.0f;
  bool noTaper = false;
  bool noVClamp = false;
  bool fix230Clear = false;
  bool useExpTT = true;
  float lcbZ = 0.0f; // 0 = pure mean in tournament; >0 = LCB pessimism
  int screenCap = 0; // 0 = score all root possibilities with leafValue_1; >0 = pre-screen top K
};

struct GameMetrics {
  double score = 0.0;
  int lines = 0;
  int pieces = 0;
  int tetrises = 0;
  int totalCleared = 0;
  bool survivedGoal = false;
  double msTotal = 0.0;
  std::vector<float> moveMs;
};

struct PhysicsLookup {
  PieceRangeContext prc[4];
  distill::LeafPhysicsContext leaf[4];
  distill::FastPolicyWeights fpW[4];
};

static inline int nesPointsForClear(int linesCleared, int levelAfter) noexcept {
  static constexpr int kBase[5] = {0, 40, 100, 300, 1200};
  if (linesCleared < 1 || linesCleared > 4) return 0;
  return kBase[linesCleared] * (levelAfter + 1);
}

static inline int prcIndexForLevel(int level) noexcept {
  return isGravityDoubled(level) ? 0 : getGravity(level);
}

static inline distill::LeafPhysicsContext prcToLeafPhysics(const PieceRangeContext &prc) noexcept {
  distill::LeafPhysicsContext out{};
  for (int c = 0; c < 7; ++c) out.maxLeft5[c] = prc.maxAccessibleLeft5Surface[c];
  for (int c = 0; c < 5; ++c) out.maxRight4[c] = prc.maxAccessibleRightSurface[5 + c];
  for (int c = 0; c < 5; ++c) out.maxLeftL[c] = prc.maxAccessibleLeftLPieceSurface[c];
  out.max5TapHeight = prc.max5TapHeight;
  out.max4TapHeight = prc.max4TapHeight;
  return out;
}

static PhysicsLookup buildPhysicsLookup(const char *timeline,
                                        const distill::FastPolicyModel *fpModel) {
  PhysicsLookup pl{};
  pl.prc[0] = getPieceRangeContext(timeline, 1, /*gravityDoubled=*/true);
  pl.prc[1] = getPieceRangeContext(timeline, 1, /*gravityDoubled=*/false);
  pl.prc[2] = getPieceRangeContext(timeline, 2, /*gravityDoubled=*/false);
  pl.prc[3] = getPieceRangeContext(timeline, 3, /*gravityDoubled=*/false);
  for (int i = 0; i < 4; ++i) {
    pl.leaf[i] = prcToLeafPhysics(pl.prc[i]);
    if (fpModel != nullptr && fpModel->loaded) {
      pl.fpW[i] = fpModel->weightsForContext(pl.leaf[i]);
    }
  }
  return pl;
}

// Piecewise-linear equilibrium Teq/4L rate rho(max5) calibrated in Step 1.1.
static inline float interpRho(int max5) noexcept {
  static constexpr float r6 = 0.5534f;
  static constexpr float r10 = 0.7560f;
  static constexpr float r14 = 0.8507f;
  if (max5 <= 6) return r6;
  if (max5 >= 14) return r14;
  if (max5 <= 10) {
    const float t = static_cast<float>(max5 - 6) * 0.25f;
    return (1.0f - t) * r6 + t * r10;
  }
  const float t = static_cast<float>(max5 - 10) * 0.25f;
  return (1.0f - t) * r10 + t * r14;
}

// Exact expected remaining game value (in rootLevel Tetrises) from (rootLines, rootLevel) to
// line 230, stepping via getLevelAfterLineClears so Level 18 (130), Level 19 (140), etc. are exact.
static inline float computeRemExactTeq(int rootLines, int rootLevel,
                                       const PhysicsLookup &pl) noexcept {
  if (rootLines >= 230) return 0.0f;
  const float rootMult = static_cast<float>(rootLevel + 1);
  float totalTeq = 0.0f;
  int lvl = rootLevel;
  for (int line = rootLines; line < 230; ++line) {
    const int postLvl = getLevelAfterLineClears(lvl, line, 1);
    const int pIdx = prcIndexForLevel(lvl);
    const float rho = interpRho(pl.prc[pIdx].max5TapHeight);
    totalTeq += (rho * 0.25f) * (static_cast<float>(postLvl + 1) / rootMult);
    lvl = postLvl;
  }
  return totalTeq;
}

static inline float interpTriLambda(int max5, float l6, float l10, float l14) noexcept {
  if (max5 <= 6) return l6;
  if (max5 >= 14) return l14;
  if (max5 <= 10) {
    const float t = static_cast<float>(max5 - 6) * 0.25f;
    return (1.0f - t) * l6 + t * l10;
  }
  const float t = static_cast<float>(max5 - 10) * 0.25f;
  return (1.0f - t) * l10 + t * l14;
}

// Baseline death price lambda(max5, lines, level) scaled by AggressionLevel.
static inline float computeRootLambda(int rootMax5, int rootLines, int rootLevel,
                                      bool lineoutAt29, bool stationaryLevel,
                                      AggressionLevel aggro, const PhysicsLookup &pl,
                                      const SearchConfig &cfg) noexcept {
  float lam = cfg.lambdaOverride;
  if (lam < 0.0f) {
    if (cfg.lambdaMode == LambdaMode::Flat) {
      lam = interpTriLambda(rootMax5, cfg.lambdaL6, cfg.lambdaL10, cfg.lambdaL14);
    } else if (cfg.lambdaMode == LambdaMode::RemExact && lineoutAt29 && !stationaryLevel) {
      const float remTeq = computeRemExactTeq(rootLines, rootLevel, pl);
      lam = cfg.remScale * (remTeq + cfg.ksBonus);
    } else {
      lam = interpTriLambda(rootMax5, 10.8684f, 7.7823f, 9.2991f);
    }
    if (aggro == SAFE) lam *= 1.35f;
    else if (aggro == HYPER) lam *= 0.70f;
    lam *= cfg.lambdaScale;
    if (cfg.lambdaMode == LambdaMode::Legacy && lineoutAt29 && !stationaryLevel && !cfg.noTaper) {
      const float rem = static_cast<float>(std::max(0, 230 - rootLines));
      const float rho = interpRho(rootMax5);
      const float remCap = rem * (rho * 0.25f) + 1.5f;
      lam = std::min(lam, remCap);
    }
  }
  return std::clamp(lam, cfg.lambdaFloor, cfg.lambdaCeil);
}

// Step 0.5 raw Teq reward for clearing `lc` lines transitioning to `postLevel`,
// anchored to `rootLevel` and zero-drift equilibrium `rhoRoot`.
// When `fix230Clear` is enabled on lineoutAt29 non-stationary games, lines cleared past 230 do
// not incur stationary line-budget opportunity cost.
static inline float clearRewardTeq(int lc, int oldLines, int postLevel, int rootLevel,
                                   float rhoRoot, bool lineoutAt29, bool stationaryLevel,
                                   bool fix230Clear) noexcept {
  if (lc <= 0) return 0.0f;
  const float pts = static_cast<float>(nesPointsForClear(lc, postLevel));
  const float rootTet = 1200.0f * static_cast<float>(rootLevel + 1);
  int oppLines = lc;
  if (fix230Clear && lineoutAt29 && !stationaryLevel && (oldLines + lc) > 230) {
    oppLines = std::max(0, 230 - oldLines);
  }
  return (pts / rootTet) - (rhoRoot * 0.25f) * static_cast<float>(oppLines);
}

static inline float combineSA(float s, float a, float lamRoot, bool softFloor) noexcept {
  const float v = lamRoot * s + a;
  if (!softFloor) return std::max(0.0f, v);
  // Preserve survival ordering on deep-dig boards where lam*S + A <= 0 without ever scoring
  // an alive state below instant death (0.0f).
  return std::max(1e-3f * s, v);
}

static inline void boardToRows16(const unsigned int board[20], uint16_t out[20]) noexcept {
  for (int r = 0; r < 20; ++r) {
    out[r] = static_cast<uint16_t>(board[r] & 0x3FFU);
  }
}

// Evaluates leafValue_1 on `st`. When a pre-killscreen search crosses into killscreen LINEOUT
// (max5TapHeight < 4), keeps LINEOUT strictly isolated by evaluating under the pre-killscreen
// Level 28 LeafPhysicsContext (matching src/backend/playout.cpp:44-59).
static inline float evalLeafMlp(const GameState &st, int prevPiece, AiMode origAiMode,
                                const PhysicsLookup &pl, const distill::LeafValueMlp &mlp,
                                float lamRoot, bool lineoutAt29, bool stationaryLevel,
                                bool noVClamp, bool fix230Clear) noexcept {
  if (fix230Clear && lineoutAt29 && !stationaryLevel && st.lines >= 230) {
    return lamRoot;
  }
  const bool crossedIntoLineout =
      (origAiMode != LINEOUT && getAiMode(st, pl.prc) == LINEOUT);
  const int evalLevel = crossedIntoLineout ? 28 : st.level;
  const int pIdx = prcIndexForLevel(evalLevel);
  uint16_t rows[20];
  boardToRows16(st.board, rows);
  float s = 0.0f, a = 0.0f;
  mlp.evalSA(rows, pl.leaf[pIdx], prevPiece, s, a);
  return combineSA(s, a, lamRoot, noVClamp);
}

// Fast rollout move picker using production fastEval, fastPolicy_1, or leafValue_1 (oracle control).
static LockPlacement pickPlayoutMove(const GameState &gs, const EvalContext *ctx,
                                     const std::vector<LockPlacement> &placements,
                                     ArmKind arm, const PhysicsLookup &pl,
                                     const distill::LeafValueMlp *mlp, int rootLevel, float rhoRoot,
                                     float lamRoot, bool stationaryLevel, const SearchConfig &cfg) {
  const bool useNewPolicy = (arm == ArmKind::FpOldLeaf || arm == ArmKind::Both || arm == ArmKind::FpOnly);
  const bool useMlpPolicy = (arm == ArmKind::MlpRollout);
  if ((!useNewPolicy && !useMlpPolicy) || ctx->aiMode == LINEOUT || SHOULD_PLAY_PERFECT) {
    float bestScore = ctx->weights.deathCoef - 1.0f;
    LockPlacement best{};
    for (const auto &lp : placements) {
      GameState ns = advanceGameState(gs, lp, ctx);
      const float sc = fastEval(gs, ns, lp, ctx);
      if (sc > bestScore) {
        bestScore = sc;
        best = lp;
      }
    }
    return best;
  }
  if (useMlpPolicy) {
    // Fast raw piece-apply path (skips redundant updateSurfaceAndHoles) matching advanceGameState.
    const bool crossedLineoutAt29 =
        (ctx->aiMode != LINEOUT && getAiMode(gs, pl.prc) == LINEOUT);
    const int baseEvalLevel = crossedLineoutAt29 ? 28 : gs.level;
    const int basePIdx = prcIndexForLevel(baseEvalLevel);
    unsigned int tmpBoard[20];
    uint16_t rows16[20];
    float bestScore = -1e30f;
    LockPlacement best{};
    for (const auto &lp : placements) {
      const int lc = getNewBoardAndLinesCleared(gs.board, lp, tmpBoard);
      const int postLines = gs.lines + lc;
      const int postLevel =
          stationaryLevel ? rootLevel : getLevelAfterLineClears(gs.level, gs.lines, lc);
      float leafV = 0.0f;
      if (cfg.fix230Clear && ctx->lineoutAt29 && !stationaryLevel && postLines >= 230) {
        leafV = lamRoot;
      } else {
        int evalPIdx = basePIdx;
        if (!stationaryLevel && postLevel != gs.level) {
          const bool nowLineout =
              (ctx->aiMode != LINEOUT &&
               ((ALWAYS_LINEOUT_29 && postLines > 226) ||
                pl.prc[prcIndexForLevel(postLevel)].max5TapHeight < 4 || ALWAYS_LINEOUT));
          evalPIdx = prcIndexForLevel(nowLineout ? 28 : postLevel);
        }
        boardToRows16(tmpBoard, rows16);
        float s = 0.0f, a = 0.0f;
        mlp->evalSA(rows16, pl.leaf[evalPIdx], lp.piece->index, s, a);
        leafV = combineSA(s, a, lamRoot, cfg.noVClamp);
      }
      const float sc = clearRewardTeq(lc, gs.lines, postLevel, rootLevel, rhoRoot, ctx->lineoutAt29,
                                      stationaryLevel, cfg.fix230Clear) +
                       leafV;
      if (sc > bestScore) {
        bestScore = sc;
        best = lp;
      }
    }
    return best;
  }
  const int pIdx = prcIndexForLevel(gs.level);
  const distill::LeafPhysicsContext &lctx = pl.leaf[pIdx];
  const distill::FastPolicyWeights &fpW = pl.fpW[pIdx];
  alignas(32) float feat[distill::kFastPolicyDim];
  unsigned int tmpBoard[20];
  float bestScore = -1e30f;
  LockPlacement best{};
  for (const auto &lp : placements) {
    const int lc = getNewBoardAndLinesCleared(gs.board, lp, tmpBoard);
    distill::extractFastPolicyFeatures(tmpBoard, lc, lctx, fpW, feat);
    const float sc = fpW.dot(feat);
    if (sc > bestScore) {
      bestScore = sc;
      best = lp;
    }
  }
  return best;
}

// Runs one playout of length `playoutLength` starting from `startState` (after root 1-ply/2-ply move).
static float runDistillPlayout(GameState gs, const int pieceSeq[SEQUENCE_LENGTH], int playoutLength,
                               int lastPieceIdx, int rootLevel, float rhoRoot, float lamRoot,
                               AggressionLevel aggro, AiMode origAiMode, bool lineoutAt29,
                               ArmKind arm, bool useNewLeaf, const PhysicsLookup &pl,
                               const distill::LeafValueMlp *mlp, bool stationaryLevel,
                               const SearchConfig &cfg) {
  if (origAiMode != LINEOUT && getAiMode(gs, pl.prc) == LINEOUT) {
    if (useNewLeaf) {
      return evalLeafMlp(gs, lastPieceIdx, origAiMode, pl, *mlp, lamRoot, lineoutAt29,
                         stationaryLevel, cfg.noVClamp, cfg.fix230Clear);
    }
    GameState pre = gs;
    pre.level = 28;
    pre.lines = std::min(gs.lines, 226);
    EvalContext c = getEvalContext(pre, pl.prc, false, aggro);
    c.aiMode = origAiMode;
    c.weights = getWeights(origAiMode, false, aggro);
    c.shouldRewardLineClears = false;
    return fastEval(gs, gs, NO_PLACEMENT, &c);
  }

  float totalReward = 0.0f;
  std::vector<LockPlacement> placements;
  placements.reserve(40);

  for (int i = 0; i < playoutLength; ++i) {
    const EvalContext ctx = getEvalContext(gs, pl.prc, false, aggro);
    placements.clear();
    const Piece *piece = &PIECE_LIST[pieceSeq[i]];
    fastMoveSearch(gs, piece, ctx.pieceRangeContext.inputFrameTimeline, placements);
    if (placements.empty()) {
      return useNewLeaf ? totalReward : ctx.weights.deathCoef;
    }

    const LockPlacement bestMove = pickPlayoutMove(gs, &ctx, placements, arm, pl, mlp, rootLevel,
                                                   rhoRoot, lamRoot, stationaryLevel, cfg);
    GameState nextState = advanceGameState(gs, bestMove, &ctx);
    if (stationaryLevel) nextState.level = rootLevel;
    const int lc = nextState.lines - gs.lines;

    if (useNewLeaf) {
      totalReward += clearRewardTeq(lc, gs.lines, nextState.level, rootLevel, rhoRoot, lineoutAt29,
                                    stationaryLevel, cfg.fix230Clear);
    }

    const bool reachedLineout =
        (origAiMode != LINEOUT && getAiMode(nextState, pl.prc) == LINEOUT);
    if (i == playoutLength - 1 || reachedLineout) {
      if (useNewLeaf) {
        return totalReward + evalLeafMlp(nextState, piece->index, origAiMode, pl, *mlp, lamRoot,
                                         lineoutAt29, stationaryLevel, cfg.noVClamp,
                                         cfg.fix230Clear);
      }
      EvalContext leafCtx = ctx;
      if (leafCtx.aiMode != origAiMode) {
        leafCtx.aiMode = origAiMode;
        leafCtx.weights = getWeights(origAiMode, false, aggro);
        leafCtx.shouldRewardLineClears = (origAiMode == LINEOUT);
        nextState = advanceGameState(gs, bestMove, &leafCtx);
        if (stationaryLevel) nextState.level = rootLevel;
      }
      return totalReward + fastEval(gs, nextState, bestMove, &leafCtx);
    }

    if (!useNewLeaf) {
      FastEvalWeights rw = getWeights(origAiMode, false, aggro);
      totalReward += getLineClearFactor(lc, rw, origAiMode == LINEOUT, gs.lines, ctx.lineoutAt29);
    }
    gs = nextState;
  }
  return totalReward;
}

static float avgPlayoutsForPossibility(const Possibility &p, int lastPieceIdx, int playoutCount,
                                       int playoutLength, int seqOffset, int rootLevel,
                                       float rhoRoot, float lamRoot, AggressionLevel aggro,
                                       AiMode origAiMode, bool lineoutAt29, ArmKind arm,
                                       bool useNewLeaf, const PhysicsLookup &pl,
                                       const distill::LeafValueMlp *mlp, bool stationaryLevel,
                                       const SearchConfig &cfg, std::vector<float> *outSamples) {
  const int capped = std::min(playoutCount, CANONICAL_SEQUENCE_BATCH_SIZE - seqOffset);
  const int *lastPieceSeqs = (lastPieceIdx < 0)
                                 ? canonicalSequencesNoLastPieceKnown
                                 : canonicalPieceSequencesForLastPiece[lastPieceIdx];
  const bool useExhaustive =
      (seqOffset == 0) &&
      ((capped == 7 && playoutLength == 1) || (capped == 49 && playoutLength == 2) ||
       (capped == 343 && playoutLength == 3) || (capped == 2401 && playoutLength == 4));
  double sum = 0.0;
  for (int i = 0; i < capped; ++i) {
    const int *seq = useExhaustive
                         ? (exhaustivePieceSequences + i * EXHAUSTIVE_SEQUENCE_LENGTH)
                         : (lastPieceSeqs + (seqOffset + i) * SEQUENCE_LENGTH);
    const float v = runDistillPlayout(p.resultingState, seq, playoutLength, lastPieceIdx, rootLevel,
                                      rhoRoot, lamRoot, aggro, origAiMode, lineoutAt29, arm,
                                      useNewLeaf, pl, mlp, stationaryLevel, cfg);
    sum += static_cast<double>(v);
    if (outSamples != nullptr) outSamples->push_back(v);
  }
  return (capped > 0) ? static_cast<float>(sum / static_cast<double>(capped)) : 0.0f;
}

struct RootCand {
  Possibility poss;
  float immReward = 0.0f;
  float screenVal = 0.0f;
  double sum = 0.0;
  double sumSq = 0.0;
  int count = 0;

  float meanVal() const noexcept {
    return immReward + ((count > 0) ? static_cast<float>(sum / static_cast<double>(count)) : 0.0f);
  }
  float lcbVal(float z) const noexcept {
    if (count <= 1 || z <= 0.0f) return meanVal();
    const double m = sum / static_cast<double>(count);
    const double v = std::max(0.0, (sumSq / static_cast<double>(count)) - m * m);
    const double se = std::sqrt(v / static_cast<double>(count - 1));
    return immReward + static_cast<float>(m - static_cast<double>(z) * se);
  }
};

struct FirstMoveGroup {
  LockLocation firstPlacement;
  std::vector<RootCand> conts; // up to 5 top continuations for this firstPlacement
  float bestScreenVal = -1e30f;

  float groupScore(float z) const noexcept {
    float best = -1e30f;
    for (const auto &c : conts) {
      best = std::max(best, c.lcbVal(z));
    }
    return best;
  }
};

static inline float nesTransitionProb(int prevPiece, int nextPiece) noexcept {
  if (prevPiece < 0 || prevPiece >= 7) return 1.0f / 7.0f;
  return (nextPiece == prevPiece) ? (1.0f / 28.0f) : (9.0f / 56.0f);
}

// Pure leafValue_1 single-ply argmax over all legal moves for `pieceIdx`, returning best (reward+V).
// Uses getNewBoardAndLinesCleared for all ~30 candidates; optionally advances the single winner via
// advanceGameState (or returns its LockPlacement for lazy advance) so deeper fastMoveSearch has
// exact surfaceArray and TUCK_SETUP_BITs.
static bool evalPureLeafBestMove(const GameState &gs, int pieceIdx, int rootLevel, float rhoRoot,
                                 float lamRoot, AggressionLevel aggro, AiMode origAiMode,
                                 bool lineoutAt29, const PhysicsLookup &pl,
                                 const distill::LeafValueMlp &mlp, bool stationaryLevel,
                                 const SearchConfig &cfg, std::vector<LockPlacement> &placements,
                                 float &outBestTotal, float &outBestReward, GameState *outNextState,
                                 bool *outCrossedStop, LockPlacement *outBestMove = nullptr) {
  const int gsPIdx = prcIndexForLevel(gs.level);
  placements.clear();
  const Piece *piece = &PIECE_LIST[pieceIdx];
  fastMoveSearch(gs, piece, pl.prc[gsPIdx].inputFrameTimeline, placements);
  if (placements.empty()) {
    outBestTotal = 0.0f;
    outBestReward = 0.0f;
    if (outCrossedStop) *outCrossedStop = false;
    return false;
  }

  const bool alreadyLineout = (origAiMode != LINEOUT && getAiMode(gs, pl.prc) == LINEOUT);
  const int baseEvalLevel = alreadyLineout ? 28 : gs.level;
  const int basePIdx = prcIndexForLevel(baseEvalLevel);
  unsigned int tmpBoard[20];
  uint16_t rows16[20];
  float bestTot = -1e30f;
  float bestRew = 0.0f;
  int bestIdx = 0;

  for (int i = 0; i < static_cast<int>(placements.size()); ++i) {
    const auto &lp = placements[static_cast<size_t>(i)];
    const int lc = getNewBoardAndLinesCleared(gs.board, lp, tmpBoard);
    const int postLines = gs.lines + lc;
    const int postLevel =
        stationaryLevel ? rootLevel : getLevelAfterLineClears(gs.level, gs.lines, lc);
    float leafV = 0.0f;
    if (cfg.fix230Clear && lineoutAt29 && !stationaryLevel && postLines >= 230) {
      leafV = lamRoot;
    } else {
      int evalPIdx = basePIdx;
      if (!stationaryLevel && postLevel != gs.level) {
        const bool nowLineout =
            (origAiMode != LINEOUT &&
             ((ALWAYS_LINEOUT_29 && postLines > 226) ||
              pl.prc[prcIndexForLevel(postLevel)].max5TapHeight < 4 || ALWAYS_LINEOUT));
        evalPIdx = prcIndexForLevel(nowLineout ? 28 : postLevel);
      }
      boardToRows16(tmpBoard, rows16);
      float s = 0.0f, a = 0.0f;
      mlp.evalSA(rows16, pl.leaf[evalPIdx], pieceIdx, s, a);
      leafV = combineSA(s, a, lamRoot, cfg.noVClamp);
    }
    const float rew = clearRewardTeq(lc, gs.lines, postLevel, rootLevel, rhoRoot, lineoutAt29,
                                     stationaryLevel, cfg.fix230Clear);
    const float tot = rew + leafV;
    if (tot > bestTot) {
      bestTot = tot;
      bestRew = rew;
      bestIdx = i;
    }
  }

  outBestTotal = bestTot;
  outBestReward = bestRew;
  if (outBestMove != nullptr) {
    *outBestMove = placements[static_cast<size_t>(bestIdx)];
  }
  if (outNextState != nullptr) {
    const EvalContext ctx = getEvalContext(gs, pl.prc, false, aggro);
    *outNextState = advanceGameState(gs, placements[static_cast<size_t>(bestIdx)], &ctx);
    if (stationaryLevel) outNextState->level = rootLevel;
    if (outCrossedStop != nullptr) {
      const bool crossedLineout =
          (origAiMode != LINEOUT && getAiMode(*outNextState, pl.prc) == LINEOUT);
      const bool crossed230 =
          (cfg.fix230Clear && lineoutAt29 && !stationaryLevel && outNextState->lines >= 230);
      *outCrossedStop = crossedLineout || crossed230;
    }
  }
  return true;
}

struct Ply1Cache {
  bool alive[7] = {};
  bool crossedStop[7] = {};
  float bestTot[7] = {};
  float bestRew[7] = {};
  GameState nextState[7];
};

// Lightweight Ply-2 cache storing only the winning LockPlacement (advancing GameState lazily
// only for the n3 finalists that enter Stage 3).
struct Ply2Cache {
  bool alive[7][7] = {};
  float bestTot[7][7] = {};
  float bestRew[7][7] = {};
  LockPlacement bestMove[7][7] = {};
};

// Lightweight Ply-3 cache storing only the winning LockPlacement (advancing GameState lazily
// only for the n4 finalists that enter Stage 4).
struct Ply3Cache {
  bool alive[7][7][7] = {};
  float bestTot[7][7][7] = {};
  float bestRew[7][7][7] = {};
  LockPlacement bestMove[7][7][7] = {};
};

// Persistent 7-way fork-join worker pool (caller executes p1 = 0; 6 persistent workers execute
// p1 = 1..6). Zero per-move thread spawn overhead, lock-free during evaluation, deterministic 0..6
// reduction order on caller.
class MoveThreadPool7 {
public:
  MoveThreadPool7() {
    workers_.reserve(6);
    for (int tid = 1; tid < 7; ++tid) {
      workers_.emplace_back([this, tid]() { workerLoop(tid); });
    }
  }
  ~MoveThreadPool7() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
      ++gen_;
    }
    cvWork_.notify_all();
    for (auto &w : workers_) {
      if (w.joinable()) w.join();
    }
  }
  MoveThreadPool7(const MoveThreadPool7 &) = delete;
  MoveThreadPool7 &operator=(const MoveThreadPool7 &) = delete;

  template <typename Fn>
  void run7(Fn &&fn) {
    std::function<void(int)> bound(std::forward<Fn>(fn));
    {
      std::lock_guard<std::mutex> lk(mu_);
      curFn_ = &bound;
      remaining_ = 6;
      ++gen_;
    }
    cvWork_.notify_all();
    bound(0);
    std::unique_lock<std::mutex> lk(mu_);
    cvDone_.wait(lk, [this]() { return remaining_ == 0; });
    curFn_ = nullptr;
  }

private:
  void workerLoop(int tid) {
    uint64_t seenGen = 0;
    while (true) {
      std::function<void(int)> *fnPtr = nullptr;
      {
        std::unique_lock<std::mutex> lk(mu_);
        cvWork_.wait(lk, [this, seenGen]() { return gen_ != seenGen; });
        if (stop_) return;
        seenGen = gen_;
        fnPtr = curFn_;
      }
      (*fnPtr)(tid);
      {
        std::lock_guard<std::mutex> lk(mu_);
        if (--remaining_ == 0) {
          cvDone_.notify_one();
        }
      }
    }
  }

  std::mutex mu_;
  std::condition_variable cvWork_;
  std::condition_variable cvDone_;
  std::vector<std::thread> workers_;
  std::function<void(int)> *curFn_ = nullptr;
  uint64_t gen_ = 0;
  int remaining_ = 0;
  bool stop_ = false;
};

// Lossless transposition cache for leaf-ply 7-piece bestTot[0..6], keyed by full cell + tuck-setup
// bits (board[r] & (FULL_ROW | ALL_TUCK_SETUP_BITS)), lines, and level.
struct Exp1MemoEntry {
  uint32_t board[20];
  int lines;
  int level;
  float bestTot[7];
};

static constexpr uint32_t kBoardKeyMask = FULL_ROW | ALL_TUCK_SETUP_BITS;

static inline uint64_t hashBoardState32(const uint32_t board[20], int lines, int level) noexcept {
  uint64_t h = 0x9E3779B97F4A7C15ULL ^ (static_cast<uint64_t>(lines) << 16) ^
               static_cast<uint64_t>(level);
  for (int i = 0; i < 10; ++i) {
    const uint64_t pack =
        static_cast<uint64_t>(board[i * 2 + 0]) | (static_cast<uint64_t>(board[i * 2 + 1]) << 32);
    h = das::detail::splitmix64Mix(h ^ pack);
  }
  return h;
}

static float evalLeafExp1Memo(const GameState &st, int prevPiece, int rootLevel, float rhoRoot,
                              float lamRoot, AggressionLevel aggro, AiMode origAiMode,
                              bool lineoutAt29, const PhysicsLookup &pl,
                              const distill::LeafValueMlp &mlp, bool stationaryLevel,
                              const SearchConfig &cfg, std::vector<LockPlacement> &placements,
                              std::unordered_map<uint64_t, Exp1MemoEntry> *tt) {
  if (tt != nullptr) {
    uint32_t keyBoard[20];
    for (int r = 0; r < 20; ++r) keyBoard[r] = st.board[r] & kBoardKeyMask;
    const uint64_t h = hashBoardState32(keyBoard, st.lines, st.level);
    auto it = tt->find(h);
    if (it != tt->end() && it->second.lines == st.lines && it->second.level == st.level &&
        std::memcmp(it->second.board, keyBoard, sizeof(keyBoard)) == 0) {
      float expVal = 0.0f;
      for (int p = 0; p < 7; ++p) {
        expVal += nesTransitionProb(prevPiece, p) * it->second.bestTot[p];
      }
      return expVal;
    }
    Exp1MemoEntry ent{};
    std::memcpy(ent.board, keyBoard, sizeof(keyBoard));
    ent.lines = st.lines;
    ent.level = st.level;
    float expVal = 0.0f;
    for (int p = 0; p < 7; ++p) {
      float bTot = 0.0f, bRew = 0.0f;
      evalPureLeafBestMove(st, p, rootLevel, rhoRoot, lamRoot, aggro, origAiMode, lineoutAt29, pl,
                           mlp, stationaryLevel, cfg, placements, bTot, bRew, nullptr, nullptr);
      ent.bestTot[p] = bTot;
      expVal += nesTransitionProb(prevPiece, p) * bTot;
    }
    tt->emplace(h, ent);
    return expVal;
  }
  float expVal = 0.0f;
  for (int p = 0; p < 7; ++p) {
    float bTot = 0.0f, bRew = 0.0f;
    evalPureLeafBestMove(st, p, rootLevel, rhoRoot, lamRoot, aggro, origAiMode, lineoutAt29, pl,
                         mlp, stationaryLevel, cfg, placements, bTot, bRew, nullptr, nullptr);
    expVal += nesTransitionProb(prevPiece, p) * bTot;
  }
  return expVal;
}

static float runPureLeafExp1Slice(const GameState &state0, int p1, int lastPieceIdx, int rootLevel,
                                  float rhoRoot, float lamRoot, AggressionLevel aggro,
                                  AiMode origAiMode, bool lineoutAt29, const PhysicsLookup &pl,
                                  const distill::LeafValueMlp &mlp, bool stationaryLevel,
                                  const SearchConfig &cfg, std::vector<LockPlacement> &placements,
                                  Ply1Cache *outCache) {
  const bool stopNow =
      (origAiMode != LINEOUT && getAiMode(state0, pl.prc) == LINEOUT) ||
      (cfg.fix230Clear && lineoutAt29 && !stationaryLevel && state0.lines >= 230);
  if (stopNow) {
    const float v = evalLeafMlp(state0, lastPieceIdx, origAiMode, pl, mlp, lamRoot, lineoutAt29,
                                stationaryLevel, cfg.noVClamp, cfg.fix230Clear);
    if (outCache != nullptr) {
      outCache->alive[p1] = true;
      outCache->crossedStop[p1] = true;
      outCache->bestTot[p1] = v;
      outCache->bestRew[p1] = 0.0f;
    }
    return v;
  }
  float bTot = 0.0f, bRew = 0.0f;
  bool crossed = false;
  const bool ok = evalPureLeafBestMove(
      state0, p1, rootLevel, rhoRoot, lamRoot, aggro, origAiMode, lineoutAt29, pl, mlp,
      stationaryLevel, cfg, placements, bTot, bRew, outCache ? &outCache->nextState[p1] : nullptr,
      outCache ? &crossed : nullptr);
  if (outCache != nullptr) {
    outCache->alive[p1] = ok;
    outCache->crossedStop[p1] = crossed;
    outCache->bestTot[p1] = bTot;
    outCache->bestRew[p1] = bRew;
  }
  return bTot;
}

static float runPureLeafExp2Slice(const Ply1Cache &c1, int p1, int rootLevel, float rhoRoot,
                                  float lamRoot, AggressionLevel aggro, AiMode origAiMode,
                                  bool lineoutAt29, const PhysicsLookup &pl,
                                  const distill::LeafValueMlp &mlp, bool stationaryLevel,
                                  const SearchConfig &cfg, std::vector<LockPlacement> &placements,
                                  Ply2Cache *outCache2,
                                  std::unordered_map<uint64_t, Exp1MemoEntry> *tt) {
  if (!c1.alive[p1]) return 0.0f;
  if (c1.crossedStop[p1]) return c1.bestTot[p1];
  float p2Exp = 0.0f;
  if (outCache2 == nullptr) {
    p2Exp = evalLeafExp1Memo(c1.nextState[p1], p1, rootLevel, rhoRoot, lamRoot, aggro, origAiMode,
                             lineoutAt29, pl, mlp, stationaryLevel, cfg, placements, tt);
  } else {
    for (int p2 = 0; p2 < 7; ++p2) {
      float bTot2 = 0.0f, bRew2 = 0.0f;
      LockPlacement bestLp2{};
      const bool ok2 = evalPureLeafBestMove(
          c1.nextState[p1], p2, rootLevel, rhoRoot, lamRoot, aggro, origAiMode, lineoutAt29, pl,
          mlp, stationaryLevel, cfg, placements, bTot2, bRew2, nullptr, nullptr, &bestLp2);
      outCache2->alive[p1][p2] = ok2;
      outCache2->bestTot[p1][p2] = bTot2;
      outCache2->bestRew[p1][p2] = bRew2;
      outCache2->bestMove[p1][p2] = bestLp2;
      p2Exp += nesTransitionProb(p1, p2) * bTot2;
    }
  }
  return c1.bestRew[p1] + p2Exp;
}

static float runPureLeafExp3Slice(const Ply1Cache &c1, const Ply2Cache &c2, int p1, int rootLevel,
                                  float rhoRoot, float lamRoot, AggressionLevel aggro,
                                  AiMode origAiMode, bool lineoutAt29, const PhysicsLookup &pl,
                                  const distill::LeafValueMlp &mlp, bool stationaryLevel,
                                  const SearchConfig &cfg, std::vector<LockPlacement> &placements,
                                  Ply3Cache *outCache3,
                                  std::unordered_map<uint64_t, Exp1MemoEntry> *tt) {
  if (!c1.alive[p1]) return 0.0f;
  if (c1.crossedStop[p1]) return c1.bestTot[p1];
  const EvalContext ctx1 = getEvalContext(c1.nextState[p1], pl.prc, false, aggro);
  float p2Exp = 0.0f;
  for (int p2 = 0; p2 < 7; ++p2) {
    const float w2 = nesTransitionProb(p1, p2);
    if (!c2.alive[p1][p2]) continue;
    GameState st2 = advanceGameState(c1.nextState[p1], c2.bestMove[p1][p2], &ctx1);
    if (stationaryLevel) st2.level = rootLevel;
    const bool crossedStop2 =
        (origAiMode != LINEOUT && getAiMode(st2, pl.prc) == LINEOUT) ||
        (cfg.fix230Clear && lineoutAt29 && !stationaryLevel && st2.lines >= 230);
    if (crossedStop2) {
      p2Exp += w2 * c2.bestTot[p1][p2];
      continue;
    }
    float p3Exp = 0.0f;
    if (outCache3 == nullptr) {
      p3Exp = evalLeafExp1Memo(st2, p2, rootLevel, rhoRoot, lamRoot, aggro, origAiMode, lineoutAt29,
                               pl, mlp, stationaryLevel, cfg, placements, tt);
    } else {
      for (int p3 = 0; p3 < 7; ++p3) {
        float bTot3 = 0.0f, bRew3 = 0.0f;
        LockPlacement bestLp3{};
        const bool ok3 = evalPureLeafBestMove(
            st2, p3, rootLevel, rhoRoot, lamRoot, aggro, origAiMode, lineoutAt29, pl, mlp,
            stationaryLevel, cfg, placements, bTot3, bRew3, nullptr, nullptr, &bestLp3);
        outCache3->alive[p1][p2][p3] = ok3;
        outCache3->bestTot[p1][p2][p3] = bTot3;
        outCache3->bestRew[p1][p2][p3] = bRew3;
        outCache3->bestMove[p1][p2][p3] = bestLp3;
        p3Exp += nesTransitionProb(p2, p3) * bTot3;
      }
    }
    p2Exp += w2 * (c2.bestRew[p1][p2] + p3Exp);
  }
  return c1.bestRew[p1] + p2Exp;
}

static float runPureLeafExp4Slice(const Ply1Cache &c1, const Ply2Cache &c2, const Ply3Cache &c3,
                                  int p1, int rootLevel, float rhoRoot, float lamRoot,
                                  AggressionLevel aggro, AiMode origAiMode, bool lineoutAt29,
                                  const PhysicsLookup &pl, const distill::LeafValueMlp &mlp,
                                  bool stationaryLevel, const SearchConfig &cfg,
                                  std::vector<LockPlacement> &placements,
                                  std::unordered_map<uint64_t, Exp1MemoEntry> *tt) {
  if (!c1.alive[p1]) return 0.0f;
  if (c1.crossedStop[p1]) return c1.bestTot[p1];
  const EvalContext ctx1 = getEvalContext(c1.nextState[p1], pl.prc, false, aggro);
  float p2Exp = 0.0f;
  for (int p2 = 0; p2 < 7; ++p2) {
    const float w2 = nesTransitionProb(p1, p2);
    if (!c2.alive[p1][p2]) continue;
    GameState st2 = advanceGameState(c1.nextState[p1], c2.bestMove[p1][p2], &ctx1);
    if (stationaryLevel) st2.level = rootLevel;
    const bool crossedStop2 =
        (origAiMode != LINEOUT && getAiMode(st2, pl.prc) == LINEOUT) ||
        (cfg.fix230Clear && lineoutAt29 && !stationaryLevel && st2.lines >= 230);
    if (crossedStop2) {
      p2Exp += w2 * c2.bestTot[p1][p2];
      continue;
    }
    const EvalContext ctx2 = getEvalContext(st2, pl.prc, false, aggro);
    float p3Exp = 0.0f;
    for (int p3 = 0; p3 < 7; ++p3) {
      const float w3 = nesTransitionProb(p2, p3);
      if (!c3.alive[p1][p2][p3]) continue;
      GameState st3 = advanceGameState(st2, c3.bestMove[p1][p2][p3], &ctx2);
      if (stationaryLevel) st3.level = rootLevel;
      const bool crossedStop3 =
          (origAiMode != LINEOUT && getAiMode(st3, pl.prc) == LINEOUT) ||
          (cfg.fix230Clear && lineoutAt29 && !stationaryLevel && st3.lines >= 230);
      if (crossedStop3) {
        p3Exp += w3 * c3.bestTot[p1][p2][p3];
        continue;
      }
      const float p4Exp =
          evalLeafExp1Memo(st3, p3, rootLevel, rhoRoot, lamRoot, aggro, origAiMode, lineoutAt29, pl,
                           mlp, stationaryLevel, cfg, placements, tt);
      p3Exp += w3 * (c3.bestRew[p1][p2][p3] + p4Exp);
    }
    p2Exp += w2 * (c2.bestRew[p1][p2] + p3Exp);
  }
  return c1.bestRew[p1] + p2Exp;
}

// Hash-memoized root-stage leafValue_1 evaluator so commuting 2-ply (A, B) / (B, A) pairs
// compute the MLP only once without using fastEval or losing any legal firstPlacement.
struct RootLeafCacheEntry {
  uint16_t rows[20];
  int evalPIdx;
  float leafV;
};

static inline uint64_t hashBoard16(const uint16_t rows[20], int evalPIdx) noexcept {
  uint64_t h = 0x9E3779B97F4A7C15ULL ^ static_cast<uint64_t>(evalPIdx);
  for (int i = 0; i < 5; ++i) {
    const uint64_t pack = (static_cast<uint64_t>(rows[i * 4 + 0])) |
                          (static_cast<uint64_t>(rows[i * 4 + 1]) << 16) |
                          (static_cast<uint64_t>(rows[i * 4 + 2]) << 32) |
                          (static_cast<uint64_t>(rows[i * 4 + 3]) << 48);
    h = das::detail::splitmix64Mix(h ^ pack);
  }
  return h;
}

static inline float evalLeafMlpMemo(const GameState &st, int prevPiece, AiMode origAiMode,
                                    bool lineoutAt29, bool stationaryLevel,
                                    const PhysicsLookup &pl, const distill::LeafValueMlp &mlp,
                                    float lamRoot, const SearchConfig &cfg,
                                    std::unordered_map<uint64_t, RootLeafCacheEntry> &cache) {
  if (cfg.fix230Clear && lineoutAt29 && !stationaryLevel && st.lines >= 230) {
    return lamRoot;
  }
  const bool crossedIntoLineout =
      (origAiMode != LINEOUT && getAiMode(st, pl.prc) == LINEOUT);
  const int evalLevel = crossedIntoLineout ? 28 : st.level;
  const int pIdx = prcIndexForLevel(evalLevel);
  uint16_t rows[20];
  boardToRows16(st.board, rows);
  const uint64_t h = hashBoard16(rows, pIdx);
  auto it = cache.find(h);
  if (it != cache.end() && it->second.evalPIdx == pIdx &&
      std::memcmp(it->second.rows, rows, sizeof(rows)) == 0) {
    return it->second.leafV;
  }
  float s = 0.0f, a = 0.0f;
  mlp.evalSA(rows, pl.leaf[pIdx], prevPiece, s, a);
  const float v = combineSA(s, a, lamRoot, cfg.noVClamp);
  RootLeafCacheEntry ent{};
  std::memcpy(ent.rows, rows, sizeof(rows));
  ent.evalPIdx = pIdx;
  ent.leafV = v;
  cache.emplace(h, ent);
  return v;
}

static LockLocation chooseCustomMove(const GameState &gs, const Piece *curPiece,
                                     const Piece *nextPiece, const EvalContext &rootCtx,
                                     const PhysicsLookup &pl, ArmKind arm, const SearchConfig &cfg,
                                     const distill::LeafValueMlp *mlp, bool stationaryLevel,
                                     MoveThreadPool7 *movePool) {
  const bool useNewLeaf =
      (arm == ArmKind::OldFpMlp || arm == ArmKind::Both || arm == ArmKind::MlpRollout);
  const bool isFpOnly = (arm == ArmKind::FpOnly);

  // Keep LINEOUT and SHOULD_PLAY_PERFECT strictly isolated to production code.
  if (rootCtx.aiMode == LINEOUT || SHOULD_PLAY_PERFECT) {
    if (cfg.pruningBreadth == -1 || (cfg.pruningBreadth == -2 && cfg.expDepth >= 2)) {
      const int poCount = (cfg.pruningBreadth == -1) ? cfg.playoutCount : 1200;
      const int poLen = (cfg.pruningBreadth == -1) ? cfg.playoutLength : 6;
      std::vector<Possibility> poss;
      const Piece *lastSeen = nullptr;
      if (nextPiece == nullptr) {
        searchDepth1(gs, curPiece, &rootCtx, poss, false);
        lastSeen = curPiece;
      } else {
        searchDepth2(gs, curPiece, nextPiece, -1, -1, rootCtx.pieceRangeContext.inputFrameTimeline,
                     &rootCtx, poss, false);
        lastSeen = nextPiece;
      }
      if (poss.empty()) return NULL_LOCK_LOCATION;
      const SearchBudget budget = SearchBudget::fromPlayoutCount(-1, poCount);
      auto valueMap = getLockValueLookupTournamentFromPossibilities(
          poss, lastSeen, poLen, budget, &rootCtx, pl.prc, nullptr);
      float bestVal = FLOAT_MIN;
      bool found = false;
      LockLocation best = NULL_LOCK_LOCATION;
      for (const Possibility &p : poss) {
        auto it = valueMap.find(encodeLockPosition(p.firstPlacement));
        if (it != valueMap.end() && (!found || it->second > bestVal)) {
          found = true;
          bestVal = it->second;
          best = p.firstPlacement;
        }
      }
      return best;
    }
    const int pb = (cfg.pruningBreadth == -2) ? 20 : cfg.pruningBreadth;
    const int pc = (cfg.pruningBreadth == -2) ? 49 : cfg.playoutCount;
    const int plLen = (cfg.pruningBreadth == -2) ? 2 : cfg.playoutLength;
    return playOneMove(gs, curPiece, nextPiece, pb, pc, plLen, &rootCtx, pl.prc, nullptr);
  }

  // All 4 factorial arms (prod, fp_oldleaf, oldfp_mlp, both) share the exact same search,
  // candidate grouping, budget, and stationaryLevel rules so 2x2 effects are unconfounded.
  std::vector<Possibility> rawPoss;
  const Piece *lastSeen = nullptr;
  if (nextPiece == nullptr) {
    searchDepth1(gs, curPiece, &rootCtx, rawPoss, false);
    lastSeen = curPiece;
  } else {
    searchDepth2(gs, curPiece, nextPiece, -1, -1, rootCtx.pieceRangeContext.inputFrameTimeline,
                 &rootCtx, rawPoss, false);
    lastSeen = nextPiece;
  }
  if (rawPoss.empty()) return NULL_LOCK_LOCATION;
  if (rawPoss.size() == 1) return rawPoss[0].firstPlacement;

  const int rootMax5 = rootCtx.pieceRangeContext.max5TapHeight;
  const float rhoRoot = interpRho(rootMax5);
  const float lamRoot =
      computeRootLambda(rootMax5, gs.lines, gs.level, rootCtx.lineoutAt29, stationaryLevel,
                        rootCtx.aggressionLevel, pl, cfg);

  // Optional fast root pre-screening for 2-ply NB: searchDepth2 already computed
  // `evalScoreInclReward`, so keeping the top `screenCap` avoids running leafValue_1 on ~1,100
  // dominated moves.
  if (useNewLeaf && cfg.screenCap > 0 && static_cast<int>(rawPoss.size()) > cfg.screenCap) {
    std::stable_sort(rawPoss.begin(), rawPoss.end(),
                     [](const Possibility &a, const Possibility &b) {
                       return a.evalScoreInclReward > b.evalScoreInclReward;
                     });
    rawPoss.resize(static_cast<size_t>(cfg.screenCap));
  }

  std::vector<RootCand> cands;
  cands.reserve(rawPoss.size());
  std::unordered_map<uint64_t, RootLeafCacheEntry> rootLeafCache;
  if (useNewLeaf && rawPoss.size() > 32) {
    rootLeafCache.reserve(rawPoss.size());
  }
  for (auto &p : rawPoss) {
    RootCand rc{};
    rc.poss = p;
    if (stationaryLevel) rc.poss.resultingState.level = gs.level;
    const int totalLc = rc.poss.resultingState.lines - gs.lines;
    if (isFpOnly) {
      const int pIdx = prcIndexForLevel(gs.level);
      alignas(32) float feat[distill::kFastPolicyDim];
      distill::extractFastPolicyFeatures(rc.poss.resultingState.board, totalLc, pl.leaf[pIdx],
                                         pl.fpW[pIdx], feat);
      rc.immReward = 0.0f;
      rc.screenVal = pl.fpW[pIdx].dot(feat);
    } else if (useNewLeaf) {
      // Exact 1-ply / 2-ply immediate clear reward in root-anchored Teq.
      // Never collapse ply-1 and ply-2 clears together because nesPointsForClear is non-linear!
      if (nextPiece == nullptr || totalLc == 0) {
        rc.immReward = clearRewardTeq(totalLc, gs.lines, rc.poss.resultingState.level, gs.level,
                                      rhoRoot, rootCtx.lineoutAt29, stationaryLevel,
                                      cfg.fix230Clear);
      } else {
        const LockPlacement lp1{p.firstPlacement.x, p.firstPlacement.y,
                                p.firstPlacement.rotationIndex, -1, NO_TUCK_NOTATION, curPiece};
        GameState mid = advanceGameState(gs, lp1, &rootCtx);
        const int lc1 = mid.lines - gs.lines;
        const int lc2 = totalLc - lc1;
        const int lvl1 = stationaryLevel ? gs.level : mid.level;
        const int lvl2 = rc.poss.resultingState.level;
        const float rew1 =
            clearRewardTeq(lc1, gs.lines, lvl1, gs.level, rhoRoot, rootCtx.lineoutAt29,
                           stationaryLevel, cfg.fix230Clear);
        const bool ply1Crossed230 =
            (cfg.fix230Clear && rootCtx.lineoutAt29 && !stationaryLevel && mid.lines >= 230);
        const float rew2 = ply1Crossed230
                               ? 0.0f
                               : clearRewardTeq(lc2, mid.lines, lvl2, gs.level, rhoRoot,
                                                rootCtx.lineoutAt29, stationaryLevel,
                                                cfg.fix230Clear);
        rc.immReward = rew1 + rew2;
      }
      const float leafV =
          (rawPoss.size() > 32)
              ? evalLeafMlpMemo(rc.poss.resultingState, lastSeen->index, rootCtx.aiMode,
                                rootCtx.lineoutAt29, stationaryLevel, pl, *mlp, lamRoot, cfg,
                                rootLeafCache)
              : evalLeafMlp(rc.poss.resultingState, lastSeen->index, rootCtx.aiMode, pl, *mlp,
                            lamRoot, rootCtx.lineoutAt29, stationaryLevel, cfg.noVClamp,
                            cfg.fix230Clear);
      rc.screenVal = rc.immReward + leafV;
    } else {
      rc.immReward = p.immediateReward;
      rc.screenVal = p.evalScoreInclReward;
    }
    cands.push_back(rc);
  }

  // Stable descending sort matching production sortPossibilitiesDesc.
  std::stable_sort(cands.begin(), cands.end(),
                   [](const RootCand &a, const RootCand &b) { return a.screenVal > b.screenVal; });

  if (cfg.playoutLength == 0 || (cfg.playoutCount == 0 && cfg.pruningBreadth != -2)) {
    return cands[0].poss.firstPlacement;
  }

  // Pure leafValue_1 deduplicated exact expectimax (zero fastPolicy, zero MC sampling noise).
  if (cfg.pruningBreadth == -2) {
    // Deduplicate identical (resultingBoard, lines, level) candidates (common in 2-ply NB)
    // while keeping the highest-screenVal representative.
    std::vector<RootCand> uniq;
    uniq.reserve(static_cast<size_t>(std::min(static_cast<int>(cands.size()), cfg.expB1)));
    for (const auto &rc : cands) {
      bool dup = false;
      for (const auto &u : uniq) {
        if (u.poss.resultingState.lines == rc.poss.resultingState.lines &&
            u.poss.resultingState.level == rc.poss.resultingState.level) {
          bool sameB = true;
          for (int r = 0; r < 20; ++r) {
            if ((u.poss.resultingState.board[r] & 0x3FFU) !=
                (rc.poss.resultingState.board[r] & 0x3FFU)) {
              sameB = false;
              break;
            }
          }
          if (sameB) {
            dup = true;
            break;
          }
        }
      }
      if (!dup) {
        uniq.push_back(rc);
        if (static_cast<int>(uniq.size()) >= cfg.expB1) break;
      }
    }
    if (uniq.size() == 1) return uniq[0].poss.firstPlacement;

    auto runStages7 = [&](auto &&fn) {
      if (movePool != nullptr) {
        movePool->run7(fn);
      } else {
        for (int p1 = 0; p1 < 7; ++p1) fn(p1);
      }
    };
    const int n1 = static_cast<int>(uniq.size());
    std::vector<Ply1Cache> caches(cfg.expDepth >= 2 ? static_cast<size_t>(n1) : 0U);
    std::vector<std::array<float, 7>> stage1Slices(static_cast<size_t>(n1));
    std::array<std::vector<LockPlacement>, 7> placements7;
    for (auto &v : placements7) v.reserve(40);

    runStages7([&](int p1) {
      auto &plVec = placements7[static_cast<size_t>(p1)];
      for (int i = 0; i < n1; ++i) {
        stage1Slices[static_cast<size_t>(i)][static_cast<size_t>(p1)] = runPureLeafExp1Slice(
            uniq[static_cast<size_t>(i)].poss.resultingState, p1, lastSeen->index, gs.level,
            rhoRoot, lamRoot, rootCtx.aggressionLevel, rootCtx.aiMode, rootCtx.lineoutAt29, pl,
            *mlp, stationaryLevel, cfg, plVec,
            cfg.expDepth >= 2 ? &caches[static_cast<size_t>(i)] : nullptr);
      }
    });
    std::vector<std::pair<float, int>> stage1(static_cast<size_t>(n1));
    for (int i = 0; i < n1; ++i) {
      float v1 = 0.0f;
      for (int p1 = 0; p1 < 7; ++p1) {
        v1 += nesTransitionProb(lastSeen->index, p1) *
              stage1Slices[static_cast<size_t>(i)][static_cast<size_t>(p1)];
      }
      stage1[static_cast<size_t>(i)] = {uniq[static_cast<size_t>(i)].immReward + v1, i};
    }
    std::stable_sort(stage1.begin(), stage1.end(),
                     [](const auto &a, const auto &b) { return a.first > b.first; });
    if (cfg.expDepth <= 1) {
      return uniq[static_cast<size_t>(stage1[0].second)].poss.firstPlacement;
    }

    int n2 = std::min(n1, std::max(1, cfg.expB2));
    if (cfg.expMargin2 >= 0.0f) {
      const float top1 = stage1[0].first;
      int within = 1;
      for (int k = 1; k < n2; ++k) {
        if (stage1[static_cast<size_t>(k)].first >= top1 - cfg.expMargin2) {
          within = k + 1;
        } else {
          break;
        }
      }
      if (within == 1) {
        return uniq[static_cast<size_t>(stage1[0].second)].poss.firstPlacement;
      }
      n2 = within;
    }
    if (n2 <= 1) {
      return uniq[static_cast<size_t>(stage1[0].second)].poss.firstPlacement;
    }

    std::unordered_map<uint64_t, Exp1MemoEntry> sharedTT;
    std::array<std::unordered_map<uint64_t, Exp1MemoEntry>, 7> localTT;
    auto getTT = [&](int p1, size_t reserveHint) -> std::unordered_map<uint64_t, Exp1MemoEntry> * {
      if (!cfg.useExpTT) return nullptr;
      auto &m = (movePool != nullptr) ? localTT[static_cast<size_t>(p1)] : sharedTT;
      if (m.bucket_count() < reserveHint) m.reserve(reserveHint);
      return &m;
    };

    std::vector<Ply2Cache> caches2(cfg.expDepth >= 3 ? static_cast<size_t>(n2) : 0U);
    std::vector<std::array<float, 7>> stage2Slices(static_cast<size_t>(n2));
    runStages7([&](int p1) {
      auto &plVec = placements7[static_cast<size_t>(p1)];
      auto *tt = (cfg.expDepth == 2) ? getTT(p1, static_cast<size_t>(std::max(64, n2 * 8))) : nullptr;
      for (int k = 0; k < n2; ++k) {
        const int idx = stage1[static_cast<size_t>(k)].second;
        stage2Slices[static_cast<size_t>(k)][static_cast<size_t>(p1)] = runPureLeafExp2Slice(
            caches[static_cast<size_t>(idx)], p1, gs.level, rhoRoot, lamRoot,
            rootCtx.aggressionLevel, rootCtx.aiMode, rootCtx.lineoutAt29, pl, *mlp, stationaryLevel,
            cfg, plVec, cfg.expDepth >= 3 ? &caches2[static_cast<size_t>(k)] : nullptr, tt);
      }
    });
    std::vector<std::pair<float, int>> stage2(static_cast<size_t>(n2));
    for (int k = 0; k < n2; ++k) {
      const int idx = stage1[static_cast<size_t>(k)].second;
      float v2 = 0.0f;
      for (int p1 = 0; p1 < 7; ++p1) {
        v2 += nesTransitionProb(lastSeen->index, p1) *
              stage2Slices[static_cast<size_t>(k)][static_cast<size_t>(p1)];
      }
      stage2[static_cast<size_t>(k)] = {uniq[static_cast<size_t>(idx)].immReward + v2, k};
    }
    std::stable_sort(stage2.begin(), stage2.end(),
                     [](const auto &a, const auto &b) { return a.first > b.first; });
    if (cfg.expDepth <= 2) {
      const int winIdx = stage1[static_cast<size_t>(stage2[0].second)].second;
      return uniq[static_cast<size_t>(winIdx)].poss.firstPlacement;
    }

    int n3 = std::min(n2, std::max(1, cfg.expB3));
    if (cfg.expMargin3 >= 0.0f) {
      const float top2 = stage2[0].first;
      int within = 1;
      for (int m = 1; m < n3; ++m) {
        if (stage2[static_cast<size_t>(m)].first >= top2 - cfg.expMargin3) {
          within = m + 1;
        } else {
          break;
        }
      }
      if (within == 1) {
        const int winIdx = stage1[static_cast<size_t>(stage2[0].second)].second;
        return uniq[static_cast<size_t>(winIdx)].poss.firstPlacement;
      }
      n3 = within;
    }
    if (n3 <= 1) {
      const int winIdx = stage1[static_cast<size_t>(stage2[0].second)].second;
      return uniq[static_cast<size_t>(winIdx)].poss.firstPlacement;
    }

    std::vector<Ply3Cache> caches3(cfg.expDepth >= 4 ? static_cast<size_t>(n3) : 0U);
    std::vector<std::array<float, 7>> stage3Slices(static_cast<size_t>(n3));
    runStages7([&](int p1) {
      auto &plVec = placements7[static_cast<size_t>(p1)];
      auto *tt = (cfg.expDepth == 3) ? getTT(p1, static_cast<size_t>(std::max(256, n3 * 64))) : nullptr;
      for (int m = 0; m < n3; ++m) {
        const int k2 = stage2[static_cast<size_t>(m)].second;
        const int idx = stage1[static_cast<size_t>(k2)].second;
        stage3Slices[static_cast<size_t>(m)][static_cast<size_t>(p1)] = runPureLeafExp3Slice(
            caches[static_cast<size_t>(idx)], caches2[static_cast<size_t>(k2)], p1, gs.level,
            rhoRoot, lamRoot, rootCtx.aggressionLevel, rootCtx.aiMode, rootCtx.lineoutAt29, pl,
            *mlp, stationaryLevel, cfg, plVec,
            cfg.expDepth >= 4 ? &caches3[static_cast<size_t>(m)] : nullptr, tt);
      }
    });
    std::vector<std::pair<float, int>> stage3(static_cast<size_t>(n3));
    for (int m = 0; m < n3; ++m) {
      const int k2 = stage2[static_cast<size_t>(m)].second;
      const int idx = stage1[static_cast<size_t>(k2)].second;
      float v3 = 0.0f;
      for (int p1 = 0; p1 < 7; ++p1) {
        v3 += nesTransitionProb(lastSeen->index, p1) *
              stage3Slices[static_cast<size_t>(m)][static_cast<size_t>(p1)];
      }
      stage3[static_cast<size_t>(m)] = {uniq[static_cast<size_t>(idx)].immReward + v3, m};
    }
    std::stable_sort(stage3.begin(), stage3.end(),
                     [](const auto &a, const auto &b) { return a.first > b.first; });
    if (cfg.expDepth <= 3) {
      const int mWin = stage3[0].second;
      const int winIdx = stage1[static_cast<size_t>(stage2[static_cast<size_t>(mWin)].second)].second;
      return uniq[static_cast<size_t>(winIdx)].poss.firstPlacement;
    }

    const int n4 = std::min(n3, std::max(1, cfg.expB4));
    if (n4 <= 1) {
      const int mWin = stage3[0].second;
      const int winIdx = stage1[static_cast<size_t>(stage2[static_cast<size_t>(mWin)].second)].second;
      return uniq[static_cast<size_t>(winIdx)].poss.firstPlacement;
    }
    std::vector<std::array<float, 7>> stage4Slices(static_cast<size_t>(n4));
    runStages7([&](int p1) {
      auto &plVec = placements7[static_cast<size_t>(p1)];
      auto *tt = getTT(p1, static_cast<size_t>(std::max(512, n4 * 128)));
      for (int q = 0; q < n4; ++q) {
        const int m3 = stage3[static_cast<size_t>(q)].second;
        const int k2 = stage2[static_cast<size_t>(m3)].second;
        const int idx = stage1[static_cast<size_t>(k2)].second;
        stage4Slices[static_cast<size_t>(q)][static_cast<size_t>(p1)] = runPureLeafExp4Slice(
            caches[static_cast<size_t>(idx)], caches2[static_cast<size_t>(k2)],
            caches3[static_cast<size_t>(m3)], p1, gs.level, rhoRoot, lamRoot,
            rootCtx.aggressionLevel, rootCtx.aiMode, rootCtx.lineoutAt29, pl, *mlp, stationaryLevel,
            cfg, plVec, tt);
      }
    });
    float bestVal4 = -1e30f;
    int winIdx4 = stage1[static_cast<size_t>(stage2[static_cast<size_t>(stage3[0].second)].second)].second;
    for (int q = 0; q < n4; ++q) {
      const int m3 = stage3[static_cast<size_t>(q)].second;
      const int k2 = stage2[static_cast<size_t>(m3)].second;
      const int idx = stage1[static_cast<size_t>(k2)].second;
      float v4 = 0.0f;
      for (int p1 = 0; p1 < 7; ++p1) {
        v4 += nesTransitionProb(lastSeen->index, p1) *
              stage4Slices[static_cast<size_t>(q)][static_cast<size_t>(p1)];
      }
      const float tot = uniq[static_cast<size_t>(idx)].immReward + v4;
      if (tot > bestVal4) {
        bestVal4 = tot;
        winIdx4 = idx;
      }
    }
    return uniq[static_cast<size_t>(winIdx4)].poss.firstPlacement;
  }

  if (cfg.pruningBreadth >= 0) {
    const int kKeep = std::min(static_cast<int>(cands.size()), std::max(1, cfg.pruningBreadth));
    float bestVal = -1e30f;
    LockLocation bestLoc = cands[0].poss.firstPlacement;
    for (int i = 0; i < kKeep; ++i) {
      const float pAvg = avgPlayoutsForPossibility(
          cands[i].poss, lastSeen->index, cfg.playoutCount, cfg.playoutLength, 0, gs.level,
          rhoRoot, lamRoot, rootCtx.aggressionLevel, rootCtx.aiMode, rootCtx.lineoutAt29, arm,
          useNewLeaf, pl, mlp, stationaryLevel, cfg, nullptr);
      const float tot = cands[i].immReward + pAvg;
      if (tot > bestVal) {
        bestVal = tot;
        bestLoc = cands[i].poss.firstPlacement;
      }
    }
    return bestLoc;
  }

  // Unified 3-round tournament grouped by distinct firstPlacement (up to 3 top continuations per
  // firstPlacement, matching tournament_search.cpp's structure across all 4 arms identically).
  std::unordered_map<std::string, size_t> groupIdx;
  std::vector<FirstMoveGroup> groups;
  for (const auto &rc : cands) {
    const std::string key = encodeLockPosition(rc.poss.firstPlacement);
    auto it = groupIdx.find(key);
    if (it == groupIdx.end()) {
      groupIdx[key] = groups.size();
      FirstMoveGroup g{};
      g.firstPlacement = rc.poss.firstPlacement;
      g.bestScreenVal = rc.screenVal;
      g.conts.push_back(rc);
      groups.push_back(std::move(g));
    } else if (groups[it->second].conts.size() < 3) {
      groups[it->second].conts.push_back(rc);
    }
  }
  if (groups.size() == 1) return groups[0].firstPlacement;
  std::stable_sort(groups.begin(), groups.end(), [](const FirstMoveGroup &a, const FirstMoveGroup &b) {
    return a.bestScreenVal > b.bestScreenVal;
  });

  const int nGroups = std::min(static_cast<int>(groups.size()), 16);
  groups.resize(static_cast<size_t>(nGroups));
  auto countConts = [&](int k) {
    int tot = 0;
    for (int i = 0; i < k; ++i) tot += static_cast<int>(groups[static_cast<size_t>(i)].conts.size());
    return std::max(1, tot);
  };

  const int r1PerCont = std::max(4, (cfg.playoutCount / 3) / countConts(nGroups));
  const int r2Keep = std::min(nGroups, 6);
  const int r2PerCont = std::max(8, (cfg.playoutCount / 3) / countConts(r2Keep));
  const int r3Keep = std::min(r2Keep, 3);
  const int r3PerCont = std::max(16, (cfg.playoutCount / 3) / countConts(r3Keep));

  std::vector<float> samples;
  auto runRound = [&](int keepG, int nPlayouts, int seqOffset) {
    samples.reserve(static_cast<size_t>(nPlayouts));
    for (int i = 0; i < keepG; ++i) {
      for (auto &c : groups[static_cast<size_t>(i)].conts) {
        samples.clear();
        avgPlayoutsForPossibility(c.poss, lastSeen->index, nPlayouts, cfg.playoutLength, seqOffset,
                                  gs.level, rhoRoot, lamRoot, rootCtx.aggressionLevel,
                                  rootCtx.aiMode, rootCtx.lineoutAt29, arm, useNewLeaf, pl, mlp,
                                  stationaryLevel, cfg, &samples);
        for (float v : samples) {
          c.sum += static_cast<double>(v);
          c.sumSq += static_cast<double>(v) * static_cast<double>(v);
          c.count++;
        }
      }
    }
    std::stable_sort(groups.begin(), groups.begin() + keepG,
                     [&](const FirstMoveGroup &a, const FirstMoveGroup &b) {
                       return a.groupScore(cfg.lcbZ) > b.groupScore(cfg.lcbZ);
                     });
  };

  runRound(nGroups, r1PerCont, 0);
  if (r2Keep > 1) runRound(r2Keep, r2PerCont, r1PerCont);
  if (r3Keep > 1) runRound(r3Keep, r3PerCont, r1PerCont + r2PerCont);
  return groups[0].firstPlacement;
}

static GameMetrics runOneGame(const RegimeSpec &reg, const SearchConfig &cfg, ArmKind arm,
                              const PhysicsLookup &pl, const distill::LeafValueMlp *mlp,
                              uint64_t gameSeed, MoveThreadPool7 *movePool) {
  GameMetrics gm{};

  GameState gs{};
  gs.level = reg.startLevel;
  gs.lines = 0;

  das::Rng rng(gameSeed);
  int curPieceIdx = rng.sampleOpeningPiece(das::RngMode::Nes);
  int nextPieceIdx = rng.sampleNextPiece(das::RngMode::Nes, curPieceIdx);

  const auto tStart = std::chrono::steady_clock::now();
  constexpr int kMaxPieces = 1500;
  gm.moveMs.reserve(768);

  for (int mv = 0; mv < kMaxPieces && gs.lines < reg.maxLines; ++mv) {
    const EvalContext ctx = getEvalContext(gs, pl.prc, false, reg.aggro);
    auto holes = updateSurfaceAndHoles(gs.surfaceArray, gs.board,
                                       ctx.countWellHoles ? -1 : ctx.wellColumn, ctx.aiMode == DIG);
    gs.numTrueHoles = holes.first;
    gs.numPartialHoles = holes.second;

    const Piece *curPiece = &PIECE_LIST[curPieceIdx];
    const Piece *nextPiece = reg.hasNextBox ? &PIECE_LIST[nextPieceIdx] : nullptr;

    const auto mvT0 = std::chrono::steady_clock::now();
    const LockLocation chosen = chooseCustomMove(gs, curPiece, nextPiece, ctx, pl, arm, cfg, mlp,
                                                 reg.stationaryLevel, movePool);
    const float mvMs = static_cast<float>(
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - mvT0).count());
    if (chosen.x == NONE) break;
    gm.moveMs.push_back(mvMs);

    const LockPlacement lp{chosen.x, chosen.y, chosen.rotationIndex, -1, NO_TUCK_NOTATION,
                           curPiece};
    GameState nextState = advanceGameState(gs, lp, &ctx);
    const int cleared = nextState.lines - gs.lines;
    const int nextLevel = reg.stationaryLevel ? reg.startLevel : nextState.level;
    gm.score += static_cast<double>(nesPointsForClear(cleared, nextLevel));
    gm.totalCleared += cleared;
    if (cleared == 4) gm.tetrises++;
    gm.pieces++;

    GameState rebuilt{};
    rebuilt.level = nextLevel;
    rebuilt.lines = nextState.lines;
    for (int r = 0; r < 20; ++r) {
      rebuilt.board[r] = nextState.board[r] & FULL_ROW;
    }
    getSurfaceArray(rebuilt.board, rebuilt.surfaceArray);
    auto h1 = updateSurfaceAndHoles(rebuilt.surfaceArray, rebuilt.board, WELL_COLUMN, false);
    rebuilt.numTrueHoles = h1.first;
    rebuilt.numPartialHoles = h1.second;
    gs = rebuilt;

    curPieceIdx = nextPieceIdx;
    nextPieceIdx = rng.sampleNextPiece(das::RngMode::Nes, curPieceIdx);
  }

  const auto tEnd = std::chrono::steady_clock::now();
  gm.lines = gs.lines;
  gm.survivedGoal = (gs.lines >= reg.maxLines);
  gm.msTotal = std::chrono::duration<double, std::milli>(tEnd - tStart).count();
  return gm;
}

static std::vector<GameMetrics> runArmSuite(const RegimeSpec &reg, const SearchConfig &cfg,
                                            ArmKind arm, const distill::FastPolicyModel *fpModel,
                                            const distill::LeafValueMlp *mlp, int numGames,
                                            uint64_t baseSeed, int numThreads,
                                            double &outWallSec) {
  const PhysicsLookup pl = buildPhysicsLookup(reg.timeline, fpModel);
  std::vector<GameMetrics> results(static_cast<size_t>(numGames));
  std::atomic<int> nextIdx{0};
  const auto wall0 = std::chrono::steady_clock::now();
  std::vector<std::thread> workers;
  workers.reserve(static_cast<size_t>(numThreads));
  for (int t = 0; t < numThreads; ++t) {
    workers.emplace_back([&]() {
      std::unique_ptr<MoveThreadPool7> pool;
      if (cfg.moveThreads == 7) {
        pool = std::make_unique<MoveThreadPool7>();
      }
      while (true) {
        const int g = nextIdx.fetch_add(1, std::memory_order_relaxed);
        if (g >= numGames) break;
        const uint64_t gSeed =
            das::detail::splitmix64Mix(baseSeed + static_cast<uint64_t>(g) * 0x9E3779B97F4A7C15ULL);
        results[static_cast<size_t>(g)] = runOneGame(reg, cfg, arm, pl, mlp, gSeed, pool.get());
      }
    });
  }
  for (auto &w : workers) w.join();
  outWallSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall0).count();
  return results;
}

static void printArmSummary(const char *regName, const char *armName, const SearchConfig &cfg,
                            const std::vector<GameMetrics> &res,
                            const std::vector<GameMetrics> *baseRes, double wallSec) {
  const int n = static_cast<int>(res.size());
  double sum = 0.0;
  int surv = 0;
  long long pieces = 0, cleared = 0, tetrises = 0;
  double cpuMs = 0.0;
  for (const auto &r : res) {
    sum += r.score;
    if (r.survivedGoal) surv++;
    pieces += r.pieces;
    cleared += r.totalCleared;
    tetrises += r.tetrises;
    cpuMs += r.msTotal;
  }
  const double mean = sum / n;
  double var = 0.0;
  for (const auto &r : res) {
    const double d = r.score - mean;
    var += d * d;
  }
  const double se = (n > 1) ? std::sqrt(var / (n - 1) / n) : 0.0;
  const double trt = (cleared > 0) ? (400.0 * static_cast<double>(tetrises) / cleared) : 0.0;
  const double msMv = (pieces > 0) ? (cpuMs / pieces) : 0.0;
  std::vector<float> allMv;
  allMv.reserve(static_cast<size_t>(pieces));
  for (const auto &r : res) {
    allMv.insert(allMv.end(), r.moveMs.begin(), r.moveMs.end());
  }
  float p50Ms = 0.0f, p95Ms = 0.0f;
  if (!allMv.empty()) {
    std::sort(allMv.begin(), allMv.end());
    p50Ms = allMv[allMv.size() / 2];
    p95Ms = allMv[std::min(allMv.size() - 1, (allMv.size() * 95) / 100)];
  }
  int dL18 = 0, d130 = 0, d170 = 0, d200 = 0, d227 = 0;
  for (const auto &r : res) {
    if (r.survivedGoal) continue;
    if (r.lines < 130) dL18++;
    else if (r.lines < 170) d130++;
    else if (r.lines < 200) d170++;
    else if (r.lines < 227) d200++;
    else d227++;
  }

  if (baseRes != nullptr && baseRes->size() == res.size()) {
    double dSum = 0.0;
    for (int i = 0; i < n; ++i) dSum += (res[i].score - (*baseRes)[i].score);
    const double dMean = dSum / n;
    double dVar = 0.0;
    for (int i = 0; i < n; ++i) {
      const double dd = (res[i].score - (*baseRes)[i].score) - dMean;
      dVar += dd * dd;
    }
    const double dSe = (n > 1) ? std::sqrt(dVar / (n - 1) / n) : 0.0;
    std::printf("%-22s | %-10s | %-12s | mean=%9.0f (+-%5.0f) | d=%+8.0f (+-%5.0f) | "
                "goal=%5.1f%% | trt=%5.1f%% | 1T=%5.1f(p50=%4.1f,p95=%5.1f)ms | wall=%5.1fs | deaths[%d/%d/%d/%d/%d]\n",
                regName, armName, cfg.name.c_str(), mean, se, dMean, dSe, 100.0 * surv / n, trt,
                msMv, p50Ms, p95Ms, wallSec, dL18, d130, d170, d200, d227);
  } else {
    std::printf("%-22s | %-10s | %-12s | mean=%9.0f (+-%5.0f) | d=       (baseline) | "
                "goal=%5.1f%% | trt=%5.1f%% | 1T=%5.1f(p50=%4.1f,p95=%5.1f)ms | wall=%5.1fs | deaths[%d/%d/%d/%d/%d]\n",
                regName, armName, cfg.name.c_str(), mean, se, 100.0 * surv / n, trt, msMv,
                p50Ms, p95Ms, wallSec, dL18, d130, d170, d200, d227);
  }
  std::fflush(stdout);
}

static bool parseArm(const std::string &s, ArmKind &out) {
  if (s == "prod") { out = ArmKind::Prod; return true; }
  if (s == "fp_oldleaf") { out = ArmKind::FpOldLeaf; return true; }
  if (s == "oldfp_mlp") { out = ArmKind::OldFpMlp; return true; }
  if (s == "both") { out = ArmKind::Both; return true; }
  if (s == "fp_only") { out = ArmKind::FpOnly; return true; }
  if (s == "mlp_rollout") { out = ArmKind::MlpRollout; return true; }
  return false;
}

static const char *armLabel(ArmKind a) {
  switch (a) {
    case ArmKind::Prod: return "prod";
    case ArmKind::FpOldLeaf: return "fp_oldleaf";
    case ArmKind::OldFpMlp: return "oldfp_mlp";
    case ArmKind::Both: return "both";
    case ArmKind::FpOnly: return "fp_only";
    case ArmKind::MlpRollout: return "mlp_roll";
  }
  return "?";
}

} // namespace

int main(int argc, char **argv) {
  std::string leafPath = "build/cpp_distill/models/leaf_value_1.srlv.bin";
  std::string fpPath = "build/cpp_distill/models/fast_policy_1.srfp.bin";
  std::string suite = "anchors"; // anchors | unseen | all
  std::string armsStr = "2x2";   // 2x2 | prod,both | both | ...
  std::string mode = "fast49";   // eval0 | fast49 | d4 | d6 | d8 | tmt6
  int numGames = 100;
  int numThreads = 10;
  uint64_t seed = 30000000ULL;
  std::string lambdaModeStr = "legacy";
  float lambdaScale = 1.0f;
  float lambdaOverride = -1.0f;
  float lambdaL6 = 10.8684f;
  float lambdaL10 = 10.8684f;
  float lambdaL14 = 10.8684f;
  float remScale = 1.0f;
  float ksBonus = 0.0f;
  float lambdaFloor = 0.5f;
  float lambdaCeil = 1000.0f;
  bool noTaper = false;
  bool noVClamp = false;
  bool fix230Clear = false;
  bool useExpTT = true;
  bool hasExpB1 = false, hasExpB2 = false, hasExpB3 = false, hasExpB4 = false;
  int expB1Override = 0, expB2Override = 0, expB3Override = 0, expB4Override = 0;
  int moveThreads = 1;
  bool hasMargin2 = false, hasMargin3 = false;
  float expMargin2Override = -1.0f, expMargin3Override = -1.0f;
  float lcbZ = 0.0f;
  int screenCap = 0;

  auto parseFloatStrict = [](const char *s, float &out) -> bool {
    if (s == nullptr || *s == '\0') return false;
    char *end = nullptr;
    const float v = std::strtof(s, &end);
    if (end == s || *end != '\0' || !std::isfinite(v)) return false;
    out = v;
    return true;
  };
  auto parseIntStrict = [](const char *s, int &out) -> bool {
    if (s == nullptr || *s == '\0') return false;
    char *end = nullptr;
    const long v = std::strtol(s, &end, 10);
    if (end == s || *end != '\0') return false;
    out = static_cast<int>(v);
    return true;
  };
  auto parseU64Strict = [](const char *s, uint64_t &out) -> bool {
    if (s == nullptr || *s == '\0') return false;
    char *end = nullptr;
    const unsigned long long v = std::strtoull(s, &end, 10);
    if (end == s || *end != '\0') return false;
    out = static_cast<uint64_t>(v);
    return true;
  };

  for (int i = 1; i < argc; ++i) {
    if (std::strncmp(argv[i], "--leaf=", 7) == 0) leafPath = argv[i] + 7;
    else if (std::strncmp(argv[i], "--fp=", 5) == 0) fpPath = argv[i] + 5;
    else if (std::strncmp(argv[i], "--suite=", 8) == 0) suite = argv[i] + 8;
    else if (std::strncmp(argv[i], "--arms=", 7) == 0) armsStr = argv[i] + 7;
    else if (std::strncmp(argv[i], "--mode=", 7) == 0) mode = argv[i] + 7;
    else if (std::strncmp(argv[i], "--games=", 8) == 0) { if (!parseIntStrict(argv[i] + 8, numGames)) { std::fprintf(stderr, "Bad %s\n", argv[i]); return 1; } }
    else if (std::strncmp(argv[i], "--threads=", 10) == 0) { if (!parseIntStrict(argv[i] + 10, numThreads)) { std::fprintf(stderr, "Bad %s\n", argv[i]); return 1; } }
    else if (std::strncmp(argv[i], "--seed=", 7) == 0) { if (!parseU64Strict(argv[i] + 7, seed)) { std::fprintf(stderr, "Bad %s\n", argv[i]); return 1; } }
    else if (std::strncmp(argv[i], "--lambda-mode=", 14) == 0) lambdaModeStr = argv[i] + 14;
    else if (std::strncmp(argv[i], "--lambda-scale=", 15) == 0) { if (!parseFloatStrict(argv[i] + 15, lambdaScale)) { std::fprintf(stderr, "Bad %s\n", argv[i]); return 1; } }
    else if (std::strncmp(argv[i], "--lambda-override=", 18) == 0) { if (!parseFloatStrict(argv[i] + 18, lambdaOverride)) { std::fprintf(stderr, "Bad %s\n", argv[i]); return 1; } }
    else if (std::strncmp(argv[i], "--lambda-l6=", 12) == 0) { if (!parseFloatStrict(argv[i] + 12, lambdaL6)) { std::fprintf(stderr, "Bad %s\n", argv[i]); return 1; } }
    else if (std::strncmp(argv[i], "--lambda-l10=", 13) == 0) { if (!parseFloatStrict(argv[i] + 13, lambdaL10)) { std::fprintf(stderr, "Bad %s\n", argv[i]); return 1; } }
    else if (std::strncmp(argv[i], "--lambda-l14=", 13) == 0) { if (!parseFloatStrict(argv[i] + 13, lambdaL14)) { std::fprintf(stderr, "Bad %s\n", argv[i]); return 1; } }
    else if (std::strncmp(argv[i], "--rem-scale=", 12) == 0) { if (!parseFloatStrict(argv[i] + 12, remScale)) { std::fprintf(stderr, "Bad %s\n", argv[i]); return 1; } }
    else if (std::strncmp(argv[i], "--ks-bonus=", 11) == 0) { if (!parseFloatStrict(argv[i] + 11, ksBonus)) { std::fprintf(stderr, "Bad %s\n", argv[i]); return 1; } }
    else if (std::strncmp(argv[i], "--lambda-floor=", 15) == 0) { if (!parseFloatStrict(argv[i] + 15, lambdaFloor)) { std::fprintf(stderr, "Bad %s\n", argv[i]); return 1; } }
    else if (std::strncmp(argv[i], "--lambda-ceil=", 14) == 0) { if (!parseFloatStrict(argv[i] + 14, lambdaCeil)) { std::fprintf(stderr, "Bad %s\n", argv[i]); return 1; } }
    else if (std::strcmp(argv[i], "--no-taper") == 0) noTaper = true;
    else if (std::strcmp(argv[i], "--no-v-clamp") == 0) noVClamp = true;
    else if (std::strcmp(argv[i], "--fix-230-clear") == 0) fix230Clear = true;
    else if (std::strcmp(argv[i], "--no-exp-tt") == 0) useExpTT = false;
    else if (std::strncmp(argv[i], "--exp-b1=", 9) == 0) { if (!parseIntStrict(argv[i] + 9, expB1Override) || expB1Override < 1) { std::fprintf(stderr, "Bad %s\n", argv[i]); return 1; } hasExpB1 = true; }
    else if (std::strncmp(argv[i], "--exp-b2=", 9) == 0) { if (!parseIntStrict(argv[i] + 9, expB2Override) || expB2Override < 1) { std::fprintf(stderr, "Bad %s\n", argv[i]); return 1; } hasExpB2 = true; }
    else if (std::strncmp(argv[i], "--exp-b3=", 9) == 0) { if (!parseIntStrict(argv[i] + 9, expB3Override) || expB3Override < 1) { std::fprintf(stderr, "Bad %s\n", argv[i]); return 1; } hasExpB3 = true; }
    else if (std::strncmp(argv[i], "--exp-b4=", 9) == 0) { if (!parseIntStrict(argv[i] + 9, expB4Override) || expB4Override < 1) { std::fprintf(stderr, "Bad %s\n", argv[i]); return 1; } hasExpB4 = true; }
    else if (std::strncmp(argv[i], "--move-threads=", 15) == 0) { if (!parseIntStrict(argv[i] + 15, moveThreads) || (moveThreads != 1 && moveThreads != 7)) { std::fprintf(stderr, "Bad %s (must be 1 or 7)\n", argv[i]); return 1; } }
    else if (std::strncmp(argv[i], "--exp-margin2=", 14) == 0) { if (!parseFloatStrict(argv[i] + 14, expMargin2Override)) { std::fprintf(stderr, "Bad %s\n", argv[i]); return 1; } hasMargin2 = true; }
    else if (std::strncmp(argv[i], "--exp-margin3=", 14) == 0) { if (!parseFloatStrict(argv[i] + 14, expMargin3Override)) { std::fprintf(stderr, "Bad %s\n", argv[i]); return 1; } hasMargin3 = true; }
    else if (std::strncmp(argv[i], "--lcb-z=", 8) == 0) { if (!parseFloatStrict(argv[i] + 8, lcbZ)) { std::fprintf(stderr, "Bad %s\n", argv[i]); return 1; } }
    else if (std::strncmp(argv[i], "--screen-cap=", 13) == 0) { if (!parseIntStrict(argv[i] + 13, screenCap) || screenCap < 0) { std::fprintf(stderr, "Bad %s\n", argv[i]); return 1; } }
    else {
      std::fprintf(stderr, "Unknown argument: %s\n", argv[i]);
      return 1;
    }
  }
  if (numGames < 1 || numThreads < 1 || lambdaFloor > lambdaCeil) {
    std::fprintf(stderr, "Invalid parameters: require --games>=1, --threads>=1, lambdaFloor<=lambdaCeil\n");
    return 1;
  }

  auto mlp = std::make_unique<distill::LeafValueMlp>();
  auto fpModel = std::make_unique<distill::FastPolicyModel>();
  std::string err;
  if (!mlp->load(leafPath, &err)) {
    std::fprintf(stderr, "Failed to load leafValue MLP: %s\n", err.c_str());
    return 1;
  }
  if (!fpModel->load(fpPath, &err)) {
    std::fprintf(stderr, "Failed to load fastPolicy: %s\n", err.c_str());
    return 1;
  }

  std::vector<ArmKind> arms;
  if (armsStr == "2x2") {
    arms = {ArmKind::Prod, ArmKind::FpOldLeaf, ArmKind::OldFpMlp, ArmKind::Both};
  } else {
    size_t pos = 0;
    while (pos < armsStr.size()) {
      const size_t comma = armsStr.find(',', pos);
      const std::string tok = armsStr.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
      ArmKind ak{};
      if (!parseArm(tok, ak)) {
        std::fprintf(stderr, "Invalid arm: %s\n", tok.c_str());
        return 1;
      }
      arms.push_back(ak);
      if (comma == std::string::npos) break;
      pos = comma + 1;
    }
  }

  if (arms.empty()) {
    std::fprintf(stderr, "--arms must specify at least one arm\n");
    return 1;
  }

  SearchConfig cfg{};
  cfg.name = mode;
  if (lambdaModeStr == "legacy") cfg.lambdaMode = LambdaMode::Legacy;
  else if (lambdaModeStr == "flat") cfg.lambdaMode = LambdaMode::Flat;
  else if (lambdaModeStr == "rem_exact") cfg.lambdaMode = LambdaMode::RemExact;
  else {
    std::fprintf(stderr, "Unknown --lambda-mode=%s\n", lambdaModeStr.c_str());
    return 1;
  }
  cfg.lambdaScale = lambdaScale;
  cfg.lambdaOverride = lambdaOverride;
  cfg.lambdaL6 = lambdaL6;
  cfg.lambdaL10 = lambdaL10;
  cfg.lambdaL14 = lambdaL14;
  cfg.remScale = remScale;
  cfg.ksBonus = ksBonus;
  cfg.lambdaFloor = lambdaFloor;
  cfg.lambdaCeil = lambdaCeil;
  cfg.noTaper = noTaper;
  cfg.noVClamp = noVClamp;
  cfg.fix230Clear = fix230Clear;
  cfg.useExpTT = useExpTT;
  cfg.lcbZ = lcbZ;
  cfg.screenCap = screenCap;
  if (mode == "eval0") { cfg.playoutCount = 0; cfg.playoutLength = 0; cfg.pruningBreadth = 0; }
  else if (mode == "fast49") { cfg.playoutCount = 49; cfg.playoutLength = 2; cfg.pruningBreadth = 20; }
  else if (mode == "d3") { cfg.playoutCount = 49; cfg.playoutLength = 3; cfg.pruningBreadth = 12; }
  else if (mode == "d4") { cfg.playoutCount = 49; cfg.playoutLength = 4; cfg.pruningBreadth = 16; }
  else if (mode == "d6") { cfg.playoutCount = 49; cfg.playoutLength = 6; cfg.pruningBreadth = 12; }
  else if (mode == "d6_10x") { cfg.playoutCount = 490; cfg.playoutLength = 6; cfg.pruningBreadth = 12; }
  else if (mode == "d8") { cfg.playoutCount = 49; cfg.playoutLength = 8; cfg.pruningBreadth = 10; }
  else if (mode == "b12_49x2") { cfg.playoutCount = 49; cfg.playoutLength = 2; cfg.pruningBreadth = 12; }
  else if (mode == "b12_100x3") { cfg.playoutCount = 100; cfg.playoutLength = 3; cfg.pruningBreadth = 12; }
  else if (mode == "b12_343x3") { cfg.playoutCount = 343; cfg.playoutLength = 3; cfg.pruningBreadth = 12; }
  else if (mode == "b12_300x4") { cfg.playoutCount = 300; cfg.playoutLength = 4; cfg.pruningBreadth = 12; }
  else if (mode == "b12_400x5") { cfg.playoutCount = 400; cfg.playoutLength = 5; cfg.pruningBreadth = 12; }
  else if (mode == "b12_500x6") { cfg.playoutCount = 500; cfg.playoutLength = 6; cfg.pruningBreadth = 12; }
  else if (mode == "tmt3") { cfg.playoutCount = 1200; cfg.playoutLength = 3; cfg.pruningBreadth = -1; }
  else if (mode == "tmt6") { cfg.playoutCount = 1200; cfg.playoutLength = 6; cfg.pruningBreadth = -1; }
  else if (mode == "exp1_b12") { cfg.pruningBreadth = -2; cfg.expDepth = 1; cfg.expB1 = 12; cfg.expB2 = 0; cfg.playoutLength = 1; }
  else if (mode == "exp1_all") { cfg.pruningBreadth = -2; cfg.expDepth = 1; cfg.expB1 = 64; cfg.expB2 = 0; cfg.playoutLength = 1; }
  else if (mode == "exp2_top4") { cfg.pruningBreadth = -2; cfg.expDepth = 2; cfg.expB1 = 12; cfg.expB2 = 4; cfg.playoutLength = 2; }
  else if (mode == "exp2_top6") { cfg.pruningBreadth = -2; cfg.expDepth = 2; cfg.expB1 = 12; cfg.expB2 = 6; cfg.playoutLength = 2; }
  else if (mode == "exp2_top8") { cfg.pruningBreadth = -2; cfg.expDepth = 2; cfg.expB1 = 12; cfg.expB2 = 8; cfg.playoutLength = 2; }
  else if (mode == "exp2_b12") { cfg.pruningBreadth = -2; cfg.expDepth = 2; cfg.expB1 = 12; cfg.expB2 = 12; cfg.playoutLength = 2; }
  else if (mode == "exp2_b20_top6") { cfg.pruningBreadth = -2; cfg.expDepth = 2; cfg.expB1 = 20; cfg.expB2 = 6; cfg.playoutLength = 2; }
  else if (mode == "exp2_b20_top8") { cfg.pruningBreadth = -2; cfg.expDepth = 2; cfg.expB1 = 20; cfg.expB2 = 8; cfg.playoutLength = 2; }
  else if (mode == "exp2_adapt") { cfg.pruningBreadth = -2; cfg.expDepth = 2; cfg.expB1 = 16; cfg.expB2 = 8; cfg.expMargin2 = 0.45f; cfg.playoutLength = 2; }
  else if (mode == "exp3_top2") { cfg.pruningBreadth = -2; cfg.expDepth = 3; cfg.expB1 = 12; cfg.expB2 = 4; cfg.expB3 = 2; cfg.playoutLength = 3; }
  else if (mode == "exp3_top3") { cfg.pruningBreadth = -2; cfg.expDepth = 3; cfg.expB1 = 12; cfg.expB2 = 6; cfg.expB3 = 3; cfg.playoutLength = 3; }
  else if (mode == "exp3_adapt") { cfg.pruningBreadth = -2; cfg.expDepth = 3; cfg.expB1 = 16; cfg.expB2 = 6; cfg.expB3 = 3; cfg.expMargin2 = 0.45f; cfg.expMargin3 = 0.30f; cfg.playoutLength = 3; }
  else if (mode == "exp4_top2") { cfg.pruningBreadth = -2; cfg.expDepth = 4; cfg.expB1 = 12; cfg.expB2 = 6; cfg.expB3 = 3; cfg.expB4 = 2; cfg.playoutLength = 4; }
  else if (mode == "exp4_fast") { cfg.pruningBreadth = -2; cfg.expDepth = 4; cfg.expB1 = 12; cfg.expB2 = 4; cfg.expB3 = 2; cfg.expB4 = 2; cfg.playoutLength = 4; }
  else {
    std::fprintf(stderr, "Unknown --mode=%s\n", mode.c_str());
    return 1;
  }
  cfg.moveThreads = moveThreads;
  if (hasExpB1) cfg.expB1 = expB1Override;
  if (hasExpB2) cfg.expB2 = expB2Override;
  if (hasExpB3) cfg.expB3 = expB3Override;
  if (hasExpB4) cfg.expB4 = expB4Override;
  if (hasMargin2) cfg.expMargin2 = expMargin2Override;
  if (hasMargin3) cfg.expMargin3 = expMargin3Override;
  if (cfg.pruningBreadth == -2) {
    for (ArmKind ak : arms) {
      if (ak != ArmKind::OldFpMlp && ak != ArmKind::Both && ak != ArmKind::MlpRollout) {
        std::fprintf(stderr, "Mode %s requires an MLP arm (e.g. --arms=both), got %s\n",
                     mode.c_str(), armLabel(ak));
        return 1;
      }
    }
  }

  std::vector<RegimeSpec> regimes;
  if (suite == "anchors") {
    regimes = {
        {"10Hz L19 NNB (0->100)", "X.....", 19, 100, true, false, AGGRO},
        {"10Hz L19 NB  (0->100)", "X.....", 19, 100, true, true, AGGRO},
        {"10Hz L18 NNB (0->130)", "X.....", 18, 130, true, false, AGGRO},
        {"10Hz L18 NB  (0->130)", "X.....", 18, 130, true, true, AGGRO},
        {"30Hz L19 NB  (full19)", "X.", 19, 230, false, true, AGGRO},
    };
  } else if (suite == "unseen") {
    regimes = {
        {"12Hz L19 NB  (0->100)", "X....", 19, 100, true, true, AGGRO},
        {"15Hz L19 NB  (0->100)", "X...", 19, 100, true, true, AGGRO},
        {"20Hz L19 NB  (0->100)", "X..", 19, 100, true, true, AGGRO},
        {"20Hz L29 NB  (0->100)", "X..", 29, 100, true, true, AGGRO},
        {"30Hz L29 NB  (0->100)", "X.", 29, 100, true, true, AGGRO},
        {"10Hz 18->29  (0->230)", "X.....", 18, 230, false, true, AGGRO},
    };
  } else if (suite == "quick3") {
    regimes = {
        {"10Hz L19 NNB (0->100)", "X.....", 19, 100, true, false, AGGRO},
        {"10Hz L18 NNB (0->130)", "X.....", 18, 130, true, false, AGGRO},
        {"10Hz L18 NB  (0->130)", "X.....", 18, 130, true, true, AGGRO},
    };
  } else if (suite == "sci2") {
    regimes = {
        {"10Hz L19 NNB (0->100)", "X.....", 19, 100, true, false, AGGRO},
        {"10Hz L18 NB  (0->130)", "X.....", 18, 130, true, true, AGGRO},
    };
  } else if (suite == "l19nnb") {
    regimes = {
        {"10Hz L19 NNB (0->100)", "X.....", 19, 100, true, false, AGGRO},
    };
  } else if (suite == "l18nb") {
    regimes = {
        {"10Hz L18 NB  (0->130)", "X.....", 18, 130, true, true, AGGRO},
    };
  } else if (suite == "depth3") {
    regimes = {
        {"10Hz L19 NNB (0->100)", "X.....", 19, 100, true, false, AGGRO},
        {"10Hz L18 NB  (0->130)", "X.....", 18, 130, true, true, AGGRO},
        {"30Hz L19 NB  (full19)", "X.", 19, 230, false, true, AGGRO},
    };
  } else if (suite == "unseen_exp2") {
    regimes = {
        {"12Hz L19 NB  (0->100)", "X....", 19, 100, true, true, AGGRO},
        {"20Hz L19 NB  (0->100)", "X..", 19, 100, true, true, AGGRO},
        {"20Hz L29 NB  (0->100)", "X..", 29, 100, true, true, AGGRO},
        {"10Hz 18->29  (0->230)", "X.....", 18, 230, false, true, AGGRO},
        {"30Hz L19 NB  (full19)", "X.", 19, 230, false, true, AGGRO},
    };
  } else if (suite == "l18to29nnb") {
    regimes = {
        {"10Hz 18->29 NNB(0->230)", "X.....", 18, 230, false, false, AGGRO},
    };
  } else if (suite == "l18to29nb") {
    regimes = {
        {"10Hz 18->29 NB (0->230)", "X.....", 18, 230, false, true, AGGRO},
    };
  } else if (suite == "l18to29both") {
    regimes = {
        {"10Hz 18->29 NNB(0->230)", "X.....", 18, 230, false, false, AGGRO},
        {"10Hz 18->29 NB (0->230)", "X.....", 18, 230, false, true, AGGRO},
    };
  } else if (suite == "val_core") {
    regimes = {
        {"10Hz L19 NNB (0->100)", "X.....", 19, 100, true, false, AGGRO},
        {"10Hz L18 NNB (0->130)", "X.....", 18, 130, true, false, AGGRO},
        {"10Hz L18 NB  (0->130)", "X.....", 18, 130, true, true, AGGRO},
        {"30Hz L19 NB  (full19)", "X.", 19, 230, false, true, AGGRO},
        {"10Hz 18->29 NB (0->230)", "X.....", 18, 230, false, true, AGGRO},
        {"10Hz 18->29 NNB(0->230)", "X.....", 18, 230, false, false, AGGRO},
    };
  } else if (suite == "all") {
    regimes = {
        {"10Hz L19 NNB (0->100)", "X.....", 19, 100, true, false, AGGRO},
        {"10Hz L19 NB  (0->100)", "X.....", 19, 100, true, true, AGGRO},
        {"10Hz L18 NNB (0->130)", "X.....", 18, 130, true, false, AGGRO},
        {"10Hz L18 NB  (0->130)", "X.....", 18, 130, true, true, AGGRO},
        {"12Hz L19 NB  (0->100)", "X....", 19, 100, true, true, AGGRO},
        {"15Hz L19 NB  (0->100)", "X...", 19, 100, true, true, AGGRO},
        {"20Hz L19 NB  (0->100)", "X..", 19, 100, true, true, AGGRO},
        {"30Hz L19 NB  (full19)", "X.", 19, 230, false, true, AGGRO},
        {"20Hz L29 NB  (0->100)", "X..", 29, 100, true, true, AGGRO},
        {"30Hz L29 NB  (0->100)", "X.", 29, 100, true, true, AGGRO},
        {"10Hz 18->29  (0->230)", "X.....", 18, 230, false, true, AGGRO},
    };
  } else {
    std::fprintf(stderr, "Unknown --suite=%s\n", suite.c_str());
    return 1;
  }

  std::printf("Step 2.3 Paired Ablation (suite=%s, mode=%s, games=%d, seed=%llu, lamMode=%s, "
              "lamScale=%.2f, lamOv=%.2f, fix230=%d, softFloor=%d, expB=%d/%d/%d/%d, expM=%.2f/%.2f, tt=%d, mt=%d)\n",
              suite.c_str(), mode.c_str(), numGames, static_cast<unsigned long long>(seed),
              lambdaModeStr.c_str(), lambdaScale, lambdaOverride, static_cast<int>(fix230Clear),
              static_cast<int>(noVClamp), cfg.expB1, cfg.expB2, cfg.expB3, cfg.expB4,
              cfg.expMargin2, cfg.expMargin3, static_cast<int>(useExpTT), cfg.moveThreads);
  std::printf("--------------------------------------------------------------------------------"
              "----------------------------------------------------\n");
  for (const auto &reg : regimes) {
    std::vector<GameMetrics> baseRes;
    bool hasBase = false;
    for (ArmKind ak : arms) {
      double wallSec = 0.0;
      auto res = runArmSuite(reg, cfg, ak, fpModel.get(), mlp.get(), numGames, seed, numThreads,
                             wallSec);
      printArmSummary(reg.name, armLabel(ak), cfg, res, hasBase ? &baseRes : nullptr, wallSec);
      if (!hasBase) {
        baseRes = std::move(res);
        hasBase = true;
      }
    }
    std::printf("------------------------------------------------------------------------------"
                "------------------------------------------------------\n");
  }
  return 0;
}
