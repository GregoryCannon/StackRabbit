// Batched multi-game Expectimax Chance MCTS engine for 10 Hz NNB NES Tetris.
// Compiled as a shared library (.dylib) and driven in lockstep from Python via ctypes so
// 100-150 concurrent games expand 1 leaf per game per iteration (~2,800-4,200 boards/MPS call)
// with zero virtual-loss staleness.
//
// Four NES-Tetris-native pillars:
//   1. 7-head chance initialization: every new ChanceNode receives exact V(b', 0..6) on creation.
//   2. Quasi-stratified chance descent: argmax_{q alive} P_NES(q | prev) / (1 + n_piece[q]).
//   3. Scale-normalized PUCT + softmax-Q prior at decision nodes:
//        score(a) = (Q(a) - Q_min) / max(Q_max - Q_min, 0.05)
//                 + c_puct * P_a * sqrt(1 + N_d) / (1 + n_a).
//   4. Exact chance backup (sum_q P_NES(q | prev) * v_piece[q]) + configurable decision backup:
//        - backup_mode == 0 (MAX):  exact Bellman max(0.0, max_a Q(a))
//        - backup_mode == 1 (MEAN): visit-weighted running average of backed-up simulations.

#include "experimental/das_tablebase/core_20row.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace cmcts {

constexpr float kDeadSpawnTiebreak = -1.0e-4F;
constexpr float kMinSpread = 0.05F;
constexpr double kInvTransitionDenom = 1.0 / static_cast<double>(das::NES_TRANSITION_DENOM);

inline bool isSupportedStartLevel(int startLevel) noexcept {
  return startLevel == 18 || startLevel == 19 || startLevel == 29;
}

inline bool isValidBaseLines(int startLevel, bool fixedLevelMode, int baseLines) noexcept {
  if (baseLines == 0) {
    return true;
  }
  return (startLevel == 19) && (!fixedLevelMode) && (baseLines == 130);
}

inline uint8_t computeSpawnAliveMask(const uint16_t rows[das::BOARD_ROWS], int gravity) noexcept {
  // Fast path: if rows 0 and 1 are clear across cols 3..6 (mask 0x078), all 7 pieces spawn safely.
  if (((rows[0] | rows[1]) & 0x078U) == 0U) {
    return 0x7FU;
  }
  const das::Board20 b = das::Board20::fromRows(rows);
  uint8_t mask = 0U;
  for (int p = 0; p < das::NUM_PIECES; ++p) {
    if (das::hasAnyLegalMove10Hz(b, p, gravity)) {
      mask |= static_cast<uint8_t>(1U << p);
    }
  }
  return mask;
}

struct ChanceNode {
  uint16_t rows[das::BOARD_ROWS];
  int32_t lines = 0;
  int32_t level = 18;
  float immTeq = 0.0F;
  float seamTeq = 0.0F; // Non-zero only for terminal cap-crossing (hitCap != 0) nodes when seam mode is enabled
  float vChance = 0.0F; // Exact sum_q P_NES(q | prevPiece) * vPiece[q] (or seamTeq/tiebreak if terminal)
  float vPiece[das::NUM_PIECES] = {};
  int32_t nPiece[das::NUM_PIECES] = {};
  int32_t childDec[das::NUM_PIECES] = {-1, -1, -1, -1, -1, -1, -1};
  int32_t parentDec = -1;
  int32_t parentActIdx = -1;
  uint8_t prevPiece = 0U;
  uint8_t terminal = 0U;
  uint8_t hitCap = 0U;
  uint8_t aliveMask = 0U; // Bit q set iff piece q has >= 1 legal 10 Hz placement on this board

  float qValue() const noexcept { return immTeq + vChance; }

  void recomputeChanceValue() noexcept {
    if (terminal != 0U) {
      vChance = (hitCap != 0U) ? seamTeq : kDeadSpawnTiebreak;
      return;
    }
    double acc = 0.0;
    const int prevP = static_cast<int>(prevPiece);
    for (int q = 0; q < das::NUM_PIECES; ++q) {
      if ((aliveMask & static_cast<uint8_t>(1U << q)) == 0U) {
        continue;
      }
      const double prob = static_cast<double>(das::NES_TRANSITION_NUM[prevP][q]) * kInvTransitionDenom;
      acc += prob * static_cast<double>(vPiece[q]);
    }
    vChance = static_cast<float>(acc);
  }
};

struct DecisionNode {
  int32_t parentChance = -1;
  int32_t parentPiece = -1;
  int32_t firstAction = 0; // Index into GameTree::actionChance / prior / nAction / qAction
  int32_t numActions = 0;
  int32_t totalVisits = 0;
  float value = 0.0F; // Backed-up decision value (max_a Q(a) in MAX mode, running mean in MEAN mode)
};

struct PendingLeaf {
  int32_t gameIdx = -1;
  int32_t chanceId = -1;
  int32_t piece = -1;
  int32_t decId = -1;       // Newly allocated DecisionNode for (chanceId, piece)
  int32_t firstChance = -1; // First newly allocated child ChanceNode
  int32_t numChildren = 0;
};

struct FloorSlot {
  int32_t gameIdx = -1;
  int32_t chanceId = -1;
  int32_t piece = -1;
};

struct SeamNodeRef {
  int32_t gameIdx = -1;
  int32_t chanceId = -1;
};

struct DeadLeafRec {
  uint16_t rows[das::BOARD_ROWS];
  int32_t lines = 0;
  int32_t level = 18;
};

static constexpr int32_t kPendingDecId = -2;

struct VirtualPath {
  int32_t gameIdx = -1;
  int32_t chanceId = -1;
  int32_t piece = -1;
};

struct PendingTerminal {
  int32_t gameIdx = -1;
  int32_t chanceId = -1;
  int32_t piece = -1;
  float value = 0.0F;
  uint8_t clearAliveBit = 0U;
};

struct GameTree {
  bool active = false;
  int32_t rootDecId = -1;
  std::vector<int32_t> rootOrigCandIdx; // Maps root action a -> caller candidate index
  std::vector<ChanceNode> chances;
  std::vector<DecisionNode> decisions;
  // Flat per-action arrays indexed by [d.firstAction + a]
  std::vector<int32_t> actionChance;
  std::vector<float> actionPrior;
  std::vector<int32_t> actionVisits;
  std::vector<float> actionQ;

  void clear() noexcept {
    active = false;
    rootDecId = -1;
    rootOrigCandIdx.clear();
    chances.clear();
    decisions.clear();
    actionChance.clear();
    actionPrior.clear();
    actionVisits.clear();
    actionQ.clear();
  }
};

struct BatchMcts {
  int numGames = 0;
  int maxLines = 230;
  int startLevel = 18;
  bool fixedLevel = false;
  int baseLines = 0;
  float scoreUnit = 22800.0F;
  float vMax = 65.0F;
  float cPuct = 1.25F;
  float priorTemp = 0.25F;
  int backupMode = 0; // 0 = MAX, 1 = MEAN
  bool seamEnabled = false;
  int32_t maxDeadLeaves = 0;
  uint64_t deadLeavesSeen = 0ULL;
  uint64_t deadRngState = 0x9E3779B97F4A7C15ULL;
  std::vector<GameTree> trees;
  std::vector<PendingLeaf> pending;
  std::vector<SeamNodeRef> pendingSeam;
  std::vector<DeadLeafRec> deadLeaves;
  std::vector<VirtualPath> virtualPaths;
  std::vector<PendingTerminal> pendingTerminals;
  std::vector<FloorSlot> floorQueue;
  size_t floorHead = 0;

  uint64_t nextDeadRand() noexcept {
    uint64_t z = (deadRngState += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31U);
  }

  void recordDeadLeaf(const uint16_t rows[das::BOARD_ROWS], int32_t lines, int32_t level) {
    if (maxDeadLeaves <= 0) {
      return;
    }
    deadLeavesSeen += 1ULL;
    if (static_cast<int32_t>(deadLeaves.size()) < maxDeadLeaves) {
      DeadLeafRec rec;
      std::memcpy(rec.rows, rows, das::BOARD_ROWS * sizeof(uint16_t));
      rec.lines = lines;
      rec.level = level;
      deadLeaves.push_back(rec);
      return;
    }
    const uint64_t r = nextDeadRand() % deadLeavesSeen;
    if (r < static_cast<uint64_t>(maxDeadLeaves)) {
      auto &dst = deadLeaves[static_cast<size_t>(r)];
      std::memcpy(dst.rows, rows, das::BOARD_ROWS * sizeof(uint16_t));
      dst.lines = lines;
      dst.level = level;
    }
  }

  BatchMcts(int nGames, int maxL, int startLv, bool fixedLv, int baseL, float sUnit, float vM,
            float cp, float tP, int bMode)
      : numGames(nGames), maxLines(maxL), startLevel(startLv), fixedLevel(fixedLv),
        baseLines(baseL), scoreUnit(sUnit), vMax(vM), cPuct(cp), priorTemp(tP), backupMode(bMode),
        trees(static_cast<size_t>(nGames)) {
    pending.reserve(static_cast<size_t>(nGames));
    pendingSeam.reserve(static_cast<size_t>(nGames));
  }

  void computeSoftmaxPriors(GameTree &gt, int32_t decId) const noexcept {
    const DecisionNode &d = gt.decisions[static_cast<size_t>(decId)];
    if (d.numActions <= 0) {
      return;
    }
    if (d.numActions == 1) {
      gt.actionPrior[static_cast<size_t>(d.firstAction)] = 1.0F;
      return;
    }
    float maxQ = -std::numeric_limits<float>::infinity();
    for (int a = 0; a < d.numActions; ++a) {
      maxQ = std::max(maxQ, gt.actionQ[static_cast<size_t>(d.firstAction + a)]);
    }
    const double invT = 1.0 / static_cast<double>(priorTemp);
    double sumExp = 0.0;
    for (int a = 0; a < d.numActions; ++a) {
      const double z = (static_cast<double>(gt.actionQ[static_cast<size_t>(d.firstAction + a)])
                        - static_cast<double>(maxQ))
                       * invT;
      const double e = (z < -60.0) ? 0.0 : std::exp(z);
      gt.actionPrior[static_cast<size_t>(d.firstAction + a)] = static_cast<float>(e);
      sumExp += e;
    }
    if (sumExp > 0.0) {
      const double invS = 1.0 / sumExp;
      for (int a = 0; a < d.numActions; ++a) {
        gt.actionPrior[static_cast<size_t>(d.firstAction + a)] =
            static_cast<float>(static_cast<double>(gt.actionPrior[static_cast<size_t>(d.firstAction + a)])
                               * invS);
      }
    } else {
      const float unif = 1.0F / static_cast<float>(d.numActions);
      for (int a = 0; a < d.numActions; ++a) {
        gt.actionPrior[static_cast<size_t>(d.firstAction + a)] = unif;
      }
    }
  }

  int selectDecisionAction(const GameTree &gt, int32_t decId) const noexcept {
    const DecisionNode &d = gt.decisions[static_cast<size_t>(decId)];
    if (d.numActions <= 1) {
      return 0;
    }
    float qMin = gt.actionQ[static_cast<size_t>(d.firstAction)];
    float qMax = qMin;
    for (int a = 1; a < d.numActions; ++a) {
      const float q = gt.actionQ[static_cast<size_t>(d.firstAction + a)];
      qMin = std::min(qMin, q);
      qMax = std::max(qMax, q);
    }
    const float invScale = 1.0F / std::max(qMax - qMin, kMinSpread);
    const float sqrtN = std::sqrt(1.0F + static_cast<float>(d.totalVisits));

    int bestA = 0;
    float bestScore = -std::numeric_limits<float>::infinity();
    for (int a = 0; a < d.numActions; ++a) {
      const size_t idx = static_cast<size_t>(d.firstAction + a);
      const float qNorm = (gt.actionQ[idx] - qMin) * invScale;
      const float u = cPuct * gt.actionPrior[idx] * sqrtN
                      / (1.0F + static_cast<float>(gt.actionVisits[idx]));
      const float score = qNorm + u;
      if (score > bestScore) {
        bestScore = score;
        bestA = a;
      }
    }
    return bestA;
  }

  // Quasi-stratified chance selection:
  //   1. Visit every spawn-alive unvisited piece (nPiece[q] == 0) once first in descending P_NES
  //      order so 7 visits on a ChanceNode completes exact 2-ply expectimax over all 7 pieces.
  //   2. Once all alive pieces have nPiece[q] >= 1, pick argmax_q P_NES(q | prev) / (1 + nPiece[q])
  //      so deeper visits allocate in exact proportion to NES transition probabilities.
  // Returns -1 if no piece is spawn-alive (terminal board), or -2 if all alive pieces are
  // currently in-flight (`childDec[q] == kPendingDecId`) in a virtual-loss batch.
  int selectChancePiece(const ChanceNode &c) const noexcept {
    if (c.terminal != 0U || c.aliveMask == 0U) {
      return -1;
    }
    const int prevP = static_cast<int>(c.prevPiece);
    int bestUnvisited = -1;
    int bestUnvisitedNum = -1;
    int bestQ = -1;
    double bestRatio = -1.0;
    for (int q = 0; q < das::NUM_PIECES; ++q) {
      if ((c.aliveMask & static_cast<uint8_t>(1U << q)) == 0U) {
        continue;
      }
      if (c.childDec[q] == kPendingDecId) {
        continue;
      }
      const int num = static_cast<int>(das::NES_TRANSITION_NUM[prevP][q]);
      if (c.nPiece[q] == 0 && num > bestUnvisitedNum) {
        bestUnvisitedNum = num;
        bestUnvisited = q;
      }
      const double ratio = static_cast<double>(num) / (1.0 + static_cast<double>(c.nPiece[q]));
      if (ratio > bestRatio) {
        bestRatio = ratio;
        bestQ = q;
      }
    }
    if (bestUnvisited >= 0) {
      return bestUnvisited;
    }
    return (bestQ >= 0) ? bestQ : -2;
  }

  // Applies or undoes a virtual visit count along ancestors from (chanceId, piece) to root.
  // Leaves actionQ and DecisionNode::value untouched so PUCT only spreads exploration across
  // distinct branches inside a virtual-loss batch.
  void applyVirtualVisit(GameTree &gt, int32_t chanceId, int32_t piece,
                         int32_t delta) const noexcept {
    int32_t curChance = chanceId;
    int32_t curPiece = piece;
    while (curChance >= 0) {
      ChanceNode &c = gt.chances[static_cast<size_t>(curChance)];
      if (curPiece >= 0) {
        c.nPiece[curPiece] += delta;
      }
      const int32_t pDec = c.parentDec;
      const int32_t pAct = c.parentActIdx;
      if (pDec < 0) {
        break;
      }
      DecisionNode &d = gt.decisions[static_cast<size_t>(pDec)];
      gt.actionVisits[static_cast<size_t>(d.firstAction + pAct)] += delta;
      d.totalVisits += delta;
      curChance = d.parentChance;
      curPiece = d.parentPiece;
    }
  }

  void undoAllVirtualVisits() noexcept {
    for (auto it = virtualPaths.rbegin(); it != virtualPaths.rend(); ++it) {
      auto &gt = trees[static_cast<size_t>(it->gameIdx)];
      applyVirtualVisit(gt, it->chanceId, it->piece, -1);
    }
    virtualPaths.clear();
  }

  // Backs up a leaf decision value starting from a ChanceNode (and optional piece q) up to root.
  void backupFromChance(GameTree &gt, int32_t chanceId, int32_t piece, float leafDecVal) const noexcept {
    int32_t curChance = chanceId;
    int32_t curPiece = piece;
    float childVal = leafDecVal;

    while (curChance >= 0) {
      ChanceNode &c = gt.chances[static_cast<size_t>(curChance)];
      if (curPiece >= 0) {
        c.nPiece[curPiece] += 1;
        c.vPiece[curPiece] = childVal;
        c.recomputeChanceValue();
      }
      const float cQ = c.qValue();
      const int32_t pDec = c.parentDec;
      const int32_t pAct = c.parentActIdx;
      if (pDec < 0) {
        break;
      }

      DecisionNode &d = gt.decisions[static_cast<size_t>(pDec)];
      const size_t aIdx = static_cast<size_t>(d.firstAction + pAct);
      gt.actionVisits[aIdx] += 1;
      gt.actionQ[aIdx] = cQ;
      d.totalVisits += 1;

      if (backupMode == 0) {
        // MAX backup: exact Bellman maximum over actions (clamped >= 0.0 when no positive move)
        float bestQ = gt.actionQ[static_cast<size_t>(d.firstAction)];
        for (int a = 1; a < d.numActions; ++a) {
          bestQ = std::max(bestQ, gt.actionQ[static_cast<size_t>(d.firstAction + a)]);
        }
        d.value = std::max(0.0F, bestQ);
      } else {
        // MEAN backup: visit-weighted mean of current actionQ across visited actions
        double wSum = 0.0;
        for (int a = 0; a < d.numActions; ++a) {
          const size_t idx = static_cast<size_t>(d.firstAction + a);
          const int32_t vis = gt.actionVisits[idx];
          if (vis > 0) {
            wSum += static_cast<double>(vis) * static_cast<double>(std::max(0.0F, gt.actionQ[idx]));
          }
        }
        d.value = static_cast<float>(wSum / static_cast<double>(d.totalVisits));
      }

      childVal = d.value;
      curChance = d.parentChance;
      curPiece = d.parentPiece;
    }
  }

  // Allocates a new DecisionNode + child ChanceNodes for (selChance, selPiece) using precomputed
  // placements `pl`, emits all non-terminal children into `out_*`, and pushes a PendingLeaf.
  // Returns false only if `out_*` would overflow `maxOutBoards` or output pointers are null.
  bool expandLeafWithPlacements(GameTree &gt, int32_t gameIdx, int32_t selChance, int32_t selPiece,
                                const ChanceNode &parentCopy, const das::Board20 &b,
                                const das::PlacementList &pl, int maxOutBoards,
                                uint16_t *outRows, int32_t *outLines, int32_t *outLevel,
                                int &totalNtBoards, bool setChildDecImmediately = true) {
    // Check buffer capacity and output pointers before mutating tree vectors so errors leave
    // the GameTree completely uncorrupted.
    if (pl.count > 0 && (outRows == nullptr || outLines == nullptr || outLevel == nullptr)) {
      return false;
    }
    if (totalNtBoards + pl.count > maxOutBoards) {
      return false;
    }
    const float invScoreUnit = 1.0F / scoreUnit;
    const int32_t newDecId = static_cast<int32_t>(gt.decisions.size());
    const int32_t firstAct = static_cast<int32_t>(gt.actionChance.size());
    const int32_t firstCh = static_cast<int32_t>(gt.chances.size());
    const int32_t nChild = pl.count;

    gt.chances[static_cast<size_t>(selChance)].childDec[selPiece] =
        setChildDecImmediately ? newDecId : kPendingDecId;

    gt.decisions.emplace_back();
    auto &newD = gt.decisions[static_cast<size_t>(newDecId)];
    newD.parentChance = selChance;
    newD.parentPiece = selPiece;
    newD.firstAction = firstAct;
    newD.numActions = nChild;
    newD.totalVisits = 0;

    const size_t prevSeamSize = pendingSeam.size();
    gt.actionChance.resize(static_cast<size_t>(firstAct + nChild));
    gt.actionPrior.resize(static_cast<size_t>(firstAct + nChild), 0.0F);
    gt.actionVisits.resize(static_cast<size_t>(firstAct + nChild), 0);
    gt.actionQ.resize(static_cast<size_t>(firstAct + nChild), 0.0F);
    gt.chances.resize(static_cast<size_t>(firstCh + nChild));

    for (int j = 0; j < nChild; ++j) {
      const das::CompactPlacement &cp = pl.data[j];
      auto &cn = gt.chances[static_cast<size_t>(firstCh + j)];
      const uint8_t lc = das::applyPlacement20(b, selPiece, cp.rot, cp.x, cp.y, cn.rows);
      const int32_t childLines = parentCopy.lines + static_cast<int32_t>(lc);
      const int32_t childLevel =
          fixedLevel ? startLevel
                     : das::getLevelAfterLineClears20(parentCopy.level,
                                                      baseLines + parentCopy.lines,
                                                      static_cast<int>(lc));
      const float reward = static_cast<float>(das::nesRawScore(static_cast<int>(lc), childLevel));
      const uint8_t hitCap = (childLines >= maxLines) ? 1U : 0U;
      uint8_t aliveMask = 0U;
      uint8_t term = 1U;
      if (hitCap == 0U) {
        aliveMask = computeSpawnAliveMask(cn.rows, das::getGravity20(childLevel));
        term = (aliveMask != 0U) ? 0U : 1U;
      }
      cn.lines = childLines;
      cn.level = childLevel;
      cn.prevPiece = static_cast<uint8_t>(selPiece);
      cn.immTeq = reward * invScoreUnit;
      cn.seamTeq = 0.0F;
      cn.terminal = term;
      cn.hitCap = hitCap;
      cn.aliveMask = aliveMask;
      cn.parentDec = newDecId;
      cn.parentActIdx = j;
      gt.actionChance[static_cast<size_t>(firstAct + j)] = firstCh + j;

      if (term == 0U) {
        if (totalNtBoards >= maxOutBoards || outRows == nullptr || outLines == nullptr
            || outLevel == nullptr) {
          pendingSeam.resize(prevSeamSize);
          return false;
        }
        std::memcpy(outRows + static_cast<size_t>(totalNtBoards) * das::BOARD_ROWS, cn.rows,
                    das::BOARD_ROWS * sizeof(uint16_t));
        outLines[totalNtBoards] = childLines;
        outLevel[totalNtBoards] = childLevel;
        totalNtBoards += 1;
      } else {
        if (hitCap != 0U && seamEnabled) {
          pendingSeam.push_back(SeamNodeRef{gameIdx, firstCh + j});
        }
        cn.recomputeChanceValue();
        gt.actionQ[static_cast<size_t>(firstAct + j)] = cn.qValue();
      }
    }

    if (maxDeadLeaves > 0) {
      for (int j = 0; j < nChild; ++j) {
        const auto &cn = gt.chances[static_cast<size_t>(firstCh + j)];
        if (cn.terminal != 0U && cn.hitCap == 0U) {
          recordDeadLeaf(cn.rows, cn.lines, cn.level);
        }
      }
    }

    pending.push_back(PendingLeaf{gameIdx, selChance, selPiece, newDecId, firstCh, nChild});
    return true;
  }
};

} // namespace cmcts

extern "C" {

void *cmcts_create(int num_games, int max_lines, int start_level, int fixed_level, int base_lines,
                   float score_unit, float v_max, float c_puct, float prior_temp,
                   int backup_mode) noexcept {
  if (num_games <= 0 || max_lines <= 0 || !cmcts::isSupportedStartLevel(start_level)
      || !cmcts::isValidBaseLines(start_level, fixed_level != 0, base_lines)
      || !std::isfinite(score_unit) || score_unit <= 0.0F || !std::isfinite(v_max) || v_max <= 0.0F
      || !std::isfinite(c_puct) || c_puct < 0.0F || !std::isfinite(prior_temp)
      || prior_temp <= 0.0F || (backup_mode != 0 && backup_mode != 1)) {
    return nullptr;
  }
  try {
    return new cmcts::BatchMcts(num_games, max_lines, start_level, fixed_level != 0, base_lines,
                                score_unit, v_max, c_puct, prior_temp, backup_mode);
  } catch (...) {
    return nullptr;
  }
}

void cmcts_destroy(void *handle) noexcept {
  delete static_cast<cmcts::BatchMcts *>(handle);
}

// Enables/disables seam-payout tracking on terminal cap-crossing (`hitCap != 0`) children.
// When enabled, callers must supply root payouts via `cmcts_set_root_seam` and drain any pending
// interior seam nodes via `cmcts_get_pending_seam` + `cmcts_apply_seam_payouts` before backup.
int cmcts_set_seam_enabled(void *handle, int enabled) noexcept {
  if (handle == nullptr || (enabled != 0 && enabled != 1)) {
    return -1;
  }
  auto *m = static_cast<cmcts::BatchMcts *>(handle);
  if (!m->pending.empty() || !m->pendingSeam.empty() || !m->virtualPaths.empty()
      || !m->pendingTerminals.empty() || m->floorHead < m->floorQueue.size()) {
    return -1;
  }
  m->seamEnabled = (enabled != 0);
  return 0;
}

// Configures opt-in reservoir sampling of exact dead-spawn (`terminal != 0 && hitCap == 0`)
// interior leaves expanded inside the MCTS tree. Pass `max_dead_leaves == 0` to disable.
int cmcts_set_dead_leaf_cap(void *handle, int max_dead_leaves, uint64_t rng_seed) noexcept {
  if (handle == nullptr || max_dead_leaves < 0) {
    return -1;
  }
  try {
    auto *m = static_cast<cmcts::BatchMcts *>(handle);
    if (!m->pending.empty() || !m->pendingSeam.empty() || !m->virtualPaths.empty()
        || !m->pendingTerminals.empty() || m->floorHead < m->floorQueue.size()) {
      return -1;
    }
    if (max_dead_leaves > 0) {
      m->deadLeaves.reserve(static_cast<size_t>(max_dead_leaves));
    }
    m->maxDeadLeaves = max_dead_leaves;
    m->deadLeaves.clear();
    m->deadLeavesSeen = 0ULL;
    m->deadRngState = (rng_seed != 0ULL) ? rng_seed : 0x9E3779B97F4A7C15ULL;
    return 0;
  } catch (...) {
    return -1;
  }
}

// Queries or copies reservoir-sampled exact dead-spawn interior leaves collected since the last
// `cmcts_reset_roots`. When `max_out == 0`, returns the stored count without touching array outputs.
int cmcts_get_dead_leaves(void *handle, int max_out, uint16_t *out_rows, int32_t *out_lines,
                          int32_t *out_level, int64_t *out_total_seen) noexcept {
  if (handle == nullptr || max_out < 0) {
    return -1;
  }
  try {
    auto *m = static_cast<cmcts::BatchMcts *>(handle);
    if (!m->pending.empty() || !m->pendingSeam.empty() || !m->virtualPaths.empty()
        || !m->pendingTerminals.empty() || m->floorHead < m->floorQueue.size()) {
      return -1;
    }
    if (m->deadLeaves.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
      return -1;
    }
    const int nDead = static_cast<int>(m->deadLeaves.size());
    if (max_out == 0) {
      if (out_total_seen != nullptr) {
        *out_total_seen = static_cast<int64_t>(m->deadLeavesSeen);
      }
      return nDead;
    }
    if (nDead > max_out) {
      return -1;
    }
    if (nDead > 0 && (out_rows == nullptr || out_lines == nullptr || out_level == nullptr)) {
      return -1;
    }
    if (out_total_seen != nullptr) {
      *out_total_seen = static_cast<int64_t>(m->deadLeavesSeen);
    }
    for (int i = 0; i < nDead; ++i) {
      const auto &rec = m->deadLeaves[static_cast<size_t>(i)];
      std::memcpy(out_rows + static_cast<size_t>(i) * das::BOARD_ROWS, rec.rows,
                  das::BOARD_ROWS * sizeof(uint16_t));
      out_lines[i] = rec.lines;
      out_level[i] = rec.level;
    }
    return nDead;
  } catch (...) {
    return -1;
  }
}

// Sets continuation seam payouts (in caller Teq) on active root candidates with terminal && hitCap,
// updating root Q-values, root decision value, and softmax PUCT priors.
int cmcts_set_root_seam(void *handle, int total_full_cands, const float *seam_full) noexcept {
  if (handle == nullptr || total_full_cands < 0
      || (total_full_cands > 0 && seam_full == nullptr)) {
    return -1;
  }
  try {
    auto *m = static_cast<cmcts::BatchMcts *>(handle);
    if (!m->seamEnabled || !m->pending.empty() || !m->pendingSeam.empty()
        || !m->virtualPaths.empty() || !m->pendingTerminals.empty()
        || m->floorHead < m->floorQueue.size()) {
      return -1;
    }
    // Pre-validate all active root candidates before mutating any game tree.
    for (int g = 0; g < m->numGames; ++g) {
      const auto &gt = m->trees[static_cast<size_t>(g)];
      if (!gt.active || gt.rootDecId < 0) {
        continue;
      }
      const auto &rootD = gt.decisions[static_cast<size_t>(gt.rootDecId)];
      for (int a = 0; a < rootD.numActions; ++a) {
        const int origIdx = gt.rootOrigCandIdx[static_cast<size_t>(a)];
        if (origIdx < 0 || origIdx >= total_full_cands) {
          return -1;
        }
        const int32_t cId = gt.actionChance[static_cast<size_t>(rootD.firstAction + a)];
        const auto &cn = gt.chances[static_cast<size_t>(cId)];
        if (cn.terminal != 0U && cn.hitCap != 0U) {
          const float sv = seam_full[origIdx];
          if (!std::isfinite(sv) || sv < 0.0F) {
            return -1;
          }
        }
      }
    }
    for (int g = 0; g < m->numGames; ++g) {
      auto &gt = m->trees[static_cast<size_t>(g)];
      if (!gt.active || gt.rootDecId < 0) {
        continue;
      }
      auto &rootD = gt.decisions[static_cast<size_t>(gt.rootDecId)];
      if (rootD.numActions <= 0) {
        continue;
      }
      float bestRootQ = -std::numeric_limits<float>::infinity();
      bool updatedAny = false;
      for (int a = 0; a < rootD.numActions; ++a) {
        const int origIdx = gt.rootOrigCandIdx[static_cast<size_t>(a)];
        const int32_t cId = gt.actionChance[static_cast<size_t>(rootD.firstAction + a)];
        auto &cn = gt.chances[static_cast<size_t>(cId)];
        if (cn.terminal != 0U && cn.hitCap != 0U) {
          cn.seamTeq = seam_full[origIdx];
          cn.recomputeChanceValue();
          gt.actionQ[static_cast<size_t>(rootD.firstAction + a)] = cn.qValue();
          updatedAny = true;
        }
        bestRootQ = std::max(bestRootQ, gt.actionQ[static_cast<size_t>(rootD.firstAction + a)]);
      }
      if (updatedAny) {
        rootD.value = std::max(0.0F, bestRootQ);
        m->computeSoftmaxPriors(gt, gt.rootDecId);
      }
    }
    return 0;
  } catch (...) {
    return -1;
  }
}

// Queries or copies pending cap-crossing (`hitCap != 0`) interior ChanceNodes awaiting seam payouts.
// When `max_out == 0`, returns the count without touching output pointers.
int cmcts_get_pending_seam(void *handle, int max_out, uint16_t *out_rows, uint8_t *out_prev_piece,
                           int32_t *out_lines, int32_t *out_level) noexcept {
  if (handle == nullptr || max_out < 0) {
    return -1;
  }
  try {
    auto *m = static_cast<cmcts::BatchMcts *>(handle);
    if (m->pendingSeam.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
      return -1;
    }
    const int nSeam = static_cast<int>(m->pendingSeam.size());
    if (max_out == 0) {
      return nSeam;
    }
    if (nSeam > max_out) {
      return -1;
    }
    if (nSeam > 0
        && (out_rows == nullptr || out_prev_piece == nullptr || out_lines == nullptr)) {
      return -1;
    }
    for (int i = 0; i < nSeam; ++i) {
      const auto &ref = m->pendingSeam[static_cast<size_t>(i)];
      const auto &cn = m->trees[static_cast<size_t>(ref.gameIdx)].chances[static_cast<size_t>(ref.chanceId)];
      std::memcpy(out_rows + static_cast<size_t>(i) * das::BOARD_ROWS, cn.rows,
                  das::BOARD_ROWS * sizeof(uint16_t));
      out_prev_piece[i] = cn.prevPiece;
      out_lines[i] = cn.lines;
      if (out_level != nullptr) {
        out_level[i] = cn.level;
      }
    }
    return nSeam;
  } catch (...) {
    return -1;
  }
}

// Applies continuation seam payouts (in caller Teq) to all pending interior cap-crossing nodes
// and clears `pendingSeam`. Must be called before `cmcts_apply_evals_and_backup` when seam mode is enabled.
int cmcts_apply_seam_payouts(void *handle, int num_seam, const float *seam_vals) noexcept {
  if (handle == nullptr || num_seam < 0 || (num_seam > 0 && seam_vals == nullptr)) {
    return -1;
  }
  try {
    auto *m = static_cast<cmcts::BatchMcts *>(handle);
    if (!m->seamEnabled) {
      return -1;
    }
    if (static_cast<size_t>(num_seam) != m->pendingSeam.size()) {
      return -1;
    }
    for (int i = 0; i < num_seam; ++i) {
      const float sv = seam_vals[i];
      if (!std::isfinite(sv) || sv < 0.0F) {
        return -1;
      }
    }
    for (int i = 0; i < num_seam; ++i) {
      const auto &ref = m->pendingSeam[static_cast<size_t>(i)];
      auto &gt = m->trees[static_cast<size_t>(ref.gameIdx)];
      auto &cn = gt.chances[static_cast<size_t>(ref.chanceId)];
      cn.seamTeq = seam_vals[i];
      cn.recomputeChanceValue();
      const auto &dec = gt.decisions[static_cast<size_t>(cn.parentDec)];
      gt.actionQ[static_cast<size_t>(dec.firstAction + cn.parentActIdx)] = cn.qValue();
    }
    m->pendingSeam.clear();
    return 0;
  } catch (...) {
    return -1;
  }
}

// Resets all game trees for a new move and initializes root DecisionNodes + ply-1 ChanceNodes
// using exact 7-head NN evaluations `v7_all` (shape [total_cands, 7], ignored for terminal cands).
// `root_orig_idx` maps each selected root candidate i in 0..total_cands-1 to caller candidate index.
int cmcts_reset_roots(void *handle, const int32_t *game_offsets, const int32_t *root_orig_idx,
                      const uint16_t *rows, const uint8_t *piece, const int32_t *lines,
                      const int32_t *level, const float *reward_raw, const uint8_t *terminal,
                      const uint8_t *hit_cap, const float *v7_all) noexcept {
  if (handle == nullptr || game_offsets == nullptr) {
    return -1;
  }
  try {
    auto *m = static_cast<cmcts::BatchMcts *>(handle);
    m->pending.clear();
    m->pendingSeam.clear();
    m->deadLeaves.clear();
    m->deadLeavesSeen = 0ULL;
    m->virtualPaths.clear();
    m->pendingTerminals.clear();
    m->floorQueue.clear();
    m->floorHead = 0;
    const int totalCands = game_offsets[m->numGames];
    if (totalCands < 0) {
      return -1;
    }
    if (totalCands > 0
        && (root_orig_idx == nullptr || rows == nullptr || piece == nullptr || lines == nullptr
            || level == nullptr || reward_raw == nullptr || terminal == nullptr
            || hit_cap == nullptr || v7_all == nullptr)) {
      return -1;
    }

    const float invScoreUnit = 1.0F / m->scoreUnit;
    for (int g = 0; g < m->numGames; ++g) {
      auto &gt = m->trees[static_cast<size_t>(g)];
      gt.clear();
      const int st = game_offsets[g];
      const int en = game_offsets[g + 1];
      if (st < 0 || en < st || en > totalCands) {
        return -1;
      }
      const int cnt = en - st;
      if (cnt <= 0) {
        continue;
      }
      gt.active = true;
      gt.rootDecId = 0;
      gt.decisions.emplace_back();
      auto &rootD = gt.decisions[0];
      rootD.parentChance = -1;
      rootD.parentPiece = -1;
      rootD.firstAction = 0;
      rootD.numActions = cnt;
      rootD.totalVisits = 0;

      gt.rootOrigCandIdx.resize(static_cast<size_t>(cnt));
      gt.chances.resize(static_cast<size_t>(cnt));
      gt.actionChance.resize(static_cast<size_t>(cnt));
      gt.actionPrior.resize(static_cast<size_t>(cnt), 0.0F);
      gt.actionVisits.resize(static_cast<size_t>(cnt), 0);
      gt.actionQ.resize(static_cast<size_t>(cnt), 0.0F);

      float bestRootQ = -std::numeric_limits<float>::infinity();
      for (int a = 0; a < cnt; ++a) {
        const int ci = st + a;
        gt.rootOrigCandIdx[static_cast<size_t>(a)] = root_orig_idx[ci];
        auto &cn = gt.chances[static_cast<size_t>(a)];
        std::memcpy(cn.rows, rows + static_cast<size_t>(ci) * das::BOARD_ROWS,
                    das::BOARD_ROWS * sizeof(uint16_t));
        cn.lines = lines[ci];
        cn.level = level[ci];
        cn.prevPiece = piece[ci];
        if (cn.lines < 0 || cn.level < 0 || cn.prevPiece >= das::NUM_PIECES
            || !std::isfinite(reward_raw[ci])) {
          return -1;
        }
        cn.immTeq = reward_raw[ci] * invScoreUnit;
        cn.seamTeq = 0.0F;
        cn.terminal = terminal[ci];
        cn.hitCap = hit_cap[ci];
        cn.parentDec = 0;
        cn.parentActIdx = a;
        if (cn.terminal == 0U) {
          cn.aliveMask = cmcts::computeSpawnAliveMask(cn.rows, das::getGravity20(cn.level));
          if (cn.aliveMask == 0U) {
            cn.terminal = 1U;
            cn.hitCap = 0U;
          } else {
            const float *v7 = v7_all + static_cast<size_t>(ci) * das::NUM_PIECES;
            for (int q = 0; q < das::NUM_PIECES; ++q) {
              if ((cn.aliveMask & static_cast<uint8_t>(1U << q)) != 0U) {
                const float rawV = v7[q];
                if (!std::isfinite(rawV)) {
                  return -1;
                }
                cn.vPiece[q] = std::clamp(rawV, 0.0F, m->vMax);
              } else {
                cn.vPiece[q] = 0.0F;
              }
            }
          }
        }
        cn.recomputeChanceValue();
        gt.actionChance[static_cast<size_t>(a)] = a;
        const float q0 = cn.qValue();
        gt.actionQ[static_cast<size_t>(a)] = q0;
        bestRootQ = std::max(bestRootQ, q0);
      }
      gt.decisions[0].value = std::max(0.0F, bestRootQ);
      m->computeSoftmaxPriors(gt, 0);
    }
    return 0;
  } catch (...) {
    return -1;
  }
}

// Performs 1 lockstep MCTS selection + C++ move-generation pass across all active games.
// For each active game with >= 2 root moves:
//   - Descends alternating Decision (scale-normalized PUCT) & Chance (quasi-stratified) nodes.
//   - If a terminal ChanceNode is hit, backs it up immediately in C++ (0 boards emitted).
//   - Otherwise allocates a new DecisionNode + child ChanceNodes for all legal placements of the
//     selected piece and emits all non-terminal children into `out_*` for batched MPS 7-head eval.
// Returns the number of non-terminal boards written to `out_*` (0 if all hit terminals; -1 error).
int cmcts_select_and_expand_batch(void *handle, int max_out_boards, uint16_t *out_rows,
                                  int32_t *out_lines, int32_t *out_level,
                                  int32_t *out_pending_leaves) noexcept {
  if (handle == nullptr || max_out_boards < 0 || out_pending_leaves == nullptr
      || (max_out_boards > 0
          && (out_rows == nullptr || out_lines == nullptr || out_level == nullptr))) {
    return -1;
  }
  try {
    auto *m = static_cast<cmcts::BatchMcts *>(handle);
    if (!m->pending.empty() || !m->pendingSeam.empty() || !m->virtualPaths.empty()
        || !m->pendingTerminals.empty() || m->floorHead < m->floorQueue.size()) {
      return -1; // Must complete pending evals and any queued floor pass before searching
    }

    das::PlacementList pl;
    int totalNtBoards = 0;

    for (int g = 0; g < m->numGames; ++g) {
      auto &gt = m->trees[static_cast<size_t>(g)];
      if (!gt.active || gt.rootDecId < 0) {
        continue;
      }
      if (gt.decisions[static_cast<size_t>(gt.rootDecId)].numActions <= 1) {
        continue;
      }

      int32_t curDec = gt.rootDecId;
      int32_t selChance = -1;
      int32_t selPiece = -1;
      bool hitTerminal = false;

      // Tree depth is bounded by maxLines + maxPieces (well under 2048); guard against any bug.
      for (int depth = 0; depth < 512; ++depth) {
        const int a = m->selectDecisionAction(gt, curDec);
        const cmcts::DecisionNode &d = gt.decisions[static_cast<size_t>(curDec)];
        const int32_t cId = gt.actionChance[static_cast<size_t>(d.firstAction + a)];
        const cmcts::ChanceNode &c = gt.chances[static_cast<size_t>(cId)];
        if (c.terminal != 0U) {
          selChance = cId;
          hitTerminal = true;
          break;
        }
        const int q = m->selectChancePiece(c);
        if (q < 0) {
          selChance = cId;
          hitTerminal = true;
          break;
        }
        const int32_t nextDec = c.childDec[q];
        if (nextDec < 0) {
          selChance = cId;
          selPiece = q;
          break;
        }
        curDec = nextDec;
      }

      if (hitTerminal || selChance < 0) {
        if (selChance >= 0) {
          m->backupFromChance(gt, selChance, -1, 0.0F);
        }
        continue;
      }
      if (selPiece < 0) {
        // Depth cap hit without reaching a leaf: back up current node value
        const cmcts::DecisionNode &d = gt.decisions[static_cast<size_t>(curDec)];
        m->backupFromChance(gt, d.parentChance, d.parentPiece, d.value);
        continue;
      }

      // Expand (selChance, selPiece)
      const cmcts::ChanceNode parentCopy = gt.chances[static_cast<size_t>(selChance)];
      const das::Board20 b = das::Board20::fromRows(parentCopy.rows);
      const das::TuckSetupInfo tucks = das::computeTuckSetupInfo(b);
      const int grav = das::getGravity20(parentCopy.level);
      das::findPlacements10Hz(b, tucks, selPiece, grav, pl);

      if (pl.count == 0) {
        // Piece has zero legal placements -> exact 0.0 continuation
        gt.chances[static_cast<size_t>(selChance)].aliveMask &=
            static_cast<uint8_t>(~(1U << selPiece));
        m->backupFromChance(gt, selChance, selPiece, 0.0F);
        continue;
      }

      if (!m->expandLeafWithPlacements(gt, g, selChance, selPiece, parentCopy, b, pl,
                                       max_out_boards, out_rows, out_lines, out_level,
                                       totalNtBoards)) {
        m->pending.clear();
        m->pendingSeam.clear();
        return -1;
      }
    }

    *out_pending_leaves = static_cast<int32_t>(m->pending.size());
    return totalNtBoards;
  } catch (...) {
    return -1;
  }
}

// Intra-tree virtual-loss batching for low-latency live play (e.g. batch_games == 1 on MPS).
// Selects up to `leaves_per_game` leaves per active game per call, applying temporary virtual
// visit counts so PUCT spreads exploration across distinct branches and marking expanded slots
// `kPendingDecId` so two selections in the same batch cannot double-expand the same leaf.
// Terminal backups are deferred until `cmcts_apply_evals_and_backup` undoes all virtual visits,
// keeping both MAX and MEAN backups exact.
int cmcts_select_and_expand_vloss_batch(void *handle, int leaves_per_game, int max_out_boards,
                                        uint16_t *out_rows, int32_t *out_lines, int32_t *out_level,
                                        int32_t *out_pending_leaves,
                                        int32_t *out_sims_consumed) noexcept {
  if (handle == nullptr || leaves_per_game <= 0 || max_out_boards < 0
      || out_pending_leaves == nullptr || out_sims_consumed == nullptr
      || (max_out_boards > 0
          && (out_rows == nullptr || out_lines == nullptr || out_level == nullptr))) {
    return -1;
  }
  try {
    auto *m = static_cast<cmcts::BatchMcts *>(handle);
    if (!m->pending.empty() || !m->pendingSeam.empty() || !m->virtualPaths.empty()
        || !m->pendingTerminals.empty() || m->floorHead < m->floorQueue.size()) {
      return -1;
    }

    das::PlacementList pl;
    int totalNtBoards = 0;
    int simsConsumed = 0;

    for (int g = 0; g < m->numGames; ++g) {
      auto &gt = m->trees[static_cast<size_t>(g)];
      if (!gt.active || gt.rootDecId < 0) {
        continue;
      }
      if (gt.decisions[static_cast<size_t>(gt.rootDecId)].numActions <= 1) {
        continue;
      }

      int gameSims = 0;
      for (int k = 0; k < leaves_per_game; ++k) {
        int32_t curDec = gt.rootDecId;
        int32_t selChance = -1;
        int32_t selPiece = -1;
        bool hitTerminal = false;
        bool blockedPending = false;

        for (int depth = 0; depth < 512; ++depth) {
          const int a = m->selectDecisionAction(gt, curDec);
          const cmcts::DecisionNode &d = gt.decisions[static_cast<size_t>(curDec)];
          const int32_t cId = gt.actionChance[static_cast<size_t>(d.firstAction + a)];
          const cmcts::ChanceNode &c = gt.chances[static_cast<size_t>(cId)];
          if (c.terminal != 0U) {
            selChance = cId;
            hitTerminal = true;
            break;
          }
          const int q = m->selectChancePiece(c);
          if (q == -2) {
            blockedPending = true;
            break;
          }
          if (q < 0) {
            selChance = cId;
            hitTerminal = true;
            break;
          }
          const int32_t nextDec = c.childDec[q];
          if (nextDec == cmcts::kPendingDecId) {
            blockedPending = true;
            break;
          }
          if (nextDec < 0) {
            selChance = cId;
            selPiece = q;
            break;
          }
          curDec = nextDec;
        }

        if (blockedPending) {
          break; // All preferred branches in flight; flush MPS batch now
        }
        if (hitTerminal || selChance < 0) {
          if (selChance >= 0) {
            m->pendingTerminals.push_back(cmcts::PendingTerminal{g, selChance, -1, 0.0F, 0U});
            m->applyVirtualVisit(gt, selChance, -1, 1);
            m->virtualPaths.push_back(cmcts::VirtualPath{g, selChance, -1});
            gameSims += 1;
          }
          continue;
        }
        if (selPiece < 0) {
          const cmcts::DecisionNode &d = gt.decisions[static_cast<size_t>(curDec)];
          m->pendingTerminals.push_back(
              cmcts::PendingTerminal{g, d.parentChance, d.parentPiece, d.value, 0U});
          m->applyVirtualVisit(gt, d.parentChance, d.parentPiece, 1);
          m->virtualPaths.push_back(cmcts::VirtualPath{g, d.parentChance, d.parentPiece});
          gameSims += 1;
          continue;
        }

        const cmcts::ChanceNode parentCopy = gt.chances[static_cast<size_t>(selChance)];
        const das::Board20 b = das::Board20::fromRows(parentCopy.rows);
        const das::TuckSetupInfo tucks = das::computeTuckSetupInfo(b);
        const int grav = das::getGravity20(parentCopy.level);
        das::findPlacements10Hz(b, tucks, selPiece, grav, pl);

        if (pl.count == 0) {
          m->pendingTerminals.push_back(
              cmcts::PendingTerminal{g, selChance, selPiece, 0.0F, 1U});
          m->applyVirtualVisit(gt, selChance, selPiece, 1);
          m->virtualPaths.push_back(cmcts::VirtualPath{g, selChance, selPiece});
          gameSims += 1;
          continue;
        }

        if (totalNtBoards + pl.count > max_out_boards) {
          // Return partial batch cleanly instead of failing when intra-tree batch fills buffer
          if (gameSims > 0 || simsConsumed > 0) {
            break;
          }
          m->undoAllVirtualVisits();
          m->pending.clear();
          m->pendingSeam.clear();
          m->pendingTerminals.clear();
          return -1;
        }

        if (!m->expandLeafWithPlacements(gt, g, selChance, selPiece, parentCopy, b, pl,
                                         max_out_boards, out_rows, out_lines, out_level,
                                         totalNtBoards, /*setChildDecImmediately=*/false)) {
          for (const auto &leaf : m->pending) {
            auto &lgt = m->trees[static_cast<size_t>(leaf.gameIdx)];
            lgt.chances[static_cast<size_t>(leaf.chanceId)].childDec[leaf.piece] = -1;
          }
          m->undoAllVirtualVisits();
          m->pending.clear();
          m->pendingSeam.clear();
          m->pendingTerminals.clear();
          return -1;
        }
        m->applyVirtualVisit(gt, selChance, selPiece, 1);
        m->virtualPaths.push_back(cmcts::VirtualPath{g, selChance, selPiece});
        gameSims += 1;
      }
      simsConsumed = std::max(simsConsumed, gameSims);
    }

    *out_pending_leaves = static_cast<int32_t>(m->pending.size());
    *out_sims_consumed = static_cast<int32_t>(simsConsumed);
    return totalNtBoards;
  } catch (...) {
    return -1;
  }
}

// Applies the batched 7-head NN evaluations `v7_nt` (shape [num_nt_boards, 7]) to all pending
// non-terminal children from `cmcts_select_and_expand_batch` (or `_vloss_batch`), initializes
// softmax priors, and backs up every pending leaf (and deferred terminal) to its game's root.
int cmcts_apply_evals_and_backup(void *handle, int num_nt_boards, const float *v7_nt) noexcept {
  if (handle == nullptr || num_nt_boards < 0 || (num_nt_boards > 0 && v7_nt == nullptr)) {
    return -1;
  }
  try {
    auto *m = static_cast<cmcts::BatchMcts *>(handle);
    if (m->seamEnabled && !m->pendingSeam.empty()) {
      return -1; // Fail-fast: caller must supply seam payouts via cmcts_apply_seam_payouts first
    }
    m->undoAllVirtualVisits();
    int cursor = 0;

    for (const auto &leaf : m->pending) {
      auto &gt = m->trees[static_cast<size_t>(leaf.gameIdx)];
      gt.chances[static_cast<size_t>(leaf.chanceId)].childDec[leaf.piece] = leaf.decId;
      auto &dec = gt.decisions[static_cast<size_t>(leaf.decId)];
      float bestQ = -std::numeric_limits<float>::infinity();

      for (int j = 0; j < leaf.numChildren; ++j) {
        auto &cn = gt.chances[static_cast<size_t>(leaf.firstChance + j)];
        if (cn.terminal == 0U) {
          if (cursor >= num_nt_boards) {
            m->pending.clear();
            m->pendingTerminals.clear();
            return -1;
          }
          const float *v7 = v7_nt + static_cast<size_t>(cursor) * das::NUM_PIECES;
          cursor += 1;
          for (int q = 0; q < das::NUM_PIECES; ++q) {
            if ((cn.aliveMask & static_cast<uint8_t>(1U << q)) != 0U) {
              const float rawV = v7[q];
              if (!std::isfinite(rawV)) {
                m->pending.clear();
                m->pendingTerminals.clear();
                return -1;
              }
              cn.vPiece[q] = std::clamp(rawV, 0.0F, m->vMax);
            } else {
              cn.vPiece[q] = 0.0F;
            }
          }
          cn.recomputeChanceValue();
        }
        const float qj = cn.qValue();
        gt.actionQ[static_cast<size_t>(dec.firstAction + j)] = qj;
        bestQ = std::max(bestQ, qj);
      }

      dec.value = std::max(0.0F, bestQ);
      m->computeSoftmaxPriors(gt, leaf.decId);
      m->backupFromChance(gt, leaf.chanceId, leaf.piece, dec.value);
    }

    if (cursor != num_nt_boards) {
      m->pending.clear();
      m->pendingTerminals.clear();
      return -1;
    }
    for (const auto &pt : m->pendingTerminals) {
      auto &gt = m->trees[static_cast<size_t>(pt.gameIdx)];
      if (pt.clearAliveBit != 0U && pt.piece >= 0) {
        gt.chances[static_cast<size_t>(pt.chanceId)].aliveMask &=
            static_cast<uint8_t>(~(1U << pt.piece));
      }
      m->backupFromChance(gt, pt.chanceId, pt.piece, pt.value);
    }
    m->pending.clear();
    m->pendingTerminals.clear();
    return 0;
  } catch (...) {
    return -1;
  }
}

// Writes final root Q-values (and optional visit counts) back into caller's candidate-indexed array.
// Caller initializes `out_q_full` to -1e9F before calling so un-expanded moves stay masked.
int cmcts_get_root_q(void *handle, int total_full_cands, float *out_q_full,
                     int32_t *out_visits_full) noexcept {
  if (handle == nullptr || total_full_cands < 0 || (total_full_cands > 0 && out_q_full == nullptr)) {
    return -1;
  }
  try {
    auto *m = static_cast<cmcts::BatchMcts *>(handle);
    if (!m->pending.empty() || !m->pendingSeam.empty()) {
      return -1;
    }
    for (int g = 0; g < m->numGames; ++g) {
      const auto &gt = m->trees[static_cast<size_t>(g)];
      if (!gt.active || gt.rootDecId < 0) {
        continue;
      }
      const auto &rootD = gt.decisions[static_cast<size_t>(gt.rootDecId)];
      for (int a = 0; a < rootD.numActions; ++a) {
        const int origIdx = gt.rootOrigCandIdx[static_cast<size_t>(a)];
        if (origIdx < 0 || origIdx >= total_full_cands) {
          return -1;
        }
        out_q_full[origIdx] = gt.actionQ[static_cast<size_t>(rootD.firstAction + a)];
        if (out_visits_full != nullptr) {
          out_visits_full[origIdx] = gt.actionVisits[static_cast<size_t>(rootD.firstAction + a)];
        }
      }
    }
    return 0;
  } catch (...) {
    return -1;
  }
}

// Exports root 7-head piece values (and optional per-piece visit counts) into caller's
// candidate-indexed arrays. Caller initializes `out_v7_full` (and optional `out_n_piece_full`)
// to zero before calling. Terminal and spawn-blocked piece slots are written as 0.
int cmcts_get_root_v7(void *handle, int total_full_cands, float *out_v7_full,
                      int32_t *out_n_piece_full) noexcept {
  if (handle == nullptr || total_full_cands < 0
      || (total_full_cands > 0 && out_v7_full == nullptr)) {
    return -1;
  }
  try {
    auto *m = static_cast<cmcts::BatchMcts *>(handle);
    if (!m->pending.empty() || !m->pendingSeam.empty()) {
      return -1;
    }
    for (int g = 0; g < m->numGames; ++g) {
      const auto &gt = m->trees[static_cast<size_t>(g)];
      if (!gt.active || gt.rootDecId < 0) {
        continue;
      }
      const auto &rootD = gt.decisions[static_cast<size_t>(gt.rootDecId)];
      for (int a = 0; a < rootD.numActions; ++a) {
        const int origIdx = gt.rootOrigCandIdx[static_cast<size_t>(a)];
        if (origIdx < 0 || origIdx >= total_full_cands) {
          return -1;
        }
        const int32_t cId = gt.actionChance[static_cast<size_t>(rootD.firstAction + a)];
        const auto &cn = gt.chances[static_cast<size_t>(cId)];
        float *dstV = out_v7_full + static_cast<size_t>(origIdx) * das::NUM_PIECES;
        int32_t *dstN = (out_n_piece_full != nullptr)
                            ? (out_n_piece_full + static_cast<size_t>(origIdx) * das::NUM_PIECES)
                            : nullptr;
        for (int q = 0; q < das::NUM_PIECES; ++q) {
          const bool alive = (cn.terminal == 0U)
                             && ((cn.aliveMask & static_cast<uint8_t>(1U << q)) != 0U);
          dstV[q] = alive ? cn.vPiece[q] : 0.0F;
          if (dstN != nullptr) {
            dstN[q] = alive ? cn.nPiece[q] : 0;
          }
        }
      }
    }
    return 0;
  } catch (...) {
    return -1;
  }
}

// Queues all unvisited spawn-alive (root_cand, piece) floor slots across kept root actions
// (including single-move forced `numActions == 1` games) so every kept supervised sibling reaches
// nPiece[q] >= 1 via batched `cmcts_expand_floor_chunk` + `cmcts_apply_evals_and_backup`.
int cmcts_queue_floor_slots(void *handle, int total_full_cands, const uint8_t *cand_keep_mask,
                            int32_t *out_queued) noexcept {
  if (handle == nullptr || total_full_cands < 0 || out_queued == nullptr
      || (total_full_cands > 0 && cand_keep_mask == nullptr)) {
    return -1;
  }
  try {
    auto *m = static_cast<cmcts::BatchMcts *>(handle);
    if (!m->pending.empty() || !m->pendingSeam.empty()) {
      return -1;
    }
    m->floorQueue.clear();
    m->floorHead = 0;
    for (int g = 0; g < m->numGames; ++g) {
      const auto &gt = m->trees[static_cast<size_t>(g)];
      if (!gt.active || gt.rootDecId < 0) {
        continue;
      }
      const auto &rootD = gt.decisions[static_cast<size_t>(gt.rootDecId)];
      for (int a = 0; a < rootD.numActions; ++a) {
        const int origIdx = gt.rootOrigCandIdx[static_cast<size_t>(a)];
        if (origIdx < 0 || origIdx >= total_full_cands) {
          m->floorQueue.clear();
          m->floorHead = 0;
          return -1;
        }
        if (cand_keep_mask[origIdx] == 0U) {
          continue;
        }
        const int32_t cId = gt.actionChance[static_cast<size_t>(rootD.firstAction + a)];
        const auto &cn = gt.chances[static_cast<size_t>(cId)];
        if (cn.terminal != 0U) {
          continue;
        }
        for (int q = 0; q < das::NUM_PIECES; ++q) {
          if ((cn.aliveMask & static_cast<uint8_t>(1U << q)) == 0U) {
            continue;
          }
          if (cn.nPiece[q] == 0) {
            if (cn.childDec[q] >= 0) {
              m->floorQueue.clear();
              m->floorHead = 0;
              return -1; // Inconsistent tree state: expanded child with zero visits
            }
            m->floorQueue.push_back(cmcts::FloorSlot{g, cId, q});
          }
        }
      }
    }
    *out_queued = static_cast<int32_t>(m->floorQueue.size());
    return 0;
  } catch (...) {
    return -1;
  }
}

// Expands one chunk of queued floor slots (bounded by `max_out_boards`) into `m->pending` and
// `out_*` for batched MPS 7-head evaluation via `cmcts_apply_evals_and_backup`.
// Sets `*out_remaining` to the number of unexpanded slots remaining in `m->floorQueue`.
int cmcts_expand_floor_chunk(void *handle, int max_out_boards, uint16_t *out_rows,
                             int32_t *out_lines, int32_t *out_level,
                             int32_t *out_pending_leaves, int32_t *out_remaining) noexcept {
  if (handle == nullptr || max_out_boards <= 0 || out_rows == nullptr || out_lines == nullptr
      || out_level == nullptr || out_pending_leaves == nullptr || out_remaining == nullptr) {
    return -1;
  }
  try {
    auto *m = static_cast<cmcts::BatchMcts *>(handle);
    if (!m->pending.empty() || !m->pendingSeam.empty()) {
      return -1;
    }
    das::PlacementList pl;
    int totalNtBoards = 0;
    const size_t qSize = m->floorQueue.size();

    while (m->floorHead < qSize) {
      const auto fs = m->floorQueue[m->floorHead];
      if (fs.gameIdx < 0 || fs.gameIdx >= m->numGames || fs.piece < 0
          || fs.piece >= das::NUM_PIECES) {
        m->pending.clear();
        m->pendingSeam.clear();
        m->floorQueue.clear();
        m->floorHead = 0;
        return -1;
      }
      auto &gt = m->trees[static_cast<size_t>(fs.gameIdx)];
      if (!gt.active || fs.chanceId < 0
          || static_cast<size_t>(fs.chanceId) >= gt.chances.size()) {
        m->pending.clear();
        m->pendingSeam.clear();
        m->floorQueue.clear();
        m->floorHead = 0;
        return -1;
      }
      const cmcts::ChanceNode parentCopy = gt.chances[static_cast<size_t>(fs.chanceId)];
      if (parentCopy.terminal != 0U || parentCopy.nPiece[fs.piece] > 0
          || parentCopy.childDec[fs.piece] >= 0) {
        m->floorHead += 1;
        continue;
      }
      const das::Board20 b = das::Board20::fromRows(parentCopy.rows);
      const das::TuckSetupInfo tucks = das::computeTuckSetupInfo(b);
      const int grav = das::getGravity20(parentCopy.level);
      das::findPlacements10Hz(b, tucks, fs.piece, grav, pl);

      if (pl.count == 0) {
        gt.chances[static_cast<size_t>(fs.chanceId)].aliveMask &=
            static_cast<uint8_t>(~(1U << fs.piece));
        m->backupFromChance(gt, fs.chanceId, fs.piece, 0.0F);
        m->floorHead += 1;
        continue;
      }
      if (pl.count > max_out_boards) {
        m->pending.clear();
        m->pendingSeam.clear();
        m->floorQueue.clear();
        m->floorHead = 0;
        return -1;
      }
      if (totalNtBoards > 0 && totalNtBoards + pl.count > max_out_boards) {
        break;
      }
      if (!m->expandLeafWithPlacements(gt, fs.gameIdx, fs.chanceId, fs.piece, parentCopy, b, pl,
                                       max_out_boards, out_rows, out_lines, out_level,
                                       totalNtBoards)) {
        m->pending.clear();
        m->pendingSeam.clear();
        m->floorQueue.clear();
        m->floorHead = 0;
        return -1;
      }
      m->floorHead += 1;
    }

    if (m->floorHead >= qSize) {
      m->floorQueue.clear();
      m->floorHead = 0;
    }
    *out_pending_leaves = static_cast<int32_t>(m->pending.size());
    *out_remaining = static_cast<int32_t>(m->floorQueue.size() - m->floorHead);
    return totalNtBoards;
  } catch (...) {
    return -1;
  }
}

} // extern "C"
