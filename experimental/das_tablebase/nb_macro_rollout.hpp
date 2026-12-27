#ifndef DAS_TABLEBASE_NB_MACRO_ROLLOUT_HPP
#define DAS_TABLEBASE_NB_MACRO_ROLLOUT_HPP

// NN-guided discovery & shared executable rollout engine for Policy-Closed MDP
// macro-transitions (SRMAC002 / SRMRO002). Separated from nb_macro_graph.hpp so solver_20row.hpp
// remains strictly independent of NNUE headers in Closed-MDP mode.

#include "nb_macro_graph.hpp"
#include "nnue_20row.hpp"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace das::macro {

// Per-thread direct-mapped cache for frozen guide NNUE evaluations (BoardKey primary table +
// lazily allocated RawBoard25 companion table for >= 10-hole boards). Stores exact bit-identical
// outputs from TinyDasNet::forwardFeatures so 1T == MT parity holds strictly while avoiding
// redundant NN forward passes across adjacent rollout steps, beam branches, and commuting pairs.
class MacroNnCache {
public:
  static constexpr size_t NUM_SLOTS = 65536;
  static constexpr size_t MASK = NUM_SLOTS - 1;
  static constexpr size_t RAW_SLOTS = 16384; // ~0.9 MiB/thread, lazily allocated on first !fitsKey
  static constexpr size_t RAW_MASK = RAW_SLOTS - 1;
  static_assert(NUM_SLOTS > 0 && (NUM_SLOTS & (NUM_SLOTS - 1)) == 0,
                "MacroNnCache::NUM_SLOTS must be a power of two");
  static_assert(RAW_SLOTS > 0 && (RAW_SLOTS & (RAW_SLOTS - 1)) == 0,
                "MacroNnCache::RAW_SLOTS must be a power of two");

  struct Entry {
    BoardKey key = EMPTY_KEY;
    float vals[NUM_PIECES] = {};
  };

  struct RawEntry {
    RawBoard25 board{};
    uint8_t occupied = 0U;
    float vals[NUM_PIECES] = {};
  };

  MacroNnCache() : slots_(NUM_SLOTS) {}

  void clear() noexcept {
    for (auto &e : slots_) {
      e.key = EMPTY_KEY;
    }
    for (auto &re : rawSlots_) {
      re.occupied = 0U;
    }
  }

  void evalCached(const TinyDasNet &nn, const uint16_t rows[BOARD_ROWS], BoardKey key, int gravity,
                  float featBuf[NN_MAX_INPUT_DIM], float outVals[NUM_PIECES]) noexcept {
    Entry &e = slots_[static_cast<size_t>(hashBoardKeySlot(key)) & MASK];
    if (e.key == key) {
      std::memcpy(outVals, e.vals, sizeof(e.vals));
      return;
    }
    extractNnFeatures20(rows, nn.featureVersion, featBuf, gravity, nullptr, nn.inputSpeed);
    nn.forwardFeatures(featBuf, e.vals);
    e.key = key;
    std::memcpy(outVals, e.vals, sizeof(e.vals));
  }

  void evalCachedRaw(const TinyDasNet &nn, const uint16_t rows[BOARD_ROWS], int gravity,
                     float featBuf[NN_MAX_INPUT_DIM], float outVals[NUM_PIECES]) {
    if (rawSlots_.empty()) {
      rawSlots_.resize(RAW_SLOTS);
    }
    const RawBoard25 rb = encodeRawBoard25(rows);
    RawEntry &e = rawSlots_[static_cast<size_t>(hashRawBoard25(rb)) & RAW_MASK];
    if (e.occupied != 0U && e.board == rb) {
      std::memcpy(outVals, e.vals, sizeof(e.vals));
      return;
    }
    extractNnFeatures20(rows, nn.featureVersion, featBuf, gravity, nullptr, nn.inputSpeed);
    nn.forwardFeatures(featBuf, e.vals);
    e.board = rb;
    e.occupied = 1U;
    std::memcpy(outVals, e.vals, sizeof(e.vals));
  }

private:
  std::vector<Entry> slots_;
  std::vector<RawEntry> rawSlots_;
};

inline void insertTopBeam(int maxKeep, int candidateIdx, double candidateVal, int &count,
                          int *topIdx, double *topVal) noexcept {
  if (maxKeep <= 0) {
    return;
  }
  int pos = 0;
  if (count < maxKeep) {
    pos = count++;
  } else if (candidateVal > topVal[maxKeep - 1]) {
    pos = maxKeep - 1;
  } else {
    return;
  }
  while (pos > 0 && candidateVal > topVal[pos - 1]) {
    topVal[pos] = topVal[pos - 1];
    topIdx[pos] = topIdx[pos - 1];
    --pos;
  }
  topVal[pos] = candidateVal;
  topIdx[pos] = candidateIdx;
}

// Reusable per-thread scratch for shared macro rollout execution.
struct Beam3RolloutScratch {
  PlacementList pl1;
  PlacementList pl2;
  uint16_t rows1[MAX_PLACEMENTS][BOARD_ROWS];
  uint8_t lc1[MAX_PLACEMENTS];
  BoardKey k1[MAX_PLACEMENTS];
  uint8_t fits1[MAX_PLACEMENTS];
  uint16_t rows2[BOARD_ROWS];
  float feat[NN_MAX_INPUT_DIM];
  MacroNnCache nnCache;
};

inline void evalNnAllFlexible(const TinyDasNet &nn, const uint16_t rows[BOARD_ROWS], bool fits,
                              BoardKey key, int gravity, float featBuf[NN_MAX_INPUT_DIM],
                              MacroNnCache &cache, float outVals[NUM_PIECES]) {
  if (fits) {
    cache.evalCached(nn, rows, key, gravity, featBuf, outVals);
    return;
  }
  cache.evalCachedRaw(nn, rows, gravity, featBuf, outVals);
}

inline double evalNnPieceFlexible(const TinyDasNet &nn, const uint16_t rows[BOARD_ROWS], bool fits,
                                  BoardKey key, int piece, int gravity,
                                  float featBuf[NN_MAX_INPUT_DIM], MacroNnCache &cache) {
  float vals[NUM_PIECES];
  evalNnAllFlexible(nn, rows, fits, key, gravity, featBuf, cache, vals);
  const double v = static_cast<double>(vals[piece]);
  return std::isfinite(v) ? std::max(0.0, v) : 0.0;
}

inline double evalNnExpectedCondFlexible(const TinyDasNet &nn, const uint16_t rows[BOARD_ROWS],
                                         bool fits, BoardKey key, int prevPiece, int gravity,
                                         RngMode rngMode, float featBuf[NN_MAX_INPUT_DIM],
                                         MacroNnCache &cache) {
  float vals[NUM_PIECES];
  evalNnAllFlexible(nn, rows, fits, key, gravity, featBuf, cache, vals);
  double ev = 0.0;
  for (int n = 0; n < NUM_PIECES; ++n) {
    const double vn = std::isfinite(vals[n]) ? std::max(0.0, static_cast<double>(vals[n])) : 0.0;
    ev += pieceTransitionProb(rngMode, prevPiece, n) * vn;
  }
  return ev;
}

struct RolloutOutcome {
  MacroEndpoint12 endpoint{};
  bool reentered = false;
  bool died = false;
  bool timedOut = false;
};

struct Beam3StepResult {
  int chosenIdx = -1;
  uint8_t lc = 0;
  uint32_t coreChildId = INVALID_BOARD_ID;
};

// Shared single-step rollout selector supporting fixed beam-K and adaptive crisis beam
// (NoSnap by default; optional forceSnap). Evaluates !fitsKey (>= 10-hole) boards directly via
// guideNn rather than clamping to 0.0, matching runtime 2-ply NN move selection.
// Populates sc.rows1[chosenIdx] on success and returns chosenIdx < 0 on top-out.
inline Beam3StepResult
pickMacroRolloutStep(const Board20 &b, int curP, int nextP, const FlatBoardIndex &coreIndex,
                     const TinyDasNet &guideNn, int gravity, InputSpeed inputSpeed, RngMode rngMode,
                     const StepDiscountTable20 &disc, const MacroRolloutPolicy &policy,
                     Beam3RolloutScratch &sc) {
  assert(policy.beamWidth >= 1 && policy.beamWidth <= MACRO_MAX_BEAM_WIDTH);
  Beam3StepResult res{};
  const TuckSetupInfo t1 = computeTuckSetupInfo(b);
  findPlacements(b, t1, curP, gravity, sc.pl1, inputSpeed);
  if (sc.pl1.count == 0) {
    return res;
  }

  const int maxH = (b.topNonEmptyRow < BOARD_ROWS) ? (BOARD_ROWS - b.topNonEmptyRow) : 0;
  const bool isCrisis = policy.isAdaptive() && ((b.numHoles > 0U) || (maxH >= policy.crisisMinH));
  const int effBeam = std::min(sc.pl1.count, isCrisis ? policy.crisisBeam : policy.beamWidth);
  const bool full2Ply = (!policy.forceSnap) && (effBeam >= sc.pl1.count);

  int snapIdx = -1;
  double snapBestQ = -1e30;
  int topIdx[MAX_PLACEMENTS];
  double topVal[MAX_PLACEMENTS];
  int beamCount = 0;

  for (int i = 0; i < sc.pl1.count; ++i) {
    const CompactPlacement &p = sc.pl1.data[i];
    sc.lc1[i] = applyPlacement20(b, curP, p.rot, p.x, p.y, sc.rows1[i]);
    const int sr =
        (sc.lc1[i] == 0)
            ? std::max(0, std::min(static_cast<int>(b.topNonEmptyRow), static_cast<int>(p.y)))
            : 0;
    sc.fits1[i] = encodeBoardKey(sc.rows1[i], sc.k1[i], sr) ? 1U : 0U;
    if (full2Ply) {
      topIdx[beamCount++] = i;
    } else {
      const double v1 = evalNnPieceFlexible(guideNn, sc.rows1[i], sc.fits1[i] != 0U, sc.k1[i],
                                            nextP, gravity, sc.feat, sc.nnCache);
      const double q1 = REWARD_NORM_TETRIS[sc.lc1[i]] + disc.f[sc.lc1[i]] * v1;
      if (policy.forceSnap && sc.fits1[i] && coreIndex.findFiltered(sc.k1[i]) != INVALID_BOARD_ID) {
        if (q1 > snapBestQ) {
          snapBestQ = q1;
          snapIdx = i;
        }
      }
      insertTopBeam(effBeam, i, q1, beamCount, topIdx, topVal);
    }
  }

  int chosen = -1;
  if (policy.forceSnap && snapIdx >= 0) {
    chosen = snapIdx;
  } else {
    double best2Q = -1e30;
    for (int bi = 0; bi < beamCount; ++bi) {
      const int i = topIdx[bi];
      const Board20 b1 = Board20::fromRows(sc.rows1[i]);
      const TuckSetupInfo t2 = computeTuckSetupInfo(b1);
      findPlacements(b1, t2, nextP, gravity, sc.pl2, inputSpeed);
      if (sc.pl2.count == 0) {
        const double q = REWARD_NORM_TETRIS[sc.lc1[i]];
        if (chosen < 0 || q > best2Q) {
          best2Q = q;
          chosen = i;
        }
        continue;
      }
      double bestChild2 = -1e30;
      for (int j = 0; j < sc.pl2.count; ++j) {
        const CompactPlacement &p2 = sc.pl2.data[j];
        const uint8_t lc2 = applyPlacement20(b1, nextP, p2.rot, p2.x, p2.y, sc.rows2);
        const int sr2 =
            (lc2 == 0)
                ? std::max(0, std::min(static_cast<int>(b1.topNonEmptyRow), static_cast<int>(p2.y)))
                : 0;
        BoardKey k2{};
        const bool fits2 = encodeBoardKey(sc.rows2, k2, sr2);
        const double v2 = evalNnExpectedCondFlexible(guideNn, sc.rows2, fits2, k2, nextP, gravity,
                                                     rngMode, sc.feat, sc.nnCache);
        const double q2 = REWARD_NORM_TETRIS[lc2] + disc.f[lc2] * v2;
        if (q2 > bestChild2) {
          bestChild2 = q2;
        }
      }
      const double totQ = REWARD_NORM_TETRIS[sc.lc1[i]] + disc.f[sc.lc1[i]] * bestChild2;
      if (chosen < 0 || totQ > best2Q) {
        best2Q = totQ;
        chosen = i;
      }
    }
    if (chosen < 0) {
      chosen = topIdx[0];
    }
  }

  res.chosenIdx = chosen;
  res.lc = sc.lc1[chosen];
  res.coreChildId = sc.fits1[chosen] ? coreIndex.findFiltered(sc.k1[chosen]) : INVALID_BOARD_ID;
  return res;
}

// Shared executable rollout policy (NoSnap by default; supports fixed beam-K and adaptive crisis
// beam). Used identically by build_macro_graph_20row (--mode=rollout and --mode=verify) and tests.
inline RolloutOutcome runMacroRollout(const uint16_t startRows[BOARD_ROWS], int startCurP,
                                      int startNextP, const FlatBoardIndex &coreIndex,
                                      const TinyDasNet &guideNn, int gravity, InputSpeed inputSpeed,
                                      RngMode rngMode, const StepDiscountTable20 &disc, Rng &rng,
                                      int hMax, const MacroRolloutPolicy &policy,
                                      Beam3RolloutScratch &sc) {
  assert(hMax >= 1 && hMax <= MACRO_MAX_HMAX);
  assert(policy.beamWidth >= 1 && policy.beamWidth <= MACRO_MAX_BEAM_WIDTH);

  RolloutOutcome out{};
  out.endpoint.reentryBoardId = MACRO_DEAD_ID;
  out.endpoint.statDiscReward = 0.0f;
  out.endpoint.rawNormReward60 = 0U;
  out.endpoint.metaPacked = 0U;

  uint16_t curRows[BOARD_ROWS];
  std::memcpy(curRows, startRows, sizeof(curRows));
  int curP = startCurP;
  int nextP = startNextP;

  double discReward = 0.0;
  double cumDisc = 1.0;
  uint32_t rawRew60 = 0U;
  uint32_t totalLines = 0U;

  for (int step = 0; step < hMax; ++step) {
    const Board20 b = Board20::fromRows(curRows);
    const Beam3StepResult sr = pickMacroRolloutStep(b, curP, nextP, coreIndex, guideNn, gravity,
                                                    inputSpeed, rngMode, disc, policy, sc);
    if (sr.chosenIdx < 0) {
      out.died = true;
      out.endpoint.reentryBoardId = MACRO_DEAD_ID;
      out.endpoint.statDiscReward = static_cast<float>(discReward);
      out.endpoint.rawNormReward60 = static_cast<uint16_t>(std::min<uint32_t>(rawRew60, 65535U));
      out.endpoint.metaPacked = MacroEndpoint12::packMeta(
          0, static_cast<uint8_t>(std::min<uint32_t>(totalLines, MACRO_MAX_PACKED_LINES)),
          static_cast<uint8_t>(std::min<int>(step, MACRO_MAX_PACKED_PIECES)));
      return out;
    }

    discReward += cumDisc * REWARD_NORM_TETRIS[sr.lc];
    rawRew60 += REWARD_NORM_TETRIS_60[sr.lc];
    cumDisc *= disc.f[sr.lc];
    totalLines += sr.lc;

    if (sr.coreChildId != INVALID_BOARD_ID) {
      out.reentered = true;
      out.endpoint.reentryBoardId = sr.coreChildId;
      out.endpoint.statDiscReward = static_cast<float>(discReward);
      out.endpoint.rawNormReward60 = static_cast<uint16_t>(std::min<uint32_t>(rawRew60, 65535U));
      out.endpoint.metaPacked = MacroEndpoint12::packMeta(
          nextP, static_cast<uint8_t>(std::min<uint32_t>(totalLines, MACRO_MAX_PACKED_LINES)),
          static_cast<uint8_t>(std::min<int>(step + 1, MACRO_MAX_PACKED_PIECES)));
      return out;
    }

    std::memcpy(curRows, sc.rows1[sr.chosenIdx], sizeof(curRows));
    curP = nextP;
    nextP = rng.sampleNextPiece(rngMode, curP);
  }

  out.timedOut = true;
  out.endpoint.reentryBoardId = MACRO_DEAD_ID;
  out.endpoint.statDiscReward = static_cast<float>(discReward);
  out.endpoint.rawNormReward60 = static_cast<uint16_t>(std::min<uint32_t>(rawRew60, 65535U));
  out.endpoint.metaPacked = MacroEndpoint12::packMeta(
      0, static_cast<uint8_t>(std::min<uint32_t>(totalLines, MACRO_MAX_PACKED_LINES)),
      static_cast<uint8_t>(std::min<int>(hMax, MACRO_MAX_PACKED_PIECES)));
  return out;
}

inline RolloutOutcome runBeam3Rollout(const uint16_t startRows[BOARD_ROWS], int startCurP,
                                      int startNextP, const FlatBoardIndex &coreIndex,
                                      const TinyDasNet &guideNn, int gravity, InputSpeed inputSpeed,
                                      RngMode rngMode, const StepDiscountTable20 &disc, Rng &rng,
                                      int hMax, int beamWidth, bool forceSnap,
                                      Beam3RolloutScratch &sc) {
  return runMacroRollout(startRows, startCurP, startNextP, coreIndex, guideNn, gravity, inputSpeed,
                         rngMode, disc, rng, hMax, MacroRolloutPolicy::fixed(beamWidth, forceSnap),
                         sc);
}

// Exact discovery helper for one core board: discovers all Opt 1 allOut and (optionally)
// Opt 2 competitive double-miss exits for all (curP, nextP) in 0..48.
struct DiscoveredRawEdge {
  RawBoard25 macroBoard;
  uint8_t pn;
  uint8_t lc1;
  uint8_t lc2;
  uint8_t flags;
};

struct DiscoverScratch {
  PlacementList pl1;
  PlacementList pl2;
  uint16_t rows1[MAX_PLACEMENTS][BOARD_ROWS];
  uint8_t lc1[MAX_PLACEMENTS];
  BoardKey k1[MAX_PLACEMENTS];
  uint8_t fits1[MAX_PLACEMENTS];
  uint8_t inCore1[MAX_PLACEMENTS];
  float nnRow1[MAX_PLACEMENTS][NUM_PIECES];
  uint16_t rows2[BOARD_ROWS];
  float feat[NN_MAX_INPUT_DIM];
  MacroNnCache nnCache;
};

inline void discoverBoardMacroEdges(BoardKey boardKey, const FlatBoardIndex &coreIndex,
                                    const TinyDasNet &guideNn, int gravity, InputSpeed inputSpeed,
                                    RngMode rngMode, const StepDiscountTable20 &disc, int beamWidth,
                                    bool includeOpt2, double opt2MinGain, DiscoverScratch &sc,
                                    std::vector<DiscoveredRawEdge> &outEdges) {
  assert(beamWidth >= 1 && beamWidth <= MACRO_MAX_BEAM_WIDTH);
  const Board20 board = Board20::fromKey(boardKey);
  const TuckSetupInfo tucks = computeTuckSetupInfo(board);

  for (int curP = 0; curP < NUM_PIECES; ++curP) {
    findPlacements(board, tucks, curP, gravity, sc.pl1, inputSpeed);
    if (sc.pl1.count == 0) {
      continue;
    }

    uint8_t anyInCore1 = 0U;
    uint8_t anyTb2Mask = 0U;
    for (int i = 0; i < sc.pl1.count; ++i) {
      const CompactPlacement &p = sc.pl1.data[i];
      sc.lc1[i] = applyPlacement20(board, curP, p.rot, p.x, p.y, sc.rows1[i]);
      const int sr =
          (sc.lc1[i] == 0)
              ? std::max(0, std::min(static_cast<int>(board.topNonEmptyRow), static_cast<int>(p.y)))
              : 0;
      sc.fits1[i] = encodeBoardKey(sc.rows1[i], sc.k1[i], sr) ? 1U : 0U;
      sc.inCore1[i] =
          (sc.fits1[i] && coreIndex.findFiltered(sc.k1[i]) != INVALID_BOARD_ID) ? 1U : 0U;
      if (sc.inCore1[i]) {
        anyInCore1 = 1U;
      }
    }

    if (!anyInCore1) {
      for (int i = 0; i < sc.pl1.count; ++i) {
        const Board20 b1 = Board20::fromRows(sc.rows1[i]);
        const TuckSetupInfo t1 = computeTuckSetupInfo(b1);
        detail::BoardSurfHoles20 surf1{};
        surf1.initFromBoard(b1);
        for (int nextP = 0; nextP < NUM_PIECES; ++nextP) {
          if ((anyTb2Mask & (1U << nextP)) != 0U) {
            continue;
          }
          findPlacements(b1, t1, nextP, gravity, sc.pl2, inputSpeed);
          bool hit2 = false;
          for (int j = 0; j < sc.pl2.count; ++j) {
            const CompactPlacement &p2 = sc.pl2.data[j];
            uint64_t sh54 = 0;
            const detail::SurfHolesLc0Status st =
                detail::computeSurfHolesLc0(b1, surf1, nextP, p2.rot, p2.x, p2.y, sh54);
            if (st == detail::SurfHolesLc0Status::OverflowHoles) {
              continue;
            }
            if (st == detail::SurfHolesLc0Status::FastLc0
                && !coreIndex.mayContainSurfHolesHash(FlatBoardIndex::hashSurfHoles54(sh54))) {
              continue;
            }
            const uint8_t lc2 = applyPlacement20(b1, nextP, p2.rot, p2.x, p2.y, sc.rows2);
            const int sr2 = (lc2 == 0) ? std::max(0, std::min(static_cast<int>(b1.topNonEmptyRow),
                                                              static_cast<int>(p2.y)))
                                       : 0;
            BoardKey k2{};
            if (encodeBoardKey(sc.rows2, k2, sr2)
                && coreIndex.findFiltered(k2) != INVALID_BOARD_ID) {
              hit2 = true;
              break;
            }
          }
          if (hit2) {
            anyTb2Mask |= static_cast<uint8_t>(1U << nextP);
          }
        }
        if (anyTb2Mask == 0x7FU) {
          break;
        }
      }
    }

    const uint8_t allOutMask = anyInCore1 ? 0U : static_cast<uint8_t>(0x7FU & ~anyTb2Mask);
    if (allOutMask == 0U && !includeOpt2) {
      continue;
    }

    for (int i = 0; i < sc.pl1.count; ++i) {
      evalNnAllFlexible(guideNn, sc.rows1[i], sc.fits1[i] != 0U, sc.k1[i], gravity, sc.feat,
                        sc.nnCache, sc.nnRow1[i]);
    }

    for (int nextP = 0; nextP < NUM_PIECES; ++nextP) {
      const bool isAllOut = ((allOutMask & (1U << nextP)) != 0U);
      if (!isAllOut && !includeOpt2) {
        continue;
      }

      int topIdx[MACRO_MAX_BEAM_WIDTH];
      double topVal[MACRO_MAX_BEAM_WIDTH];
      int beamCount = 0;
      for (int i = 0; i < sc.pl1.count; ++i) {
        const double rawV1 = static_cast<double>(sc.nnRow1[i][nextP]);
        const double v1 = std::isfinite(rawV1) ? std::max(0.0, rawV1) : 0.0;
        const double q1 = REWARD_NORM_TETRIS[sc.lc1[i]] + disc.f[sc.lc1[i]] * v1;
        insertTopBeam(beamWidth, i, q1, beamCount, topIdx, topVal);
      }

      if (!isAllOut && (beamCount == 0 || sc.inCore1[topIdx[0]] != 0U)) {
        continue;
      }

      bool haveBestMiss = false;
      double bestMissQ = -1e30;
      RawBoard25 bestMissBoard{};
      uint8_t bestMissLc1 = 0U;
      uint8_t bestMissLc2 = 0U;

      bool haveBestCore = false;
      double bestCoreQ = -1e30;

      for (int bi = 0; bi < beamCount; ++bi) {
        const int i = topIdx[bi];
        const Board20 b1 = Board20::fromRows(sc.rows1[i]);
        const TuckSetupInfo t2 = computeTuckSetupInfo(b1);
        findPlacements(b1, t2, nextP, gravity, sc.pl2, inputSpeed);
        if (sc.pl2.count == 0) {
          if (sc.inCore1[i]) {
            const double q = REWARD_NORM_TETRIS[sc.lc1[i]];
            if (!haveBestCore || q > bestCoreQ) {
              bestCoreQ = q;
              haveBestCore = true;
            }
          }
          continue;
        }

        double bestChildCore2 = -1e30;
        bool hasChildCore2 = false;
        double bestChildMiss2 = -1e30;
        bool hasChildMiss2 = false;
        RawBoard25 bestChildMissBoard{};
        uint8_t bestChildMissLc2 = 0U;

        for (int j = 0; j < sc.pl2.count; ++j) {
          const CompactPlacement &p2 = sc.pl2.data[j];
          const uint8_t lc2 = applyPlacement20(b1, nextP, p2.rot, p2.x, p2.y, sc.rows2);
          const int sr2 = (lc2 == 0) ? std::max(0, std::min(static_cast<int>(b1.topNonEmptyRow),
                                                            static_cast<int>(p2.y)))
                                     : 0;
          BoardKey k2{};
          const bool fits2 = encodeBoardKey(sc.rows2, k2, sr2);
          const bool inCore2 = (!isAllOut && !sc.inCore1[i] && fits2)
                               && (coreIndex.findFiltered(k2) != INVALID_BOARD_ID);
          const double v2 = evalNnExpectedCondFlexible(guideNn, sc.rows2, fits2, k2, nextP, gravity,
                                                       rngMode, sc.feat, sc.nnCache);
          const double q2 = REWARD_NORM_TETRIS[lc2] + disc.f[lc2] * v2;

          if (sc.inCore1[i] || inCore2) {
            if (!hasChildCore2 || q2 > bestChildCore2) {
              bestChildCore2 = q2;
              hasChildCore2 = true;
            }
          } else {
            if (!hasChildMiss2 || q2 > bestChildMiss2) {
              bestChildMiss2 = q2;
              bestChildMissBoard = encodeRawBoard25(sc.rows2);
              bestChildMissLc2 = lc2;
              hasChildMiss2 = true;
            }
          }
        }

        if (hasChildCore2) {
          const double totQ = REWARD_NORM_TETRIS[sc.lc1[i]] + disc.f[sc.lc1[i]] * bestChildCore2;
          if (!haveBestCore || totQ > bestCoreQ) {
            bestCoreQ = totQ;
            haveBestCore = true;
          }
        }
        if (hasChildMiss2) {
          const double totQ = REWARD_NORM_TETRIS[sc.lc1[i]] + disc.f[sc.lc1[i]] * bestChildMiss2;
          if (!haveBestMiss || totQ > bestMissQ) {
            bestMissQ = totQ;
            bestMissBoard = bestChildMissBoard;
            bestMissLc1 = sc.lc1[i];
            bestMissLc2 = bestChildMissLc2;
            haveBestMiss = true;
          }
        }
      }

      if (!haveBestMiss) {
        continue;
      }
      if (!isAllOut && haveBestCore && bestMissQ <= bestCoreQ + opt2MinGain) {
        continue;
      }

      DiscoveredRawEdge raw{};
      raw.macroBoard = bestMissBoard;
      raw.pn = static_cast<uint8_t>(curP * NUM_PIECES + nextP);
      raw.lc1 = bestMissLc1;
      raw.lc2 = bestMissLc2;
      raw.flags = isAllOut ? MACRO_EDGE_FLAG_ALLOUT : 0U;
      outEdges.push_back(raw);
    }
  }
}

// Builds a deterministic SRMAC002 MacroGraph over sortedCoreKeys (1T == MT bit-identical).
// When `maxBoardsToProcess > 0`, builds coreIndex over the FULL sortedCoreKeys (so core-hit
// rates are exact during timing probes) while scanning only boards [0, maxBoardsToProcess).
inline bool discoverMacroGraph(const std::vector<BoardKey> &sortedCoreKeys,
                               const TinyDasNet &guideNn, uint64_t guideNnHash64, int level,
                               InputSpeed inputSpeed, RngMode rngMode, double gamma,
                               DiscountMode discountMode, int beamWidth, bool includeOpt2,
                               double opt2MinGain, int numThreads, bool verbose,
                               const std::atomic<bool> *stopRequested, bool &outStopped,
                               MacroGraph &outGraph, std::string *errOut,
                               uint64_t maxBoardsToProcess = 0ULL) {
  outStopped = false;
  outGraph = MacroGraph{};
  if (level != 18 && level != 19 && level != 29) {
    if (errOut) {
      *errOut = "Unsupported level in discoverMacroGraph (expected 18, 19, or 29)";
    }
    return false;
  }
  if (inputSpeed != InputSpeed::Hz10 && inputSpeed != InputSpeed::Hz30) {
    if (errOut) {
      *errOut = "Unsupported inputSpeed in discoverMacroGraph";
    }
    return false;
  }
  if (!std::isfinite(gamma) || gamma <= 0.0 || gamma > 1.0) {
    if (errOut) {
      *errOut = "Invalid gamma in discoverMacroGraph (expected in (0, 1])";
    }
    return false;
  }
  if (beamWidth < 1 || beamWidth > MACRO_MAX_BEAM_WIDTH) {
    if (errOut) {
      *errOut = "Invalid beamWidth in discoverMacroGraph";
    }
    return false;
  }
  if (!std::isfinite(opt2MinGain) || opt2MinGain < 0.0) {
    if (errOut) {
      *errOut = "Invalid opt2MinGain in discoverMacroGraph (expected finite >= 0)";
    }
    return false;
  }
  if (guideNn.params.empty()
      || guideNn.playMode != PlayMode::NextBox
      || guideNn.isFiniteHorizon()
      || guideNn.inputSpeed != inputSpeed
      || guideNn.rngMode != rngMode
      || !nnLevelMatches(guideNn, level)) {
    if (errOut) {
      *errOut = "guideNn is unloaded or incompatible with discoverMacroGraph parameters";
    }
    return false;
  }
  if (!detail::validateSortedKeys(sortedCoreKeys, errOut)) {
    return false;
  }
  const size_t numCore = sortedCoreKeys.size();
  if (numCore >= static_cast<size_t>(UINT32_MAX)) {
    if (errOut) {
      *errOut = "Core board count exceeds 32-bit index limit";
    }
    return false;
  }

  FlatBoardIndex coreIndex;
  if (!coreIndex.build(sortedCoreKeys, errOut, /*buildBloom=*/true)) {
    return false;
  }

  const size_t scanBoards =
      (maxBoardsToProcess > 0ULL && maxBoardsToProcess < static_cast<uint64_t>(numCore))
          ? static_cast<size_t>(maxBoardsToProcess)
          : numCore;
  const int gravity = getGravity20(level);
  const StepDiscountTable20 disc = StepDiscountTable20::make(gamma, discountMode);
  const int threads = std::max(1, numThreads);
  detail::PersistentWorkerPool pool(threads);

  constexpr size_t CHUNK_BOARDS = 1024;
  const size_t numChunks = (scanBoards + CHUNK_BOARDS - 1) / CHUNK_BOARDS;
  std::vector<std::vector<DiscoveredRawEdge>> chunkEdges(numChunks);
  std::vector<std::vector<uint32_t>> chunkCounts(numChunks);

  std::atomic<size_t> nextChunk{0};
  std::atomic<size_t> boardsDone{0};
  std::atomic<int> nextPct{10};
  std::atomic<bool> stopped{false};
  const auto t0 = std::chrono::steady_clock::now();

  pool.run([&](int /*tid*/) {
    DiscoverScratch sc{};
    std::vector<DiscoveredRawEdge> localBoardEdges;
    localBoardEdges.reserve(64);
    while (true) {
      if (stopRequested != nullptr && stopRequested->load(std::memory_order_relaxed)) {
        stopped.store(true, std::memory_order_relaxed);
        break;
      }
      const size_t cIdx = nextChunk.fetch_add(1, std::memory_order_relaxed);
      if (cIdx >= numChunks) {
        break;
      }
      const size_t b0 = cIdx * CHUNK_BOARDS;
      const size_t b1 = std::min(scanBoards, b0 + CHUNK_BOARDS);
      auto &ce = chunkEdges[cIdx];
      auto &cc = chunkCounts[cIdx];
      cc.resize(b1 - b0);
      ce.reserve((b1 - b0) * (includeOpt2 ? 4U : 1U));

      for (size_t b = b0; b < b1; ++b) {
        localBoardEdges.clear();
        discoverBoardMacroEdges(sortedCoreKeys[b], coreIndex, guideNn, gravity, inputSpeed, rngMode,
                                disc, beamWidth, includeOpt2, opt2MinGain, sc, localBoardEdges);
        cc[b - b0] = static_cast<uint32_t>(localBoardEdges.size());
        ce.insert(ce.end(), localBoardEdges.begin(), localBoardEdges.end());
      }
      ce.shrink_to_fit();

      if (verbose && scanBoards > 0) {
        const size_t done = boardsDone.fetch_add(b1 - b0, std::memory_order_relaxed) + (b1 - b0);
        const int pct = static_cast<int>((done * 100ULL) / scanBoards);
        int expPct = nextPct.load(std::memory_order_relaxed);
        while (pct < 100 && expPct <= pct) {
          const int nextTarget = std::min(100, ((pct / 10) + 1) * 10);
          if (nextPct.compare_exchange_weak(expPct, nextTarget, std::memory_order_relaxed)) {
            const double sec =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            const double frac = static_cast<double>(done) / static_cast<double>(scanBoards);
            const double etaMin = (frac > 1e-6) ? ((sec * (1.0 - frac) / frac) / 60.0) : 0.0;
            printf("  [discover] %zu/%zu (%d%%) -- %.1fs elapsed, ETA %.1fm\n", done, scanBoards,
                   pct, sec, etaMin);
            fflush(stdout);
            break;
          }
        }
      }
    }
  });

  coreIndex.clear();

  if (stopped.load(std::memory_order_relaxed)) {
    outStopped = true;
    return true;
  }

  uint64_t totalEdges = 0;
  uint64_t totalAllOut = 0;
  for (size_t c = 0; c < numChunks; ++c) {
    totalEdges += static_cast<uint64_t>(chunkEdges[c].size());
  }
  if (totalEdges > static_cast<uint64_t>(UINT32_MAX)) {
    if (errOut) {
      *errOut = "Total discovered macro edges exceeds 32-bit CSR limit";
    }
    return false;
  }

  std::vector<RawBoard25> macroBoards;
  macroBoards.reserve(static_cast<size_t>(totalEdges));
  for (size_t c = 0; c < numChunks; ++c) {
    for (const auto &e : chunkEdges[c]) {
      macroBoards.push_back(e.macroBoard);
    }
  }
  std::sort(macroBoards.begin(), macroBoards.end());
  macroBoards.erase(std::unique(macroBoards.begin(), macroBoards.end()), macroBoards.end());
  macroBoards.shrink_to_fit();
  if (macroBoards.size() > static_cast<size_t>(UINT32_MAX)) {
    if (errOut) {
      *errOut = "Unique macro node count exceeds 32-bit limit";
    }
    return false;
  }

  // Build compact open-addressed hash table over sorted macroBoards for O(1) parallel CSR remap.
  size_t hashCap = 1024;
  while (hashCap < macroBoards.size() * 2U) {
    hashCap <<= 1;
  }
  const size_t hashMask = hashCap - 1;
  std::vector<uint32_t> boardHashTable(hashCap, INVALID_BOARD_ID);
  for (uint32_t mid = 0; mid < static_cast<uint32_t>(macroBoards.size()); ++mid) {
    size_t slot = static_cast<size_t>(hashRawBoard25(macroBoards[mid])) & hashMask;
    while (boardHashTable[slot] != INVALID_BOARD_ID) {
      slot = (slot + 1) & hashMask;
    }
    boardHashTable[slot] = mid;
  }

  std::vector<uint32_t> chunkEdgeOff(numChunks + 1, 0U);
  for (size_t c = 0; c < numChunks; ++c) {
    chunkEdgeOff[c + 1] = chunkEdgeOff[c] + static_cast<uint32_t>(chunkEdges[c].size());
  }

  outGraph.rowPtr.assign(numCore + 1, 0U);
  outGraph.edges.resize(static_cast<size_t>(totalEdges));
  std::atomic<size_t> nextRemapChunk{0};
  std::atomic<uint64_t> allOutAtomic{0};
  pool.run([&](int /*tid*/) {
    uint64_t localAllOut = 0;
    while (true) {
      const size_t c = nextRemapChunk.fetch_add(1, std::memory_order_relaxed);
      if (c >= numChunks) {
        break;
      }
      const size_t b0 = c * CHUNK_BOARDS;
      const auto &cc = chunkCounts[c];
      const auto &ce = chunkEdges[c];
      uint32_t cursor = chunkEdgeOff[c];
      size_t localOff = 0;
      for (size_t j = 0; j < cc.size(); ++j) {
        outGraph.rowPtr[b0 + j] = cursor;
        const uint32_t cnt = cc[j];
        for (uint32_t k = 0; k < cnt; ++k) {
          const DiscoveredRawEdge &raw = ce[localOff + k];
          size_t slot = static_cast<size_t>(hashRawBoard25(raw.macroBoard)) & hashMask;
          uint32_t mid = INVALID_BOARD_ID;
          while (true) {
            const uint32_t cand = boardHashTable[slot];
            assert(cand != INVALID_BOARD_ID);
            if (macroBoards[cand] == raw.macroBoard) {
              mid = cand;
              break;
            }
            slot = (slot + 1) & hashMask;
          }
          outGraph.edges[cursor] = MacroEdge{mid, raw.pn, raw.lc1, raw.lc2, raw.flags};
          if ((raw.flags & MACRO_EDGE_FLAG_ALLOUT) != 0U) {
            ++localAllOut;
          }
          ++cursor;
        }
        localOff += cnt;
      }
      std::vector<DiscoveredRawEdge>().swap(chunkEdges[c]);
      std::vector<uint32_t>().swap(chunkCounts[c]);
    }
    allOutAtomic.fetch_add(localAllOut, std::memory_order_relaxed);
  });
  totalAllOut = allOutAtomic.load(std::memory_order_relaxed);
  std::vector<uint32_t>().swap(boardHashTable);
  const uint32_t endCursor = chunkEdgeOff[numChunks];
  for (size_t b = scanBoards; b <= numCore; ++b) {
    outGraph.rowPtr[b] = endCursor;
  }
  outGraph.macroBoards = std::move(macroBoards);

  MacroGraphHeader &hdr = outGraph.header;
  std::memcpy(hdr.magic, MACRO_GRAPH_MAGIC, sizeof(MACRO_GRAPH_MAGIC));
  hdr.level = static_cast<uint32_t>(level);
  hdr.inputSpeed = static_cast<uint32_t>(inputSpeed);
  hdr.rngMode = static_cast<uint32_t>(rngMode);
  hdr.discountMode = static_cast<uint32_t>(discountMode);
  hdr.gamma = gamma;
  hdr.beamWidth = static_cast<uint32_t>(beamWidth);
  hdr.flags = includeOpt2 ? MACRO_GRAPH_FLAG_DUAL_OPT2 : 0U;
  hdr.numCoreBoards = static_cast<uint64_t>(numCore);
  hdr.numEdges = totalEdges;
  hdr.numAllOutEdges = totalAllOut;
  hdr.numMacroNodes = static_cast<uint64_t>(outGraph.macroBoards.size());
  hdr.coreStateHash64 = computeCoreKeysHash64(sortedCoreKeys);
  hdr.guideNnHash64 = guideNnHash64;
  hdr.graphHash64 =
      computeMacroGraphHash64(hdr, outGraph.rowPtr, outGraph.edges, outGraph.macroBoards);
  return true;
}

} // namespace das::macro

#endif // DAS_TABLEBASE_NB_MACRO_ROLLOUT_HPP
