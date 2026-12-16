#ifndef DAS_TABLEBASE_NB_MACRO_ROLLOUT_HPP
#define DAS_TABLEBASE_NB_MACRO_ROLLOUT_HPP

// NN-guided discovery & shared executable R3_beam3 rollout engine for Policy-Closed MDP
// macro-transitions (SRMAC001 / SRMRO001). Separated from nb_macro_graph.hpp so solver_20row.hpp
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

// Per-thread direct-mapped BoardKey -> float[7] cache for frozen guide NNUE evaluations.
// Stores exact bit-identical outputs from TinyDasNet::forwardFeatures so 1T == MT parity holds
// strictly while avoiding ~25-60% redundant NN forward passes across adjacent rollout steps,
// beam branches, and commuting (curP, nextP) discovery pairs (~3 MiB/thread).
class MacroNnCache {
public:
  static constexpr size_t NUM_SLOTS = 65536;
  static constexpr size_t MASK = NUM_SLOTS - 1;
  static_assert(NUM_SLOTS > 0 && (NUM_SLOTS & (NUM_SLOTS - 1)) == 0,
                "MacroNnCache::NUM_SLOTS must be a power of two");

  struct Entry {
    BoardKey key = EMPTY_KEY;
    float vals[NUM_PIECES] = {};
  };

  MacroNnCache() : slots_(NUM_SLOTS) {}

  void clear() noexcept {
    for (auto &e : slots_) {
      e.key = EMPTY_KEY;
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

private:
  std::vector<Entry> slots_;
};

inline void insertTopBeam(int beamWidth, int candidateIdx, double candidateVal,
                          int topIdx[MACRO_MAX_BEAM_WIDTH],
                          double topVal[MACRO_MAX_BEAM_WIDTH]) noexcept {
  if (candidateVal > topVal[beamWidth - 1]) {
    int pos = beamWidth - 1;
    while (pos > 0 && candidateVal > topVal[pos - 1]) {
      topVal[pos] = topVal[pos - 1];
      topIdx[pos] = topIdx[pos - 1];
      --pos;
    }
    topVal[pos] = candidateVal;
    topIdx[pos] = candidateIdx;
  }
}

// Reusable per-thread scratch for shared R3_beam3 rollout execution.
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

inline double evalNnPieceCached(const TinyDasNet &nn, const uint16_t rows[BOARD_ROWS], BoardKey key,
                                int piece, int gravity, float featBuf[NN_MAX_INPUT_DIM],
                                MacroNnCache &cache) noexcept {
  float vals[NUM_PIECES];
  cache.evalCached(nn, rows, key, gravity, featBuf, vals);
  return static_cast<double>(vals[piece]);
}

inline double evalNnExpectedCondCached(const TinyDasNet &nn, const uint16_t rows[BOARD_ROWS],
                                       BoardKey key, int prevPiece, int gravity, RngMode rngMode,
                                       float featBuf[NN_MAX_INPUT_DIM],
                                       MacroNnCache &cache) noexcept {
  float vals[NUM_PIECES];
  cache.evalCached(nn, rows, key, gravity, featBuf, vals);
  double ev = 0.0;
  for (int n = 0; n < NUM_PIECES; ++n) {
    ev += pieceTransitionProb(rngMode, prevPiece, n) * static_cast<double>(vals[n]);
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

// Shared single-step R3_beam3 selector (NoSnap by default; optional forceSnap).
// Populates sc.rows1[chosenIdx] on success and returns chosenIdx < 0 on top-out.
inline Beam3StepResult pickBeam3Step(const Board20 &b, int curP, int nextP,
                                     const FlatBoardIndex &coreIndex, const TinyDasNet &guideNn,
                                     int gravity, InputSpeed inputSpeed, RngMode rngMode,
                                     const StepDiscountTable20 &disc, int beamWidth, bool forceSnap,
                                     Beam3RolloutScratch &sc) noexcept {
  assert(beamWidth >= 1 && beamWidth <= MACRO_MAX_BEAM_WIDTH);
  Beam3StepResult res{};
  const TuckSetupInfo t1 = computeTuckSetupInfo(b);
  findPlacements(b, t1, curP, gravity, sc.pl1, inputSpeed);
  if (sc.pl1.count == 0) {
    return res;
  }

  int snapIdx = -1;
  double snapBestQ = -1e30;
  int topIdx[MACRO_MAX_BEAM_WIDTH];
  double topVal[MACRO_MAX_BEAM_WIDTH];
  for (int bi = 0; bi < beamWidth; ++bi) {
    topIdx[bi] = -1;
    topVal[bi] = -1e30;
  }

  for (int i = 0; i < sc.pl1.count; ++i) {
    const CompactPlacement &p = sc.pl1.data[i];
    sc.lc1[i] = applyPlacement20(b, curP, p.rot, p.x, p.y, sc.rows1[i]);
    const int sr =
        (sc.lc1[i] == 0)
            ? std::max(0, std::min(static_cast<int>(b.topNonEmptyRow), static_cast<int>(p.y)))
            : 0;
    sc.fits1[i] = encodeBoardKey(sc.rows1[i], sc.k1[i], sr) ? 1U : 0U;
    const double v1 = sc.fits1[i]
                          ? std::max(0.0, evalNnPieceCached(guideNn, sc.rows1[i], sc.k1[i], nextP,
                                                            gravity, sc.feat, sc.nnCache))
                          : 0.0;
    const double q1 = REWARD_NORM_TETRIS[sc.lc1[i]] + disc.f[sc.lc1[i]] * v1;

    if (forceSnap && sc.fits1[i] && coreIndex.findFiltered(sc.k1[i]) != INVALID_BOARD_ID) {
      if (q1 > snapBestQ) {
        snapBestQ = q1;
        snapIdx = i;
      }
    }
    insertTopBeam(beamWidth, i, q1, topIdx, topVal);
  }

  int chosen = -1;
  if (forceSnap && snapIdx >= 0) {
    chosen = snapIdx;
  } else {
    double best2Q = -1e30;
    for (int bi = 0; bi < beamWidth; ++bi) {
      const int i = topIdx[bi];
      if (i < 0) {
        break;
      }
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
        const double v2 =
            encodeBoardKey(sc.rows2, k2, sr2)
                ? std::max(0.0, evalNnExpectedCondCached(guideNn, sc.rows2, k2, nextP, gravity,
                                                         rngMode, sc.feat, sc.nnCache))
                : 0.0;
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

// Shared executable R3_beam3 rollout policy (NoSnap by default; optional forceSnap).
// Used identically by build_macro_graph_20row (--mode=rollout and --mode=verify) and unit tests.
inline RolloutOutcome runBeam3Rollout(const uint16_t startRows[BOARD_ROWS], int startCurP,
                                      int startNextP, const FlatBoardIndex &coreIndex,
                                      const TinyDasNet &guideNn, int gravity, InputSpeed inputSpeed,
                                      RngMode rngMode, const StepDiscountTable20 &disc, Rng &rng,
                                      int hMax, int beamWidth, bool forceSnap,
                                      Beam3RolloutScratch &sc) noexcept {
  assert(hMax >= 1 && hMax <= MACRO_MAX_HMAX);
  assert(beamWidth >= 1 && beamWidth <= MACRO_MAX_BEAM_WIDTH);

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
    const Beam3StepResult sr = pickBeam3Step(b, curP, nextP, coreIndex, guideNn, gravity,
                                             inputSpeed, rngMode, disc, beamWidth, forceSnap, sc);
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

// Exact discovery helper for one core board: discovers all Opt 1 allOut and (optionally)
// Opt 2 competitive double-miss exits for all (curP, nextP) in 0..48.
struct DiscoveredRawEdge {
  BoardKey macroKey;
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
                                    std::vector<DiscoveredRawEdge> &outEdges) noexcept {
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
        if (!sc.fits1[i]) {
          continue;
        }
        const Board20 b1 = Board20::fromRows(sc.rows1[i]);
        const TuckSetupInfo t1 = computeTuckSetupInfo(b1);
        detail::BoardSurfHoles20 surf1{};
        surf1.init(sc.k1[i]);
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
      if (sc.fits1[i]) {
        sc.nnCache.evalCached(guideNn, sc.rows1[i], sc.k1[i], gravity, sc.feat, sc.nnRow1[i]);
      } else {
        for (int n = 0; n < NUM_PIECES; ++n) {
          sc.nnRow1[i][n] = 0.0f;
        }
      }
    }

    for (int nextP = 0; nextP < NUM_PIECES; ++nextP) {
      const bool isAllOut = ((allOutMask & (1U << nextP)) != 0U);
      if (!isAllOut && !includeOpt2) {
        continue;
      }

      int topIdx[MACRO_MAX_BEAM_WIDTH];
      double topVal[MACRO_MAX_BEAM_WIDTH];
      for (int bi = 0; bi < beamWidth; ++bi) {
        topIdx[bi] = -1;
        topVal[bi] = -1e30;
      }
      for (int i = 0; i < sc.pl1.count; ++i) {
        const double v1 =
            sc.fits1[i] ? std::max(0.0, static_cast<double>(sc.nnRow1[i][nextP])) : 0.0;
        const double q1 = REWARD_NORM_TETRIS[sc.lc1[i]] + disc.f[sc.lc1[i]] * v1;
        insertTopBeam(beamWidth, i, q1, topIdx, topVal);
      }

      if (!isAllOut && (topIdx[0] < 0 || sc.inCore1[topIdx[0]] != 0U)) {
        continue;
      }

      bool haveBestMiss = false;
      double bestMissQ = -1e30;
      BoardKey bestMissKey = EMPTY_KEY;
      uint8_t bestMissLc1 = 0U;
      uint8_t bestMissLc2 = 0U;

      bool haveBestCore = false;
      double bestCoreQ = -1e30;

      for (int bi = 0; bi < beamWidth; ++bi) {
        const int i = topIdx[bi];
        if (i < 0) {
          break;
        }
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
        BoardKey bestChildMissKey = EMPTY_KEY;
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
          const double v2 =
              fits2 ? std::max(0.0, evalNnExpectedCondCached(guideNn, sc.rows2, k2, nextP, gravity,
                                                             rngMode, sc.feat, sc.nnCache))
                    : 0.0;
          const double q2 = REWARD_NORM_TETRIS[lc2] + disc.f[lc2] * v2;

          if (sc.inCore1[i] || inCore2) {
            if (!hasChildCore2 || q2 > bestChildCore2) {
              bestChildCore2 = q2;
              hasChildCore2 = true;
            }
          } else if (fits2) {
            if (!hasChildMiss2 || q2 > bestChildMiss2) {
              bestChildMiss2 = q2;
              bestChildMissKey = k2;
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
            bestMissKey = bestChildMissKey;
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
      raw.macroKey = bestMissKey;
      raw.pn = static_cast<uint8_t>(curP * NUM_PIECES + nextP);
      raw.lc1 = bestMissLc1;
      raw.lc2 = bestMissLc2;
      raw.flags = isAllOut ? MACRO_EDGE_FLAG_ALLOUT : 0U;
      outEdges.push_back(raw);
    }
  }
}

// Builds a deterministic SRMAC001 MacroGraph over sortedCoreKeys (1T == MT bit-identical).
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
      ce.reserve((b1 - b0) * 8);

      for (size_t b = b0; b < b1; ++b) {
        localBoardEdges.clear();
        discoverBoardMacroEdges(sortedCoreKeys[b], coreIndex, guideNn, gravity, inputSpeed, rngMode,
                                disc, beamWidth, includeOpt2, opt2MinGain, sc, localBoardEdges);
        cc[b - b0] = static_cast<uint32_t>(localBoardEdges.size());
        ce.insert(ce.end(), localBoardEdges.begin(), localBoardEdges.end());
      }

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

  std::vector<BoardKey> macroKeys;
  macroKeys.reserve(static_cast<size_t>(totalEdges));
  for (size_t c = 0; c < numChunks; ++c) {
    for (const auto &e : chunkEdges[c]) {
      macroKeys.push_back(e.macroKey);
    }
  }
  std::sort(macroKeys.begin(), macroKeys.end());
  macroKeys.erase(std::unique(macroKeys.begin(), macroKeys.end()), macroKeys.end());
  macroKeys.shrink_to_fit();
  if (macroKeys.size() > static_cast<size_t>(UINT32_MAX)) {
    if (errOut) {
      *errOut = "Unique macro node count exceeds 32-bit limit";
    }
    return false;
  }

  FlatBoardIndex macroIndex;
  if (!macroKeys.empty() && !macroIndex.build(macroKeys, errOut, /*buildBloom=*/false)) {
    return false;
  }

  outGraph.rowPtr.assign(numCore + 1, 0U);
  outGraph.edges.resize(static_cast<size_t>(totalEdges));
  uint32_t cursor = 0;
  for (size_t c = 0; c < numChunks; ++c) {
    const size_t b0 = c * CHUNK_BOARDS;
    const auto &cc = chunkCounts[c];
    const auto &ce = chunkEdges[c];
    size_t localOff = 0;
    for (size_t j = 0; j < cc.size(); ++j) {
      outGraph.rowPtr[b0 + j] = cursor;
      const uint32_t cnt = cc[j];
      for (uint32_t k = 0; k < cnt; ++k) {
        const DiscoveredRawEdge &raw = ce[localOff + k];
        const uint32_t mid = macroIndex.find(raw.macroKey);
        assert(mid != INVALID_BOARD_ID);
        outGraph.edges[cursor] = MacroEdge{mid, raw.pn, raw.lc1, raw.lc2, raw.flags};
        if ((raw.flags & MACRO_EDGE_FLAG_ALLOUT) != 0U) {
          ++totalAllOut;
        }
        ++cursor;
      }
      localOff += cnt;
    }
    std::vector<DiscoveredRawEdge>().swap(chunkEdges[c]);
    std::vector<uint32_t>().swap(chunkCounts[c]);
  }
  for (size_t b = scanBoards; b <= numCore; ++b) {
    outGraph.rowPtr[b] = cursor;
  }
  outGraph.macroKeys = std::move(macroKeys);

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
  hdr.numMacroNodes = static_cast<uint64_t>(outGraph.macroKeys.size());
  hdr.coreStateHash64 = computeCoreKeysHash64(sortedCoreKeys);
  hdr.guideNnHash64 = guideNnHash64;
  hdr.graphHash64 =
      computeMacroGraphHash64(hdr, outGraph.rowPtr, outGraph.edges, outGraph.macroKeys);
  return true;
}

} // namespace das::macro

#endif // DAS_TABLEBASE_NB_MACRO_ROLLOUT_HPP
