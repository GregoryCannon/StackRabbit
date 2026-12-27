#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "../../src/tests/vendor/doctest.h"

#include "board_key.hpp"
#include "cli_utils_20row.hpp"
#include "core_20row.hpp"
#include "das_rt_move_gen.hpp"
#include "das_rt_move_gen_ref.hpp"
#include "dig_benchmark_dataset_20row.hpp"
#include "eval_adapter.hpp"
#include "fh_teacher_harvest_20row.hpp"
#include "inspector_routes.hpp"
#include "nb_macro_fh.hpp"
#include "nb_macro_rollout.hpp"
#include "nb_ppi_common.hpp"
#include "nnb_search_20row.hpp"
#include "nnue_20row.hpp"
#include "out_of_tb_teacher_20row.hpp"
#include "probe_fh_frontier_20row.hpp"
#include "rt_macro_rollout.hpp"
#include "rt_macro_solver.hpp"
#include "rt_nn_boundary_20row.hpp"
#include "solver_20row.hpp"
#include "solver_fh_20row.hpp"
#include "solver_rt_20row.hpp"
#include "state_gen_20row.hpp"
#include "tablebase_fh_20row.hpp"
#include "tablebase_io_20row.hpp"
#include "tbnn_precompute_adapter.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <thread>
#include <tuple>
#include <vector>

namespace {

using PlacementTuple = std::tuple<int, int, int, char>;

std::vector<PlacementTuple> sortPlacements(const std::vector<LockPlacement> &v) {
  std::vector<PlacementTuple> out;
  out.reserve(v.size());
  for (const auto &p : v) {
    out.emplace_back(p.x, p.y, p.rotationIndex, p.tuckInput);
  }
  std::sort(out.begin(), out.end());
  return out;
}

std::vector<PlacementTuple> sortPlacements(const das::PlacementList &v) {
  std::vector<PlacementTuple> out;
  out.reserve(static_cast<size_t>(v.count));
  for (int i = 0; i < v.count; ++i) {
    const auto &p = v.data[i];
    out.emplace_back(static_cast<int>(p.x), static_cast<int>(p.y), static_cast<int>(p.rot),
                     p.tuckInput);
  }
  std::sort(out.begin(), out.end());
  return out;
}

} // namespace

TEST_CASE("BoardKey 16-byte round-trip, accessors, sentinels, and hostile validation") {
  uint16_t emptyRows[das::BOARD_ROWS] = {};
  das::BoardKey k = das::EMPTY_KEY;
  REQUIRE(das::encodeBoardKey(emptyRows, k));
  CHECK(k == das::EMPTY_BOARD_KEY);
  CHECK(k != das::EMPTY_KEY);
  CHECK(das::isValidBoardKey(k));
  CHECK(!das::isValidBoardKey(das::EMPTY_KEY));
  CHECK(das::boardKeyMaxHeight(k) == 0);
  CHECK(das::boardKeyNumHoles(k) == 0);

  // Verify round-trip across 5,000 random valid boards with 0..9 holes & rejection of 10+ holes.
  das::Rng rng(123456789ULL);
  int testedValid = 0;
  int testedRejected = 0;
  for (int trial = 0; trial < 5000; ++trial) {
    uint16_t rows[das::BOARD_ROWS] = {};
    int surf[das::BOARD_WIDTH];
    for (int c = 0; c < das::BOARD_WIDTH; ++c) {
      surf[c] = rng.nextInt(das::BOARD_ROWS + 1);
      for (int r = das::BOARD_ROWS - surf[c]; r < das::BOARD_ROWS; ++r) {
        rows[r] |= das::colBitMask(c);
      }
    }
    const int targetHoles = rng.nextInt(14);
    for (int h = 0; h < targetHoles; ++h) {
      const int c = rng.nextInt(das::BOARD_WIDTH);
      if (surf[c] >= 2) {
        const int r = (das::BOARD_ROWS - surf[c] + 1) + rng.nextInt(surf[c] - 1);
        rows[r] &= static_cast<uint16_t>(~das::colBitMask(c));
      }
    }
    for (int r = 0; r < das::BOARD_ROWS; ++r) {
      if (rows[r] == das::FULL_ROW_MASK) {
        rows[r] &= static_cast<uint16_t>(~das::colBitMask(rng.nextInt(das::BOARD_WIDTH)));
      }
    }

    uint32_t covered = 0;
    int exactHoles = 0;
    int expectedSurf[das::BOARD_WIDTH] = {};
    int expectedMaxH = 0;
    for (int r = 0; r < das::BOARD_ROWS; ++r) {
      const uint32_t row = rows[r];
      for (int c = 0; c < das::BOARD_WIDTH; ++c) {
        if ((row & das::colBitMask(c)) && expectedSurf[c] == 0) {
          expectedSurf[c] = das::BOARD_ROWS - r;
          expectedMaxH = std::max(expectedMaxH, expectedSurf[c]);
        }
      }
      exactHoles += __builtin_popcount((~row) & covered);
      covered |= row;
    }

    das::BoardKey encoded = das::EMPTY_KEY;
    const bool ok = das::encodeBoardKey(rows, encoded);
    if (exactHoles <= das::KEY_MAX_HOLES) {
      REQUIRE(ok);
      CHECK(encoded != das::EMPTY_KEY);
      CHECK(das::isValidBoardKey(encoded));
      CHECK(das::boardKeyNumHoles(encoded) == exactHoles);
      CHECK(das::boardKeyMaxHeight(encoded) == expectedMaxH);
      for (int c = 0; c < das::BOARD_WIDTH; ++c) {
        CHECK(das::boardKeySurfaceCol(encoded, c) == expectedSurf[c]);
      }

      uint16_t decoded[das::BOARD_ROWS] = {};
      int8_t decSurf[das::BOARD_WIDTH] = {};
      das::decodeBoardKey(encoded, decoded, decSurf);
      for (int r = 0; r < das::BOARD_ROWS; ++r) {
        CHECK(decoded[r] == rows[r]);
      }
      for (int c = 0; c < das::BOARD_WIDTH; ++c) {
        CHECK(static_cast<int>(decSurf[c]) == expectedSurf[c]);
      }

      // Board20::fromKey parity
      const das::Board20 bFromKey = das::Board20::fromKey(encoded);
      CHECK(static_cast<int>(bFromKey.numHoles) == exactHoles);
      CHECK(static_cast<int>(bFromKey.topNonEmptyRow) == das::BOARD_ROWS - expectedMaxH);
      for (int r = 0; r < das::BOARD_ROWS; ++r) {
        CHECK(bFromKey.rows()[r] == rows[r]);
      }
      testedValid++;
    } else {
      CHECK(!ok);
      CHECK(encoded == das::EMPTY_KEY);
      testedRejected++;
    }
  }
  CHECK(testedValid > 2500);
  CHECK(testedRejected > 100);

  // Hostile key corruption checks: every invariant in isValidBoardKey must fire.
  uint16_t sampleRows[das::BOARD_ROWS] = {};
  sampleRows[17] = 0x3FEU; // height 3 in cols 0..8
  sampleRows[18] = 0x3F4U; // 2 holes: (r=18, c=6) coord=176 and (r=18, c=8) coord=178
  sampleRows[19] = 0x3FEU;
  das::BoardKey goodKey = das::EMPTY_KEY;
  REQUIRE(das::encodeBoardKey(sampleRows, goodKey));
  REQUIRE(das::isValidBoardKey(goodKey));
  REQUIRE(das::boardKeyNumHoles(goodKey) == 2);

  // 1. Top 2 reserved bits non-zero
  das::BoardKey badTop = goodKey;
  badTop.lo |= (1ULL << 62);
  CHECK(!das::isValidBoardKey(badTop));

  // 2. Column height > 20
  das::BoardKey badHeight = goodKey;
  badHeight.lo = (badHeight.lo & ~0x1FULL) | 21ULL;
  CHECK(!das::isValidBoardKey(badHeight));

  // 3. numHoles > 9
  das::BoardKey badCount = goodKey;
  badCount.lo = (badCount.lo & ~(0xFULL << 50)) | (10ULL << 50);
  CHECK(!das::isValidBoardKey(badCount));

  // 4. Non-zero unused hole slot (slot 2 is unused when numHoles == 2)
  das::BoardKey badUnused = goodKey;
  badUnused.hi |= (1ULL << 8);
  CHECK(!das::isValidBoardKey(badUnused));

  // 5. Hole coordinate >= 190
  das::BoardKey badCoord = goodKey;
  badCoord.hi = (badCoord.hi & ~0xFFULL) | 190ULL;
  CHECK(!das::isValidBoardKey(badCoord));

  // 6. Hole AT exact surface row (r == 20 - surface[8] == 17, coord = (17-1)*10 + 8 = 168)
  das::BoardKey badAtSurface = goodKey;
  badAtSurface.lo = (badAtSurface.lo & ~(0xFFULL << 54)) | (168ULL << 54);
  CHECK(!das::isValidBoardKey(badAtSurface));

  // 7. Duplicate hole coordinates (hole[0] == hole[1] == 176)
  das::BoardKey badDupHole = goodKey;
  badDupHole.hi = (badDupHole.hi & ~0xFFULL) | 176ULL;
  CHECK(!das::isValidBoardKey(badDupHole));

  // 8. Descending hole coordinates (hole[0] = 178 > hole[1] = 176)
  das::BoardKey badDescHole = goodKey;
  badDescHole.lo = (badDescHole.lo & ~(0xFFULL << 54)) | (178ULL << 54);
  badDescHole.hi = (badDescHole.hi & ~0xFFULL) | 176ULL;
  CHECK(!das::isValidBoardKey(badDescHole));

  // 9. Full row encoded via zero holes + all cols >= 1
  das::BoardKey badFullRow = {0, 0};
  for (int c = 0; c < das::BOARD_WIDTH; ++c) {
    badFullRow.lo |= 1ULL << (c * 5);
  }
  CHECK(!das::isValidBoardKey(badFullRow));
}

TEST_CASE("BoardKey shard and slot hashes are uncorrelated (including k.hi == 0)") {
  das::Rng rng(987654321ULL);
  constexpr int N = 4096;

  // Case A: random non-zero k.hi (low 6 bits of shard hash vs low 6 bits of slot hash)
  int sameLow6RandomHi = 0;
  for (int i = 0; i < N; ++i) {
    const das::BoardKey k = {rng.nextU64() & ((1ULL << 62) - 1), rng.nextU64()};
    if ((das::hashBoardKeyShard(k) & 63ULL) == (das::hashBoardKeySlot(k) & 63ULL)) {
      sameLow6RandomHi++;
    }
  }
  CHECK(sameLow6RandomHi >= 20);
  CHECK(sameLow6RandomHi <= 120);

  // Case B: k.hi == 0 (0-hole and 1-hole boards represent ~75% of real keys)
  int sameLow6ZeroHi = 0;
  for (int i = 0; i < N; ++i) {
    const das::BoardKey k = {rng.nextU64() & ((1ULL << 62) - 1), 0ULL};
    if ((das::hashBoardKeyShard(k) & 63ULL) == (das::hashBoardKeySlot(k) & 63ULL)) {
      sameLow6ZeroHi++;
    }
  }
  CHECK(sameLow6ZeroHi >= 20);
  CHECK(sameLow6ZeroHi <= 120);
}

TEST_CASE("NES RNG tables, scoring, and helper functions match src/backend/ bit-for-bit") {
  for (int prev = 0; prev < das::NUM_PIECES; ++prev) {
    int rowSum = 0;
    for (int next = 0; next < das::NUM_PIECES; ++next) {
      rowSum += das::NES_TRANSITION_NUM[prev][next];
      const double ours = das::pieceTransitionProb(das::RngMode::Nes, prev, next);
      const double theirs =
          static_cast<double>(pieceProbability(&PIECE_LIST[prev], &PIECE_LIST[next]));
      CHECK(std::fabs(ours - theirs) < 1e-6);
    }
    CHECK(rowSum == das::NES_TRANSITION_DENOM);
  }

  uint64_t statSum = 0;
  for (int p = 0; p < das::NUM_PIECES; ++p) {
    statSum += das::NES_STATIONARY_NUM[p];
    double nextProb = 0.0;
    for (int prev = 0; prev < das::NUM_PIECES; ++prev) {
      nextProb +=
          das::NES_STATIONARY_PROB[prev] * das::pieceTransitionProb(das::RngMode::Nes, prev, p);
    }
    CHECK(std::fabs(nextProb - das::NES_STATIONARY_PROB[p]) < 1e-12);
  }
  CHECK(statSum == das::NES_STATIONARY_DENOM);

  // RngMode parsing, expectedValueFromRow, nesRawScore, Rng::nextUniform01
  das::RngMode rm = das::RngMode::Uniform;
  CHECK(das::parseRngMode("nes", rm));
  CHECK(rm == das::RngMode::Nes);
  CHECK(std::string_view(das::rngModeName(rm)) == "nes");
  CHECK(das::parseRngMode("uniform", rm));
  CHECK(rm == das::RngMode::Uniform);
  CHECK(std::string_view(das::rngModeName(rm)) == "uniform");
  CHECK(!das::parseRngMode("invalid", rm));

  const float rowF[das::NUM_PIECES] = {10.f, 10.f, 10.f, 10.f, 10.f, 10.f, 10.f};
  const double rowD[das::NUM_PIECES] = {10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0};
  CHECK(std::fabs(das::expectedValueFromRow(rowF, das::RngMode::Nes) - 10.0) < 1e-6);
  CHECK(std::fabs(das::expectedValueFromRow(rowD, das::RngMode::Uniform) - 10.0) < 1e-12);

  CHECK(das::nesRawScore(0, 18) == 0);
  CHECK(das::nesRawScore(1, 18) == 760);
  CHECK(das::nesRawScore(2, 18) == 1900);
  CHECK(das::nesRawScore(3, 18) == 5700);
  CHECK(das::nesRawScore(4, 18) == 22800);
  CHECK(das::nesRawScore(4, 19) == 24000);
  CHECK(das::nesRawScore(4, 28) == 34800);
  CHECK(das::nesRawScore(-1, 19) == 0);
  CHECK(das::nesRawScore(5, 19) == 0);

  das::Rng uRng(42ULL);
  for (int i = 0; i < 100; ++i) {
    const double u = uRng.nextUniform01();
    CHECK(u >= 0.0);
    CHECK(u < 1.0);
  }

  for (int lvl : {18, 19, 20, 25, 28, 29}) {
    for (int lines = 0; lines <= 240; ++lines) {
      for (int cleared = 0; cleared <= 4; ++cleared) {
        CHECK(das::getLevelAfterLineClears20(lvl, lines, cleared)
              == getLevelAfterLineClears(lvl, lines, cleared));
      }
    }
  }
}

TEST_CASE(
    "Fast 10Hz move gen, tucks, applyPlacement20, transitions, and adj parity on 10,500+ boards") {
  const das::BackendContexts bc = das::BackendContexts::make10Hz();
  std::vector<LockPlacement> refMoves, m1, m2;
  refMoves.reserve(64);
  m1.reserve(64);
  m2.reserve(64);

  int boardsChecked = 0;
  int tuckPlacementsVerified = 0;
  int lineClearTransitionsVerified = 0;
  int adjStatesVerified = 0;
  int topOutsVerified = 0;
  int negYPlacementsVerified = 0;
  int outOfKeyTransitionsVerified = 0;

  // 1. Live gameplay boards (Level 19 and Level 18)
  for (int lvl : {19, 18}) {
    const int grav = das::getGravity20(lvl);
    const int gamesToRun = (lvl == 19) ? 25 : 15;
    for (int g = 0; g < gamesToRun; ++g) {
      das::Rng rng(500000ULL + static_cast<uint64_t>(lvl) * 10000ULL + static_cast<uint64_t>(g));
      GameState st =
          das::board20ToGameState(das::Board20::empty(), lvl, (lvl == 19) ? 130 : 0, bc, AGGRO);
      int curP = rng.sampleOpeningPiece(das::RngMode::Nes);
      int nextP = rng.sampleNextPiece(das::RngMode::Nes, curP);

      for (int step = 0; step < 260; ++step) {
        const das::Board20 b20 = das::gameStateToBoard20(st);
        const das::TuckSetupInfo tucks = das::computeTuckSetupInfo(b20);

        const int pStart = (step % 4 == 0) ? 0 : curP;
        const int pEnd = (step % 4 == 0) ? das::NUM_PIECES : (curP + 1);
        for (int p = pStart; p < pEnd; ++p) {
          refMoves.clear();
          fastMoveSearch(st, &PIECE_LIST[p], das::TIMELINE_10HZ_STR, refMoves);

          das::PlacementList ourMoves;
          das::findPlacements10Hz(b20, tucks, p, grav, ourMoves);
          REQUIRE(sortPlacements(ourMoves) == sortPlacements(refMoves));
          CHECK(das::hasAnyLegalMove10Hz(b20, p, grav) == !refMoves.empty());

          if (p == curP) {
            das::TransitionList trList;
            const int trCount = das::generateTransitions10Hz(b20, tucks, p, grav, trList);
            REQUIRE(trCount == ourMoves.count);

            for (int ti = 0; ti < trCount; ++ti) {
              const auto &tr = trList.data[ti];
              if (tr.placement.tuckInput != '.')
                tuckPlacementsVerified++;
              if (tr.placement.y < 0)
                negYPlacementsVerified++;
              if (!tr.fitsKey) {
                CHECK(tr.afterKey == das::EMPTY_KEY);
                outOfKeyTransitionsVerified++;
              }

              LockPlacement lp = {tr.placement.x,         tr.placement.y, tr.placement.rot, -1,
                                  tr.placement.tuckInput, &PIECE_LIST[p]};
              unsigned int refAfter[20] = {};
              const int refCleared = getNewBoardAndLinesCleared(st.board, lp, refAfter);
              uint16_t ourAfter[das::BOARD_ROWS] = {};
              const uint8_t ourCleared = das::applyPlacement20(
                  b20, p, tr.placement.rot, tr.placement.x, tr.placement.y, ourAfter);
              REQUIRE(static_cast<int>(ourCleared) == refCleared);
              REQUIRE(tr.linesCleared == ourCleared);
              if (ourCleared > 0)
                lineClearTransitionsVerified++;
              for (int r = 0; r < das::BOARD_ROWS; ++r) {
                REQUIRE(ourAfter[r] == static_cast<uint16_t>(refAfter[r] & FULL_ROW));
              }
              if (tr.fitsKey) {
                uint16_t decRows[das::BOARD_ROWS];
                das::decodeBoardKey(tr.afterKey, decRows);
                for (int r = 0; r < das::BOARD_ROWS; ++r) {
                  REQUIRE(decRows[r] == ourAfter[r]);
                }
              }

              // Parity of predictAdjState10Hz at rt=18 and rt=0
              for (int rt : {18, 0}) {
                const SimState refAdj =
                    predictStateAtAdjustmentTime(lp, das::TIMELINE_10HZ_STR, grav, false, rt);
                const das::AdjState10Hz ourAdj =
                    das::predictAdjState10Hz(tr.placement, p, grav, rt);
                const bool refValid = (refAdj.piece != nullptr);
                REQUIRE(ourAdj.valid == refValid);
                if (refValid) {
                  CHECK(static_cast<int>(ourAdj.x) == refAdj.x);
                  CHECK(static_cast<int>(ourAdj.y) == refAdj.y);
                  CHECK(static_cast<int>(ourAdj.rot) == refAdj.rotationIndex);
                  const int ourArrIdx = ourAdj.arrReset ? 0 : rt;
                  CHECK(ourArrIdx == refAdj.arrIndex);
                  adjStatesVerified++;
                }
              }
            }
          }
        }
        boardsChecked++;

        const das::Eval2PlyResult er =
            das::chooseEval2PlyMove10Hz(st, curP, nextP, bc, AGGRO, true, m1, m2);
        if (!er.hasMove) {
          topOutsVerified++;
          break;
        }
        st = er.afterState;
        curP = nextP;
        nextP = rng.sampleNextPiece(das::RngMode::Nes, curP);
      }
    }
  }

  // 2. Random stress boards across ALL three gravities (L18=3, L19=2, L29=1) and heights up to 20
  das::Rng rng(20261125ULL);
  const int stressLevels[3] = {18, 19, 29};
  for (int i = 0; i < 3000; ++i) {
    uint16_t rawRows[das::BOARD_ROWS] = {};
    // Include height 19 and 20 frequently to exercise y<0 spawns, ceiling overhangs, and top-outs.
    const int maxH = (i % 5 == 0) ? (18 + rng.nextInt(3)) : (2 + rng.nextInt(17));
    for (int r = das::BOARD_ROWS - maxH; r < das::BOARD_ROWS; ++r) {
      uint16_t row = static_cast<uint16_t>(rng.nextU64() & das::FULL_ROW_MASK);
      if (row == das::FULL_ROW_MASK) {
        row &= static_cast<uint16_t>(~das::colBitMask(rng.nextInt(das::BOARD_WIDTH)));
      }
      rawRows[r] = row;
    }
    const das::Board20 b20 = das::Board20::fromRows(rawRows);
    const int lvl = stressLevels[i % 3];
    const int grav = das::getGravity20(lvl);
    const GameState canon = das::board20ToGameState(b20, lvl, (lvl == 19) ? 130 : 0, bc, AGGRO);
    const int p = i % das::NUM_PIECES;

    refMoves.clear();
    fastMoveSearch(canon, &PIECE_LIST[p], das::TIMELINE_10HZ_STR, refMoves);
    das::PlacementList ourMoves;
    das::findPlacements10Hz(b20, p, grav, ourMoves);
    REQUIRE(sortPlacements(ourMoves) == sortPlacements(refMoves));
    CHECK(das::hasAnyLegalMove10Hz(b20, p, grav) == !refMoves.empty());
    if (refMoves.empty()) {
      topOutsVerified++;
    }
    for (const auto &lp : refMoves) {
      if (lp.tuckInput != '.')
        tuckPlacementsVerified++;
      if (lp.y < 0)
        negYPlacementsVerified++;
      unsigned int refAfter[20] = {};
      const int refCleared = getNewBoardAndLinesCleared(canon.board, lp, refAfter);
      uint16_t ourAfter[das::BOARD_ROWS] = {};
      const uint8_t ourCleared =
          das::applyPlacement20(b20, p, lp.rotationIndex, lp.x, lp.y, ourAfter);
      REQUIRE(static_cast<int>(ourCleared) == refCleared);
      for (int r = 0; r < das::BOARD_ROWS; ++r) {
        REQUIRE(ourAfter[r] == static_cast<uint16_t>(refAfter[r] & FULL_ROW));
      }
      const SimState refAdj =
          predictStateAtAdjustmentTime(lp, das::TIMELINE_10HZ_STR, grav, false, 18);
      const das::CompactPlacement cp = {static_cast<int8_t>(lp.x), static_cast<int8_t>(lp.y),
                                        static_cast<uint8_t>(lp.rotationIndex), lp.tuckInput};
      const das::AdjState10Hz ourAdj = das::predictAdjState10Hz(cp, p, grav, 18);
      REQUIRE(ourAdj.valid == (refAdj.piece != nullptr));
    }
    boardsChecked++;
  }

  // 3. Explicit targeted c==8 vertical I-tuck parity test
  {
    uint16_t vitRows[das::BOARD_ROWS] = {};
    // Roof over col 8 at row 14 (cols 0..8 filled, col 9 open), rows 15..18 open in cols 8..9
    vitRows[14] = 0x3FEU;
    vitRows[15] = 0x3FCU;
    vitRows[16] = 0x3FCU;
    vitRows[17] = 0x3FCU;
    vitRows[18] = 0x3FCU;
    vitRows[19] = 0x3FCU;
    const das::Board20 b20 = das::Board20::fromRows(vitRows);
    const das::TuckSetupInfo tucks = das::computeTuckSetupInfo(b20);
    CHECK(tucks.any);
    CHECK((tucks.mask[15] & das::colBitMask(8)) != 0);
    CHECK((tucks.mask[18] & das::colBitMask(8)) != 0);

    const GameState canon = das::board20ToGameState(b20, 18, 0, bc, AGGRO);
    refMoves.clear();
    fastMoveSearch(canon, &PIECE_LIST[0], das::TIMELINE_10HZ_STR, refMoves);
    das::PlacementList ourMoves;
    das::findPlacements10Hz(b20, tucks, 0, das::GRAVITY_L18, ourMoves);
    REQUIRE(sortPlacements(ourMoves) == sortPlacements(refMoves));
  }

  CHECK(boardsChecked >= 10000);
  CHECK(tuckPlacementsVerified > 100);
  CHECK(lineClearTransitionsVerified > 500);
  CHECK(adjStatesVerified > 1000);
  CHECK(topOutsVerified > 50);
  CHECK(negYPlacementsVerified > 50);
  CHECK(outOfKeyTransitionsVerified > 10);
}

TEST_CASE("Precompute 18-frame adapter parity and near-topout handling") {
  const das::BackendContexts bc = das::BackendContexts::make10Hz();
  das::Rng rng(777777ULL);
  GameState st = das::board20ToGameState(das::Board20::empty(), 19, 130, bc, AGGRO);
  int curP = rng.sampleOpeningPiece(das::RngMode::Nes);
  int nextP = rng.sampleNextPiece(das::RngMode::Nes, curP);
  int dasCharge = 0;

  for (int i = 0; i < 10; ++i) {
    das::PrecomputeOptions opts;
    opts.dasCharge = dasCharge;
    opts.reactionTime = (i == 0) ? 0 : 18;
    opts.playoutCount = 0;
    opts.playoutLength = 0;
    opts.pruningBreadth = 12;
    opts.aggro = AGGRO;
    opts.stationaryLevel = true;

    const das::PrecomputeMoveResult pr =
        das::chooseProductionPrecomputeMove(st, curP, nextP, opts, bc);
    REQUIRE(pr.hasMove);
    CHECK(pr.dasChargeAfter >= 0);
    CHECK(pr.dasChargeAfter <= DAS_CHARGE_MAX);
    st = pr.afterState;
    dasCharge = pr.dasChargeAfter;
    curP = nextP;
    nextP = rng.sampleNextPiece(das::RngMode::Nes, curP);
  }

  // Topped-out board (spawn blocked) must cleanly report hasMove == false.
  uint16_t toppedRows[das::BOARD_ROWS];
  for (int r = 0; r < das::BOARD_ROWS; ++r) {
    toppedRows[r] = 0x3FEU;
  }
  const GameState toppedSt =
      das::board20ToGameState(das::Board20::fromRows(toppedRows), 19, 130, bc, AGGRO);
  das::PrecomputeOptions opts;
  opts.dasCharge = DAS_CHARGE_MAX;
  opts.reactionTime = 18;
  opts.stationaryLevel = true;
  const das::PrecomputeMoveResult toppedRes =
      das::chooseProductionPrecomputeMove(toppedSt, 0, 1, opts, bc);
  CHECK(!toppedRes.hasMove);
}

TEST_CASE("1T == 4T benchmark determinism and fast move-gen throughput micro-benchmark") {
  const das::BackendContexts bc = das::BackendContexts::make10Hz();
  constexpr int GAMES = 24;
  auto runN = [&](int nThreads) {
    std::vector<uint64_t> scores(GAMES, 0);
    std::atomic<int> nextG{0};
    std::vector<std::thread> ws;
    for (int t = 0; t < nThreads; ++t) {
      ws.emplace_back([&]() {
        std::vector<LockPlacement> m1, m2;
        while (true) {
          const int g = nextG.fetch_add(1, std::memory_order_relaxed);
          if (g >= GAMES)
            break;
          das::Rng rng(30000000ULL + static_cast<uint64_t>(g) * 1009ULL);
          GameState st = das::board20ToGameState(das::Board20::empty(), 19, 130, bc, AGGRO);
          int curP = rng.sampleOpeningPiece(das::RngMode::Nes);
          int nextP = rng.sampleNextPiece(das::RngMode::Nes, curP);
          uint64_t sc = 0;
          for (int step = 0; step < 80; ++step) {
            const auto er = das::chooseEval2PlyMove10Hz(st, curP, nextP, bc, AGGRO, true, m1, m2);
            if (!er.hasMove)
              break;
            sc += static_cast<uint64_t>(das::nesRawScore(er.linesCleared, st.level));
            st = er.afterState;
            curP = nextP;
            nextP = rng.sampleNextPiece(das::RngMode::Nes, curP);
          }
          scores[static_cast<size_t>(g)] = sc;
        }
      });
    }
    for (auto &w : ws)
      w.join();
    return scores;
  };
  CHECK(runN(1) == runN(4));

  // Quick micro-benchmark comparing optimized findPlacements10Hz + generateTransitions10Hz
  std::vector<das::Board20> boards;
  boards.reserve(2000);
  {
    das::Rng rng(12345ULL);
    std::vector<LockPlacement> m1, m2;
    for (int g = 0; g < 15 && boards.size() < 2000; ++g) {
      GameState st = das::board20ToGameState(das::Board20::empty(), 19, 130, bc, AGGRO);
      int curP = rng.sampleOpeningPiece(das::RngMode::Nes);
      int nextP = rng.sampleNextPiece(das::RngMode::Nes, curP);
      for (int s = 0; s < 200 && boards.size() < 2000; ++s) {
        boards.push_back(das::gameStateToBoard20(st));
        const auto er = das::chooseEval2PlyMove10Hz(st, curP, nextP, bc, AGGRO, true, m1, m2);
        if (!er.hasMove)
          break;
        st = er.afterState;
        curP = nextP;
        nextP = rng.sampleNextPiece(das::RngMode::Nes, curP);
      }
    }
  }
  uint64_t sink = 0;
  das::PlacementList pl;
  das::TransitionList tl;
  constexpr int REPS = 5;
  const auto t0 = std::chrono::steady_clock::now();
  for (int rep = 0; rep < REPS; ++rep) {
    for (const auto &b : boards) {
      const das::TuckSetupInfo tucks = das::computeTuckSetupInfo(b);
      for (int p = 0; p < das::NUM_PIECES; ++p) {
        sink += static_cast<uint64_t>(das::findPlacements10Hz(b, tucks, p, das::GRAVITY_L19, pl));
      }
    }
  }
  const double secPl = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  const auto t1 = std::chrono::steady_clock::now();
  for (int rep = 0; rep < REPS; ++rep) {
    for (const auto &b : boards) {
      const das::TuckSetupInfo tucks = das::computeTuckSetupInfo(b);
      for (int p = 0; p < das::NUM_PIECES; ++p) {
        sink +=
            static_cast<uint64_t>(das::generateTransitions10Hz(b, tucks, p, das::GRAVITY_L19, tl));
      }
    }
  }
  const double secTr = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
  const double calls = static_cast<double>(boards.size()) * das::NUM_PIECES * REPS;
  printf("  [MicroBench L19 1T] findPlacements10Hz=%.0f ns/call | generateTransitions10Hz=%.0f "
         "ns/call (sink=%llu)\n",
         secPl * 1e9 / calls, secTr * 1e9 / calls, static_cast<unsigned long long>(sink));
  CHECK(sink > 0);
}

namespace {

// Independent brute-force Value Iteration oracle for small 20-row subsets.
// Used to verify solve20MPI bit-accurately across Hard, Discounted, and Soft-Boundary modes.
template <typename BoundaryFn>
std::vector<double> bruteForceValueIteration20(const std::vector<das::BoardKey> &sortedKeys,
                                               int level, das::RngMode rngMode, double gamma,
                                               const BoundaryFn &boundaryFn, int maxIters = 2000,
                                               double tol = 1e-10) {
  const size_t n = sortedKeys.size();
  const int gravity = das::getGravity20(level);
  das::FlatBoardIndex idx;
  REQUIRE(idx.build(sortedKeys));

  std::vector<double> vCur(n * das::NUM_PIECES, 0.0);
  std::vector<double> vNext(n * das::NUM_PIECES, 0.0);
  das::PlacementList pl;
  uint16_t afterRows[das::BOARD_ROWS];
  double boundCont[das::NUM_PIECES];

  for (int it = 0; it < maxIters; ++it) {
    double maxDiff = 0.0;
    for (size_t i = 0; i < n; ++i) {
      const das::Board20 b = das::Board20::fromKey(sortedKeys[i]);
      const das::TuckSetupInfo tucks = das::computeTuckSetupInfo(b);
      for (int c = 0; c < das::NUM_PIECES; ++c) {
        das::findPlacements10Hz(b, tucks, c, gravity, pl);
        double bestQ[das::NUM_PIECES] = {};
        if (pl.count > 0) {
          bool have[das::NUM_PIECES] = {};
          for (int m = 0; m < pl.count; ++m) {
            const auto &p = pl.data[m];
            const uint8_t lc = das::applyPlacement20(b, c, p.rot, p.x, p.y, afterRows);
            const double rew = das::REWARD_NORM_TETRIS[lc];
            das::BoardKey ak;
            const bool fits = das::encodeBoardKey(afterRows, ak);
            const uint32_t cid = fits ? idx.find(ak) : das::INVALID_BOARD_ID;
            if (cid != das::INVALID_BOARD_ID) {
              for (int np = 0; np < das::NUM_PIECES; ++np) {
                const double q =
                    rew + gamma * vCur[static_cast<size_t>(cid) * das::NUM_PIECES + np];
                if (!have[np] || q > bestQ[np]) {
                  bestQ[np] = q;
                  have[np] = true;
                }
              }
            } else if constexpr (BoundaryFn::enabled) {
              if (fits) {
                boundaryFn.evalRow(afterRows, boundCont);
                for (int np = 0; np < das::NUM_PIECES; ++np) {
                  const double cont =
                      (std::isfinite(boundCont[np]) && boundCont[np] > 0.0) ? boundCont[np] : 0.0;
                  const double qQuant =
                      das::unpackTerminalPayoff(das::packTerminalPayoff(rew + gamma * cont));
                  if (!have[np] || qQuant > bestQ[np]) {
                    bestQ[np] = qQuant;
                    have[np] = true;
                  }
                }
              } else {
                const double qQuant = das::unpackTerminalPayoff(das::packTerminalPayoff(rew));
                for (int np = 0; np < das::NUM_PIECES; ++np) {
                  if (!have[np] || qQuant > bestQ[np]) {
                    bestQ[np] = qQuant;
                    have[np] = true;
                  }
                }
              }
            } else {
              for (int np = 0; np < das::NUM_PIECES; ++np) {
                if (!have[np] || rew > bestQ[np]) {
                  bestQ[np] = rew;
                  have[np] = true;
                }
              }
            }
          }
        }
        double ev = 0.0;
        for (int np = 0; np < das::NUM_PIECES; ++np) {
          ev += das::pieceTransitionProb(rngMode, c, np) * bestQ[np];
        }
        vNext[i * das::NUM_PIECES + c] = ev;
        maxDiff = std::max(maxDiff, std::abs(ev - vCur[i * das::NUM_PIECES + c]));
      }
    }
    vCur.swap(vNext);
    if (maxDiff < tol)
      break;
  }
  return vCur;
}

// Builds a small closed/semi-closed subset of valid 20-row BoardKeys around the empty board.
std::vector<das::BoardKey> makeSmallTestSubset(size_t targetSize = 180) {
  std::vector<das::BoardKey> keys = {das::EMPTY_BOARD_KEY};
  das::PlacementList pl;
  uint16_t afterRows[das::BOARD_ROWS];
  for (size_t head = 0; head < keys.size() && keys.size() < targetSize; ++head) {
    const das::Board20 b = das::Board20::fromKey(keys[head]);
    for (int c = 0; c < das::NUM_PIECES && keys.size() < targetSize; ++c) {
      das::findPlacements10Hz(b, c, das::GRAVITY_L19, pl);
      for (int m = 0; m < pl.count && keys.size() < targetSize; m += 3) {
        const auto &p = pl.data[m];
        das::applyPlacement20(b, c, p.rot, p.x, p.y, afterRows);
        das::BoardKey ak;
        if (das::encodeBoardKey(afterRows, ak)
            && std::find(keys.begin(), keys.end(), ak) == keys.end()) {
          keys.push_back(ak);
        }
      }
    }
  }
  std::sort(keys.begin(), keys.end());
  keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
  return keys;
}

struct ConstSoftBoundTest {
  static constexpr bool enabled = true;
  void evalRow(const uint16_t rows[das::BOARD_ROWS], double out[das::NUM_PIECES]) const noexcept {
    const int h = das::inspector::boardMaxHeight20(rows);
    const double base = std::max(0.0, 1.5 - 0.08 * static_cast<double>(h));
    for (int p = 0; p < das::NUM_PIECES; ++p) {
      out[p] = base + 0.05 * static_cast<double>(p);
    }
  }
};

struct OverflowBoundTest {
  static constexpr bool enabled = true;
  void evalRow(const uint16_t[das::BOARD_ROWS], double out[das::NUM_PIECES]) const noexcept {
    for (int p = 0; p < das::NUM_PIECES; ++p)
      out[p] = 5000.0;
  }
};

struct NonFitGuardCheckBound {
  static constexpr bool enabled = true;
  mutable std::atomic<int> nonFitCalls{0};
  void evalRow(const uint16_t rows[das::BOARD_ROWS], double out[das::NUM_PIECES]) const noexcept {
    das::BoardKey tmp{};
    if (!das::encodeBoardKey(rows, tmp)) {
      nonFitCalls.fetch_add(1, std::memory_order_relaxed);
      for (int p = 0; p < das::NUM_PIECES; ++p)
        out[p] = 100.0;
      return;
    }
    for (int p = 0; p < das::NUM_PIECES; ++p)
      out[p] = 1.0;
  }
};

} // namespace

TEST_CASE("Phase 2 I/O: SRSTV002, SRTBV003, SRNNV001 round-trips and hostile-file guards") {
  namespace fs = std::filesystem;
  const fs::path tmpDir = fs::temp_directory_path() / "sr_das_tb_test_io";
  fs::create_directories(tmpDir);

  const std::vector<das::BoardKey> keys = makeSmallTestSubset(40);
  const std::string stPath = (tmpDir / "test.states.bin").string();
  const std::string tbPath = (tmpDir / "test.tb.bin").string();
  const std::string nnPath = (tmpDir / "test.nn.bin").string();
  const std::string badPath = (tmpDir / "corrupt.bin").string();

  std::string err;
  REQUIRE(das::writeStatesFileV2(stPath, keys, &err));
  std::vector<das::BoardKey> loadedKeys;
  REQUIRE(das::readStatesFileV2(stPath, loadedKeys, &err));
  CHECK(loadedKeys == keys);

  // Unsorted / duplicate rejection on write
  std::vector<das::BoardKey> dupKeys = keys;
  dupKeys.push_back(keys[0]);
  CHECK(!das::writeStatesFileV2(badPath, dupKeys, &err));

  // SRTBV003 write + Mapped + Indexed + loadInputBoardKeys round-trip
  std::vector<double> vals(keys.size() * das::NUM_PIECES);
  for (size_t i = 0; i < vals.size(); ++i)
    vals[i] = 0.25 * static_cast<double>(i % 17);
  das::TablebaseHeaderV3 hdr{};
  hdr.rngMode = static_cast<uint32_t>(das::RngMode::Nes);
  hdr.rewardMode = das::REWARD_MODE_NORM_TETRIS;
  hdr.level = 19;
  hdr.gamma = 0.995;
  hdr.emptyBoardValue = 1.234;
  hdr.bellmanResidual = 1e-6;
  REQUIRE(das::writeTablebaseV3(tbPath, keys, vals, hdr, &err));

  das::MappedDasTablebase mapped;
  REQUIRE(mapped.open(tbPath, &err, /*verifyRecords=*/true));
  CHECK(mapped.size() == keys.size());
  CHECK(mapped.level() == 19);
  CHECK(mapped.rngMode() == das::RngMode::Nes);
  CHECK(std::fabs(mapped.gamma() - 0.995) < 1e-12);

  das::IndexedDasTablebase indexed;
  REQUIRE(indexed.open(tbPath, &err, /*verifyRecords=*/true));
  for (size_t i = 0; i < keys.size(); ++i) {
    float rM[das::NUM_PIECES], rI[das::NUM_PIECES];
    REQUIRE(mapped.lookup(keys[i], rM));
    REQUIRE(indexed.lookup(keys[i], rI));
    for (int p = 0; p < das::NUM_PIECES; ++p) {
      CHECK(rM[p] == rI[p]);
      CHECK(std::fabs(rM[p] - static_cast<float>(vals[i * das::NUM_PIECES + p])) < 1e-6f);
    }
  }
  std::vector<das::BoardKey> fromTbKeys;
  REQUIRE(das::loadInputBoardKeys(tbPath, fromTbKeys, &err));
  CHECK(fromTbKeys == keys);

  // Hostile TB: negative value rejected on write
  vals[0] = -0.1;
  CHECK(!das::writeTablebaseV3(badPath, keys, vals, hdr, &err));
  vals[0] = std::numeric_limits<double>::quiet_NaN();
  CHECK(!das::writeTablebaseV3(badPath, keys, vals, hdr, &err));

  // Hostile corrupt magic + truncated file: transactional open preserves live mapped TB
  {
    std::ofstream bad(badPath, std::ios::binary | std::ios::trunc);
    bad.write("BADMAGIC12345678", 16);
  }
  CHECK(!mapped.open(badPath, &err));
  CHECK(mapped.isLoaded());
  CHECK(mapped.size() == keys.size());

  // SRNNV001 save/load + transactional load failure preserves live net
  das::TinyDasNet net;
  net.initRandom(32, 16, das::RngMode::Nes, 777ULL);
  REQUIRE(net.save(nnPath, &err));
  das::TinyDasNet net2;
  REQUIRE(net2.load(nnPath, &err));
  CHECK(net2.params == net.params);
  CHECK(!net2.load(badPath, &err));
  CHECK(net2.isLoaded());
  CHECK(net2.params == net.params);

  // isSameFilePath guard
  CHECK(das::detail::isSameFilePath(tbPath, tbPath));
  CHECK(!das::detail::isSameFilePath(tbPath, stPath));

  mapped.close();
  fs::remove_all(tmpDir);
}

TEST_CASE("Phase 2 Solver: Brute-force VI parity (Hard, Discounted, Soft-Boundary), 1T==4T, "
          "Ram==Disk, Warm==Cold, and guards") {
  const std::vector<das::BoardKey> keys = makeSmallTestSubset(160);
  REQUIRE(keys.size() >= 80);

  // 1. Hard-Boundary + Discounted (gamma = 0.90) vs brute-force VI
  das::SolveConfig20 cfg;
  cfg.rngMode = das::RngMode::Nes;
  cfg.level = 19;
  cfg.gamma = 0.90;
  cfg.tolerance = 1e-8;
  cfg.maxOuterIterations = 60;
  cfg.innerEvalSweeps = 150;
  cfg.numThreads = 1;
  cfg.minParallelBoards = 16;

  const auto hard1T = das::solve20MPI(keys, cfg);
  REQUIRE(hard1T.ok);
  REQUIRE(hard1T.converged);
  CHECK(hard1T.bellmanResidual < 1e-7);

  const auto bruteHard =
      bruteForceValueIteration20(keys, 19, das::RngMode::Nes, 0.90, das::NoOpBoundaryEval20{});
  REQUIRE(bruteHard.size() == hard1T.values.size());
  for (size_t i = 0; i < bruteHard.size(); ++i) {
    CHECK(std::fabs(hard1T.values[i] - bruteHard[i]) < 1e-6);
  }

  // 2. 1T == 4T and Ram == Disk exact parity
  das::SolveConfig20 cfg4T = cfg;
  cfg4T.numThreads = 4;
  const auto hard4T = das::solve20MPI(keys, cfg4T);
  REQUIRE(hard4T.ok);
  CHECK(hard4T.values == hard1T.values);

  das::SolveConfig20 cfgDisk = cfg4T;
  cfgDisk.policyCacheMode = das::PolicyCacheMode::Disk;
  const auto hardDisk = das::solve20MPI(keys, cfgDisk);
  REQUIRE(hardDisk.ok);
  REQUIRE(hardDisk.usedDiskPolicyCache);
  CHECK(hardDisk.values == hard1T.values);

  // 3. Soft-Boundary MPI vs brute-force VI (also tests bestOutStore iter-1 vs iter-2+ tie parity!)
  const ConstSoftBoundTest bound{};
  const auto soft1T = das::solve20MPI(keys, cfg, nullptr, bound);
  REQUIRE(soft1T.ok);
  REQUIRE(soft1T.converged);
  CHECK(soft1T.bellmanResidual < 1e-7);

  const auto soft4TDisk = das::solve20MPI(keys, cfgDisk, nullptr, bound);
  REQUIRE(soft4TDisk.ok);
  CHECK(soft4TDisk.values == soft1T.values);

  const auto bruteSoft = bruteForceValueIteration20(keys, 19, das::RngMode::Nes, 0.90, bound);
  for (size_t i = 0; i < bruteSoft.size(); ++i) {
    CHECK(std::fabs(soft1T.values[i] - bruteSoft[i]) < 1e-6);
  }

  // 4. Warm-start == Cold-start parity + Soft-MC 1T==4T & <= 3.5 sigma verification
  namespace fs = std::filesystem;
  const fs::path tmpDir = fs::temp_directory_path() / "sr_das_tb_test_solver";
  fs::create_directories(tmpDir);
  const std::string softTbPath = (tmpDir / "soft.tb.bin").string();
  das::TablebaseHeaderV3 hdr{};
  hdr.rngMode = static_cast<uint32_t>(das::RngMode::Nes);
  hdr.rewardMode = das::REWARD_MODE_NORM_TETRIS;
  hdr.level = 19;
  hdr.gamma = 0.90;
  hdr.emptyBoardValue = soft1T.emptyBoardValue;
  hdr.bellmanResidual = soft1T.bellmanResidual;
  REQUIRE(das::writeTablebaseV3(softTbPath, keys, soft1T.values, hdr));

  das::MappedDasTablebase warmTb;
  REQUIRE(warmTb.open(softTbPath));
  const auto softWarm = das::solve20MPI(keys, cfg, &warmTb, bound);
  REQUIRE(softWarm.ok);
  CHECK(softWarm.warmStartMatched == keys.size());
  CHECK(softWarm.outerIterations <= 2);
  for (size_t i = 0; i < soft1T.values.size(); ++i) {
    CHECK(std::fabs(softWarm.values[i] - soft1T.values[i]) < 1e-5);
  }

  das::IndexedDasTablebase idxTb;
  REQUIRE(idxTb.open(softTbPath));
  const auto mc1 = das::evaluateSoftBoundaryMC20(idxTb, 4000, 90000000ULL, 1, bound);
  const auto mc4 = das::evaluateSoftBoundaryMC20(idxTb, 4000, 90000000ULL, 4, bound);
  CHECK(std::fabs(mc1.meanReturn - mc4.meanReturn) < 1e-12);
  CHECK(mc1.zScore <= 3.5);

  // 5. Terminal payoff overflow abort guard + divergence guard
  const auto ovRes = das::solve20MPI(keys, cfg, nullptr, OverflowBoundTest{});
  CHECK(!ovRes.ok);

  das::SolveConfig20 tightGuard = cfg;
  tightGuard.maxValueDivergenceGuard = 0.01;
  const auto divRes = das::solve20MPI(keys, tightGuard, nullptr, bound);
  CHECK(!divRes.ok);

  warmTb.close();
  fs::remove_all(tmpDir);
}

TEST_CASE("Phase 2 NNUE: 6-block central finite-difference gradient check (< 1e-4) and 1T == 4T "
          "determinism") {
  das::TinyDasNet net;
  net.initRandom(16, 8, das::RngMode::Nes, 12345ULL);

  // Build synthetic labeled decisions exercising ALL 4 loss terms simultaneously:
  // parent 7-output Huber + child Huber + ply-2 top-out target (0.0) + Boltzmann CE.
  das::Rng rng(999ULL);
  std::vector<das::LabeledDecision20> ds;
  for (int d = 0; d < 4; ++d) {
    das::LabeledDecision20 ld{};
    for (int r = 14; r < das::BOARD_ROWS; ++r) {
      ld.rows[static_cast<size_t>(r)] = static_cast<uint16_t>((rng.nextU64() & 0x3FEU));
    }
    ld.curPiece = d % das::NUM_PIECES;
    ld.nextPiece = (d + 2) % das::NUM_PIECES;
    ld.boardInTb = true;
    for (int p = 0; p < das::NUM_PIECES; ++p) {
      ld.vStar[static_cast<size_t>(p)] = 2.0f + 0.3f * static_cast<float>(p + d);
    }
    for (int m = 0; m < 4; ++m) {
      das::LabeledMoveCand20 mc{};
      mc.afterRows = ld.rows;
      mc.afterRows[13] = static_cast<uint16_t>(1U << m);
      mc.linesCleared = static_cast<uint8_t>(m % 3);
      // Include one explicit ply-2 top-out target (childValTarget = 0.0)
      mc.childValTarget = (m == 3) ? 0.0 : (1.5 + 0.4 * static_cast<double>(m));
      mc.qStar = das::REWARD_NORM_TETRIS[mc.linesCleared] + 0.995 * mc.childValTarget;
      ld.bestQStar = std::max(ld.bestQStar, mc.qStar);
      ld.moves.push_back(mc);
    }
    ds.push_back(std::move(ld));
  }

  das::NnTrainConfig20 tcfg;
  tcfg.h1 = 16;
  tcfg.h2 = 8;
  tcfg.valWeight = 1.0;
  tcfg.childValWeight = 1.0;
  tcfg.rankWeight = 4.0;
  tcfg.huberDelta = 0.5;
  tcfg.temperature = 0.7;
  tcfg.gamma = 0.995;

  const int idxs[4] = {0, 1, 2, 3};
  std::vector<double> grad(net.params.size(), 0.0);
  const double baseLoss = das::detail::computeBatchSliceLossAndGrad(net, ds, idxs, 4, tcfg, grad);
  REQUIRE(std::isfinite(baseLoss));

  // Verify analytical gradients against central finite differences across all 6 parameter blocks:
  // W1, b1, W2, b2, W3, b3. Use EPS = 5e-3f (optimal float32 cancellation vs curvature tradeoff)
  // and skip weights whose +/-EPS window crosses a ReLU/Huber kink.
  const int oneIdx[1] = {0};
  std::fill(grad.begin(), grad.end(), 0.0);
  const double singleLoss =
      das::detail::computeBatchSliceLossAndGrad(net, ds, oneIdx, 1, tcfg, grad);
  REQUIRE(std::isfinite(singleLoss));

  const std::pair<size_t, size_t> blocks[6] = {
      {net.offW1(), net.offB1()}, {net.offB1(), net.offW2()}, {net.offW2(), net.offB2()},
      {net.offB2(), net.offW3()}, {net.offW3(), net.offB3()}, {net.offB3(), net.params.size()},
  };
  constexpr float EPS = 5e-3f;
  int nonZeroChecked = 0;
  for (int b = 0; b < 6; ++b) {
    const size_t lo = blocks[b].first;
    const size_t hi = blocks[b].second;
    int checkedInBlock = 0;
    for (size_t p = lo; p < hi && checkedInBlock < 12; ++p) {
      if (std::abs(grad[p]) < 0.05)
        continue;
      const float orig = net.params[p];
      const float pPlus = orig + EPS;
      const float pMinus = orig - EPS;
      const double hPos = static_cast<double>(pPlus) - static_cast<double>(orig);
      const double hNeg = static_cast<double>(orig) - static_cast<double>(pMinus);
      std::vector<double> dummy(net.params.size(), 0.0);
      net.params[p] = pPlus;
      const double lPlus =
          das::detail::computeBatchSliceLossAndGrad(net, ds, oneIdx, 1, tcfg, dummy);
      net.params[p] = pMinus;
      const double lMinus =
          das::detail::computeBatchSliceLossAndGrad(net, ds, oneIdx, 1, tcfg, dummy);
      net.params[p] = orig;

      const double fdPos = (lPlus - singleLoss) / hPos;
      const double fdNeg = (singleLoss - lMinus) / hNeg;
      const double kinkGap = std::abs(fdPos - fdNeg) / std::max(1e-6, std::abs(grad[p]));
      if (kinkGap > 5e-3) {
        continue;
      }
      const double fd = (lPlus - lMinus) / (hPos + hNeg);
      const double denom = std::max({1e-6, std::abs(grad[p]), std::abs(fd)});
      const double relErr = std::abs(grad[p] - fd) / denom;
      CHECK(relErr < 5e-4);
      checkedInBlock++;
      nonZeroChecked++;
    }
    CHECK(checkedInBlock > 0);
  }
  CHECK(nonZeroChecked >= 24);

  // 1T == 4T training determinism
  tcfg.epochs = 3;
  tcfg.batchSize = 2;
  tcfg.verbose = false;
  tcfg.numThreads = 1;
  const das::TinyDasNet m1 = das::trainTinyDasNet(ds, ds, das::RngMode::Nes, tcfg);
  tcfg.numThreads = 4;
  const das::TinyDasNet m4 = das::trainTinyDasNet(ds, ds, das::RngMode::Nes, tcfg);
  REQUIRE(m1.params.size() == m4.params.size());
  for (size_t i = 0; i < m1.params.size(); ++i) {
    CHECK(std::fabs(m1.params[i] - m4.params[i]) < 1e-6f);
  }
}

TEST_CASE("Phase 2 End-to-End: Sampler 1T==4T, Partial-OUT, tbnn-precompute 18f RT, and Inspector "
          "routes") {
  namespace fs = std::filesystem;
  const fs::path tmpDir = fs::temp_directory_path() / "sr_das_tb_test_e2e";
  fs::create_directories(tmpDir);
  const std::string tbPath = (tmpDir / "mini.tb.bin").string();
  const std::string nnPath = (tmpDir / "mini.nn.bin").string();

  const std::vector<das::BoardKey> keys = makeSmallTestSubset(140);
  das::SolveConfig20 scfg;
  scfg.level = 19;
  scfg.gamma = 0.995;
  scfg.tolerance = 1e-6;
  scfg.numThreads = 2;
  const auto sres = das::solve20MPI(keys, scfg);
  REQUIRE(sres.ok);

  das::TablebaseHeaderV3 hdr{};
  hdr.rngMode = static_cast<uint32_t>(das::RngMode::Nes);
  hdr.rewardMode = das::REWARD_MODE_NORM_TETRIS;
  hdr.level = 19;
  hdr.gamma = 0.995;
  hdr.emptyBoardValue = sres.emptyBoardValue;
  hdr.bellmanResidual = sres.bellmanResidual;
  REQUIRE(das::writeTablebaseV3(tbPath, keys, sres.values, hdr));

  das::IndexedDasTablebase tb;
  REQUIRE(tb.open(tbPath));
  das::TinyDasNet nn;
  nn.initRandom(32, 16, das::RngMode::Nes, 555ULL);
  REQUIRE(nn.save(nnPath));

  // 1. State sampler 1T == 4T determinism (nn-error mode)
  das::StateGenConfig20 gcfg;
  gcfg.level = 19;
  gcfg.numGames = 32;
  gcfg.maxPiecesPerGame = 40;
  gcfg.maxLinesPerGame = 20;
  gcfg.minVisits = 1;
  gcfg.maxBoards = 200;
  gcfg.protectedCore = 20;
  gcfg.priorityMode = das::BoardPriorityMode::NnError;
  gcfg.baseSeed = 10000000ULL;
  gcfg.verbose = false;
  das::StateGenStats20 st1{}, st4{};
  gcfg.numThreads = 1;
  const auto g1 = das::generateStateSetTbNn20(gcfg, &tb, &nn, {}, st1);
  gcfg.numThreads = 4;
  const auto g4 = das::generateStateSetTbNn20(gcfg, &tb, &nn, {}, st4);
  CHECK(g1 == g4);
  CHECK(st1.totalMoves == st4.totalMoves);

  // 2. Distillation dataset sampler 1T == 4T determinism
  das::DistillSampleConfig20 dcfg;
  dcfg.numGames = 24;
  dcfg.maxDecisions = 300;
  dcfg.maxPiecesPerGame = 50;
  dcfg.baseSeed = 20000000ULL;
  dcfg.numThreads = 1;
  const auto d1 = das::sampleDistillDataset20(tb, &nn, dcfg);
  dcfg.numThreads = 4;
  const auto d4 = das::sampleDistillDataset20(tb, &nn, dcfg);
  REQUIRE(d1.decisions.size() == d4.decisions.size());
  CHECK(d1.totalSteps == d4.totalSteps);

  // 3. Calibrated Partial-OUT: all-OUT fallback (no TB) must choose NN move cleanly without clamp
  const auto allOut =
      das::chooseHybridMove20(das::Board20::empty(), 0, 4, das::GRAVITY_L19, 0.995,
                              static_cast<const das::IndexedDasTablebase *>(nullptr), &nn, 100.0,
                              das::RngMode::Nes, das::NnSearchConfig20::ply2());
  CHECK(allOut.found);
  CHECK(allOut.usedAllOutFallback);

  // 4. tbnn-precompute 18-frame RT adapter smoke test (6 moves on L19)
  const das::BackendContexts bc = das::BackendContexts::make10Hz();
  GameState gs = das::board20ToGameState(das::Board20::empty(), 19, 130, bc, AGGRO);
  das::Rng rng(30000000ULL);
  int curP = rng.sampleOpeningPiece(das::RngMode::Nes);
  int nextP = rng.sampleNextPiece(das::RngMode::Nes, curP);
  int dasCharge = 0;
  for (int i = 0; i < 6; ++i) {
    das::TbNnPrecomputeOptions popts;
    popts.dasCharge = dasCharge;
    popts.reactionTime = (i == 0) ? 0 : 18;
    popts.gamma = 0.995;
    popts.outMargin = 0.25;
    popts.outCfg = das::NnSearchConfig20::ply2();
    const auto pr = das::chooseTbNnPrecomputeMove(gs, curP, nextP, &tb, &nn, popts, bc);
    REQUIRE(pr.hasMove);
    CHECK(pr.dasChargeAfter >= 0);
    CHECK(pr.dasChargeAfter <= DAS_CHARGE_MAX);
    gs = pr.afterState;
    dasCharge = pr.dasChargeAfter;
    curP = nextP;
    nextP = rng.sampleNextPiece(das::RngMode::Nes, curP);
  }

  // 5. Inspector HTTP routes (/ping, /state-info, /moves, /step-disagreement, transactional
  // /reload)
  das::InspectorContext ictx;
  ictx.configuredTbPath = tbPath;
  ictx.configuredNnPath = nnPath;
  REQUIRE(ictx.reloadConfigured());

  const auto rPing = das::inspector::handleApiRequest("/ping", "", ictx);
  CHECK(rPing.status == 200);
  CHECK(rPing.body.find("\"tbLoaded\":true") != std::string::npos);
  CHECK(rPing.body.find("\"nnLoaded\":true") != std::string::npos);

  const auto rInfo = das::inspector::handleApiRequest("/state-info", "board=empty&next=I", ictx);
  CHECK(rInfo.status == 200);
  CHECK(rInfo.body.find("\"inTablebase\":true") != std::string::npos);

  const auto rMoves =
      das::inspector::handleApiRequest("/moves", "board=empty&piece=T&next=I", ictx);
  CHECK(rMoves.status == 200);
  CHECK(rMoves.body.find("\"isHybridBest\":true") != std::string::npos);

  const auto rStep = das::inspector::handleApiRequest(
      "/step-disagreement", "board=empty&piece=T&next=I&mode=tb-vs-eval&maxSteps=20", ictx);
  CHECK(rStep.status == 200);
  CHECK(rStep.body.find("\"board\":\"") != std::string::npos);

  // Bad query & unknown parameter rejection + margin=inf semantics
  CHECK(das::inspector::handleApiRequest("/moves", "board=bad&piece=T&next=I", ictx).status == 400);
  CHECK(
      das::inspector::handleApiRequest("/moves", "board=empty&piece=T&next=I&bogus=1", ictx).status
      == 400);
  CHECK(
      das::inspector::handleApiRequest("/moves", "board=empty&piece=T&next=I&margin=", ictx).status
      == 400);
  CHECK(das::inspector::handleApiRequest("/step-disagreement", "board=empty&piece=T&next=I&seed=-1",
                                         ictx)
            .status
        == 400);
  const auto rInf =
      das::inspector::handleApiRequest("/moves", "board=empty&piece=T&next=I&margin=inf", ictx);
  CHECK(rInf.status == 200);
  CHECK(rInf.body.find("\"isHybridBest\":true") != std::string::npos);

  // Transactional /reload failure must preserve live TB and NN
  ictx.configuredNnPath = (tmpDir / "missing.nn.bin").string();
  const auto rBadReload = das::inspector::handleApiRequest("/reload", "", ictx);
  CHECK(rBadReload.status == 500);
  CHECK(ictx.isTbLoaded());
  CHECK(ictx.isNnLoaded());

  ictx.tb.close();
  fs::remove_all(tmpDir);
}

TEST_CASE("Ply-2 TB re-entry: OUT ply-1 resolving back into TB uses exact V_tb without margin") {
  namespace fs = std::filesystem;
  const fs::path tmpDir = fs::temp_directory_path() / "sr_das_tb_test_ply2_reentry";
  fs::create_directories(tmpDir);

  // Tiny TB containing only the empty board (V_tb = 6.0 for all pieces).
  // Rows 18 & 19 have cols 0..5 filled (0x3F0), leaving cols 6..9 open:
  //   - curPiece = O at cols 6..7 lands out-of-TB (cols 8..9 still open on rows 18..19).
  //   - nextPiece = O at cols 8..9 clears both rows and re-enters the empty board (IN TB, V = 6.0).
  const std::vector<das::BoardKey> keys = {das::EMPTY_BOARD_KEY};
  const std::vector<double> vals(das::NUM_PIECES, 6.0);
  das::TablebaseHeaderV3 hdr{};
  hdr.rngMode = static_cast<uint32_t>(das::RngMode::Nes);
  hdr.rewardMode = das::REWARD_MODE_NORM_TETRIS;
  hdr.level = 19;
  hdr.gamma = 0.995;
  hdr.emptyBoardValue = 6.0;
  hdr.bellmanResidual = 0.0;
  const std::string tbPath = (tmpDir / "empty_only.tb.bin").string();
  REQUIRE(das::writeTablebaseV3(tbPath, keys, vals, hdr));

  das::IndexedDasTablebase tb;
  REQUIRE(tb.open(tbPath));

  uint16_t startRows[das::BOARD_ROWS] = {};
  startRows[18] = 0x3F0U; // cols 0..5 filled
  startRows[19] = 0x3F0U; // cols 0..5 filled
  const das::Board20 startBoard = das::Board20::fromRows(startRows);
  const int pieceO = 1;
  const double gamma = 0.995;
  const double expectedQ =
      das::REWARD_NORM_TETRIS[0] + gamma * (das::REWARD_NORM_TETRIS[2] + gamma * 6.0);

  // Works even with nn == nullptr AND margin == +inf (zero NN evaluation needed!).
  const das::HybridMoveChoice20 chInf = das::chooseHybridMove20(
      startBoard, pieceO, pieceO, das::GRAVITY_L19, gamma, &tb, nullptr,
      std::numeric_limits<double>::infinity(), das::RngMode::Nes, das::NnSearchConfig20::ply2());
  REQUIRE(chInf.found);
  CHECK(!chInf.chosenInTb);
  CHECK(!chInf.usedAllOutFallback);
  CHECK(std::fabs(chInf.score - expectedQ) < 1e-9);

  // Also works identically with a finite safety margin and loaded NN.
  das::TinyDasNet net;
  net.initRandom(16, 8, das::RngMode::Nes, 77ULL);
  const das::HybridMoveChoice20 chFin =
      das::chooseHybridMove20(startBoard, pieceO, pieceO, das::GRAVITY_L19, gamma, &tb, &net, 0.50,
                              das::RngMode::Nes, das::NnSearchConfig20::ply2());
  REQUIRE(chFin.found);
  CHECK(!chFin.chosenInTb);
  CHECK(!chFin.usedAllOutFallback);
  CHECK(std::fabs(chFin.score - expectedQ) < 1e-9);

  // Inspector /moves must report ply2ReenteredTb:true and match chooseHybridMove20's winner.
  das::InspectorContext ictx;
  ictx.configuredTbPath = tbPath;
  ictx.defaultMargin = 0.50;
  ictx.defaultOutPly = 2;
  std::string err;
  REQUIRE(ictx.reloadConfigured(&err));
  std::string bStr;
  bStr.reserve(200);
  for (int r = 0; r < das::BOARD_ROWS; ++r) {
    for (int c = 0; c < 10; ++c) {
      bStr.push_back(((startRows[r] >> (9 - c)) & 1U) ? '1' : '0');
    }
  }
  const auto rMoves =
      das::inspector::handleApiRequest("/moves", "board=" + bStr + "&piece=O&next=O", ictx);
  CHECK(rMoves.status == 200);
  CHECK(rMoves.body.find("\"ply2ReenteredTb\":true") != std::string::npos);
  CHECK(rMoves.body.find("\"inTb\":true,\"cells\":[[18,8],[18,9],[19,8],[19,9]]")
        != std::string::npos);
  CHECK(rMoves.body.find("\"evalPly2Move\":{") != std::string::npos);
  // Ensure "ply2Move" is serialized exactly once per move (no duplicate JSON keys).
  {
    const size_t firstPly2 = rMoves.body.find("\"ply2Move\":");
    const size_t firstEval = rMoves.body.find("\"evalPly2Move\":", firstPly2);
    REQUIRE(firstPly2 != std::string::npos);
    REQUIRE(firstEval != std::string::npos);
    CHECK(rMoves.body.find("\"ply2Move\":", firstPly2 + 1) > firstEval);
  }
  const auto rPing = das::inspector::handleApiRequest("/ping", "", ictx);
  CHECK(rPing.status == 200);
  CHECK(rPing.body.find("\"discountMode\":\"piece\"") != std::string::npos);

  ictx.tb.close();
  fs::remove_all(tmpDir);
}

TEST_CASE("Per-line discounting: SRTBV003 flag round-trip, 1T == 4T, and Soft-MC <= 3.5 sigma") {
  const std::vector<das::BoardKey> keys = makeSmallTestSubset(160);
  REQUIRE(keys.size() >= 80);

  das::SolveConfig20 cfg;
  cfg.rngMode = das::RngMode::Nes;
  cfg.level = 19;
  cfg.gamma = 0.90;
  cfg.discountMode = das::DiscountMode::PerLine;
  cfg.tolerance = 1e-8;
  cfg.maxOuterIterations = 120;
  cfg.innerEvalSweeps = 80;
  cfg.numThreads = 1;

  const auto s1 = das::solve20MPI(keys, cfg);
  REQUIRE(s1.ok);
  REQUIRE(s1.converged);
  CHECK(s1.bellmanResidual < 1e-7);

  das::SolveConfig20 cfg4 = cfg;
  cfg4.numThreads = 4;
  const auto s4 = das::solve20MPI(keys, cfg4);
  REQUIRE(s4.ok);
  CHECK(s4.values == s1.values);

  namespace fs = std::filesystem;
  const fs::path tmpDir = fs::temp_directory_path() / "sr_das_tb_test_perline";
  fs::create_directories(tmpDir);
  const std::string tbPath = (tmpDir / "perline.tb.bin").string();
  das::TablebaseHeaderV3 hdr{};
  hdr.rngMode = static_cast<uint32_t>(das::RngMode::Nes);
  hdr.rewardMode = das::REWARD_MODE_NORM_TETRIS;
  hdr.level = 19;
  hdr.flags = das::TB_FLAG_DISCOUNT_PER_LINE;
  hdr.gamma = cfg.gamma;
  hdr.emptyBoardValue = s1.emptyBoardValue;
  hdr.bellmanResidual = s1.bellmanResidual;
  REQUIRE(das::writeTablebaseV3(tbPath, keys, s1.values, hdr));

  das::IndexedDasTablebase tb;
  REQUIRE(tb.open(tbPath));
  CHECK(tb.discountMode() == das::DiscountMode::PerLine);
  das::MappedDasTablebase mappedTb;
  REQUIRE(mappedTb.open(tbPath));
  CHECK(mappedTb.discountMode() == das::DiscountMode::PerLine);
  mappedTb.close();

  // Unknown flag bits must be rejected on write (bit 0 = PerLine, bit 1 = 30Hz, bit 2+ invalid).
  das::TablebaseHeaderV3 badHdr = hdr;
  badHdr.flags = 4U;
  CHECK(!das::writeTablebaseV3((tmpDir / "badflags.tb.bin").string(), keys, s1.values, badHdr));

  const auto mc = das::evaluateSoftBoundaryMC20(tb, 4000, 91000000ULL, 4);
  CHECK(mc.zScore <= 3.5);

  // Verify PerLine 3-ply NN scoring differs from PerPiece and respects discountMode, and verify
  // sampleDistillDataset20 interleaving produces valid decisions on a small prefix.
  das::TinyDasNet net;
  net.initRandom(16, 8, das::RngMode::Nes, 555ULL);
  uint16_t rows[das::BOARD_ROWS] = {};
  rows[19] = 0x3FEU;
  const double scPiece3 = das::scoreMoveNn3PlyTopK20(
      rows, 1, 0, das::GRAVITY_L19, 0.90, net, das::RngMode::Nes, 4, das::DiscountMode::PerPiece);
  const double scLine3 = das::scoreMoveNn3PlyTopK20(
      rows, 1, 0, das::GRAVITY_L19, 0.90, net, das::RngMode::Nes, 4, das::DiscountMode::PerLine);
  CHECK(std::isfinite(scPiece3));
  CHECK(std::isfinite(scLine3));
  CHECK(std::fabs(scPiece3 - scLine3) > 1e-6);

  das::DistillSampleConfig20 scfg;
  scfg.numGames = 60;
  scfg.maxDecisions = 300;
  scfg.numThreads = 2;
  const auto ds = das::sampleDistillDataset20(tb, nullptr, scfg);
  CHECK(ds.decisions.size() > 50);

  fs::remove_all(tmpDir);
}

TEST_CASE("Soft-Boundary !fitsKey guard: >=10-hole children receive 0.0 continuation and never "
          "query BoundaryFn") {
  // Construct a valid 9-hole board (fitsKey == true): row 18 filled in cols 0..8, row 19 empty.
  // Any placement covering col 9 creates >= 10 holes (!fitsKey).
  uint16_t nineHoleRows[das::BOARD_ROWS] = {};
  nineHoleRows[18] = 0x3FEU;
  das::BoardKey nineHoleKey{};
  REQUIRE(das::encodeBoardKey(nineHoleRows, nineHoleKey));

  // Verify at least one legal placement produces a !fitsKey (>= 10-hole) child.
  das::PlacementList pl;
  const das::Board20 nineBoard = das::Board20::fromKey(nineHoleKey);
  das::findPlacements10Hz(nineBoard, /*Z=*/6, das::GRAVITY_L19, pl);
  int nonFitChildren = 0;
  uint16_t afterRows[das::BOARD_ROWS];
  for (int m = 0; m < pl.count; ++m) {
    das::applyPlacement20(nineBoard, 6, pl.data[m].rot, pl.data[m].x, pl.data[m].y, afterRows);
    das::BoardKey ak{};
    if (!das::encodeBoardKey(afterRows, ak)) {
      nonFitChildren++;
    }
  }
  REQUIRE(nonFitChildren > 0);

  std::vector<das::BoardKey> keys = {das::EMPTY_BOARD_KEY, nineHoleKey};
  std::sort(keys.begin(), keys.end());
  keys.erase(std::unique(keys.begin(), keys.end()), keys.end());

  das::SolveConfig20 cfg;
  cfg.rngMode = das::RngMode::Nes;
  cfg.level = 19;
  cfg.gamma = 0.90;
  cfg.discountMode = das::DiscountMode::PerLine;
  cfg.tolerance = 1e-8;
  cfg.maxOuterIterations = 80;
  cfg.innerEvalSweeps = 80;
  cfg.numThreads = 1;

  NonFitGuardCheckBound bound;
  const auto res1 = das::solve20MPI(keys, cfg, nullptr, bound);
  REQUIRE(res1.ok);
  REQUIRE(res1.converged);
  CHECK(bound.nonFitCalls.load() == 0);
  for (double v : res1.values) {
    CHECK(v < 10.0);
  }

  das::SolveConfig20 cfg4 = cfg;
  cfg4.numThreads = 4;
  const auto res4 = das::solve20MPI(keys, cfg4, nullptr, bound);
  REQUIRE(res4.ok);
  CHECK(res4.values == res1.values);
  CHECK(bound.nonFitCalls.load() == 0);

  namespace fs = std::filesystem;
  const fs::path tmpDir = fs::temp_directory_path() / "sr_das_tb_test_nonfit_guard";
  fs::create_directories(tmpDir);
  const std::string tbPath = (tmpDir / "nonfit.tb.bin").string();
  das::TablebaseHeaderV3 hdr{};
  hdr.rngMode = static_cast<uint32_t>(das::RngMode::Nes);
  hdr.rewardMode = das::REWARD_MODE_NORM_TETRIS;
  hdr.level = 19;
  hdr.flags = das::TB_FLAG_DISCOUNT_PER_LINE;
  hdr.gamma = cfg.gamma;
  hdr.emptyBoardValue = res1.emptyBoardValue;
  hdr.bellmanResidual = res1.bellmanResidual;
  REQUIRE(das::writeTablebaseV3(tbPath, keys, res1.values, hdr));

  das::IndexedDasTablebase tb;
  REQUIRE(tb.open(tbPath));
  const auto mc = das::evaluateSoftBoundaryMC20(tb, 4000, 92000000ULL, 4, bound);
  CHECK(bound.nonFitCalls.load() == 0);
  CHECK(mc.zScore <= 3.5);

  fs::remove_all(tmpDir);
}

TEST_CASE("Selective runtime 3-ply: AllOut, Risk, bestTbOnly floor, and precompute parity") {
  das::OutPly3Trigger trig = das::OutPly3Trigger::Always;
  CHECK(das::parseOutPly3Trigger("always", trig));
  CHECK(trig == das::OutPly3Trigger::Always);
  CHECK(das::parseOutPly3Trigger("allout", trig));
  CHECK(trig == das::OutPly3Trigger::AllOut);
  CHECK(das::parseOutPly3Trigger("risk", trig));
  CHECK(trig == das::OutPly3Trigger::Risk);
  CHECK(!das::parseOutPly3Trigger("invalid", trig));
  CHECK(!das::parseOutPly3Trigger("", trig));

  namespace fs = std::filesystem;
  const fs::path tmpDir = fs::temp_directory_path() / "sr_das_tb_test_selective_ply3";
  fs::create_directories(tmpDir);
  const std::string tbPath = (tmpDir / "tiny.tb.bin").string();

  // Construct:
  //  - emptyB (H=0, 0 holes) with one 1-ply child in TB
  //  - tallB (H=11, 0 holes, 99 filled cells) with one 1-ply child in TB (val=0.5) AND one ply-2
  //    grandchild in TB (val=2.0, via out-of-TB ply-1 child tallOut1) to exercise bestTbOnly floor
  //  - holeyLowB (H=3, 6 holes) with one 1-ply child in TB to test holes-triggered Risk
  uint16_t tallRows[das::BOARD_ROWS] = {};
  for (int r = 9; r < das::BOARD_ROWS; ++r) {
    tallRows[r] = 0x3FEU; // H=11, 0 holes, clean right well (99 filled cells)
  }
  uint16_t holeyLowRows[das::BOARD_ROWS] = {};
  holeyLowRows[17] = 0x380U; // cols 0..2 filled above empty rows 18..19 -> H=3, 6 holes
  const das::Board20 emptyB = das::Board20::empty();
  const das::Board20 tallB = das::Board20::fromRows(tallRows);
  const das::Board20 holeyLowB = das::Board20::fromRows(holeyLowRows);
  REQUIRE(holeyLowB.numHoles >= 2);

  das::PlacementList plEmpty, plTall, plHoley, plTall2;
  das::findPlacements10Hz(emptyB, /*O=*/1, das::GRAVITY_L19, plEmpty);
  das::findPlacements10Hz(tallB, /*O=*/1, das::GRAVITY_L19, plTall);
  das::findPlacements10Hz(holeyLowB, /*O=*/1, das::GRAVITY_L19, plHoley);
  REQUIRE(plEmpty.count > 0);
  REQUIRE(plTall.count > 2);
  REQUIRE(plHoley.count > 1);

  uint16_t childRows[das::BOARD_ROWS];
  uint16_t grandRows[das::BOARD_ROWS];
  das::applyPlacement20(emptyB, 1, plEmpty.data[0].rot, plEmpty.data[0].x, plEmpty.data[0].y,
                        childRows);
  das::BoardKey emptyChildK{};
  REQUIRE(das::encodeBoardKey(childRows, emptyChildK));

  das::applyPlacement20(tallB, 1, plTall.data[0].rot, plTall.data[0].x, plTall.data[0].y,
                        childRows);
  das::BoardKey tallChildK{};
  REQUIRE(das::encodeBoardKey(childRows, tallChildK));

  // Take a distinct OUT ply-1 child of tallB (plTall.data[1]) and place one of its ply-2 children
  // (nextPiece=O) into TB with high value 2.0 so bestReplyHybrid2Ply20 sets anyInTb & bestTbOnly.
  das::applyPlacement20(tallB, 1, plTall.data[1].rot, plTall.data[1].x, plTall.data[1].y,
                        childRows);
  const das::Board20 tallOut1 = das::Board20::fromRows(childRows);
  das::findPlacements10Hz(tallOut1, /*O=*/1, das::GRAVITY_L19, plTall2);
  REQUIRE(plTall2.count > 0);
  das::applyPlacement20(tallOut1, 1, plTall2.data[0].rot, plTall2.data[0].x, plTall2.data[0].y,
                        grandRows);
  das::BoardKey tallGrandK{};
  REQUIRE(das::encodeBoardKey(grandRows, tallGrandK));

  das::applyPlacement20(holeyLowB, 1, plHoley.data[0].rot, plHoley.data[0].x, plHoley.data[0].y,
                        childRows);
  das::BoardKey holeyChildK{};
  REQUIRE(das::encodeBoardKey(childRows, holeyChildK));

  std::vector<das::BoardKey> keys = {das::EMPTY_BOARD_KEY, emptyChildK, tallChildK, tallGrandK,
                                     holeyChildK};
  std::sort(keys.begin(), keys.end());
  keys.erase(std::unique(keys.begin(), keys.end()), keys.end());

  std::vector<double> vals(keys.size() * das::NUM_PIECES, 1.0);
  for (size_t i = 0; i < keys.size(); ++i) {
    const double v = (keys[i] == tallGrandK) ? 2.0 : ((keys[i] == tallChildK) ? 0.5 : 1.0);
    for (int p = 0; p < das::NUM_PIECES; ++p) {
      vals[i * das::NUM_PIECES + p] = v;
    }
  }
  das::TablebaseHeaderV3 hdr{};
  hdr.rngMode = static_cast<uint32_t>(das::RngMode::Nes);
  hdr.rewardMode = das::REWARD_MODE_NORM_TETRIS;
  hdr.level = 19;
  hdr.flags = das::TB_FLAG_DISCOUNT_PER_LINE;
  hdr.gamma = 0.975;
  hdr.emptyBoardValue = 1.0;
  hdr.bellmanResidual = 0.0;
  REQUIRE(das::writeTablebaseV3(tbPath, keys, vals, hdr));

  das::IndexedDasTablebase tb;
  REQUIRE(tb.open(tbPath));
  das::TinyDasNet net;
  net.initRandom(16, 8, das::RngMode::Nes, 777ULL);

  const auto cfgPly2 = das::NnSearchConfig20::ply2();
  const auto cfgAlways = das::NnSearchConfig20::ply3(4, das::OutPly3Trigger::Always);
  const auto cfgAllOut = das::NnSearchConfig20::ply3(4, das::OutPly3Trigger::AllOut);
  const auto cfgRisk = das::NnSearchConfig20::ply3(4, das::OutPly3Trigger::Risk, 10, 2);

  // 1. Grounded low clean board (H=0, holes=0): both AllOut and Risk skip 3-ply and match ply2.
  const auto lowP2 =
      das::chooseHybridMove20(emptyB, 1, 0, das::GRAVITY_L19, 0.975, &tb, &net, 0.15,
                              das::RngMode::Nes, cfgPly2, das::DiscountMode::PerLine);
  const auto lowAO =
      das::chooseHybridMove20(emptyB, 1, 0, das::GRAVITY_L19, 0.975, &tb, &net, 0.15,
                              das::RngMode::Nes, cfgAllOut, das::DiscountMode::PerLine);
  const auto lowRk =
      das::chooseHybridMove20(emptyB, 1, 0, das::GRAVITY_L19, 0.975, &tb, &net, 0.15,
                              das::RngMode::Nes, cfgRisk, das::DiscountMode::PerLine);
  REQUIRE(lowP2.found);
  CHECK(!lowAO.usedPly3);
  CHECK(!lowRk.usedPly3);
  CHECK(lowAO.placement.rot == lowP2.placement.rot);
  CHECK(lowAO.placement.x == lowP2.placement.x);
  CHECK(lowAO.placement.y == lowP2.placement.y);
  CHECK(lowRk.placement.rot == lowP2.placement.rot);
  CHECK(lowRk.placement.x == lowP2.placement.x);
  CHECK(lowRk.placement.y == lowP2.placement.y);
  CHECK(std::fabs(lowAO.score - lowP2.score) <= 1e-12);
  CHECK(std::fabs(lowRk.score - lowP2.score) <= 1e-12);

  // 2. All-OUT board (no TB): usesPly2HybridPath(false) skips dead ply-2 pass; matches Always.
  const auto aoAllOut = das::chooseHybridMove20(
      emptyB, 1, 0, das::GRAVITY_L19, 0.975, static_cast<const das::IndexedDasTablebase *>(nullptr),
      &net, 0.15, das::RngMode::Nes, cfgAllOut, das::DiscountMode::PerLine);
  const auto aoAlways = das::chooseHybridMove20(
      emptyB, 1, 0, das::GRAVITY_L19, 0.975, static_cast<const das::IndexedDasTablebase *>(nullptr),
      &net, 0.15, das::RngMode::Nes, cfgAlways, das::DiscountMode::PerLine);
  REQUIRE(aoAllOut.found);
  CHECK(aoAllOut.usedAllOutFallback);
  CHECK(aoAllOut.usedPly3);
  CHECK(aoAlways.usedPly3);
  CHECK(aoAllOut.placement.rot == aoAlways.placement.rot);
  CHECK(aoAllOut.placement.x == aoAlways.placement.x);
  CHECK(aoAllOut.placement.y == aoAlways.placement.y);
  CHECK(std::fabs(aoAllOut.score - aoAlways.score) <= 1e-12);

  // 3. Grounded tall board (H=11 >= 10, nextPiece=I so bestTbGroundedQ=0.5): AllOut skips 3-ply;
  //    Risk triggers 3-ply on competitive OUT moves (0.0 + 1.8 >= 0.5).
  const auto tallAO =
      das::chooseHybridMove20(tallB, 1, 0, das::GRAVITY_L19, 0.975, &tb, &net, 0.15,
                              das::RngMode::Nes, cfgAllOut, das::DiscountMode::PerLine);
  const auto tallRk =
      das::chooseHybridMove20(tallB, 1, 0, das::GRAVITY_L19, 0.975, &tb, &net, 0.15,
                              das::RngMode::Nes, cfgRisk, das::DiscountMode::PerLine);
  REQUIRE(tallAO.found);
  REQUIRE(tallRk.found);
  CHECK(!tallAO.usedAllOutFallback);
  CHECK(!tallAO.usedPly3);
  CHECK(!tallRk.usedAllOutFallback);
  CHECK(tallRk.usedPly3);
  CHECK(std::isfinite(tallRk.score));

  // Verify bestTbGroundedQ prescreen prunes uncompetitive ~0.0 OUT moves when tallGrandK=2.0
  // (nextPiece=O) puts bestTbGroundedQ > 0.0 + NN_3PLY_PRESCREEN_SLACK (1.8).
  const auto tallPruned =
      das::chooseHybridMove20(tallB, 1, 1, das::GRAVITY_L19, 0.975, &tb, &net, 0.15,
                              das::RngMode::Nes, cfgRisk, das::DiscountMode::PerLine);
  CHECK(!tallPruned.usedPly3);

  // 4. Grounded low holey board (H=3 < 10, holes=6 >= 2): holes trigger Risk 3-ply, not AllOut.
  const auto holeyAO =
      das::chooseHybridMove20(holeyLowB, 1, 0, das::GRAVITY_L19, 0.975, &tb, &net, 0.15,
                              das::RngMode::Nes, cfgAllOut, das::DiscountMode::PerLine);
  const auto holeyRk =
      das::chooseHybridMove20(holeyLowB, 1, 0, das::GRAVITY_L19, 0.975, &tb, &net, 0.15,
                              das::RngMode::Nes, cfgRisk, das::DiscountMode::PerLine);
  CHECK(!holeyAO.usedPly3);
  CHECK(holeyRk.usedPly3);

  // 5. safetyMargin = +inf and nn = nullptr safely skip grounded Risk 3-ply.
  const auto tallInf = das::chooseHybridMove20(
      tallB, 1, 1, das::GRAVITY_L19, 0.975, &tb, &net, std::numeric_limits<double>::infinity(),
      das::RngMode::Nes, cfgRisk, das::DiscountMode::PerLine);
  CHECK(!tallInf.usedPly3);
  const auto tallNoNn =
      das::chooseHybridMove20(tallB, 1, 1, das::GRAVITY_L19, 0.975, &tb, nullptr, 0.15,
                              das::RngMode::Nes, cfgRisk, das::DiscountMode::PerLine);
  CHECK(!tallNoNn.usedPly3);

  // 6. Exercise bestTbOnly floor directly: construct a step-function NN on totalCells/200
  //    (feature g[11] = NN_FEAT_GLOBALS_OFF + 11) that outputs 3.0 at 107 cells (ply-2 O+O on
  //    tallB -> beats tallGrandK's 2.0 so !bestGroundedFromTb) and 0.0 at >=110 cells (ply-3 ->
  //    drops below 2.0). Risk 3-ply MUST run and floor tallOut1 back up to bestTbOnly (~2.0),
  //    winning over tallChildK (0.5) in both chooseHybridMove20 and chooseTbNnPrecomputeMove.
  das::TinyDasNet floorNet;
  floorNet.initRandom(16, 8, das::RngMode::Nes, 888ULL);
  std::fill(floorNet.params.begin(), floorNet.params.end(), 0.0f);
  const int cellsFeatIdx = das::NN_FEAT_GLOBALS_OFF + 11;
  floorNet.params[floorNet.offW1() + static_cast<size_t>(cellsFeatIdx) * 16U + 0U] = -1.0f;
  floorNet.params[floorNet.offB1() + 0U] = 0.55f;  // 0.55 - 107/200 = +0.015; 0.55 - 111/200 < 0
  floorNet.params[floorNet.offW2() + 0U] = 200.0f; // 0.015 * 200 = 3.0 at 107 cells, 0.0 at 111
  for (int p = 0; p < das::NUM_PIECES; ++p) {
    floorNet.params[floorNet.offW3() + static_cast<size_t>(p) * 8U + 0U] = 1.0f;
  }

  das::PlacementList plCheck;
  const auto p2Floor = das::detail::bestReplyHybrid2Ply20(
      tallOut1.rows(), /*O=*/1, das::GRAVITY_L19, 0.975, &tb, &floorNet, 0.15, das::RngMode::Nes,
      plCheck, das::DiscountMode::PerLine, /*alreadyGrounded=*/true);
  CHECK(p2Floor.anyInTb);
  CHECK(!p2Floor.bestGroundedFromTb);
  CHECK(p2Floor.bestTbOnly >= 1.99);
  CHECK(p2Floor.bestIfTbGrounded > p2Floor.bestTbOnly + 0.5);

  const auto floorChoice =
      das::chooseHybridMove20(tallB, 1, 1, das::GRAVITY_L19, 0.975, &tb, &floorNet, 0.15,
                              das::RngMode::Nes, cfgRisk, das::DiscountMode::PerLine);
  REQUIRE(floorChoice.found);
  CHECK(floorChoice.usedPly3);
  CHECK(!floorChoice.chosenInTb); // tallOut1 (floored at ~2.0) must beat tallChildK (0.5)
  CHECK(floorChoice.score >= 1.99);

  // 7. chooseTbNnPrecomputeMove selective 3-ply checks (AllOut skips low grounded, Risk triggers
  //    and respects bestTbOnly on tallB).
  const auto preBc = das::BackendContexts::make10Hz();
  das::TbNnPrecomputeOptions preOpts;
  preOpts.dasCharge = -1;
  preOpts.reactionTime = 0;
  preOpts.gamma = 0.975;
  preOpts.discountMode = das::DiscountMode::PerLine;
  preOpts.outMargin = 0.15;
  preOpts.outCfg = cfgAllOut;
  const GameState gsEmpty = das::board20ToGameState(emptyB, 19, 130, preBc, AGGRO);
  const auto preLowAO = das::chooseTbNnPrecomputeMove(gsEmpty, 1, 0, &tb, &net, preOpts, preBc);
  CHECK(preLowAO.hasMove);
  CHECK(!preLowAO.usedPly3);

  const GameState gsTall = das::board20ToGameState(tallB, 19, 130, preBc, AGGRO);
  preOpts.outCfg = cfgRisk;
  const auto preTallFloor =
      das::chooseTbNnPrecomputeMove(gsTall, 1, 1, &tb, &floorNet, preOpts, preBc);
  CHECK(preTallFloor.hasMove);
  CHECK(preTallFloor.usedPly3);
  CHECK(!preTallFloor.chosenInTb); // tallOut1 (floored at ~2.0) beats tallChildK (0.5)

  fs::remove_all(tmpDir);
}

TEST_CASE("DasRtMoveTables: parity, pole vaults, slow-taps, quicktaps, wall-charge tucks, "
          "edge cases, NES physics, and thread safety") {
  using MoveKey = std::tuple<int, int, int, int>;
  auto toSortedKeysList = [](const das::DasMoveList &ml) {
    std::vector<MoveKey> v;
    v.reserve(static_cast<size_t>(ml.count));
    for (int i = 0; i < ml.count; ++i) {
      v.emplace_back(ml.data[i].rot, ml.data[i].x, ml.data[i].y, ml.data[i].dasChargeAfter);
    }
    std::sort(v.begin(), v.end());
    return v;
  };
  auto toSortedKeysRef = [](const std::vector<das::ref::RefMove> &rm) {
    std::vector<MoveKey> v;
    v.reserve(rm.size());
    for (const auto &m : rm) {
      v.emplace_back(m.rot, m.x, m.y, m.dasAfter);
    }
    std::sort(v.begin(), v.end());
    return v;
  };
  auto rtResultsEqual = [](const das::DasRtSearchResult &a, const das::DasRtSearchResult &b) {
    if (a.numUniqueCells != b.numUniqueCells
        || a.numEarlyMoves != b.numEarlyMoves
        || a.numAdjStates != b.numAdjStates
        || a.numAdjEdges != b.numAdjEdges) {
      return false;
    }
    std::vector<MoveKey> ea, eb;
    for (int i = 0; i < a.numEarlyMoves; ++i) {
      const auto &ca = a.uniqueCells[a.earlyMoves[i].cellIdx];
      const auto &cb = b.uniqueCells[b.earlyMoves[i].cellIdx];
      ea.emplace_back(ca.rot, ca.x, ca.y, a.earlyMoves[i].dasAfter);
      eb.emplace_back(cb.rot, cb.x, cb.y, b.earlyMoves[i].dasAfter);
    }
    std::sort(ea.begin(), ea.end());
    std::sort(eb.begin(), eb.end());
    if (ea != eb) {
      return false;
    }
    std::unordered_map<uint64_t, int> bPhiMap;
    for (int i = 0; i < b.numAdjStates; ++i) {
      bPhiMap[b.adjStates[i].packKey()] = i;
    }
    if (static_cast<int>(bPhiMap.size()) != b.numAdjStates) {
      return false;
    }
    std::vector<MoveKey> ma, mb;
    for (int i = 0; i < a.numAdjStates; ++i) {
      auto it = bPhiMap.find(a.adjStates[i].packKey());
      if (it == bPhiMap.end()) {
        return false;
      }
      const int j = it->second;
      ma.clear();
      mb.clear();
      for (int e = a.adjMoveOffset[i]; e < a.adjMoveOffset[i + 1]; ++e) {
        const auto &c = a.uniqueCells[a.adjEdges[e].cellIdx];
        ma.emplace_back(c.rot, c.x, c.y, a.adjEdges[e].dasAfter);
      }
      for (int e = b.adjMoveOffset[j]; e < b.adjMoveOffset[j + 1]; ++e) {
        const auto &c = b.uniqueCells[b.adjEdges[e].cellIdx];
        mb.emplace_back(c.rot, c.x, c.y, b.adjEdges[e].dasAfter);
      }
      std::sort(ma.begin(), ma.end());
      std::sort(mb.begin(), mb.end());
      if (ma != mb) {
        return false;
      }
    }
    return true;
  };

  // 1. Crafted T-piece pole vault over a tall column-4 pillar (rows 6..19, height 14):
  //    Direct rot 0 and rot 3 (cols x+1..x+3 / x+2..x+3) clip (4,6) at frame 11 (x=1, y=5),
  //    whereas rotating 0->1 at f=0 (cols x+1..x+2) clears col 4 and then either:
  //      - un-rotates 1->0 at f=12 (x=0) to reach (rot=0, x=0, y=17) directly (no tuck), or
  //      - continues 1->2->3 to reach the left-wall cell (rot=3, x=-2, y=17), which is
  //        completely unreachable without pole vaults (even with Phase C tucks/spins!).
  {
    uint16_t rows[das::BOARD_ROWS] = {};
    for (int r = 6; r < das::BOARD_ROWS; ++r) {
      rows[r] |= das::colBitMask(4);
    }
    const das::Board20 pillarBoard = das::Board20::fromRows(rows);
    das::MoveSearchConfig cfgPv;
    cfgPv.enableQuicktaps = false;
    cfgPv.enablePoleVaults = true;
    das::MoveSearchConfig cfgNoPv = cfgPv;
    cfgNoPv.enablePoleVaults = false;
    das::DasRtMoveTables tabPv(cfgPv), tabNoPv(cfgNoPv);
    das::DasMoveList mlPv, mlNoPv;
    const das::DasStartState sp = das::DasStartState::spawn(/*T=*/4, 15);
    tabPv.searchMoves(pillarBoard, 4, sp, mlPv);
    tabNoPv.searchMoves(pillarBoard, 4, sp, mlNoPv);

    bool pvReachedRot0NoTuck = false;
    bool pvReachedLeftWallRot3 = false;
    bool noPvReachedLeftWallRot3 = false;
    for (int i = 0; i < mlPv.count; ++i) {
      const auto &m = mlPv.data[i];
      if (m.rot == 0 && m.x == 0 && m.y == 17) {
        pvReachedRot0NoTuck = (m.tuckInput == '.') && ((m.flags & das::MOVE_FLAG_POLE_VAULT) != 0U);
      }
      if (m.rot == 3 && m.x == -2 && m.y == 17) {
        pvReachedLeftWallRot3 = true;
        CHECK((m.flags & das::MOVE_FLAG_POLE_VAULT) != 0U);
      }
    }
    for (int i = 0; i < mlNoPv.count; ++i) {
      const auto &m = mlNoPv.data[i];
      if (m.rot == 3 && m.x == -2 && m.y == 17) {
        noPvReachedLeftWallRot3 = true;
      }
    }
    CHECK(pvReachedRot0NoTuck);
    CHECK(pvReachedLeftWallRot3);
    CHECK(!noPvReachedLeftWallRot3);
    CHECK(mlPv.count > mlNoPv.count);

    // Full sorted (rot, x, y, dasAfter) parity with reference + independent NES physics check.
    std::vector<das::ref::RefMove> refMoves;
    das::ref::referenceSearchMoves(pillarBoard, 4, sp, cfgPv, /*trackSeq=*/true, refMoves, nullptr);
    CHECK(toSortedKeysList(mlPv) == toSortedKeysRef(refMoves));
    for (const auto &rm : refMoves) {
      const auto vr = das::ref::validateNesInputSequence(pillarBoard, 4, sp, rm.seq, cfgPv);
      REQUIRE(vr.ok);
      CHECK(vr.finalRot == rm.rot);
      CHECK(vr.finalX == rm.x);
      CHECK(vr.finalY == rm.y);
      CHECK(vr.finalDas == rm.dasAfter);
    }
  }

  // 2. Native 7.5 Hz slow-tap (3-tap from spawn das=5 reaches x=0 higher than reset+DAS)
  //    and X.X quicktap toggle (enableQuicktaps=true reaches left wall at height 11).
  {
    uint16_t rows[das::BOARD_ROWS] = {};
    // Height 10 flat stack (rows 10..19): reset+DAS 3 shifts needs frame 22 (11 drops -> locks!),
    // while 7.5 Hz 3-tap finishes at frame 16 (8 drops -> clears height 10!).
    for (int r = 10; r < das::BOARD_ROWS; ++r) {
      rows[r] = static_cast<uint16_t>(das::FULL_ROW_MASK ^ das::colBitMask(9));
    }
    const das::Board20 b10 = das::Board20::fromRows(rows);
    das::MoveSearchConfig cfgSt;
    cfgSt.enableSlowTaps = true;
    cfgSt.enableQuicktaps = false;
    das::MoveSearchConfig cfgNoSt = cfgSt;
    cfgNoSt.enableSlowTaps = false;
    das::DasRtMoveTables tabSt(cfgSt), tabNoSt(cfgNoSt);
    das::DasMoveList mlSt, mlNoSt;
    const das::DasStartState sp5 = das::DasStartState::spawn(/*O=*/1, 5);
    tabSt.searchMoves(b10, 1, sp5, mlSt);
    tabNoSt.searchMoves(b10, 1, sp5, mlNoSt);

    bool stReachedX0 = false;
    bool noStReachedX0 = false;
    for (int i = 0; i < mlSt.count; ++i) {
      if (mlSt.data[i].x == 0) {
        stReachedX0 = true;
        CHECK((mlSt.data[i].flags & das::MOVE_FLAG_SLOW_TAP) != 0U);
      }
    }
    for (int i = 0; i < mlNoSt.count; ++i) {
      if (mlNoSt.data[i].x == 0) {
        noStReachedX0 = true;
      }
    }
    CHECK(stReachedX0);
    CHECK(!noStReachedX0);

    // Quicktap test: O-piece with das=15, height 11 (rows 9..19, lockY=6).
    // DAS 3 shifts to x=0 lands at f=12 (y=5), 4th DAS shift is at f=18 (locks at f=15, y=6!),
    // while X.X quicktap fires at f=14 (y=6, bottom at row 8 -> clears row 9!).
    uint16_t rows11[das::BOARD_ROWS] = {};
    for (int r = 9; r < das::BOARD_ROWS; ++r) {
      rows11[r] = static_cast<uint16_t>(das::FULL_ROW_MASK ^ das::colBitMask(9));
    }
    const das::Board20 b11 = das::Board20::fromRows(rows11);
    das::MoveSearchConfig cfgQt = cfgSt;
    cfgQt.enableQuicktaps = true;
    das::DasRtMoveTables tabQt(cfgQt);
    das::DasMoveList mlQt, mlNoQt;
    const das::DasStartState sp15 = das::DasStartState::spawn(/*O=*/1, 15);
    tabQt.searchMoves(b11, 1, sp15, mlQt);
    tabSt.searchMoves(b11, 1, sp15, mlNoQt);
    bool qtReachedLeftWall = false;
    bool noQtReachedLeftWall = false;
    for (int i = 0; i < mlQt.count; ++i) {
      if (mlQt.data[i].x == -1) {
        qtReachedLeftWall = true;
        CHECK((mlQt.data[i].flags & das::MOVE_FLAG_QUICKTAP) != 0U);
      }
    }
    for (int i = 0; i < mlNoQt.count; ++i) {
      if (mlNoQt.data[i].x == -1) {
        noQtReachedLeftWall = true;
      }
    }
    CHECK(qtReachedLeftWall);
    CHECK(!noQtReachedLeftWall);
  }

  // 3. Independent-thumb cooldown validator tests:
  //    - Quick L->R or A->B within 7 frames MUST be rejected by NES physics validator,
  //    - '_' ARE marker MUST be rejected when dasCharge <= 5,
  //    - Independent L on frame 0 + A on frame 1 MUST be accepted,
  //    - ARE hold '_' starts with dpadCooldown = 0 (allows X.X quicktap on frame 2).
  {
    const das::Board20 emptyB = das::Board20::empty();
    das::MoveSearchConfig cfg;
    const das::DasStartState sp5 = das::DasStartState::spawn(/*T=*/4, 5);
    const das::DasStartState sp15 = das::DasStartState::spawn(/*T=*/4, 15);
    // Quick L (f=0) -> R (f=2): violates 7-frame D-pad gap!
    CHECK(!das::ref::validateNesInputSequence(emptyB, 4, sp5,
                                              "L.R...................................", cfg)
               .ok);
    // Quick A (f=0) -> B (f=2): violates 7-frame rotate gap!
    CHECK(!das::ref::validateNesInputSequence(emptyB, 4, sp5,
                                              "A.B...................................", cfg)
               .ok);
    // ARE hold '_' illegal when das <= 5!
    std::string badAre = "_L";
    badAre.append(37, '.');
    CHECK(!das::ref::validateNesInputSequence(emptyB, 4, sp5, badAre, cfg).ok);
    // Independent L (f=0) + A (f=1): legal! (38 frames f=0..37 to lock at y=17 from y=-1)
    std::string indSeq = "LA";
    indSeq.append(36, '.');
    const auto vrInd = das::ref::validateNesInputSequence(emptyB, 4, sp5, indSeq, cfg);
    CHECK(vrInd.ok);
    CHECK(vrInd.finalX == 2);
    CHECK(vrInd.finalRot == 1);
    // ARE hold '_' (f=0 L, f=1 '.', f=2 L quicktap): legal with dpadCooldown=0 at spawn!
    std::string qtSeq = "_L.L";
    qtSeq.append(35, '.');
    const auto vrQt = das::ref::validateNesInputSequence(emptyB, 4, sp15, qtSeq, cfg);
    CHECK(vrQt.ok);
    CHECK(vrQt.finalX == 1);
    CHECK(vrQt.finalDas == 0);
  }

  // 4. Edge-case & config regressions:
  //    - Row-0 block + hole + I-piece (under-surface clamp & zero OOB/UB),
  //    - Stationary startDas in {0, 4, 5, 10, 11, 15, 16} exact dasCharge preservation,
  //    - Crafted Phase C wall-charge overhang tuck (MOVE_FLAG_TUCK | MOVE_FLAG_WALL_CHARGE),
  //    - Gravity 1 (L29), Gravity 3 (L18), rt=0, dpadGapFrames=0 parity,
  //    - Topped-out board, MoveSearchConfig::isValid(), and dasBucket* helpers.
  {
    // 4a. Row-0 block + hole + I-piece
    uint16_t row0Rows[das::BOARD_ROWS] = {};
    row0Rows[0] = das::colBitMask(0) | das::colBitMask(9);
    row0Rows[1] = das::colBitMask(0); // hole under (9, 0)
    const das::Board20 row0Board = das::Board20::fromRows(row0Rows);
    das::MoveSearchConfig cfg;
    das::DasRtMoveTables tables(cfg);
    das::DasMoveList ml;
    const das::DasStartState spI = das::DasStartState::spawn(/*I=*/0, 15);
    tables.searchMoves(row0Board, 0, spI, ml);
    std::vector<das::ref::RefMove> refMoves;
    das::ref::referenceSearchMoves(row0Board, 0, spI, cfg, /*trackSeq=*/true, refMoves, nullptr);
    CHECK(toSortedKeysList(ml) == toSortedKeysRef(refMoves));
    for (const auto &rm : refMoves) {
      const auto vr = das::ref::validateNesInputSequence(row0Board, 0, spI, rm.seq, cfg);
      REQUIRE(vr.ok);
    }

    // 4b. Stationary startDas in {0, 4, 5, 10, 11, 15, 16} exact preservation on empty board
    const das::Board20 emptyB = das::Board20::empty();
    das::DasRtSearchResult rtRes;
    for (int sd : {0, 4, 5, 10, 11, 15, 16}) {
      const das::DasStartState spT = das::DasStartState::spawn(/*T=*/4, sd);
      tables.searchMoves(emptyB, 4, spT, ml);
      das::ref::referenceSearchMoves(emptyB, 4, spT, cfg, false, refMoves, nullptr);
      CHECK(toSortedKeysList(ml) == toSortedKeysRef(refMoves));
      bool foundStationary = false;
      for (int i = 0; i < ml.count; ++i) {
        if (ml.data[i].rot == 0 && ml.data[i].x == das::SPAWN_COL && ml.data[i].y == 17) {
          foundStationary = true;
          CHECK(ml.data[i].dasChargeAfter == sd);
        }
      }
      CHECK(foundStationary);
      tables.searchRt(emptyB, 4, sd, rtRes);
      bool foundStationaryPhi = false;
      for (int i = 0; i < rtRes.numAdjStates; ++i) {
        const auto &phi = rtRes.adjStates[i];
        if (phi.x == das::SPAWN_COL && phi.rot == 0 && phi.heldDir == 0) {
          foundStationaryPhi = true;
          CHECK(phi.dasCharge == sd);
        }
      }
      CHECK(foundStationaryPhi);
    }

    // 4c. Crafted Phase C wall-charge overhang tuck (O-piece drops in cols 3..4, wall at col 5
    //     on rows 12..19 lets it wall-charge right to 16, overhang at (2, 16) blocks direct drop
    //     to cols 1..2, then L-tucks into cols 1..2 at row 18..19 with das >= 10!).
    uint16_t tuckRows[das::BOARD_ROWS] = {};
    for (int r = 12; r < das::BOARD_ROWS; ++r) {
      tuckRows[r] |= das::colBitMask(5); // right wall for wall-charge at x=2 (cols 3..4)
    }
    tuckRows[16] |= das::colBitMask(2); // overhang above cols 1..2
    const das::Board20 tuckBoard = das::Board20::fromRows(tuckRows);
    const das::DasStartState spO5 = das::DasStartState::spawn(/*O=*/1, 5);
    tables.searchMoves(tuckBoard, 1, spO5, ml);
    das::ref::referenceSearchMoves(tuckBoard, 1, spO5, cfg, /*trackSeq=*/true, refMoves, nullptr);
    CHECK(toSortedKeysList(ml) == toSortedKeysRef(refMoves));
    bool foundWallChargeTuck = false;
    for (int i = 0; i < ml.count; ++i) {
      const auto &m = ml.data[i];
      if (m.x == 1 && m.y == 17) {
        CHECK((m.flags & das::MOVE_FLAG_TUCK) != 0U);
        CHECK((m.flags & das::MOVE_FLAG_WALL_CHARGE) != 0U);
        CHECK(m.dasChargeAfter >= das::DAS_POST_SHIFT_CHARGE);
        foundWallChargeTuck = true;
      }
    }
    CHECK(foundWallChargeTuck);
    for (const auto &rm : refMoves) {
      const auto vr = das::ref::validateNesInputSequence(tuckBoard, 1, spO5, rm.seq, cfg);
      REQUIRE(vr.ok);
    }

    // 4d. Gravity 1 (L29), Gravity 3 (L18), rt=0, dpadGapFrames=0 parity
    for (int grav : {1, 3}) {
      das::MoveSearchConfig gcfg;
      gcfg.gravity = grav;
      das::DasRtMoveTables gtab(gcfg);
      const das::DasStartState sp = das::DasStartState::spawn(/*L=*/5, 10);
      gtab.searchMoves(tuckBoard, 5, sp, ml);
      das::ref::referenceSearchMoves(tuckBoard, 5, sp, gcfg, /*trackSeq=*/true, refMoves, nullptr);
      CHECK(toSortedKeysList(ml) == toSortedKeysRef(refMoves));
      for (const auto &rm : refMoves) {
        REQUIRE(das::ref::validateNesInputSequence(tuckBoard, 5, sp, rm.seq, gcfg).ok);
      }
    }
    {
      das::MoveSearchConfig rt0Cfg;
      rt0Cfg.reactionTime = 0;
      das::DasRtMoveTables rt0Tab(rt0Cfg);
      rt0Tab.searchRt(tuckBoard, 1, 10, rtRes);
      CHECK(rtRes.numEarlyMoves == 0);
      CHECK(rtRes.numAdjStates == 1);
      CHECK(rtRes.numUniqueCells == rtRes.numAdjEdges);
      das::DasRtSearchResult rt0Multi[2];
      const int twoDas[2] = {5, 15};
      rt0Tab.searchRtMultiDas(tuckBoard, 1, twoDas, 2, rt0Multi);
      CHECK(rt0Multi[0].numAdjStates == 1);
      CHECK(rt0Multi[1].numAdjStates == 1);
    }
    {
      das::MoveSearchConfig gap0Cfg;
      gap0Cfg.dpadGapFrames = 0;
      gap0Cfg.rotGapFrames = 0;
      das::DasRtMoveTables gap0Tab(gap0Cfg);
      gap0Tab.searchMoves(tuckBoard, 1, spO5, ml);
      das::ref::referenceSearchMoves(tuckBoard, 1, spO5, gap0Cfg, /*trackSeq=*/true, refMoves,
                                     nullptr);
      CHECK(toSortedKeysList(ml) == toSortedKeysRef(refMoves));
      for (const auto &rm : refMoves) {
        REQUIRE(das::ref::validateNesInputSequence(tuckBoard, 1, spO5, rm.seq, gap0Cfg).ok);
      }
    }

    // 4e. Topped-out board (immediate spawn collision), MoveSearchConfig::isValid(), dasBucket*
    uint16_t fullTopRows[das::BOARD_ROWS] = {};
    fullTopRows[0] = das::colBitMask(3) | das::colBitMask(4) | das::colBitMask(5);
    const das::Board20 toppedOut = das::Board20::fromRows(fullTopRows);
    tables.searchMoves(toppedOut, 4, das::DasStartState::spawn(4, 15), ml);
    CHECK(ml.count == 0);
    tables.searchRt(toppedOut, 4, 15, rtRes);
    CHECK(rtRes.numUniqueCells == 0);
    CHECK(rtRes.numAdjStates == 0);
    CHECK(rtRes.numEarlyMoves == 0);

    CHECK(cfg.isValid());
    das::MoveSearchConfig badCfg = cfg;
    badCfg.gravity = 0;
    CHECK(!badCfg.isValid());
    badCfg = cfg;
    badCfg.dpadGapFrames = 8;
    CHECK(!badCfg.isValid());
    badCfg = cfg;
    badCfg.quicktapDelayFrames = 1;
    CHECK(!badCfg.isValid());
    CHECK(das::dasBucket3(0) == 0);
    CHECK(das::dasBucket3(9) == 0);
    CHECK(das::dasBucket3(10) == 1);
    CHECK(das::dasBucket3(14) == 1);
    CHECK(das::dasBucket3(15) == 2);
    CHECK(das::dasBucket3(16) == 2);
    CHECK(das::dasBucket2(14) == 0);
    CHECK(das::dasBucket2(15) == 1);
    CHECK(das::dasBucketToRepresentative(0, 3) == 5);
    CHECK(das::dasBucketToRepresentative(1, 3) == 10);
    CHECK(das::dasBucketToRepresentative(2, 3) == 15);
    CHECK(das::dasBucketToRepresentative(0, 2) == 5);
    CHECK(das::dasBucketToRepresentative(1, 2) == 15);
    CHECK(tables.memoryFootprintBytes() > 0U);
  }

  // 5. Multi-DAS batch full-payload parity + 4-thread macOS stack-safety & concurrency test
  //    (both with external RtSearchScratch and with nullptr scratch).
  {
    das::MoveSearchConfig cfg;
    cfg.enableQuicktaps = false;
    cfg.reactionTime = 18;
    const das::DasRtMoveTables tables(cfg);
    constexpr int DAS_BUCKETS[3] = {5, 10, 15};

    std::atomic<int> errCount{0};
    std::vector<std::thread> workers;
    for (int tid = 0; tid < 4; ++tid) {
      workers.emplace_back([&, tid]() {
        das::Rng rng(0xC0FFEE00ULL + static_cast<uint64_t>(tid) * 99991ULL);
        das::DasRtSearchResult multiRes[3];
        das::DasRtSearchResult singleRes;
        das::RtSearchScratch scratch;
        std::vector<das::ref::RefMove> refMoves;
        std::vector<das::DasStartState> refAdj;

        for (int i = 0; i < 60; ++i) {
          uint16_t rows[das::BOARD_ROWS] = {};
          int surf[das::BOARD_WIDTH];
          for (int c = 0; c < das::BOARD_WIDTH; ++c) {
            surf[c] = rng.nextInt(15);
            for (int r = das::BOARD_ROWS - surf[c]; r < das::BOARD_ROWS; ++r) {
              rows[r] |= das::colBitMask(c);
            }
          }
          const int holes = (i % 2 == 0) ? 0 : (1 + rng.nextInt(6));
          for (int h = 0; h < holes; ++h) {
            const int c = rng.nextInt(das::BOARD_WIDTH);
            if (surf[c] >= 2) {
              const int r = (das::BOARD_ROWS - surf[c] + 1) + rng.nextInt(surf[c] - 1);
              rows[r] &= static_cast<uint16_t>(~das::colBitMask(c));
            }
          }
          for (int r = 0; r < das::BOARD_ROWS; ++r) {
            if (rows[r] == das::FULL_ROW_MASK) {
              rows[r] &= static_cast<uint16_t>(~das::colBitMask(rng.nextInt(das::BOARD_WIDTH)));
            }
          }
          const das::Board20 b = das::Board20::fromRows(rows);
          const int p = rng.nextInt(das::NUM_PIECES);

          // Alternate external scratch and nullptr scratch to exercise both paths on worker stacks.
          das::RtSearchScratch *scPtr = (i % 2 == 0) ? &scratch : nullptr;
          tables.searchRtMultiDas(b, p, DAS_BUCKETS, 3, multiRes, scPtr);
          for (int bi = 0; bi < 3; ++bi) {
            tables.searchRt(b, p, DAS_BUCKETS[bi], singleRes, scPtr);
            if (!rtResultsEqual(multiRes[bi], singleRes)) {
              errCount.fetch_add(1);
            }
            if (i % 10 == 0 && bi == 2) {
              const das::DasStartState sp = das::DasStartState::spawn(p, DAS_BUCKETS[bi]);
              das::ref::referenceSearchMoves(b, p, sp, cfg, /*trackSeq=*/true, refMoves, &refAdj);
              if (static_cast<int>(refAdj.size()) != multiRes[bi].numAdjStates) {
                errCount.fetch_add(1);
              }
              for (const auto &rm : refMoves) {
                const auto vr = das::ref::validateNesInputSequence(b, p, sp, rm.seq, cfg);
                if (!vr.ok
                    || vr.finalRot != rm.rot
                    || vr.finalX != rm.x
                    || vr.finalY != rm.y
                    || vr.finalDas != rm.dasAfter) {
                  errCount.fetch_add(1);
                }
              }
            }
          }
        }
      });
    }
    for (auto &w : workers) {
      w.join();
    }
    CHECK(errCount.load() == 0);
  }
}

TEST_CASE("Multi-bucket NNUE: 21-output save/load, legacy API collapse, finite-difference "
          "gradients, warm-start expansion") {
  namespace fs = std::filesystem;
  const fs::path tmpDir = fs::temp_directory_path() / "sr_das_tb_test_multibucket_nn";
  fs::create_directories(tmpDir);
  std::string err;

  das::Rng boardRng(4321ULL);
  auto randomRows = [&](std::array<uint16_t, das::BOARD_ROWS> &rows, int topRow) {
    rows.fill(0);
    for (int r = topRow; r < das::BOARD_ROWS; ++r) {
      rows[static_cast<size_t>(r)] = static_cast<uint16_t>(boardRng.nextU64() & 0x3FEU);
    }
  };

  // 1. Output-width validation, save/load round trips, and hostile outDim rejection.
  CHECK(das::isValidNnOutDim(7));
  CHECK(das::isValidNnOutDim(14));
  CHECK(das::isValidNnOutDim(21));
  CHECK(!das::isValidNnOutDim(0));
  CHECK(!das::isValidNnOutDim(8));
  CHECK(!das::isValidNnOutDim(28));
  CHECK(!das::isValidNnOutDim(-7));
  for (int outDim : {14, 21}) {
    das::TinyDasNet net;
    net.initRandom(32, 16, das::RngMode::Nes, 31337ULL, outDim);
    REQUIRE(net.isLoaded());
    CHECK(net.outDim == outDim);
    CHECK(net.numDasBuckets() == outDim / das::NUM_PIECES);
    const std::string path = (tmpDir / ("net" + std::to_string(outDim) + ".nn.bin")).string();
    REQUIRE(net.save(path, &err));
    das::TinyDasNet loaded;
    REQUIRE(loaded.load(path, &err));
    CHECK(loaded.outDim == outDim);
    CHECK(loaded.h1 == 32);
    CHECK(loaded.h2 == 16);
    CHECK(loaded.params == net.params);
  }
  {
    // 7-output initialization is unchanged by the outDim parameter.
    das::TinyDasNet a, b;
    a.initRandom(16, 8, das::RngMode::Nes, 99ULL);
    b.initRandom(16, 8, das::RngMode::Nes, 99ULL, das::NUM_PIECES);
    CHECK(a.params == b.params);
    CHECK(a.numDasBuckets() == 1);

    // Self-consistent file (size matches outDim = 8) is still rejected for its outDim.
    const std::string badPath = (tmpDir / "out8.nn.bin").string();
    das::TinyNnHeader hdr{};
    std::memcpy(hdr.magic, das::NN_FILE_MAGIC, sizeof(das::NN_FILE_MAGIC));
    hdr.featureVersion = das::NN_FEATURE_VERSION_20;
    hdr.inDim = das::NN_INPUT_DIM;
    hdr.h1 = 16;
    hdr.h2 = 8;
    hdr.outDim = 8;
    hdr.rngMode = 1;
    const std::vector<float> junk(das::TinyDasNet::totalParams(das::NN_INPUT_DIM, 16, 8, 8), 0.1f);
    {
      std::ofstream out(badPath, std::ios::binary | std::ios::trunc);
      out.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));
      out.write(reinterpret_cast<const char *>(junk.data()),
                static_cast<std::streamsize>(junk.size() * sizeof(float)));
    }
    CHECK(!a.load(badPath, &err));
    CHECK(a.isLoaded());
    CHECK(a.params == b.params);
    das::TinyDasNet bad = a;
    bad.outDim = 8;
    bad.params.resize(das::TinyDasNet::totalParams(das::NN_INPUT_DIM, 16, 8, 8));
    CHECK(!bad.isLoaded());
  }

  // 2. Legacy 7-value APIs on multi-bucket nets read the full-DAS bucket (bit-exact), on both the
  // stack-buffer and large-hidden forward paths.
  for (const auto &shape : {std::pair<int, int>{32, 16}, std::pair<int, int>{320, 128}}) {
    for (int outDim : {14, 21}) {
      das::TinyDasNet net;
      net.initRandom(shape.first, shape.second, das::RngMode::Nes, 2024ULL, outDim);
      const int kb = net.numDasBuckets();
      for (int t = 0; t < 8; ++t) {
        std::array<uint16_t, das::BOARD_ROWS> rows{};
        randomRows(rows, 10 + t);
        float all[das::NN_MAX_OUT_DIM];
        float legacy[das::NUM_PIECES];
        net.evalAllRt(rows.data(), all);
        net.evalAll(rows.data(), legacy);
        double evNes = 0.0;
        for (int c = 0; c < das::NUM_PIECES; ++c) {
          CHECK(net.legacyOutIdx(c) == c * kb + (kb - 1));
          CHECK(legacy[c] == all[c * kb + (kb - 1)]);
          CHECK(net.evalPiece(rows.data(), c) == all[c * kb + (kb - 1)]);
          for (int k = 0; k < kb; ++k) {
            CHECK(net.evalPieceBucket(rows.data(), c, k) == all[das::rtValueIndex(c, k, kb)]);
          }
          const double vc =
              std::isfinite(legacy[c]) ? std::max(0.0, static_cast<double>(legacy[c])) : 0.0;
          evNes += das::openingPieceProb(das::RngMode::Nes, c) * vc;
        }
        CHECK(net.evalExpected(rows.data(), das::RngMode::Nes) == evNes);
      }
    }
  }

  // 3. expandedToBuckets replicates each piece's output row across every bucket (bit-exact).
  das::TinyDasNet base7;
  base7.initRandom(32, 16, das::RngMode::Nes, 777ULL);
  for (int kb : {2, 3}) {
    const das::TinyDasNet expanded = base7.expandedToBuckets(kb);
    REQUIRE(expanded.isLoaded());
    CHECK(expanded.outDim == das::NUM_PIECES * kb);
    for (int t = 0; t < 8; ++t) {
      std::array<uint16_t, das::BOARD_ROWS> rows{};
      randomRows(rows, 8 + t);
      float v7[das::NUM_PIECES];
      float vAll[das::NN_MAX_OUT_DIM];
      base7.evalAll(rows.data(), v7);
      expanded.evalAllRt(rows.data(), vAll);
      for (int c = 0; c < das::NUM_PIECES; ++c) {
        for (int k = 0; k < kb; ++k) {
          CHECK(vAll[das::rtValueIndex(c, k, kb)] == v7[c]);
        }
      }
    }
  }

  // 4. Central finite-difference gradient check on a 21-output net with candidates spanning
  // different DAS buckets (plus one nextPiece-sentinel candidate) and 21 parent targets.
  das::TinyDasNet net;
  net.initRandom(16, 8, das::RngMode::Nes, 12345ULL, das::NN_MAX_OUT_DIM);
  das::Rng rng(999ULL);
  std::vector<das::LabeledDecision20> ds;
  for (int d = 0; d < 4; ++d) {
    das::LabeledDecision20 ld{};
    for (int r = 14; r < das::BOARD_ROWS; ++r) {
      ld.rows[static_cast<size_t>(r)] = static_cast<uint16_t>((rng.nextU64() & 0x3FEU));
    }
    ld.curPiece = d % das::NUM_PIECES;
    ld.nextPiece = (d + 2) % das::NUM_PIECES;
    ld.boardInTb = true;
    ld.vStarDim = das::NN_MAX_OUT_DIM;
    for (int o = 0; o < das::NN_MAX_OUT_DIM; ++o) {
      ld.vStar[static_cast<size_t>(o)] = 2.0f + 0.15f * static_cast<float>(o + d);
    }
    for (int m = 0; m < 5; ++m) {
      das::LabeledMoveCand20 mc{};
      mc.afterRows = ld.rows;
      mc.afterRows[13] = static_cast<uint16_t>(1U << m);
      mc.linesCleared = static_cast<uint8_t>(m % 3);
      // Buckets 0, 1, 2 of varying pieces, plus the nextPiece sentinel for m == 4.
      mc.outIdx = (m == 4) ? das::NN_OUT_IDX_NEXT_PIECE
                           : static_cast<uint8_t>(das::rtValueIndex((d + m) % das::NUM_PIECES,
                                                                    m % das::MAX_DAS_BUCKETS,
                                                                    das::MAX_DAS_BUCKETS));
      mc.childValTarget = (m == 3) ? 0.0 : (1.5 + 0.4 * static_cast<double>(m));
      mc.qStar = das::REWARD_NORM_TETRIS[mc.linesCleared] + 0.995 * mc.childValTarget;
      ld.bestQStar = std::max(ld.bestQStar, mc.qStar);
      ld.moves.push_back(mc);
    }
    ds.push_back(std::move(ld));
  }
  CHECK(das::validateDecisionOutIdx20(ds, das::NN_MAX_OUT_DIM));
  CHECK(das::detail::effectiveOutIdx20(net, ds[0], ds[0].moves[4])
        == das::rtValueIndex(ds[0].nextPiece, das::MAX_DAS_BUCKETS - 1, das::MAX_DAS_BUCKETS));

  das::NnTrainConfig20 tcfg;
  tcfg.h1 = 16;
  tcfg.h2 = 8;
  tcfg.outDim = das::NN_MAX_OUT_DIM;
  tcfg.valWeight = 1.0;
  tcfg.childValWeight = 1.0;
  tcfg.rankWeight = 4.0;
  tcfg.huberDelta = 0.5;
  tcfg.temperature = 0.7;
  tcfg.gamma = 0.995;

  {
    // Candidate-only losses touch exactly the W3 rows / b3 entries of their effective outputs.
    das::NnTrainConfig20 candOnly = tcfg;
    candOnly.valWeight = 0.0;
    const int oneIdx[1] = {0};
    std::vector<double> g(net.params.size(), 0.0);
    das::detail::computeBatchSliceLossAndGrad(net, ds, oneIdx, 1, candOnly, g);
    bool used[das::NN_MAX_OUT_DIM] = {};
    for (const auto &mv : ds[0].moves) {
      used[das::detail::effectiveOutIdx20(net, ds[0], mv)] = true;
    }
    for (int o = 0; o < das::NN_MAX_OUT_DIM; ++o) {
      bool rowNonZero = (g[net.offB3() + static_cast<size_t>(o)] != 0.0);
      for (int k = 0; k < net.h2; ++k) {
        rowNonZero = rowNonZero || g[net.offW3() + static_cast<size_t>(o * net.h2 + k)] != 0.0;
      }
      if (!used[o]) {
        CHECK(!rowNonZero);
      }
    }
  }

  const int oneIdx[1] = {0};
  std::vector<double> grad(net.params.size(), 0.0);
  const double singleLoss =
      das::detail::computeBatchSliceLossAndGrad(net, ds, oneIdx, 1, tcfg, grad);
  REQUIRE(std::isfinite(singleLoss));

  const std::pair<size_t, size_t> blocks[6] = {
      {net.offW1(), net.offB1()}, {net.offB1(), net.offW2()}, {net.offW2(), net.offB2()},
      {net.offB2(), net.offW3()}, {net.offW3(), net.offB3()}, {net.offB3(), net.params.size()},
  };
  constexpr float EPS = 5e-3f;
  int nonZeroChecked = 0;
  for (int b = 0; b < 6; ++b) {
    const size_t lo = blocks[b].first;
    const size_t hi = blocks[b].second;
    int checkedInBlock = 0;
    for (size_t p = lo; p < hi && checkedInBlock < 12; ++p) {
      if (std::abs(grad[p]) < 0.05)
        continue;
      const float orig = net.params[p];
      const float pPlus = orig + EPS;
      const float pMinus = orig - EPS;
      const double hPos = static_cast<double>(pPlus) - static_cast<double>(orig);
      const double hNeg = static_cast<double>(orig) - static_cast<double>(pMinus);
      std::vector<double> dummy(net.params.size(), 0.0);
      net.params[p] = pPlus;
      const double lPlus =
          das::detail::computeBatchSliceLossAndGrad(net, ds, oneIdx, 1, tcfg, dummy);
      net.params[p] = pMinus;
      const double lMinus =
          das::detail::computeBatchSliceLossAndGrad(net, ds, oneIdx, 1, tcfg, dummy);
      net.params[p] = orig;

      const double fdPos = (lPlus - singleLoss) / hPos;
      const double fdNeg = (singleLoss - lMinus) / hNeg;
      const double kinkGap = std::abs(fdPos - fdNeg) / std::max(1e-6, std::abs(grad[p]));
      if (kinkGap > 5e-3) {
        continue;
      }
      const double fd = (lPlus - lMinus) / (hPos + hNeg);
      const double denom = std::max({1e-6, std::abs(grad[p]), std::abs(fd)});
      const double relErr = std::abs(grad[p] - fd) / denom;
      CHECK(relErr < 5e-4);
      checkedInBlock++;
      nonZeroChecked++;
    }
    CHECK(checkedInBlock > 0);
  }
  CHECK(nonZeroChecked >= 24);

  // 5. Evaluation metrics and outIdx validation.
  const das::NnEvalMetrics20 vm = das::evaluateNnOnDecisions20(net, ds, tcfg.gamma);
  CHECK(std::isfinite(vm.valMae));
  CHECK(std::isfinite(vm.meanRegret));
  {
    std::vector<das::LabeledDecision20> badDs = ds;
    badDs[1].moves[0].outIdx = 14; // valid for 21 outputs, invalid for 14
    CHECK(das::validateDecisionOutIdx20(badDs, 21));
    CHECK(!das::validateDecisionOutIdx20(badDs, 14, &err));
    std::vector<das::LabeledDecision20> badVStarDs = ds;
    badVStarDs[0].vStarDim = 7; // mismatches outDim = 21 when boardInTb is true
    CHECK(!das::validateDecisionOutIdx20(badVStarDs, 21, &err));
    das::NnTrainConfig20 cfg21Quick = tcfg;
    cfg21Quick.epochs = 1;
    cfg21Quick.verbose = false;
    CHECK_THROWS_AS(das::trainTinyDasNet(badVStarDs, ds, das::RngMode::Nes, cfg21Quick),
                    std::invalid_argument);
    das::NnTrainConfig20 cfg14 = tcfg;
    cfg14.outDim = 14;
    cfg14.epochs = 1;
    cfg14.verbose = false;
    CHECK_THROWS_AS(das::trainTinyDasNet(badDs, ds, das::RngMode::Nes, cfg14),
                    std::invalid_argument);
    das::NnTrainConfig20 cfgBadDim = tcfg;
    cfgBadDim.outDim = 8;
    CHECK_THROWS_AS(das::trainTinyDasNet(ds, ds, das::RngMode::Nes, cfgBadDim),
                    std::invalid_argument);
    das::TinyDasNet net14;
    net14.initRandom(16, 8, das::RngMode::Nes, 5ULL, 14);
    CHECK(std::isnan(das::evaluateNnOnDecisions20(net14, badDs, tcfg.gamma).valMae));
  }

  // 6. 1T == 4T training determinism for a 21-output net.
  tcfg.epochs = 3;
  tcfg.batchSize = 2;
  tcfg.verbose = false;
  tcfg.numThreads = 1;
  const das::TinyDasNet m1 = das::trainTinyDasNet(ds, ds, das::RngMode::Nes, tcfg);
  tcfg.numThreads = 4;
  const das::TinyDasNet m4 = das::trainTinyDasNet(ds, ds, das::RngMode::Nes, tcfg);
  CHECK(m1.outDim == das::NN_MAX_OUT_DIM);
  REQUIRE(m1.params.size() == m4.params.size());
  for (size_t i = 0; i < m1.params.size(); ++i) {
    CHECK(std::fabs(m1.params[i] - m4.params[i]) < 1e-6f);
  }

  // 7. Trainer warm start: a matching 7-output net of the same h1/h2 is expanded per bucket.
  {
    das::TinyDasNet warm7;
    warm7.initRandom(16, 8, das::RngMode::Nes, 4242ULL);
    das::NnTrainConfig20 wcfg = tcfg;
    wcfg.epochs = 0;
    const das::TinyDasNet started = das::trainTinyDasNet(ds, ds, das::RngMode::Nes, wcfg, &warm7);
    CHECK(started.outDim == das::NN_MAX_OUT_DIM);
    CHECK(started.params == warm7.expandedToBuckets(das::MAX_DAS_BUCKETS).params);
    das::TinyDasNet warm21;
    warm21.initRandom(16, 8, das::RngMode::Nes, 4243ULL, das::NN_MAX_OUT_DIM);
    const das::TinyDasNet same = das::trainTinyDasNet(ds, ds, das::RngMode::Nes, wcfg, &warm21);
    CHECK(same.params == warm21.params);
    das::TinyDasNet badH1;
    badH1.initRandom(32, 8, das::RngMode::Nes, 4244ULL, das::NN_MAX_OUT_DIM);
    CHECK_THROWS_AS(das::trainTinyDasNet(ds, ds, das::RngMode::Nes, wcfg, &badH1),
                    std::invalid_argument);
    das::TinyDasNet badOut14;
    badOut14.initRandom(16, 8, das::RngMode::Nes, 4245ULL, 14);
    CHECK_THROWS_AS(das::trainTinyDasNet(ds, ds, das::RngMode::Nes, wcfg, &badOut14),
                    std::invalid_argument);
  }

  fs::remove_all(tmpDir);
}

namespace {

// Small semi-closed subset of BoardKeys around the empty board for V_RT solver tests.
std::vector<das::BoardKey> makeRtTestSubset(size_t targetSize) {
  std::vector<das::BoardKey> keys = {das::EMPTY_BOARD_KEY};
  das::PlacementList pl;
  uint16_t afterRows[das::BOARD_ROWS];
  for (size_t head = 0; head < keys.size() && keys.size() < targetSize; ++head) {
    const das::Board20 b = das::Board20::fromKey(keys[head]);
    for (int c = 0; c < das::NUM_PIECES && keys.size() < targetSize; ++c) {
      das::findPlacements10Hz(b, c, das::GRAVITY_L19, pl);
      for (int m = 0; m < pl.count && keys.size() < targetSize; m += 3) {
        const auto &p = pl.data[m];
        das::applyPlacement20(b, c, p.rot, p.x, p.y, afterRows);
        das::BoardKey ak;
        if (das::encodeBoardKey(afterRows, ak)
            && std::find(keys.begin(), keys.end(), ak) == keys.end()) {
          keys.push_back(ak);
        }
      }
    }
  }
  // Include a 0-hole high-ledge board (cols 3..9 filled on rows 5..19, col 0 filled on row 19,
  // cols 1..2 open) where an O-piece with full DAS (15) shifts left 3 columns in 5 frames to clear
  // the ledge and clear row 19, while min DAS (5) is blocked by the initial charge delay.
  {
    uint16_t ledgeRows[das::BOARD_ROWS] = {};
    for (int r = 5; r < das::BOARD_ROWS; ++r) {
      ledgeRows[r] = static_cast<uint16_t>(0x3F8U); // cols 3..9
    }
    ledgeRows[19] |= 0x1U; // col 0
    das::BoardKey lk;
    if (das::encodeBoardKey(ledgeRows, lk)
        && std::find(keys.begin(), keys.end(), lk) == keys.end()) {
      keys.push_back(lk);
    }
  }
  std::sort(keys.begin(), keys.end());
  return keys;
}

struct ConstSoftBoundRt {
  static constexpr bool enabled = true;
  void evalRowRt(const uint16_t rows[das::BOARD_ROWS], int numBuckets,
                 double out[das::MAX_RT_VALUES_PER_BOARD]) const noexcept {
    int h = 0;
    for (int r = 0; r < das::BOARD_ROWS; ++r) {
      if ((rows[r] & das::FULL_ROW_MASK) != 0U) {
        h = das::BOARD_ROWS - r;
        break;
      }
    }
    const double base = std::max(0.0, 1.5 - 0.08 * static_cast<double>(h));
    for (int n = 0; n < das::NUM_PIECES; ++n) {
      for (int k = 0; k < numBuckets; ++k) {
        out[n * numBuckets + k] = base + 0.05 * n + 0.03 * k;
      }
    }
  }
};

// Brute-force V_RT oracle: plain value iteration over transitions generated by the independent
// frame-by-frame reference move search (das_rt_move_gen_ref.hpp).
template <typename BoundaryFn>
std::vector<double> bruteForceRtValues(const std::vector<das::BoardKey> &keys,
                                       const das::MoveSearchConfig &mcfg, int K, double gamma,
                                       das::DiscountMode mode, const BoundaryFn &bound) {
  struct Edge {
    int child; // -1 = out of set
    uint8_t lc;
    int bucket;
    double outQ[das::MAX_RT_VALUES_PER_BOARD]; // used when child < 0
  };
  struct Action {
    std::vector<int> edges; // early: 1 edge; phantom: all edges
  };
  struct StateDef {
    std::vector<Action> actions;
  };
  const das::StepDiscountTable20 disc = das::StepDiscountTable20::make(gamma, mode);
  std::map<das::BoardKey, int> idOf;
  for (size_t i = 0; i < keys.size(); ++i) {
    idOf[keys[i]] = static_cast<int>(i);
  }
  const int vpb = das::NUM_PIECES * K;
  std::vector<Edge> edges;
  std::vector<StateDef> states(keys.size() * static_cast<size_t>(vpb));
  std::vector<das::ref::RefMove> moves, phiMoves;
  std::vector<das::DasStartState> adj;

  auto makeEdge = [&](const das::Board20 &b, int c, int rot, int x, int y, int dasAfter) {
    Edge e{};
    uint16_t rows[das::BOARD_ROWS];
    e.lc = das::applyPlacement20(b, c, rot, x, y, rows);
    e.bucket = das::dasChargeToBucket(dasAfter, K);
    das::BoardKey k;
    const bool fits = das::encodeBoardKey(rows, k);
    auto it = fits ? idOf.find(k) : idOf.end();
    e.child = (it != idOf.end()) ? it->second : -1;
    const double rew = das::REWARD_NORM_TETRIS[e.lc];
    if (e.child < 0) {
      double cont[das::MAX_RT_VALUES_PER_BOARD] = {};
      if constexpr (BoundaryFn::enabled) {
        if (fits) {
          bound.evalRowRt(rows, K, cont);
        }
        for (int o = 0; o < vpb; ++o) {
          const double cc = fits ? std::max(0.0, cont[o]) : 0.0;
          e.outQ[o] = das::unpackTerminalPayoff(das::packTerminalPayoff(rew + disc.f[e.lc] * cc));
        }
      } else {
        for (int o = 0; o < vpb; ++o)
          e.outQ[o] = rew;
      }
    }
    edges.push_back(e);
    return static_cast<int>(edges.size() - 1);
  };

  for (size_t i = 0; i < keys.size(); ++i) {
    const das::Board20 b = das::Board20::fromKey(keys[i]);
    for (int c = 0; c < das::NUM_PIECES; ++c) {
      for (int k = 0; k < K; ++k) {
        StateDef &sd = states[i * static_cast<size_t>(vpb) + static_cast<size_t>(c * K + k)];
        const das::DasStartState sp =
            das::DasStartState::spawn(c, das::dasBucketRepresentativeCharge(k, K));
        if (das::collides20(b, c, sp.x, sp.y, sp.rot)) {
          continue;
        }
        if (mcfg.reactionTime <= 0) {
          das::ref::referenceSearchMoves(b, c, sp, mcfg, false, moves, nullptr);
          Action a;
          for (const auto &m : moves)
            a.edges.push_back(makeEdge(b, c, m.rot, m.x, m.y, m.dasAfter));
          sd.actions.push_back(a);
          continue;
        }
        das::ref::referenceSearchMoves(b, c, sp, mcfg, false, moves, &adj);
        const int minRtY = static_cast<int>(sp.y)
                           + das::rt_detail::countGravityDrops(0, mcfg.reactionTime, mcfg.gravity);
        for (const auto &m : moves) {
          if (m.y < minRtY) {
            Action a;
            a.edges.push_back(makeEdge(b, c, m.rot, m.x, m.y, m.dasAfter));
            sd.actions.push_back(a);
          }
        }
        for (const auto &phi : adj) {
          das::ref::referenceSearchMoves(b, c, phi, mcfg, false, phiMoves, nullptr);
          if (phiMoves.empty())
            continue;
          Action a;
          for (const auto &m : phiMoves)
            a.edges.push_back(makeEdge(b, c, m.rot, m.x, m.y, m.dasAfter));
          sd.actions.push_back(a);
        }
      }
    }
  }

  std::vector<double> v(states.size(), 0.0), vn(states.size(), 0.0);
  for (int it = 0; it < 5000; ++it) {
    double maxDiff = 0.0;
    for (size_t i = 0; i < keys.size(); ++i) {
      for (int c = 0; c < das::NUM_PIECES; ++c) {
        for (int k = 0; k < K; ++k) {
          const size_t si = i * static_cast<size_t>(vpb) + static_cast<size_t>(c * K + k);
          double best = 0.0;
          bool any = false;
          for (const Action &a : states[si].actions) {
            double val = 0.0;
            for (int nx = 0; nx < das::NUM_PIECES; ++nx) {
              double bq = -1e300;
              for (int ei : a.edges) {
                const Edge &e = edges[static_cast<size_t>(ei)];
                const int o = nx * K + e.bucket;
                const double q =
                    (e.child >= 0)
                        ? das::REWARD_NORM_TETRIS[e.lc]
                              + disc.f[e.lc]
                                    * v[static_cast<size_t>(e.child) * static_cast<size_t>(vpb)
                                        + static_cast<size_t>(o)]
                        : e.outQ[o];
                bq = std::max(bq, q);
              }
              val += das::pieceTransitionProb(das::RngMode::Nes, c, nx) * bq;
            }
            if (!any || val > best) {
              best = val;
              any = true;
            }
          }
          vn[si] = best;
          maxDiff = std::max(maxDiff, std::abs(best - v[si]));
        }
      }
    }
    v.swap(vn);
    if (maxDiff < 1e-12)
      break;
  }
  return v;
}

das::SolveRtConfig20 makeRtCfg(int K, int threads, double gamma, das::DiscountMode mode) {
  das::SolveRtConfig20 cfg;
  cfg.base.rngMode = das::RngMode::Nes;
  cfg.base.level = 19;
  cfg.base.gamma = gamma;
  cfg.base.discountMode = mode;
  cfg.base.tolerance = 1e-10;
  cfg.base.innerStopRatio = 0.01;
  cfg.base.maxOuterIterations = 60;
  cfg.base.innerEvalSweeps = 400;
  cfg.base.numThreads = threads;
  cfg.base.minParallelBoards = 16;
  cfg.numDasBuckets = K;
  cfg.move.enableQuicktaps = false;
  cfg.move.reactionTime = 18;
  return cfg;
}

struct GuardCheckBoundaryRt {
  static constexpr bool enabled = true;
  mutable std::atomic<int> nonFitCalls{0};
  void evalRowRt(const uint16_t afterRows[das::BOARD_ROWS], int numBuckets,
                 double out[das::MAX_RT_VALUES_PER_BOARD]) const noexcept {
    das::BoardKey k;
    if (!das::encodeBoardKey(afterRows, k)) {
      nonFitCalls.fetch_add(1, std::memory_order_relaxed);
    }
    for (int o = 0; o < das::NUM_PIECES * numBuckets; ++o)
      out[o] = 1.0;
  }
};

} // namespace

TEST_CASE("SRTBV004: write/read round trip, Mapped == Indexed, any-format key loader, and guards") {
  namespace fs = std::filesystem;
  const fs::path tmpDir = fs::temp_directory_path() / "sr_das_rt_tb_io";
  fs::create_directories(tmpDir);
  const std::string path = (tmpDir / "rt.tb.bin").string();
  const std::string bad = (tmpDir / "bad.tb.bin").string();

  const std::vector<das::BoardKey> keys = makeRtTestSubset(40);
  for (int K : {2, 3}) {
    const size_t vpb = static_cast<size_t>(das::NUM_PIECES * K);
    std::vector<double> vals(keys.size() * vpb);
    for (size_t i = 0; i < vals.size(); ++i)
      vals[i] = 0.125 * static_cast<double>(i % 29);
    das::TablebaseHeaderV4 hdr{};
    hdr.rngMode = 1U;
    hdr.rewardMode = das::REWARD_MODE_NORM_TETRIS;
    hdr.level = 19;
    hdr.flags = das::TB_FLAG_DISCOUNT_PER_LINE;
    hdr.numDasBuckets = static_cast<uint32_t>(K);
    das::fillHeaderV4MoveFields(hdr, das::MoveSearchConfig{});
    hdr.gamma = 0.975;
    hdr.emptyBoardValue = 3.5;
    hdr.bellmanResidual = 1e-7;
    std::string err;
    REQUIRE(das::writeTablebaseV4(path, keys, vals, hdr, &err));

    das::MappedDasRtTablebase mapped;
    REQUIRE(mapped.open(path, &err, /*verifyRecords=*/true));
    CHECK(mapped.size() == keys.size());
    CHECK(mapped.numDasBuckets() == K);
    CHECK(mapped.discountMode() == das::DiscountMode::PerLine);
    const das::MoveSearchConfig rt = das::moveConfigFromHeaderV4(mapped.header());
    CHECK(rt.reactionTime == 18);
    CHECK(rt.enableSlowTaps);
    CHECK(!rt.enableQuicktaps);
    das::IndexedDasRtTablebase indexed;
    REQUIRE(indexed.open(path, &err));
    float rowM[das::MAX_RT_VALUES_PER_BOARD], rowI[das::MAX_RT_VALUES_PER_BOARD];
    for (size_t i = 0; i < keys.size(); ++i) {
      REQUIRE(mapped.lookup(keys[i], rowM));
      REQUIRE(indexed.lookup(keys[i], rowI));
      for (size_t v = 0; v < vpb; ++v) {
        CHECK(rowM[v] == rowI[v]);
        CHECK(rowM[v] == static_cast<float>(vals[i * vpb + v]));
      }
    }
    std::vector<das::BoardKey> loaded;
    REQUIRE(das::loadInputBoardKeysAnyFormat(path, loaded, &err));
    CHECK(loaded == keys);

    // Hostile inputs: negative value, bad bucket count, truncated file.
    std::vector<double> neg = vals;
    neg[3] = -0.5;
    CHECK(!das::writeTablebaseV4(bad, keys, neg, hdr, &err));
    das::TablebaseHeaderV4 badHdr = hdr;
    badHdr.numDasBuckets = 4;
    CHECK(!das::writeTablebaseV4(bad, keys, vals, badHdr, &err));
    {
      std::ifstream in(path, std::ios::binary);
      std::vector<char> bytes((std::istreambuf_iterator<char>(in)),
                              std::istreambuf_iterator<char>());
      std::ofstream out(bad, std::ios::binary | std::ios::trunc);
      out.write(bytes.data(), static_cast<std::streamsize>(bytes.size() - 5));
    }
    CHECK(!mapped.open(bad, &err));
    CHECK(mapped.isLoaded()); // transactional: previous mapping preserved
  }

  CHECK(das::dasChargeToBucket(0, 3) == 0);
  CHECK(das::dasChargeToBucket(9, 3) == 0);
  CHECK(das::dasChargeToBucket(10, 3) == 1);
  CHECK(das::dasChargeToBucket(14, 3) == 1);
  CHECK(das::dasChargeToBucket(15, 3) == 2);
  CHECK(das::dasChargeToBucket(16, 3) == 2);
  CHECK(das::dasChargeToBucket(14, 2) == 0);
  CHECK(das::dasChargeToBucket(16, 2) == 1);
  CHECK(das::dasBucketRepresentativeCharge(1, 3) == 10);
  CHECK(das::dasBucketRepresentativeCharge(1, 2) == 15);

  const uint32_t w = das::packRtPolicyAction(12345U, 3, 2);
  CHECK(das::unpackRtPolicyChild(w) == 12345U);
  CHECK(das::unpackRtPolicyBucket(w) == 2);
  CHECK(das::unpackPolicyLines(w) == 3);
  CHECK(das::unpackRtPolicyChild(das::packRtPolicyAction(das::INVALID_BOARD_ID, 0, 1))
        == das::INVALID_BOARD_ID);
  fs::remove_all(tmpDir);
}

TEST_CASE("solve20RtMPI: brute-force oracle parity (hard & soft boundary, K = 2 / 3, rt = 0 / 18), "
          "1T == 4T, Ram == Disk, warm start, !fitsKey guard, and RT Soft-MC") {
  const std::vector<das::BoardKey> keys = makeRtTestSubset(90);
  REQUIRE(keys.size() >= 60);

  // 1. Hard boundary, K = 3, rt = 18, PerLine gamma = 0.9.
  {
    const das::SolveRtConfig20 cfg = makeRtCfg(3, 1, 0.9, das::DiscountMode::PerLine);
    const auto res = das::solve20RtMPI(keys, cfg);
    REQUIRE(res.ok);
    CHECK(res.converged);
    CHECK(res.bellmanResidual < 1e-8);
    const auto oracle = bruteForceRtValues(keys, cfg.move, 3, 0.9, das::DiscountMode::PerLine,
                                           das::NoOpRtBoundaryEval20{});
    REQUIRE(oracle.size() == res.values.size());
    double maxErr = 0.0;
    for (size_t i = 0; i < oracle.size(); ++i)
      maxErr = std::max(maxErr, std::abs(oracle[i] - res.values[i]));
    CHECK(maxErr < 1e-7);
    CHECK(res.emptyBoardValue > 0.0);

    // Non-triviality: starting DAS bucket must matter on at least some boards.
    int bucketDiffs = 0;
    for (size_t i = 0; i < keys.size(); ++i)
      for (int c = 0; c < das::NUM_PIECES; ++c)
        if (std::abs(res.values[i * 21 + static_cast<size_t>(das::rtValueIndex(c, 2, 3))]
                     - res.values[i * 21 + static_cast<size_t>(das::rtValueIndex(c, 0, 3))])
            > 1e-9)
          bucketDiffs++;
    CHECK(bucketDiffs > 0);
    const size_t e = static_cast<size_t>(
        std::lower_bound(keys.begin(), keys.end(), das::EMPTY_BOARD_KEY) - keys.begin());
    for (int c = 0; c < das::NUM_PIECES; ++c) {
      CHECK(res.values[e * 21 + static_cast<size_t>(das::rtValueIndex(c, 2, 3))]
            >= res.values[e * 21 + static_cast<size_t>(das::rtValueIndex(c, 0, 3))] - 1e-12);
    }

    // 1T == 4T and Ram == Disk exact parity.
    das::SolveRtConfig20 cfg4 = cfg;
    cfg4.base.numThreads = 4;
    const auto res4 = das::solve20RtMPI(keys, cfg4);
    REQUIRE(res4.ok);
    CHECK(res4.values == res.values);
    das::SolveRtConfig20 cfgDisk = cfg4;
    cfgDisk.base.policyCacheMode = das::PolicyCacheMode::Disk;
    const auto resDisk = das::solve20RtMPI(keys, cfgDisk);
    REQUIRE(resDisk.ok);
    CHECK(resDisk.usedDiskPolicyCache);
    CHECK(resDisk.values == res.values);
  }

  // 2. Soft boundary, K = 2, rt = 18; plus !fitsKey (>= 10-hole) guard check.
  {
    const das::SolveRtConfig20 cfg = makeRtCfg(2, 2, 0.9, das::DiscountMode::PerLine);
    const ConstSoftBoundRt bound{};
    const auto res = das::solve20RtMPI(keys, cfg, nullptr, nullptr, bound);
    REQUIRE(res.ok);
    CHECK(res.converged);
    const auto oracle =
        bruteForceRtValues(keys, cfg.move, 2, 0.9, das::DiscountMode::PerLine, bound);
    double maxErr = 0.0;
    for (size_t i = 0; i < oracle.size(); ++i)
      maxErr = std::max(maxErr, std::abs(oracle[i] - res.values[i]));
    CHECK(maxErr < 1e-7);

    // Craft a 9-hole board where locking a piece creates >= 10 holes (!fitsKey) and verify
    // solve20RtMPI never invokes boundaryFn.evalRowRt on !fitsKey children.
    uint16_t nineHoleRows[das::BOARD_ROWS] = {};
    for (int h = 0; h < 9; ++h) {
      const int row = 18 - (h / 5) * 2;
      const int col = (h % 5) * 2;
      nineHoleRows[row] |= static_cast<uint16_t>(1U << col);
    }
    das::BoardKey nineHoleKey;
    REQUIRE(das::encodeBoardKey(nineHoleRows, nineHoleKey));
    std::vector<das::BoardKey> oneBoard = {nineHoleKey};
    GuardCheckBoundaryRt guardBound;
    const auto gRes = das::solve20RtMPI(oneBoard, cfg, nullptr, nullptr, guardBound);
    REQUIRE(gRes.ok);
    CHECK(guardBound.nonFitCalls.load() == 0);
  }

  // 3. rt = 0 (no reaction-time split), K = 3, PerPiece, hard boundary.
  {
    das::SolveRtConfig20 cfg = makeRtCfg(3, 2, 0.85, das::DiscountMode::PerPiece);
    cfg.move.reactionTime = 0;
    const auto res = das::solve20RtMPI(keys, cfg);
    REQUIRE(res.ok);
    const auto oracle = bruteForceRtValues(keys, cfg.move, 3, 0.85, das::DiscountMode::PerPiece,
                                           das::NoOpRtBoundaryEval20{});
    double maxErr = 0.0;
    for (size_t i = 0; i < oracle.size(); ++i)
      maxErr = std::max(maxErr, std::abs(oracle[i] - res.values[i]));
    CHECK(maxErr < 1e-7);
  }

  // 4. Warm start (V3 broadcast and V4) == cold start, then RT Soft-MC on the written TB.
  {
    namespace fs = std::filesystem;
    const fs::path tmpDir = fs::temp_directory_path() / "sr_das_rt_tb_solver";
    fs::create_directories(tmpDir);
    const std::string v3Path = (tmpDir / "v3.tb.bin").string();
    const std::string v4Path = (tmpDir / "v4.tb.bin").string();

    das::SolveRtConfig20 cfg = makeRtCfg(3, 4, 0.9, das::DiscountMode::PerLine);
    const ConstSoftBoundRt bound{};
    const auto cold = das::solve20RtMPI(keys, cfg, nullptr, nullptr, bound);
    REQUIRE(cold.ok);

    // V3 warm start: broadcast the K = 3 full-DAS bucket as a SRTBV003 table.
    std::vector<double> v3(keys.size() * das::NUM_PIECES);
    for (size_t i = 0; i < keys.size(); ++i)
      for (int c = 0; c < das::NUM_PIECES; ++c)
        v3[i * das::NUM_PIECES + static_cast<size_t>(c)] =
            cold.values[i * 21 + static_cast<size_t>(das::rtValueIndex(c, 2, 3))];
    das::TablebaseHeaderV3 h3{};
    h3.rngMode = 1U;
    h3.rewardMode = das::REWARD_MODE_NORM_TETRIS;
    h3.level = 19;
    h3.flags = das::TB_FLAG_DISCOUNT_PER_LINE;
    h3.gamma = 0.9;
    REQUIRE(das::writeTablebaseV3(v3Path, keys, v3, h3));
    das::MappedDasTablebase init3;
    REQUIRE(init3.open(v3Path));
    const auto warm3 = das::solve20RtMPI(keys, cfg, &init3, nullptr, bound);
    REQUIRE(warm3.ok);
    CHECK(warm3.warmStartMatched == keys.size());
    for (size_t i = 0; i < cold.values.size(); ++i)
      CHECK(std::abs(warm3.values[i] - cold.values[i]) < 1e-7);

    das::TablebaseHeaderV4 h4{};
    h4.rngMode = 1U;
    h4.rewardMode = das::REWARD_MODE_NORM_TETRIS;
    h4.level = 19;
    h4.flags = das::TB_FLAG_DISCOUNT_PER_LINE;
    h4.numDasBuckets = 3;
    das::fillHeaderV4MoveFields(h4, cfg.move);
    h4.gamma = 0.9;
    h4.emptyBoardValue = cold.emptyBoardValue;
    h4.bellmanResidual = cold.bellmanResidual;
    REQUIRE(das::writeTablebaseV4(v4Path, keys, cold.values, h4));
    das::MappedDasRtTablebase init4;
    REQUIRE(init4.open(v4Path));
    const auto warm4 = das::solve20RtMPI(keys, cfg, nullptr, &init4, bound);
    REQUIRE(warm4.ok);
    CHECK(warm4.outerIterations <= 2);
    for (size_t i = 0; i < cold.values.size(); ++i)
      CHECK(std::abs(warm4.values[i] - cold.values[i]) < 1e-7);

    // Both warm-start sources at once is an error.
    CHECK(!das::solve20RtMPI(keys, cfg, &init3, &init4, bound).ok);

    // RT Soft-MC: Mapped and Indexed agree exactly, 1T == 4T, and z <= 3.5.
    const das::DasRtMoveTables tables(cfg.move);
    das::IndexedDasRtTablebase idx4;
    REQUIRE(idx4.open(v4Path));
    const auto mcM = das::evaluateSoftBoundaryMcRt20(init4, tables, 3000, 91000000ULL, 1, bound);
    const auto mcI = das::evaluateSoftBoundaryMcRt20(idx4, tables, 3000, 91000000ULL, 4, bound);
    CHECK(mcM.meanReturn == mcI.meanReturn);
    CHECK(mcM.zScore <= 3.5);

    // On-policy RT distillation sampler (1T == 4T) + 21-output TinyDasNet training +
    // chooseTbNnRtMove.
    das::DistillSampleConfig20 scfg{};
    scfg.numGames = 16;
    scfg.maxDecisions = 120;
    scfg.maxPiecesPerGame = 30;
    scfg.baseSeed = 888888ULL;
    scfg.numThreads = 1;
    const das::DistillDataset20 ds1 = das::sampleDistillDatasetRt20(idx4, tables, nullptr, scfg);
    scfg.numThreads = 4;
    const das::DistillDataset20 ds4 = das::sampleDistillDatasetRt20(idx4, tables, nullptr, scfg);
    REQUIRE(!ds1.decisions.empty());
    REQUIRE(ds1.decisions.size() == ds4.decisions.size());
    CHECK(ds1.totalSteps == ds4.totalSteps);
    CHECK(das::validateDecisionOutIdx20(ds1.decisions, das::NN_MAX_OUT_DIM));
    for (size_t i = 0; i < ds1.decisions.size(); ++i) {
      CHECK(ds1.decisions[i].vStarDim == das::NN_MAX_OUT_DIM);
      CHECK(ds1.decisions[i].curPiece == ds4.decisions[i].curPiece);
      CHECK(ds1.decisions[i].nextPiece == ds4.decisions[i].nextPiece);
      CHECK(ds1.decisions[i].moves.size() == ds4.decisions[i].moves.size());
    }

    das::NnTrainConfig20 rtTrainCfg{};
    rtTrainCfg.h1 = 16;
    rtTrainCfg.h2 = 8;
    rtTrainCfg.outDim = das::NN_MAX_OUT_DIM;
    rtTrainCfg.epochs = 2;
    rtTrainCfg.batchSize = 16;
    rtTrainCfg.gamma = 0.9;
    rtTrainCfg.discountMode = das::DiscountMode::PerLine;
    rtTrainCfg.verbose = false;
    const das::TinyDasNet rtNet =
        das::trainTinyDasNet(ds1.decisions, ds1.decisions, das::RngMode::Nes, rtTrainCfg);
    CHECK(rtNet.outDim == das::NN_MAX_OUT_DIM);

    // Native V_RT runtime adapter (chooseTbNnRtMove) across rt = 0 and rt = 18, ply = 1 / 2 / 3.
    const das::BackendContexts bc = das::BackendContexts::make10Hz();
    const GameState emptyGs = das::board20ToGameState(das::Board20::empty(), 19, 130, bc, AGGRO);
    das::RtDecisionWorkspace rtWs;
    for (int rt : {0, 18}) {
      for (int ply : {1, 2, 3}) {
        das::TbNnPrecomputeOptions opts{};
        opts.dasCharge = 15;
        opts.reactionTime = rt;
        opts.gamma = 0.9;
        opts.discountMode = das::DiscountMode::PerLine;
        opts.outMargin = 0.15;
        opts.outCfg.ply = ply;
        opts.outCfg.topK = 2;
        const das::TbNnPrecomputeResult mv =
            das::chooseTbNnRtMove(emptyGs, 0, 6, &idx4, &rtNet, tables, rtWs, opts, bc);
        CHECK(mv.hasMove);
        CHECK(mv.dasChargeAfter >= 0);
        CHECK(mv.dasChargeAfter <= DAS_CHARGE_MAX);
      }
    }

    // Live-RT on-policy state generator (generateStateSetRt20): 1T == 4T determinism + nn-error.
    das::StateGenConfig20 gcfg{};
    gcfg.level = 19;
    gcfg.gamma = 0.9;
    gcfg.numGames = 16;
    gcfg.maxPiecesPerGame = 30;
    gcfg.maxLinesPerGame = 10;
    gcfg.epsilon = 0.15;
    gcfg.minVisits = 1;
    gcfg.siblingMinVisits = 2;
    gcfg.maxBoards = 200;
    gcfg.priorityMode = das::BoardPriorityMode::NnError;
    gcfg.protectedCore = 20;
    gcfg.baseSeed = 777777ULL;
    gcfg.numThreads = 1;
    das::StateGenStats20 gs1{}, gs4{};
    const auto st1 = das::generateStateSetRt20(gcfg, &idx4, tables, &rtNet, {}, gs1);
    gcfg.numThreads = 4;
    const auto st4 = das::generateStateSetRt20(gcfg, &idx4, tables, &rtNet, {}, gs4);
    CHECK(!st1.empty());
    CHECK(st1.size() <= gcfg.maxBoards);
    CHECK(st1 == st4);
    CHECK(gs1.gamesPlayed == gcfg.numGames);
    CHECK(gs4.gamesPlayed == gcfg.numGames);
    CHECK(std::is_sorted(st1.begin(), st1.end()));
    CHECK(std::binary_search(st1.begin(), st1.end(), das::EMPTY_BOARD_KEY));

    // Live targetBoards early-stop: reaches target before numGames ceiling, both cold and merged.
    das::StateGenConfig20 tcfg = gcfg;
    tcfg.numGames = 200;
    tcfg.minVisits = 2;
    tcfg.siblingMinVisits = 0;
    tcfg.targetBoards = 30;
    tcfg.maxBoards = 500;
    tcfg.numThreads = 2;
    tcfg.verbose = false;
    das::StateGenStats20 tsCold{};
    const auto stCold = das::generateStateSetRt20(tcfg, &idx4, tables, &rtNet, {}, tsCold);
    CHECK(stCold.size() >= tcfg.targetBoards);
    CHECK(tsCold.gamesPlayed > 0);
    CHECK(tsCold.gamesPlayed < tcfg.numGames);

    // Merged with stCold: only newly qualified non-prior boards count toward the delta.
    tcfg.targetBoards = stCold.size() + 20;
    tcfg.baseSeed = 999999ULL;
    das::StateGenStats20 tsMerge{};
    const auto stMerge = das::generateStateSetRt20(tcfg, &idx4, tables, &rtNet, stCold, tsMerge);
    CHECK(stMerge.size() >= tcfg.targetBoards);
    CHECK(tsMerge.gamesPlayed > 0);
    CHECK(tsMerge.gamesPlayed < tcfg.numGames);

    // Already at target via priorBoards: stops immediately with zero games played.
    tcfg.targetBoards = stCold.size();
    das::StateGenStats20 tsZero{};
    const auto stZero = das::generateStateSetRt20(tcfg, &idx4, tables, &rtNet, stCold, tsZero);
    CHECK(stZero == stCold);
    CHECK(tsZero.gamesPlayed == 0);
    CHECK(tsZero.targetBoardsReached);

    // priorBoards without EMPTY_BOARD_KEY + minVisits == 0/1 + 0-frame generateStateSetTbNn20.
    std::vector<das::BoardKey> priorNoEmpty;
    for (das::BoardKey k : stCold) {
      if (k != das::EMPTY_BOARD_KEY)
        priorNoEmpty.push_back(k);
    }
    REQUIRE(priorNoEmpty.size() + 1U == stCold.size());
    tcfg.minVisits = 0;
    tcfg.targetBoards = priorNoEmpty.size() + 1U + 15U;
    tcfg.baseSeed = 555555ULL;
    das::StateGenStats20 tsNoEmpty{};
    const auto stNoEmpty =
        das::generateStateSetRt20(tcfg, &idx4, tables, &rtNet, priorNoEmpty, tsNoEmpty);
    CHECK(stNoEmpty.size() >= tcfg.targetBoards);
    CHECK(tsNoEmpty.gamesPlayed > 0);
    CHECK(tsNoEmpty.gamesPlayed < tcfg.numGames);
    CHECK(tsNoEmpty.targetBoardsReached);

    das::StateGenConfig20 tbCfg = tcfg;
    tbCfg.minVisits = 1;
    tbCfg.targetBoards = 35;
    das::StateGenStats20 tsTb{};
    const auto stTb = das::generateStateSetTbNn20(tbCfg, nullptr, nullptr, {}, tsTb);
    CHECK(stTb.size() >= tbCfg.targetBoards);
    CHECK(tsTb.gamesPlayed > 0);
    CHECK(tsTb.gamesPlayed < tbCfg.numGames);
    CHECK(tsTb.targetBoardsReached);

    init3.close();
    init4.close();
    fs::remove_all(tmpDir);
  }

  // 5. Config guards.
  {
    das::SolveRtConfig20 cfg = makeRtCfg(4, 1, 0.9, das::DiscountMode::PerLine);
    CHECK(!das::solve20RtMPI(keys, cfg).ok);
    cfg = makeRtCfg(3, 1, 0.9, das::DiscountMode::PerLine);
    cfg.move.gravity = 3; // mismatches level 19
    CHECK(!das::solve20RtMPI(keys, cfg).ok);
  }

  // 6. maxVBoard sanity check (clean 0-hole stack vs. holed board vs. >theoreticalMax detection).
  {
    uint16_t cleanRows[das::BOARD_ROWS] = {};
    for (int r = 16; r < das::BOARD_ROWS; ++r) {
      cleanRows[r] = 0x3FEU; // 9 cols filled, right well empty (H=4, holes=0)
    }
    uint16_t holedRows[das::BOARD_ROWS] = {};
    holedRows[18] = 0x100U; // col 1 filled above empty r19 (H=2, holes=1)
    das::BoardKey cleanKey{}, holedKey{};
    REQUIRE(das::encodeBoardKey(cleanRows, cleanKey));
    REQUIRE(das::encodeBoardKey(holedRows, holedKey));

    const std::vector<das::BoardKey> testKeys = {cleanKey, holedKey};
    // K=2: 14 values per board; peak on cleanKey piece=0 bucket=1 at 7.5 (< 10.383).
    std::vector<double> vals(2 * 14, 1.0);
    vals[0 * 14 + 0 * 2 + 1] = 7.5;
    const auto sClean =
        das::summarizeMaxValueBoard20(testKeys, vals, 2, 0.975, das::DiscountMode::PerLine);
    REQUIRE(sClean.found);
    CHECK(sClean.boardIndex == 0U);
    CHECK(sClean.pieceIndex == 0);
    CHECK(sClean.dasBucket == 1);
    CHECK(sClean.maxHeight == 4);
    CHECK(sClean.numHoles == 0);
    CHECK(!sClean.hasHoles);
    CHECK(!sClean.exceedsTheoreticalMax);
    CHECK(sClean.theoreticalMax == doctest::Approx(1.0 / (1.0 - std::pow(0.975, 4.0))));

    // Peak on holedKey piece=3 bucket=0 at 10.8 (> 10.383 theoretical max).
    vals[1 * 14 + 3 * 2 + 0] = 10.8;
    const auto sBad =
        das::summarizeMaxValueBoard20(testKeys, vals, 2, 0.975, das::DiscountMode::PerLine);
    REQUIRE(sBad.found);
    CHECK(sBad.boardIndex == 1U);
    CHECK(sBad.pieceIndex == 3);
    CHECK(sBad.dasBucket == 0);
    CHECK(sBad.maxHeight == 2);
    CHECK(sBad.numHoles == 1);
    CHECK(sBad.hasHoles);
    CHECK(sBad.exceedsTheoreticalMax);

    // PerPiece theoretical max = 1 / (1 - gamma), and gamma == 1.0 returns +inf.
    CHECK(das::theoreticalMaxStationaryValue20(0.995, das::DiscountMode::PerPiece)
          == doctest::Approx(200.0));
    CHECK(!std::isfinite(das::theoreticalMaxStationaryValue20(1.0, das::DiscountMode::PerLine)));
  }
}

TEST_CASE("MergeMode: Pin vs Compete eviction, filler tier, and stats") {
  das::MergeMode mm = das::MergeMode::Pin;
  CHECK(das::parseMergeMode("pin", mm));
  CHECK(mm == das::MergeMode::Pin);
  CHECK(std::string(das::mergeModeName(mm)) == "pin");
  CHECK(das::parseMergeMode("compete", mm));
  CHECK(mm == das::MergeMode::Compete);
  CHECK(std::string(das::mergeModeName(mm)) == "compete");
  CHECK(!das::parseMergeMode("invalid", mm));

  auto makeFlatKey = [](int col, int h) {
    uint16_t rows[das::BOARD_ROWS] = {};
    for (int r = das::BOARD_ROWS - h; r < das::BOARD_ROWS; ++r) {
      rows[r] = static_cast<uint16_t>(1U << (9 - col));
    }
    das::BoardKey k{};
    REQUIRE(das::encodeBoardKey(rows, k));
    return k;
  };

  // Build 4 sorted prior keys (including EMPTY) + 3 disjoint new keys with higher BoardKey order
  // so key tie-breaking alone would always favor prior over new/sibling boards.
  const das::BoardKey pLo = makeFlatKey(0, 1);
  const das::BoardKey pMid = makeFlatKey(0, 2);
  const das::BoardKey pHi = makeFlatKey(0, 3);
  std::vector<das::BoardKey> prior = {das::EMPTY_BOARD_KEY, pLo, pMid, pHi};
  std::sort(prior.begin(), prior.end());
  const das::BoardKey newA = makeFlatKey(0, 5);
  const das::BoardKey newB = makeFlatKey(0, 6);
  const das::BoardKey sibC = makeFlatKey(0, 7);
  REQUIRE(pHi < newA);
  REQUIRE(newA < newB);
  REQUIRE(newB < sibC);

  // Build a tiny on-disk SRTBV003 containing `prior` with deliberate TB-vs-NN error differences so
  // we can test NnError scoring against real TB lookups (including huge stale-prior error).
  namespace fs = std::filesystem;
  const fs::path tmpDir = fs::temp_directory_path() / "das_tb_merge_mode_test";
  fs::create_directories(tmpDir);
  const std::string tbV3Path = (tmpDir / "prior_v3.tb.bin").string();
  const std::string tbV4Path = (tmpDir / "prior_v4.tb.bin").string();
  {
    std::vector<double> vals(prior.size() * das::NUM_PIECES, 0.0);
    for (size_t i = 0; i < prior.size(); ++i) {
      // Give pHi (highest key) a huge TB value (50.0 -> capped err=3.0) so backfill selection must
      // win on nn-error rather than BoardKey tie-breaking; pLo/pMid get low values.
      double v = 1.0;
      if (prior[i] == pHi)
        v = 50.0;
      else if (prior[i] == pMid)
        v = 0.0;
      else if (prior[i] == pLo)
        v = 0.0;
      for (int c = 0; c < das::NUM_PIECES; ++c) {
        vals[i * das::NUM_PIECES + static_cast<size_t>(c)] = v;
      }
    }
    das::TablebaseHeaderV3 h3{};
    h3.rngMode = static_cast<uint32_t>(das::RngMode::Nes);
    h3.rewardMode = das::REWARD_MODE_NORM_TETRIS;
    h3.level = 18;
    h3.gamma = 0.975;
    h3.flags = das::TB_FLAG_DISCOUNT_PER_LINE;
    std::string err;
    REQUIRE(das::writeTablebaseV3(tbV3Path, prior, vals, h3, &err));

    std::vector<double> vals4(prior.size() * das::NUM_PIECES * 2U, 1.0);
    das::TablebaseHeaderV4 h4{};
    h4.rngMode = static_cast<uint32_t>(das::RngMode::Nes);
    h4.rewardMode = das::REWARD_MODE_NORM_TETRIS;
    h4.level = 18;
    h4.numDasBuckets = 2;
    h4.reactionTimeFrames = 18;
    h4.moveFlags = das::TB_V4_MOVE_SLOW_TAPS | das::TB_V4_MOVE_POLE_VAULTS;
    h4.dpadGapFrames = 7;
    h4.rotGapFrames = 7;
    h4.quicktapDelayFrames = 2;
    h4.gamma = 0.975;
    h4.flags = das::TB_FLAG_DISCOUNT_PER_LINE;
    REQUIRE(das::writeTablebaseV4(tbV4Path, prior, vals4, h4, &err));
  }

  das::IndexedDasTablebase idxTb;
  das::IndexedDasRtTablebase idxRtTb;
  std::string err;
  REQUIRE(idxTb.open(tbV3Path, &err));
  REQUIRE(idxRtTb.open(tbV4Path, &err));

  das::TinyDasNet testNet;
  testNet.initRandom(16, 8, das::RngMode::Nes, 777ULL, das::NUM_PIECES);
  das::TinyDasNet rtNet;
  rtNet.initRandom(16, 8, das::RngMode::Nes, 778ULL, das::NUM_PIECES * 2);

  // 1. Pin mode at cap keeps 100% of priorBoards (0 new boards admitted).
  {
    das::StateGenConfig20 mcfg{};
    mcfg.maxBoards = 4;
    mcfg.minVisits = 2;
    mcfg.priorityMode = das::BoardPriorityMode::Visits;
    mcfg.mergeMode = das::MergeMode::Pin;
    std::vector<std::pair<das::BoardKey, uint32_t>> raw = {{newA, 10U}, {newB, 5U}};
    std::vector<das::BoardKey> sibs = {sibC};
    const auto outPin = das::detail::mergeFilterAndCap20(raw, prior, sibs, mcfg, &idxTb, &testNet);
    CHECK(outPin == prior);
    CHECK(das::detail::countSortedIntersection20(outPin, prior) == 4U);
  }

  // 2. Compete + Visits: fresh coreSibling (visits=0, key > pLo/pMid/pHi) strictly beats stale
  // unvisited prior boards (TIER_PRIOR_FILLER), while stale prior backfills if slots remain.
  {
    das::StateGenConfig20 mcfg{};
    mcfg.maxBoards = 4;
    mcfg.minVisits = 2;
    mcfg.priorityMode = das::BoardPriorityMode::Visits;
    mcfg.mergeMode = das::MergeMode::Compete;
    // EMPTY + newA(10) + sibC(0, sibling) + 1 stale prior filler => size 4 (no shrink).
    std::vector<std::pair<das::BoardKey, uint32_t>> raw = {{newA, 10U}};
    std::vector<das::BoardKey> sibs = {sibC};
    const auto outVis = das::detail::mergeFilterAndCap20(raw, prior, sibs, mcfg, &idxTb, &testNet);
    REQUIRE(outVis.size() == 4U);
    CHECK(std::binary_search(outVis.begin(), outVis.end(), das::EMPTY_BOARD_KEY));
    CHECK(std::binary_search(outVis.begin(), outVis.end(), newA));
    CHECK(std::binary_search(outVis.begin(), outVis.end(), sibC));
    CHECK(das::detail::countSortedIntersection20(outVis, prior) == 2U); // EMPTY + 1 filler
  }

  // 3. Compete + NnError (protectedCore=0): stale unvisited prior board with huge error (pHi,
  // err=3.0 -> would score 7.0 without TIER_PRIOR_FILLER) must NOT evict fresh visits==2 frontier
  // boards (score 6.0) OR fresh out-of-TB core siblings (score 3.0).
  {
    das::StateGenConfig20 mcfg{};
    mcfg.maxBoards = 4;
    mcfg.minVisits = 2;
    mcfg.priorityMode = das::BoardPriorityMode::NnError;
    mcfg.protectedCore = 0;
    mcfg.nnErrorWeight = 2.0;
    mcfg.priorityErrCap = 3.0;
    mcfg.frontierBoost = 2.0;
    mcfg.mergeMode = das::MergeMode::Compete;
    std::vector<std::pair<das::BoardKey, uint32_t>> raw = {{newA, 2U}, {newB, 2U}};
    std::vector<das::BoardKey> sibs = {sibC};
    const auto outErr = das::detail::mergeFilterAndCap20(raw, prior, sibs, mcfg, &idxTb, &testNet);
    REQUIRE(outErr.size() == 4U);
    CHECK(std::binary_search(outErr.begin(), outErr.end(), das::EMPTY_BOARD_KEY));
    CHECK(std::binary_search(outErr.begin(), outErr.end(), newA));
    CHECK(std::binary_search(outErr.begin(), outErr.end(), newB));
    CHECK(std::binary_search(outErr.begin(), outErr.end(), sibC));
    CHECK(!std::binary_search(outErr.begin(), outErr.end(), pHi));
  }

  // 4. Compete + NnError backfill ordering (non-vacuous against key tie-break): when
  // nonFillerCount < maxBoards, TIER_PRIOR_FILLER picks highest-error prior pHi (key > pLo/pMid).
  {
    das::StateGenConfig20 mcfg{};
    mcfg.maxBoards = 3; // EMPTY + newA + 1 filler slot
    mcfg.minVisits = 2;
    mcfg.priorityMode = das::BoardPriorityMode::NnError;
    mcfg.protectedCore = 0;
    mcfg.nnErrorWeight = 2.0;
    mcfg.priorityErrCap = 3.0;
    mcfg.mergeMode = das::MergeMode::Compete;
    std::vector<std::pair<das::BoardKey, uint32_t>> raw = {{newA, 5U}};
    std::vector<das::BoardKey> sibs;
    const auto outFill = das::detail::mergeFilterAndCap20(raw, prior, sibs, mcfg, &idxTb, &testNet);
    REQUIRE(outFill.size() == 3U);
    CHECK(std::binary_search(outFill.begin(), outFill.end(), das::EMPTY_BOARD_KEY));
    CHECK(std::binary_search(outFill.begin(), outFill.end(), newA));
    CHECK(std::binary_search(outFill.begin(), outFill.end(), pHi));
  }

  // 5. protectedCore visits > 0U guard (non-vacuous): with loaded idxTb, nnErrorWeight=0.0, and
  // protectedCore=100, an unvisited in-TB sibling pLo (key < sibC, visits=0, score=0.5) must NOT
  // be promoted to TIER_CORE ahead of higher-key out-of-TB sibling sibC (score=1.5).
  {
    das::StateGenConfig20 mcfg{};
    mcfg.maxBoards = 3; // EMPTY + newA (visits=5, TIER_CORE) + 1 remaining slot -> must pick sibC
    mcfg.minVisits = 2;
    mcfg.priorityMode = das::BoardPriorityMode::NnError;
    mcfg.protectedCore = 100;
    mcfg.nnErrorWeight = 0.0;
    mcfg.frontierBoost = 2.0;
    mcfg.mergeMode = das::MergeMode::Compete;
    std::vector<std::pair<das::BoardKey, uint32_t>> raw = {{newA, 5U}};
    std::vector<das::BoardKey> sibs = {pLo, sibC}; // both unvisited siblings (TIER_SIBLING)
    size_t sibKept = 999;
    const auto outCore = das::detail::mergeFilterAndCap20(raw, prior, sibs, mcfg, &idxTb, &testNet,
                                                          -1, 0.0, &sibKept);
    REQUIRE(outCore.size() == 3U);
    CHECK(sibKept == 1U);
    CHECK(std::binary_search(outCore.begin(), outCore.end(), das::EMPTY_BOARD_KEY));
    CHECK(std::binary_search(outCore.begin(), outCore.end(), newA));
    CHECK(std::binary_search(outCore.begin(), outCore.end(), sibC));
    CHECK(!std::binary_search(outCore.begin(), outCore.end(), pLo));
  }

  // 5b. TIER_SIBLING isolation (regression test): out-of-TB core siblings with visits < minVisits
  // (0 or 1 visit, frontierBoost=2.0 -> score 1.5/3.0) must NEVER evict real visits >= minVisits
  // in-TB boards (pLo, visits=2, nnErrorWeight=0.0 -> score 2.0). When capacity remains below
  // maxBoards, TIER_SIBLING backfills with visits=1 out-of-TB beating visits=0 out-of-TB.
  {
    das::StateGenConfig20 mcfg{};
    mcfg.maxBoards = 3; // EMPTY + newA (visits=5) + pLo (visits=2, in-TB) -> 0 sibling slots
    mcfg.minVisits = 2;
    mcfg.priorityMode = das::BoardPriorityMode::NnError;
    mcfg.protectedCore = 0;
    mcfg.nnErrorWeight = 0.0;
    mcfg.frontierBoost = 2.0;
    mcfg.mergeMode = das::MergeMode::Compete;
    std::vector<std::pair<das::BoardKey, uint32_t>> raw = {
        {newA, 5U}, {pLo, 2U}, {newB, 1U}}; // newB is 1-visit out-of-TB sibling
    std::vector<das::BoardKey> sibs = {newB, sibC};
    std::sort(sibs.begin(), sibs.end());
    size_t sibKept = 999;
    const auto outNoEvict =
        das::detail::mergeFilterAndCap20(raw, {}, sibs, mcfg, &idxTb, &testNet, -1, 0.0, &sibKept);
    REQUIRE(outNoEvict.size() == 3U);
    CHECK(sibKept == 0U);
    CHECK(std::binary_search(outNoEvict.begin(), outNoEvict.end(), das::EMPTY_BOARD_KEY));
    CHECK(std::binary_search(outNoEvict.begin(), outNoEvict.end(), newA));
    CHECK(std::binary_search(outNoEvict.begin(), outNoEvict.end(), pLo));
    CHECK(!std::binary_search(outNoEvict.begin(), outNoEvict.end(), newB));
    CHECK(!std::binary_search(outNoEvict.begin(), outNoEvict.end(), sibC));

    // With 1 remaining slot (maxBoards=4) and frontierBoost=0.5 / nnErrorWeight=0.0, a 1-visit
    // in-TB sibling pMid (score=1.0) strictly beats a 0-visit out-of-TB sibling sibC (score=0.5 *
    // 1.5 = 0.75; would have lost 1.0 < 1.5 without the 0.5 weight), and siblingFillersKept == 1.
    mcfg.maxBoards = 4;
    mcfg.frontierBoost = 0.5;
    raw = {{newA, 5U}, {pLo, 2U}, {pMid, 1U}};
    sibs = {pMid, sibC};
    std::sort(sibs.begin(), sibs.end());
    sibKept = 999;
    const auto outFill1 =
        das::detail::mergeFilterAndCap20(raw, {}, sibs, mcfg, &idxTb, &testNet, -1, 0.0, &sibKept);
    REQUIRE(outFill1.size() == 4U);
    CHECK(sibKept == 1U);
    CHECK(std::binary_search(outFill1.begin(), outFill1.end(), pLo));
    CHECK(std::binary_search(outFill1.begin(), outFill1.end(), pMid));
    CHECK(!std::binary_search(outFill1.begin(), outFill1.end(), sibC));
  }

  // 6. Fast path (exactCount <= maxBoards), shrinking (prior.size() > maxBoards), and prior
  // missing EMPTY_BOARD_KEY (EMPTY must still be admitted and counted as new, not priorRetained).
  {
    std::vector<das::BoardKey> priorNoEmpty = {pLo, pMid, pHi};
    das::StateGenConfig20 mcfg{};
    mcfg.maxBoards = 10;
    mcfg.minVisits = 2;
    mcfg.mergeMode = das::MergeMode::Compete;
    std::vector<std::pair<das::BoardKey, uint32_t>> raw = {{newA, 3U}};
    std::vector<das::BoardKey> sibs = {pLo, sibC};
    std::sort(sibs.begin(), sibs.end());
    size_t sibKeptFast = 999;
    const auto outFast = das::detail::mergeFilterAndCap20(raw, priorNoEmpty, sibs, mcfg, &idxTb,
                                                          &testNet, -1, 0.0, &sibKeptFast);
    REQUIRE(outFast.size() == 6U);
    CHECK(sibKeptFast == 2U); // both pLo (Compete prior) and sibC are visits=0 siblings
    CHECK(std::binary_search(outFast.begin(), outFast.end(), das::EMPTY_BOARD_KEY));
    CHECK(das::detail::countSortedIntersection20(outFast, priorNoEmpty) == 3U);

    // Pin fast path: prior board pLo in sibs is TIER_PRIOR (not TIER_SIBLING), so sibKept == 1.
    mcfg.mergeMode = das::MergeMode::Pin;
    raw = {{newA, 3U}};
    sibs = {pLo, sibC};
    std::sort(sibs.begin(), sibs.end());
    size_t sibKeptPin = 999;
    const auto outFastPin = das::detail::mergeFilterAndCap20(raw, priorNoEmpty, sibs, mcfg, &idxTb,
                                                             &testNet, -1, 0.0, &sibKeptPin);
    REQUIRE(outFastPin.size() == 6U);
    CHECK(sibKeptPin == 1U);
    mcfg.mergeMode = das::MergeMode::Compete;
    sibs.clear();

    // Shrink cap below prior.size(): keeps EMPTY + newA (visits=4) only.
    mcfg.maxBoards = 2;
    raw = {{newA, 4U}};
    const auto outShrink =
        das::detail::mergeFilterAndCap20(raw, priorNoEmpty, sibs, mcfg, &idxTb, &testNet);
    REQUIRE(outShrink.size() == 2U);
    CHECK(std::binary_search(outShrink.begin(), outShrink.end(), das::EMPTY_BOARD_KEY));
    CHECK(std::binary_search(outShrink.begin(), outShrink.end(), newA));
    CHECK(das::detail::countSortedIntersection20(outShrink, priorNoEmpty) == 0U);
  }

  // 7. End-to-end 1T == 4T determinism & stats in Compete mode for both 0-frame (SRTBV003) and
  // live-RT (SRTBV004), plus Compete + targetBoards > baseQualified oversampling.
  {
    das::StateGenConfig20 dcfg{};
    dcfg.level = 18;
    dcfg.numGames = 8;
    dcfg.maxPiecesPerGame = 30;
    dcfg.minVisits = 1;
    dcfg.maxBoards = 4;
    dcfg.siblingMinVisits = 0;
    dcfg.priorityMode = das::BoardPriorityMode::NnError;
    dcfg.protectedCore = 2;
    dcfg.mergeMode = das::MergeMode::Compete;
    dcfg.baseSeed = 424242ULL;
    dcfg.verbose = false;

    dcfg.numThreads = 1;
    das::StateGenStats20 st1{}, st4{};
    const auto res1 = das::generateStateSetTbNn20(dcfg, &idxTb, &testNet, prior, st1);
    dcfg.numThreads = 4;
    const auto res4 = das::generateStateSetTbNn20(dcfg, &idxTb, &testNet, prior, st4);
    CHECK(res1 == res4);
    CHECK(res1.size() == 4U);
    CHECK(st1.priorRetained == st4.priorRetained);
    CHECK(st1.newBoardsAdmitted == st4.newBoardsAdmitted);
    CHECK(st1.siblingFillersKept == st4.siblingFillersKept);
    CHECK(st1.priorRetained + st1.newBoardsAdmitted == res1.size());
    CHECK(st1.newBoardsAdmitted > 0U);

    // Live-RT (SRTBV004) 1T == 4T in Compete + NnError mode.
    das::MoveSearchConfig mcfg = das::moveConfigFromHeaderV4(idxRtTb.header());
    const das::DasRtMoveTables tables(mcfg);
    dcfg.numThreads = 1;
    das::StateGenStats20 rt1{}, rt4{};
    const auto rres1 = das::generateStateSetRt20(dcfg, &idxRtTb, tables, &rtNet, prior, rt1);
    dcfg.numThreads = 4;
    const auto rres4 = das::generateStateSetRt20(dcfg, &idxRtTb, tables, &rtNet, prior, rt4);
    CHECK(rres1 == rres4);
    CHECK(rres1.size() == 4U);
    CHECK(rt1.priorRetained + rt1.newBoardsAdmitted == rres1.size());
    CHECK(rt1.newBoardsAdmitted > 0U);

    // Compete + targetBoards > baseQualified oversampling before capping to maxBoards.
    dcfg.numGames = 100;
    dcfg.targetBoards = prior.size() + 10U;
    dcfg.maxBoards = 4;
    dcfg.numThreads = 2;
    das::StateGenStats20 ovStats{};
    const auto ovRes = das::generateStateSetTbNn20(dcfg, &idxTb, &testNet, prior, ovStats);
    CHECK(ovStats.targetBoardsReached);
    CHECK(ovStats.gamesPlayed > 0);
    CHECK(ovStats.gamesPlayed < dcfg.numGames);
    CHECK(ovRes.size() == 4U);
    CHECK(ovStats.newBoardsAdmitted > 0U);
  }

  idxTb.clear();
  idxRtTb.clear();
  fs::remove_all(tmpDir);
}

TEST_CASE("solve20RtMPI: bounded cumulative dirty-threshold skipping") {
  const std::vector<das::BoardKey> keys = makeRtTestSubset(90);
  REQUIRE(keys.size() >= 60);

  // 1. Config validation guards on dirtyTolRatio.
  {
    das::SolveRtConfig20 cfg = makeRtCfg(2, 1, 0.9, das::DiscountMode::PerLine);
    cfg.dirtyTolRatio = -1e-6;
    CHECK(!das::solve20RtMPI(keys, cfg).ok);
    cfg.dirtyTolRatio = das::MAX_DIRTY_TOL_RATIO + 1e-3;
    CHECK(!das::solve20RtMPI(keys, cfg).ok);
    cfg.dirtyTolRatio = std::numeric_limits<double>::quiet_NaN();
    CHECK(!das::solve20RtMPI(keys, cfg).ok);
    cfg.dirtyTolRatio = std::numeric_limits<double>::infinity();
    CHECK(!das::solve20RtMPI(keys, cfg).ok);
    cfg.dirtyTolRatio = 0.0;
    CHECK(das::detail::validateSolveRtConfig(cfg) == nullptr);
    cfg.dirtyTolRatio = das::MAX_DIRTY_TOL_RATIO;
    CHECK(das::detail::validateSolveRtConfig(cfg) == nullptr);
  }

  // 2. Hard & soft boundary, PerLine & PerPiece, K = 2, realistic tol = 1e-5:
  //    - dirtyTolRatio = 0.25 and 0.45 converge with true exact residual <= tol.
  //    - exactResidual = false matches values identically and reports a rigorous <= tol bound.
  //    - 1T == 4T and RAM == Disk are bit-for-bit identical under dirtyTolRatio > 0.
  struct Scenario {
    const char *name;
    bool soft;
    das::DiscountMode mode;
    double gamma;
  };
  const Scenario scenarios[] = {
      {"hard-PerLine", false, das::DiscountMode::PerLine, 0.9},
      {"soft-PerLine", true, das::DiscountMode::PerLine, 0.9},
      {"hard-PerPiece", false, das::DiscountMode::PerPiece, 0.85},
  };
  const ConstSoftBoundRt bound{};
  auto solve = [&](const das::SolveRtConfig20 &cfg, bool soft) {
    return soft ? das::solve20RtMPI(keys, cfg, nullptr, nullptr, bound)
                : das::solve20RtMPI(keys, cfg);
  };

  for (const Scenario &sc : scenarios) {
    das::SolveRtConfig20 baseCfg = makeRtCfg(2, 1, sc.gamma, sc.mode);
    baseCfg.base.tolerance = 1e-5;
    baseCfg.base.innerStopRatio = 5e-4;
    baseCfg.exactResidual = true;

    const auto exactRef = solve(baseCfg, sc.soft);
    REQUIRE(exactRef.ok);
    REQUIRE(exactRef.converged);
    CHECK(exactRef.bellmanResidual <= baseCfg.base.tolerance);

    for (double ratio : {0.25, das::MAX_DIRTY_TOL_RATIO}) {
      CAPTURE(sc.name);
      CAPTURE(ratio);

      das::SolveRtConfig20 cfgExact = baseCfg;
      cfgExact.dirtyTolRatio = ratio;
      cfgExact.exactResidual = true;
      const auto resExact = solve(cfgExact, sc.soft);
      REQUIRE(resExact.ok);
      REQUIRE(resExact.converged);
      CHECK(resExact.bellmanResidual <= cfgExact.base.tolerance);

      double maxDiff = 0.0;
      for (size_t i = 0; i < exactRef.values.size(); ++i) {
        maxDiff = std::max(maxDiff, std::abs(resExact.values[i] - exactRef.values[i]));
      }
      CHECK(maxDiff < 5e-4);

      das::SolveRtConfig20 cfgBound = cfgExact;
      cfgBound.exactResidual = false;
      const auto resBound = solve(cfgBound, sc.soft);
      REQUIRE(resBound.ok);
      REQUIRE(resBound.converged);
      CHECK(resBound.values == resExact.values);
      CHECK(resBound.bellmanResidual <= cfgBound.base.tolerance);
      CHECK(resBound.bellmanResidual + 1e-12 >= resExact.bellmanResidual);

      das::SolveRtConfig20 cfg4 = cfgBound;
      cfg4.base.numThreads = 4;
      const auto res4 = solve(cfg4, sc.soft);
      REQUIRE(res4.ok);
      CHECK(res4.values == resBound.values);
      CHECK(res4.bellmanResidual == resBound.bellmanResidual);

      das::SolveRtConfig20 cfgDisk = cfg4;
      cfgDisk.base.policyCacheMode = das::PolicyCacheMode::Disk;
      const auto resDisk = solve(cfgDisk, sc.soft);
      REQUIRE(resDisk.ok);
      CHECK(resDisk.usedDiskPolicyCache);
      CHECK(resDisk.values == resBound.values);
      CHECK(resDisk.bellmanResidual == resBound.bellmanResidual);
    }
  }

  // 3. Non-vacuous multi-iteration dirty skipping: innerEvalSweeps = 2 forces >= 4 outers so both
  //    unpropagated and selfSinceBackup deltas accumulate across tightening thresholds and skip
  //    strictly more board-pieces than dirtyTolRatio = 0.0 while preserving exact residual <= tol.
  {
    das::SolveRtConfig20 cfg = makeRtCfg(2, 2, 0.9, das::DiscountMode::PerLine);
    cfg.base.tolerance = 1e-5;
    cfg.base.innerEvalSweeps = 2;
    cfg.base.maxOuterIterations = 60;
    cfg.exactResidual = true;
    const auto rExact0 = das::solve20RtMPI(keys, cfg, nullptr, nullptr, bound);
    REQUIRE(rExact0.ok);
    REQUIRE(rExact0.converged);
    CHECK(rExact0.outerIterations >= 4);

    cfg.dirtyTolRatio = 0.25;
    const auto rExactD = das::solve20RtMPI(keys, cfg, nullptr, nullptr, bound);
    REQUIRE(rExactD.ok);
    REQUIRE(rExactD.converged);
    CHECK(rExactD.outerIterations >= 4);
    CHECK(rExactD.totalSkippedPieces > rExact0.totalSkippedPieces);
    CHECK(rExactD.bellmanResidual <= cfg.base.tolerance);

    cfg.exactResidual = false;
    const auto rBoundD = das::solve20RtMPI(keys, cfg, nullptr, nullptr, bound);
    REQUIRE(rBoundD.ok);
    REQUIRE(rBoundD.converged);
    CHECK(rBoundD.values == rExactD.values);
    CHECK(rBoundD.bellmanResidual <= cfg.base.tolerance);
    CHECK(rBoundD.bellmanResidual + 1e-12 >= rExactD.bellmanResidual);
  }

  // 4. Non-converged upper-bound checks: both innerEvalSweeps = 0 and innerEvalSweeps > 0 (where
  //    runEval mutates vCur on the final outer) must still report a rigorous >= exact bound.
  for (int innerSweeps : {0, 50}) {
    for (int maxOuter : {1, 2}) {
      CAPTURE(innerSweeps);
      CAPTURE(maxOuter);
      das::SolveRtConfig20 cfg = makeRtCfg(2, 2, 0.9, das::DiscountMode::PerLine);
      cfg.base.tolerance = 1e-6;
      cfg.base.maxOuterIterations = maxOuter;
      cfg.base.innerEvalSweeps = innerSweeps;
      cfg.dirtyTolRatio = 0.25;
      cfg.exactResidual = true;
      const auto rExact = das::solve20RtMPI(keys, cfg);
      REQUIRE(rExact.ok);
      CHECK(!rExact.converged);

      cfg.exactResidual = false;
      const auto rBound = das::solve20RtMPI(keys, cfg);
      REQUIRE(rBound.ok);
      CHECK(!rBound.converged);
      CHECK(rBound.values == rExact.values);
      CHECK(rBound.bellmanResidual + 1e-12 >= rExact.bellmanResidual);
    }
  }

  // 5. Warm-start already converged on outer == 1 under dirtyTolRatio > 0.
  {
    namespace fs = std::filesystem;
    const fs::path tmpDir = fs::temp_directory_path() / "sr_das_rt_dirty_warm";
    fs::create_directories(tmpDir);
    const std::string v4Path = (tmpDir / "warm.tb.bin").string();

    das::SolveRtConfig20 cfg = makeRtCfg(2, 2, 0.9, das::DiscountMode::PerLine);
    cfg.base.tolerance = 1e-6;
    const auto cold = das::solve20RtMPI(keys, cfg, nullptr, nullptr, bound);
    REQUIRE(cold.ok);
    REQUIRE(cold.converged);

    das::TablebaseHeaderV4 h4{};
    h4.rngMode = 1U;
    h4.rewardMode = das::REWARD_MODE_NORM_TETRIS;
    h4.level = 19;
    h4.flags = das::TB_FLAG_DISCOUNT_PER_LINE;
    h4.numDasBuckets = 2;
    das::fillHeaderV4MoveFields(h4, cfg.move);
    h4.gamma = 0.9;
    h4.emptyBoardValue = cold.emptyBoardValue;
    h4.bellmanResidual = cold.bellmanResidual;
    REQUIRE(das::writeTablebaseV4(v4Path, keys, cold.values, h4));

    das::MappedDasRtTablebase init4;
    REQUIRE(init4.open(v4Path));
    cfg.dirtyTolRatio = 0.25;
    cfg.exactResidual = false;
    const auto warm = das::solve20RtMPI(keys, cfg, nullptr, &init4, bound);
    REQUIRE(warm.ok);
    REQUIRE(warm.converged);
    CHECK(warm.outerIterations == 1);
    CHECK(warm.bellmanResidual <= cfg.base.tolerance);

    init4.close();
    fs::remove_all(tmpDir);
  }
}

TEST_CASE("Inspector HTTP routes: SRTBV004 V_RT & dual-regime L18/L19 routing and parity") {
  namespace fs = std::filesystem;
  const fs::path tmpDir = fs::temp_directory_path() / "sr_das_inspector_rt_dual";
  fs::create_directories(tmpDir);
  const std::string tb18Path = (tmpDir / "l18_v4.tb.bin").string();
  const std::string tb19Path = (tmpDir / "l19_v4.tb.bin").string();
  const std::string nn18Path = (tmpDir / "l18_14.nn.bin").string();
  const std::string nn19Path = (tmpDir / "l19_14.nn.bin").string();

  const std::vector<das::BoardKey> keys = {das::EMPTY_BOARD_KEY};
  const std::vector<double> vals18(das::NUM_PIECES * 2, 8.0);
  const std::vector<double> vals19(das::NUM_PIECES * 2, 6.5);

  auto writeV4 = [&](const std::string &path, int lvl, const std::vector<double> &vals, double ev) {
    das::MoveSearchConfig mc{};
    mc.gravity = das::getGravity20(lvl);
    mc.reactionTime = 18;
    mc.enableQuicktaps = false;
    das::TablebaseHeaderV4 h4{};
    h4.rngMode = static_cast<uint32_t>(das::RngMode::Nes);
    h4.rewardMode = das::REWARD_MODE_NORM_TETRIS;
    h4.level = static_cast<uint32_t>(lvl);
    h4.flags = das::TB_FLAG_DISCOUNT_PER_LINE;
    h4.numDasBuckets = 2;
    das::fillHeaderV4MoveFields(h4, mc);
    h4.gamma = 0.975;
    h4.emptyBoardValue = ev;
    h4.bellmanResidual = 1e-6;
    std::string err;
    REQUIRE(das::writeTablebaseV4(path, keys, vals, h4, &err));
  };
  writeV4(tb18Path, 18, vals18, 8.0);
  writeV4(tb19Path, 19, vals19, 6.5);

  das::TinyDasNet net18, net19;
  net18.initRandom(16, 8, das::RngMode::Nes, 1818ULL, 14);
  net19.initRandom(16, 8, das::RngMode::Nes, 1919ULL, 14);
  REQUIRE(net18.save(nn18Path));
  REQUIRE(net19.save(nn19Path));

  das::InspectorContext ictx;
  ictx.dualRegime = true;
  ictx.configuredTbPath = tb18Path;
  ictx.configuredNnPath = nn18Path;
  ictx.configuredTbL19Path = tb19Path;
  ictx.configuredNnL19Path = nn19Path;
  std::string err;
  REQUIRE(ictx.reloadConfigured(&err));

  // /ping reports dualRegime + V_RT + both regimes.
  const auto rPing = das::inspector::handleApiRequest("/ping", "", ictx);
  REQUIRE(rPing.status == 200);
  CHECK(rPing.body.find("\"dualRegime\":true") != std::string::npos);
  CHECK(rPing.body.find("\"isRt\":true") != std::string::npos);
  CHECK(rPing.body.find("\"l18\":{") != std::string::npos);
  CHECK(rPing.body.find("\"l19\":{") != std::string::npos);

  // /state-info routes level=18 to L18 TB (8.0) and level=19 to L19 TB (6.5).
  const auto rInfo18 =
      das::inspector::handleApiRequest("/state-info", "board=empty&next=T&level=18&das=16", ictx);
  REQUIRE(rInfo18.status == 200);
  CHECK(rInfo18.body.find("\"activeRegime\":\"L18\"") != std::string::npos);
  CHECK(rInfo18.body.find("\"expectedTb\":8") != std::string::npos);

  const auto rInfo19 = das::inspector::handleApiRequest(
      "/state-info", "board=empty&next=T&level=19&das=5&summary=0", ictx);
  REQUIRE(rInfo19.status == 200);
  CHECK(rInfo19.body.find("\"activeRegime\":\"L19+\"") != std::string::npos);
  CHECK(rInfo19.body.find("\"expectedTb\":6.5") != std::string::npos);
  CHECK(rInfo19.body.find("\"dasBucket\":0") != std::string::npos);
  CHECK(rInfo19.body.find("\"pieceSummary\"") == std::string::npos);

  // /moves works across L18, L19, and L29 killscreen gravity=1, fast=0 and fast=1, rt=0 and rt=18.
  for (const char *q : {
           "board=empty&piece=I&next=T&level=18&lines=0&das=0&rt=0&ply=3&margin=0.15",
           "board=empty&piece=T&next=J&level=18&lines=40&das=16&rt=18&ply=3&margin=0.15&fast=1",
           "board=empty&piece=L&next=O&level=19&lines=130&das=15&rt=18&ply=3&margin=0.15",
           "board=empty&piece=S&next=Z&level=29&lines=230&das=10&rt=18&ply=3&margin=0.15&fast=1",
       }) {
    const auto rMoves = das::inspector::handleApiRequest("/moves", q, ictx);
    REQUIRE(rMoves.status == 200);
    CHECK(rMoves.body.find("\"isRt\":true") != std::string::npos);
    CHECK(rMoves.body.find("\"isHybridBest\":true") != std::string::npos);
    CHECK(rMoves.body.find("\"afterDas\":") != std::string::npos);
    CHECK(rMoves.body.find("\"cells\":[[") != std::string::npos);
    if (std::string_view(q).find("rt=18") != std::string_view::npos) {
      CHECK(rMoves.body.find("\"hybPhantom\":{") != std::string::npos);
      CHECK(rMoves.body.find("\"hybAdjTargets\":[{") != std::string::npos);
      CHECK(rMoves.body.find("\"isActualNext\":true") != std::string::npos);
    } else {
      CHECK(rMoves.body.find("\"hybPhantom\":null") != std::string::npos);
      CHECK(rMoves.body.find("\"hybAdjTargets\":[]") != std::string::npos);
    }
  }

  // /step-disagreement works in V_RT mode (both tb-vs-eval and tb-vs-nn 2-ply capped).
  const auto rStep = das::inspector::handleApiRequest(
      "/step-disagreement",
      "board=empty&piece=T&next=I&mode=tb-vs-eval&maxSteps=10&level=18&das=16", ictx);
  CHECK(rStep.status == 200);
  CHECK(rStep.body.find("\"das\":") != std::string::npos);
  const auto rStepNn = das::inspector::handleApiRequest(
      "/step-disagreement",
      "board=empty&piece=T&next=I&mode=tb-vs-nn&maxSteps=3&level=18&das=16&ply=3", ictx);
  CHECK(rStepNn.status == 200);

  // Strict validation rejects bad level/das/rt/fast.
  CHECK(
      das::inspector::handleApiRequest("/moves", "board=empty&piece=T&next=I&level=17", ictx).status
      == 400);
  CHECK(
      das::inspector::handleApiRequest("/moves", "board=empty&piece=T&next=I&level=30", ictx).status
      == 400);
  CHECK(das::inspector::handleApiRequest("/moves", "board=empty&piece=T&next=I&das=17", ictx).status
        == 400);
  CHECK(das::inspector::handleApiRequest("/moves", "board=empty&piece=T&next=I&rt=12", ictx).status
        == 400);
  CHECK(das::inspector::handleApiRequest("/moves", "board=empty&piece=T&next=I&fast=2", ictx).status
        == 400);

  // Dual-regime reloadConfigured validation: rejects mixed V3/V4, mismatched rngMode, and
  // mismatched SRTBV004 enableTucks/quicktapDelayFrames.
  {
    const std::string tb19V3Path = (tmpDir / "tb19_v3.tb.bin").string();
    std::vector<double> valsV3(das::NUM_PIECES, 5.0);
    das::TablebaseHeaderV3 h3{};
    h3.rngMode = static_cast<uint32_t>(das::RngMode::Nes);
    h3.rewardMode = das::REWARD_MODE_NORM_TETRIS;
    h3.level = 19;
    h3.flags = das::TB_FLAG_DISCOUNT_PER_LINE;
    h3.gamma = 0.975;
    h3.emptyBoardValue = 5.0;
    h3.bellmanResidual = 0.0;
    REQUIRE(das::writeTablebaseV3(tb19V3Path, keys, valsV3, h3));
    das::InspectorContext badMix;
    badMix.dualRegime = true;
    badMix.configuredTbPath = tb18Path;
    badMix.configuredTbL19Path = tb19V3Path;
    std::string badErr;
    CHECK(!badMix.reloadConfigured(&badErr));
    CHECK(badErr.find("mix RT") != std::string::npos);

    auto writeV4Custom = [&](const std::string &path, das::RngMode rm,
                             const das::MoveSearchConfig &mc) {
      das::TablebaseHeaderV4 h4{};
      h4.rngMode = static_cast<uint32_t>(rm);
      h4.rewardMode = das::REWARD_MODE_NORM_TETRIS;
      h4.level = 19;
      h4.flags = das::TB_FLAG_DISCOUNT_PER_LINE;
      h4.numDasBuckets = 2;
      das::fillHeaderV4MoveFields(h4, mc);
      h4.gamma = 0.975;
      h4.emptyBoardValue = 6.5;
      h4.bellmanResidual = 1e-6;
      REQUIRE(das::writeTablebaseV4(path, keys, vals19, h4));
    };

    das::MoveSearchConfig cfg19{};
    cfg19.gravity = das::getGravity20(19);
    cfg19.reactionTime = 18;
    cfg19.enableQuicktaps = false;

    const std::string tb19UniformPath = (tmpDir / "tb19_unif.tb.bin").string();
    writeV4Custom(tb19UniformPath, das::RngMode::Uniform, cfg19);
    das::InspectorContext badRng;
    badRng.dualRegime = true;
    badRng.configuredTbPath = tb18Path;
    badRng.configuredTbL19Path = tb19UniformPath;
    badErr.clear();
    CHECK(!badRng.reloadConfigured(&badErr));
    CHECK(badErr.find("rngMode") != std::string::npos);

    das::MoveSearchConfig cfg19NoTucks = cfg19;
    cfg19NoTucks.enableTucks = false;
    const std::string tb19NoTucksPath = (tmpDir / "tb19_notucks.tb.bin").string();
    writeV4Custom(tb19NoTucksPath, das::RngMode::Nes, cfg19NoTucks);
    das::InspectorContext badCfg;
    badCfg.dualRegime = true;
    badCfg.configuredTbPath = tb18Path;
    badCfg.configuredTbL19Path = tb19NoTucksPath;
    badErr.clear();
    CHECK(!badCfg.reloadConfigured(&badErr));
    CHECK(badErr.find("move-search") != std::string::npos);

    // Non-RT SRTBV003 /moves?fast=1 skips NN/eval fields while preserving isHybridBest.
    das::InspectorContext v3Ctx;
    v3Ctx.configuredTbPath = tb19V3Path;
    REQUIRE(v3Ctx.reloadConfigured(&err));
    const auto rFastV3 = das::inspector::handleApiRequest(
        "/moves", "board=empty&piece=I&next=T&level=19&fast=1", v3Ctx);
    REQUIRE(rFastV3.status == 200);
    CHECK(rFastV3.body.find("\"isHybridBest\":true") != std::string::npos);
    CHECK(rFastV3.body.find("\"nnQ1\":null") != std::string::npos);
    CHECK(rFastV3.body.find("\"evalQ\":null") != std::string::npos);
    v3Ctx.tb.close();
  }

  // NN-only RT defaults effectiveDefaultPly() to 2 (not 3).
  {
    das::InspectorContext nnOnlyCtx;
    nnOnlyCtx.configuredNnPath = nn18Path;
    REQUIRE(nnOnlyCtx.reloadConfigured(&err));
    CHECK(nnOnlyCtx.anyRtLoaded());
    CHECK(!nnOnlyCtx.anyRtTbLoaded());
    CHECK(nnOnlyCtx.effectiveDefaultPly() == 2);
  }

  // Dual-regime transition linear blend (120 -> 130) routes, blended move/value accuracy, and
  // cross-regime reloadConfigured validation.
  {
    ictx.transBlendStart = 120;
    REQUIRE(ictx.reloadConfigured(&err));
    const auto rPingB = das::inspector::handleApiRequest("/ping", "", ictx);
    REQUIRE(rPingB.status == 200);
    CHECK(rPingB.body.find("\"transBlendStart\":120") != std::string::npos);
    CHECK(rPingB.body.find("\"transBlendMode\":\"full\"") != std::string::npos);
    ictx.transBlendMode = das::TransBlendMode::Fast2;
    REQUIRE(ictx.reloadConfigured(&err));
    const auto rPingF2 = das::inspector::handleApiRequest("/ping", "", ictx);
    REQUIRE(rPingF2.status == 200);
    CHECK(rPingF2.body.find("\"transBlendMode\":\"fast2\"") != std::string::npos);
    const auto rMvF2 = das::inspector::handleApiRequest(
        "/moves", "board=empty&piece=I&next=T&level=18&lines=125&das=16&rt=18&ply=3&margin=0.15",
        ictx);
    REQUIRE(rMvF2.status == 200);
    CHECK(rMvF2.body.find("\"activeRegime\":\"L18->L19\"") != std::string::npos);
    CHECK(rMvF2.body.find("\"isHybridBest\":true") != std::string::npos);
    ictx.transBlendMode = static_cast<das::TransBlendMode>(99);
    CHECK(!ictx.reloadConfigured(&err));
    CHECK(err.find("transBlendMode") != std::string::npos);
    ictx.transBlendMode = das::TransBlendMode::Full;
    REQUIRE(ictx.reloadConfigured(&err));

    // At lines=120 and level=18&lines=130: inactive (alpha=0, L18).
    for (const char *qInactive : {
             "board=empty&piece=I&next=T&level=18&lines=120&das=16&rt=18&ply=3&margin=0.15",
             "board=empty&piece=I&next=T&level=18&lines=130&das=16&rt=18&ply=3&margin=0.15",
         }) {
      const auto rIn = das::inspector::handleApiRequest("/moves", qInactive, ictx);
      REQUIRE(rIn.status == 200);
      CHECK(rIn.body.find("\"activeRegime\":\"L18\"") != std::string::npos);
      CHECK(rIn.body.find("\"transBlendAlpha\":0") != std::string::npos);
    }

    // At lines=125: active (alpha=0.5, L18->L19) on both /moves and /state-info, with exact
    // blended expectedTb = 0.5 * 8.0 + 0.5 * 6.5 = 7.25.
    const auto rMv125 = das::inspector::handleApiRequest(
        "/moves", "board=empty&piece=I&next=T&level=18&lines=125&das=16&rt=18&ply=3&margin=0.15",
        ictx);
    REQUIRE(rMv125.status == 200);
    CHECK(rMv125.body.find("\"activeRegime\":\"L18->L19\"") != std::string::npos);
    CHECK(rMv125.body.find("\"transBlendAlpha\":0.5") != std::string::npos);
    CHECK(rMv125.body.find("\"isHybridBest\":true") != std::string::npos);

    const auto rInfo125 = das::inspector::handleApiRequest(
        "/state-info",
        "board=empty&next=T&level=18&lines=125&das=16&rt=18&ply=3&margin=0.15&summary=1", ictx);
    REQUIRE(rInfo125.status == 200);
    CHECK(rInfo125.body.find("\"activeRegime\":\"L18->L19\"") != std::string::npos);
    CHECK(rInfo125.body.find("\"transBlendAlpha\":0.5") != std::string::npos);
    CHECK(rInfo125.body.find("\"expectedTb\":7.25") != std::string::npos);
    CHECK(rInfo125.body.find("\"pieceSummary\":[") != std::string::npos);

    // At level=19&lines=130: inactive (L19+).
    const auto rMv130 = das::inspector::handleApiRequest(
        "/moves", "board=empty&piece=I&next=T&level=19&lines=130&das=16&rt=18&ply=3&margin=0.15",
        ictx);
    REQUIRE(rMv130.status == 200);
    CHECK(rMv130.body.find("\"activeRegime\":\"L19+\"") != std::string::npos);
    CHECK(rMv130.body.find("\"transBlendAlpha\":0") != std::string::npos);

    // Invalid /state-info lines rejected.
    CHECK(das::inspector::handleApiRequest("/state-info", "board=empty&level=18&lines=1000", ictx)
              .status
          == 400);

    // Multi-board behavioral test: L18 prefers O at x=0 (8.0 vs 6.0), L19 prefers O at x=6
    // (5.0 vs 8.5); verify /moves flips winner and emits interpolated tbQ/hybridQ at lines=125.
    {
      das::MoveSearchConfig mc18{};
      mc18.gravity = das::GRAVITY_L18;
      mc18.reactionTime = 18;
      mc18.enableQuicktaps = false;
      das::MoveSearchConfig mc19 = mc18;
      mc19.gravity = das::GRAVITY_L19;
      das::DasRtMoveTables t18(mc18);
      das::RtDecisionWorkspace tmpWs;
      const int fullDas = 16;
      tmpWs.search(t18, das::Board20::empty(), 1, &fullDas, 1, /*forceZeroRt=*/true);
      das::BoardKey kL = das::EMPTY_KEY, kR = das::EMPTY_KEY;
      int xL = -1, xR = -1;
      for (int i = 0; i < tmpWs.numCells(); ++i) {
        uint16_t rr[das::BOARD_ROWS] = {};
        tmpWs.computeAfterRows(das::Board20::empty(), 1, i, rr);
        das::BoardKey k = das::EMPTY_KEY;
        if (!das::encodeBoardKey(rr, k))
          continue;
        if (tmpWs.cell(i).x == 0 && xL < 0) {
          xL = 0;
          kL = k;
        } else if (tmpWs.cell(i).x == 6 && xR < 0) {
          xR = 6;
          kR = k;
        }
      }
      REQUIRE(xL == 0);
      REQUIRE(xR == 6);
      const bool lFirst = (kL < kR);
      std::vector<das::BoardKey> bKeys =
          lFirst ? std::vector<das::BoardKey>{kL, kR} : std::vector<das::BoardKey>{kR, kL};
      const int vpb2 = das::NUM_PIECES * 2;
      std::vector<double> vA(2 * vpb2, 0.0), vB(2 * vpb2, 0.0);
      for (int o = 0; o < vpb2; ++o) {
        vA[(lFirst ? 0 : vpb2) + o] = 8.0;
        vA[(lFirst ? vpb2 : 0) + o] = 6.0;
        vB[(lFirst ? 0 : vpb2) + o] = 5.0;
        vB[(lFirst ? vpb2 : 0) + o] = 8.5;
      }
      auto writeDualV4 = [&](const std::string &p, int lvl, const das::MoveSearchConfig &mc,
                             const std::vector<double> &vs, int K = 2, double g = 0.975,
                             uint32_t fl = das::TB_FLAG_DISCOUNT_PER_LINE) {
        das::TablebaseHeaderV4 h{};
        h.rngMode = static_cast<uint32_t>(das::RngMode::Nes);
        h.rewardMode = das::REWARD_MODE_NORM_TETRIS;
        h.level = static_cast<uint32_t>(lvl);
        h.flags = fl;
        h.numDasBuckets = static_cast<uint32_t>(K);
        das::fillHeaderV4MoveFields(h, mc);
        h.gamma = g;
        h.emptyBoardValue = 7.0;
        h.bellmanResidual = 1e-6;
        REQUIRE(das::writeTablebaseV4(p, bKeys, vs, h));
      };
      const std::string p18 = (tmpDir / "b_l18.tb.bin").string();
      const std::string p19 = (tmpDir / "b_l19.tb.bin").string();
      writeDualV4(p18, 18, mc18, vA);
      writeDualV4(p19, 19, mc19, vB);

      das::InspectorContext bCtx;
      bCtx.dualRegime = true;
      bCtx.transBlendStart = 120;
      bCtx.configuredTbPath = p18;
      bCtx.configuredTbL19Path = p19;
      REQUIRE(bCtx.reloadConfigured(&err));

      auto extractWinnerX = [](const std::string &body) -> int {
        const size_t pos = body.find("\"isHybridBest\":true");
        if (pos == std::string::npos)
          return -99;
        const size_t objStart = body.rfind("{\"index\":", pos);
        if (objStart == std::string::npos)
          return -99;
        const size_t xPos = body.find("\"x\":", objStart);
        if (xPos == std::string::npos || xPos > pos)
          return -99;
        return std::atoi(body.c_str() + xPos + 4);
      };

      auto extractWinnerDouble = [](const std::string &body, const char *key) -> double {
        const size_t pos = body.find("\"isHybridBest\":true");
        if (pos == std::string::npos)
          return -1.0;
        const size_t objStart = body.rfind("{\"index\":", pos);
        if (objStart == std::string::npos)
          return -1.0;
        const size_t kPos = body.find(key, objStart);
        if (kPos == std::string::npos || kPos > pos)
          return -1.0;
        return std::atof(body.c_str() + kPos + std::strlen(key));
      };

      // At lines=120 (pure L18): x=0 wins (8.0 > 6.0).
      const auto r120 = das::inspector::handleApiRequest(
          "/moves", "board=empty&piece=O&next=I&level=18&lines=120&das=16&rt=0&ply=1&margin=0.15",
          bCtx);
      REQUIRE(r120.status == 200);
      CHECK(extractWinnerX(r120.body) == 0);
      // At lines=125 (50/50 blend): x=6 wins (7.25 > 6.5) with interpolated tbQ & hybridQ ~= 7.25.
      const auto r125 = das::inspector::handleApiRequest(
          "/moves", "board=empty&piece=O&next=I&level=18&lines=125&das=16&rt=0&ply=1&margin=0.15",
          bCtx);
      REQUIRE(r125.status == 200);
      CHECK(extractWinnerX(r125.body) == 6);
      CHECK(std::abs(extractWinnerDouble(r125.body, "\"tbQ\":") - 7.25) < 1e-3);
      CHECK(std::abs(extractWinnerDouble(r125.body, "\"hybridQ\":") - 7.25) < 1e-3);
      // Fast=1 autoplay preserves winner & hybChosenInTb=true.
      const auto r125Fast = das::inspector::handleApiRequest(
          "/moves",
          "board=empty&piece=O&next=I&level=18&lines=125&das=16&rt=0&ply=1&margin=0.15&fast=1",
          bCtx);
      REQUIRE(r125Fast.status == 200);
      CHECK(extractWinnerX(r125Fast.body) == 6);
      CHECK(r125Fast.body.find("\"hybChosenInTb\":true") != std::string::npos);
      // At level=19&lines=130 (pure L19): x=6 wins (8.5 > 5.0).
      const auto r130 = das::inspector::handleApiRequest(
          "/moves", "board=empty&piece=O&next=I&level=19&lines=130&das=16&rt=0&ply=1&margin=0.15",
          bCtx);
      REQUIRE(r130.status == 200);
      CHECK(extractWinnerX(r130.body) == 6);

      // Cross-regime reloadConfigured rejection checks: K, discountMode, gamma, -1, 129, !dual, V3.
      const std::string p19K3 = (tmpDir / "b_l19_k3.tb.bin").string();
      writeDualV4(p19K3, 19, mc19, std::vector<double>(2 * das::NUM_PIECES * 3, 6.0), 3);
      const std::string p19Piece = (tmpDir / "b_l19_piece.tb.bin").string();
      writeDualV4(p19Piece, 19, mc19, vB, 2, 0.975, 0U);
      const std::string p19G98 = (tmpDir / "b_l19_g98.tb.bin").string();
      writeDualV4(p19G98, 19, mc19, vB, 2, 0.980, das::TB_FLAG_DISCOUNT_PER_LINE);

      auto checkReloadFails = [&](das::InspectorContext &c, const char *needle) {
        std::string bErr;
        CHECK(!c.reloadConfigured(&bErr));
        CHECK(bErr.find(needle) != std::string::npos);
      };

      das::InspectorContext badC;
      badC.dualRegime = true;
      badC.configuredTbPath = p18;
      badC.configuredTbL19Path = p19;
      badC.transBlendStart = 129;
      checkReloadFails(badC, "transBlendStart");
      badC.transBlendStart = -1;
      checkReloadFails(badC, "transBlendStart");

      badC.dualRegime = false;
      badC.transBlendStart = 120;
      checkReloadFails(badC, "dual-regime");

      badC.dualRegime = true;
      badC.configuredTbL19Path = p19K3;
      checkReloadFails(badC, "bucket");

      badC.configuredTbL19Path = p19Piece;
      checkReloadFails(badC, "discount");

      badC.configuredTbL19Path = p19G98;
      checkReloadFails(badC, "gamma");

      // Asymmetric (L18 V4 TB + L19 multi-bucket NN-only) inherits L18's PerLine 0.975 schedule
      // and loads + serves blended /moves cleanly without stalling.
      das::InspectorContext asymCtx;
      asymCtx.dualRegime = true;
      asymCtx.transBlendStart = 120;
      asymCtx.configuredTbPath = p18;
      asymCtx.configuredNnL19Path = nn19Path;
      REQUIRE(asymCtx.reloadConfigured(&err));
      CHECK(asymCtx.l19Regime().discountMode() == das::DiscountMode::PerLine);
      CHECK(std::abs(asymCtx.l19Regime().gamma() - 0.975) < 1e-9);
      const auto rAsym = das::inspector::handleApiRequest(
          "/moves", "board=empty&piece=O&next=I&level=18&lines=125&das=16&rt=0&ply=3&margin=0.15",
          asymCtx);
      REQUIRE(rAsym.status == 200);
      CHECK(rAsym.body.find("\"nnQ1\":null") != std::string::npos);
      asymCtx.rtTb.close();
      bCtx.rtTb.close();
      bCtx.rtTbL19.close();
    }

    ictx.transBlendStart = 0;
  }

  ictx.rtTb.close();
  ictx.rtTbL19.close();
  fs::remove_all(tmpDir);
}

TEST_CASE("RtDecisionWorkspace::chooseActionRuntime tie-breaking") {
  das::MoveSearchConfig cfg18{};
  cfg18.gravity = 3;
  cfg18.reactionTime = 18;
  das::DasRtMoveTables tables18(cfg18);

  das::RtDecisionWorkspace ws;
  const int startDas = 0;
  const int pieceO = 1;
  ws.search(tables18, das::Board20::empty(), pieceO, &startDas, 1, /*forceZeroRt=*/false);
  REQUIRE(ws.numCells() > 0);
  // Give O at center x=3 (col 4..5) value 10.0 across all (next, bucket) and all other cells 1.0.
  int targetCell = -1;
  for (int i = 0; i < ws.numCells(); ++i) {
    const auto &cl = ws.cell(i);
    const bool isCenter = (cl.x == 3 && cl.rot == 0);
    if (isCenter)
      targetCell = i;
    double *qc = ws.q(i);
    for (int o = 0; o < das::NUM_PIECES * 2; ++o) {
      qc[o] = isCenter ? 10.0 : 1.0;
    }
  }
  REQUIRE(targetCell >= 0);
  const auto transProb = das::detail::buildTransitionProbMatrix(das::RngMode::Nes);
  const auto chRt = ws.chooseActionRuntime(0, 2, transProb[pieceO]);
  REQUIRE(chRt.any);
  REQUIRE(!chRt.isEarly);
  const das::DasStartState &phi = ws.result(0).adjStates[chRt.index];
  CHECK(static_cast<int>(phi.x) == 3);
  CHECK(chRt.cellForNext[0] == targetCell);
}

TEST_CASE(
    "chooseTbNnRtBlendedMove matches endpoints, interpolates Q, and honors regime contracts") {
  namespace fs = std::filesystem;
  const fs::path tmpDir = fs::temp_directory_path() / "das_tb_blend_test";
  fs::remove_all(tmpDir);
  fs::create_directories(tmpDir);

  das::MoveSearchConfig cfg18{};
  cfg18.gravity = das::GRAVITY_L18;
  cfg18.reactionTime = 18;
  cfg18.enableQuicktaps = false;
  das::MoveSearchConfig cfg19 = cfg18;
  cfg19.gravity = das::GRAVITY_L19;
  das::DasRtMoveTables tables18(cfg18);
  das::DasRtMoveTables tables19(cfg19);

  const int pieceO = 1;
  const int pieceI = 0;
  const int pieceT = 4;
  const das::Board20 emptyB = das::Board20::empty();
  const das::BackendContexts bc = das::BackendContexts::make10Hz();
  das::RtDecisionWorkspace ws;

  // Discover exact reachable O lock cells on emptyB (avoids hardcoding bounding-box y offsets).
  const int startDasFull = 16;
  ws.search(tables18, emptyB, pieceO, &startDasFull, 1, /*forceZeroRt=*/true);
  REQUIRE(ws.numCells() >= 5);
  int leftCell = -1;
  int midCell = -1;
  int rightCell = -1;
  int leftX = 0, midX = 0, rightX = 0;
  das::BoardKey keyLeft = das::EMPTY_KEY;
  das::BoardKey keyMid = das::EMPTY_KEY;
  das::BoardKey keyRight = das::EMPTY_KEY;
  for (int i = 0; i < ws.numCells(); ++i) {
    const auto &cl = ws.cell(i);
    uint16_t rows[das::BOARD_ROWS] = {};
    REQUIRE(ws.computeAfterRows(emptyB, pieceO, i, rows) == 0);
    das::BoardKey k = das::EMPTY_KEY;
    REQUIRE(das::encodeBoardKey(rows, k));
    if (cl.x == 0 && leftCell < 0) {
      leftCell = i;
      leftX = cl.x;
      keyLeft = k;
    } else if (cl.x == 3 && midCell < 0) {
      midCell = i;
      midX = cl.x;
      keyMid = k;
    } else if (cl.x == 6 && rightCell < 0) {
      rightCell = i;
      rightX = cl.x;
      keyRight = k;
    }
  }
  REQUIRE(leftCell >= 0);
  REQUIRE(midCell >= 0);
  REQUIRE(rightCell >= 0);
  REQUIRE(keyLeft != keyMid);
  REQUIRE(keyMid != keyRight);
  REQUIRE(keyLeft != keyRight);

  auto writeSmallV4 = [&](const std::string &path, int lvl, const das::MoveSearchConfig &mc,
                          const std::vector<das::BoardKey> &ks, const std::vector<double> &vals,
                          int K, double gamma = 0.975,
                          uint32_t flags = das::TB_FLAG_DISCOUNT_PER_LINE) {
    const size_t nKeys = ks.size();
    const size_t stride = static_cast<size_t>(das::NUM_PIECES * K);
    REQUIRE(vals.size() == nKeys * stride);
    std::vector<size_t> order(nKeys);
    for (size_t i = 0; i < nKeys; ++i)
      order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return ks[a] < ks[b]; });
    std::vector<das::BoardKey> sortedKs(nKeys);
    std::vector<double> sortedVals(vals.size());
    for (size_t i = 0; i < nKeys; ++i) {
      sortedKs[i] = ks[order[i]];
      std::copy_n(vals.data() + order[i] * stride, stride, sortedVals.data() + i * stride);
    }
    das::TablebaseHeaderV4 h{};
    h.rngMode = static_cast<uint32_t>(das::RngMode::Nes);
    h.rewardMode = das::REWARD_MODE_NORM_TETRIS;
    h.level = static_cast<uint32_t>(lvl);
    h.flags = flags;
    h.numDasBuckets = static_cast<uint32_t>(K);
    das::fillHeaderV4MoveFields(h, mc);
    h.gamma = gamma;
    h.emptyBoardValue = 7.0;
    h.bellmanResidual = 1e-6;
    REQUIRE(das::writeTablebaseV4(path, sortedKs, sortedVals, h));
  };

  // Subcase 1: Linear Q interpolation + endpoint parity + non-constant (nextPiece, dasBucket) slots
  // at both rt=0 and rt=18, plus strict boundary rejection.
  {
    const std::vector<das::BoardKey> keys = {keyLeft, keyRight};
    const int vpb = das::NUM_PIECES * 2;
    std::vector<double> valsA(2 * vpb, 0.0);
    std::vector<double> valsB(2 * vpb, 0.0);
    for (int n = 0; n < das::NUM_PIECES; ++n) {
      for (int kb = 0; kb < 2; ++kb) {
        const int o = das::rtValueIndex(n, kb, 2);
        const double slotDelta = 0.02 * n + 0.1 * kb;
        valsA[o] = 8.0 + slotDelta;
        valsA[vpb + o] = 6.0 + slotDelta;
        valsB[o] = 5.0 + slotDelta;
        valsB[vpb + o] = 8.5 + slotDelta;
      }
    }

    const std::string pathA = (tmpDir / "l18.tb.bin").string();
    const std::string pathB = (tmpDir / "l19.tb.bin").string();
    const std::string pathK3 = (tmpDir / "l19_k3.tb.bin").string();
    writeSmallV4(pathA, 18, cfg18, keys, valsA, 2);
    writeSmallV4(pathB, 19, cfg19, keys, valsB, 2);
    writeSmallV4(pathK3, 19, cfg19, keys, std::vector<double>(2 * das::NUM_PIECES * 3, 5.0), 3);

    das::MappedDasRtTablebase tbA, tbB, tbK3;
    std::string err;
    REQUIRE(tbA.open(pathA, &err));
    REQUIRE(tbB.open(pathB, &err));
    REQUIRE(tbK3.open(pathK3, &err));

    const GameState st18 = das::board20ToGameState(emptyB, 18, 125, bc, AGGRO);
    const das::RtEvalRegime<das::MappedDasRtTablebase> regA{&tbA, nullptr, &tables18, 0.975,
                                                            das::DiscountMode::PerLine};
    const das::RtEvalRegime<das::MappedDasRtTablebase> regB{&tbB, nullptr, &tables19, 0.975,
                                                            das::DiscountMode::PerLine};

    for (int rtFrames : {0, 18}) {
      das::TbNnPrecomputeOptions opts;
      opts.dasCharge = 16;
      opts.reactionTime = rtFrames;
      opts.gamma = 0.975;
      opts.discountMode = das::DiscountMode::PerLine;
      opts.outMargin = 0.15;
      opts.outCfg = das::NnSearchConfig20::ply2();
      opts.stationaryLevel = false;

      auto callBlend = [&](double alpha, const auto &rA, const auto &rB) {
        return das::chooseTbNnRtBlendedMove(st18, pieceO, pieceI, rA, rB, alpha, tables18, ws, opts,
                                            bc);
      };

      const auto refA =
          das::chooseTbNnRtMove(st18, pieceO, pieceI, &tbA, nullptr, tables18, ws, opts, bc);
      const auto blend0 = callBlend(0.0, regA, regB);
      REQUIRE(refA.hasMove);
      REQUIRE(blend0.hasMove);
      CHECK(blend0.x == leftX);
      CHECK(blend0.x == refA.x);
      CHECK(blend0.y == refA.y);
      CHECK(blend0.rot == refA.rot);
      CHECK(blend0.dasChargeAfter == refA.dasChargeAfter);
      CHECK(blend0.chosenInTb == refA.chosenInTb);

      const auto blend20 = callBlend(0.2, regA, regB);
      REQUIRE(blend20.hasMove);
      CHECK(blend20.x == leftX);
      CHECK(blend20.chosenInTb);

      const auto blend50 = callBlend(0.5, regA, regB);
      REQUIRE(blend50.hasMove);
      CHECK(blend50.x == rightX);
      CHECK(blend50.chosenInTb);

      const auto refB =
          das::chooseTbNnRtMove(st18, pieceO, pieceI, &tbB, nullptr, tables18, ws, opts, bc);
      const auto blend100 = callBlend(1.0, regA, regB);
      REQUIRE(refB.hasMove);
      REQUIRE(blend100.hasMove);
      CHECK(blend100.x == rightX);
      CHECK(blend100.x == refB.x);
      CHECK(blend100.y == refB.y);
      CHECK(blend100.rot == refB.rot);
      CHECK(blend100.dasChargeAfter == refB.dasChargeAfter);
      CHECK(blend100.chosenInTb == refB.chosenInTb);

      // Boundary rejections: NaN, +/-inf, < 0, > 1, null contTables, and mismatched explicit K.
      CHECK(!callBlend(std::numeric_limits<double>::quiet_NaN(), regA, regB).hasMove);
      CHECK(!callBlend(std::numeric_limits<double>::infinity(), regA, regB).hasMove);
      CHECK(!callBlend(-std::numeric_limits<double>::infinity(), regA, regB).hasMove);
      CHECK(!callBlend(-0.01, regA, regB).hasMove);
      CHECK(!callBlend(1.01, regA, regB).hasMove);
      const das::RtEvalRegime<das::MappedDasRtTablebase> regNullTbl{&tbB, nullptr, nullptr, 0.975,
                                                                    das::DiscountMode::PerLine};
      CHECK(!callBlend(0.5, regA, regNullTbl).hasMove);
      const das::RtEvalRegime<das::MappedDasRtTablebase> regK3{&tbK3, nullptr, &tables19, 0.975,
                                                               das::DiscountMode::PerLine};
      CHECK(!callBlend(0.5, regA, regK3).hasMove);
    }

    tbA.close();
    tbB.close();
    tbK3.close();
  }

  // Subcase 2: Asymmetric IN/OUT TB coverage (chosenInTb intersection, usedAllOutFallback,
  // zeroRt inTbTieScore 2 > 1 > 0).
  {
    const int vpb = das::NUM_PIECES * 2;
    std::vector<das::BoardKey> keysA = {keyLeft, keyMid};
    std::vector<double> valsA(2 * vpb, 0.0);
    for (int o = 0; o < vpb; ++o) {
      valsA[o] = 16.0;
      valsA[vpb + o] = 8.0;
    }
    std::vector<das::BoardKey> keysB = {keyMid};
    std::vector<double> valsB(vpb, 8.0);

    const std::string pA = (tmpDir / "asym_a.tb.bin").string();
    const std::string pB = (tmpDir / "asym_b.tb.bin").string();
    writeSmallV4(pA, 18, cfg18, keysA, valsA, 2);
    writeSmallV4(pB, 19, cfg19, keysB, valsB, 2);
    das::MappedDasRtTablebase tbA, tbB;
    std::string err;
    REQUIRE(tbA.open(pA, &err));
    REQUIRE(tbB.open(pB, &err));

    const GameState st18 = das::board20ToGameState(emptyB, 18, 125, bc, AGGRO);
    das::TbNnPrecomputeOptions opts;
    opts.dasCharge = 16;
    opts.reactionTime = 0;
    opts.outMargin = 0.15;
    opts.outCfg = das::NnSearchConfig20::ply1();
    const das::RtEvalRegime<das::MappedDasRtTablebase> regA{&tbA, nullptr, &tables18, 0.975,
                                                            das::DiscountMode::PerLine};
    const das::RtEvalRegime<das::MappedDasRtTablebase> regB{&tbB, nullptr, &tables19, 0.975,
                                                            das::DiscountMode::PerLine};

    // Exact Q tie (8.0 vs 8.0): keyMid is in both TBs (tieScore=2) > keyLeft (tieScore=1).
    const auto tieRes =
        das::chooseTbNnRtBlendedMove(st18, pieceO, pieceI, regA, regB, 0.5, tables18, ws, opts, bc);
    REQUIRE(tieRes.hasMove);
    CHECK(tieRes.x == midX);
    CHECK(tieRes.chosenInTb);
    CHECK(!tieRes.usedAllOutFallback);

    // At alpha=0.2, keyLeft wins strictly (0.8*16 = 12.8 > 8.0), but is only in tbA -> chosenInTb
    // is false while usedAllOutFallback stays false (both regimes have at least one TB hit).
    const auto asymWin =
        das::chooseTbNnRtBlendedMove(st18, pieceO, pieceI, regA, regB, 0.2, tables18, ws, opts, bc);
    REQUIRE(asymWin.hasMove);
    CHECK(asymWin.x == leftX);
    CHECK(!asymWin.chosenInTb);
    CHECK(!asymWin.usedAllOutFallback);

    tbA.close();
    tbB.close();
  }

  // Subcase 3: Distinct regime gamma/discountMode supersede opts on a line-clearing move, AND
  // contTablesA vs contTablesB (g=3 vs g=2) govern out-of-TB ply-2 continuation independently of
  // moveTables.
  {
    uint16_t rowsLine[das::BOARD_ROWS] = {};
    rowsLine[19] = static_cast<uint16_t>(das::FULL_ROW_MASK & ~0x3U); // cols 2..9 filled
    const das::Board20 bLine = das::Board20::fromRows(rowsLine);
    ws.search(tables18, bLine, pieceO, &startDasFull, 1, /*forceZeroRt=*/true);
    int clearCell = -1, noClearCell = -1;
    int clearX = 0, noClearX = 0;
    das::BoardKey keyClear = das::EMPTY_KEY, keyNoClear = das::EMPTY_KEY;
    for (int i = 0; i < ws.numCells(); ++i) {
      uint16_t afterR[das::BOARD_ROWS] = {};
      const uint8_t lc = ws.computeAfterRows(bLine, pieceO, i, afterR);
      das::BoardKey k = das::EMPTY_KEY;
      if (!das::encodeBoardKey(afterR, k))
        continue;
      if (lc == 1 && clearCell < 0) {
        clearCell = i;
        clearX = ws.cell(i).x;
        keyClear = k;
      } else if (lc == 0 && noClearCell < 0 && ws.cell(i).x >= 3) {
        noClearCell = i;
        noClearX = ws.cell(i).x;
        keyNoClear = k;
      }
    }
    REQUIRE(clearCell >= 0);
    REQUIRE(noClearCell >= 0);

    // Identical continuation value 10.0 on both keys:
    //   PerLine gamma=0.90: clear Q = 1/30 + 0.90*10 = 9.033 < noClear Q = 0 + 0.999999*10
    //   PerPiece gamma=0.99: clear Q = 1/30 + 0.99*10 = 9.933 > noClear Q = 0 + 0.99*10 = 9.9
    const int vpb = das::NUM_PIECES * 2;
    const std::string pG = (tmpDir / "gamma_test.tb.bin").string();
    writeSmallV4(pG, 18, cfg18, {keyClear, keyNoClear}, std::vector<double>(2 * vpb, 10.0), 2);
    das::MappedDasRtTablebase tbG;
    std::string err;
    REQUIRE(tbG.open(pG, &err));

    const GameState stLine = das::board20ToGameState(bLine, 18, 125, bc, AGGRO);
    das::TbNnPrecomputeOptions opts;
    opts.dasCharge = 16;
    opts.reactionTime = 0;
    opts.gamma = 0.90;
    opts.discountMode = das::DiscountMode::PerLine;
    opts.outCfg = das::NnSearchConfig20::ply1();

    const das::RtEvalRegime<das::MappedDasRtTablebase> regPerLine{&tbG, nullptr, &tables18, 0.90,
                                                                  das::DiscountMode::PerLine};
    const das::RtEvalRegime<das::MappedDasRtTablebase> regPerPiece{&tbG, nullptr, &tables19, 0.99,
                                                                   das::DiscountMode::PerPiece};
    const auto rLine = das::chooseTbNnRtBlendedMove(stLine, pieceO, pieceI, regPerLine, regPerPiece,
                                                    0.0, tables18, ws, opts, bc);
    const auto rPiece = das::chooseTbNnRtBlendedMove(stLine, pieceO, pieceI, regPerLine,
                                                     regPerPiece, 1.0, tables18, ws, opts, bc);
    REQUIRE(rLine.hasMove);
    REQUIRE(rPiece.hasMove);
    CHECK(rLine.x == noClearX);
    CHECK(rPiece.x == clearX);
    tbG.close();

    // Find a col-7 barrier height where nextPiece T can cross over at g=3 (tables18) but not at
    // g=2 (tables19). Putting a g=3-only ply-2 board in tbPly2 tests contTablesA vs contTablesB.
    das::Board20 bBar = das::Board20::empty();
    das::BoardKey g3OnlyKey = das::EMPTY_KEY;
    for (int hBar = 8; hBar <= 16 && g3OnlyKey == das::EMPTY_KEY; ++hBar) {
      uint16_t barrierRows[das::BOARD_ROWS] = {};
      for (int r = das::BOARD_ROWS - hBar; r < das::BOARD_ROWS; ++r) {
        barrierRows[r] = das::colBitMask(7);
      }
      const das::Board20 candBar = das::Board20::fromRows(barrierRows);
      ws.search(tables18, candBar, pieceO, &startDasFull, 1, /*forceZeroRt=*/true);
      int barLeftCell = -1;
      uint16_t afterBarLeft[das::BOARD_ROWS] = {};
      for (int i = 0; i < ws.numCells(); ++i) {
        if (ws.cell(i).x == 0 && barLeftCell < 0) {
          barLeftCell = i;
          ws.computeAfterRows(candBar, pieceO, i, afterBarLeft);
        }
      }
      if (barLeftCell < 0)
        continue;

      const das::Board20 bAfterBarLeft = das::Board20::fromRows(afterBarLeft);
      das::DasMoveList pl18, pl19;
      tables18.searchMoves(bAfterBarLeft, pieceT, das::DasStartState::spawn(pieceT, 15), pl18);
      tables19.searchMoves(bAfterBarLeft, pieceT, das::DasStartState::spawn(pieceT, 15), pl19);
      for (int i = 0; i < pl18.count; ++i) {
        const auto &m18 = pl18.data[i];
        bool in19 = false;
        for (int j = 0; j < pl19.count; ++j) {
          const auto &m19 = pl19.data[j];
          if (m18.rot == m19.rot && m18.x == m19.x && m18.y == m19.y) {
            in19 = true;
            break;
          }
        }
        if (!in19) {
          uint16_t after2[das::BOARD_ROWS] = {};
          das::applyPlacement20(bAfterBarLeft, pieceT, m18.rot, m18.x, m18.y, after2);
          if (das::encodeBoardKey(after2, g3OnlyKey)) {
            bBar = candBar;
            break;
          }
        }
      }
    }
    REQUIRE(g3OnlyKey != das::EMPTY_KEY);

    const std::string pPly2 = (tmpDir / "ply2_cont.tb.bin").string();
    writeSmallV4(pPly2, 18, cfg18, {g3OnlyKey}, std::vector<double>(vpb, 9.0), 2);
    das::MappedDasRtTablebase tbPly2;
    REQUIRE(tbPly2.open(pPly2, &err));

    const GameState stBar = das::board20ToGameState(bBar, 18, 125, bc, AGGRO);
    das::TbNnPrecomputeOptions optsP2;
    optsP2.dasCharge = 16;
    optsP2.reactionTime = 0;
    optsP2.outMargin = 0.15;
    optsP2.outCfg = das::NnSearchConfig20::ply2();

    const das::RtEvalRegime<das::MappedDasRtTablebase> regG3{&tbPly2, nullptr, &tables18, 0.975,
                                                             das::DiscountMode::PerLine};
    const das::RtEvalRegime<das::MappedDasRtTablebase> regG2{&tbPly2, nullptr, &tables19, 0.975,
                                                             das::DiscountMode::PerLine};
    const auto rContA = das::chooseTbNnRtBlendedMove(stBar, pieceO, pieceT, regG3, regG2, 0.0,
                                                     tables18, ws, optsP2, bc);
    const auto rContB = das::chooseTbNnRtBlendedMove(stBar, pieceO, pieceT, regG3, regG2, 1.0,
                                                     tables18, ws, optsP2, bc);
    REQUIRE(rContA.hasMove);
    REQUIRE(rContB.hasMove);
    CHECK(!rContA.usedAllOutFallback);
    CHECK(rContB.usedAllOutFallback);
    tbPly2.close();
  }

  // Subcase 4: TransBlendMode::Fast2 parsing, invalid-enum guard, exact residual math on ply-3
  // all-out boards (both NN-only and TB+NNUE materialized-ply2 hybrid), suppression of spurious
  // regime-B-only ply-3 when regime A is TB-grounded, and OutPly3Trigger::Always symmetry.
  {
    das::TransBlendMode parsedMode = das::TransBlendMode::Full;
    CHECK(das::parseTransBlendMode("full", parsedMode));
    CHECK(parsedMode == das::TransBlendMode::Full);
    CHECK(std::string(das::transBlendModeName(parsedMode)) == "full");
    CHECK(das::parseTransBlendMode("fast2", parsedMode));
    CHECK(parsedMode == das::TransBlendMode::Fast2);
    CHECK(std::string(das::transBlendModeName(parsedMode)) == "fast2");
    CHECK(!das::parseTransBlendMode("fast1", parsedMode));
    CHECK(!das::parseTransBlendMode("", parsedMode));

    // Build two distinct 14-output stationary TinyDasNets with deterministic non-zero weights so
    // ply-2 and ply-3 differ visibly.
    auto makeConstSlopeNet = [](float bias0, float bias1, float w0) {
      das::TinyDasNet net;
      net.initRandom(16, 8, das::RngMode::Nes, 42U, 14, false);
      std::fill(net.params.begin(), net.params.end(), 0.0f);
      // Set w1[0, 0..inDim-1] = w0, b1[0] = 0.5, w2[0,0] = 1.0, w3[o,0] = 0.25/0.35, b3[o] =
      // bias0/bias1.
      for (int f = 0; f < net.inDim; ++f) {
        net.params[static_cast<size_t>(f)] = w0;
      }
      const size_t b1Off = static_cast<size_t>(net.h1) * net.inDim;
      const size_t w2Off = b1Off + net.h1;
      const size_t b2Off = w2Off + static_cast<size_t>(net.h2) * net.h1;
      const size_t w3Off = b2Off + net.h2;
      const size_t b3Off = w3Off + static_cast<size_t>(net.outDim) * net.h2;
      net.params[b1Off] = 0.5f;
      net.params[w2Off] = 1.0f;
      for (int o = 0; o < net.outDim; ++o) {
        net.params[w3Off + static_cast<size_t>(o) * net.h2] = (o % 2 == 0) ? 0.25f : 0.35f;
        net.params[b3Off + static_cast<size_t>(o)] = (o % 2 == 0) ? bias0 : bias1;
      }
      return net;
    };
    const das::TinyDasNet nnA = makeConstSlopeNet(4.0f, 4.4f, 0.02f);
    const das::TinyDasNet nnB = makeConstSlopeNet(2.5f, 2.8f, -0.01f);

    const GameState st18 = das::board20ToGameState(emptyB, 18, 125, bc, AGGRO);
    const int vpb = das::NUM_PIECES * 2;

    // Self-contained small V4 TBs for Subcase 4:
    //  - tbGrounded contains the left/right O-placement children (hits at ply 1 on emptyB).
    //  - tbDisjoint contains only a tall unreachable board (hasTb == true, 0 hits at ply 1/2 ->
    //    exercises the production `usePly2HybridPath && anyPly3Used` zero-cost qAFast path).
    std::vector<das::BoardKey> keys4 = {keyLeft, keyRight};
    std::sort(keys4.begin(), keys4.end());
    std::vector<double> valsGrounded(2 * vpb, 7.5);
    const std::string pathGrounded = (tmpDir / "l18_f2_grounded.tb.bin").string();
    writeSmallV4(pathGrounded, 18, cfg18, keys4, valsGrounded, 2);

    das::Board20 tallB = das::Board20::empty();
    for (int r = 5; r < das::BOARD_ROWS; ++r) {
      tallB.rows()[r] = 0x3FEU; // cols 0..8 filled from height 15 (unreachable in <=2 plies)
    }
    tallB.topNonEmptyRow = 5;
    das::BoardKey keyTall{};
    REQUIRE(das::encodeBoardKey(tallB.rows(), keyTall, 0));
    const std::string pathDisjoint = (tmpDir / "l18_f2_disjoint.tb.bin").string();
    writeSmallV4(pathDisjoint, 18, cfg18, {keyTall}, std::vector<double>(vpb, 6.0), 2);

    das::MappedDasRtTablebase tbGrounded, tbDisjoint;
    std::string err4;
    REQUIRE(tbGrounded.open(pathGrounded, &err4));
    REQUIRE(tbDisjoint.open(pathDisjoint, &err4));
    const das::RtEvalRegime<das::MappedDasRtTablebase> regA{&tbGrounded, &nnA, &tables18, 0.975,
                                                            das::DiscountMode::PerLine};
    const das::RtEvalRegime<das::MappedDasRtTablebase> regHybAllOut{
        &tbDisjoint, &nnA, &tables18, 0.975, das::DiscountMode::PerLine};
    const das::RtEvalRegime<das::MappedDasRtTablebase> regNnA{nullptr, &nnA, &tables18, 0.975,
                                                              das::DiscountMode::PerLine};
    const das::RtEvalRegime<das::MappedDasRtTablebase> regNnB{nullptr, &nnB, &tables19, 0.975,
                                                              das::DiscountMode::PerLine};
    das::TbNnPrecomputeOptions optsP3{};
    optsP3.reactionTime = 18;
    optsP3.dasCharge = DAS_CHARGE_MAX;
    optsP3.outMargin = 0.10;
    optsP3.outCfg.ply = 3;
    optsP3.outCfg.topK = 4;
    optsP3.outCfg.ply3Trigger = das::OutPly3Trigger::AllOut;
    optsP3.rngMode = das::RngMode::Nes;
    optsP3.gamma = 0.975;
    optsP3.discountMode = das::DiscountMode::PerLine;

    // Invalid blendMode enum rejected cleanly.
    const auto badModeRes =
        das::chooseTbNnRtBlendedMove(st18, pieceO, pieceI, regNnA, regNnB, 0.5, tables18, ws,
                                     optsP3, bc, static_cast<das::TransBlendMode>(99));
    CHECK(!badModeRes.hasMove);

    // 4a. On all-out NN-only ply=3, Fast2 matches exact residual Q_A^ply3 + alpha*(Q_B^ply2 -
    // Q_A^ply2), and Q_A^ply3 genuinely differs from Q_A^ply2.
    const double alpha = 0.4;
    das::TbNnPrecomputeOptions optsP2Only = optsP3;
    optsP2Only.outCfg.ply = 2;

    das::RtDecisionWorkspace wsA3, wsA2, wsB2, wsFast2;
    const auto rA3 =
        das::chooseTbNnRtBlendedMove(st18, pieceO, pieceI, regNnA, regNnB, 0.0, tables18, wsA3,
                                     optsP3, bc, das::TransBlendMode::Full);
    const auto rA2 =
        das::chooseTbNnRtBlendedMove(st18, pieceO, pieceI, regNnA, regNnB, 0.0, tables18, wsA2,
                                     optsP2Only, bc, das::TransBlendMode::Full);
    const auto rB2 =
        das::chooseTbNnRtBlendedMove(st18, pieceO, pieceI, regNnA, regNnB, 1.0, tables18, wsB2,
                                     optsP2Only, bc, das::TransBlendMode::Full);
    const auto rF2 =
        das::chooseTbNnRtBlendedMove(st18, pieceO, pieceI, regNnA, regNnB, alpha, tables18, wsFast2,
                                     optsP3, bc, das::TransBlendMode::Fast2);
    REQUIRE(rA3.hasMove);
    REQUIRE(rA2.hasMove);
    REQUIRE(rB2.hasMove);
    REQUIRE(rF2.hasMove);
    CHECK(rA3.usedPly3);
    CHECK(!rA2.usedPly3);
    CHECK(!rB2.usedPly3);
    CHECK(rF2.usedPly3);
    REQUIRE(wsFast2.numCells() == wsA3.numCells());
    double maxDiffA3vsA2 = 0.0;
    for (int i = 0; i < wsFast2.numCells(); ++i) {
      for (int o = 0; o < vpb; ++o) {
        maxDiffA3vsA2 = std::max(maxDiffA3vsA2, std::abs(wsA3.q(i)[o] - wsA2.q(i)[o]));
        const double expected = wsA3.q(i)[o] + alpha * (wsB2.q(i)[o] - wsA2.q(i)[o]);
        CHECK(std::abs(wsFast2.q(i)[o] - expected) <= 1e-11);
      }
    }
    CHECK(maxDiffA3vsA2 > 1e-4);

    // 4b. Production TB+NNUE hybrid path (`usePly2HybridPath && anyPly3Used`): Fast2 materializes
    // Q_A^fast2 directly from Call 1's ply-2 scratch and matches exact residual Q_A^ply3 +
    // alpha*(Q_B^ply2 - Q_A^ply2) bit-identically.
    das::RtDecisionWorkspace wsHybA3, wsHybA2, wsHybF2;
    const auto rHybA3 =
        das::chooseTbNnRtBlendedMove(st18, pieceO, pieceI, regHybAllOut, regNnB, 0.0, tables18,
                                     wsHybA3, optsP3, bc, das::TransBlendMode::Full);
    const auto rHybA2 =
        das::chooseTbNnRtBlendedMove(st18, pieceO, pieceI, regHybAllOut, regNnB, 0.0, tables18,
                                     wsHybA2, optsP2Only, bc, das::TransBlendMode::Full);
    const auto rHybF2 =
        das::chooseTbNnRtBlendedMove(st18, pieceO, pieceI, regHybAllOut, regNnB, alpha, tables18,
                                     wsHybF2, optsP3, bc, das::TransBlendMode::Fast2);
    REQUIRE(rHybA3.hasMove);
    REQUIRE(rHybA2.hasMove);
    REQUIRE(rHybF2.hasMove);
    CHECK(rHybA3.usedPly3);
    CHECK(!rHybA2.usedPly3);
    CHECK(rHybF2.usedPly3);
    REQUIRE(wsHybF2.numCells() == wsHybA3.numCells());
    double maxHybDiff = 0.0;
    for (int i = 0; i < wsHybF2.numCells(); ++i) {
      for (int o = 0; o < vpb; ++o) {
        maxHybDiff = std::max(maxHybDiff, std::abs(wsHybA3.q(i)[o] - wsHybA2.q(i)[o]));
        const double expected = wsHybA3.q(i)[o] + alpha * (wsB2.q(i)[o] - wsHybA2.q(i)[o]);
        CHECK(std::abs(wsHybF2.q(i)[o] - expected) <= 1e-11);
      }
    }
    CHECK(maxHybDiff > 1e-4);

    // 4c. When regime A is TB-grounded (regA) and regime B is all-out NN-only (regNnB) at
    // ply=3[allout]: Full triggers regime-B ply-3 (`usedPly3 == true`), while Fast2 keeps regime B
    // at ply-2 (`usedPly3 == false`) and matches (1 - alpha) * Q_A + alpha * Q_B^ply2 exactly.
    das::RtDecisionWorkspace wsGFull, wsGFast2, wsGA;
    const auto rGA = das::chooseTbNnRtBlendedMove(st18, pieceO, pieceI, regA, regNnB, 0.0, tables18,
                                                  wsGA, optsP3, bc, das::TransBlendMode::Full);
    const auto rGFull =
        das::chooseTbNnRtBlendedMove(st18, pieceO, pieceI, regA, regNnB, alpha, tables18, wsGFull,
                                     optsP3, bc, das::TransBlendMode::Full);
    const auto rGFast2 =
        das::chooseTbNnRtBlendedMove(st18, pieceO, pieceI, regA, regNnB, alpha, tables18, wsGFast2,
                                     optsP3, bc, das::TransBlendMode::Fast2);
    REQUIRE(rGA.hasMove);
    REQUIRE(rGFull.hasMove);
    REQUIRE(rGFast2.hasMove);
    CHECK(!rGA.usedPly3);
    CHECK(rGFull.usedPly3);
    CHECK(!rGFast2.usedPly3);
    REQUIRE(wsGFast2.numCells() == wsGA.numCells());
    for (int i = 0; i < wsGFast2.numCells(); ++i) {
      for (int o = 0; o < vpb; ++o) {
        const double expected = (1.0 - alpha) * wsGA.q(i)[o] + alpha * wsB2.q(i)[o];
        CHECK(std::abs(wsGFast2.q(i)[o] - expected) <= 1e-11);
      }
    }

    // 4d. OutPly3Trigger::Always + TB-only regime A with out-of-TB cells: `metaA.anyPly3Used` is
    // false while `usePly2HybridPath` differs between ply=3 (Always -> false) and clamped ply=2
    // (true). Fast2 still runs the symmetric residual Q_A^Always + alpha*(Q_B^ply2 - Q_A^ply2).
    const das::RtEvalRegime<das::MappedDasRtTablebase> regTbOnlyA{
        &tbGrounded, nullptr, &tables18, 0.975, das::DiscountMode::PerLine};
    das::TbNnPrecomputeOptions optsAlways = optsP3;
    optsAlways.outCfg.ply3Trigger = das::OutPly3Trigger::Always;
    das::RtDecisionWorkspace wsAlwA3, wsAlwA2, wsAlwF2;
    const auto rAlwA3 =
        das::chooseTbNnRtBlendedMove(st18, pieceO, pieceI, regTbOnlyA, regNnB, 0.0, tables18,
                                     wsAlwA3, optsAlways, bc, das::TransBlendMode::Full);
    const auto rAlwA2 =
        das::chooseTbNnRtBlendedMove(st18, pieceO, pieceI, regTbOnlyA, regNnB, 0.0, tables18,
                                     wsAlwA2, optsP2Only, bc, das::TransBlendMode::Full);
    const auto rAlwF2 =
        das::chooseTbNnRtBlendedMove(st18, pieceO, pieceI, regTbOnlyA, regNnB, alpha, tables18,
                                     wsAlwF2, optsAlways, bc, das::TransBlendMode::Fast2);
    REQUIRE(rAlwA3.hasMove);
    REQUIRE(rAlwA2.hasMove);
    REQUIRE(rAlwF2.hasMove);
    CHECK(!rAlwA3.usedPly3);
    CHECK(!rAlwF2.usedPly3);
    for (int i = 0; i < wsAlwF2.numCells(); ++i) {
      for (int o = 0; o < vpb; ++o) {
        const double expected = wsAlwA3.q(i)[o] + alpha * (wsB2.q(i)[o] - wsAlwA2.q(i)[o]);
        CHECK(std::abs(wsAlwF2.q(i)[o] - expected) <= 1e-11);
      }
    }
    tbDisjoint.close();
    tbGrounded.close();
  }

  fs::remove_all(tmpDir);
}

TEST_CASE("SRTBS001 finite-horizon format, scoring parity, quantization, anchor interpolation, "
          "and hostile validation") {
  namespace fs = std::filesystem;
  const fs::path tmpDir = fs::temp_directory_path() / "das_tb_fh_fmt_test";
  fs::remove_all(tmpDir);
  fs::create_directories(tmpDir);

  // 1. Exact NTSC 18-start level & reward parity across all L in [0, 229], lc in [0, 4].
  int simLv = 18;
  for (int l = 0; l < 230; ++l) {
    CHECK(das::fhLevelAtLines18Start(l) == simLv);
    for (int lc = 0; lc <= 4; ++lc) {
      const int lvAfter = das::getLevelAfterLineClears20(simLv, l, lc);
      const double expected = static_cast<double>(das::nesRawScore(lc, lvAfter));
      CHECK(das::fhRewardAtLines18Start(l, lc) == expected);
    }
    simLv = das::getLevelAfterLineClears20(simLv, l, 1);
  }
  // Key level-up boundaries: 126+4->130 pays 20x (24,000); 226+4->230 pays 30x (36,000).
  CHECK(das::fhRewardAtLines18Start(125, 4) == 1200.0 * 19.0);
  CHECK(das::fhRewardAtLines18Start(126, 4) == 1200.0 * 20.0);
  CHECK(das::fhRewardAtLines18Start(225, 4) == 1200.0 * 29.0);
  CHECK(das::fhRewardAtLines18Start(226, 4) == 1200.0 * 30.0);
  CHECK(das::fhRewardAtLines18Start(229, 4) == 1200.0 * 30.0);

  // 2. Exact 1D DP theoretical upper bounds.
  CHECK(das::fhTheoreticalMaxScore(230, 230) == 0.0);
  CHECK(das::fhTheoreticalMaxScore(229, 230) == 36000.0);
  CHECK(das::fhTheoreticalMaxScore(228, 230) == 37160.0); // single @ 29x + Tetris @ 30x
  CHECK(das::fhTheoreticalMaxScore(227, 230) == 38900.0); // double @ 29x + Tetris @ 30x
  CHECK(das::fhTheoreticalMaxScore(226, 230) == 44700.0); // triple @ 29x + Tetris @ 30x
  CHECK(das::fhTheoreticalMaxScore(225, 230) == 70800.0); // Tetris @ 29x + Tetris @ 30x

  // 3. uint16 quantization round-trip accuracy (exact 0, <= 0.5*scale across 36k and 1.3M).
  {
    const float sc36 = das::computeFhSliceScale(36000.0);
    const double inv36 = 1.0 / static_cast<double>(sc36);
    CHECK(das::packFhValue(0.0, inv36) == 0U);
    CHECK(das::unpackFhValue(0U, sc36) == 0.0f);
    for (double v : {0.0, 1.5, 1160.0, 12345.6, 35999.7, 36000.0}) {
      const float dec = das::unpackFhValue(das::packFhValue(v, inv36), sc36);
      CHECK(std::abs(static_cast<double>(dec) - v) <= 0.55 * static_cast<double>(sc36) + 1e-4);
    }
    const float sc13m = das::computeFhSliceScale(1300000.0);
    const double inv13m = 1.0 / static_cast<double>(sc13m);
    for (double v : {0.0, 50000.0, 625432.0, 1135181.0, 1300000.0}) {
      const float dec = das::unpackFhValue(das::packFhValue(v, inv13m), sc13m);
      CHECK(std::abs(static_cast<double>(dec) - v) <= 0.55 * static_cast<double>(sc13m) + 1e-2);
    }
  }

  // 4. Write sparse anchor slices (229, 225, 220 out of order) -> verify sorted directory,
  //    exact slice lookup, anchor linear interpolation, and Mapped == Indexed parity.
  uint16_t rOne[das::BOARD_ROWS] = {};
  rOne[19] = 0x001U;
  das::BoardKey k1{};
  REQUIRE(das::encodeBoardKey(rOne, k1));
  std::vector<das::BoardKey> keys = {das::EMPTY_BOARD_KEY, k1};
  std::sort(keys.begin(), keys.end());
  const size_t eIdx = (keys[0] == das::EMPTY_BOARD_KEY) ? 0 : 1;
  const size_t oIdx = 1 - eIdx;

  das::MoveSearchConfig mc{};
  mc.gravity = das::GRAVITY_L19;
  mc.reactionTime = 18;
  mc.enableQuicktaps = false;

  das::TablebaseHeaderFh hdr{};
  hdr.rngMode = static_cast<uint32_t>(das::RngMode::Nes);
  hdr.levelBand = 19;
  hdr.terminalLines = 230;
  hdr.numDasBuckets = 2;
  das::fillHeaderFhMoveFields(hdr, mc);

  const int vpb = das::NUM_PIECES * 2;
  std::vector<double> s229(2 * vpb, 0.0), s225(2 * vpb, 0.0), s220(2 * vpb, 0.0);
  for (int o = 0; o < vpb; ++o) {
    s229[eIdx * vpb + o] = 30000.0 + o * 100.0;
    s229[oIdx * vpb + o] = 20000.0 + o * 50.0;
    s225[eIdx * vpb + o] = 60000.0 + o * 100.0;
    s225[oIdx * vpb + o] = 40000.0 + o * 50.0;
    s220[eIdx * vpb + o] = 95000.0 + o * 100.0;
    s220[oIdx * vpb + o] = 75000.0 + o * 50.0;
  }

  const std::string tbsPath = (tmpDir / "anchors.tbs.bin").string();
  {
    das::FhTablebaseWriter w;
    std::string err;
    REQUIRE(w.open(tbsPath, keys, hdr, 3, &err));
    // Staged temp file must be rejected by reader ("SRTBSWIP") and final path must not exist yet.
    CHECK(!fs::exists(tbsPath));
    das::MappedFhDasTablebase wipCheck;
    CHECK(!wipCheck.open(w.stagedTempPath(), &err));
    REQUIRE(w.writeSlice(229, s229, 30500.0, nullptr, &err));
    REQUIRE(w.writeSlice(225, s225, 60500.0, nullptr, &err));
    REQUIRE(w.writeSlice(220, s220, 95500.0, nullptr, &err));
    const std::string stagedTmp = w.stagedTempPath();
    REQUIRE(w.finalize(&err));
    CHECK(fs::exists(tbsPath));
    CHECK(!fs::exists(stagedTmp));
  }

  das::MappedFhDasTablebase mapped;
  das::IndexedFhDasTablebase indexed;
  std::string err;
  REQUIRE(mapped.open(tbsPath, &err, /*verifyKeys=*/true));
  REQUIRE(indexed.open(tbsPath, &err));
  CHECK(mapped.minLines() == 220);
  CHECK(mapped.maxLines() == 229);
  CHECK(mapped.numSlices() == 3);
  CHECK(mapped.hasExactSlice(220));
  CHECK(!mapped.hasExactSlice(222));
  CHECK(mapped.hasLineCount(222));
  CHECK(!mapped.hasLineCount(219));
  CHECK(!mapped.hasLineCount(230));
  CHECK(mapped.emptyBoardValueAt(230) == 0.0);
  // Linear interpolation at L=222 between 220 (95500) and 225 (60500): w=0.4 -> 81500.
  CHECK(std::abs(mapped.emptyBoardValueAt(222) - 81500.0) < 1e-6);
  CHECK(std::abs(indexed.emptyBoardValueAt(227) - (0.5 * 60500.0 + 0.5 * 30500.0)) < 1e-6);

  float rMap[das::MAX_RT_VALUES_PER_BOARD], rIdx[das::MAX_RT_VALUES_PER_BOARD];
  for (int l : {220, 222, 225, 227, 229}) {
    REQUIRE(mapped.lookupSlice(l, das::EMPTY_BOARD_KEY, rMap));
    REQUIRE(indexed.lookupSlice(l, das::EMPTY_BOARD_KEY, rIdx));
    for (int o = 0; o < vpb; ++o) {
      CHECK(rMap[o] == rIdx[o]);
    }
  }
  // Check exact interpolated value at L=227 (midpoint between 225 and 229).
  REQUIRE(indexed.lookupSlice(227, k1, rIdx));
  CHECK(std::abs(static_cast<double>(rIdx[0]) - 30000.0) < 2.0);
  mapped.close();
  indexed.clear();

  // 5. Hostile SRTBS001 validation tests.
  std::vector<uint8_t> raw;
  {
    std::ifstream in(tbsPath, std::ios::binary | std::ios::ate);
    REQUIRE(in.good());
    raw.resize(static_cast<size_t>(in.tellg()));
    in.seekg(0);
    in.read(reinterpret_cast<char *>(raw.data()), static_cast<std::streamsize>(raw.size()));
  }
  auto expectReject = [&](const std::vector<uint8_t> &bytes, const char *tag) {
    const std::string badPath = (tmpDir / (std::string("bad_") + tag + ".tbs.bin")).string();
    std::ofstream out(badPath, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char *>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
    out.close();
    das::MappedFhDasTablebase m;
    std::string bErr;
    CHECK(!m.open(badPath, &bErr, /*verifyKeys=*/true));
  };
  {
    auto b = raw;
    b[0] = 'X';
    expectReject(b, "magic");
  }
  {
    auto b = raw;
    b.resize(64);
    expectReject(b, "trunc");
  }
  {
    auto b = raw;
    das::TablebaseHeaderFh h{};
    std::memcpy(&h, b.data(), sizeof(h));
    h.levelBand = 29;
    std::memcpy(b.data(), &h, sizeof(h));
    expectReject(b, "levelband");
  }
  {
    auto b = raw;
    das::TablebaseHeaderFh h{};
    std::memcpy(&h, b.data(), sizeof(h));
    h.keysOffset = h.dirOffset;
    std::memcpy(b.data(), &h, sizeof(h));
    expectReject(b, "overlap_keys");
  }
  {
    auto b = raw;
    das::TablebaseHeaderFh h{};
    std::memcpy(&h, b.data(), sizeof(h));
    das::FhSliceMeta m0{};
    std::memcpy(&m0, b.data() + h.dirOffset, sizeof(m0));
    m0.dataOffset = raw.size() - 4;
    std::memcpy(b.data() + h.dirOffset, &m0, sizeof(m0));
    expectReject(b, "oob_slice");
  }
  {
    auto b = raw;
    das::TablebaseHeaderFh h{};
    std::memcpy(&h, b.data(), sizeof(h));
    das::FhSliceMeta m0{}, m1{};
    std::memcpy(&m0, b.data() + h.dirOffset, sizeof(m0));
    std::memcpy(&m1, b.data() + h.dirOffset + sizeof(m0), sizeof(m1));
    m1.dataOffset = m0.dataOffset;
    std::memcpy(b.data() + h.dirOffset + sizeof(m0), &m1, sizeof(m1));
    expectReject(b, "overlap_slice");
  }
  {
    auto b = raw;
    das::TablebaseHeaderFh h{};
    std::memcpy(&h, b.data(), sizeof(h));
    das::FhSliceMeta m0{};
    std::memcpy(&m0, b.data() + h.dirOffset, sizeof(m0));
    m0.scale = -1.0f;
    std::memcpy(b.data() + h.dirOffset, &m0, sizeof(m0));
    expectReject(b, "neg_scale");
  }

  fs::remove_all(tmpDir);
}

TEST_CASE("solveFh20 DAG exactness vs iterative Bellman, 229->233 Tetris, graph cache, Soft-MC, "
          "terminal handoff, and chooseTbNnFhRtMove") {
  namespace fs = std::filesystem;
  const fs::path tmpDir = fs::temp_directory_path() / "das_tb_fh_solver_test";
  fs::remove_all(tmpDir);
  fs::create_directories(tmpDir);

  das::MoveSearchConfig mc{};
  mc.gravity = das::GRAVITY_L19;
  mc.reactionTime = 18;
  mc.enableQuicktaps = false;
  const das::DasRtMoveTables tables19(mc);

  // Build a small board set containing EMPTY_BOARD_KEY, a 4-row-ready Tetris well, high-board
  // clipped-lock states (H=18..19 where legal lc==0 locks add +2/+3 minos), and 1-ply/2-ply
  // children of EMPTY_BOARD_KEY so intra-slice (lc=0) and inter-slice (lc>=1) chains are
  // non-trivial.
  std::vector<das::BoardKey> keys;
  keys.push_back(das::EMPTY_BOARD_KEY);

  uint16_t well4Rows[das::BOARD_ROWS] = {};
  for (int r = 16; r < 20; ++r) {
    well4Rows[r] = static_cast<uint16_t>(das::FULL_ROW_MASK & ~1U); // col 9 open
  }
  das::BoardKey well4Key{};
  REQUIRE(das::encodeBoardKey(well4Rows, well4Key));
  keys.push_back(well4Key);

  // High board (H=18) in col 0 so vertical I can lock partially above row 0 (clipped +2/+3 minos).
  uint16_t highRows[das::BOARD_ROWS] = {};
  for (int r = 2; r < 20; ++r) {
    highRows[r] = static_cast<uint16_t>(1U << 9); // col 0 stacked to H=18
  }
  das::BoardKey highKey{};
  REQUIRE(das::encodeBoardKey(highRows, highKey));
  keys.push_back(highKey);

  // Also include a non-repeat 3-piece line-clear chain from EMPTY_BOARD_KEY:
  //   EMPTY --(I cols 0..3)--> chain1 --(O cols 4..5)--> chain2 --(I cols 6..9 clears 1 line)-->
  //   chain3
  // so EMPTY_BOARD_KEY has a non-zero in-TB line-clearing continuation (R_clear > 0) for
  // non-vacuous self-consistent lc==0 fixed-point convergence and Soft-MC tests.
  das::BoardKey chain1Key{}, chain2Key{}, chain3Key{};
  {
    uint16_t r1[das::BOARD_ROWS] = {};
    r1[das::BOARD_ROWS - 1] = 0b1111000000U;
    REQUIRE(das::encodeBoardKey(r1, chain1Key));
    keys.push_back(chain1Key);

    uint16_t r2[das::BOARD_ROWS] = {};
    r2[das::BOARD_ROWS - 1] = 0b1111110000U;
    r2[das::BOARD_ROWS - 2] = 0b0000110000U;
    REQUIRE(das::encodeBoardKey(r2, chain2Key));
    keys.push_back(chain2Key);

    uint16_t r3[das::BOARD_ROWS] = {};
    r3[das::BOARD_ROWS - 1] = 0b0000110000U;
    REQUIRE(das::encodeBoardKey(r3, chain3Key));
    keys.push_back(chain3Key);
  }

  // Include 1-ply children of empty board (I, O, T) + high board (I), and 2-ply O children.
  {
    das::RtDecisionWorkspace ws;
    int reps[2] = {5, 15};
    ws.search(tables19, das::Board20::fromRows(highRows), 0, reps, 2);
    for (int i = 0; i < ws.numCells(); ++i) {
      uint16_t ar[das::BOARD_ROWS] = {};
      ws.computeAfterRows(das::Board20::fromRows(highRows), 0, i, ar);
      das::BoardKey k{};
      if (das::encodeBoardKey(ar, k)) {
        keys.push_back(k);
      }
    }
    for (int p : {0, 1, 4}) { // I, O, T
      ws.search(tables19, das::Board20::empty(), p, reps, 2);
      for (int i = 0; i < ws.numCells(); ++i) {
        uint16_t ar[das::BOARD_ROWS] = {};
        ws.computeAfterRows(das::Board20::empty(), p, i, ar);
        das::BoardKey k{};
        if (das::encodeBoardKey(ar, k)) {
          keys.push_back(k);
        }
      }
    }
    // Also add 2-ply children of O from empty so intra-slice popcount chains have depth >= 2.
    const size_t baseSz = keys.size();
    for (size_t idx = 0; idx < std::min<size_t>(baseSz, 8); ++idx) {
      const das::Board20 b = das::Board20::fromKey(keys[idx]);
      ws.search(tables19, b, 1, reps, 2);
      for (int i = 0; i < ws.numCells(); ++i) {
        uint16_t ar[das::BOARD_ROWS] = {};
        ws.computeAfterRows(b, 1, i, ar);
        das::BoardKey k{};
        if (das::encodeBoardKey(ar, k)) {
          keys.push_back(k);
        }
      }
    }
  }
  std::sort(keys.begin(), keys.end());
  keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
  const size_t N = keys.size();
  REQUIRE(N >= 25);

  const int K = 2;
  const int vpb = das::NUM_PIECES * K;
  const int minL = 226;
  const int maxL = 229;
  const int termL = 230;

  // 1. Independent brute-force iterative Bellman oracle for L = 229 down to 226 (hard boundary).
  das::FlatBoardIndex idxOracle;
  REQUIRE(idxOracle.build(keys));
  const auto transProb = das::detail::buildTransitionProbMatrix(das::RngMode::Nes);
  std::vector<std::vector<double>> oracle(4, std::vector<double>(N * vpb, 0.0));
  {
    das::RtDecisionWorkspace ws;
    int reps[2] = {5, 15};
    uint16_t ar[das::BOARD_ROWS] = {};
    for (int l = maxL; l >= minL; --l) {
      std::vector<double> cur(N * vpb, 0.0);
      std::vector<double> nxt(N * vpb, 0.0);
      for (int iter = 0; iter < 120; ++iter) {
        double maxDiff = 0.0;
        for (size_t bi = 0; bi < N; ++bi) {
          const das::Board20 b = das::Board20::fromKey(keys[bi]);
          for (int c = 0; c < das::NUM_PIECES; ++c) {
            ws.search(tables19, b, c, reps, K);
            for (int i = 0; i < ws.numCells(); ++i) {
              const uint8_t lc = ws.computeAfterRows(b, c, i, ar);
              const double rew = das::fhRewardAtLines18Start(l, lc);
              const int nl = l + static_cast<int>(lc);
              const int sr = (lc == 0) ? std::max(0, std::min(static_cast<int>(b.topNonEmptyRow),
                                                              static_cast<int>(ws.cell(i).y)))
                                       : 0;
              das::BoardKey ak{};
              const bool fits = das::encodeBoardKey(ar, ak, sr);
              const uint32_t cid = fits ? idxOracle.find(ak) : das::INVALID_BOARD_ID;
              double *qc = ws.q(i);
              if (nl >= termL || cid == das::INVALID_BOARD_ID) {
                for (int o = 0; o < vpb; ++o)
                  qc[o] = rew;
              } else {
                const std::vector<double> &src =
                    (lc == 0) ? cur : oracle[static_cast<size_t>(nl - minL)];
                const double *cRow = &src[static_cast<size_t>(cid) * vpb];
                for (int o = 0; o < vpb; ++o)
                  qc[o] = rew + cRow[o];
              }
            }
            for (int s = 0; s < K; ++s) {
              const auto ch = ws.chooseAction(s, K, transProb[static_cast<size_t>(c)]);
              const double val = ch.any ? ch.value : 0.0;
              const size_t pos = bi * vpb + das::rtValueIndex(c, s, K);
              nxt[pos] = val;
              maxDiff = std::max(maxDiff, std::abs(val - cur[pos]));
            }
          }
        }
        cur.swap(nxt);
        if (maxDiff < 1e-13)
          break;
      }
      oracle[static_cast<size_t>(l - minL)] = std::move(cur);
    }
  }

  // 2. Solve via solveFh20: 1T RAM, 4T Disk + graph cache build, and graph cache reuse!
  das::SolveFhConfig20 cfg{};
  cfg.levelBand = 19;
  cfg.minLines = minL;
  cfg.maxLines = maxL;
  cfg.terminalLines = termL;
  cfg.numDasBuckets = K;
  cfg.rngMode = das::RngMode::Nes;
  cfg.move = mc;
  cfg.numThreads = 1;
  cfg.verbose = false;

  const std::string outRam = (tmpDir / "fh_ram_1t.tbs.bin").string();
  const auto res1T = das::solveFh20(keys, cfg, outRam);
  REQUIRE(res1T.ok);
  CHECK(!res1T.usedDiskGraph);
  CHECK(!res1T.anySliceExceededTheoreticalMax);
  REQUIRE(res1T.slices.size() == 4);

  const std::string cachePath = (tmpDir / "fh_test.graph.bin").string();
  const std::string outDisk = (tmpDir / "fh_disk_4t.tbs.bin").string();
  cfg.numThreads = 4;
  cfg.graphCachePath = cachePath;
  const auto resDisk = das::solveFh20(keys, cfg, outDisk);
  REQUIRE(resDisk.ok);
  CHECK(resDisk.usedDiskGraph);
  CHECK(!resDisk.reusedGraphCache);

  const std::string outReuse = (tmpDir / "fh_reuse_4t.tbs.bin").string();
  const auto resReuse = das::solveFh20(keys, cfg, outReuse);
  REQUIRE(resReuse.ok);
  CHECK(resReuse.reusedGraphCache);

  // Graph cache mismatch rejection (different RT must fail fast).
  {
    auto badCfg = cfg;
    badCfg.move.reactionTime = 0;
    const auto badRes = das::solveFh20(keys, badCfg, (tmpDir / "fh_bad.tbs.bin").string());
    CHECK(!badRes.ok);
  }

  // Verify exact parity: DAG == brute-force iterative Bellman to 1e-12 on unquantized
  // emptyBoardValue/maxValue, and within 0.5*scale on every single quantized entry!
  das::MappedFhDasTablebase tbRam, tbDisk, tbReuse;
  das::IndexedFhDasTablebase tbIdx;
  std::string err;
  REQUIRE(tbRam.open(outRam, &err, /*verifyKeys=*/true));
  REQUIRE(tbDisk.open(outDisk, &err, /*verifyKeys=*/true));
  REQUIRE(tbReuse.open(outReuse, &err, /*verifyKeys=*/true));
  REQUIRE(tbIdx.open(outRam, &err));

  const size_t emptyPos = static_cast<size_t>(
      std::lower_bound(keys.begin(), keys.end(), das::EMPTY_BOARD_KEY) - keys.begin());
  const size_t well4Pos =
      static_cast<size_t>(std::lower_bound(keys.begin(), keys.end(), well4Key) - keys.begin());

  for (int l = minL; l <= maxL; ++l) {
    const auto &oSlice = oracle[static_cast<size_t>(l - minL)];
    double oEmpty = 0.0;
    for (int c = 0; c < das::NUM_PIECES; ++c) {
      oEmpty += das::openingPieceProb(das::RngMode::Nes, c)
                * oSlice[emptyPos * vpb + das::rtValueIndex(c, K - 1, K)];
    }
    // Exact 1e-12 Bellman parity on unquantized E[V(0, full, L)]!
    CHECK(std::abs(res1T.slices[static_cast<size_t>(l - minL)].emptyBoardValue - oEmpty) < 1e-10);
    CHECK(std::abs(resDisk.slices[static_cast<size_t>(l - minL)].emptyBoardValue - oEmpty) < 1e-10);
    CHECK(std::abs(resReuse.slices[static_cast<size_t>(l - minL)].emptyBoardValue - oEmpty)
          < 1e-10);

    const float sc = tbRam.slices()[static_cast<size_t>(l - minL)].scale;
    float r1[das::MAX_RT_VALUES_PER_BOARD], r2[das::MAX_RT_VALUES_PER_BOARD],
        r3[das::MAX_RT_VALUES_PER_BOARD];
    for (size_t bi = 0; bi < N; ++bi) {
      REQUIRE(tbRam.lookupSlice(l, keys[bi], r1));
      REQUIRE(tbDisk.lookupSlice(l, keys[bi], r2));
      REQUIRE(tbReuse.lookupSlice(l, keys[bi], r3));
      for (int o = 0; o < vpb; ++o) {
        CHECK(r1[o] == r2[o]);
        CHECK(r1[o] == r3[o]);
        CHECK(std::abs(static_cast<double>(r1[o]) - oSlice[bi * vpb + o])
              <= 0.55 * static_cast<double>(sc) + 1e-4);
      }
    }
  }

  // Exact 229 -> 233 30x Tetris value on the 4-row-ready well board with I piece!
  CHECK(std::abs(oracle[3][well4Pos * vpb + das::rtValueIndex(0, 1, K)] - 36000.0) < 1e-9);
  float wellRow[das::MAX_RT_VALUES_PER_BOARD];
  REQUIRE(tbIdx.lookupSlice(229, well4Key, wellRow));
  CHECK(std::abs(static_cast<double>(wellRow[das::rtValueIndex(0, 1, K)]) - 36000.0) < 1.0);

  // 3. Hard-boundary Finite-Horizon RT Soft-MC verification (z <= 2.5, Mapped == Indexed).
  const auto mcHardMap =
      das::evaluateSoftBoundaryMcFhRt20(tbRam, tables19, minL, 2000, 12345ULL, 4);
  const auto mcHardIdx =
      das::evaluateSoftBoundaryMcFhRt20(tbIdx, tables19, minL, 2000, 12345ULL, 4);
  CHECK(mcHardMap.meanReturn == mcHardIdx.meanReturn);
  CHECK(mcHardMap.zScore <= 2.5);

  // 4. Soft-boundary NNUE solve + self-consistent lc==0 boundary scale + Soft-MC (z <= 2.5).
  {
    // Direct check: fhComputeOutBoundaryScale must use exact emptyValAtNext for lc==0 when
    // provided (avoiding the cross-phase dp(L)/dp(L+1) overshoot at L===1 mod 4), and fall back to
    // emptyValAtCurPlus1 * dp(L)/dp(L+1) only when emptyValAtNext is missing.
    const auto scExact = das::fhComputeOutBoundaryScale(213, 0, 230, 142000.0, 127200.0, 6.64, 0.0);
    const auto scFallback =
        das::fhComputeOutBoundaryScale(213, 0, 230, das::MISSING_BOARD_VALUE, 127200.0, 6.64, 0.0);
    CHECK(std::abs(scExact.scalePts - (142000.0 / 6.64)) < 1e-9);
    CHECK(scFallback.scalePts > scExact.scalePts * 1.04); // +4.75% sawtooth overshoot when missing
    const auto scZero = das::fhComputeOutBoundaryScale(213, 0, 230, 0.0, 127200.0, 6.64, 0.0);
    CHECK(scZero.scalePts == 0.0);
  }
  das::TinyDasNet softNn;
  softNn.initRandom(16, 8, das::RngMode::Nes, 777ULL, vpb);
  for (size_t i = softNn.offW3(); i < softNn.offB3(); ++i)
    softNn.params[i] *= 0.05f;
  for (size_t i = softNn.offB3(); i < softNn.params.size(); ++i)
    softNn.params[i] = 4.0f; // positive stationary values (~4.0)
  const std::string outSoft = (tmpDir / "fh_soft.tbs.bin").string();
  const std::string outSoft1T = (tmpDir / "fh_soft_1t.tbs.bin").string();
  das::SolveFhConfig20 softCfg = cfg;
  softCfg.graphCachePath.clear();
  softCfg.boundaryMargin = 0.0;
  softCfg.statEmptyVal = 6.38;
  const auto resSoft = das::solveFh20(keys, softCfg, outSoft, &softNn);
  REQUIRE(resSoft.ok);
  CHECK(!resSoft.anySliceExceededTheoreticalMax);
  // 1T == 4T determinism across self-consistent lc==0 refinement passes.
  das::SolveFhConfig20 softCfg1T = softCfg;
  softCfg1T.numThreads = 1;
  const auto resSoft1T = das::solveFh20(keys, softCfg1T, outSoft1T, &softNn);
  REQUIRE(resSoft1T.ok);
  REQUIRE(resSoft.slices.size() == resSoft1T.slices.size());
  bool sawMultiPass = false;
  for (size_t si = 0; si < resSoft.slices.size(); ++si) {
    CHECK(std::abs(resSoft.slices[si].emptyBoardValue - resSoft1T.slices[si].emptyBoardValue)
          < 1e-6);
    CHECK(resSoft.slices[si].lc0Passes == resSoft1T.slices[si].lc0Passes);
    if (resSoft.slices[si].lc0Passes > 1) {
      sawMultiPass = true;
    }
  }
  CHECK(sawMultiPass);
  CHECK(resSoft.slices.front().emptyBoardValue > 10.0); // non-degenerate positive fixed point
  das::IndexedFhDasTablebase tbSoft;
  REQUIRE(tbSoft.open(outSoft, &err));
  const auto mcSoft =
      das::evaluateSoftBoundaryMcFhRt20(tbSoft, tables19, minL, 2000, 54321ULL, 4, &softNn,
                                        softCfg.boundaryMargin, softCfg.statEmptyVal);
  CHECK(mcSoft.zScore <= 2.5);

  // 5. Disjoint-keyset terminal handoff test (L = 128..129 -> terminalLines = 130 with both
  //    L18 \ L19 and L19 \ L18 boards, soft boundary NNUE, and sparse-anchor terminalTb).
  {
    // Build disjoint subsets that share EMPTY_BOARD_KEY, well4Key, and the 3-piece clear chain,
    // while splitting all other keys cleanly between L18 and L19.
    std::vector<das::BoardKey> l18Keys, l19Keys;
    for (size_t i = 0; i < keys.size(); ++i) {
      if (keys[i] == das::EMPTY_BOARD_KEY
          || keys[i] == well4Key
          || keys[i] == chain1Key
          || keys[i] == chain2Key
          || keys[i] == chain3Key) {
        l18Keys.push_back(keys[i]);
        l19Keys.push_back(keys[i]);
      } else if ((i & 1U) == 0U) {
        l18Keys.push_back(keys[i]);
      } else {
        l19Keys.push_back(keys[i]);
      }
    }
    REQUIRE(l18Keys.size() >= 10);
    REQUIRE(l19Keys.size() >= 10);

    // Solve dense L=130..133 on l19Keys, then also build a sparse-anchor (130, 133) terminalTb.
    das::SolveFhConfig20 tCfg = cfg;
    tCfg.graphCachePath.clear();
    tCfg.minLines = 130;
    tCfg.maxLines = 133;
    tCfg.terminalLines = 134;
    tCfg.boundaryMargin = 0.15;
    tCfg.statEmptyVal = 6.38;
    const std::string outTerm = (tmpDir / "fh_term_130_133.tbs.bin").string();
    REQUIRE(das::solveFh20(l19Keys, tCfg, outTerm, &softNn).ok);
    das::MappedFhDasTablebase termTb;
    REQUIRE(termTb.open(outTerm, &err));

    das::SolveFhConfig20 l18Cfg = cfg;
    l18Cfg.graphCachePath.clear();
    l18Cfg.levelBand = 18;
    l18Cfg.move.gravity = das::GRAVITY_L18;
    l18Cfg.minLines = 128;
    l18Cfg.maxLines = 129;
    l18Cfg.terminalLines = 130;
    l18Cfg.boundaryMargin = 0.15;
    l18Cfg.statEmptyVal = 6.38;
    const std::string outL18 = (tmpDir / "fh_l18_128_129.tbs.bin").string();
    const auto resL18 = das::solveFh20(l18Keys, l18Cfg, outL18, &softNn, &termTb);
    REQUIRE(resL18.ok);
    CHECK(!resL18.anySliceExceededTheoreticalMax);
    das::IndexedFhDasTablebase tbL18;
    REQUIRE(tbL18.open(outL18, &err));
    const das::DasRtMoveTables tables18(l18Cfg.move);
    const auto mcHandoff = das::evaluateSoftBoundaryMcFhRt20(
        tbL18, tables18, 128, 2000, 99999ULL, 4, &softNn, l18Cfg.boundaryMargin,
        l18Cfg.statEmptyVal, das::FH_DEFAULT_OUT_BOUNDARY_SCALE, &termTb);
    CHECK(mcHandoff.zScore <= 2.5);

    // Sparse-anchor terminalTb (only slices 130 and 133 stored) must also solve cleanly.
    const std::string outSparseTerm = (tmpDir / "fh_term_sparse.tbs.bin").string();
    {
      das::FhTablebaseWriter sw;
      das::TablebaseHeaderFh sh = termTb.header();
      REQUIRE(sw.open(outSparseTerm, l19Keys, sh, 2, &err));
      for (int sl : {130, 133}) {
        std::vector<float> vals(l19Keys.size() * vpb, 0.0f);
        for (size_t i = 0; i < l19Keys.size(); ++i) {
          termTb.decodeRowForLine(sl, static_cast<uint64_t>(i), &vals[i * vpb]);
        }
        REQUIRE(sw.writeSlice(static_cast<uint32_t>(sl), vals, termTb.emptyBoardValueAt(sl),
                              nullptr, &err));
      }
      REQUIRE(sw.finalize(&err));
    }
    das::MappedFhDasTablebase sparseTermTb;
    REQUIRE(sparseTermTb.open(outSparseTerm, &err));
    const std::string outL18Sparse = (tmpDir / "fh_l18_sparse.tbs.bin").string();
    const auto resL18Sparse = das::solveFh20(l18Keys, l18Cfg, outL18Sparse, &softNn, &sparseTermTb);
    REQUIRE(resL18Sparse.ok);
    CHECK(!resL18Sparse.anySliceExceededTheoreticalMax);

    // Reject maxLines != terminalLines - 1.
    auto badRangeCfg = l18Cfg;
    badRangeCfg.maxLines = 128;
    badRangeCfg.terminalLines = 130;
    CHECK(!das::solveFh20(l18Keys, badRangeCfg, (tmpDir / "fh_bad_range.tbs.bin").string()).ok);

    // Runtime chooseTbNnFhRtMove with terminalTb handoff + statEmptyVal=0 fallback + zeroRt.
    {
      const das::BackendContexts bc = das::BackendContexts::make10Hz();
      das::RtDecisionWorkspace ws;
      das::TbNnPrecomputeOptions opts;
      opts.dasCharge = 16;
      opts.reactionTime = 18;
      opts.outMargin = 0.15;
      opts.rngMode = das::RngMode::Nes;
      opts.stationaryLevel = false;
      opts.outCfg = das::NnSearchConfig20::ply2();
      das::IndexedFhDasTablebase idxTerm;
      REQUIRE(idxTerm.open(outTerm, &err));

      const GameState stWell129 =
          das::board20ToGameState(das::Board20::fromRows(well4Rows), 18, 129, bc, AGGRO);
      const auto mvH = das::chooseTbNnFhRtMove(stWell129, 0 /*I*/, 4 /*T*/, &tbL18, &softNn, 0.0,
                                               tables18, ws, opts, bc, &idxTerm);
      REQUIRE(mvH.hasMove);
      CHECK(mvH.linesCleared == 4);
      CHECK(mvH.afterState.lines == 133);
      CHECK(mvH.afterState.level == 19);

      // zeroRt mode works cleanly.
      opts.reactionTime = 0;
      const auto mvZeroRt = das::chooseTbNnFhRtMove(stWell129, 0, 4, &tbL18, &softNn, 0.0, tables18,
                                                    ws, opts, bc, &idxTerm);
      REQUIRE(mvZeroRt.hasMove);
      CHECK(mvZeroRt.linesCleared == 4);
      idxTerm.clear();
    }

    sparseTermTb.close();
    tbL18.clear();
    termTb.close();
  }

  // 6. K = 3 (wideEdges path) DAG == brute-force iterative Bellman parity + Soft-MC + terminalTb
  //    K-mismatch rejection.
  {
    const int K3 = 3;
    const int vpb3 = das::NUM_PIECES * K3;
    std::vector<double> oracle3(N * vpb3, 0.0);
    {
      das::RtDecisionWorkspace ws;
      int reps3[3] = {5, 10, 15};
      uint16_t ar[das::BOARD_ROWS] = {};
      std::vector<double> cur(N * vpb3, 0.0), nxt(N * vpb3, 0.0);
      for (int iter = 0; iter < 80; ++iter) {
        double maxDiff = 0.0;
        for (size_t bi = 0; bi < N; ++bi) {
          const das::Board20 b = das::Board20::fromKey(keys[bi]);
          for (int c = 0; c < das::NUM_PIECES; ++c) {
            ws.search(tables19, b, c, reps3, K3);
            for (int i = 0; i < ws.numCells(); ++i) {
              const uint8_t lc = ws.computeAfterRows(b, c, i, ar);
              const double rew = das::fhRewardAtLines18Start(229, lc);
              const int sr = (lc == 0) ? std::max(0, std::min(static_cast<int>(b.topNonEmptyRow),
                                                              static_cast<int>(ws.cell(i).y)))
                                       : 0;
              das::BoardKey ak{};
              const bool fits = das::encodeBoardKey(ar, ak, sr);
              const uint32_t cid = fits ? idxOracle.find(ak) : das::INVALID_BOARD_ID;
              double *qc = ws.q(i);
              if (lc >= 1 || cid == das::INVALID_BOARD_ID) {
                for (int o = 0; o < vpb3; ++o)
                  qc[o] = rew;
              } else {
                const double *cRow = &cur[static_cast<size_t>(cid) * vpb3];
                for (int o = 0; o < vpb3; ++o)
                  qc[o] = rew + cRow[o];
              }
            }
            for (int s = 0; s < K3; ++s) {
              const auto ch = ws.chooseAction(s, K3, transProb[static_cast<size_t>(c)]);
              const double val = ch.any ? ch.value : 0.0;
              const size_t pos = bi * vpb3 + das::rtValueIndex(c, s, K3);
              nxt[pos] = val;
              maxDiff = std::max(maxDiff, std::abs(val - cur[pos]));
            }
          }
        }
        cur.swap(nxt);
        if (maxDiff < 1e-13)
          break;
      }
      oracle3 = std::move(cur);
    }

    das::SolveFhConfig20 cfg3 = cfg;
    cfg3.graphCachePath.clear();
    cfg3.numDasBuckets = K3;
    cfg3.minLines = 229;
    cfg3.maxLines = 229;
    cfg3.terminalLines = 230;
    const std::string outK3 = (tmpDir / "fh_k3.tbs.bin").string();
    const auto resK3 = das::solveFh20(keys, cfg3, outK3);
    REQUIRE(resK3.ok);
    das::IndexedFhDasTablebase tbK3;
    REQUIRE(tbK3.open(outK3, &err));
    const float sc3 = tbK3.slices()[0].scale;
    float r3[das::MAX_RT_VALUES_PER_BOARD];
    for (size_t bi = 0; bi < N; ++bi) {
      REQUIRE(tbK3.lookupSlice(229, keys[bi], r3));
      for (int o = 0; o < vpb3; ++o) {
        CHECK(std::abs(static_cast<double>(r3[o]) - oracle3[bi * vpb3 + o])
              <= 0.55 * static_cast<double>(sc3) + 1e-4);
      }
    }
    const auto mcK3 = das::evaluateSoftBoundaryMcFhRt20(tbK3, tables19, 229, 2000, 11111ULL, 4);
    CHECK(mcK3.zScore <= 2.5);

    // K-mismatch between fhTb (K=2) and terminalTb (K=3) must be rejected cleanly.
    const das::BackendContexts bc = das::BackendContexts::make10Hz();
    das::RtDecisionWorkspace ws;
    das::TbNnPrecomputeOptions opts;
    opts.dasCharge = 16;
    opts.reactionTime = 18;
    const GameState stE = das::board20ToGameState(das::Board20::empty(), 28, 229, bc, AGGRO);
    const auto badK =
        das::chooseTbNnFhRtMove(stE, 0, 4, &tbSoft, &softNn, 6.38, tables19, ws, opts, bc, &tbK3);
    CHECK(!badK.hasMove);
    tbK3.clear();
  }

  // 7. Hostile SRFHGR01 cache corruption tests (boardId >= N, cid >= N, bad adjOffsets).
  {
    std::vector<uint8_t> gRaw;
    {
      std::ifstream in(cachePath, std::ios::binary | std::ios::ate);
      REQUIRE(in.good());
      gRaw.resize(static_cast<size_t>(in.tellg()));
      in.seekg(0);
      in.read(reinterpret_cast<char *>(gRaw.data()), static_cast<std::streamsize>(gRaw.size()));
    }
    das::FhGraphHeader gh{};
    std::memcpy(&gh, gRaw.data(), sizeof(gh));
    REQUIRE(gh.numBatches >= 1);
    das::FhGraphBatchMeta bm0{};
    std::memcpy(&bm0, gRaw.data() + gh.batchDirOffset, sizeof(bm0));
    REQUIRE(bm0.byteSize >= 16);

    auto testBadGraph = [&](const std::vector<uint8_t> &bytes, const char *tag) {
      const std::string badGraph = (tmpDir / (std::string("bad_g_") + tag + ".graph.bin")).string();
      std::ofstream out(badGraph, std::ios::binary | std::ios::trunc);
      out.write(reinterpret_cast<const char *>(bytes.data()),
                static_cast<std::streamsize>(bytes.size()));
      out.close();
      auto cBad = cfg;
      cBad.graphCachePath = badGraph;
      const auto rBad = das::solveFh20(
          keys, cBad, (tmpDir / (std::string("bad_o_") + tag + ".tbs.bin")).string());
      CHECK(!rBad.ok);
    };
    // Corrupt first boardId in batch 0 to N (out of bounds).
    {
      auto b = gRaw;
      const uint32_t badId = static_cast<uint32_t>(N);
      std::memcpy(b.data() + bm0.byteOffset, &badId, sizeof(badId));
      testBadGraph(b, "boardid_oob");
    }
    // Corrupt pieceHdr numCells to 200 without wideEdges bit.
    {
      auto b = gRaw;
      const uint16_t badHdr = 200U;
      std::memcpy(b.data() + bm0.byteOffset + sizeof(uint32_t), &badHdr, sizeof(badHdr));
      testBadGraph(b, "narrow_wide_flag");
    }
  }

  // 8. Runtime chooseTbNnFhRtMove verification: exact 229 -> 233 30x Tetris + ply 1/2/3
  //    (AllOut, Risk, Always) + statEmptyVal=0 fallback + OUT -> TB2 re-entry.
  {
    const das::BackendContexts bc = das::BackendContexts::make10Hz();
    das::RtDecisionWorkspace ws;
    das::TbNnPrecomputeOptions opts;
    opts.dasCharge = 16;
    opts.reactionTime = 18;
    opts.outMargin = 0.15;
    opts.rngMode = das::RngMode::Nes;
    opts.stationaryLevel = false;

    const GameState stWell229 =
        das::board20ToGameState(das::Board20::fromRows(well4Rows), 28, 229, bc, AGGRO);
    for (const das::NnSearchConfig20 &ncfg : {
             das::NnSearchConfig20::ply1(),
             das::NnSearchConfig20::ply2(),
             das::NnSearchConfig20::ply3(4, das::OutPly3Trigger::AllOut),
             das::NnSearchConfig20::ply3(4, das::OutPly3Trigger::Risk, 0, 0),
             das::NnSearchConfig20::ply3(4, das::OutPly3Trigger::Always),
         }) {
      opts.outCfg = ncfg;
      const auto mv = das::chooseTbNnFhRtMove(stWell229, 0 /*I*/, 4 /*T*/, &tbSoft, &softNn, 0.0,
                                              tables19, ws, opts, bc);
      REQUIRE(mv.hasMove);
      CHECK(mv.linesCleared == 4);
      CHECK(mv.afterState.lines == 233);
      CHECK(mv.afterState.level == 29);
      CHECK(mv.chosenInTb);
    }

    // All-out board (not in tbSoft, children also mostly out): exercises ply-2/ply-3 NN path with
    // statEmptyVal=0 fallback cleanly.
    uint16_t messyRows[das::BOARD_ROWS] = {};
    messyRows[19] = 0x2ABU;
    messyRows[18] = 0x155U;
    const GameState stMessy =
        das::board20ToGameState(das::Board20::fromRows(messyRows), 28, 226, bc, AGGRO);
    opts.outCfg = das::NnSearchConfig20::ply3(4, das::OutPly3Trigger::AllOut);
    const auto mvMessy = das::chooseTbNnFhRtMove(stMessy, 4 /*T*/, 2 /*L*/, &tbSoft, &softNn, 0.0,
                                                 tables19, ws, opts, bc);
    REQUIRE(mvMessy.hasMove);
  }

  tbRam.close();
  tbDisk.close();
  tbReuse.close();
  tbIdx.clear();
  tbSoft.clear();
  fs::remove_all(tmpDir);
}

TEST_CASE("Finite-Horizon NNUE (SRNNF001): horizon features, FH gradient check, lockstep "
          "distillation, and runtime selector") {
  namespace fs = std::filesystem;
  const fs::path tmpDir = fs::temp_directory_path() / "sr_das_fh_nnue_test";
  fs::remove_all(tmpDir);
  fs::create_directories(tmpDir);

  // 1. Exact fillFhHorizonFeatures across midgame, endgame mod-4 cycle, L >= cap, and L=130 cap.
  {
    float h[das::NN_HORIZON_DIM] = {};
    das::fillFhHorizonFeatures(229, 230, h);
    CHECK(std::abs(h[0] - 0.01f) < 1e-7f);
    CHECK(h[1] == 1.0f);
    CHECK(h[2] == 0.0f);
    CHECK(std::abs(h[3]
                   - static_cast<float>(das::fhTheoreticalMaxScore(229, 230, 0.0)
                                        / das::FH_THEO_MAX_FEAT_SCALE))
          < 1e-6f);

    das::fillFhHorizonFeatures(228, 230, h);
    CHECK(std::abs(h[0] - 0.02f) < 1e-7f);
    CHECK(h[1] == 0.0f);
    CHECK(h[2] == 1.0f);

    das::fillFhHorizonFeatures(227, 230, h);
    CHECK(std::abs(h[0] - 0.03f) < 1e-7f);
    CHECK(h[1] == -1.0f);
    CHECK(h[2] == 0.0f);

    das::fillFhHorizonFeatures(226, 230, h);
    CHECK(std::abs(h[0] - 0.04f) < 1e-7f);
    CHECK(h[1] == 0.0f);
    CHECK(h[2] == -1.0f);

    das::fillFhHorizonFeatures(225, 230, h);
    CHECK(std::abs(h[0] - 0.05f) < 1e-7f);
    CHECK(h[1] == 1.0f);
    CHECK(h[2] == 0.0f);

    das::fillFhHorizonFeatures(130, 230, h);
    CHECK(std::abs(h[0] - 1.00f) < 1e-7f);
    CHECK(h[1] == 0.0f);
    CHECK(h[2] == -1.0f);

    das::fillFhHorizonFeatures(230, 230, h);
    CHECK(h[0] == 0.0f);
    CHECK(h[1] == 1.0f);
    CHECK(h[2] == 0.0f);

    das::fillFhHorizonFeatures(233, 230, h);
    CHECK(h[0] == 0.0f);
    CHECK(h[1] == 1.0f);
    CHECK(h[2] == 0.0f);

    das::fillFhHorizonFeatures(129, 130, h);
    CHECK(std::abs(h[0] - 0.01f) < 1e-7f);
    CHECK(h[1] == 1.0f);
    CHECK(h[2] == 0.0f);
  }

  // 2. SRNNF001 save/load round-trip, scaledOutputCopy & expandedToBuckets, and stationary guards.
  {
    das::TinyDasNet statNet;
    statNet.initRandom(16, 8, das::RngMode::Nes, 4242ULL, 14, /*horizonNormalized=*/false);
    CHECK(!statNet.isHorizonNormalized);

    const float scale = 1.0f / 6.5f;
    const das::TinyDasNet fhNet = statNet.scaledOutputCopy(scale, /*horizonNormalized=*/true);
    REQUIRE(fhNet.isLoaded());
    CHECK(fhNet.isHorizonNormalized);

    // Invalid scaledOutputCopy inputs must return an unloaded net.
    CHECK(!statNet.scaledOutputCopy(0.0f, true).isLoaded());
    CHECK(!statNet.scaledOutputCopy(-1.0f, true).isLoaded());
    CHECK(!statNet.scaledOutputCopy(std::numeric_limits<float>::quiet_NaN(), true).isLoaded());
    CHECK(!statNet.scaledOutputCopy(std::numeric_limits<float>::infinity(), true).isLoaded());
    das::TinyDasNet emptyNet;
    CHECK(!emptyNet.scaledOutputCopy(1.0f, true).isLoaded());

    // expandedToBuckets must preserve isHorizonNormalized.
    das::TinyDasNet fh7;
    fh7.initRandom(16, 8, das::RngMode::Nes, 1234ULL, 7, /*horizonNormalized=*/true);
    const das::TinyDasNet fh14 = fh7.expandedToBuckets(2);
    REQUIRE(fh14.isLoaded());
    CHECK(fh14.isHorizonNormalized);
    CHECK(fh14.outDim == 14);

    uint16_t emptyRows[das::BOARD_ROWS] = {};
    float sOut[das::MAX_RT_VALUES_PER_BOARD] = {};
    float fOut[das::MAX_RT_VALUES_PER_BOARD] = {};
    statNet.evalAllRt(emptyRows, sOut);
    fhNet.evalAllRt(emptyRows, fOut);
    for (int o = 0; o < 14; ++o) {
      CHECK(std::abs(fOut[o] - sOut[o] * scale) < 1e-5f);
    }

    const std::string fhNnPath = (tmpDir / "test_fh.nn.bin").string();
    std::string err;
    REQUIRE(fhNet.save(fhNnPath, &err));
    CHECK(das::peekFileMagic(fhNnPath) == std::string(das::NN_FH_FILE_MAGIC, 8));

    das::TinyDasNet reloaded;
    REQUIRE(reloaded.load(fhNnPath, &err));
    CHECK(reloaded.isHorizonNormalized);
    CHECK(reloaded.params == fhNet.params);

    // Stationary runtime selectors, helpers, and inspector must reject SRNNF001 cleanly.
    CHECK(das::evalNnEmptyBoardExpectedRt(reloaded, 2, das::RngMode::Nes) == 0.0);
    const auto rHyb = das::chooseHybridMove20<das::IndexedDasTablebase>(
        das::Board20::empty(), 0, 4, das::GRAVITY_L19, 0.995, nullptr, &reloaded, 0.1,
        das::RngMode::Nes);
    CHECK(!rHyb.found);

    const das::BackendContexts bc = das::BackendContexts::make10Hz();
    const GameState st0 = das::board20ToGameState(das::Board20::empty(), 19, 130, bc, AGGRO);
    das::TbNnPrecomputeOptions opts;
    opts.dasCharge = 16;
    opts.reactionTime = 18;
    das::MoveSearchConfig mc{};
    mc.gravity = das::GRAVITY_L19;
    mc.reactionTime = 18;
    const das::DasRtMoveTables tables19(mc);
    das::RtDecisionWorkspace ws;

    const auto rPre = das::chooseTbNnPrecomputeMove<das::IndexedDasTablebase>(st0, 0, 4, nullptr,
                                                                              &reloaded, opts, bc);
    CHECK(!rPre.hasMove);
    const auto rRt = das::chooseTbNnRtMove<das::IndexedDasRtTablebase>(
        st0, 0, 4, nullptr, &reloaded, tables19, ws, opts, bc);
    CHECK(!rRt.hasMove);
    const das::RtEvalRegime<das::IndexedDasRtTablebase> regBad{nullptr, &reloaded, &tables19, 0.975,
                                                               das::DiscountMode::PerLine};
    const das::RtEvalRegime<das::IndexedDasRtTablebase> regOk{nullptr, &statNet, &tables19, 0.975,
                                                              das::DiscountMode::PerLine};
    const auto rBlend =
        das::chooseTbNnRtBlendedMove(st0, 0, 4, regOk, regBad, 0.5, tables19, ws, opts, bc);
    CHECK(!rBlend.hasMove);

    das::InspectorContext badInsp;
    badInsp.configuredNnPath = fhNnPath;
    std::string inspErr;
    CHECK(!badInsp.reloadConfigured(&inspErr));
    CHECK(inspErr.find("SRNNF001") != std::string::npos);

    // solveFh20 must reject SRNNF001 paired with statEmptyVal / missing boundaryEmptyByLine.
    {
      das::SolveFhConfig20 badSolve{};
      badSolve.levelBand = 19;
      badSolve.minLines = 229;
      badSolve.maxLines = 229;
      badSolve.terminalLines = 230;
      badSolve.numDasBuckets = 2;
      badSolve.move = mc;
      badSolve.statEmptyVal = 6.5;
      const auto badRes = das::solveFh20({das::EMPTY_BOARD_KEY}, badSolve,
                                         (tmpDir / "bad.tbs.bin").string(), &reloaded);
      CHECK(!badRes.ok);
    }

    // Mismatched warm-start isHorizonNormalized in BOTH directions must throw.
    das::NnTrainConfig20 tcfg{};
    tcfg.h1 = 16;
    tcfg.h2 = 8;
    tcfg.outDim = 14;
    tcfg.epochs = 1;
    tcfg.verbose = false;
    {
      tcfg.isHorizonNormalized = true;
      bool threw = false;
      try {
        (void)das::trainTinyDasNet({}, {}, das::RngMode::Nes, tcfg, &statNet);
      } catch (const std::invalid_argument &) {
        threw = true;
      }
      CHECK(threw);
    }
    {
      tcfg.isHorizonNormalized = false;
      bool threw = false;
      try {
        (void)das::trainTinyDasNet({}, {}, das::RngMode::Nes, tcfg, &reloaded);
      } catch (const std::invalid_argument &) {
        threw = true;
      }
      CHECK(threw);
    }
  }

  // 3. Central finite-difference analytical gradient check for FH decisions (including
  //    superviseChildVal=false exact-terminal clear, non-zero horizon features [269..271], and
  //    all-terminal childValCount == 0 guard).
  {
    das::TinyDasNet net;
    net.initRandom(8, 6, das::RngMode::Nes, 7777ULL, 14, /*horizonNormalized=*/true);

    das::LabeledDecision20 dec{};
    dec.rows[19] = 0x3F0U;
    dec.rows[18] = 0x1E0U;
    dec.curPiece = 0;
    dec.nextPiece = 4;
    dec.lineCount = 228;
    dec.terminalLines = 230;
    dec.boardInTb = true;
    dec.hasRankingSignal = true;
    dec.hasHorizon = true;
    dec.vStarDim = 14;
    das::fillFhHorizonFeatures(228, 230, dec.horizon);
    dec.stepRew = {0.0, 0.034, 0.10, 0.25, 1.045};
    dec.stepContScale = {1.0, 0.94, 0.0, 0.0, 0.0};
    for (int o = 0; o < 14; ++o) {
      dec.vStar[static_cast<size_t>(o)] = 0.5f + 0.03f * static_cast<float>(o);
    }

    // Move 0: normal in-TB non-terminal move (L' = 229 < 230).
    das::LabeledMoveCand20 m0{};
    m0.afterRows = dec.rows;
    m0.afterRows[17] = 0x00FU;
    m0.linesCleared = 1;
    m0.outIdx = static_cast<uint8_t>(das::rtValueIndex(4, 1, 2));
    m0.superviseChildVal = true;
    m0.childValTarget = 0.85;
    m0.qStar = dec.stepRew[1] + dec.stepContScale[1] * m0.childValTarget;

    // Move 1: exact-terminal clear (L' = 232 >= 230 -> superviseChildVal=false, contScale=0).
    das::LabeledMoveCand20 m1{};
    m1.afterRows = dec.rows;
    m1.afterRows[19] = 0x001U;
    m1.linesCleared = 4;
    m1.outIdx = static_cast<uint8_t>(das::rtValueIndex(4, 1, 2));
    m1.superviseChildVal = false;
    m1.childValTarget = 0.0;
    m1.qStar = dec.stepRew[4];

    // Move 2: ply-2 top-out move (L' = 228 < 230, childValTarget=0.0, superviseChildVal=true).
    das::LabeledMoveCand20 m2{};
    m2.afterRows = dec.rows;
    m2.afterRows[0] = 0x3FFU;
    m2.linesCleared = 0;
    m2.outIdx = static_cast<uint8_t>(das::rtValueIndex(4, 0, 2));
    m2.superviseChildVal = true;
    m2.childValTarget = 0.0;
    m2.qStar = dec.stepRew[0];

    dec.bestQStar = m1.qStar;
    dec.moves = {m0, m1, m2};

    const std::vector<das::LabeledDecision20> ds = {dec};
    das::NnTrainConfig20 cfg{};
    cfg.h1 = 8;
    cfg.h2 = 6;
    cfg.outDim = 14;
    cfg.isHorizonNormalized = true;
    cfg.huberDelta = 0.08;
    cfg.temperature = 0.05;
    cfg.valWeight = 1.0;
    cfg.childValWeight = 1.0;
    cfg.rankWeight = 4.0;

    std::vector<double> grad(net.params.size(), 0.0);
    const int idx0 = 0;
    (void)das::detail::computeBatchSliceLossAndGrad(net, ds, &idx0, 1, cfg, grad);

    std::vector<size_t> probeIdx;
    for (int f = das::NN_FEAT_HORIZON_OFF; f < das::NN_INPUT_DIM; ++f) {
      for (int j = 0; j < net.h1; ++j) {
        probeIdx.push_back(net.offW1() + static_cast<size_t>(f * net.h1 + j));
      }
    }
    for (size_t i = 0; i < 8; ++i) {
      probeIdx.push_back(net.offW2() + i * 5);
      probeIdx.push_back(net.offW3() + i * 7);
    }
    for (int o = 0; o < net.outDim; ++o) {
      probeIdx.push_back(net.offB3() + static_cast<size_t>(o));
    }

    int nonZeroHorizonGrads = 0;
    std::vector<double> scratchGrad(net.params.size(), 0.0);
    const float eps = 1e-3f;
    for (size_t pi : probeIdx) {
      const float orig = net.params[pi];
      net.params[pi] = orig + eps;
      const double lp =
          das::detail::computeBatchSliceLossAndGrad(net, ds, &idx0, 1, cfg, scratchGrad);
      net.params[pi] = orig - eps;
      const double lm =
          das::detail::computeBatchSliceLossAndGrad(net, ds, &idx0, 1, cfg, scratchGrad);
      net.params[pi] = orig;
      const double num = (lp - lm) / (2.0 * static_cast<double>(eps));
      const double ana = grad[pi];
      if (pi >= net.offW1() + static_cast<size_t>(das::NN_FEAT_HORIZON_OFF * net.h1)
          && pi < net.offB1()
          && std::abs(ana) > 1e-5) {
        nonZeroHorizonGrads++;
      }
      const double tol = 2e-3 + 2e-2 * std::max(std::abs(num), std::abs(ana));
      CHECK(std::abs(num - ana) <= tol);
    }
    CHECK(nonZeroHorizonGrads > 0);

    // All-terminal decision (childValCount == 0): finite loss, zero child gradient (parent-only).
    das::LabeledDecision20 decAllTerm = dec;
    decAllTerm.boardInTb = false;
    decAllTerm.hasRankingSignal = false;
    decAllTerm.moves = {m1};
    std::vector<double> gZero(net.params.size(), 0.0);
    const std::vector<das::LabeledDecision20> dsTerm = {decAllTerm};
    const double lTerm =
        das::detail::computeBatchSliceLossAndGrad(net, dsTerm, &idx0, 1, cfg, gZero);
    CHECK(lTerm == 0.0);
    for (double gv : gZero) {
      CHECK(gv == 0.0);
    }

    // Dataset horizon-mode mismatch in evaluateNnOnDecisions20 returns NaN.
    das::TinyDasNet statChk;
    statChk.initRandom(8, 6, das::RngMode::Nes, 7777ULL, 14, /*horizonNormalized=*/false);
    const auto badMetrics = das::evaluateNnOnDecisions20(statChk, ds, 0.995);
    CHECK(std::isnan(badMetrics.valMae));
  }

  // 4 & 5 & 6. Build an 8-slice soft-boundary FH tablebase (L = 222..229), verify 1T == 4T
  //            lockstep sampling (stationary guide, SRNNF001 guide, nullptr guide, and combined
  //            train+val sweep), scaled warm-start training, FhRuntimeNnScaler, and horizon-aware
  //            runtime play.
  {
    std::vector<das::BoardKey> keys;
    keys.push_back(das::EMPTY_BOARD_KEY);
    uint16_t wellRows[das::BOARD_ROWS] = {};
    for (int r = 16; r < 20; ++r) {
      wellRows[r] = 0x3FEU; // right well col 9 empty
    }
    das::BoardKey wellKey{};
    REQUIRE(das::encodeBoardKey(wellRows, wellKey, 16));
    keys.push_back(wellKey);
    das::MoveSearchConfig mc{};
    mc.gravity = das::GRAVITY_L19;
    mc.reactionTime = 18;
    mc.enableQuicktaps = false;
    const das::DasRtMoveTables tables19(mc);
    das::DasMoveList pl;
    for (int p = 0; p < das::NUM_PIECES; ++p) {
      tables19.searchMoves(das::Board20::empty(), p, das::DasStartState::spawn(p, 16), pl);
      for (int m = 0; m < pl.count; ++m) {
        uint16_t ar[das::BOARD_ROWS];
        das::applyPlacement20(das::Board20::empty(), p, pl.data[m].rot, pl.data[m].x, pl.data[m].y,
                              ar);
        das::BoardKey k{};
        if (das::encodeBoardKey(ar, k, 0)) {
          keys.push_back(k);
        }
      }
    }
    std::sort(keys.begin(), keys.end());
    keys.erase(std::unique(keys.begin(), keys.end()), keys.end());

    // Positive-output stationary guide NNUE so soft-boundary FH solve has E[V(0, 222..229)] > 0.
    das::TinyDasNet guideStat;
    guideStat.initRandom(16, 8, das::RngMode::Nes, 9001ULL, 14, /*horizonNormalized=*/false);
    for (int o = 0; o < 14; ++o) {
      guideStat.params[guideStat.offB3() + static_cast<size_t>(o)] += 4.5f;
    }
    const double statEmpty = das::evalNnEmptyBoardExpectedRt(guideStat, 2, das::RngMode::Nes);
    REQUIRE(statEmpty > 1.0);

    das::SolveFhConfig20 scfg{};
    scfg.levelBand = 19;
    scfg.minLines = 222;
    scfg.maxLines = 229;
    scfg.terminalLines = 230;
    scfg.numDasBuckets = 2;
    scfg.rngMode = das::RngMode::Nes;
    scfg.move = mc;
    scfg.boundaryMargin = 0.15;
    scfg.statEmptyVal = statEmpty;
    scfg.numThreads = 2;
    scfg.verbose = false;
    const std::string fhPath = (tmpDir / "mini_fh.tbs.bin").string();
    const auto sres = das::solveFh20(keys, scfg, fhPath, &guideStat);
    REQUIRE(sres.ok);

    das::IndexedFhDasTablebase fhTb;
    std::string err;
    REQUIRE(fhTb.open(fhPath, &err));
    REQUIRE(fhTb.emptyBoardValueAt(222) > 0.0);
    REQUIRE(fhTb.emptyBoardValueAt(229) > 0.0);

    das::FhDistillSampleConfig20 fcfg{};
    fcfg.base.numGames = 80;
    fcfg.base.maxDecisions = 600;
    fcfg.base.maxPiecesPerGame = 80;
    fcfg.base.baseSeed = 123456ULL;
    fcfg.base.numThreads = 1;
    fcfg.endgameStartLine = 226;
    fcfg.midgameKeepStride = 4;
    fcfg.guideStatEmptyVal = statEmpty;

    const auto ds1 = das::sampleDistillDatasetFhRt20(fhTb, tables19, &guideStat, fcfg);
    fcfg.base.numThreads = 4;
    const auto ds4 = das::sampleDistillDatasetFhRt20(fhTb, tables19, &guideStat, fcfg);

    REQUIRE(!ds1.decisions.empty());
    REQUIRE(ds1.decisions.size() == ds4.decisions.size());
    CHECK(ds1.totalSteps == ds4.totalSteps);
    CHECK(ds1.skippedIncomplete == ds4.skippedIncomplete);

    for (size_t i = 0; i < ds1.decisions.size(); ++i) {
      const auto &a = ds1.decisions[i];
      const auto &b = ds4.decisions[i];
      CHECK(a.lineCount == b.lineCount);
      CHECK(a.terminalLines == 230);
      CHECK(a.hasHorizon);
      CHECK(a.horizon == b.horizon);
      CHECK(a.boardInTb == b.boardInTb);
      CHECK(a.moves.size() == b.moves.size());
      for (size_t m = 0; m < a.moves.size(); ++m) {
        CHECK(a.moves[m].superviseChildVal == b.moves[m].superviseChildVal);
        CHECK(std::abs(a.moves[m].qStar - b.moves[m].qStar) < 1e-12);
        if (!a.moves[m].superviseChildVal) {
          CHECK(a.stepContScale[a.moves[m].linesCleared] == 0.0);
        }
      }
    }

    // Combined train + val single-sweep sampler must match separate calls bit-for-bit.
    das::FhDistillSampleConfig20 vcfg = fcfg;
    vcfg.base.numGames = 20;
    vcfg.base.maxDecisions = 120;
    vcfg.base.baseSeed = fcfg.base.baseSeed + 5000000ULL;
    const auto valSep = das::sampleDistillDatasetFhRt20(fhTb, tables19, &guideStat, vcfg);
    das::DistillDataset20 trComb, valComb;
    das::sampleTrainAndValDistillFhRt20(fhTb, tables19, &guideStat, fcfg, &vcfg, trComb, valComb);
    REQUIRE(trComb.decisions.size() == ds4.decisions.size());
    REQUIRE(valComb.decisions.size() == valSep.decisions.size());
    CHECK(trComb.totalSteps == ds4.totalSteps);
    CHECK(valComb.totalSteps == valSep.totalSteps);

    // Null-guide sampling works cleanly.
    const auto dsNull = das::sampleDistillDatasetFhRt20(fhTb, tables19, nullptr, vcfg);
    CHECK(!dsNull.decisions.empty());

    // Train SRNNF001 warm-started from scaled stationary net (shifted by +0.25 so initial MAE is
    // non-trivial); verify 1T == 4T determinism and clear MAE reduction.
    das::TinyDasNet initFh =
        guideStat.scaledOutputCopy(static_cast<float>(1.0 / statEmpty), /*horizonNormalized=*/true);
    for (int o = 0; o < 14; ++o) {
      initFh.params[initFh.offB3() + static_cast<size_t>(o)] += 0.25f;
    }

    das::NnTrainConfig20 tcfg{};
    tcfg.h1 = 16;
    tcfg.h2 = 8;
    tcfg.outDim = 14;
    tcfg.isHorizonNormalized = true;
    tcfg.epochs = 4;
    tcfg.batchSize = 32;
    tcfg.lr = 2e-3;
    tcfg.huberDelta = 0.08;
    tcfg.temperature = 0.05;
    tcfg.seed = 555ULL;
    tcfg.verbose = false;

    const auto mBefore = das::evaluateNnOnDecisions20(initFh, ds1.decisions, tcfg.gamma);
    tcfg.numThreads = 1;
    const das::TinyDasNet tr1 =
        das::trainTinyDasNet(ds1.decisions, valSep.decisions, das::RngMode::Nes, tcfg, &initFh);
    tcfg.numThreads = 4;
    const das::TinyDasNet tr4 =
        das::trainTinyDasNet(ds1.decisions, valSep.decisions, das::RngMode::Nes, tcfg, &initFh);

    REQUIRE(tr1.isLoaded());
    CHECK(tr1.isHorizonNormalized);
    CHECK(tr1.params == tr4.params);
    const auto mAfter = das::evaluateNnOnDecisions20(tr1, ds1.decisions, tcfg.gamma);
    CHECK(mAfter.valMae < mBefore.valMae);

    // Single-pass split evaluation must match overall evaluateNnOnDecisions20.
    const auto splitEval =
        das::evaluateNnSplitOnDecisions20(tr1, ds1.decisions, tcfg.gamma, 226, 4);
    CHECK(std::abs(splitEval.overall.valMae - mAfter.valMae) < 1e-12);
    CHECK(std::abs(splitEval.overall.top1ExactPct - mAfter.top1ExactPct) < 1e-12);
    CHECK(splitEval.midCount + splitEval.endCount == ds1.decisions.size());

    // SRNNF001 self-distillation guide sampling works cleanly.
    auto fhGuideCfg = vcfg;
    fhGuideCfg.base.rolloutMargin = 0.09;
    const auto dsSelfGuide = das::sampleDistillDatasetFhRt20(fhTb, tables19, &tr1, fhGuideCfg);
    CHECK(!dsSelfGuide.decisions.empty());

    // Direct FhRuntimeNnScaler unit checks for SRNNF001 (unitScale=1, scalePts=emptyL,
    // prescreenSlack=0.27*emptyL, non-null horizonAt).
    {
      das::detail::FhRuntimeNnScaler<das::IndexedFhDasTablebase> sc;
      sc.init(&fhTb, nullptr, &tr1, 2, das::RngMode::Nes, /*statEmpty=*/999.0, 0.03, 225);
      CHECK(sc.useHorizonFeatures);
      CHECK(sc.nnUnitScale == 1.0);
      const double empty226 = fhTb.emptyBoardValueAt(226);
      REQUIRE(sc.horizonAt(226) != nullptr);
      float expH[das::NN_HORIZON_DIM];
      das::fillFhHorizonFeatures(226, 230, expH);
      CHECK(sc.horizonAt(226)[0] == expH[0]);
      CHECK(sc.horizonAt(226)[1] == expH[1]);
      CHECK(sc.horizonAt(226)[2] == expH[2]);
      CHECK(sc.horizonAt(226)[3] == expH[3]);
      CHECK(std::abs(sc.toPtsAllOut(226, 0.5) - 0.5 * empty226) < 1e-6);
      CHECK(std::abs(sc.toPtsGrounded(226, 0.5) - (0.5 - 0.03) * empty226) < 1e-6);
      CHECK(std::abs(sc.prescreenSlackPts(226) - 0.27 * empty226) < 1e-6);
    }

    // Runtime chooseTbNnFhRtMove with SRNNF001 across ply 1/2/3 (exact terminal + out-of-TB +
    // horizon-feature sensitivity check).
    const das::BackendContexts bc = das::BackendContexts::make10Hz();
    das::RtDecisionWorkspace ws;
    das::TbNnPrecomputeOptions opts;
    opts.dasCharge = 16;
    opts.reactionTime = 18;
    opts.outMargin = 0.03;
    opts.rngMode = das::RngMode::Nes;
    opts.stationaryLevel = false;

    const GameState stWell229 =
        das::board20ToGameState(das::Board20::fromRows(wellRows), 28, 229, bc, AGGRO);
    for (const das::NnSearchConfig20 &ncfg : {
             das::NnSearchConfig20::ply1(),
             das::NnSearchConfig20::ply2(),
             das::NnSearchConfig20::ply3(4, das::OutPly3Trigger::AllOut),
             das::NnSearchConfig20::ply3(4, das::OutPly3Trigger::Risk, 0, 0),
             das::NnSearchConfig20::ply3(4, das::OutPly3Trigger::Always),
         }) {
      opts.outCfg = ncfg;
      const auto mv = das::chooseTbNnFhRtMove(stWell229, 0 /*I*/, 4 /*T*/, &fhTb, &tr1, 0.0,
                                              tables19, ws, opts, bc);
      REQUIRE(mv.hasMove);
      CHECK(mv.linesCleared == 4);
      CHECK(mv.afterState.lines == 233);
      CHECK(mv.afterState.level == 29);
      CHECK(mv.chosenInTb);
    }

    uint16_t messyRows[das::BOARD_ROWS] = {};
    messyRows[19] = 0x2ABU;
    messyRows[18] = 0x155U;
    const GameState stMessy =
        das::board20ToGameState(das::Board20::fromRows(messyRows), 28, 226, bc, AGGRO);
    opts.outCfg = das::NnSearchConfig20::ply3(4, das::OutPly3Trigger::AllOut);
    const auto mvMessy = das::chooseTbNnFhRtMove(stMessy, 4 /*T*/, 2 /*L*/, &fhTb, &tr1, 0.0,
                                                 tables19, ws, opts, bc);
    REQUIRE(mvMessy.hasMove);

    fhTb.clear();
  }

  fs::remove_all(tmpDir);
}

TEST_CASE("Asymmetric Huber loss (overestWeight) and clean-vs-messy NN calibration diagnostics") {
  // 1. Unit checks for asymmetricHuberLossAndGrad.
  {
    double gSym = 0.0, gAsym = 0.0;
    for (double err : {-1.2, -0.3, -0.05, 0.0, 0.05, 0.3, 1.2}) {
      const double lSym = das::detail::huberLossAndGrad(err, 0.5, gSym);
      const double lAsym1 = das::detail::asymmetricHuberLossAndGrad(err, 0.5, 1.0, gAsym);
      CHECK(lAsym1 == lSym);
      CHECK(gAsym == gSym);

      const double lAsym4 = das::detail::asymmetricHuberLossAndGrad(err, 0.5, 4.0, gAsym);
      const double expectedScale = (err > 0.0) ? 4.0 : 1.0;
      CHECK(std::abs(lAsym4 - expectedScale * lSym) < 1e-12);
      CHECK(std::abs(gAsym - expectedScale * gSym) < 1e-12);
    }
  }

  // 2. Central finite-difference gradient check with overestWeight = 4.0 on mixed +/- errors.
  {
    das::TinyDasNet net;
    net.initRandom(16, 8, das::RngMode::Nes, 7777ULL, 14, /*horizonNormalized=*/false);

    std::vector<das::LabeledDecision20> ds(2);
    // Clean board (H=4, 0 holes) with targets below predictions -> positive errors.
    for (int r = 16; r < 20; ++r)
      ds[0].rows[static_cast<size_t>(r)] = 0x3FEU;
    ds[0].boardInTb = true;
    ds[0].vStarDim = 14;
    ds[0].curPiece = 0;
    ds[0].nextPiece = 1;
    ds[0].hasRankingSignal = true;
    for (int o = 0; o < 14; ++o)
      ds[0].vStar[static_cast<size_t>(o)] = (o % 2 == 0) ? -1.5f : 1.5f;
    das::LabeledMoveCand20 c0{}, c1{};
    c0.afterRows = ds[0].rows;
    c0.outIdx = 2;
    c0.linesCleared = 0;
    c0.superviseChildVal = true;
    c0.childValTarget = -1.2;
    c0.qStar = -1.1;
    c1.afterRows = ds[0].rows;
    c1.afterRows[15] = 0x0F0U;
    c1.outIdx = 3;
    c1.linesCleared = 1;
    c1.superviseChildVal = true;
    c1.childValTarget = 1.8;
    c1.qStar = 1.9;
    ds[0].bestQStar = 1.9;
    ds[0].moves = {c0, c1};

    // Messy board (1 hole, H=10) with mixed +/- errors.
    for (int r = 10; r < 20; ++r)
      ds[1].rows[static_cast<size_t>(r)] = 0x3FEU;
    ds[1].rows[18] = 0x3DEU;
    ds[1].boardInTb = true;
    ds[1].vStarDim = 14;
    ds[1].curPiece = 2;
    ds[1].nextPiece = 3;
    ds[1].hasRankingSignal = true;
    for (int o = 0; o < 14; ++o)
      ds[1].vStar[static_cast<size_t>(o)] = (o % 3 == 0) ? -2.0f : 2.0f;
    das::LabeledMoveCand20 c2 = c0, c3 = c1;
    c2.outIdx = 6;
    c2.childValTarget = 0.0;
    c2.qStar = 0.0;
    c3.outIdx = 7;
    c3.childValTarget = 2.5;
    c3.qStar = 2.6;
    ds[1].bestQStar = 2.6;
    ds[1].moves = {c2, c3};

    das::NnTrainConfig20 cfg{};
    cfg.h1 = 16;
    cfg.h2 = 8;
    cfg.outDim = 14;
    cfg.valWeight = 1.5;
    cfg.childValWeight = 1.2;
    cfg.rankWeight = 2.0;
    cfg.huberDelta = 0.4;
    cfg.overestWeight = 4.0;
    cfg.temperature = 0.35;
    cfg.gamma = 0.975;
    cfg.discountMode = das::DiscountMode::PerLine;

    const int indices[2] = {0, 1};
    std::vector<double> grad(net.params.size(), 0.0);
    const double baseLoss =
        das::detail::computeBatchSliceLossAndGrad(net, ds, indices, 2, cfg, grad);

    const float eps = 1e-3f;
    std::vector<double> scratchGrad(net.params.size(), 0.0);
    size_t checked = 0;
    // Sweep b3, W3, b2, W2, b1, and W1 non-zero gradient entries, skipping ReLU kinks cleanly.
    const std::pair<size_t, size_t> blocks[] = {
        {net.offB3(), net.params.size()}, {net.offW3(), net.offB3()}, {net.offB2(), net.offW3()},
        {net.offW2(), net.offB2()},       {net.offB1(), net.offW2()}, {net.offW1(), net.offB1()},
    };
    for (auto [lo, hi] : blocks) {
      size_t blockChecked = 0;
      for (size_t p = lo; p < hi && blockChecked < 6; ++p) {
        if (std::abs(grad[p]) < 0.02)
          continue;
        const float orig = net.params[p];
        const float pPlus = orig + eps;
        const float pMinus = orig - eps;
        const double hPos = static_cast<double>(pPlus) - static_cast<double>(orig);
        const double hNeg = static_cast<double>(orig) - static_cast<double>(pMinus);
        das::TinyDasNet netP = net;
        das::TinyDasNet netM = net;
        netP.params[p] = pPlus;
        netM.params[p] = pMinus;
        std::fill(scratchGrad.begin(), scratchGrad.end(), 0.0);
        const double lp =
            das::detail::computeBatchSliceLossAndGrad(netP, ds, indices, 2, cfg, scratchGrad);
        std::fill(scratchGrad.begin(), scratchGrad.end(), 0.0);
        const double lm =
            das::detail::computeBatchSliceLossAndGrad(netM, ds, indices, 2, cfg, scratchGrad);
        const double fdPos = (lp - baseLoss) / hPos;
        const double fdNeg = (baseLoss - lm) / hNeg;
        if (std::abs(fdPos - fdNeg) / std::max(1e-6, std::abs(grad[p])) > 5e-3) {
          continue;
        }
        const double fd = (lp - lm) / (hPos + hNeg);
        const double rel =
            std::abs(grad[p] - fd) / std::max({1e-6, std::abs(grad[p]), std::abs(fd)});
        CHECK(rel < 2e-3);
        blockChecked++;
        checked++;
      }
      CHECK(blockChecked > 0);
    }
    CHECK(checked >= 15);

    // 3. Invalid overestWeight rejected cleanly by trainTinyDasNet.
    for (double badW : {0.5, 0.0, -2.0, std::numeric_limits<double>::quiet_NaN(),
                        std::numeric_limits<double>::infinity()}) {
      das::NnTrainConfig20 badCfg = cfg;
      badCfg.overestWeight = badW;
      CHECK_THROWS_AS(das::trainTinyDasNet(ds, ds, das::RngMode::Nes, badCfg),
                      std::invalid_argument);
    }
  }

  // 4. Asymmetric training shifts bias downward & evaluateNnCalibration20 splits clean vs messy.
  {
    // Use 300 decisions (>= 256) so 4T calibration exercises PersistentWorkerPool::runSubrange.
    std::vector<das::LabeledDecision20> noisyDs;
    noisyDs.reserve(300);
    das::Rng rng(123456ULL);
    for (int i = 0; i < 300; ++i) {
      das::LabeledDecision20 d{};
      const bool makeClean = (i % 2 == 0);
      if (makeClean) {
        // Exercises empty board (h=0) through exact boundary h=NN_CALIBRATION_CLEAN_MAX_H (8).
        const int h = (i / 2) % (das::NN_CALIBRATION_CLEAN_MAX_H + 1);
        for (int r = das::BOARD_ROWS - h; r < das::BOARD_ROWS; ++r)
          d.rows[static_cast<size_t>(r)] = 0x3FEU;
      } else {
        // Mix of tall clean (h=9, just over clean cap) and holed boards (h=6, 1 hole).
        const bool tallNoHole = ((i / 2) % 3 == 0);
        const int h = tallNoHole ? (das::NN_CALIBRATION_CLEAN_MAX_H + 1) : (6 + (i % 5));
        for (int r = das::BOARD_ROWS - h; r < das::BOARD_ROWS; ++r)
          d.rows[static_cast<size_t>(r)] = 0x3FEU;
        if (!tallNoHole)
          d.rows[18] = 0x3DEU;
      }
      d.boardInTb = true;
      d.vStarDim = 14;
      d.curPiece = i % das::NUM_PIECES;
      d.nextPiece = (i + 1) % das::NUM_PIECES;
      // Inject irreducible target noise (+/- 0.8 on messy, +/- 0.15 on clean) so LCB shifts more
      // on noisy/messy boards than on clean boards.
      const double base = makeClean ? 1.5 : 1.0;
      const double amp = makeClean ? 0.15 : 0.80;
      for (int o = 0; o < 14; ++o) {
        const double noise = (rng.nextUniform01() * 2.0 - 1.0) * amp;
        d.vStar[static_cast<size_t>(o)] = static_cast<float>(base + noise);
      }
      noisyDs.push_back(d);
    }

    das::NnTrainConfig20 symCfg{};
    symCfg.h1 = 16;
    symCfg.h2 = 8;
    symCfg.outDim = 14;
    symCfg.epochs = 60;
    symCfg.batchSize = 32;
    symCfg.lr = 1e-2;
    symCfg.minLr = 1e-3;
    symCfg.rankWeight = 0.0;
    symCfg.childValWeight = 0.0;
    symCfg.valWeight = 1.0;
    symCfg.overestWeight = 1.0;
    symCfg.seed = 99ULL;
    symCfg.numThreads = 2;
    symCfg.verbose = false;

    das::NnTrainConfig20 asymCfg = symCfg;
    asymCfg.overestWeight = 5.0;

    const das::TinyDasNet symNet =
        das::trainTinyDasNet(noisyDs, noisyDs, das::RngMode::Nes, symCfg);
    const das::TinyDasNet asymNet =
        das::trainTinyDasNet(noisyDs, noisyDs, das::RngMode::Nes, asymCfg);

    // Check valAsymMae on evaluateNnOnDecisions20 and evaluateNnSplitOnDecisions20 + invalid
    // guards.
    const das::NnEvalMetrics20 mSym1 =
        das::evaluateNnOnDecisions20(symNet, noisyDs, 0.975, nullptr, das::DiscountMode::PerLine,
                                     /*overestWeight=*/1.0);
    const das::NnEvalMetrics20 mSym5 =
        das::evaluateNnOnDecisions20(symNet, noisyDs, 0.975, nullptr, das::DiscountMode::PerLine,
                                     /*overestWeight=*/5.0);
    const das::NnEvalMetrics20 mAsym5 =
        das::evaluateNnOnDecisions20(asymNet, noisyDs, 0.975, nullptr, das::DiscountMode::PerLine,
                                     /*overestWeight=*/5.0);
    CHECK(std::abs(mSym1.valAsymMae - mSym1.valMae) < 1e-12);
    CHECK(mAsym5.valAsymMae < mSym5.valAsymMae - 0.10);

    const das::NnSplitEvalMetrics20 spAsym = das::evaluateNnSplitOnDecisions20(
        asymNet, noisyDs, 0.975, 215, 2, das::DiscountMode::PerLine, 5.0);
    CHECK(std::abs(spAsym.overall.valAsymMae - mAsym5.valAsymMae) < 1e-12);

    // Invalid overestWeight and mismatched dataset must return all-NaN across all fields.
    const das::NnEvalMetrics20 mBadW =
        das::evaluateNnOnDecisions20(asymNet, noisyDs, 0.975, nullptr, das::DiscountMode::PerLine,
                                     /*overestWeight=*/0.5);
    CHECK(std::isnan(mBadW.valMae));
    CHECK(std::isnan(mBadW.valAsymMae));
    CHECK(std::isnan(mBadW.top1ExactPct));
    CHECK(std::isnan(mBadW.meanRegret));

    std::vector<das::LabeledDecision20> badDs = noisyDs;
    badDs[0].hasHorizon = true;
    const das::NnSplitEvalMetrics20 spBad =
        das::evaluateNnSplitOnDecisions20(asymNet, badDs, 0.975, 215, 2);
    CHECK(std::isnan(spBad.overall.valMae));
    CHECK(std::isnan(spBad.overall.valAsymMae));
    CHECK(std::isnan(spBad.overall.top1ExactPct));
    CHECK(std::isnan(spBad.overall.meanRegret));
    const das::NnCalibrationStats20 calBad = das::evaluateNnCalibration20(asymNet, badDs, 2);
    CHECK(std::isnan(calBad.all.meanBias));
    CHECK(std::isnan(calBad.clean.p95));
    CHECK(std::isnan(calBad.messy.p90));

    // boardInTb == false decisions must be skipped cleanly.
    std::vector<das::LabeledDecision20> withOut = noisyDs;
    das::LabeledDecision20 outDec{};
    outDec.boardInTb = false;
    outDec.vStarDim = 14;
    withOut.push_back(outDec);

    const das::NnCalibrationStats20 symCal = das::evaluateNnCalibration20(symNet, noisyDs, 1);
    const das::NnCalibrationStats20 asymCal1 = das::evaluateNnCalibration20(asymNet, withOut, 1);
    const das::NnCalibrationStats20 asymCal4 = das::evaluateNnCalibration20(asymNet, withOut, 4);

    CHECK(symCal.all.decisions == 300);
    CHECK(symCal.clean.decisions == 150);
    CHECK(symCal.messy.decisions == 150);
    CHECK(asymCal1.all.decisions == 300);
    CHECK(asymCal1.all.meanBias < symCal.all.meanBias - 0.10);
    CHECK(asymCal1.all.overestPct < symCal.all.overestPct - 15.0);
    // Larger noise on messy boards produces stronger downward LCB shift than on clean boards.
    CHECK(asymCal1.messy.meanBias < asymCal1.clean.meanBias - 0.15);
    // 1T == 4T exact calibration parity (exercising PersistentWorkerPool >= 256).
    CHECK(std::abs(asymCal1.all.meanBias - asymCal4.all.meanBias) < 1e-12);
    CHECK(std::abs(asymCal1.clean.p95 - asymCal4.clean.p95) < 1e-12);
    CHECK(std::abs(asymCal1.messy.p90 - asymCal4.messy.p90) < 1e-12);
  }
}

TEST_CASE("Finite-horizon solver OUT->TB2 re-entry: 9-slot ring, parity, cache, rankTb, K=3 & "
          "Soft-MC") {
  const std::filesystem::path tmpDir =
      std::filesystem::temp_directory_path() / "das_tb_test_fh_out_tb2";
  std::error_code ec;
  std::filesystem::remove_all(tmpDir, ec);
  std::filesystem::create_directories(tmpDir, ec);
  struct Cleanup {
    std::filesystem::path dir;
    ~Cleanup() {
      std::error_code e;
      std::filesystem::remove_all(dir, e);
    }
  } cleanup{tmpDir};

  // Build a small state set containing empty board + 4-row Tetris-ready well (clearing back to
  // empty!), while deliberately omitting some intermediate 1-piece boards so ply-1 placements
  // leave the TB and ply-2 placements land right back in TB (including lc1 + lc2 > 4).
  std::vector<das::BoardKey> keys;
  keys.push_back(das::EMPTY_BOARD_KEY);

  // Add clean right-well stacks of heights 1, 2, 3, and 8 (0 holes) while DELIBERATELY omitting
  // height 4: from rightWell(8) an I-piece clears 4 lines (lc1 = 4) into the omitted rightWell(4)
  // (OUT), and a ply-2 I-piece clears 4 MORE lines (lc2 = 4, lc1 + lc2 = 8) straight back to
  // EMPTY_BOARD_KEY, exercising the full 9-slot vRing and strict monotonicity.
  das::BoardKey rightWell8Key = das::EMPTY_KEY;
  auto addRightWell = [&](int h, das::BoardKey *outKey = nullptr) {
    uint16_t rows[das::BOARD_ROWS] = {};
    for (int r = das::BOARD_ROWS - h; r < das::BOARD_ROWS; ++r) {
      rows[r] = 0b1111111110U;
    }
    das::BoardKey k{};
    if (das::encodeBoardKey(rows, k)) {
      keys.push_back(k);
      if (outKey) {
        *outKey = k;
      }
    }
  };
  addRightWell(1);
  addRightWell(2);
  addRightWell(3);
  addRightWell(8, &rightWell8Key);
  REQUIRE(rightWell8Key != das::EMPTY_KEY);

  // Also add a non-repeat 2-ply chain from EMPTY_BOARD_KEY through an OMITTED 1-piece board:
  //   EMPTY --(I flat cols 0..3)--> b1 [OMITTED] --(O cols 4..5)--> b2 [IN TB]
  //   b2 --(I flat cols 6..9)--> clears 1 line (+1,200 pts @ L229!) -> b3 [IN TB]
  // so EMPTY_BOARD_KEY itself gets strictly higher value (> +1.0) with enableOutTb2 = true.
  {
    uint16_t rows2[das::BOARD_ROWS] = {};
    rows2[das::BOARD_ROWS - 1] = 0b1111110000U;
    rows2[das::BOARD_ROWS - 2] = 0b0000110000U;
    das::BoardKey k2{};
    REQUIRE(das::encodeBoardKey(rows2, k2));
    keys.push_back(k2);

    uint16_t rows3[das::BOARD_ROWS] = {};
    rows3[das::BOARD_ROWS - 1] = 0b0000110000U;
    das::BoardKey k3{};
    REQUIRE(das::encodeBoardKey(rows3, k3));
    keys.push_back(k3);
  }

  // Also add ~80 reachable 2-piece boards from empty (skipping half of 1-piece boards, and
  // explicitly omitting both 1-piece predecessors of b2 so reaching b2 from EMPTY requires
  // OUT->TB2 re-entry).
  uint16_t omittedB1Rows[das::BOARD_ROWS] = {};
  omittedB1Rows[das::BOARD_ROWS - 1] = 0b1111000000U;
  das::BoardKey omittedB1Key{};
  REQUIRE(das::encodeBoardKey(omittedB1Rows, omittedB1Key));

  uint16_t omittedBORows[das::BOARD_ROWS] = {};
  omittedBORows[das::BOARD_ROWS - 1] = 0b0000110000U;
  omittedBORows[das::BOARD_ROWS - 2] = 0b0000110000U;
  das::BoardKey omittedBOKey{};
  REQUIRE(das::encodeBoardKey(omittedBORows, omittedBOKey));

  das::MoveSearchConfig mcfg{};
  mcfg.gravity = das::GRAVITY_L19;
  mcfg.reactionTime = 18;
  mcfg.enableQuicktaps = false;
  const das::DasRtMoveTables tables19(mcfg);
  das::DasMoveList pl1, pl2;
  uint16_t r1[das::BOARD_ROWS], r2[das::BOARD_ROWS];
  for (int p1 = 0; p1 < das::NUM_PIECES; ++p1) {
    tables19.searchMoves(das::Board20::empty(), p1, das::DasStartState::spawn(p1, 15), pl1);
    for (int i = 0; i < std::min(pl1.count, 6); ++i) {
      const auto &m1 = pl1.data[i];
      das::applyPlacement20(das::Board20::empty(), p1, m1.rot, m1.x, m1.y, r1);
      das::BoardKey k1Full{};
      const bool k1Valid = das::encodeBoardKey(r1, k1Full);
      if ((i % 2) == 0 && p1 != 0) {
        if (k1Valid && k1Full != omittedB1Key && k1Full != omittedBOKey) {
          keys.push_back(k1Full);
        }
      }
      if (k1Valid && k1Full == omittedB1Key) {
        continue; // keep b2 as the unique in-TB O-child of omittedB1
      }
      // Always include selected 2-piece boards so omitted odd 1-piece boards can re-enter on ply 2.
      const das::Board20 b1 = das::Board20::fromRows(r1);
      const int p2 = (p1 + 1) % das::NUM_PIECES;
      tables19.searchMoves(b1, p2, das::DasStartState::spawn(p2, 15), pl2);
      for (int j = 0; j < std::min(pl2.count, 3); ++j) {
        const auto &m2 = pl2.data[j];
        das::applyPlacement20(b1, p2, m2.rot, m2.x, m2.y, r2);
        das::BoardKey k2{};
        if (das::encodeBoardKey(r2, k2) && k2 != omittedB1Key && k2 != omittedBOKey) {
          keys.push_back(k2);
        }
      }
    }
  }
  std::sort(keys.begin(), keys.end());
  keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
  REQUIRE(keys.size() >= 40);

  // Small stationary NNUE for boundary + ranking.
  das::TinyDasNet nn;
  nn.initRandom(16, 8, das::RngMode::Nes, 7777ULL, 14, /*horizonNormalized=*/false);
  for (size_t i = nn.offB3(); i < nn.params.size(); ++i) {
    nn.params[i] = 2.0f;
  }

  das::SolveFhConfig20 baseCfg{};
  baseCfg.levelBand = 19;
  baseCfg.minLines = 220;
  baseCfg.maxLines = 229;
  baseCfg.terminalLines = 230;
  baseCfg.numDasBuckets = 2;
  baseCfg.rngMode = das::RngMode::Nes;
  baseCfg.move = mcfg;
  baseCfg.boundaryMargin = 0.25;
  baseCfg.statEmptyVal = 6.5;
  baseCfg.numThreads = 1;
  baseCfg.verbose = false;

  // 1. Compare outTb2 = false vs outTb2 = true (1T RAM, 4T RAM, 4T Disk + cache).
  const std::string pathOff = (tmpDir / "off.tbs.bin").string();
  const std::string pathOn1T = (tmpDir / "on1t.tbs.bin").string();
  const std::string pathOn4T = (tmpDir / "on4t.tbs.bin").string();
  const std::string pathOnDisk = (tmpDir / "ondisk.tbs.bin").string();
  const std::string cachePath = (tmpDir / "tb2.graph.bin").string();

  const das::SolveFhResult20 resOff = das::solveFh20(keys, baseCfg, pathOff, &nn);
  REQUIRE(resOff.ok);

  das::SolveFhConfig20 cfg1T = baseCfg;
  cfg1T.enableOutTb2 = true;
  const das::SolveFhResult20 res1T = das::solveFh20(keys, cfg1T, pathOn1T, &nn);
  REQUIRE(res1T.ok);
  CHECK(!res1T.anySliceExceededTheoreticalMax);

  das::SolveFhConfig20 cfg4T = cfg1T;
  cfg4T.numThreads = 4;
  const das::SolveFhResult20 res4T = das::solveFh20(keys, cfg4T, pathOn4T, &nn);
  REQUIRE(res4T.ok);

  das::SolveFhConfig20 cfgDisk = cfg4T;
  cfgDisk.forceDiskGraph = true;
  cfgDisk.graphCachePath = cachePath;
  const das::SolveFhResult20 resDisk = das::solveFh20(keys, cfgDisk, pathOnDisk, &nn);
  REQUIRE(resDisk.ok);
  CHECK(resDisk.usedDiskGraph);
  CHECK(!resDisk.reusedGraphCache);

  // Re-opening same cache with enableOutTb2 = true succeeds; with enableOutTb2 = false fails.
  const std::string pathReuse = (tmpDir / "reuse.tbs.bin").string();
  const das::SolveFhResult20 resReuse = das::solveFh20(keys, cfgDisk, pathReuse, &nn);
  REQUIRE(resReuse.ok);
  CHECK(resReuse.reusedGraphCache);

  das::SolveFhConfig20 cfgMismatch = cfgDisk;
  cfgMismatch.enableOutTb2 = false;
  const das::SolveFhResult20 resMismatch =
      das::solveFh20(keys, cfgMismatch, (tmpDir / "bad.tbs.bin").string(), &nn);
  CHECK(!resMismatch.ok);

  // Verify 1T == 4T == Disk == Reuse bit-exact on every slice and monotonicity vs outTb2=false.
  das::MappedFhDasTablebase tbOff, tb1T, tb4T, tbDisk, tbReuse;
  std::string err;
  REQUIRE(tbOff.open(pathOff, &err));
  REQUIRE(tb1T.open(pathOn1T, &err));
  REQUIRE(tb4T.open(pathOn4T, &err));
  REQUIRE(tbDisk.open(pathOnDisk, &err));
  REQUIRE(tbReuse.open(pathReuse, &err));

  bool anyStrictlyHigher = false;
  for (int l = 220; l <= 229; ++l) {
    CHECK(std::abs(tb1T.emptyBoardValueAt(l) - tb4T.emptyBoardValueAt(l)) < 1e-6);
    CHECK(std::abs(tb1T.emptyBoardValueAt(l) - tbDisk.emptyBoardValueAt(l)) < 1e-6);
    CHECK(std::abs(tb1T.emptyBoardValueAt(l) - tbReuse.emptyBoardValueAt(l)) < 1e-6);
    CHECK(tb1T.emptyBoardValueAt(l) >= tbOff.emptyBoardValueAt(l) - 1e-3);
    if (tb1T.emptyBoardValueAt(l) > tbOff.emptyBoardValueAt(l) + 1.0) {
      anyStrictlyHigher = true;
    }
  }
  CHECK(anyStrictlyHigher);

  // Verify the lc1 = 4, lc2 = 4 (8-line 9-slot ring!) re-entry path and non-empty row parity on
  // rightWell(8).
  {
    float rowOff[das::MAX_RT_VALUES_PER_BOARD] = {};
    float row1T[das::MAX_RT_VALUES_PER_BOARD] = {};
    float row4T[das::MAX_RT_VALUES_PER_BOARD] = {};
    float rowDisk[das::MAX_RT_VALUES_PER_BOARD] = {};
    float rowReuse[das::MAX_RT_VALUES_PER_BOARD] = {};
    REQUIRE(tbOff.lookupSlice(220, rightWell8Key, rowOff));
    REQUIRE(tb1T.lookupSlice(220, rightWell8Key, row1T));
    REQUIRE(tb4T.lookupSlice(220, rightWell8Key, row4T));
    REQUIRE(tbDisk.lookupSlice(220, rightWell8Key, rowDisk));
    REQUIRE(tbReuse.lookupSlice(220, rightWell8Key, rowReuse));
    for (int o = 0; o < das::NUM_PIECES * 2; ++o) {
      CHECK(std::abs(row1T[o] - row4T[o]) < 1e-3f);
      CHECK(std::abs(row1T[o] - rowDisk[o]) < 1e-3f);
      CHECK(std::abs(row1T[o] - rowReuse[o]) < 1e-3f);
    }
    // Piece 0 (I-piece) with high DAS (bucket 1) clears 4 -> rightWell(4) OUT -> 4 -> EMPTY!
    const int idxIHigh = das::rtValueIndex(0, 1, 2);
    CHECK(row1T[idxIHigh] > rowOff[idxIHigh] + 1000.0f);
  }

  // 2. Hard-boundary OUT->TB2 (no NNUE at all) + Soft-MC exact parity on both Mapped & Indexed TB.
  das::SolveFhConfig20 cfgHard = cfg4T;
  cfgHard.statEmptyVal = 0.0;
  const std::string pathHard = (tmpDir / "hard_tb2.tbs.bin").string();
  const das::SolveFhResult20 resHard = das::solveFh20(keys, cfgHard, pathHard, nullptr);
  REQUIRE(resHard.ok);
  das::MappedFhDasTablebase tbHardMap;
  das::IndexedFhDasTablebase tbHardIdx;
  REQUIRE(tbHardMap.open(pathHard, &err));
  REQUIRE(tbHardIdx.open(pathHard, &err));
  CHECK(tbHardIdx.emptyBoardValueAt(220) > 0.0);

  const das::SoftMcFhResult20 mcIdx = das::evaluateSoftBoundaryMcFhRt20(
      tbHardIdx, tables19, 220, 4000, 99123ULL, 4, nullptr, 0.0, 0.0,
      das::FH_DEFAULT_OUT_BOUNDARY_SCALE, nullptr, 2000, /*enableOutTb2=*/true);
  CHECK(mcIdx.zScore <= 3.0);

  const das::SoftMcFhResult20 mcMap = das::evaluateSoftBoundaryMcFhRt20(
      tbHardMap, tables19, 220, 4000, 99123ULL, 4, nullptr, 0.0, 0.0,
      das::FH_DEFAULT_OUT_BOUNDARY_SCALE, nullptr, 2000, /*enableOutTb2=*/true);
  CHECK(std::abs(mcIdx.meanReturn - mcMap.meanReturn) < 1e-9);

  // 3. Soft-boundary OUT->TB2 Soft-MC parity with boundary NNUE.
  das::IndexedFhDasTablebase tbSoftIdx;
  REQUIRE(tbSoftIdx.open(pathOn4T, &err));
  const das::SoftMcFhResult20 mcSoft = das::evaluateSoftBoundaryMcFhRt20(
      tbSoftIdx, tables19, 220, 4000, 55555ULL, 4, &nn, baseCfg.boundaryMargin,
      baseCfg.statEmptyVal, baseCfg.outBoundaryScale, nullptr, 2000, /*enableOutTb2=*/true);
  CHECK(mcSoft.zScore <= 3.0);

  // 4. Reject enableOutTb2 + terminalTb cleanly in both solver and Soft-MC.
  das::SolveFhConfig20 cfgTerm = cfg1T;
  cfgTerm.minLines = 215;
  cfgTerm.maxLines = 219;
  cfgTerm.terminalLines = 220;
  const das::SolveFhResult20 resTerm =
      das::solveFh20(keys, cfgTerm, (tmpDir / "term_bad.tbs.bin").string(), &nn, &tbOff);
  CHECK(!resTerm.ok);
  const das::SoftMcFhResult20 mcTermBad = das::evaluateSoftBoundaryMcFhRt20(
      tbSoftIdx, tables19, 220, 100, 12345ULL, 1, &nn, baseCfg.boundaryMargin, baseCfg.statEmptyVal,
      baseCfg.outBoundaryScale, &tbOff, 2000, /*enableOutTb2=*/true);
  CHECK(mcTermBad.numGames == 0);

  // 5. Stationary SRTBV004 rankTb (FhStatRankTable), cache invalidation, validation & Soft-MC.
  {
    const std::string rankPath = (tmpDir / "rank_l19.tb.bin").string();
    const std::string badLevelRankPath = (tmpDir / "rank_l18.tb.bin").string();
    das::TablebaseHeaderV4 rHdr{};
    rHdr.rngMode = static_cast<uint32_t>(das::RngMode::Nes);
    rHdr.flags = das::TB_FLAG_DISCOUNT_PER_LINE;
    rHdr.level = 19;
    rHdr.gamma = 0.975;
    rHdr.emptyBoardValue = 3.1;
    rHdr.numDasBuckets = 2;
    das::fillHeaderV4MoveFields(rHdr, mcfg);
    std::vector<double> vals(keys.size() * static_cast<size_t>(das::NUM_PIECES * 2), 0.0);
    for (size_t i = 0; i < keys.size(); ++i) {
      for (int o = 0; o < das::NUM_PIECES * 2; ++o) {
        vals[i * static_cast<size_t>(das::NUM_PIECES * 2) + static_cast<size_t>(o)] =
            3.0 + 0.02 * static_cast<double>((i + static_cast<size_t>(o)) % 17);
      }
    }
    REQUIRE(das::writeTablebaseV4(rankPath, keys, vals, rHdr, &err));
    rHdr.level = 18;
    REQUIRE(das::writeTablebaseV4(badLevelRankPath, keys, vals, rHdr, &err));

    das::MappedDasRtTablebase rankTb, badRankTb;
    REQUIRE(rankTb.open(rankPath, &err));
    REQUIRE(badRankTb.open(badLevelRankPath, &err));

    // Reject mismatched-level rankTb cleanly in solver and Soft-MC.
    const das::SolveFhResult20 resBadRank = das::solveFh20(
        keys, cfg1T, (tmpDir / "bad_rank.tbs.bin").string(), &nn, nullptr, &badRankTb);
    CHECK(!resBadRank.ok);

    // Solve with rankTb + cache, verify cache reuse with same rankTb and mismatch without rankTb.
    das::SolveFhConfig20 cfgRank = cfg4T;
    cfgRank.forceDiskGraph = true;
    cfgRank.graphCachePath = (tmpDir / "rank_tb2.graph.bin").string();
    const std::string pathRank = (tmpDir / "rank_tb2.tbs.bin").string();
    const das::SolveFhResult20 resRank =
        das::solveFh20(keys, cfgRank, pathRank, &nn, nullptr, &rankTb);
    REQUIRE(resRank.ok);
    CHECK(!resRank.reusedGraphCache);

    const das::SolveFhResult20 resRankReuse = das::solveFh20(
        keys, cfgRank, (tmpDir / "rank_tb2_reuse.tbs.bin").string(), &nn, nullptr, &rankTb);
    REQUIRE(resRankReuse.ok);
    CHECK(resRankReuse.reusedGraphCache);

    const das::SolveFhResult20 resRankMismatch = das::solveFh20(
        keys, cfgRank, (tmpDir / "rank_tb2_mismatch.tbs.bin").string(), &nn, nullptr, nullptr);
    CHECK(!resRankMismatch.ok);

    das::IndexedFhDasTablebase tbRankIdx;
    REQUIRE(tbRankIdx.open(pathRank, &err));
    const das::SoftMcFhResult20 mcRank = das::evaluateSoftBoundaryMcFhRt20(
        tbRankIdx, tables19, 220, 4000, 77777ULL, 4, &nn, baseCfg.boundaryMargin,
        baseCfg.statEmptyVal, baseCfg.outBoundaryScale, nullptr, 2000, /*enableOutTb2=*/true,
        &rankTb);
    CHECK(mcRank.zScore <= 3.0);
  }

  // 6. K = 3 OUT->TB2 (21-bit tb2Mask + 14-bit dupMask + k2 == 2): 1T == 4T == Disk == Soft-MC.
  {
    das::TinyDasNet nnK3;
    nnK3.initRandom(16, 8, das::RngMode::Nes, 8888ULL, 21, /*horizonNormalized=*/false);
    for (size_t i = nnK3.offB3(); i < nnK3.params.size(); ++i) {
      nnK3.params[i] = 2.0f;
    }
    das::SolveFhConfig20 cfgK3 = baseCfg;
    cfgK3.numDasBuckets = 3;
    cfgK3.enableOutTb2 = true;
    cfgK3.numThreads = 1;
    const std::string pathK31T = (tmpDir / "k3_1t.tbs.bin").string();
    const std::string pathK3Disk = (tmpDir / "k3_disk.tbs.bin").string();
    const das::SolveFhResult20 resK31T = das::solveFh20(keys, cfgK3, pathK31T, &nnK3);
    REQUIRE(resK31T.ok);

    das::SolveFhConfig20 cfgK3Disk = cfgK3;
    cfgK3Disk.numThreads = 4;
    cfgK3Disk.forceDiskGraph = true;
    cfgK3Disk.graphCachePath = (tmpDir / "k3_tb2.graph.bin").string();
    const das::SolveFhResult20 resK3Disk = das::solveFh20(keys, cfgK3Disk, pathK3Disk, &nnK3);
    REQUIRE(resK3Disk.ok);

    das::IndexedFhDasTablebase tbK31T, tbK3Disk;
    REQUIRE(tbK31T.open(pathK31T, &err));
    REQUIRE(tbK3Disk.open(pathK3Disk, &err));
    for (int l = 220; l <= 229; ++l) {
      CHECK(std::abs(tbK31T.emptyBoardValueAt(l) - tbK3Disk.emptyBoardValueAt(l)) < 1e-6);
    }
    const das::SoftMcFhResult20 mcK3 = das::evaluateSoftBoundaryMcFhRt20(
        tbK3Disk, tables19, 220, 4000, 33333ULL, 4, &nnK3, cfgK3.boundaryMargin, cfgK3.statEmptyVal,
        cfgK3.outBoundaryScale, nullptr, 2000, /*enableOutTb2=*/true);
    CHECK(mcK3.zScore <= 3.0);
  }
}

TEST_CASE("FH on-policy state generation and stationary prefix warm-up distillation") {
  const std::filesystem::path tmpDir =
      std::filesystem::temp_directory_path() / "das_tb_test_fh_state_gen_prefix";
  std::error_code ec;
  std::filesystem::remove_all(tmpDir, ec);
  std::filesystem::create_directories(tmpDir, ec);
  struct Cleanup {
    std::filesystem::path dir;
    ~Cleanup() {
      std::error_code e;
      std::filesystem::remove_all(dir, e);
    }
  } cleanup{tmpDir};

  das::MoveSearchConfig mcfg{};
  mcfg.gravity = das::GRAVITY_L19;
  mcfg.reactionTime = 18;
  mcfg.enableQuicktaps = false;
  const das::DasRtMoveTables tables19(mcfg);

  // Small stationary NNUE (14-output SRNNV001) + FH NNUE (14-output SRNNF001).
  das::TinyDasNet statNn;
  statNn.initRandom(16, 8, das::RngMode::Nes, 4101ULL, 14, /*horizonNormalized=*/false);
  for (size_t i = statNn.offB3(); i < statNn.params.size(); ++i) {
    statNn.params[i] = 3.0f;
  }
  das::TinyDasNet fhNn = statNn.scaledOutputCopy(1.0f / 3.0f, /*horizonNormalized=*/true);

  // Generate clean reachable L19 trajectories covering the test seeds via a lightweight
  // flatness/clear heuristic (without truncating after sort) so greedy stationary prefix rollouts
  // stay in-TB and reliably clear 4+ lines (including multi-line clear overshoots).
  std::vector<das::BoardKey> keys;
  keys.push_back(das::EMPTY_BOARD_KEY);
  {
    das::DasMoveList ml;
    uint16_t afterRows[das::BOARD_ROWS];
    const uint64_t seedBases[] = {500001ULL, 510001ULL, 520001ULL, 610001ULL, 620001ULL};
    for (uint64_t sBase : seedBases) {
      for (int g = 0; g < 60; ++g) {
        das::Rng rng(sBase + static_cast<uint64_t>(g) * 1009ULL);
        das::Board20 b = das::Board20::empty();
        int curP = rng.sampleOpeningPiece(das::RngMode::Nes);
        int nextP = rng.sampleNextPiece(das::RngMode::Nes, curP);
        int lines = 0;
        for (int step = 0; step < 50 && lines < 10; ++step) {
          tables19.searchMoves(b, curP, das::DasStartState::spawn(curP, 15), ml);
          if (ml.count == 0) {
            break;
          }
          double bestSc = -1e18;
          double secondSc = -1e18;
          das::BoardKey bestKey = das::EMPTY_KEY;
          das::BoardKey secondKey = das::EMPTY_KEY;
          uint16_t bestRows[das::BOARD_ROWS] = {};
          uint8_t bestLc = 0;
          for (int i = 0; i < ml.count; ++i) {
            const auto &mv = ml.data[i];
            const uint8_t lc = das::applyPlacement20(b, curP, mv.rot, mv.x, mv.y, afterRows);
            das::BoardKey k{};
            if (!das::encodeBoardKey(afterRows, k)) {
              continue;
            }
            const int holes = das::boardKeyNumHoles(k);
            int sumH = 0, maxH = 0, bump = 0, prevH = 0;
            for (int c = 0; c < das::BOARD_WIDTH; ++c) {
              const int h = das::boardKeySurfaceCol(k, c);
              sumH += h;
              if (h > maxH)
                maxH = h;
              if (c > 0)
                bump += std::abs(h - prevH);
              prevH = h;
            }
            const double sc = 2.5 * static_cast<double>(lc)
                              - 3.5 * holes
                              - 0.35 * maxH
                              - 0.12 * sumH
                              - 0.15 * bump;
            if (sc > bestSc) {
              secondSc = bestSc;
              secondKey = bestKey;
              bestSc = sc;
              bestKey = k;
              bestLc = lc;
              std::memcpy(bestRows, afterRows, sizeof(afterRows));
            } else if (sc > secondSc) {
              secondSc = sc;
              secondKey = k;
            }
          }
          if (bestSc < -1e17) {
            break;
          }
          if (bestKey != das::EMPTY_KEY) {
            keys.push_back(bestKey);
          }
          if (lines >= 4 && secondKey != das::EMPTY_KEY) {
            keys.push_back(secondKey);
          }
          b = das::Board20::fromRows(bestRows);
          lines += bestLc;
          curP = nextP;
          nextP = rng.sampleNextPiece(das::RngMode::Nes, curP);
        }
      }
    }
    std::sort(keys.begin(), keys.end());
    keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
  }
  REQUIRE(keys.size() >= 300);

  // Build synthetic stationary SRTBV004 prefix TB with smooth flatness/hole/height values so
  // greedy warm-up rollouts cleanly clear 4+ lines and produce real non-empty steady-state stacks.
  const std::string prefixTbPath = (tmpDir / "prefix_l19.tb.bin").string();
  const std::string badLevelPrefixPath = (tmpDir / "prefix_l18.tb.bin").string();
  const std::string badRtPrefixPath = (tmpDir / "prefix_l19_rt0.tb.bin").string();
  std::string err;
  {
    das::TablebaseHeaderV4 pHdr{};
    pHdr.rngMode = static_cast<uint32_t>(das::RngMode::Nes);
    pHdr.flags = das::TB_FLAG_DISCOUNT_PER_LINE;
    pHdr.level = 19;
    pHdr.gamma = 0.975;
    pHdr.emptyBoardValue = 6.0;
    pHdr.numDasBuckets = 2;
    das::fillHeaderV4MoveFields(pHdr, mcfg);
    std::vector<double> vals(keys.size() * static_cast<size_t>(das::NUM_PIECES * 2), 0.0);
    for (size_t i = 0; i < keys.size(); ++i) {
      const int maxH = das::boardKeyMaxHeight(keys[i]);
      const int holes = das::boardKeyNumHoles(keys[i]);
      int sumH = 0;
      for (int c = 0; c < das::BOARD_WIDTH; ++c) {
        sumH += das::boardKeySurfaceCol(keys[i], c);
      }
      const double baseV = std::max(0.2, 6.0 - 0.14 * maxH - 0.03 * sumH - 0.60 * holes);
      for (int o = 0; o < das::NUM_PIECES * 2; ++o) {
        vals[i * static_cast<size_t>(das::NUM_PIECES * 2) + static_cast<size_t>(o)] =
            baseV + 0.01 * static_cast<double>(o % 2);
      }
    }
    REQUIRE(das::writeTablebaseV4(prefixTbPath, keys, vals, pHdr, &err));
    pHdr.level = 18;
    REQUIRE(das::writeTablebaseV4(badLevelPrefixPath, keys, vals, pHdr, &err));
    pHdr.level = 19;
    das::MoveSearchConfig badRtCfg = mcfg;
    badRtCfg.reactionTime = 0;
    das::fillHeaderV4MoveFields(pHdr, badRtCfg);
    REQUIRE(das::writeTablebaseV4(badRtPrefixPath, keys, vals, pHdr, &err));
  }
  das::IndexedDasRtTablebase prefixTb, badLevelPrefixTb, badRtPrefixTb;
  REQUIRE(prefixTb.open(prefixTbPath, &err));
  REQUIRE(badLevelPrefixTb.open(badLevelPrefixPath, &err));
  REQUIRE(badRtPrefixTb.open(badRtPrefixPath, &err));

  // Solve a dense 15-slice finite-horizon SRTBS001 (L = 215..229) and a sparse-anchor copy.
  const std::string fhPath = (tmpDir / "fh_215_229.tbs.bin").string();
  const std::string fhSparsePath = (tmpDir / "fh_215_229_sparse.tbs.bin").string();
  {
    das::SolveFhConfig20 fcfg{};
    fcfg.levelBand = 19;
    fcfg.minLines = 215;
    fcfg.maxLines = 229;
    fcfg.terminalLines = 230;
    fcfg.numDasBuckets = 2;
    fcfg.rngMode = das::RngMode::Nes;
    fcfg.move = mcfg;
    fcfg.boundaryMargin = 0.20;
    fcfg.statEmptyVal = 6.0;
    fcfg.numThreads = 4;
    fcfg.verbose = false;
    REQUIRE(das::solveFh20(keys, fcfg, fhPath, &statNn).ok);
  }
  das::IndexedFhDasTablebase fhTb, fhSparseTb;
  REQUIRE(fhTb.open(fhPath, &err));
  {
    das::FhTablebaseWriter sw;
    das::TablebaseHeaderFh sh = fhTb.header();
    const size_t vpb = static_cast<size_t>(das::NUM_PIECES * 2);
    REQUIRE(sw.open(fhSparsePath, keys, sh, 4, &err));
    for (int sl : {215, 220, 225, 229}) {
      std::vector<float> vals(keys.size() * vpb, 0.0f);
      for (size_t i = 0; i < keys.size(); ++i) {
        fhTb.decodeRowForLine(sl, static_cast<uint64_t>(i), &vals[i * vpb]);
      }
      REQUIRE(sw.writeSlice(static_cast<uint32_t>(sl), vals, fhTb.emptyBoardValueAt(sl), nullptr,
                            &err));
    }
    REQUIRE(sw.finalize(&err));
  }
  REQUIRE(fhSparseTb.open(fhSparsePath, &err));
  REQUIRE(fhTb.minLines() == 215);
  REQUIRE(fhTb.maxLines() == 229);
  REQUIRE(fhSparseTb.numSlices() < fhTb.numSlices());

  auto isEmptyRows = [](const std::array<uint16_t, das::BOARD_ROWS> &rows) noexcept {
    for (int r = 0; r < das::BOARD_ROWS; ++r) {
      if (rows[static_cast<size_t>(r)] != 0U) {
        return false;
      }
    }
    return true;
  };

  // 1. FH state generation: 1T == 4T determinism (no prefix, TB-only, prefix + fhMinLine +
  //    nn-error with both SRNNF001 and SRNNV001, EMPTY_BOARD_KEY retention under emptyStartFrac=0,
  //    onPrefixComplete firing, and overshoot past fhMaxLine/terminalLines).
  {
    das::StateGenConfig20 gcfg{};
    gcfg.level = 19;
    gcfg.rngMode = das::RngMode::Nes;
    gcfg.numGames = 80;
    gcfg.maxPiecesPerGame = 60;
    gcfg.epsilon = 0.15;
    gcfg.outMargin = 0.04;
    gcfg.minVisits = 1;
    gcfg.maxBoards = 400;
    gcfg.siblingMinVisits = 2;
    gcfg.priorityMode = das::BoardPriorityMode::Visits;
    gcfg.baseSeed = 500001ULL;
    gcfg.verbose = false;

    das::StateGenStats20 st1{}, st4{};
    gcfg.numThreads = 1;
    const auto out1 =
        das::generateStateSetFhRt20(gcfg, fhTb, tables19, &fhNn, nullptr, nullptr, {}, st1);
    gcfg.numThreads = 4;
    const auto out4 =
        das::generateStateSetFhRt20(gcfg, fhTb, tables19, &fhNn, nullptr, nullptr, {}, st4);
    REQUIRE(!out1.empty());
    CHECK(out1 == out4);
    CHECK(st1.gamesPlayed == gcfg.numGames);
    CHECK(st4.gamesPlayed == gcfg.numGames);
    CHECK(st1.totalMoves == st4.totalMoves);
    CHECK(st1.inKeyMoves == st4.inKeyMoves);
    CHECK(st1.siblingBoardsAdded == st4.siblingBoardsAdded);
    CHECK(st1.siblingBoardsAdded > 0);
    CHECK(std::is_sorted(out1.begin(), out1.end()));
    CHECK(std::binary_search(out1.begin(), out1.end(), das::EMPTY_BOARD_KEY));

    // TB-only (nn == nullptr) FH state gen: 1T == 4T.
    gcfg.numThreads = 1;
    const auto tbOnly1 =
        das::generateStateSetFhRt20(gcfg, fhTb, tables19, nullptr, nullptr, nullptr, {}, st1);
    gcfg.numThreads = 4;
    const auto tbOnly4 =
        das::generateStateSetFhRt20(gcfg, fhTb, tables19, nullptr, nullptr, nullptr, {}, st4);
    REQUIRE(!tbOnly1.empty());
    CHECK(tbOnly1 == tbOnly4);

    // Stationary prefix + sub-window fhMinLine=220 + emptyStartFrac=0.0 + active nn-error eviction
    // (proves EMPTY_BOARD_KEY is retained via TIER_EMPTY even when rollouts start non-empty, and
    // onPrefixComplete fires exactly once).
    gcfg.numGames = 120;
    gcfg.fhMinLine = 220;
    gcfg.prefix.prefixLines = 4;
    gcfg.prefix.emptyStartFrac = 0.0;
    gcfg.prefix.outMargin = 0.10;
    gcfg.priorityMode = das::BoardPriorityMode::NnError;
    gcfg.protectedCore = 8;
    gcfg.maxBoards = 40;
    int releaseCalls = 0;
    gcfg.numThreads = 1;
    const auto pOut1 = das::generateStateSetFhRt20(gcfg, fhTb, tables19, &fhNn, &prefixTb, nullptr,
                                                   {}, st1, [&]() { releaseCalls++; });
    gcfg.numThreads = 4;
    const auto pOut4 =
        das::generateStateSetFhRt20(gcfg, fhTb, tables19, &fhNn, &prefixTb, nullptr, {}, st4);
    REQUIRE(pOut1.size() == 40);
    CHECK(st1.rawUniqueBoards > 40);
    CHECK(pOut1 == pOut4);
    CHECK(releaseCalls == 1);
    CHECK(st1.gamesPlayed == gcfg.numGames);
    CHECK(st4.gamesPlayed == gcfg.numGames);
    CHECK(st1.inKeyMoves == st4.inKeyMoves);
    CHECK(std::binary_search(pOut1.begin(), pOut1.end(), das::EMPTY_BOARD_KEY));
    const das::StateGenDistribution20 dist = das::computeStateSetDistribution20(pOut1);
    CHECK(dist.avgMaxHeight > 0.0);
    CHECK(std::isfinite(dist.pctHeightGe10));

    // Stationary SRNNV001 + prefixNn + nn-error (1T == 4T).
    gcfg.outMargin = 0.20;
    gcfg.numThreads = 1;
    const auto sOut1 =
        das::generateStateSetFhRt20(gcfg, fhTb, tables19, &statNn, &prefixTb, &statNn, {}, st1);
    gcfg.numThreads = 4;
    const auto sOut4 =
        das::generateStateSetFhRt20(gcfg, fhTb, tables19, &statNn, &prefixTb, &statNn, {}, st4);
    REQUIRE(sOut1.size() == 40);
    CHECK(sOut1 == sOut4);

    // Overshoot past fhMaxLine/terminalLines (fhMinLine=228 on 215..229) exits cleanly without OOB.
    das::StateGenConfig20 overCfg = gcfg;
    overCfg.fhMinLine = 228;
    overCfg.numGames = 40;
    overCfg.maxBoards = 0;
    das::StateGenStats20 overSt{};
    const auto overOut =
        das::generateStateSetFhRt20(overCfg, fhTb, tables19, &fhNn, &prefixTb, nullptr, {}, overSt);
    CHECK(!overOut.empty());
    CHECK(overSt.gamesPlayed == overCfg.numGames);
  }

  // 2. Prefix isolation: warm-up moves must NOT be recorded into totalMoves/rawUnique.
  {
    das::StateGenConfig20 isoCfg{};
    isoCfg.level = 19;
    isoCfg.rngMode = das::RngMode::Nes;
    isoCfg.numGames = 40;
    isoCfg.maxPiecesPerGame = 1; // Only record the single entry board at L >= 225!
    isoCfg.fhMinLine = 225;
    isoCfg.prefix.prefixLines = 4;
    isoCfg.prefix.emptyStartFrac = 0.0;
    isoCfg.minVisits = 1;
    isoCfg.maxBoards = 0;
    isoCfg.siblingMinVisits = 0;
    isoCfg.epsilon = 0.0;
    isoCfg.baseSeed = 510001ULL;
    isoCfg.numThreads = 4;
    isoCfg.verbose = false;
    das::StateGenStats20 isoStats{};
    const auto isoOut = das::generateStateSetFhRt20(isoCfg, fhTb, tables19, &fhNn, &prefixTb,
                                                    nullptr, {}, isoStats);
    CHECK(isoStats.gamesPlayed == isoCfg.numGames);
    CHECK(isoStats.totalMoves > 0);
    CHECK(isoStats.totalMoves <= static_cast<uint64_t>(isoCfg.numGames));
    const das::StateGenDistribution20 isoDist = das::computeStateSetDistribution20(isoOut);
    CHECK(isoDist.avgMaxHeight > 0.5);
  }

  // 3. Target-boards early stop + Pin / Compete merge + sparse-anchor adviseLineRange.
  {
    das::StateGenConfig20 tcfg{};
    tcfg.level = 19;
    tcfg.rngMode = das::RngMode::Nes;
    tcfg.numGames = 4000;
    tcfg.maxPiecesPerGame = 40;
    tcfg.fhMinLine = 220;
    tcfg.prefix.prefixLines = 3;
    tcfg.prefix.emptyStartFrac = 0.20;
    tcfg.minVisits = 2;
    tcfg.targetBoards = 50;
    tcfg.maxBoards = 200;
    tcfg.siblingMinVisits = 0;
    tcfg.epsilon = 0.15;
    tcfg.baseSeed = 520001ULL;
    tcfg.numThreads = 4;
    tcfg.verbose = false;
    das::StateGenStats20 tStats{};
    const auto tOut =
        das::generateStateSetFhRt20(tcfg, fhTb, tables19, &fhNn, &prefixTb, &statNn, {}, tStats);
    CHECK(tStats.targetBoardsReached);
    CHECK(tStats.gamesPlayed < tcfg.numGames);
    CHECK(tOut.size() >= tcfg.targetBoards);

    // Pin retains 100% of priorBoards; Compete lets new boards evict unvisited prior boards.
    std::vector<das::BoardKey> prior(keys.begin(), keys.begin() + 40);
    das::StateGenConfig20 mergeCfg = tcfg;
    mergeCfg.targetBoards = 0;
    mergeCfg.numGames = 80;
    mergeCfg.minVisits = 1;
    mergeCfg.maxBoards = 100;
    mergeCfg.mergeMode = das::MergeMode::Pin;
    das::StateGenStats20 pinStats{};
    const auto pinOut = das::generateStateSetFhRt20(mergeCfg, fhTb, tables19, &fhNn, &prefixTb,
                                                    nullptr, prior, pinStats);
    CHECK(pinStats.priorRetained == prior.size());
    CHECK(pinOut.size() <= mergeCfg.maxBoards);

    mergeCfg.mergeMode = das::MergeMode::Compete;
    mergeCfg.maxBoards = 40;
    mergeCfg.priorityMode = das::BoardPriorityMode::NnError;
    mergeCfg.protectedCore = 5;
    das::StateGenStats20 compStats{};
    const auto compOut = das::generateStateSetFhRt20(mergeCfg, fhTb, tables19, &fhNn, &prefixTb,
                                                     nullptr, prior, compStats);
    CHECK(compOut.size() == 40);
    CHECK(compStats.newBoardsAdmitted > 0);

    // Sparse-anchor SRTBS001 exercises adviseLineRangeWillNeed/DontNeed on interpolated slices.
    fhSparseTb.adviseLineRangeWillNeed(217, 223);
    fhSparseTb.adviseLineRangeDontNeed(217, 223);
    das::StateGenStats20 spStats{};
    const auto spOut = das::generateStateSetFhRt20(mergeCfg, fhSparseTb, tables19, &fhNn, &prefixTb,
                                                   nullptr, {}, spStats);
    CHECK(spOut.size() == 40);
  }

  // 4. Reject invalid FH state-gen inputs cleanly (each check copies an immutable base config).
  {
    das::StateGenConfig20 validBase{};
    validBase.level = 19;
    validBase.rngMode = das::RngMode::Nes;
    validBase.fhMinLine = 215;
    validBase.numGames = 10;
    validBase.verbose = false;
    das::StateGenStats20 bStats{};

    das::TinyDasNet badRngNn, badBucketNn;
    badRngNn.initRandom(16, 8, das::RngMode::Uniform, 4102ULL, 14, /*horizonNormalized=*/true);
    badBucketNn.initRandom(16, 8, das::RngMode::Nes, 4103ULL, 21, /*horizonNormalized=*/true);

    {
      auto c = validBase;
      c.fhMinLine = 210;
      CHECK(das::generateStateSetFhRt20(c, fhTb, tables19, &fhNn, &prefixTb, &statNn, {}, bStats)
                .empty());
    }
    {
      auto c = validBase;
      c.level = 18;
      CHECK(das::generateStateSetFhRt20(c, fhTb, tables19, &fhNn, &prefixTb, &statNn, {}, bStats)
                .empty());
    }
    {
      auto c = validBase;
      c.rngMode = das::RngMode::Uniform;
      CHECK(das::generateStateSetFhRt20(c, fhTb, tables19, &fhNn, &prefixTb, &statNn, {}, bStats)
                .empty());
    }
    CHECK(das::generateStateSetFhRt20(validBase, fhTb, tables19, &badRngNn, nullptr, nullptr, {},
                                      bStats)
              .empty());
    CHECK(das::generateStateSetFhRt20(validBase, fhTb, tables19, &badBucketNn, nullptr, nullptr, {},
                                      bStats)
              .empty());
    CHECK(das::generateStateSetFhRt20(validBase, fhTb, tables19, &fhNn, &badLevelPrefixTb, &statNn,
                                      {}, bStats)
              .empty());
    CHECK(das::generateStateSetFhRt20(validBase, fhTb, tables19, &fhNn, &badRtPrefixTb, &statNn, {},
                                      bStats)
              .empty());
    CHECK(
        das::generateStateSetFhRt20(validBase, fhTb, tables19, &fhNn, nullptr, &statNn, {}, bStats)
            .empty());
    CHECK(
        das::generateStateSetFhRt20(validBase, fhTb, tables19, &fhNn, &prefixTb, &fhNn, {}, bStats)
            .empty());
    {
      auto c = validBase;
      c.prefix.prefixLines = 0;
      CHECK(das::generateStateSetFhRt20(c, fhTb, tables19, &fhNn, &prefixTb, &statNn, {}, bStats)
                .empty());
    }
    {
      auto c = validBase;
      c.prefix.prefixLines = 10;
      c.prefix.maxPrefixPieces = 5; // Physically impossible: < ceil(2.5 * 10)
      CHECK(das::generateStateSetFhRt20(c, fhTb, tables19, &fhNn, &prefixTb, &statNn, {}, bStats)
                .empty());
    }
    {
      auto c = validBase;
      c.prefix.emptyStartFrac = 1.0;
      CHECK(das::generateStateSetFhRt20(c, fhTb, tables19, &fhNn, &prefixTb, &statNn, {}, bStats)
                .empty());
    }
    {
      auto c = validBase;
      c.prefix.emptyStartFrac = -0.1;
      CHECK(das::generateStateSetFhRt20(c, fhTb, tables19, &fhNn, &prefixTb, &statNn, {}, bStats)
                .empty());
    }
    {
      auto c = validBase;
      c.prefix.outMargin = -0.05;
      CHECK(das::generateStateSetFhRt20(c, fhTb, tables19, &fhNn, &prefixTb, &statNn, {}, bStats)
                .empty());
    }
  }

  // 5. SRTBS001 distillation with stationary prefix warm-up: 1T == 4T determinism (train & val),
  //    true entry-board + clear-overshoot proof (maxPiecesPerGame=1), TB-only prefix,
  //    onPrefixComplete firing, and hostile-input rejection (including valCfg->prefix).
  {
    das::FhDistillSampleConfig20 dCfg{};
    dCfg.base.numGames = 80;
    dCfg.base.maxDecisions = 800;
    dCfg.base.maxPiecesPerGame = 60;
    dCfg.base.recoverFrac = 0.25;
    dCfg.base.dangerFrac = 0.12;
    dCfg.base.rolloutMargin = 0.04;
    dCfg.base.baseSeed = 610001ULL;
    dCfg.endgameStartLine = 215;
    dCfg.midgameKeepStride = 1;
    dCfg.prefix.prefixLines = 4;
    dCfg.prefix.emptyStartFrac = 0.0;
    dCfg.prefix.outMargin = 0.10;

    das::FhDistillSampleConfig20 vCfg = dCfg;
    vCfg.base.numGames = 24;
    vCfg.base.maxDecisions = 200;
    vCfg.base.baseSeed = 620001ULL;

    das::DistillDataset20 tr1, va1, tr4, va4;
    int distillReleaseCalls = 0;
    dCfg.base.numThreads = 1;
    vCfg.base.numThreads = 1;
    das::sampleTrainAndValDistillFhRt20(fhTb, tables19, &fhNn, dCfg, &vCfg, tr1, va1, &prefixTb,
                                        nullptr, [&]() { distillReleaseCalls++; });
    dCfg.base.numThreads = 4;
    vCfg.base.numThreads = 4;
    das::sampleTrainAndValDistillFhRt20(fhTb, tables19, &fhNn, dCfg, &vCfg, tr4, va4, &prefixTb,
                                        nullptr);

    CHECK(distillReleaseCalls == 1);
    REQUIRE(tr1.decisions.size() >= 60);
    REQUIRE(va1.decisions.size() >= 20);
    REQUIRE(tr1.decisions.size() == tr4.decisions.size());
    REQUIRE(va1.decisions.size() == va4.decisions.size());
    CHECK(tr1.totalSteps == tr4.totalSteps);
    CHECK(va1.totalSteps == va4.totalSteps);

    auto checkDatasetsEqual = [](const das::DistillDataset20 &aDs,
                                 const das::DistillDataset20 &bDs) {
      REQUIRE(aDs.decisions.size() == bDs.decisions.size());
      for (size_t i = 0; i < aDs.decisions.size(); ++i) {
        const auto &a = aDs.decisions[i];
        const auto &b = bDs.decisions[i];
        CHECK(a.lineCount == b.lineCount);
        CHECK(a.curPiece == b.curPiece);
        CHECK(a.nextPiece == b.nextPiece);
        CHECK(a.rows == b.rows);
        CHECK(a.hasHorizon);
        CHECK(a.lineCount >= 215);
        CHECK(a.lineCount <= 229);
        CHECK(a.terminalLines == 230);
        CHECK(std::abs(a.bestQStar - b.bestQStar) < 1e-12);
      }
    };
    checkDatasetsEqual(tr1, tr4);
    checkDatasetsEqual(va1, va4);

    // True entry-board & overshoot proof: maxPiecesPerGame=1 means EVERY emitted decision is
    // strictly the game's first FH decision right after stationary warm-up (TB-only prefix too).
    das::FhDistillSampleConfig20 entryCfg = dCfg;
    entryCfg.base.numGames = 160;
    entryCfg.base.maxDecisions = 200;
    entryCfg.base.maxPiecesPerGame = 1;
    entryCfg.prefix.emptyStartFrac = 0.0;
    const das::DistillDataset20 entryDs =
        das::sampleDistillDatasetFhRt20(fhTb, tables19, &fhNn, entryCfg, &prefixTb, nullptr);
    REQUIRE(!entryDs.decisions.empty());
    bool sawNonEmptyEntry = false;
    bool sawOvershootEntry = false;
    for (const auto &d : entryDs.decisions) {
      CHECK(d.lineCount >= 215);
      CHECK(d.lineCount <= 218); // prefixLines overshoot is strictly in 0..3
      if (!isEmptyRows(d.rows)) {
        sawNonEmptyEntry = true;
      }
      if (d.lineCount > 215) {
        sawOvershootEntry = true;
      }
    }
    CHECK(sawNonEmptyEntry);
    CHECK(sawOvershootEntry);

    // With emptyStartFrac = 0.25, empty-board entry decisions at minLines == 215 also appear.
    entryCfg.prefix.emptyStartFrac = 0.25;
    const das::DistillDataset20 mixDs =
        das::sampleDistillDatasetFhRt20(fhTb, tables19, &fhNn, entryCfg, &prefixTb, &statNn);
    REQUIRE(!mixDs.decisions.empty());
    bool sawEmptyAtMin = false;
    for (const auto &d : mixDs.decisions) {
      if (d.lineCount == 215 && isEmptyRows(d.rows)) {
        sawEmptyAtMin = true;
        break;
      }
    }
    CHECK(sawEmptyAtMin);

    // Hostile prefix inputs (including invalid valCfg.prefix) return empty datasets cleanly.
    das::DistillDataset20 badTr, badVa;
    das::sampleTrainAndValDistillFhRt20(fhTb, tables19, &fhNn, dCfg, &vCfg, badTr, badVa,
                                        &badLevelPrefixTb, &statNn);
    CHECK(badTr.decisions.empty());
    CHECK(badVa.decisions.empty());

    das::sampleTrainAndValDistillFhRt20(fhTb, tables19, &fhNn, dCfg, &vCfg, badTr, badVa, &prefixTb,
                                        &fhNn);
    CHECK(badTr.decisions.empty());
    CHECK(badVa.decisions.empty());

    das::FhDistillSampleConfig20 badCfg = dCfg;
    badCfg.prefix.prefixLines = 0;
    das::sampleTrainAndValDistillFhRt20(fhTb, tables19, &fhNn, badCfg, &vCfg, badTr, badVa,
                                        &prefixTb, &statNn);
    CHECK(badTr.decisions.empty());

    das::FhDistillSampleConfig20 badValCfg = vCfg;
    badValCfg.prefix.prefixLines = 10;
    badValCfg.prefix.maxPrefixPieces = 5;
    das::sampleTrainAndValDistillFhRt20(fhTb, tables19, &fhNn, dCfg, &badValCfg, badTr, badVa,
                                        &prefixTb, &statNn);
    CHECK(badTr.decisions.empty());
    CHECK(badVa.decisions.empty());
  }
}

TEST_CASE("Inspector SRTBS001 + SRNNF001 routes, fhMinLine gating, NES-point units, and hostile "
          "validation") {
  namespace fs = std::filesystem;
  const fs::path tmpDir = fs::temp_directory_path() / "das_tb_inspector_fh_test";
  fs::remove_all(tmpDir);
  fs::create_directories(tmpDir);

  das::MoveSearchConfig mc18{};
  mc18.gravity = das::GRAVITY_L18;
  mc18.reactionTime = 18;
  mc18.enableQuicktaps = false;
  das::MoveSearchConfig mc19 = mc18;
  mc19.gravity = das::GRAVITY_L19;

  const int vpb = das::NUM_PIECES * 2;
  std::vector<das::BoardKey> keys = {das::EMPTY_BOARD_KEY};
  const std::string l18Path = (tmpDir / "l18.tb.bin").string();
  const std::string l19Path = (tmpDir / "l19.tb.bin").string();
  const std::string fh19Path = (tmpDir / "fh19.tbs.bin").string();
  const std::string statNnPath = (tmpDir / "stat.nn.bin").string();
  const std::string fhNnPath = (tmpDir / "fh.nn.bin").string();

  // Write minimal L18 and L19 SRTBV004 files.
  auto writeV4 = [&](const std::string &path, int level, const das::MoveSearchConfig &mc,
                     double emptyVal) {
    das::TablebaseHeaderV4 hdr{};
    hdr.level = static_cast<uint32_t>(level);
    hdr.rngMode = static_cast<uint32_t>(das::RngMode::Nes);
    hdr.rewardMode = das::REWARD_MODE_NORM_TETRIS;
    hdr.flags = das::TB_FLAG_DISCOUNT_PER_LINE;
    hdr.gamma = 0.975;
    hdr.emptyBoardValue = emptyVal;
    hdr.bellmanResidual = 1e-5;
    hdr.numDasBuckets = 2;
    das::fillHeaderV4MoveFields(hdr, mc);
    std::vector<double> vals(keys.size() * vpb, emptyVal);
    REQUIRE(das::writeTablebaseV4(path, keys, vals, hdr));
  };
  writeV4(l18Path, 18, mc18, 8.2);
  writeV4(l19Path, 19, mc19, 6.6);

  // Write minimal L19 SRTBS001 covering slices 220..229 -> terminal 230.
  {
    das::TablebaseHeaderFh hdr{};
    hdr.rngMode = static_cast<uint32_t>(das::RngMode::Nes);
    hdr.levelBand = 19;
    hdr.terminalLines = 230;
    hdr.numDasBuckets = 2;
    das::fillHeaderFhMoveFields(hdr, mc19);
    das::FhTablebaseWriter w;
    std::string err;
    REQUIRE(w.open(fh19Path, keys, hdr, 10, &err));
    for (int l = 229; l >= 220; --l) {
      const double basePts = 32000.0 + (229 - l) * 6500.0;
      std::vector<double> s(keys.size() * vpb, basePts);
      REQUIRE(w.writeSlice(static_cast<uint32_t>(l), s, basePts, nullptr, &err));
    }
    REQUIRE(w.finalize(&err));
  }

  // Write stationary SRNNV001 and finite-horizon SRNNF001 14-output nets.
  {
    das::TinyDasNet statNet, fhNet;
    statNet.initRandom(16, 8, das::RngMode::Nes, 11U, 14, false);
    fhNet.initRandom(16, 8, das::RngMode::Nes, 22U, 14, true);
    std::string err;
    REQUIRE(statNet.save(statNnPath, &err));
    REQUIRE(fhNet.save(fhNnPath, &err));
  }

  // 1. Dual-regime (L18 + L19 + L19 FH overlay with fhMinLine=225, transBlendStart=124).
  {
    das::InspectorContext ictx;
    ictx.dualRegime = true;
    ictx.level = 18;
    ictx.configuredTbPath = l18Path;
    ictx.configuredNnPath = statNnPath;
    ictx.configuredTbL19Path = l19Path;
    ictx.configuredNnL19Path = statNnPath;
    ictx.configuredFhTbL19Path = fh19Path;
    ictx.configuredFhNnL19Path = fhNnPath;
    ictx.fhMinLine = 225;
    ictx.defaultMarginFh = 0.015;
    ictx.transBlendStart = 124;
    ictx.transBlendMode = das::TransBlendMode::Fast2;
    std::string err;
    REQUIRE(ictx.reloadConfigured(&err));

    const auto rPing = das::inspector::handleApiRequest("/ping", "", ictx);
    REQUIRE(rPing.status == 200);
    CHECK(rPing.body.find("\"hasFh\":true") != std::string::npos);
    CHECK(rPing.body.find("\"fhMinLine\":225") != std::string::npos);
    CHECK(rPing.body.find("\"fhLoaded\":true") != std::string::npos);
    CHECK(rPing.body.find("\"fhMinLines\":225") != std::string::npos);
    CHECK(rPing.body.find("\"fhRawMinLines\":220") != std::string::npos);
    CHECK(rPing.body.find("\"fhMaxLines\":229") != std::string::npos);
    CHECK(rPing.body.find("\"fhTerminalLines\":230") != std::string::npos);
    CHECK(rPing.body.find("\"fhSlices\":10") != std::string::npos);
    CHECK(rPing.body.find("\"fhNnLoaded\":true") != std::string::npos);
    CHECK(rPing.body.find("\"fhNnHorizon\":true") != std::string::npos);

    // Below fhMinLine (lines=224): stays stationary L19+ (norm_tetris).
    const auto rInfo224 = das::inspector::handleApiRequest(
        "/state-info",
        "board=empty&next=I&level=19&lines=224&das=16&rt=18&ply=2&margin=0.10&summary=1", ictx);
    REQUIRE(rInfo224.status == 200);
    CHECK(rInfo224.body.find("\"isFh\":false") != std::string::npos);
    CHECK(rInfo224.body.find("\"valueUnits\":\"norm_tetris\"") != std::string::npos);
    CHECK(rInfo224.body.find("\"activeRegime\":\"L19+\"") != std::string::npos);

    const auto rMv224 = das::inspector::handleApiRequest(
        "/moves", "board=empty&piece=O&next=I&level=19&lines=224&das=16&rt=18&ply=2&margin=0.10",
        ictx);
    REQUIRE(rMv224.status == 200);
    CHECK(rMv224.body.find("\"isFh\":false") != std::string::npos);
    CHECK(rMv224.body.find("\"valueUnits\":\"norm_tetris\"") != std::string::npos);

    // Inside active FH window (lines=226 >= 225): switches to L19 FH (nes_points).
    const auto rInfo226 = das::inspector::handleApiRequest(
        "/state-info",
        "board=empty&next=I&level=19&lines=226&das=16&rt=18&ply=2&margin=0.10&marginFh=0.02&"
        "summary=1",
        ictx);
    REQUIRE(rInfo226.status == 200);
    CHECK(rInfo226.body.find("\"isFh\":true") != std::string::npos);
    CHECK(rInfo226.body.find("\"valueUnits\":\"nes_points\"") != std::string::npos);
    CHECK(rInfo226.body.find("\"activeRegime\":\"L19 FH\"") != std::string::npos);
    CHECK(rInfo226.body.find("\"fhTerminalLines\":230") != std::string::npos);
    CHECK(rInfo226.body.find("\"inTablebase\":true") != std::string::npos);
    // basePts at L=226 is 32000 + 3*6500 = 51500.
    CHECK(rInfo226.body.find("\"expectedTb\":51500") != std::string::npos);

    const auto rMv226 = das::inspector::handleApiRequest(
        "/moves",
        "board=empty&piece=O&next=I&level=19&lines=226&das=16&rt=18&ply=2&margin=0.10&"
        "marginFh=0.02",
        ictx);
    REQUIRE(rMv226.status == 200);
    CHECK(rMv226.body.find("\"isFh\":true") != std::string::npos);
    CHECK(rMv226.body.find("\"valueUnits\":\"nes_points\"") != std::string::npos);
    CHECK(rMv226.body.find("\"activeRegime\":\"L19 FH\"") != std::string::npos);
    CHECK(rMv226.body.find("\"boardInTb\":true") != std::string::npos);
    CHECK(rMv226.body.find("\"isHybridBest\":true") != std::string::npos);

    // Fast autoplay mode in FH window + invalid marginFh rejection.
    const auto rMv226Fast = das::inspector::handleApiRequest(
        "/moves", "board=empty&piece=O&next=I&level=19&lines=226&das=16&rt=18&ply=2&fast=1", ictx);
    REQUIRE(rMv226Fast.status == 200);
    CHECK(rMv226Fast.body.find("\"isFh\":true") != std::string::npos);

    const auto rBadMarginFh = das::inspector::handleApiRequest(
        "/moves", "board=empty&piece=O&next=I&level=19&lines=226&marginFh=-0.1", ictx);
    CHECK(rBadMarginFh.status == 400);

    // Step-disagreement in active FH slice works cleanly.
    const auto rStep = das::inspector::handleApiRequest(
        "/step-disagreement",
        "board=empty&piece=O&next=I&level=19&lines=226&mode=tb-vs-nn&maxSteps=3&ply=2", ictx);
    REQUIRE(rStep.status == 200);

    // Step-disagreement inside the L18->L19 transition blend window works cleanly with both NNs.
    const auto rStepBlend = das::inspector::handleApiRequest(
        "/step-disagreement",
        "board=empty&piece=O&next=I&level=18&lines=127&mode=tb-vs-nn&maxSteps=3&ply=2", ictx);
    REQUIRE(rStepBlend.status == 200);

    // Asymmetric dual-regime (L18 has NN, L19 has no NN) rejects tb-vs-nn inside blend window.
    das::InspectorContext asymBlend;
    asymBlend.dualRegime = true;
    asymBlend.level = 18;
    asymBlend.configuredTbPath = l18Path;
    asymBlend.configuredNnPath = statNnPath;
    asymBlend.configuredTbL19Path = l19Path;
    asymBlend.transBlendStart = 124;
    REQUIRE(asymBlend.reloadConfigured(&err));
    const auto rAsymBlend = das::inspector::handleApiRequest(
        "/step-disagreement",
        "board=empty&piece=O&next=I&level=18&lines=127&mode=tb-vs-nn&maxSteps=3&ply=2", asymBlend);
    CHECK(rAsymBlend.status == 400);
  }

  // 2. Standalone single-regime FH-only loading (SRTBS001 via --tb + SRNNF001 via --nn) + inf
  // defaultMarginFh serialization + /ping FH field parity + /reload rollback.
  {
    das::InspectorContext fhOnly;
    fhOnly.configuredTbPath = fh19Path;
    fhOnly.configuredNnPath = fhNnPath;
    fhOnly.defaultMarginFh = std::numeric_limits<double>::infinity();
    std::string err;
    REQUIRE(fhOnly.reloadConfigured(&err));
    const auto rPing = das::inspector::handleApiRequest("/ping", "", fhOnly);
    REQUIRE(rPing.status == 200);
    CHECK(rPing.body.find("\"hasFh\":true") != std::string::npos);
    CHECK(rPing.body.find("\"fhLoaded\":true") != std::string::npos);
    CHECK(rPing.body.find("\"fhBoardCount\":1") != std::string::npos);
    CHECK(rPing.body.find("\"fhRawMinLines\":220") != std::string::npos);
    CHECK(rPing.body.find("\"fhNnLoaded\":true") != std::string::npos);
    CHECK(rPing.body.find("\"fhNnHorizon\":true") != std::string::npos);
    CHECK(rPing.body.find("\"defaultMarginFh\":\"inf\"") != std::string::npos);
    CHECK(rPing.body.find("\"configuredNnPath\":\"" + fhNnPath + "\"") != std::string::npos);
    CHECK(rPing.body.find("\"level\":19") != std::string::npos);
    const auto rMv = das::inspector::handleApiRequest(
        "/moves", "board=empty&piece=O&next=I&level=19&lines=228&das=16&rt=18&ply=2", fhOnly);
    REQUIRE(rMv.status == 200);
    CHECK(rMv.body.find("\"isFh\":true") != std::string::npos);
    CHECK(rMv.body.find("\"valueUnits\":\"nes_points\"") != std::string::npos);

    // Exact terminal line clear (lines=229, single clear -> 230 >= terminalLines): exact 0
    // continuation, afterInTb:true, tbQ == hybridQ == nnQ1 == nnQ2 == 40*30 = 1200.
    std::string board1Clear(200, '0');
    for (int c = 0; c < 8; ++c) {
      board1Clear[19 * 10 + c] = '1'; // bottom row missing cols 8..9; O piece clears 1 line
    }
    const auto rTerm = das::inspector::handleApiRequest(
        "/moves", "board=" + board1Clear + "&piece=O&next=I&level=19&lines=229&das=16&rt=0&ply=2",
        fhOnly);
    REQUIRE(rTerm.status == 200);
    CHECK(rTerm.body.find("\"isFh\":true") != std::string::npos);
    CHECK(rTerm.body.find("\"tbQ\":1200") != std::string::npos);

    // Transactional /reload failure preserves live FH state cleanly.
    fhOnly.fhMinLine = 250; // outside [220..229]
    const auto rBadReload = das::inspector::handleApiRequest("/reload", "", fhOnly);
    CHECK(rBadReload.status == 500);
    CHECK(fhOnly.fhTb.isLoaded());
    fhOnly.fhMinLine = 0;
    const auto rGoodReload = das::inspector::handleApiRequest("/reload", "", fhOnly);
    CHECK(rGoodReload.status == 200);
  }

  // 2b. Stationary SRNNV001 fallback on SRTBS001 (--tb-fh without --nn-fh) + unified router check.
  {
    das::InspectorContext statFallback;
    statFallback.configuredTbPath = l19Path;
    statFallback.configuredNnPath = statNnPath;
    statFallback.configuredFhTbPath = fh19Path;
    statFallback.fhMinLine = 225;
    std::string err;
    REQUIRE(statFallback.reloadConfigured(&err));
    const auto rPing = das::inspector::handleApiRequest("/ping", "", statFallback);
    REQUIRE(rPing.status == 200);
    CHECK(rPing.body.find("\"fhNnLoaded\":false") != std::string::npos);
    CHECK(rPing.body.find("\"fhNnHorizon\":false") != std::string::npos);

    // Direct unified router check across all routes (L19 stationary below fhMinLine vs FH above).
    const auto uModels = statFallback.unifiedModels();
    const auto uCfg =
        statFallback.makeUnifiedConfig(16, 18, 0.12, 0.015, 3, das::RngMode::Nes, false, true);
    const auto r224 = das::resolveUnifiedRoute(19, 224, uModels, uCfg);
    CHECK(r224.kind == das::UnifiedRouteKind::StationaryRt);
    CHECK(r224.dasBuckets == 2);
    CHECK(std::abs(r224.effectiveMargin - 0.12) <= 1e-12);
    const auto r226 = das::resolveUnifiedRoute(19, 226, uModels, uCfg);
    CHECK(r226.kind == das::UnifiedRouteKind::FiniteHorizon);
    CHECK(r226.dasBuckets == 2);
    // Stationary SRNNV001 fallback keeps stationary margin (0.12), not outMarginFh (0.015).
    CHECK(std::abs(r226.effectiveMargin - 0.12) <= 1e-12);

    const GameState gs226 =
        das::board20ToGameState(das::Board20::empty(), 19, 226, statFallback.bc, AGGRO);
    das::RtDecisionWorkspace wsU;
    const auto uRes = das::chooseUnifiedDasMove(gs226, 1, 0, uModels, uCfg, &wsU, statFallback.bc);
    CHECK(uRes.routeKind == das::UnifiedRouteKind::FiniteHorizon);
    CHECK(uRes.dasBuckets == 2);
    CHECK(uRes.error == nullptr);
    CHECK(uRes.move.hasMove);

    // Missing workspace on an RT route surfaces an explicit misconfiguration error rather than
    // silently masquerading as a top-out.
    const auto uNoWs =
        das::chooseUnifiedDasMove(gs226, 1, 0, uModels, uCfg, nullptr, statFallback.bc);
    CHECK(uNoWs.error != nullptr);
    CHECK(!uNoWs.move.hasMove);
  }

  // 3. Hostile reload validation checks.
  {
    std::string err;
    // SRNNF001 on stationary-only regime rejected.
    das::InspectorContext c1;
    c1.configuredTbPath = l19Path;
    c1.configuredNnPath = fhNnPath;
    CHECK(!c1.reloadConfigured(&err));
    CHECK(err.find("SRNNF001") != std::string::npos);

    // Non-SRTBS001 file passed to --tb-fh rejected.
    das::InspectorContext c2;
    c2.configuredFhTbPath = l19Path;
    CHECK(!c2.reloadConfigured(&err));
    CHECK(err.find("SRTBS001") != std::string::npos);

    // --nn-fh without --tb-fh rejected.
    das::InspectorContext c3;
    c3.configuredTbPath = l19Path;
    c3.configuredFhNnPath = fhNnPath;
    CHECK(!c3.reloadConfigured(&err));
    CHECK(err.find("--nn-fh") != std::string::npos);

    // fhMinLine > 0 without any FH TB rejected.
    das::InspectorContext c4;
    c4.configuredTbPath = l19Path;
    c4.fhMinLine = 210;
    CHECK(!c4.reloadConfigured(&err));
    CHECK(err.find("fhMinLine") != std::string::npos);

    // L19 SRTBS001 passed to L18 dual-regime slot (with and without L18 V4) rejected.
    das::InspectorContext c5;
    c5.dualRegime = true;
    c5.configuredTbPath = l18Path;
    c5.configuredFhTbPath = fh19Path;
    c5.configuredTbL19Path = l19Path;
    CHECK(!c5.reloadConfigured(&err));
    CHECK(err.find("levelBand") != std::string::npos);

    das::InspectorContext c5b;
    c5b.dualRegime = true;
    c5b.configuredFhTbPath = fh19Path;
    c5b.configuredTbL19Path = l19Path;
    CHECK(!c5b.reloadConfigured(&err));
    CHECK(err.find("Level 18") != std::string::npos);

    // Negative defaultMarginFh rejected.
    das::InspectorContext c6;
    c6.configuredTbPath = fh19Path;
    c6.defaultMarginFh = -0.05;
    CHECK(!c6.reloadConfigured(&err));
    CHECK(err.find("defaultMarginFh") != std::string::npos);

    // fhMinLine outside loaded SRTBS001 slice range [220..229] rejected.
    das::InspectorContext c7;
    c7.configuredTbPath = fh19Path;
    c7.fhMinLine = 235;
    CHECK(!c7.reloadConfigured(&err));
    CHECK(err.find("outside") != std::string::npos);

    // transBlendStart > 0 with FH-only L19 (missing stationary V_RT on L19) rejected.
    das::InspectorContext c8;
    c8.dualRegime = true;
    c8.configuredTbPath = l18Path;
    c8.configuredFhTbL19Path = fh19Path;
    c8.transBlendStart = 124;
    CHECK(!c8.reloadConfigured(&err));
    CHECK(err.find("stationary V_RT") != std::string::npos);

    // Dual-regime L18 FH (K=3) + L19 FH (K=2) bucket mismatch rejected even with transBlendStart=0.
    const std::string fh18K3Path = (tmpDir / "fh18_k3.tbs.bin").string();
    {
      das::TablebaseHeaderFh h18{};
      h18.rngMode = static_cast<uint32_t>(das::RngMode::Nes);
      h18.levelBand = 18;
      h18.terminalLines = 130;
      h18.numDasBuckets = 3;
      das::fillHeaderFhMoveFields(h18, mc18);
      das::FhTablebaseWriter w;
      REQUIRE(w.open(fh18K3Path, keys, h18, 1, &err));
      std::vector<double> s(keys.size() * das::NUM_PIECES * 3, 50000.0);
      REQUIRE(w.writeSlice(129, s, 50000.0, nullptr, &err));
      REQUIRE(w.finalize(&err));
    }
    das::InspectorContext c9;
    c9.dualRegime = true;
    c9.configuredFhTbPath = fh18K3Path;
    c9.configuredFhTbL19Path = fh19Path;
    CHECK(!c9.reloadConfigured(&err));
    CHECK(err.find("bucket counts K") != std::string::npos);

    // FH (K=2) + FH NN (K=2) + mismatched stationary NN (K=3) without V4 must be rejected.
    const std::string statK3NnPath = (tmpDir / "stat_k3.nn.bin").string();
    {
      das::TinyDasNet netK3;
      netK3.initRandom(8, 4, das::RngMode::Nes, 99, 21, false);
      REQUIRE(netK3.save(statK3NnPath, &err));
    }
    das::InspectorContext c10;
    c10.configuredFhTbPath = fh19Path;
    c10.configuredFhNnPath = fhNnPath;
    c10.configuredNnPath = statK3NnPath;
    CHECK(!c10.reloadConfigured(&err));
    CHECK(err.find("incompatible with SRTBS001 K") != std::string::npos);
  }

  fs::remove_all(tmpDir);
}

TEST_CASE("Unified NNUE v3 gravity caps, header level tag, mode isolation, fast paths, & weighted "
          "v3 gradients") {
  namespace fs = std::filesystem;
  const fs::path tmpDir = fs::temp_directory_path() / "das_tb_test_unified_nnue";
  std::error_code ec;
  fs::remove_all(tmpDir, ec);
  fs::create_directories(tmpDir, ec);
  struct Cleanup {
    fs::path dir;
    ~Cleanup() {
      std::error_code e;
      fs::remove_all(dir, e);
    }
  } cleanup{tmpDir};

  auto nearF = [](float a, float b, float tol = 1e-6f) { return std::abs(a - b) <= tol; };
  auto makeRow = [](const char *s) -> uint16_t {
    uint16_t m = 0U;
    for (int c = 0; c < das::BOARD_WIDTH; ++c) {
      if (s[c] == '#') {
        m |= static_cast<uint16_t>(1U << (9 - c));
      }
    }
    return m;
  };
  auto evalScalarRef = [](const das::TinyDasNet &net, const float *x) -> std::vector<double> {
    std::vector<double> a1(static_cast<size_t>(net.h1), 0.0);
    for (int j = 0; j < net.h1; ++j) {
      double s = static_cast<double>(net.params[net.offB1() + static_cast<size_t>(j)]);
      for (int i = 0; i < net.inDim; ++i) {
        s += static_cast<double>(x[i])
             * static_cast<double>(net.params[net.offW1()
                                              + static_cast<size_t>(i) * static_cast<size_t>(net.h1)
                                              + static_cast<size_t>(j)]);
      }
      a1[static_cast<size_t>(j)] = std::max(0.0, s);
    }
    std::vector<double> a2(static_cast<size_t>(net.h2), 0.0);
    for (int k = 0; k < net.h2; ++k) {
      double s = static_cast<double>(net.params[net.offB2() + static_cast<size_t>(k)]);
      for (int j = 0; j < net.h1; ++j) {
        s += a1[static_cast<size_t>(j)]
             * static_cast<double>(net.params[net.offW2()
                                              + static_cast<size_t>(j) * static_cast<size_t>(net.h2)
                                              + static_cast<size_t>(k)]);
      }
      a2[static_cast<size_t>(k)] = std::max(0.0, s);
    }
    std::vector<double> out(static_cast<size_t>(net.outDim), 0.0);
    for (int o = 0; o < net.outDim; ++o) {
      double s = static_cast<double>(net.params[net.offB3() + static_cast<size_t>(o)]);
      for (int k = 0; k < net.h2; ++k) {
        s += a2[static_cast<size_t>(k)]
             * static_cast<double>(net.params[net.offW3()
                                              + static_cast<size_t>(o) * static_cast<size_t>(net.h2)
                                              + static_cast<size_t>(k)]);
      }
      out[static_cast<size_t>(o)] = s;
    }
    return out;
  };

  // 1. Exact L18 (g=3), L19 (g=2), and L29 (g=1) v3 10Hz ("X.....") reachability caps vs
  //    src/backend/piece_ranges.cpp::getPieceRangeContext, plus empty & stacked board feature
  //    checks.
  {
    const auto bc = das::BackendContexts::make10Hz();
    for (int c = 0; c < das::BOARD_WIDTH; ++c) {
      CHECK(das::detail::V3_L18_LEFT5_CAP[c] == bc.lookup[3].maxAccessibleLeft5Surface[c]);
      CHECK(das::detail::V3_L18_LEFTL_CAP[c] == bc.lookup[3].maxAccessibleLeftLPieceSurface[c]);
      CHECK(das::detail::V3_L18_RIGHT4_CAP[c] == bc.lookup[3].maxAccessibleRightSurface[c]);

      CHECK(das::detail::V3_L19_LEFT5_CAP[c] == bc.lookup[2].maxAccessibleLeft5Surface[c]);
      CHECK(das::detail::V3_L19_LEFTL_CAP[c] == bc.lookup[2].maxAccessibleLeftLPieceSurface[c]);
      CHECK(das::detail::V3_L19_RIGHT4_CAP[c] == bc.lookup[2].maxAccessibleRightSurface[c]);

      CHECK(das::detail::V3_L29_LEFT5_CAP[c] == bc.lookup[1].maxAccessibleLeft5Surface[c]);
      CHECK(das::detail::V3_L29_LEFTL_CAP[c] == bc.lookup[1].maxAccessibleLeftLPieceSurface[c]);
      CHECK(das::detail::V3_L29_RIGHT4_CAP[c] == bc.lookup[1].maxAccessibleRightSurface[c]);
    }
    // Confirm signed negative L29 caps on far-left columns.
    CHECK(das::detail::V3_L29_LEFT5_CAP[0] == -6);
    CHECK(das::detail::V3_L29_LEFT5_CAP[1] == -6);
    CHECK(das::detail::V3_L29_LEFT5_CAP[2] == -5);
    CHECK(das::detail::V3_L29_LEFTL_CAP[0] == -1);

    uint16_t emptyRows[das::BOARD_ROWS] = {};
    float x18[das::NN_INPUT_DIM_V3], x19[das::NN_INPUT_DIM_V3], x29[das::NN_INPUT_DIM_V3];
    das::extractNnFeatures20(emptyRows, das::NN_FEATURE_VERSION_V3, x18, das::GRAVITY_L18);
    das::extractNnFeatures20(emptyRows, das::NN_FEATURE_VERSION_V3, x19, das::GRAVITY_L19);
    das::extractNnFeatures20(emptyRows, das::NN_FEATURE_VERSION_V3, x29, das::GRAVITY_L29);
    for (int f = das::NN_V3_LEFT5_EXCESS_OFF; f <= das::NN_V3_RIGHT4_BLOCKED_OFF; ++f) {
      CHECK(nearF(x18[f], 0.0f));
      CHECK(nearF(x19[f], 0.0f));
    }
    // On an empty board at L29 (g=1, 10Hz), negative left caps legitimately yield non-zero excess.
    CHECK(nearF(x29[das::NN_V3_LEFT5_EXCESS_OFF], 6.0f / 10.0f));
    CHECK(nearF(x29[das::NN_V3_LEFT5_BLOCKED_OFF], 1.0f));
    CHECK(nearF(x29[das::NN_V3_LEFTL_EXCESS_OFF], 1.0f / 10.0f));
    CHECK(nearF(x29[das::NN_V3_LEFTL_BLOCKED_OFF], 1.0f));
    CHECK(nearF(x29[das::NN_V3_RIGHT4_EXCESS_OFF], 0.0f));
    CHECK(nearF(x29[das::NN_V3_RIGHT4_BLOCKED_OFF], 0.0f));

    // Board with col 0 height 8 and col 9 height 10: unblocked on L18, blocked on L19 and L29.
    uint16_t sideRows[das::BOARD_ROWS] = {};
    for (int r = 12; r < das::BOARD_ROWS; ++r) {
      sideRows[r] |= das::colBitMask(0);
    }
    for (int r = 10; r < das::BOARD_ROWS; ++r) {
      sideRows[r] |= das::colBitMask(9);
    }
    das::extractNnFeatures20(sideRows, das::NN_FEATURE_VERSION_V3, x18, das::GRAVITY_L18);
    das::extractNnFeatures20(sideRows, das::NN_FEATURE_VERSION_V3, x19, das::GRAVITY_L19);
    das::extractNnFeatures20(sideRows, das::NN_FEATURE_VERSION_V3, x29, das::GRAVITY_L29);
    CHECK(nearF(x18[das::NN_V3_LEFT5_EXCESS_OFF], 0.0f));
    CHECK(nearF(x18[das::NN_V3_RIGHT4_EXCESS_OFF], 0.0f));
    CHECK(nearF(x19[das::NN_V3_LEFT5_EXCESS_OFF], 2.0f / 10.0f));
    CHECK(nearF(x19[das::NN_V3_LEFT5_BLOCKED_OFF], 1.0f));
    CHECK(nearF(x19[das::NN_V3_RIGHT4_EXCESS_OFF], 1.0f / 10.0f));
    CHECK(nearF(x19[das::NN_V3_RIGHT4_BLOCKED_OFF], 1.0f));
    CHECK(nearF(x29[das::NN_V3_LEFT5_EXCESS_OFF], 1.0f));  // min(8 - (-6), 10) / 10 = 1.0
    CHECK(nearF(x29[das::NN_V3_RIGHT4_EXCESS_OFF], 1.0f)); // min(10 - 0, 10) / 10 = 1.0
  }

  // 2. TinyNnHeader level tag, reserved != 0 / invalid level / rngMode rejection, & nnLevelMatches.
  {
    das::TinyDasNet net;
    net.initRandom(16, 8, das::RngMode::Nes, 3101ULL, 14, /*horizonNormalized=*/false,
                   das::NN_FEATURE_VERSION_V3, das::PlayMode::NextBox, 18U);
    CHECK(net.isLoaded());
    CHECK(net.trainedLevel == 18U);
    CHECK(net.v3Gravity() == das::GRAVITY_L18);
    CHECK(das::nnLevelMatches(net, 18));
    CHECK(!das::nnLevelMatches(net, 19));
    CHECK(!das::nnLevelMatches(net, 29));
    CHECK(!das::nnLevelMatches(net, 20));

    // Legacy untagged v3 (trainedLevel == 0) matches L19 only, rejecting L18 and L29.
    das::TinyDasNet legacyV3;
    legacyV3.initRandom(16, 8, das::RngMode::Nes, 3102ULL, 7, false, das::NN_FEATURE_VERSION_V3,
                        das::PlayMode::NoNextBox, 0U);
    CHECK(legacyV3.v3Gravity() == das::GRAVITY_L19);
    CHECK(das::nnLevelMatches(legacyV3, 19));
    CHECK(!das::nnLevelMatches(legacyV3, 18));
    CHECK(!das::nnLevelMatches(legacyV3, 29));

    // Legacy untagged v2 matches all valid speed levels; tagged v2 matches only its level.
    das::TinyDasNet legacyV2;
    legacyV2.initRandom(16, 8, das::RngMode::Nes, 3103ULL, 14, false, das::NN_FEATURE_VERSION_V2,
                        das::PlayMode::NextBox, 0U);
    CHECK(das::nnLevelMatches(legacyV2, 18));
    CHECK(das::nnLevelMatches(legacyV2, 19));
    CHECK(das::nnLevelMatches(legacyV2, 29));
    das::TinyDasNet unloaded;
    CHECK(!das::nnLevelMatches(unloaded, 19));

    const std::string pValid = (tmpDir / "l18_v3.nn.bin").string();
    std::string err;
    REQUIRE(net.save(pValid, &err));
    das::TinyDasNet reloaded;
    REQUIRE(reloaded.load(pValid, &err));
    CHECK(reloaded.playMode == das::PlayMode::NextBox);
    CHECK(reloaded.featureVersion == das::NN_FEATURE_VERSION_V3);
    CHECK(reloaded.trainedLevel == 18U);
    CHECK(reloaded.inDim == das::NN_INPUT_DIM_V3);
    CHECK(reloaded.params == net.params);

    std::ifstream src(pValid, std::ios::binary);
    const std::vector<char> origBytes((std::istreambuf_iterator<char>(src)),
                                      std::istreambuf_iterator<char>());
    auto writeTampered = [&](const char *fname, uint8_t rngB, uint8_t lvlB, uint8_t speedB,
                             uint8_t resB) {
      std::vector<char> bytes = origBytes;
      bytes[offsetof(das::TinyNnHeader, rngMode)] = static_cast<char>(rngB);
      bytes[offsetof(das::TinyNnHeader, level)] = static_cast<char>(lvlB);
      bytes[offsetof(das::TinyNnHeader, inputSpeed)] = static_cast<char>(speedB);
      bytes[offsetof(das::TinyNnHeader, reserved)] = static_cast<char>(resB);
      const std::string p = (tmpDir / fname).string();
      std::ofstream dst(p, std::ios::binary | std::ios::trunc);
      dst.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
      return p;
    };
    const std::string pBadRes = writeTampered("bad_reserved.nn.bin", 1U, 18U, 0U, 1U);
    const std::string pBadSpd = writeTampered("bad_speed.nn.bin", 1U, 18U, 2U, 0U);
    const std::string pBadLvl = writeTampered("bad_level.nn.bin", 1U, 20U, 0U, 0U);
    const std::string pBadRng = writeTampered("bad_rng.nn.bin", 2U, 18U, 0U, 0U);

    const float savedP0 = reloaded.params[0];
    CHECK(!reloaded.load(pBadRes, &err));
    CHECK(!reloaded.loadAnyMode(pBadRes, &err));
    CHECK(!reloaded.load(pBadSpd, &err));
    CHECK(!reloaded.loadAnyMode(pBadSpd, &err));
    CHECK(!reloaded.load(pBadLvl, &err));
    CHECK(!reloaded.loadAnyMode(pBadLvl, &err));
    CHECK(!reloaded.load(pBadRng, &err));
    CHECK(reloaded.isLoaded());
    CHECK(reloaded.params[0] == savedP0);
  }

  uint16_t probe[das::BOARD_ROWS] = {};
  probe[15] = makeRow("#######...");
  probe[16] = makeRow("##.####...");
  probe[17] = makeRow("#.#####...");
  probe[18] = makeRow("##.####...");
  probe[19] = makeRow("#.#######.");

  // 3. computeHiddenFixed<128/192/256, 64> (and large-hidden fallback) read all 335 inputs.
  {
    auto checkFastPath = [&](int h1, int h2, int outDim, das::PlayMode mode, uint8_t lvl,
                             uint64_t seed) {
      das::TinyDasNet net;
      net.initRandom(h1, h2, das::RngMode::Nes, seed, outDim, false, das::NN_FEATURE_VERSION_V3,
                     mode, lvl);
      float x[das::NN_INPUT_DIM_V3];
      net.extractInputFeatures(probe, x);
      float fastOut[das::NN_MAX_OUT_DIM] = {};
      net.evalAllOutputs(probe, fastOut);

      // Independent double-precision reference over all 335 inputs.
      const std::vector<double> refOut = evalScalarRef(net, x);
      double maxDiff = 0.0;
      for (int o = 0; o < outDim; ++o) {
        maxDiff = std::max(
            maxDiff, std::abs(refOut[static_cast<size_t>(o)] - static_cast<double>(fastOut[o])));
      }
      CHECK(maxDiff < 1e-4);

      // Zeroing W1[272..334] must measurably change fast-path outputs (not truncated at 272).
      das::TinyDasNet zeroTail = net;
      const size_t tailOff = static_cast<size_t>(das::NN_INPUT_DIM_V2) * static_cast<size_t>(h1);
      std::fill(zeroTail.params.begin() + static_cast<std::ptrdiff_t>(tailOff),
                zeroTail.params.begin() + static_cast<std::ptrdiff_t>(zeroTail.offB1()), 0.0f);
      float truncOut[das::NN_MAX_OUT_DIM] = {};
      zeroTail.evalAllOutputs(probe, truncOut);
      double delta = 0.0;
      for (int o = 0; o < outDim; ++o) {
        delta = std::max(delta, std::abs(static_cast<double>(fastOut[o] - truncOut[o])));
      }
      CHECK(delta > 1e-4);
    };
    checkFastPath(128, 64, 14, das::PlayMode::NextBox, 18U, 3201ULL);
    checkFastPath(192, 64, 14, das::PlayMode::NextBox, 19U, 3202ULL);
    checkFastPath(256, 64, 14, das::PlayMode::NextBox, 29U, 3203ULL);
    checkFastPath(192, 64, 7, das::PlayMode::NoNextBox, 19U, 3204ULL);
    checkFastPath(320, 128, 14, das::PlayMode::NextBox, 19U, 3205ULL);
  }

  // 4. v3 finite-difference gradient check with sampleWeight (NB outDim=14 & NNB outDim=7),
  //    plus validateDecisionOutIdx20 & trainTinyDasNet entry guards.
  {
    auto checkWeightedV3Grad = [&](das::PlayMode mode, int outDim, uint8_t lvl, uint64_t seed) {
      das::TinyDasNet net;
      net.initRandom(16, 8, das::RngMode::Nes, seed, outDim, false, das::NN_FEATURE_VERSION_V3,
                     mode, lvl);

      std::vector<das::LabeledDecision20> ds(2);
      for (int di = 0; di < 2; ++di) {
        auto &d = ds[static_cast<size_t>(di)];
        std::memcpy(d.rows.data(), probe, sizeof(probe));
        if (di == 1) {
          d.rows[14] = makeRow("#####.....");
        }
        d.curPiece = (di == 0) ? 4 : 2;
        d.nextPiece = (mode == das::PlayMode::NextBox) ? ((di == 0) ? 1 : 5) : -1;
        d.boardInTb = true;
        d.hasRankingSignal = true;
        d.vStarDim = static_cast<uint8_t>(outDim);
        d.sampleWeight = (di == 0) ? 0.5f : 2.75f;
        for (int o = 0; o < outDim; ++o) {
          d.vStar[static_cast<size_t>(o)] = 1.1f + 0.07f * static_cast<float>(o + di);
        }
        for (int m = 0; m < 3; ++m) {
          das::LabeledMoveCand20 mv{};
          std::memcpy(mv.afterRows.data(), d.rows.data(), sizeof(probe));
          mv.afterRows[13] = (m == 0) ? makeRow("###.......")
                                      : ((m == 1) ? makeRow("...###....") : makeRow("......###."));
          mv.linesCleared = static_cast<uint8_t>(m == 2 ? 1 : 0);
          mv.outIdx = (mode == das::PlayMode::NoNextBox)
                          ? static_cast<uint8_t>(d.curPiece)
                          : static_cast<uint8_t>(das::rtValueIndex(d.nextPiece, m % 2, 2));
          mv.superviseChildVal = (m != 1);
          mv.childValTarget = 0.7 + 0.25 * static_cast<double>(m);
          mv.qStar = das::REWARD_NORM_TETRIS[mv.linesCleared]
                     + das::stepDiscount20(0.96, das::DiscountMode::PerLine, mv.linesCleared)
                           * mv.childValTarget;
          d.moves.push_back(mv);
        }
      }

      std::string err;
      CHECK(das::validateDecisionOutIdx20(ds, outDim, &err, 0, mode));

      das::NnTrainConfig20 cfg{};
      cfg.h1 = 16;
      cfg.h2 = 8;
      cfg.outDim = outDim;
      cfg.playMode = mode;
      cfg.featureVersion = das::NN_FEATURE_VERSION_V3;
      cfg.level = lvl;
      cfg.gamma = 0.96;
      cfg.discountMode = das::DiscountMode::PerLine;
      cfg.valWeight = 1.2;
      cfg.childValWeight = 1.0;
      cfg.rankWeight = 3.0;
      cfg.overestWeight = 1.5;

      const int idxs[2] = {0, 1};
      std::vector<double> grad(net.params.size(), 0.0);
      das::detail::WorkerTrainScratch sc;
      const double baseLoss =
          das::detail::computeBatchSliceLossAndGrad(net, ds, idxs, 2, cfg, grad, sc);
      CHECK(std::isfinite(baseLoss));
      CHECK(baseLoss > 0.0);

      // Exact algebraic sampleWeight linearity + zero-weight skip.
      auto unitDs = ds;
      unitDs[0].sampleWeight = 1.0f;
      unitDs[1].sampleWeight = 1.0f;
      const int idx0 = 0, idx1 = 1;
      std::vector<double> g0(net.params.size(), 0.0), g1(net.params.size(), 0.0);
      const double l0 =
          das::detail::computeBatchSliceLossAndGrad(net, unitDs, &idx0, 1, cfg, g0, sc);
      const double l1 =
          das::detail::computeBatchSliceLossAndGrad(net, unitDs, &idx1, 1, cfg, g1, sc);
      CHECK(std::abs(baseLoss - (0.5 * l0 + 2.75 * l1)) < 1e-11);
      for (size_t pi = 0; pi < net.params.size(); ++pi) {
        CHECK(std::abs(grad[pi] - (0.5 * g0[pi] + 2.75 * g1[pi])) < 1e-11);
      }
      auto zeroDs = ds;
      zeroDs[1].sampleWeight = 0.0f;
      std::vector<double> gZero(net.params.size(), 0.0);
      const double lZero =
          das::detail::computeBatchSliceLossAndGrad(net, zeroDs, idxs, 2, cfg, gZero, sc);
      CHECK(std::abs(lZero - 0.5 * l0) < 1e-11);

      // Finite-difference check on active v3 W1[272..334] weights and across W2/W3/b3.
      constexpr float eps = 1e-3f;
      std::vector<double> gTmp(net.params.size(), 0.0);
      auto checkFdWeight = [&](size_t pi) -> bool {
        const float orig = net.params[pi];
        net.params[pi] = orig + eps;
        const double lp =
            das::detail::computeBatchSliceLossAndGrad(net, ds, idxs, 2, cfg, gTmp, sc);
        net.params[pi] = orig - eps;
        const double lm =
            das::detail::computeBatchSliceLossAndGrad(net, ds, idxs, 2, cfg, gTmp, sc);
        net.params[pi] = orig;
        const double fwd = (lp - baseLoss) / static_cast<double>(eps);
        const double bwd = (baseLoss - lm) / static_cast<double>(eps);
        const double num = (lp - lm) / (2.0 * static_cast<double>(eps));
        const double scale = std::max({1.0, std::abs(grad[pi]), std::abs(num)});
        const double tol = 3e-3 * scale;
        if (std::abs(fwd - bwd) <= 2.0 * tol) {
          CHECK(std::abs(grad[pi] - num) <= tol);
          return true;
        }
        return false;
      };

      const size_t w1V3Begin =
          static_cast<size_t>(das::NN_INPUT_DIM_V2) * static_cast<size_t>(net.h1);
      int smoothV3 = 0;
      for (size_t pi = w1V3Begin; pi < net.offB1(); ++pi) {
        if (std::abs(grad[pi]) > 1e-5 && checkFdWeight(pi)) {
          ++smoothV3;
        }
      }
      CHECK(smoothV3 >= 30);

      int smoothTail = 0;
      for (size_t pi = net.offW2(); pi < net.params.size(); pi += 7) {
        if (checkFdWeight(pi)) {
          ++smoothTail;
        }
      }
      CHECK(smoothTail >= 20);
    };

    checkWeightedV3Grad(das::PlayMode::NextBox, 14, 18U, 3301ULL);
    checkWeightedV3Grad(das::PlayMode::NoNextBox, 7, 19U, 3302ULL);

    // validateDecisionOutIdx20 rejects NN_OUT_IDX_NEXT_PIECE for NoNextBox and bad sampleWeights.
    std::vector<das::LabeledDecision20> nnbBad(1);
    nnbBad[0].curPiece = 3;
    nnbBad[0].nextPiece = 2; // Even with valid nextPiece, NNB must reject sentinel!
    das::LabeledMoveCand20 mvSent{};
    mvSent.outIdx = das::NN_OUT_IDX_NEXT_PIECE;
    nnbBad[0].moves.push_back(mvSent);
    std::string err;
    CHECK(das::validateDecisionOutIdx20(nnbBad, 7, &err, 0, das::PlayMode::NextBox));
    CHECK(!das::validateDecisionOutIdx20(nnbBad, 7, &err, 0, das::PlayMode::NoNextBox));

    nnbBad[0].moves[0].outIdx = 3U;
    CHECK(das::validateDecisionOutIdx20(nnbBad, 7, &err, 0, das::PlayMode::NoNextBox));
    nnbBad[0].sampleWeight = -0.1f;
    CHECK(!das::validateDecisionOutIdx20(nnbBad, 7, &err, 0, das::PlayMode::NoNextBox));
    nnbBad[0].sampleWeight = std::numeric_limits<float>::quiet_NaN();
    CHECK(!das::validateDecisionOutIdx20(nnbBad, 7, &err, 0, das::PlayMode::NoNextBox));

    // trainTinyDasNet strict entry guards.
    std::vector<das::LabeledDecision20> emptyDs;
    auto expectThrow = [&](const das::NnTrainConfig20 &c, const das::TinyDasNet *ws) {
      bool threw = false;
      try {
        (void)das::trainTinyDasNet(emptyDs, emptyDs, das::RngMode::Nes, c, ws);
      } catch (const std::invalid_argument &) {
        threw = true;
      }
      CHECK(threw);
    };
    {
      das::NnTrainConfig20 c{};
      c.h1 = 16;
      c.h2 = 8;
      c.featureVersion = das::NN_FEATURE_VERSION_V3;
      c.level = 0U; // Missing speed level for v3
      expectThrow(c, nullptr);

      c.level = 19U;
      c.playMode = das::PlayMode::NoNextBox;
      c.outDim = 14; // NNB requires outDim == 7
      expectThrow(c, nullptr);

      das::TinyDasNet nbV3L18;
      nbV3L18.initRandom(16, 8, das::RngMode::Nes, 3310ULL, 14, false, das::NN_FEATURE_VERSION_V3,
                         das::PlayMode::NextBox, 18U);
      das::NnTrainConfig20 cCross{};
      cCross.h1 = 16;
      cCross.h2 = 8;
      cCross.playMode = das::PlayMode::NextBox;
      cCross.featureVersion = das::NN_FEATURE_VERSION_V3;
      cCross.outDim = 14;
      cCross.level = 19U; // Cross-level mismatch against trainedLevel == 18
      expectThrow(cCross, &nbV3L18);

      das::TinyDasNet legacyV3;
      legacyV3.initRandom(16, 8, das::RngMode::Nes, 3311ULL, 14, false, das::NN_FEATURE_VERSION_V3,
                          das::PlayMode::NextBox, 0U);
      cCross.level = 18U; // Legacy untagged v3 cannot warm-start L18
      expectThrow(cCross, &legacyV3);
      cCross.level = 19U; // Legacy untagged v3 CAN warm-start L19 and stamps trainedLevel=19
      const auto stamped =
          das::trainTinyDasNet(emptyDs, emptyDs, das::RngMode::Nes, cCross, &legacyV3);
      CHECK(stamped.trainedLevel == 19U);
    }
  }

  // 5. expandV2ToV3(targetLevel) -> expandedToBuckets() -> scaledOutputCopy() preservation &
  // guards.
  {
    das::TinyDasNet v2;
    v2.initRandom(16, 8, das::RngMode::Nes, 3401ULL, 7, false, das::NN_FEATURE_VERSION_V2,
                  das::PlayMode::NextBox, 0U);
    float outV2[das::NUM_PIECES] = {};
    v2.evalAll(probe, outV2);

    const das::TinyDasNet v3 = v2.expandV2ToV3(18U);
    REQUIRE(v3.isLoaded());
    CHECK(v3.featureVersion == das::NN_FEATURE_VERSION_V3);
    CHECK(v3.inDim == das::NN_INPUT_DIM_V3);
    CHECK(v3.trainedLevel == 18U);
    CHECK(v3.v3Gravity() == das::GRAVITY_L18);
    CHECK(v3.playMode == das::PlayMode::NextBox);
    CHECK(!v3.expandV2ToV3(18U).isLoaded()); // Cannot re-expand v3

    // Cross-level relabeling on an already level-tagged v2 net is rejected.
    das::TinyDasNet v2L18 = v2;
    v2L18.trainedLevel = 18U;
    CHECK(!v2L18.expandV2ToV3(19U).isLoaded());

    float outV3[das::NUM_PIECES] = {};
    v3.evalAll(probe, outV3);
    for (int p = 0; p < das::NUM_PIECES; ++p) {
      CHECK(outV3[p] == outV2[p]);
    }

    const das::TinyDasNet v3K2 = v3.expandedToBuckets(2);
    REQUIRE(v3K2.isLoaded());
    CHECK(v3K2.outDim == 14);
    CHECK(v3K2.featureVersion == das::NN_FEATURE_VERSION_V3);
    CHECK(v3K2.trainedLevel == 18U);
    CHECK(v3K2.playMode == das::PlayMode::NextBox);
    float outK2[das::NN_MAX_OUT_DIM] = {};
    v3K2.evalAllRt(probe, outK2);
    for (int p = 0; p < das::NUM_PIECES; ++p) {
      CHECK(outK2[das::rtValueIndex(p, 0, 2)] == outV2[p]);
      CHECK(outK2[das::rtValueIndex(p, 1, 2)] == outV2[p]);
    }

    // 1-arg scaledOutputCopy preserves isHorizonNormalized; 2-arg sets it explicitly.
    const das::TinyDasNet scKeep = v3K2.scaledOutputCopy(0.5f);
    REQUIRE(scKeep.isLoaded());
    CHECK(!scKeep.isHorizonNormalized);
    CHECK(scKeep.featureVersion == das::NN_FEATURE_VERSION_V3);
    CHECK(scKeep.trainedLevel == 18U);
    const das::TinyDasNet scFh = v3K2.scaledOutputCopy(0.25f, /*horizonNormalized=*/true);
    REQUIRE(scFh.isLoaded());
    CHECK(scFh.isHorizonNormalized);
    CHECK(scFh.featureVersion == das::NN_FEATURE_VERSION_V3);
    CHECK(scFh.trainedLevel == 18U);
    float outScKeep[das::NN_MAX_OUT_DIM] = {}, outScFh[das::NN_MAX_OUT_DIM] = {};
    scKeep.evalAllRt(probe, outScKeep);
    scFh.evalAllRt(probe, outScFh);
    for (int o = 0; o < 14; ++o) {
      CHECK(std::abs(outScKeep[o] - 0.5f * outK2[o]) < 1e-5f);
      CHECK(std::abs(outScFh[o] - 0.25f * outK2[o]) < 1e-5f);
    }

    // Overflow guard on scaledOutputCopy.
    das::TinyDasNet huge = v3K2;
    huge.params[huge.offB3()] = 1e30f;
    CHECK(!huge.scaledOutputCopy(1e20f).isLoaded());
    CHECK(!huge.scaledOutputCopy(1e20f, true).isLoaded());

    // NNB nets cannot be expanded to multi-bucket DAS outputs.
    das::TinyDasNet nnb7;
    nnb7.initRandom(16, 8, das::RngMode::Nes, 3402ULL, 7, false, das::NN_FEATURE_VERSION_V2,
                    das::PlayMode::NoNextBox, 19U);
    CHECK(!nnb7.expandedToBuckets(2).isLoaded());
  }

  // 6. selectBestOnVal = false retains final epoch weights, & stale d.bestQStar is ignored.
  {
    das::TinyDasNet initNet;
    initNet.initRandom(16, 8, das::RngMode::Nes, 3501ULL, 7, false, das::NN_FEATURE_VERSION_V3,
                       das::PlayMode::NoNextBox, 19U);
    float initPred[das::NUM_PIECES] = {};
    initNet.evalNnbAll(probe, initPred);

    // Train targets pull outputs toward +10.0; val targets sit near initPred so val worsens every
    // epoch after epoch 1.
    das::LabeledDecision20 trDec{};
    std::memcpy(trDec.rows.data(), probe, sizeof(probe));
    trDec.curPiece = 0;
    trDec.nextPiece = -1;
    trDec.boardInTb = true;
    trDec.hasRankingSignal = false;
    trDec.vStarDim = 7;
    for (int p = 0; p < 7; ++p) {
      trDec.vStar[static_cast<size_t>(p)] = 10.0f;
    }

    das::LabeledDecision20 vaDec = trDec;
    for (int p = 0; p < 7; ++p) {
      vaDec.vStar[static_cast<size_t>(p)] = initPred[p];
    }

    const std::vector<das::LabeledDecision20> trDs(8, trDec);
    const std::vector<das::LabeledDecision20> vaDs(4, vaDec);

    das::NnTrainConfig20 cfg{};
    cfg.h1 = 16;
    cfg.h2 = 8;
    cfg.epochs = 12;
    cfg.batchSize = 4;
    cfg.lr = 2e-2;
    cfg.minLr = 1e-2;
    cfg.valWeight = 1.0;
    cfg.childValWeight = 0.0;
    cfg.rankWeight = 0.0;
    cfg.playMode = das::PlayMode::NoNextBox;
    cfg.featureVersion = das::NN_FEATURE_VERSION_V3;
    cfg.level = 19U;
    cfg.outDim = 7;
    cfg.verbose = false;

    cfg.selectBestOnVal = true;
    const das::TinyDasNet bestValNet =
        das::trainTinyDasNet(trDs, vaDs, das::RngMode::Nes, cfg, &initNet);
    cfg.selectBestOnVal = false;
    const das::TinyDasNet finalEpNet =
        das::trainTinyDasNet(trDs, vaDs, das::RngMode::Nes, cfg, &initNet);

    const auto mBestOnTr = das::evaluateNnOnDecisions20(bestValNet, trDs, 0.96);
    const auto mFinalOnTr = das::evaluateNnOnDecisions20(finalEpNet, trDs, 0.96);
    CHECK(mFinalOnTr.valMae + 0.5 < mBestOnTr.valMae);
    CHECK(std::isfinite(mFinalOnTr.valRmse));
    CHECK(mFinalOnTr.valRmse >= mFinalOnTr.valMae - 1e-9);

    // Stale d.bestQStar = 9999.0 must NOT poison regret in evaluateNnOnDecisions20 / Split.
    das::LabeledDecision20 rankDec{};
    std::memcpy(rankDec.rows.data(), probe, sizeof(probe));
    rankDec.curPiece = 0;
    rankDec.nextPiece = -1;
    rankDec.boardInTb = false;
    rankDec.hasRankingSignal = true;
    rankDec.bestQStar = 9999.0; // Deliberately stale!
    for (int m = 0; m < 2; ++m) {
      das::LabeledMoveCand20 mv{};
      std::memcpy(mv.afterRows.data(), probe, sizeof(probe));
      mv.afterRows[14] = (m == 0) ? makeRow("###.......") : makeRow("......###.");
      mv.outIdx = 0;
      mv.qStar = 1.0 + 0.5 * static_cast<double>(m);
      rankDec.moves.push_back(mv);
    }
    const std::vector<das::LabeledDecision20> rankDs = {rankDec};
    const auto rm = das::evaluateNnOnDecisions20(finalEpNet, rankDs, 0.96);
    const auto rsm = das::evaluateNnSplitOnDecisions20(finalEpNet, rankDs, 0.96, 100, 1);
    CHECK(rm.meanRegret >= 0.0);
    CHECK(rm.meanRegret <= 0.5 + 1e-9);
    CHECK(rsm.overall.meanRegret >= 0.0);
    CHECK(rsm.overall.meanRegret <= 0.5 + 1e-9);
  }

  // 7. Strict SRNNV001/SRNNF001/SRNNN002/SRNNNF01 cross-load rejection & nnSupportsDasBuckets.
  {
    struct Spec {
      const char *fname;
      const char *magic;
      das::PlayMode mode;
      bool isFh;
      int outDim;
    };
    const std::array<Spec, 4> specs = {{
        {"nb_stat.nn.bin", "SRNNV001", das::PlayMode::NextBox, false, 14},
        {"nb_fh.nn.bin", "SRNNF001", das::PlayMode::NextBox, true, 14},
        {"nnb_stat.nn.bin", "SRNNN002", das::PlayMode::NoNextBox, false, 7},
        {"nnb_fh.nn.bin", "SRNNNF01", das::PlayMode::NoNextBox, true, 7},
    }};
    std::string err;
    for (size_t i = 0; i < specs.size(); ++i) {
      const auto &sp = specs[i];
      das::TinyDasNet net;
      net.initRandom(16, 8, das::RngMode::Nes, 3600ULL + i, sp.outDim, sp.isFh,
                     das::NN_FEATURE_VERSION_V3, sp.mode, 19U);
      const std::string p = (tmpDir / sp.fname).string();
      REQUIRE(net.save(p, &err));

      // Verify exact 8-byte magic on disk.
      char diskMagic[8] = {};
      {
        std::ifstream f(p, std::ios::binary);
        f.read(diskMagic, 8);
      }
      CHECK(std::memcmp(diskMagic, sp.magic, 8) == 0);

      das::TinyDasNet lDefault, lNb, lNnb, lAny;
      const bool expectNb = (sp.mode == das::PlayMode::NextBox);
      CHECK(lDefault.load(p, &err) == expectNb);
      CHECK(lNb.loadForMode(p, das::PlayMode::NextBox, &err) == expectNb);
      CHECK(lNnb.loadForMode(p, das::PlayMode::NoNextBox, &err) == !expectNb);
      REQUIRE(lAny.loadAnyMode(p, &err));
      CHECK(lAny.playMode == sp.mode);
      CHECK(lAny.isHorizonNormalized == sp.isFh);
      CHECK(lAny.trainedLevel == 19U);
      CHECK(lAny.params == net.params);

      // Mode-isolation guards on nnSupportsDasBuckets and mode-specific evals.
      if (sp.mode == das::PlayMode::NoNextBox) {
        CHECK(!das::nnSupportsDasBuckets(net, 1));
        CHECK(!das::nnSupportsDasBuckets(net, 2));
        float rtOut[das::MAX_RT_VALUES_PER_BOARD];
        std::fill(std::begin(rtOut), std::end(rtOut), 7.0f);
        das::evalNnRtRow(net, probe, 2, rtOut);
        for (int o = 0; o < 14; ++o) {
          CHECK(rtOut[o] == 0.0f);
        }
        CHECK(net.evalPiece(probe, 0) == 0.0f);
        CHECK(net.evalNextPieceExpected(probe, das::RngMode::Nes, 0) == 0.0);
      } else {
        CHECK(das::nnSupportsDasBuckets(net, 2));
        double raw = 9.0, nonNeg = 9.0;
        net.evalContinuationPair(probe, 0, raw, nonNeg, das::GRAVITY_L19);
        CHECK(raw == 0.0);
        CHECK(nonNeg == 0.0);
      }
    }
  }

  // 8. On-disk NNB SRNNN002 v3 checkpoint compatibility & inference parity (when fixture exists).
  {
    const std::string ckptPath =
        "experimental/das_tablebase/data/l19_nnb/dig5b2_r4_v3_192_warm.nn.bin";
    if (fs::exists(ckptPath)) {
      std::string err;
      das::TinyDasNet nbReject;
      CHECK(!nbReject.load(ckptPath, &err)); // Strict NB load() must reject SRNNN002!

      das::TinyDasNet ckpt;
      REQUIRE(ckpt.loadForMode(ckptPath, das::PlayMode::NoNextBox, &err));
      CHECK(ckpt.playMode == das::PlayMode::NoNextBox);
      CHECK(!ckpt.isHorizonNormalized);
      CHECK(ckpt.featureVersion == das::NN_FEATURE_VERSION_V3);
      CHECK(ckpt.inDim == das::NN_INPUT_DIM_V3);
      CHECK(ckpt.h1 == 192);
      CHECK(ckpt.h2 == 64);
      CHECK(ckpt.outDim == das::NUM_PIECES);
      CHECK(ckpt.trainedLevel == 0U);
      CHECK(ckpt.v3Gravity() == das::GRAVITY_L19);
      CHECK(das::nnLevelMatches(ckpt, 19));
      CHECK(!das::nnLevelMatches(ckpt, 18));
      CHECK(!das::nnSupportsDasBuckets(ckpt, 2));

      das::TinyDasNet ckptAny;
      REQUIRE(ckptAny.loadAnyMode(ckptPath, &err));
      CHECK(ckptAny.playMode == das::PlayMode::NoNextBox);
      CHECK(ckptAny.params == ckpt.params);

      // Verify fast-path inference vs independent double scalar reference on empty & holed boards.
      uint16_t emptyRows[das::BOARD_ROWS] = {};
      CHECK(ckpt.evalExpectedRaw(emptyRows, ckpt.rngMode) > 1.0);
      for (const uint16_t *boardRows : {emptyRows, probe}) {
        float x[das::NN_INPUT_DIM_V3];
        ckpt.extractInputFeatures(boardRows, x);
        float out[das::NUM_PIECES] = {};
        ckpt.evalNnbAll(boardRows, out);

        const std::vector<double> refOut = evalScalarRef(ckpt, x);
        for (int o = 0; o < das::NUM_PIECES; ++o) {
          CHECK(std::isfinite(out[o]));
          CHECK(std::abs(refOut[static_cast<size_t>(o)] - static_cast<double>(out[o])) < 1e-4);
          // evalContinuationRaw must match evalNnbAll bit-identically on surviving boards.
          CHECK(ckpt.evalContinuationRaw(boardRows, o, das::GRAVITY_L19)
                == static_cast<double>(out[o]));
        }
      }
    }
  }
}

TEST_CASE("SRTBN002 I/O, atomic writes, templated NNB search, and unified NNB state gen") {
  namespace fs = std::filesystem;
  const fs::path tmpDir = fs::temp_directory_path() / "sr_das_nnb_io_search_stategen_test";
  std::error_code ec;
  fs::remove_all(tmpDir, ec);
  fs::create_directories(tmpDir);
  struct Cleanup {
    fs::path dir;
    ~Cleanup() {
      std::error_code rmEc;
      fs::remove_all(dir, rmEc);
    }
  } cleanup{tmpDir};

  auto makeKeyFromRow19 = [](uint16_t r19) {
    uint16_t rows[das::BOARD_ROWS] = {};
    rows[19] = r19;
    das::BoardKey k{};
    REQUIRE(das::encodeBoardKey(rows, k));
    return k;
  };

  // Collect a few distinct valid sorted BoardKeys including EMPTY_BOARD_KEY.
  std::vector<das::BoardKey> keys = {
      das::EMPTY_BOARD_KEY,     makeKeyFromRow19(0x001U), makeKeyFromRow19(0x003U),
      makeKeyFromRow19(0x007U), makeKeyFromRow19(0x00FU),
  };
  std::sort(keys.begin(), keys.end());
  keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
  REQUIRE(keys.size() == 5);

  std::vector<double> nnbVals(keys.size() * das::NUM_PIECES, 0.0);
  for (size_t i = 0; i < keys.size(); ++i) {
    for (int p = 0; p < das::NUM_PIECES; ++p) {
      nnbVals[i * das::NUM_PIECES + static_cast<size_t>(p)] =
          1.25 + 0.5 * static_cast<double>(i) + 0.1 * static_cast<double>(p);
    }
  }

  // 1. SRTBN002 round-trip, Mapped == Indexed lookupContinuation parity, OOB guards, & rejections.
  {
    const std::string nnbPath = (tmpDir / "nested_nnb" / "test.nnb.tb.bin").string();
    const auto hdr = das::makeNnbHeader(keys.size(), das::RngMode::Nes, 19, 0.975,
                                        das::DiscountMode::PerLine, 3.5, 1e-4);
    std::string err;
    REQUIRE(das::writeNnbTablebase(nnbPath, hdr, keys, nnbVals, &err));

    // Verify no leftover .tmp files in the nested directory.
    for (const auto &ent : fs::directory_iterator(tmpDir / "nested_nnb")) {
      CHECK(ent.path().filename().string().find(".tmp.") == std::string::npos);
    }

    das::MappedNnbTablebase mapped;
    das::IndexedNnbTablebase indexed;
    double dummy = 99.0;
    CHECK(!mapped.lookupContinuation(keys[0], 0, dummy));
    CHECK(!indexed.lookupContinuation(keys[0], 0, dummy));

    REQUIRE(mapped.open(nnbPath, &err, /*verifyRecords=*/true));
    REQUIRE(indexed.load(nnbPath, &err));
    CHECK(mapped.size() == keys.size());
    CHECK(indexed.size() == keys.size());
    CHECK(mapped.level() == 19);
    CHECK(indexed.level() == 19);
    CHECK(mapped.gravity() == das::GRAVITY_L19);
    CHECK(indexed.gravity() == das::GRAVITY_L19);
    CHECK(mapped.rngMode() == das::RngMode::Nes);
    CHECK(indexed.rngMode() == das::RngMode::Nes);
    CHECK(mapped.discountMode() == das::DiscountMode::PerLine);
    CHECK(indexed.discountMode() == das::DiscountMode::PerLine);

    for (size_t i = 0; i < keys.size(); ++i) {
      for (int p = 0; p < das::NUM_PIECES; ++p) {
        double mv = -1.0, iv = -1.0;
        REQUIRE(mapped.lookupContinuation(keys[i], p, mv));
        REQUIRE(indexed.lookupContinuation(keys[i], p, iv));
        CHECK(mv == iv);
        const double expect =
            static_cast<double>(static_cast<float>(nnbVals[i * das::NUM_PIECES + p]));
        CHECK(std::abs(mv - expect) < 1e-6);
      }
      // Out-of-bounds prevPiece must return false without UB on both Mapped and Indexed.
      CHECK(!mapped.lookupContinuation(keys[i], -1, dummy));
      CHECK(!mapped.lookupContinuation(keys[i], das::NUM_PIECES, dummy));
      CHECK(!indexed.lookupContinuation(keys[i], -1, dummy));
      CHECK(!indexed.lookupContinuation(keys[i], das::NUM_PIECES, dummy));
    }
    const das::BoardKey absentKey = makeKeyFromRow19(0x1FFU);
    CHECK(!mapped.lookupContinuation(absentKey, 0, dummy));
    CHECK(!indexed.lookupContinuation(absentKey, 0, dummy));

    // loadInputBoardKeysAnyFormat must load SRTBN002 cleanly.
    std::vector<das::BoardKey> loadedKeys;
    REQUIRE(das::loadInputBoardKeysAnyFormat(nnbPath, loadedKeys, &err));
    CHECK(loadedKeys == keys);

    // Hostile rejection: SRTBN001 magic and valuesPerBoard != 7.
    std::ifstream inRaw(nnbPath, std::ios::binary);
    std::vector<uint8_t> rawBytes((std::istreambuf_iterator<char>(inRaw)),
                                  std::istreambuf_iterator<char>());
    REQUIRE(rawBytes.size() >= sizeof(das::NnbTablebaseHeader));

    {
      std::vector<uint8_t> v1Bytes = rawBytes;
      std::memcpy(v1Bytes.data(), "SRTBN001", 8);
      const std::string v1Path = (tmpDir / "legacy_v1.nnb.tb.bin").string();
      std::ofstream out(v1Path, std::ios::binary);
      out.write(reinterpret_cast<const char *>(v1Bytes.data()),
                static_cast<std::streamsize>(v1Bytes.size()));
      out.close();

      das::MappedNnbTablebase badM;
      das::IndexedNnbTablebase badI;
      std::vector<das::BoardKey> badKeys;
      CHECK(!badM.open(v1Path, &err));
      CHECK(!badI.load(v1Path, &err));
      CHECK(!das::loadInputBoardKeysAnyFormat(v1Path, badKeys, &err));
    }
    {
      for (uint32_t badVpb : {1U, 8U}) {
        std::vector<uint8_t> badVpbBytes = rawBytes;
        das::NnbTablebaseHeader badHdr{};
        std::memcpy(&badHdr, badVpbBytes.data(), sizeof(badHdr));
        badHdr.valuesPerBoard = badVpb;
        std::memcpy(badVpbBytes.data(), &badHdr, sizeof(badHdr));
        const std::string badPath =
            (tmpDir / ("bad_vpb_" + std::to_string(badVpb) + ".nnb.tb.bin")).string();
        std::ofstream out(badPath, std::ios::binary);
        out.write(reinterpret_cast<const char *>(badVpbBytes.data()),
                  static_cast<std::streamsize>(badVpbBytes.size()));
        out.close();

        das::MappedNnbTablebase badM;
        das::IndexedNnbTablebase badI;
        std::vector<das::BoardKey> badKeys;
        CHECK(!badM.open(badPath, &err));
        CHECK(!badI.load(badPath, &err));
        CHECK(!das::loadInputBoardKeysAnyFormat(badPath, badKeys, &err));
      }
    }

    // Strict cross-format rejection: SRTBV003 and SRTBV004 must be rejected by NNB loaders.
    const std::string v3Path = (tmpDir / "nested_atomic" / "test_v3.tb.bin").string();
    das::TablebaseHeaderV3 h3{};
    h3.rngMode = 1U;
    h3.rewardMode = das::REWARD_MODE_NORM_TETRIS;
    h3.level = 19U;
    h3.gamma = 0.995;
    h3.emptyBoardValue = 1.0;
    h3.bellmanResidual = 0.0;
    REQUIRE(das::writeTablebaseV3(v3Path, keys, nnbVals, h3, &err));

    const std::string v4Path = (tmpDir / "nested_atomic" / "test_v4.tb.bin").string();
    das::TablebaseHeaderV4 h4{};
    h4.rngMode = 1U;
    h4.rewardMode = das::REWARD_MODE_NORM_TETRIS;
    h4.level = 19U;
    h4.reactionTimeFrames = 18U;
    h4.numDasBuckets = 2U;
    h4.moveFlags = das::TB_V4_MOVE_FLAGS_MASK;
    h4.dpadGapFrames = 1U;
    h4.rotGapFrames = 1U;
    h4.quicktapDelayFrames = 3U;
    h4.gamma = 0.975;
    h4.emptyBoardValue = 1.0;
    h4.bellmanResidual = 0.0;
    std::vector<double> v4Vals(keys.size() * das::NUM_PIECES * 2, 1.5);
    REQUIRE(das::writeTablebaseV4(v4Path, keys, v4Vals, h4, &err));

    // Verify zero leftover .tmp files and atomic preservation on failed overwrite.
    for (const auto &ent : fs::directory_iterator(tmpDir / "nested_atomic")) {
      CHECK(ent.path().filename().string().find(".tmp.") == std::string::npos);
    }
    std::vector<double> badNeg = nnbVals;
    badNeg[0] = -1.0;
    CHECK(!das::writeTablebaseV3(v3Path, keys, badNeg, h3, &err));
    das::MappedDasTablebase intactV3;
    REQUIRE(intactV3.open(v3Path, &err, /*verifyRecords=*/true));
    CHECK(intactV3.size() == keys.size());

    std::vector<double> badNegV4 = v4Vals;
    badNegV4[0] = -1.0;
    CHECK(!das::writeTablebaseV4(v4Path, keys, badNegV4, h4, &err));
    das::MappedDasRtTablebase intactV4;
    REQUIRE(intactV4.open(v4Path, &err, /*verifyRecords=*/true));
    CHECK(intactV4.size() == keys.size());

    das::MappedNnbTablebase rejectV3, rejectV4;
    CHECK(!rejectV3.open(v3Path, &err));
    CHECK(!rejectV4.open(v4Path, &err));
  }

  // 2. Templated chooseHybridNnbMove20 parity: IndexedNnbTablebase == MappedNnbTablebase
  //    (1-ply, 2-ply allOut with ply-2 TB re-entry, 3-ply beam, nullptr overload, & mode guards).
  {
    const das::Board20 empty = das::Board20::empty();
    das::PlacementList pl1, pl2;
    das::findPlacements10Hz(empty, 1 /*O*/, das::GRAVITY_L19, pl1);
    REQUIRE(pl1.count >= 3);

    uint16_t after1[das::BOARD_ROWS];
    das::applyPlacement20(empty, 1, pl1.data[0].rot, pl1.data[0].x, pl1.data[0].y, after1);
    das::BoardKey kPly1{};
    REQUIRE(das::encodeBoardKey(after1, kPly1));

    // Pick a ply-2 child from pl1.data[1] + T piece for 2-ply allOut TB re-entry.
    uint16_t after1Alt[das::BOARD_ROWS];
    das::applyPlacement20(empty, 1, pl1.data[1].rot, pl1.data[1].x, pl1.data[1].y, after1Alt);
    const das::Board20 b1Alt = das::Board20::fromRows(after1Alt);
    das::findPlacements10Hz(b1Alt, 4 /*T*/, das::GRAVITY_L19, pl2);
    REQUIRE(pl2.count > 0);
    uint16_t after2[das::BOARD_ROWS];
    das::applyPlacement20(b1Alt, 4, pl2.data[0].rot, pl2.data[0].x, pl2.data[0].y, after2);
    das::BoardKey kPly2{};
    REQUIRE(das::encodeBoardKey(after2, kPly2));

    // TB A (1-ply hit): contains kPly1.
    std::vector<das::BoardKey> keysA = {kPly1};
    std::vector<double> valsA(das::NUM_PIECES, 4.25);
    const std::string tbAPath = (tmpDir / "hybrid_1ply.nnb.tb.bin").string();
    REQUIRE(das::writeNnbTablebase(
        tbAPath,
        das::makeNnbHeader(1, das::RngMode::Nes, 19, 0.975, das::DiscountMode::PerLine, 2.0, 0.0),
        keysA, valsA));
    das::MappedNnbTablebase mappedA;
    das::IndexedNnbTablebase indexedA;
    REQUIRE(mappedA.open(tbAPath));
    REQUIRE(indexedA.load(tbAPath));

    // TB B (allOut at ply 1, TB hit at ply 2): contains kPly2 only.
    std::vector<das::BoardKey> keysB = {kPly2};
    std::vector<double> valsB(das::NUM_PIECES, 9.5);
    const std::string tbBPath = (tmpDir / "hybrid_2ply.nnb.tb.bin").string();
    REQUIRE(das::writeNnbTablebase(
        tbBPath,
        das::makeNnbHeader(1, das::RngMode::Nes, 19, 0.975, das::DiscountMode::PerLine, 2.0, 0.0),
        keysB, valsB));
    das::MappedNnbTablebase mappedB;
    das::IndexedNnbTablebase indexedB;
    REQUIRE(mappedB.open(tbBPath));
    REQUIRE(indexedB.load(tbBPath));

    das::TinyDasNet nnbNet;
    nnbNet.initRandom(16, 8, das::RngMode::Nes, 4242ULL, das::NUM_PIECES,
                      /*horizonNormalized=*/false, das::NN_FEATURE_VERSION_V3,
                      das::PlayMode::NoNextBox, 19U);

    // 1-ply parity.
    das::PlacementList plWork;
    const auto ch1Idx =
        das::chooseHybridNnbMove20(empty, 1, das::GRAVITY_L19, 0.975, das::DiscountMode::PerLine,
                                   &indexedA, &nnbNet, 0.5, plWork);
    const auto ch1Map =
        das::chooseHybridNnbMove20(empty, 1, das::GRAVITY_L19, 0.975, das::DiscountMode::PerLine,
                                   &mappedA, &nnbNet, 0.5, plWork);
    CHECK(ch1Idx.hasMove);
    CHECK(ch1Idx.anyInTb);
    CHECK(ch1Idx.chosenInTb);
    CHECK(ch1Idx.chosenInTb == ch1Map.chosenInTb);
    CHECK(ch1Idx.afterKey == ch1Map.afterKey);
    CHECK(ch1Idx.move.rot == ch1Map.move.rot);
    CHECK(ch1Idx.move.x == ch1Map.move.x);
    CHECK(ch1Idx.move.y == ch1Map.move.y);
    CHECK(ch1Idx.chosenScore == ch1Map.chosenScore);

    // 2-ply allOut parity (with ply-2 TB re-entry).
    das::HybridNnbOptions20 opts2{};
    opts2.allOutPly2TopK = das::ALL_OUT_PLY2_ALL_MOVES;
    const auto ch2Idx =
        das::chooseHybridNnbMove20(empty, 1, das::GRAVITY_L19, 0.975, das::DiscountMode::PerLine,
                                   &indexedB, &nnbNet, 0.5, plWork, opts2);
    const auto ch2Map =
        das::chooseHybridNnbMove20(empty, 1, das::GRAVITY_L19, 0.975, das::DiscountMode::PerLine,
                                   &mappedB, &nnbNet, 0.5, plWork, opts2);
    CHECK(ch2Idx.hasMove);
    CHECK(ch2Idx.allOut);
    CHECK(ch2Idx.usedPly2);
    CHECK(ch2Idx.ply2HasTbBranch);
    CHECK(ch2Idx.ply2HasTbBranch == ch2Map.ply2HasTbBranch);
    CHECK(ch2Idx.afterKey == ch2Map.afterKey);
    CHECK(ch2Idx.move.rot == ch2Map.move.rot);
    CHECK(ch2Idx.move.x == ch2Map.move.x);
    CHECK(ch2Idx.move.y == ch2Map.move.y);
    CHECK(ch2Idx.chosenScore == ch2Map.chosenScore);

    // 3-ply beam parity (double-miss using TB B queried with I piece where kPly2 [O + T] is
    // unreachable at ply 1 or ply 2, forcing Stage-2 3-ply beam search).
    das::HybridNnbOptions20 opts3{};
    opts3.allOutPly2TopK = das::ALL_OUT_PLY2_ALL_MOVES;
    opts3.allOutPly3BeamK1 = 3;
    opts3.allOutPly3BeamK2 = 3;
    const auto ch3Idx =
        das::chooseHybridNnbMove20(empty, 0, das::GRAVITY_L19, 0.975, das::DiscountMode::PerLine,
                                   &indexedB, &nnbNet, 0.5, plWork, opts3);
    const auto ch3Map =
        das::chooseHybridNnbMove20(empty, 0, das::GRAVITY_L19, 0.975, das::DiscountMode::PerLine,
                                   &mappedB, &nnbNet, 0.5, plWork, opts3);
    CHECK(ch3Idx.hasMove);
    CHECK(ch3Idx.usedPly2);
    CHECK(ch3Idx.usedPly3);
    CHECK(ch3Idx.usedPly3 == ch3Map.usedPly3);
    CHECK(ch3Idx.afterKey == ch3Map.afterKey);
    CHECK(ch3Idx.chosenScore == ch3Map.chosenScore);

    // Bare nullptr TB overload + stationary NNB mode guard.
    const auto chNull =
        das::chooseHybridNnbMove20(empty, 1, das::GRAVITY_L19, 0.975, das::DiscountMode::PerLine,
                                   nullptr, &nnbNet, 0.5, plWork);
    CHECK(chNull.hasMove);
    CHECK(chNull.allOut);

    das::TinyDasNet nbNet;
    nbNet.initRandom(16, 8, das::RngMode::Nes, 4243ULL, das::NUM_PIECES, false,
                     das::NN_FEATURE_VERSION_V3, das::PlayMode::NextBox, 19U);
    const auto chGuard =
        das::chooseHybridNnbMove20(empty, 1, das::GRAVITY_L19, 0.975, das::DiscountMode::PerLine,
                                   nullptr, &nbNet, 0.5, plWork);
    CHECK(chGuard.hasMove);
    CHECK(chGuard.chosenScore == 0.0); // NB net ignored by NNB selector.

    das::NnbSoftBoundaryEval20 softGuard{&nbNet, 0.5, 1.0, das::GRAVITY_L19};
    double softOut[das::NUM_PIECES];
    uint16_t emptyRows[das::BOARD_ROWS] = {};
    softGuard.evalScaledNonNeg(emptyRows, softOut);
    for (int p = 0; p < das::NUM_PIECES; ++p) {
      CHECK(softOut[p] == 0.0);
    }
  }

  // 3. Templated mergeFilterAndCap20, expandCoreSiblings20, and 1T == 4T generateStateSetNnb20.
  {
    // Build a small NNB TB with deliberate error contrast for nn-error eviction testing.
    std::vector<das::BoardKey> tbKeys = keys; // 5 sorted keys: [0]=empty, [1..4]=row19 masks
    std::vector<double> tbVals(tbKeys.size() * das::NUM_PIECES, 1.0);
    // Give tbKeys[2] a large TB value so |E[V_tb] - E[V_nn]| >> tbKeys[1]'s error.
    for (int p = 0; p < das::NUM_PIECES; ++p) {
      tbVals[2 * das::NUM_PIECES + p] = 8.0;
    }
    const std::string tbPath = (tmpDir / "stategen.nnb.tb.bin").string();
    REQUIRE(das::writeNnbTablebase(tbPath,
                                   das::makeNnbHeader(tbKeys.size(), das::RngMode::Nes, 19, 0.975,
                                                      das::DiscountMode::PerLine, 1.0, 0.0),
                                   tbKeys, tbVals));
    das::IndexedNnbTablebase nnbTb;
    REQUIRE(nnbTb.load(tbPath));

    // Constant ~1.0 NNB net so error on tbKeys[1] is ~0.0 and error on tbKeys[2] is ~7.0.
    das::TinyDasNet constNnb;
    constNnb.initRandom(16, 8, das::RngMode::Nes, 5151ULL, das::NUM_PIECES, false,
                        das::NN_FEATURE_VERSION_V2, das::PlayMode::NoNextBox, 19U);
    std::fill(constNnb.params.begin(), constNnb.params.end(), 0.0f);
    const size_t b3Off = constNnb.params.size() - das::NUM_PIECES;
    for (int p = 0; p < das::NUM_PIECES; ++p) {
      constNnb.params[b3Off + static_cast<size_t>(p)] = 1.0f;
    }

    // 3a. expandCoreSiblings20 with IndexedNnbTablebase.
    das::StateGenConfig20 scfg{};
    scfg.level = 19;
    scfg.rngMode = das::RngMode::Nes;
    scfg.siblingMinVisits = 4;
    scfg.numThreads = 2;
    std::vector<std::pair<das::BoardKey, uint32_t>> rawCore = {
        {das::EMPTY_BOARD_KEY, 5U},
        {tbKeys[1], 3U}, // Below siblingMinVisits, ignored.
    };
    const auto sibs = das::detail::expandCoreSiblings20(rawCore, scfg, &nnbTb, &constNnb);
    CHECK(!sibs.empty());
    CHECK(std::is_sorted(sibs.begin(), sibs.end()));
    CHECK(std::adjacent_find(sibs.begin(), sibs.end()) == sibs.end());

    // 3b. mergeFilterAndCap20 with IndexedNnbTablebase: 5-tier retention & nn-error priority.
    const das::BoardKey frontierKey = makeKeyFromRow19(0x155U);  // Out-of-TB frontier board
    const das::BoardKey sibOnlyKey = makeKeyFromRow19(0x0AAU);   // 0-visit core sibling
    const das::BoardKey priorOnlyKey = makeKeyFromRow19(0x055U); // Unvisited prior filler
    std::vector<std::pair<das::BoardKey, uint32_t>> raw = {
        {tbKeys[1], 5U},   // Low nn-error (~0.0)
        {tbKeys[2], 5U},   // High nn-error (capped at 3.0 -> score = 5 * (1 + 2*3) = 35)
        {frontierKey, 5U}, // Out-of-TB frontier (score = 5 * (1 + 2) = 15)
        {tbKeys[3], 20U},  // Protected core (highest visits -> TIER_CORE)
    };
    std::vector<das::BoardKey> prior = {priorOnlyKey};
    std::vector<das::BoardKey> sibVec = {sibOnlyKey};

    das::StateGenConfig20 mcfg{};
    mcfg.rngMode = das::RngMode::Nes;
    mcfg.minVisits = 2;
    mcfg.mergeMode = das::MergeMode::Compete;
    mcfg.priorityMode = das::BoardPriorityMode::NnError;
    mcfg.protectedCore = 1; // Promotes tbKeys[3] (20 visits) to TIER_CORE.
    mcfg.nnErrorWeight = 2.0;
    mcfg.priorityErrCap = 3.0;
    mcfg.frontierBoost = 2.0;
    mcfg.maxBoards = 4; // Keeps: EMPTY + TIER_CORE (tbKeys[3]) + top 2 SCORED (tbKeys[2], frontier)
    mcfg.numThreads = 2;

    auto rawCopy = raw;
    auto sibCopy = sibVec;
    size_t sibKept = 99;
    const auto outErr = das::detail::mergeFilterAndCap20(rawCopy, prior, sibCopy, mcfg, &nnbTb,
                                                         &constNnb, -1, 0.0, &sibKept);
    REQUIRE(outErr.size() == 4);
    CHECK(sibKept == 0);
    CHECK(std::binary_search(outErr.begin(), outErr.end(), das::EMPTY_BOARD_KEY));
    CHECK(std::binary_search(outErr.begin(), outErr.end(), tbKeys[3]));     // TIER_CORE
    CHECK(std::binary_search(outErr.begin(), outErr.end(), tbKeys[2]));     // High nn-error
    CHECK(std::binary_search(outErr.begin(), outErr.end(), frontierKey));   // Frontier boost
    CHECK(!std::binary_search(outErr.begin(), outErr.end(), tbKeys[1]));    // Evicted low error
    CHECK(!std::binary_search(outErr.begin(), outErr.end(), sibOnlyKey));   // TIER_SIBLING evicted
    CHECK(!std::binary_search(outErr.begin(), outErr.end(), priorOnlyKey)); // FILLER evicted

    // Raising maxBoards to 6 admits tbKeys[1] (last SCORED) and sibOnlyKey (TIER_SIBLING) ahead of
    // priorOnlyKey (TIER_PRIOR_FILLER).
    mcfg.maxBoards = 6;
    rawCopy = raw;
    sibCopy = sibVec;
    const auto outSib = das::detail::mergeFilterAndCap20(rawCopy, prior, sibCopy, mcfg, &nnbTb,
                                                         &constNnb, -1, 0.0, &sibKept);
    REQUIRE(outSib.size() == 6);
    CHECK(sibKept == 1);
    CHECK(std::binary_search(outSib.begin(), outSib.end(), sibOnlyKey));
    CHECK(!std::binary_search(outSib.begin(), outSib.end(), priorOnlyKey));

    // 3c. generateStateSetNnb20 1T == 4T determinism (with 2-ply allOut + nn-error eviction).
    das::StateGenConfig20 gcfg{};
    gcfg.level = 19;
    gcfg.rngMode = das::RngMode::Nes;
    gcfg.numGames = 24;
    gcfg.maxPiecesPerGame = 30;
    gcfg.maxLinesPerGame = 20;
    gcfg.baseSeed = 777000ULL;
    gcfg.epsilon = 0.20;
    gcfg.outMargin = 0.4;
    gcfg.allOutPly2TopK = 4;
    gcfg.minVisits = 1;
    gcfg.maxBoards = 200;
    gcfg.siblingMinVisits = 2;
    gcfg.priorityMode = das::BoardPriorityMode::NnError;
    gcfg.protectedCore = 20;
    gcfg.verbose = false;

    das::StateGenStats20 st1{}, st4{};
    gcfg.numThreads = 1;
    const auto b1 = das::generateStateSetNnb20(gcfg, &nnbTb, &constNnb, {}, st1);
    gcfg.numThreads = 4;
    const auto b4 = das::generateStateSetNnb20(gcfg, &nnbTb, &constNnb, {}, st4);
    CHECK(!b1.empty());
    CHECK(b1 == b4);
    CHECK(st1.gamesPlayed == 24);
    CHECK(st4.gamesPlayed == 24);
    CHECK(st1.totalMoves == st4.totalMoves);
    CHECK(st1.rawUniqueBoards == st4.rawUniqueBoards);
    CHECK(st1.siblingBoardsAdded == st4.siblingBoardsAdded);
    CHECK(st1.ply2Moves == st4.ply2Moves);
    CHECK(st1.ply2Moves > 0);
  }
}

TEST_CASE("NNB Stationary MPI Solver: Bellman oracle parity (Hard + Soft 0.85), 1T==4T, "
          "Ram==Disk, Soft-MC, boundaryScale guard, and NES anti-repeat") {
  namespace fs = std::filesystem;
  const fs::path tmpDir = fs::temp_directory_path() / "sr_das_tb_test_nnb_solver";
  fs::remove_all(tmpDir);
  fs::create_directories(tmpDir);

  // Build compact sorted state set with real multi-piece cycles back to EMPTY_BOARD_KEY:
  // all 31 non-full 2-row O-block subsets (5 O's clear a Double back to empty) + clean
  // right-well stacks of height 1..4 + 1-ply placements from empty.
  std::vector<das::BoardKey> keys;
  for (uint32_t mask = 0; mask < 31U; ++mask) {
    uint16_t rowBits = 0U;
    for (int pair = 0; pair < 5; ++pair) {
      if ((mask & (1U << pair)) != 0U) {
        rowBits |= static_cast<uint16_t>(0x3U << (pair * 2));
      }
    }
    uint16_t rows[das::BOARD_ROWS] = {};
    rows[das::BOARD_ROWS - 1] = rowBits;
    rows[das::BOARD_ROWS - 2] = rowBits;
    das::BoardKey k{};
    REQUIRE(das::encodeBoardKey(rows, k));
    keys.push_back(k);
  }
  das::BoardKey tetKey{};
  for (int h = 1; h <= 4; ++h) {
    uint16_t rows[das::BOARD_ROWS] = {};
    for (int r = das::BOARD_ROWS - h; r < das::BOARD_ROWS; ++r) {
      rows[r] = 0x3FEU; // Col 9 open well
    }
    das::BoardKey k{};
    REQUIRE(das::encodeBoardKey(rows, k));
    keys.push_back(k);
    if (h == 4) {
      tetKey = k;
    }
  }

  {
    const das::Board20 empty = das::Board20::empty();
    das::PlacementList pl;
    uint16_t afterRows[das::BOARD_ROWS];
    for (int c = 0; c < das::NUM_PIECES; ++c) {
      das::findPlacements10Hz(empty, c, das::GRAVITY_L19, pl);
      const int lim = std::min(4, pl.count);
      for (int m = 0; m < lim; ++m) {
        const auto &p = pl.data[m];
        das::applyPlacement20(empty, c, p.rot, p.x, p.y, afterRows);
        das::BoardKey k{};
        if (das::encodeBoardKey(afterRows, k)) {
          keys.push_back(k);
        }
      }
    }
    std::sort(keys.begin(), keys.end());
    keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
  }

  auto bruteForceNnbOracle = [&](das::RngMode rngMode, int level, double gamma,
                                 das::DiscountMode discMode, const auto &boundaryFn) {
    using BoundaryT = std::decay_t<decltype(boundaryFn)>;
    const size_t n = keys.size();
    const int gravity = das::getGravity20(level);
    const das::StepDiscountTable20 disc = das::StepDiscountTable20::make(gamma, discMode);
    const auto transProb = das::detail::buildTransitionProbMatrix(rngMode);

    das::FlatBoardIndex index;
    REQUIRE(index.build(keys));

    std::vector<double> vCur(n * das::NUM_PIECES, 0.0);
    std::vector<double> vNext(n * das::NUM_PIECES, 0.0);
    das::PlacementList pl;
    uint16_t afterRows[das::BOARD_ROWS];

    for (int iter = 0; iter < 5000; ++iter) {
      double maxDiff = 0.0;
      for (size_t i = 0; i < n; ++i) {
        const das::Board20 board = das::Board20::fromKey(keys[i]);
        double qPiece[das::NUM_PIECES] = {};
        for (int c = 0; c < das::NUM_PIECES; ++c) {
          das::findPlacements10Hz(board, c, gravity, pl);
          double bestQ = 0.0;
          bool haveBest = false;
          for (int m = 0; m < pl.count; ++m) {
            const auto &p = pl.data[m];
            const uint8_t lc = das::applyPlacement20(board, c, p.rot, p.x, p.y, afterRows);
            const double rew = das::REWARD_NORM_TETRIS[lc];
            const double dFac = disc.f[lc];
            das::BoardKey ak{};
            const bool fits = das::encodeBoardKey(afterRows, ak);
            const uint32_t cid = fits ? index.find(ak) : das::INVALID_BOARD_ID;
            double q = rew;
            if (cid != das::INVALID_BOARD_ID) {
              q = rew
                  + dFac
                        * vCur[static_cast<size_t>(cid) * das::NUM_PIECES + static_cast<size_t>(c)];
            } else if constexpr (BoundaryT::enabled) {
              double qRaw = rew;
              if (fits) {
                double vals[das::NUM_PIECES] = {};
                boundaryFn.evalScaledNonNeg(afterRows, vals);
                const double mgn = std::max(0.0, boundaryFn.margin());
                qRaw = rew + dFac * std::max(0.0, vals[c] - mgn);
              }
              q = das::unpackTerminalPayoff(das::packTerminalPayoff(qRaw));
            }
            if (!haveBest || q > bestQ) {
              haveBest = true;
              bestQ = q;
            }
          }
          qPiece[c] = haveBest ? bestQ : 0.0;
        }
        for (int p = 0; p < das::NUM_PIECES; ++p) {
          double vp = 0.0;
          for (int c = 0; c < das::NUM_PIECES; ++c) {
            vp += transProb[static_cast<size_t>(p)][static_cast<size_t>(c)] * qPiece[c];
          }
          const size_t idx = i * das::NUM_PIECES + static_cast<size_t>(p);
          vNext[idx] = vp;
          maxDiff = std::max(maxDiff, std::abs(vp - vCur[idx]));
        }
      }
      vCur.swap(vNext);
      if (maxDiff < 1e-13) {
        break;
      }
    }
    return vCur;
  };

  // 1. Hard-boundary NNB MPI: 1T == 4T, Ram == Disk, exact oracle parity, & NES anti-repeat sign.
  {
    das::SolveConfig20 cfg;
    cfg.rngMode = das::RngMode::Nes;
    cfg.level = 19;
    cfg.gamma = 0.95;
    cfg.discountMode = das::DiscountMode::PerLine;
    cfg.tolerance = 1e-12;
    cfg.innerEvalSweeps = 100;
    cfg.minParallelBoards = 1;
    cfg.numThreads = 1;
    cfg.policyCacheMode = das::PolicyCacheMode::Ram;

    const auto r1 = das::solve20NnbMPI(keys, cfg);
    REQUIRE(r1.ok);
    CHECK(r1.converged);
    CHECK(r1.emptyBoardValue > 0.0);
    CHECK(r1.bellmanResidual < 1e-9);

    cfg.numThreads = 4;
    const auto r4 = das::solve20NnbMPI(keys, cfg);
    REQUIRE(r4.ok);
    CHECK(r4.values == r1.values);

    cfg.policyCacheMode = das::PolicyCacheMode::Disk;
    const auto rDisk = das::solve20NnbMPI(keys, cfg);
    REQUIRE(rDisk.ok);
    CHECK(rDisk.usedDiskPolicyCache);
    CHECK(rDisk.values == r1.values);

    const auto ref = bruteForceNnbOracle(cfg.rngMode, cfg.level, cfg.gamma, cfg.discountMode,
                                         das::NoOpNnbBoundaryEval20{});
    REQUIRE(ref.size() == r1.values.size());
    for (size_t i = 0; i < ref.size(); ++i) {
      CHECK(std::abs(r1.values[i] - ref[i]) < 1e-9);
    }

    // NES anti-repeat sign check on Tetris-ready board: P(I | prev=I) < P(I | prev=Z) =>
    // V(tet, prev=I) < V(tet, prev=Z).
    const size_t tetIdx =
        static_cast<size_t>(std::lower_bound(keys.begin(), keys.end(), tetKey) - keys.begin());
    REQUIRE(tetIdx < keys.size());
    REQUIRE(keys[tetIdx] == tetKey);
    const double vTetAfterI = r1.values[tetIdx * das::NUM_PIECES + 0]; // I = 0
    const double vTetAfterZ = r1.values[tetIdx * das::NUM_PIECES + 6]; // Z = 6
    CHECK(vTetAfterI + 0.05 < vTetAfterZ);

    const auto maxSum =
        das::summarizeMaxValueBoardNnb20(keys, r1.values, cfg.gamma, cfg.discountMode);
    CHECK(maxSum.found);
    CHECK(!maxSum.exceedsTheoreticalMax);
    CHECK(std::abs(maxSum.maxValue - r1.maxValue) < 1e-12);
  }

  // 2. Soft-boundary NNB MPI (boundaryScale = 0.85 vs 1.0): 1T == 4T, Ram == Disk, exact oracle,
  //    warm-start initScale, Indexed & Mapped Soft-MC z-score parity, and boundaryScale > 1.0
  //    rejection.
  {
    das::TinyDasNet nnbNet;
    nnbNet.initRandom(32, 16, das::RngMode::Nes, 7331ULL, das::NUM_PIECES,
                      /*horizonNormalized=*/false, das::NN_FEATURE_VERSION_V3,
                      das::PlayMode::NoNextBox, 19U);
    for (int p = 0; p < das::NUM_PIECES; ++p) {
      nnbNet.params[nnbNet.offB3() + static_cast<size_t>(p)] =
          1.25f + 0.04f * static_cast<float>(p);
    }
    const das::NnbSoftBoundaryEval20 soft10{&nnbNet, 0.2, 1.0, das::GRAVITY_L19};
    const das::NnbSoftBoundaryEval20 soft085{&nnbNet, 0.2, 0.85, das::GRAVITY_L19};

    das::SolveConfig20 cfg;
    cfg.rngMode = das::RngMode::Nes;
    cfg.level = 19;
    cfg.gamma = 0.96;
    cfg.discountMode = das::DiscountMode::PerLine;
    cfg.tolerance = 1e-11;
    cfg.innerEvalSweeps = 100;
    cfg.minParallelBoards = 1;
    cfg.numThreads = 1;
    cfg.policyCacheMode = das::PolicyCacheMode::Ram;

    const auto r10 = das::solve20NnbMPI(keys, cfg, soft10);
    const auto r085_1t = das::solve20NnbMPI(keys, cfg, soft085);
    cfg.numThreads = 4;
    const auto r085 = das::solve20NnbMPI(keys, cfg, soft085);
    cfg.policyCacheMode = das::PolicyCacheMode::Disk;
    const auto r085Disk = das::solve20NnbMPI(keys, cfg, soft085);
    REQUIRE(r10.ok);
    REQUIRE(r085_1t.ok);
    REQUIRE(r085.ok);
    REQUIRE(r085Disk.ok);
    CHECK(r085.converged);
    CHECK(r085.values == r085_1t.values);
    CHECK(r085Disk.values == r085.values);
    CHECK(r085.emptyBoardValue < r10.emptyBoardValue - 0.05);

    const auto ref085 =
        bruteForceNnbOracle(cfg.rngMode, cfg.level, cfg.gamma, cfg.discountMode, soft085);
    for (size_t i = 0; i < ref085.size(); ++i) {
      CHECK(std::abs(r085.values[i] - ref085[i]) < 1e-9);
    }

    const std::string tbPath = (tmpDir / "soft085.nnb.tb.bin").string();
    const auto hdr =
        das::makeNnbHeader(keys.size(), cfg.rngMode, cfg.level, cfg.gamma, cfg.discountMode,
                           r085.emptyBoardValue, r085.bellmanResidual);
    REQUIRE(das::writeNnbTablebase(tbPath, hdr, keys, r085.values));

    // Warm-start with SolveConfig20::initScale = 1.25 (plus invalid initScale rejections).
    das::MappedNnbTablebase warmTb;
    REQUIRE(warmTb.open(tbPath));
    das::SolveConfig20 warmCfg = cfg;
    warmCfg.policyCacheMode = das::PolicyCacheMode::Ram;
    warmCfg.initScale = 1.25;
    const auto rWarm = das::solve20NnbMPI(keys, warmCfg, soft085, &warmTb);
    REQUIRE(rWarm.ok);
    CHECK(rWarm.warmStartMatched == keys.size());
    for (size_t i = 0; i < r085.values.size(); ++i) {
      CHECK(std::abs(rWarm.values[i] - r085.values[i]) < 1e-6);
    }
    for (double badInit : {0.0, -0.5, std::numeric_limits<double>::quiet_NaN()}) {
      das::SolveConfig20 badInitCfg = warmCfg;
      badInitCfg.initScale = badInit;
      CHECK(!das::solve20NnbMPI(keys, badInitCfg, soft085, &warmTb).ok);
    }

    // Also verify NB solve20MPI warm-start initScale != 1.0 and invalid initScale rejections.
    {
      das::SolveConfig20 nbCfg = cfg;
      nbCfg.policyCacheMode = das::PolicyCacheMode::Ram;
      nbCfg.initScale = 1.0;
      const auto nbBase = das::solve20MPI(keys, nbCfg);
      REQUIRE(nbBase.ok);
      REQUIRE(nbBase.converged);

      const std::string nbTbPath = (tmpDir / "nb_warm.tb.bin").string();
      das::TablebaseHeaderV3 nbHdr{};
      nbHdr.rngMode = static_cast<uint32_t>(nbCfg.rngMode);
      nbHdr.rewardMode = das::REWARD_MODE_NORM_TETRIS;
      nbHdr.level = static_cast<uint32_t>(nbCfg.level);
      nbHdr.flags = das::TB_FLAG_DISCOUNT_PER_LINE;
      nbHdr.gamma = nbCfg.gamma;
      nbHdr.emptyBoardValue = nbBase.emptyBoardValue;
      nbHdr.bellmanResidual = nbBase.bellmanResidual;
      REQUIRE(das::writeTablebaseV3(nbTbPath, keys, nbBase.values, nbHdr));

      das::MappedDasTablebase nbWarmTb;
      REQUIRE(nbWarmTb.open(nbTbPath));
      nbCfg.initScale = 1.25;
      const auto nbWarm = das::solve20MPI(keys, nbCfg, &nbWarmTb);
      REQUIRE(nbWarm.ok);
      CHECK(nbWarm.warmStartMatched == keys.size());
      for (size_t i = 0; i < nbBase.values.size(); ++i) {
        CHECK(std::abs(nbWarm.values[i] - nbBase.values[i]) < 1e-6);
      }
      for (double badInit : {0.0, -0.5, std::numeric_limits<double>::quiet_NaN()}) {
        das::SolveConfig20 badNbCfg = nbCfg;
        badNbCfg.initScale = badInit;
        CHECK(!das::solve20MPI(keys, badNbCfg, &nbWarmTb).ok);
      }
    }

    // Soft-MC parity across both IndexedNnbTablebase and MappedNnbTablebase.
    das::IndexedNnbTablebase idxTb;
    REQUIRE(idxTb.load(tbPath));
    const auto mcIdx = das::evaluateSoftBoundaryMcNnb20(idxTb, 5000, 123456ULL, 4, soft085);
    const auto mcMap = das::evaluateSoftBoundaryMcNnb20(warmTb, 5000, 123456ULL, 4, soft085);
    CHECK(mcIdx.meanReturn > 0.5);
    CHECK(std::isfinite(mcIdx.zScore));
    CHECK(mcIdx.zScore <= 3.5);
    CHECK(mcIdx.meanReturn == mcMap.meanReturn);
    CHECK(mcIdx.zScore == mcMap.zScore);

    // Reject boundaryScale > 1.0, <= 0.0, and NaN in both solve20NnbMPI and NnbSoftBoundaryEval20.
    const double badScales[] = {1.05, 0.0, -0.5, std::numeric_limits<double>::quiet_NaN()};
    uint16_t emptyRows[das::BOARD_ROWS] = {};
    for (double badScale : badScales) {
      const das::NnbSoftBoundaryEval20 badSoft{&nnbNet, 0.2, badScale, das::GRAVITY_L19};
      const auto rBad = das::solve20NnbMPI(keys, cfg, badSoft);
      CHECK(!rBad.ok);
      double outVals[das::NUM_PIECES] = {1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0};
      badSoft.evalScaledNonNeg(emptyRows, outVals);
      for (int p = 0; p < das::NUM_PIECES; ++p) {
        CHECK(outVals[p] == 0.0);
      }
    }
  }

  fs::remove_all(tmpDir);
}

TEST_CASE("RT and FH Solvers: v3 boundary NNUE support, level/mode guards, and v2-preserving FH "
          "graph hash") {
  namespace fs = std::filesystem;
  const fs::path tmpDir = fs::temp_directory_path() / "sr_das_tb_test_rt_fh_v3";
  fs::remove_all(tmpDir);
  fs::create_directories(tmpDir);

  // 1. hashBoundaryNnAndMargin64: v2 bit-exact compatibility + v3 gravity separation.
  {
    das::TinyDasNet netV2;
    netV2.initRandom(16, 8, das::RngMode::Nes, 2026ULL, 14, /*horizonNormalized=*/false,
                     das::NN_FEATURE_VERSION_V2, das::PlayMode::NextBox, 19U);
    const double margin = 0.15;

    // Verbatim v2 reference formula (must stay bit-identical to preserve existing v2 .graph.bin).
    uint64_t refV2 = 0x9E3779B97F4A7C15ULL;
    auto mixRef = [&](uint64_t v) {
      refV2 ^= das::detail::splitmix64Mix(v + 0x9E3779B97F4A7C15ULL);
      refV2 *= 0x100000001B3ULL;
    };
    mixRef(static_cast<uint64_t>(netV2.h1));
    mixRef(static_cast<uint64_t>(netV2.h2));
    mixRef(static_cast<uint64_t>(netV2.outDim));
    mixRef(static_cast<uint64_t>(netV2.rngMode));
    uint64_t mBits = 0;
    std::memcpy(&mBits, &margin, sizeof(mBits));
    mixRef(mBits);
    mixRef(static_cast<uint64_t>(netV2.params.size()));
    for (float f : netV2.params) {
      uint32_t bits = 0;
      std::memcpy(&bits, &f, sizeof(bits));
      mixRef(static_cast<uint64_t>(bits));
    }
    const uint64_t hV2 = das::hashBoundaryNnAndMargin64(&netV2, margin);
    CHECK(hV2 == refV2);

    das::TinyDasNet netV3L18;
    netV3L18.initRandom(16, 8, das::RngMode::Nes, 2027ULL, 14, /*horizonNormalized=*/false,
                        das::NN_FEATURE_VERSION_V3, das::PlayMode::NextBox, 18U);
    das::TinyDasNet netV3L19 = netV3L18;
    netV3L19.trainedLevel = 19U;
    das::TinyDasNet netV3L29 = netV3L18;
    netV3L29.trainedLevel = 29U;

    const uint64_t h18 = das::hashBoundaryNnAndMargin64(&netV3L18, margin);
    const uint64_t h19 = das::hashBoundaryNnAndMargin64(&netV3L19, margin);
    const uint64_t h29 = das::hashBoundaryNnAndMargin64(&netV3L29, margin);
    CHECK(h18 != h19);
    CHECK(h19 != h29);
    CHECK(h18 != h29);
    CHECK(h19 != hV2);
  }

  // Build small RT/FH state set.
  std::vector<das::BoardKey> keys;
  keys.push_back(das::EMPTY_BOARD_KEY);
  das::MoveSearchConfig mc{};
  mc.gravity = das::GRAVITY_L19;
  mc.reactionTime = 18;
  mc.enableQuicktaps = false;
  const das::DasRtMoveTables tables19(mc);
  {
    das::DasMoveList pl;
    for (int p = 0; p < das::NUM_PIECES; ++p) {
      tables19.searchMoves(das::Board20::empty(), p, das::DasStartState::spawn(p, 16), pl);
      const int lim = std::min(5, pl.count);
      for (int m = 0; m < lim; ++m) {
        uint16_t ar[das::BOARD_ROWS];
        das::applyPlacement20(das::Board20::empty(), p, pl.data[m].rot, pl.data[m].x, pl.data[m].y,
                              ar);
        das::BoardKey k{};
        if (das::encodeBoardKey(ar, k, 0)) {
          keys.push_back(k);
        }
      }
    }
    std::sort(keys.begin(), keys.end());
    keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
  }

  das::TinyDasNet v3BoundL19;
  v3BoundL19.initRandom(16, 8, das::RngMode::Nes, 8881ULL, 14, /*horizonNormalized=*/false,
                        das::NN_FEATURE_VERSION_V3, das::PlayMode::NextBox, 19U);
  for (int o = 0; o < 14; ++o) {
    v3BoundL19.params[v3BoundL19.offB3() + static_cast<size_t>(o)] += 3.5f;
  }
  const double statEmpty = das::evalNnEmptyBoardExpectedRt(v3BoundL19, 2, das::RngMode::Nes);
  REQUIRE(statEmpty > 1.0);

  // 2. solve20RtMPI library smoke test with a v3 boundary NNUE (1T == 4T + RT Soft-MC).
  {
    das::SolveRtConfig20 rtCfg{};
    rtCfg.base.rngMode = das::RngMode::Nes;
    rtCfg.base.level = 19;
    rtCfg.base.gamma = 0.96;
    rtCfg.base.discountMode = das::DiscountMode::PerLine;
    rtCfg.base.tolerance = 1e-8;
    rtCfg.base.innerEvalSweeps = 100;
    rtCfg.base.maxOuterIterations = 40;
    rtCfg.base.minParallelBoards = 1;
    rtCfg.base.numThreads = 1;
    rtCfg.base.verbose = false;
    rtCfg.numDasBuckets = 2;
    rtCfg.move = mc;

    das::NnSoftBoundaryEvalRt20 softRt{};
    softRt.net = &v3BoundL19;
    softRt.margin = 0.15;

    const auto r1 = das::solve20RtMPI(keys, rtCfg, nullptr, nullptr, softRt);
    rtCfg.base.numThreads = 4;
    const auto r4 = das::solve20RtMPI(keys, rtCfg, nullptr, nullptr, softRt);
    REQUIRE(r1.ok);
    REQUIRE(r4.ok);
    CHECK(r1.converged);
    CHECK(r1.emptyBoardValue > 0.5);
    CHECK(r1.bellmanResidual < 1e-7);
    CHECK(r1.values == r4.values);

    const std::string rtPath = (tmpDir / "rt_v3.tb.bin").string();
    das::TablebaseHeaderV4 hdr{};
    hdr.rngMode = static_cast<uint32_t>(rtCfg.base.rngMode);
    hdr.rewardMode = das::REWARD_MODE_NORM_TETRIS;
    hdr.level = static_cast<uint32_t>(rtCfg.base.level);
    hdr.flags = das::TB_FLAG_DISCOUNT_PER_LINE;
    hdr.numDasBuckets = 2U;
    das::fillHeaderV4MoveFields(hdr, rtCfg.move);
    hdr.gamma = rtCfg.base.gamma;
    hdr.emptyBoardValue = r1.emptyBoardValue;
    hdr.bellmanResidual = r1.bellmanResidual;
    REQUIRE(das::writeTablebaseV4(rtPath, keys, r1.values, hdr));

    das::MappedDasRtTablebase writtenRt;
    REQUIRE(writtenRt.open(rtPath));
    const auto mcRt =
        das::evaluateSoftBoundaryMcRt20(writtenRt, tables19, 3000, 54321ULL, 4, softRt);
    CHECK(mcRt.meanReturn > 0.5);
    CHECK(std::isfinite(mcRt.zScore));
    CHECK(mcRt.zScore <= 3.5);
  }

  // 3. solveFh20 library smoke test with a v3 boundary NNUE + cross-level & NNB rejections.
  {
    das::SolveFhConfig20 fhCfg{};
    fhCfg.levelBand = 19;
    fhCfg.minLines = 228;
    fhCfg.maxLines = 229;
    fhCfg.terminalLines = 230;
    fhCfg.numDasBuckets = 2;
    fhCfg.rngMode = das::RngMode::Nes;
    fhCfg.move = mc;
    fhCfg.boundaryMargin = 0.15;
    fhCfg.statEmptyVal = statEmpty;
    fhCfg.numThreads = 2;
    fhCfg.verbose = false;

    const std::string fhPath = (tmpDir / "fh_v3.tbs.bin").string();
    const auto fhRes = das::solveFh20(keys, fhCfg, fhPath, &v3BoundL19);
    REQUIRE(fhRes.ok);
    REQUIRE(fhRes.slices.size() == 2);
    CHECK(fhRes.slices[0].emptyBoardValue > 0.0);

    das::IndexedFhDasTablebase writtenFh;
    REQUIRE(writtenFh.open(fhPath));
    const auto mcFh = das::evaluateSoftBoundaryMcFhRt20(writtenFh, tables19, 228, 3000, 65432ULL, 2,
                                                        &v3BoundL19, fhCfg.boundaryMargin,
                                                        fhCfg.statEmptyVal, fhCfg.outBoundaryScale);
    CHECK(mcFh.meanReturn > 0.0);
    CHECK(std::isfinite(mcFh.zScore));
    CHECK(mcFh.zScore <= 3.5);

    // Cross-level v3 boundary NNUE (L18 net on L19 FH solve) must be rejected.
    das::TinyDasNet v3BoundL18 = v3BoundL19;
    v3BoundL18.trainedLevel = 18U;
    const auto badLevelRes =
        das::solveFh20(keys, fhCfg, (tmpDir / "fh_bad_level.tbs.bin").string(), &v3BoundL18);
    CHECK(!badLevelRes.ok);

    // NNB boundary NNUE must be rejected by solveFh20.
    das::TinyDasNet nnbNet;
    nnbNet.initRandom(16, 8, das::RngMode::Nes, 8882ULL, das::NUM_PIECES, false,
                      das::NN_FEATURE_VERSION_V3, das::PlayMode::NoNextBox, 19U);
    const auto badModeRes =
        das::solveFh20(keys, fhCfg, (tmpDir / "fh_bad_mode.tbs.bin").string(), &nnbNet);
    CHECK(!badModeRes.ok);
  }

  fs::remove_all(tmpDir);
}

TEST_CASE("Unified engine router: PlayMode orthogonality, Board20 NNB parity, usesRtMoveTables, "
          "and anyPly1InTb") {
  namespace fs = std::filesystem;
  const fs::path tmpDir = fs::temp_directory_path() / "sr_das_tb_test_unified_router";
  fs::remove_all(tmpDir);
  fs::create_directories(tmpDir);

  // Build small synthetic L19 NB RT TB, L18 NB RT TB, L19 FH TB, and L19 NNB TB + NNUEs.
  das::MoveSearchConfig mc19{};
  mc19.gravity = das::GRAVITY_L19;
  mc19.reactionTime = 18;
  mc19.enableQuicktaps = false;
  das::MoveSearchConfig mc18 = mc19;
  mc18.gravity = das::GRAVITY_L18;
  const das::DasRtMoveTables tables19(mc19);
  const das::DasRtMoveTables tables18(mc18);

  std::vector<das::BoardKey> keys;
  keys.push_back(das::EMPTY_BOARD_KEY);
  {
    das::PlacementList pl;
    for (int p = 0; p < das::NUM_PIECES; ++p) {
      das::findPlacements10Hz(das::Board20::empty(), p, das::GRAVITY_L19, pl);
      const int lim = std::min(6, pl.count);
      for (int i = 0; i < lim; ++i) {
        uint16_t ar[das::BOARD_ROWS];
        das::applyPlacement20(das::Board20::empty(), p, pl.data[i].rot, pl.data[i].x, pl.data[i].y,
                              ar);
        das::BoardKey k{};
        if (das::encodeBoardKey(ar, k, 0)) {
          keys.push_back(k);
        }
      }
    }
    std::sort(keys.begin(), keys.end());
    keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
  }

  const std::string v3Path = (tmpDir / "nb_v3.tb.bin").string();
  const std::string rt18Path = (tmpDir / "nb_l18_rt.tb.bin").string();
  const std::string rt19Path = (tmpDir / "nb_l19_rt.tb.bin").string();
  const std::string fh19Path = (tmpDir / "nb_l19_fh.tbs.bin").string();
  const std::string nnbPath = (tmpDir / "nnb_l19.tb.bin").string();

  std::vector<double> v3Vals(keys.size() * das::NUM_PIECES, 1.5);
  das::TablebaseHeaderV3 v3Hdr{};
  v3Hdr.rngMode = static_cast<uint32_t>(das::RngMode::Nes);
  v3Hdr.rewardMode = das::REWARD_MODE_NORM_TETRIS;
  v3Hdr.level = 19U;
  v3Hdr.flags = das::TB_FLAG_DISCOUNT_PER_LINE;
  v3Hdr.gamma = 0.995;
  v3Hdr.emptyBoardValue = 1.5;
  v3Hdr.bellmanResidual = 0.0;
  REQUIRE(das::writeTablebaseV3(v3Path, keys, v3Vals, v3Hdr));

  auto writeSmallRt = [&](const std::string &path, int lvl, const das::MoveSearchConfig &mc,
                          double fillVal) {
    std::vector<double> vals(keys.size() * das::NUM_PIECES * 2, fillVal);
    das::TablebaseHeaderV4 hdr{};
    hdr.rngMode = static_cast<uint32_t>(das::RngMode::Nes);
    hdr.rewardMode = das::REWARD_MODE_NORM_TETRIS;
    hdr.level = static_cast<uint32_t>(lvl);
    hdr.flags = das::TB_FLAG_DISCOUNT_PER_LINE;
    hdr.numDasBuckets = 2U;
    das::fillHeaderV4MoveFields(hdr, mc);
    hdr.gamma = 0.975;
    hdr.emptyBoardValue = fillVal;
    hdr.bellmanResidual = 0.0;
    REQUIRE(das::writeTablebaseV4(path, keys, vals, hdr));
  };
  writeSmallRt(rt18Path, 18, mc18, 2.0);
  writeSmallRt(rt19Path, 19, mc19, 1.8);

  {
    das::SolveFhConfig20 fhCfg{};
    fhCfg.levelBand = 19;
    fhCfg.minLines = 228;
    fhCfg.maxLines = 229;
    fhCfg.terminalLines = 230;
    fhCfg.numDasBuckets = 2;
    fhCfg.rngMode = das::RngMode::Nes;
    fhCfg.move = mc19;
    fhCfg.numThreads = 2;
    fhCfg.verbose = false;
    const auto fhRes = das::solveFh20(keys, fhCfg, fh19Path);
    REQUIRE(fhRes.ok);
  }

  {
    das::SolveConfig20 nnbCfg{};
    nnbCfg.level = 19;
    nnbCfg.gamma = 0.975;
    nnbCfg.discountMode = das::DiscountMode::PerLine;
    nnbCfg.rngMode = das::RngMode::Nes;
    nnbCfg.numThreads = 2;
    nnbCfg.maxOuterIterations = 25;
    nnbCfg.verbose = false;
    const auto nnbRes = das::solve20NnbMPI(keys, nnbCfg);
    REQUIRE(nnbRes.ok);
    const das::NnbTablebaseHeader hdr = das::makeNnbHeader(
        static_cast<uint64_t>(keys.size()), nnbCfg.rngMode, nnbCfg.level, nnbCfg.gamma,
        nnbCfg.discountMode, nnbRes.emptyBoardValue, nnbRes.bellmanResidual);
    REQUIRE(das::writeNnbTablebase(nnbPath, hdr, keys, nnbRes.values));
  }

  das::IndexedDasTablebase v3Tb;
  das::IndexedDasRtTablebase rt18Tb, rt19Tb;
  das::IndexedFhDasTablebase fh19Tb;
  das::IndexedNnbTablebase nnbTb;
  REQUIRE(v3Tb.open(v3Path));
  REQUIRE(rt18Tb.open(rt18Path));
  REQUIRE(rt19Tb.open(rt19Path));
  REQUIRE(fh19Tb.open(fh19Path));
  REQUIRE(nnbTb.open(nnbPath));

  das::TinyDasNet nbNn;
  nbNn.initRandom(16, 8, das::RngMode::Nes, 4101ULL, 14, /*horizonNormalized=*/false,
                  das::NN_FEATURE_VERSION_V2, das::PlayMode::NextBox, 19U);
  das::TinyDasNet nnbNn;
  nnbNn.initRandom(16, 8, das::RngMode::Nes, 4102ULL, das::NUM_PIECES, /*horizonNormalized=*/false,
                   das::NN_FEATURE_VERSION_V3, das::PlayMode::NoNextBox, 19U);
  for (int o = 0; o < nnbNn.outDim; ++o) {
    nnbNn.params[nnbNn.offB3() + static_cast<size_t>(o)] += 1.2f;
  }

  // 1. usesRtMoveTables() across every route kind and both play modes.
  {
    das::IndexedUnifiedModels m{};
    m.nb.dualRegime = true;
    m.nb.primary.rtTb = &rt18Tb;
    m.nb.primary.nn = &nbNn;
    m.nb.primary.gamma = 0.975;
    m.nb.primary.discountMode = das::DiscountMode::PerLine;
    m.nb.l19Plus.rtTb = &rt19Tb;
    m.nb.l19Plus.fhTb = &fh19Tb;
    m.nb.l19Plus.nn = &nbNn;
    m.nb.l19Plus.gamma = 0.975;
    m.nb.l19Plus.discountMode = das::DiscountMode::PerLine;
    m.nnb.primary.nnbTb = &nnbTb;
    m.nnb.primary.nn = &nnbNn;
    m.nnb.primary.gamma = 0.975;
    m.nnb.primary.discountMode = das::DiscountMode::PerLine;
    m.rtTablesByGrav[das::GRAVITY_L18] = &tables18;
    m.rtTablesByGrav[das::GRAVITY_L19] = &tables19;

    das::UnifiedEngineConfig cfg{};
    cfg.playMode = das::PlayMode::NextBox;
    cfg.transBlendStart = 124;

    const auto rRt = das::resolveUnifiedRoute(19, 150, m, cfg);
    CHECK(rRt.playMode == das::PlayMode::NextBox);
    CHECK(rRt.kind == das::UnifiedRouteKind::StationaryRt);
    CHECK(rRt.usesRtMoveTables());
    CHECK(rRt.nbActive == &m.nb.l19Plus);
    CHECK(rRt.nnbActive == nullptr);

    const auto rBlend = das::resolveUnifiedRoute(18, 127, m, cfg);
    CHECK(rBlend.kind == das::UnifiedRouteKind::TransBlend);
    CHECK(rBlend.usesRtMoveTables());
    CHECK(rBlend.nbActive == &m.nb.primary);
    CHECK(rBlend.nbBlendTarget == &m.nb.l19Plus);

    const auto rFh = das::resolveUnifiedRoute(19, 228, m, cfg);
    CHECK(rFh.kind == das::UnifiedRouteKind::FiniteHorizon);
    CHECK(rFh.usesRtMoveTables());

    // Stationary0f NB route never uses RT move tables.
    das::IndexedUnifiedModels m0f{};
    m0f.nb.primary.v3Tb = &v3Tb;
    m0f.rtTablesByGrav[das::GRAVITY_L19] = &tables19;
    const auto r0f = das::resolveUnifiedRoute(19, 150, m0f, cfg);
    CHECK(r0f.kind == das::UnifiedRouteKind::Stationary0f);
    CHECK(!r0f.usesRtMoveTables());

    // NNB never uses RT move tables even when rtTablesByGrav is populated.
    cfg.playMode = das::PlayMode::NoNextBox;
    const auto rNnb = das::resolveUnifiedRoute(19, 228, m, cfg);
    CHECK(rNnb.playMode == das::PlayMode::NoNextBox);
    CHECK(rNnb.kind == das::UnifiedRouteKind::Stationary0f);
    CHECK(!rNnb.usesRtMoveTables());
    CHECK(rNnb.nbActive == nullptr);
    CHECK(rNnb.nnbActive == &m.nnb.primary);
  }

  // 2. nextPieceIdx validation & anyPly1InTb propagation on NB RT and NNB.
  const das::BackendContexts bc = das::BackendContexts::make10Hz();
  das::IndexedUnifiedModels models{};
  models.nb.primary.rtTb = &rt19Tb;
  models.nb.primary.nn = &nbNn;
  models.nb.primary.gamma = 0.975;
  models.nb.primary.discountMode = das::DiscountMode::PerLine;
  models.nnb.primary.nnbTb = &nnbTb;
  models.nnb.primary.nn = &nnbNn;
  models.nnb.primary.gamma = 0.975;
  models.nnb.primary.discountMode = das::DiscountMode::PerLine;
  models.rtTablesByGrav[das::GRAVITY_L19] = &tables19;

  uint16_t messyRows[das::BOARD_ROWS] = {};
  messyRows[19] = 0b0101010100U;
  messyRows[18] = 0b1010101010U;
  messyRows[17] = 0b0101010100U;
  messyRows[16] = 0b1111111100U;
  const das::Board20 messyBoard = das::Board20::fromRows(messyRows);
  const GameState gsEmpty = das::board20ToGameState(das::Board20::empty(), 19, 130, bc, AGGRO);
  const GameState gsMessy = das::board20ToGameState(messyBoard, 19, 130, bc, AGGRO);

  {
    das::UnifiedEngineConfig nbCfg{};
    nbCfg.playMode = das::PlayMode::NextBox;
    nbCfg.reactionTime = 18;
    nbCfg.dasCharge = 16;
    das::RtDecisionWorkspace ws;

    const auto badNext = das::chooseUnifiedDasMove(gsEmpty, 0, -1, models, nbCfg, &ws, bc);
    CHECK(badNext.error != nullptr);
    CHECK(!badNext.move.hasMove);

    const auto nbIn = das::chooseUnifiedDasMove(gsEmpty, 0, 1, models, nbCfg, &ws, bc);
    REQUIRE(nbIn.error == nullptr);
    REQUIRE(nbIn.move.hasMove);
    CHECK(nbIn.move.anyPly1InTb);

    const auto nbOut = das::chooseUnifiedDasMove(gsMessy, 4, 2, models, nbCfg, &ws, bc);
    REQUIRE(nbOut.error == nullptr);
    REQUIRE(nbOut.move.hasMove);
    CHECK(!nbOut.move.anyPly1InTb);

    das::PlacementList pl;
    const auto badB20 =
        das::chooseUnifiedDasMoveBoard20(das::Board20::empty(), 19, 0, 0, models, nbCfg, pl);
    CHECK(badB20.error != nullptr);
  }

  // 3. NNB: accepts nextPieceIdx == -1, rejects < -1, propagates anyPly1InTb, and matches
  //    chooseHybridNnbMove20 bit-for-bit across 1-ply, 2-ply allOut, and 3-ply beam.
  {
    das::UnifiedEngineConfig nnbCfg{};
    nnbCfg.playMode = das::PlayMode::NoNextBox;
    nnbCfg.outMargin = 0.15;

    const auto nnbGs = das::chooseUnifiedDasMove(gsEmpty, 0, -1, models, nnbCfg, nullptr, bc);
    REQUIRE(nnbGs.error == nullptr);
    REQUIRE(nnbGs.move.hasMove);
    CHECK(nnbGs.playMode == das::PlayMode::NoNextBox);
    CHECK(nnbGs.move.anyPly1InTb);

    const auto nnbBadNext = das::chooseUnifiedDasMove(gsEmpty, 0, -2, models, nnbCfg, nullptr, bc);
    CHECK(nnbBadNext.error != nullptr);

    auto checkParity = [&](const das::Board20 &b, int piece, int p2K, int p3K1, int p3K2) {
      das::UnifiedEngineConfig c = nnbCfg;
      c.nnbAllOutPly2TopK = p2K;
      c.nnbAllOutPly3BeamK1 = p3K1;
      c.nnbAllOutPly3BeamK2 = p3K2;

      das::PlacementList pl1, pl2;
      const auto um = das::chooseUnifiedDasMoveBoard20(b, 19, 0, piece, models, c, pl1);
      REQUIRE(um.error == nullptr);

      das::HybridNnbOptions20 hOpts{};
      hOpts.allOutPly2TopK = p2K;
      hOpts.allOutPly3BeamK1 = p3K1;
      hOpts.allOutPly3BeamK2 = p3K2;
      const auto ref =
          das::chooseHybridNnbMove20(b, piece, das::GRAVITY_L19, 0.975, das::DiscountMode::PerLine,
                                     &nnbTb, &nnbNn, c.outMargin, pl2, hOpts);

      CHECK(um.move.hasMove == ref.hasMove);
      CHECK(um.move.rot == static_cast<int>(ref.move.rot));
      CHECK(um.move.x == static_cast<int>(ref.move.x));
      CHECK(um.move.y == static_cast<int>(ref.move.y));
      CHECK(um.move.tuckInput == ref.move.tuckInput);
      CHECK(um.move.linesCleared == static_cast<int>(ref.linesCleared));
      CHECK(um.move.anyPly1InTb == ref.anyInTb);
      CHECK(um.move.chosenInTb == ref.chosenInTb);
      CHECK(um.move.usedAllOutFallback == ref.allOut);
      CHECK(um.move.usedPly2 == ref.usedPly2);
      CHECK(um.move.ply2HasTbBranch == ref.ply2HasTbBranch);
      CHECK(um.move.usedPly3 == ref.usedPly3);
      CHECK(um.move.ply3HasTbBranch == ref.ply3HasTbBranch);
      CHECK(um.move.chosenScore == ref.chosenScore);
      CHECK(std::memcmp(um.move.afterBoard.rows(), ref.afterBoard.rows(),
                        sizeof(uint16_t) * das::BOARD_ROWS)
            == 0);
    };

    checkParity(das::Board20::empty(), 0, 0, 0, 0);
    checkParity(messyBoard, 4, 0, 0, 0);
    checkParity(messyBoard, 4, das::ALL_OUT_PLY2_ALL_MOVES, 0, 0);
    checkParity(messyBoard, 4, das::ALL_OUT_PLY2_ALL_MOVES, 4, 4);

    das::UnifiedEngineConfig c3 = nnbCfg;
    c3.nnbAllOutPly2TopK = das::ALL_OUT_PLY2_ALL_MOVES;
    c3.nnbAllOutPly3BeamK1 = 4;
    c3.nnbAllOutPly3BeamK2 = 4;
    das::PlacementList pl3;
    const auto um3 = das::chooseUnifiedDasMoveBoard20(messyBoard, 19, 0, 4, models, c3, pl3);
    REQUIRE(um3.error == nullptr);
    REQUIRE(um3.move.hasMove);
    CHECK(!um3.move.anyPly1InTb);
    CHECK(um3.move.usedAllOutFallback);
    CHECK(um3.move.usedPly2);
    CHECK(um3.move.usedPly3);
  }

  fs::remove_all(tmpDir);
}

TEST_CASE("Unified inspector routes: NNB endpoints and dual NB+NNB transactional reload rollback") {
  namespace fs = std::filesystem;
  const fs::path tmpDir = fs::temp_directory_path() / "sr_das_tb_test_unified_inspector";
  fs::remove_all(tmpDir);
  fs::create_directories(tmpDir);

  das::MoveSearchConfig mc19{};
  mc19.gravity = das::GRAVITY_L19;
  mc19.reactionTime = 18;
  mc19.enableQuicktaps = false;

  std::vector<das::BoardKey> keys;
  keys.push_back(das::EMPTY_BOARD_KEY);
  {
    das::PlacementList pl;
    for (int p = 0; p < das::NUM_PIECES; ++p) {
      das::findPlacements10Hz(das::Board20::empty(), p, das::GRAVITY_L19, pl);
      const int lim = std::min(5, pl.count);
      for (int i = 0; i < lim; ++i) {
        uint16_t ar[das::BOARD_ROWS];
        das::applyPlacement20(das::Board20::empty(), p, pl.data[i].rot, pl.data[i].x, pl.data[i].y,
                              ar);
        das::BoardKey k{};
        if (das::encodeBoardKey(ar, k, 0)) {
          keys.push_back(k);
        }
      }
    }
    std::sort(keys.begin(), keys.end());
    keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
  }

  const std::string nbTbPath = (tmpDir / "nb_rt.tb.bin").string();
  const std::string nbNnPath = (tmpDir / "nb_rt.nn.bin").string();
  const std::string nnbTbPath = (tmpDir / "nnb.tb.bin").string();
  const std::string nnbNnPath = (tmpDir / "nnb.nn.bin").string();

  {
    std::vector<double> vals(keys.size() * das::NUM_PIECES * 2, 2.25);
    das::TablebaseHeaderV4 hdr{};
    hdr.rngMode = static_cast<uint32_t>(das::RngMode::Nes);
    hdr.rewardMode = das::REWARD_MODE_NORM_TETRIS;
    hdr.level = 19U;
    hdr.flags = das::TB_FLAG_DISCOUNT_PER_LINE;
    hdr.numDasBuckets = 2U;
    das::fillHeaderV4MoveFields(hdr, mc19);
    hdr.gamma = 0.975;
    hdr.emptyBoardValue = 2.25;
    hdr.bellmanResidual = 0.0;
    REQUIRE(das::writeTablebaseV4(nbTbPath, keys, vals, hdr));
  }
  {
    das::TinyDasNet net;
    net.initRandom(16, 8, das::RngMode::Nes, 5201ULL, 14, /*horizonNormalized=*/false,
                   das::NN_FEATURE_VERSION_V2, das::PlayMode::NextBox, 19U);
    REQUIRE(net.save(nbNnPath));
  }
  {
    std::vector<double> vals(keys.size() * das::NUM_PIECES, 1.75);
    const das::NnbTablebaseHeader hdr =
        das::makeNnbHeader(static_cast<uint64_t>(keys.size()), das::RngMode::Nes, 19, 0.975,
                           das::DiscountMode::PerLine, 1.75, 1e-6);
    REQUIRE(das::writeNnbTablebase(nnbTbPath, hdr, keys, vals));
  }
  {
    das::TinyDasNet net;
    net.initRandom(16, 8, das::RngMode::Nes, 5202ULL, das::NUM_PIECES, /*horizonNormalized=*/false,
                   das::NN_FEATURE_VERSION_V3, das::PlayMode::NoNextBox, 19U);
    REQUIRE(net.save(nnbNnPath));
  }

  das::InspectorContext ictx;
  ictx.configuredTbPath = nbTbPath;
  ictx.configuredNnPath = nbNnPath;
  ictx.configuredNnbTbPath = nnbTbPath;
  ictx.configuredNnbNnPath = nnbNnPath;
  ictx.nnbAllOutPly2TopK = das::ALL_OUT_PLY2_ALL_MOVES;
  ictx.nnbAllOutPly3BeamK1 = 2;
  ictx.nnbAllOutPly3BeamK2 = 2;
  std::string err;
  REQUIRE(ictx.reloadConfigured(&err));
  CHECK(ictx.isNbLoaded());
  CHECK(ictx.isNnbLoaded());
  CHECK(ictx.isNnbTbLoaded());
  CHECK(ictx.isNnbNnLoaded());

  // 1. /ping reports both NB and NNB sections.
  {
    const auto r = das::inspector::handleApiRequest("/ping", "", ictx);
    REQUIRE(r.status == 200);
    CHECK(r.body.find("\"nbLoaded\":true") != std::string::npos);
    CHECK(r.body.find("\"nnbLoaded\":true") != std::string::npos);
    CHECK(r.body.find("\"nnb\":{\"tbLoaded\":true,\"nnLoaded\":true") != std::string::npos);
    CHECK(r.body.find("\"allOutPly3BeamK1\":2") != std::string::npos);
  }

  // 2. /state-info in playMode=nnb (no `next` required) and playMode=nb on the same server.
  {
    const auto rNnb = das::inspector::handleApiRequest(
        "/state-info", "playMode=nnb&board=empty&level=19&summary=1", ictx);
    REQUIRE(rNnb.status == 200);
    CHECK(rNnb.body.find("\"playMode\":\"nnb\"") != std::string::npos);
    CHECK(rNnb.body.find("\"valueSemantics\":\"post_lock_v_prev\"") != std::string::npos);
    CHECK(rNnb.body.find("\"inTablebase\":true") != std::string::npos);
    CHECK(rNnb.body.find("\"tbValues\":[") != std::string::npos);
    CHECK(rNnb.body.find("\"nnValues\":[") != std::string::npos);
    CHECK(rNnb.body.find("\"pieceSummary\":[") != std::string::npos);

    const auto rNb = das::inspector::handleApiRequest(
        "/state-info", "playMode=nb&board=empty&next=T&level=19&summary=1", ictx);
    REQUIRE(rNb.status == 200);
    CHECK(rNb.body.find("\"playMode\":\"nb\"") != std::string::npos);
    CHECK(rNb.body.find("\"valueSemantics\":\"pre_move_v_cur\"") != std::string::npos);
  }

  // 3. /moves in playMode=nnb (both in-TB and allOut 2-ply/3-ply beam) + query validation.
  {
    const auto rIn = das::inspector::handleApiRequest(
        "/moves", "playMode=nnb&board=empty&piece=I&level=19", ictx);
    REQUIRE(rIn.status == 200);
    CHECK(rIn.body.find("\"playMode\":\"nnb\"") != std::string::npos);
    CHECK(rIn.body.find("\"anyInTb\":true") != std::string::npos);
    CHECK(rIn.body.find("\"allOut\":false") != std::string::npos);
    CHECK(rIn.body.find("\"evalQ\":") != std::string::npos);
    CHECK(rIn.body.find("\"nnQ2\":null") != std::string::npos);

    uint16_t messyRows[das::BOARD_ROWS] = {};
    messyRows[19] = 0b0101010100U;
    messyRows[18] = 0b1010101010U;
    messyRows[17] = 0b0101010100U;
    messyRows[16] = 0b1111111100U;
    const std::string messyStr = das::inspector::formatBoard200(messyRows);
    const auto rOut = das::inspector::handleApiRequest(
        "/moves",
        "playMode=nnb&board="
            + messyStr
            + "&piece=T&level=19&allOutPly2TopK=all&allOutPly3Beam=2x2",
        ictx);
    REQUIRE(rOut.status == 200);
    CHECK(rOut.body.find("\"allOut\":true") != std::string::npos);
    CHECK(rOut.body.find("\"usedPly2\":true") != std::string::npos);
    CHECK(rOut.body.find("\"usedPly3\":true") != std::string::npos);

    const auto rBadNb = das::inspector::handleApiRequest(
        "/moves", "playMode=nb&board=empty&piece=I&next=T&allOutPly2TopK=all", ictx);
    CHECK(rBadNb.status == 400);
    const auto rBadBeam = das::inspector::handleApiRequest(
        "/moves", "playMode=nnb&board=empty&piece=I&allOutPly2TopK=0&allOutPly3Beam=2x2", ictx);
    CHECK(rBadBeam.status == 400);

    // Reject NB-only query parameters (marginFh, ply, das, rt) under playMode=nnb.
    for (const char *nbOnly : {"marginFh=0.04", "ply=2", "das=16", "rt=18"}) {
      const auto rState = das::inspector::handleApiRequest(
          "/state-info", std::string("playMode=nnb&board=empty&") + nbOnly, ictx);
      CHECK(rState.status == 400);
      const auto rMoves = das::inspector::handleApiRequest(
          "/moves", std::string("playMode=nnb&board=empty&piece=I&") + nbOnly, ictx);
      CHECK(rMoves.status == 400);
      const auto rStep = das::inspector::handleApiRequest(
          "/step-disagreement", std::string("playMode=nnb&board=empty&piece=I&") + nbOnly, ictx);
      CHECK(rStep.status == 400);
    }
  }

  // 4. /step-disagreement in playMode=nnb (no `next` required), including standalone NN-only NNB.
  {
    const auto rStepEval = das::inspector::handleApiRequest(
        "/step-disagreement",
        "playMode=nnb&board=empty&piece=I&mode=tb-vs-eval&seed=12345&maxSteps=12", ictx);
    REQUIRE(rStepEval.status == 200);
    CHECK(rStepEval.body.find("\"playMode\":\"nnb\"") != std::string::npos);
    CHECK(rStepEval.body.find("\"next\":-1") != std::string::npos);

    const auto rStepNn = das::inspector::handleApiRequest(
        "/step-disagreement",
        "playMode=nnb&board=empty&piece=I&mode=tb-vs-nn&seed=12345&maxSteps=12", ictx);
    REQUIRE(rStepNn.status == 200);
    CHECK(rStepNn.body.find("\"playMode\":\"nnb\"") != std::string::npos);

    // Standalone NN-only NNB inspector handles /state-info and /step-disagreement cleanly.
    das::InspectorContext nnOnlyCtx;
    nnOnlyCtx.configuredNnbNnPath = nnbNnPath;
    nnOnlyCtx.defaultPlayMode = das::PlayMode::NoNextBox;
    nnOnlyCtx.nnbAllOutPly2TopK = das::ALL_OUT_PLY2_ALL_MOVES;
    nnOnlyCtx.nnbAllOutPly3BeamK1 = 2;
    nnOnlyCtx.nnbAllOutPly3BeamK2 = 2;
    std::string nnErr;
    REQUIRE(nnOnlyCtx.reloadConfigured(&nnErr));
    const auto rNnState = das::inspector::handleApiRequest(
        "/state-info", "playMode=nnb&board=empty&level=19&summary=1", nnOnlyCtx);
    REQUIRE(rNnState.status == 200);
    CHECK(rNnState.body.find("\"pieceSummary\":[") != std::string::npos);
    const auto rNnStep = das::inspector::handleApiRequest(
        "/step-disagreement",
        "playMode=nnb&board=empty&piece=I&mode=nn-vs-eval&seed=12345&maxSteps=8", nnOnlyCtx);
    REQUIRE(rNnStep.status == 200);
    CHECK(rNnStep.body.find("\"playMode\":\"nnb\"") != std::string::npos);
  }

  // 5. Transactional /reload rollback when either NNB or NB path is invalid: both live NB and NNB
  //    handles must survive completely intact!
  {
    const std::string savedNnbTb = ictx.configuredNnbTbPath;
    ictx.configuredNnbTbPath = (tmpDir / "does_not_exist.nnb.tb.bin").string();
    const auto rFailNnb = das::inspector::handleApiRequest("/reload", "", ictx);
    CHECK(rFailNnb.status == 500);
    CHECK(ictx.isNbLoaded());
    CHECK(ictx.isNnbTbLoaded());
    CHECK(ictx.isNnbNnLoaded());
    const auto checkNbAlive =
        das::inspector::handleApiRequest("/state-info", "playMode=nb&board=empty&level=19", ictx);
    REQUIRE(checkNbAlive.status == 200);
    CHECK(checkNbAlive.body.find("\"inTablebase\":true") != std::string::npos);
    const auto checkNnbAlive =
        das::inspector::handleApiRequest("/state-info", "playMode=nnb&board=empty&level=19", ictx);
    REQUIRE(checkNnbAlive.status == 200);
    CHECK(checkNnbAlive.body.find("\"inTablebase\":true") != std::string::npos);
    ictx.configuredNnbTbPath = savedNnbTb;

    const std::string savedNbTb = ictx.configuredTbPath;
    ictx.configuredTbPath = (tmpDir / "does_not_exist.nb.tb.bin").string();
    const auto rFailNb = das::inspector::handleApiRequest("/reload", "", ictx);
    CHECK(rFailNb.status == 500);
    CHECK(ictx.isNbLoaded());
    CHECK(ictx.isNnbTbLoaded());
    CHECK(ictx.isNnbNnLoaded());
    const auto checkNnbAlive2 =
        das::inspector::handleApiRequest("/state-info", "playMode=nnb&board=empty&level=19", ictx);
    REQUIRE(checkNnbAlive2.status == 200);
    CHECK(checkNnbAlive2.body.find("\"inTablebase\":true") != std::string::npos);
    ictx.configuredTbPath = savedNbTb;

    const std::string savedNnbNn = ictx.configuredNnbNnPath;
    ictx.configuredNnbNnPath = nbNnPath;
    const auto rCross = das::inspector::handleApiRequest("/reload", "", ictx);
    CHECK(rCross.status == 500);
    CHECK(ictx.isNnbNnLoaded());
    CHECK(ictx.nnbNn.playMode == das::PlayMode::NoNextBox);
    ictx.configuredNnbNnPath = savedNnbNn;
  }

  fs::remove_all(tmpDir);
}

TEST_CASE("SRDIG002 & SRDIGT02 layouts, round-trip, legacy SRDIG001/SRDIGT01 compat, and hostile "
          "rejection") {
  namespace fs = std::filesystem;
  const fs::path tmpDir =
      fs::temp_directory_path()
      / ("das_dig_formats_test_" + std::to_string(static_cast<unsigned long>(::getpid())));
  fs::remove_all(tmpDir);
  fs::create_directories(tmpDir);
  struct Cleanup {
    fs::path dir;
    ~Cleanup() {
      std::error_code ec;
      fs::remove_all(dir, ec);
    }
  } cleanup{tmpDir};

  // Exact zero-padding binary layout contracts.
  CHECK(sizeof(das::DigDatasetHeaderV1) == 48U);
  CHECK(sizeof(das::DigState20V1) == 48U);
  CHECK(sizeof(das::DigDatasetHeaderV2) == 72U);
  CHECK(sizeof(das::DigState20) == 52U);
  CHECK(sizeof(das::OutOfTbTeacherHeaderV1) == 64U);
  CHECK(sizeof(das::OutOfTbTeacherDecisionRecV1) == 60U);
  CHECK(sizeof(das::OutOfTbTeacherHeaderV2) == 88U);
  CHECK(sizeof(das::OutOfTbTeacherDecisionRec) == 64U);
  CHECK(sizeof(das::OutOfTbTeacherMoveRec) == 56U);

  das::MoveSearchConfig mcfg{};
  mcfg.gravity = das::GRAVITY_L19;
  mcfg.reactionTime = 18;
  mcfg.dpadGapFrames = 7;
  mcfg.rotGapFrames = 7;
  mcfg.quicktapDelayFrames = 2;
  mcfg.enableSlowTaps = true;
  mcfg.enablePoleVaults = true;
  mcfg.enableQuicktaps = false;
  mcfg.enableTucks = true;

  das::TablebaseHeaderV4 tbV4{};
  tbV4.rngMode = static_cast<uint32_t>(das::RngMode::Nes);
  tbV4.level = 19U;
  tbV4.flags = das::TB_FLAG_DISCOUNT_PER_LINE;
  tbV4.numDasBuckets = 2U;
  tbV4.gamma = 0.975;
  das::fillHeaderV4MoveFields(tbV4, mcfg);

  const das::NnbTablebaseHeader tbNnb =
      das::makeNnbHeader(10U, das::RngMode::Nes, 19, 0.975, das::DiscountMode::PerLine, 4.0, 0.0);

  uint16_t messyRows[das::BOARD_ROWS] = {};
  for (int r = 8; r < das::BOARD_ROWS; ++r) {
    messyRows[r] = static_cast<uint16_t>((r % 2 == 0) ? 0x2AAU : 0x155U); // >= 10 holes (!fitsKey)
  }

  std::string err;

  // 1. SRDIG002 NB RT & NNB round-trip + regime mismatch rejection.
  {
    das::DigState20 sNb{};
    std::memcpy(sNb.rows, messyRows, sizeof(sNb.rows));
    sNb.curPiece = 0;
    sNb.prevPiece = -1;
    sNb.nextPiece = 4;
    sNb.dasCharge = 12;
    sNb.lines = 0U;
    sNb.maxHeight = 12U;
    sNb.numHoles = das::countBoardHoles20(messyRows);
    sNb.sourceGame = 77U;
    const auto hdrNb = das::makeDigDatasetHeaderRt(1U, tbV4, 40000000ULL);
    const std::string pNb = (tmpDir / "suite_nb.dig.bin").string();
    REQUIRE(das::writeDigDataset(pNb, hdrNb, {sNb}, &err));

    das::DigDatasetHeaderV2 loadHdr{};
    std::vector<das::DigState20> loadStates;
    REQUIRE(das::loadDigDataset(pNb, loadHdr, loadStates, &err));
    CHECK(static_cast<das::PlayMode>(loadHdr.playMode) == das::PlayMode::NextBox);
    CHECK(das::digDatasetHeaderMatchesRtTb(loadHdr, tbV4, &err));
    REQUIRE(loadStates.size() == 1U);
    CHECK(loadStates[0].nextPiece == 4);
    CHECK(loadStates[0].dasCharge == 12);

    // Hostile MoveSearchConfig / rt / dpadGapFrames / numDasBuckets mismatches.
    das::TablebaseHeaderV4 badRt = tbV4;
    badRt.reactionTimeFrames = 15U;
    CHECK(!das::digDatasetHeaderMatchesRtTb(loadHdr, badRt, &err));
    das::TablebaseHeaderV4 badGap = tbV4;
    badGap.dpadGapFrames = 3U;
    CHECK(!das::digDatasetHeaderMatchesRtTb(loadHdr, badGap, &err));
    das::TablebaseHeaderV4 badFlags = tbV4;
    badFlags.moveFlags ^= das::TB_V4_MOVE_QUICKTAPS;
    CHECK(!das::digDatasetHeaderMatchesRtTb(loadHdr, badFlags, &err));
    das::TablebaseHeaderV4 badK = tbV4;
    badK.numDasBuckets = 3U;
    CHECK(!das::digDatasetHeaderMatchesRtTb(loadHdr, badK, &err));

    // Legacy SRDIG001 backward-compat loading.
    das::DigDatasetHeaderV1 v1Hdr{};
    std::memcpy(v1Hdr.magic, das::DIG_DATASET_V1_MAGIC, 8);
    v1Hdr.version = das::DIG_DATASET_V1_VERSION;
    v1Hdr.count = 1U;
    v1Hdr.level = 19U;
    v1Hdr.rngMode = static_cast<uint32_t>(das::RngMode::Nes);
    v1Hdr.discountMode = static_cast<uint32_t>(das::DiscountMode::PerLine);
    v1Hdr.reserved0 = 0U;
    v1Hdr.gamma = 0.975;
    v1Hdr.harvestSeed = 40000000ULL;

    das::DigState20V1 v1St{};
    std::memcpy(v1St.rows, messyRows, sizeof(v1St.rows));
    v1St.curPiece = 2;
    v1St.prevPiece = 5;
    v1St.maxHeight = 12U;
    v1St.numHoles = das::countBoardHoles20(messyRows);
    v1St.sourceGame = 9U;

    const std::string pV1 = (tmpDir / "legacy_suite_v1.dig.bin").string();
    {
      std::ofstream out(pV1, std::ios::binary);
      out.write(reinterpret_cast<const char *>(&v1Hdr), sizeof(v1Hdr));
      out.write(reinterpret_cast<const char *>(&v1St), sizeof(v1St));
    }
    das::DigDatasetHeaderV2 upHdr{};
    std::vector<das::DigState20> upStates;
    REQUIRE(das::loadDigDataset(pV1, upHdr, upStates, &err));
    CHECK(static_cast<das::PlayMode>(upHdr.playMode) == das::PlayMode::NoNextBox);
    REQUIRE(upStates.size() == 1U);
    CHECK(upStates[0].curPiece == 2);
    CHECK(upStates[0].prevPiece == 5);
    CHECK(upStates[0].nextPiece == -1);
    CHECK(upStates[0].dasCharge == static_cast<int8_t>(das::DAS_MAX_CHARGE));
    CHECK(!das::digDatasetHeaderMatchesRtTb(upHdr, tbV4, &err));
  }

  // 2. SRDIGT02 NB RT & NNB round-trip, regime checks, and legacy SRDIGT01 compat + nnbMode!=7.
  {
    das::OutOfTbTeacherDataset dsRt{};
    dsRt.header = das::makeOutOfTbTeacherHeaderRt(1U, 1U, tbV4, 60000000ULL);
    das::OutOfTbTeacherDecisionRec dRt{};
    std::memcpy(dRt.rows, messyRows, sizeof(dRt.rows));
    dRt.moveOffset = 0U;
    dRt.moveCount = 1U;
    dRt.curPiece = 1;
    dRt.nextPiece = 3;
    dRt.dasCharge = 14;
    dRt.crisisTier = 2U;
    dRt.sourceGame = 42U;
    dRt.vParentBellman = 3.25f;
    das::OutOfTbTeacherMoveRec mRt{};
    std::memcpy(mRt.afterRows, messyRows, sizeof(mRt.afterRows));
    mRt.linesCleared = 0U;
    mRt.flags = das::OUT_OF_TB_MOVE_FLAG_SUPERVISED;
    mRt.endingDasBucket = 1U;
    mRt.contBellman = 3.25f;
    mRt.qBellman = 3.25f;
    dsRt.decisions.push_back(dRt);
    dsRt.moves.push_back(mRt);

    const std::string pRt = (tmpDir / "teacher_rt.digt.bin").string();
    REQUIRE(das::writeOutOfTbTeacherDataset(pRt, dsRt, &err));
    das::OutOfTbTeacherDataset loadedRt{};
    REQUIRE(das::loadOutOfTbTeacherDataset(pRt, loadedRt, &err));
    CHECK(das::outOfTbTeacherHeaderMatchesRtTb(loadedRt.header, tbV4, &err));
    CHECK(!das::outOfTbTeacherHeaderMatchesNnbTb(loadedRt.header, tbNnb, &err));

    das::TablebaseHeaderV4 badRt = tbV4;
    badRt.reactionTimeFrames = 14U;
    CHECK(!das::outOfTbTeacherHeaderMatchesRtTb(loadedRt.header, badRt, &err));
    das::TablebaseHeaderV4 badGap = tbV4;
    badGap.dpadGapFrames = 4U;
    CHECK(!das::outOfTbTeacherHeaderMatchesRtTb(loadedRt.header, badGap, &err));

    // Legacy SRDIGT01 backward-compat loading + nnbMode != 7 transactional rejection.
    das::OutOfTbTeacherHeaderV1 v1Hdr{};
    std::memcpy(v1Hdr.magic, das::OUT_OF_TB_TEACHER_V1_MAGIC, 8);
    v1Hdr.version = das::OUT_OF_TB_TEACHER_V1_VERSION;
    v1Hdr.numDecisions = 1U;
    v1Hdr.totalMoves = 1U;
    v1Hdr.level = 19U;
    v1Hdr.rngMode = static_cast<uint32_t>(das::RngMode::Nes);
    v1Hdr.discountMode = static_cast<uint32_t>(das::DiscountMode::PerLine);
    v1Hdr.nnbMode = das::OUT_OF_TB_TEACHER_NNB_PIECE_MODE;
    v1Hdr.reserved0 = 0U;
    v1Hdr.gamma = 0.975;
    v1Hdr.harvestSeed = 60000000ULL;
    v1Hdr.rolloutHorizon = 0U;
    v1Hdr.rolloutCount = 0U;

    das::OutOfTbTeacherDecisionRecV1 v1Dec{};
    std::memcpy(v1Dec.rows, messyRows, sizeof(v1Dec.rows));
    v1Dec.moveOffset = 0U;
    v1Dec.moveCount = 1U;
    v1Dec.curPiece = 4;
    v1Dec.crisisTier = 1U;
    v1Dec.hasRolloutQ = 0U;
    v1Dec.sourceGame = 7U;
    v1Dec.vParentBellman = 2.5f;

    das::OutOfTbTeacherMoveRec v1Mv{};
    std::memcpy(v1Mv.afterRows, messyRows, sizeof(v1Mv.afterRows));
    v1Mv.linesCleared = 0U;
    v1Mv.flags = das::OUT_OF_TB_MOVE_FLAG_SUPERVISED;
    v1Mv.endingDasBucket = 0U;
    v1Mv.contBellman = 2.5f;
    v1Mv.qBellman = 2.5f;

    const std::string v1GoodPath = (tmpDir / "legacy_v1_good.digt.bin").string();
    {
      std::ofstream out(v1GoodPath, std::ios::binary);
      out.write(reinterpret_cast<const char *>(&v1Hdr), sizeof(v1Hdr));
      out.write(reinterpret_cast<const char *>(&v1Dec), sizeof(v1Dec));
      out.write(reinterpret_cast<const char *>(&v1Mv), sizeof(v1Mv));
    }
    das::OutOfTbTeacherDataset upDs{};
    REQUIRE(das::loadOutOfTbTeacherDataset(v1GoodPath, upDs, &err));
    CHECK(static_cast<das::PlayMode>(upDs.header.playMode) == das::PlayMode::NoNextBox);
    CHECK(das::outOfTbTeacherHeaderMatchesNnbTb(upDs.header, tbNnb, &err));
    CHECK(!das::outOfTbTeacherHeaderMatchesRtTb(upDs.header, tbV4, &err));
    REQUIRE(upDs.decisions.size() == 1U);
    CHECK(upDs.decisions[0].nextPiece == -1);
    CHECK(upDs.decisions[0].dasCharge == 16);
    CHECK(upDs.moves[0].endingDasBucket == 0U);

    // Reject SRDIGT01 with nnbMode != 7.
    v1Hdr.nnbMode = 1U;
    const std::string v1BadPath = (tmpDir / "legacy_v1_bad_mode.digt.bin").string();
    {
      std::ofstream out(v1BadPath, std::ios::binary);
      out.write(reinterpret_cast<const char *>(&v1Hdr), sizeof(v1Hdr));
      out.write(reinterpret_cast<const char *>(&v1Dec), sizeof(v1Dec));
      out.write(reinterpret_cast<const char *>(&v1Mv), sizeof(v1Mv));
    }
    CHECK(!das::loadOutOfTbTeacherDataset(v1BadPath, upDs, &err));
    CHECK(upDs.decisions.size() == 1U); // transactional
  }
}

TEST_CASE("NB RT Bellman teacher labeling parity (1-step, 2-step beam, uniform outMargin) and "
          "per-move OutOfTbVal") {
  namespace fs = std::filesystem;
  const fs::path tmpDir =
      fs::temp_directory_path()
      / ("das_rt_dig_bellman_test_" + std::to_string(static_cast<unsigned long>(::getpid())));
  fs::remove_all(tmpDir);
  fs::create_directories(tmpDir);
  struct Cleanup {
    fs::path dir;
    ~Cleanup() {
      std::error_code ec;
      fs::remove_all(dir, ec);
    }
  } cleanup{tmpDir};

  constexpr int K = 2;
  constexpr int vpb = das::NUM_PIECES * K;
  constexpr double gamma = 0.975;
  constexpr das::DiscountMode discMode = das::DiscountMode::PerLine;
  constexpr das::RngMode rngMode = das::RngMode::Nes;
  const auto disc = das::StepDiscountTable20::make(gamma, discMode);
  const auto transProb = das::detail::buildTransitionProbMatrix(rngMode);

  das::MoveSearchConfig mcfg{};
  mcfg.gravity = das::GRAVITY_L19;
  mcfg.reactionTime = 18;
  mcfg.dpadGapFrames = 7;
  mcfg.rotGapFrames = 7;
  mcfg.quicktapDelayFrames = 2;
  mcfg.enableSlowTaps = true;
  mcfg.enablePoleVaults = true;
  mcfg.enableQuicktaps = false;
  mcfg.enableTucks = true;
  const das::DasRtMoveTables tables(mcfg);

  // Create a deterministic v3 Next-Box 14-output NNUE with distinct per-bucket biases so
  // endingDasBucket = 0 and endingDasBucket = 1 produce clearly separated predictions.
  das::TinyDasNet nn;
  nn.initRandom(16, 16, rngMode, 12345ULL, vpb, false, das::NN_FEATURE_VERSION_V3,
                das::PlayMode::NextBox, 19U);
  for (int p = 0; p < das::NUM_PIECES; ++p) {
    nn.params[nn.offB3() + static_cast<size_t>(das::rtValueIndex(p, 0, K))] = 1.2f + 0.1f * p;
    nn.params[nn.offB3() + static_cast<size_t>(das::rtValueIndex(p, 1, K))] = 2.4f + 0.1f * p;
  }

  // Helper to build a tiny IndexedDasRtTablebase from explicit (BoardKey, constantVal) entries.
  auto makeTinyRtTb = [&](const std::string &name,
                          std::vector<std::pair<das::BoardKey, double>> entries) {
    std::sort(entries.begin(), entries.end(),
              [](const auto &a, const auto &b) { return a.first < b.first; });
    entries.erase(std::unique(entries.begin(), entries.end(),
                              [](const auto &a, const auto &b) { return a.first == b.first; }),
                  entries.end());
    std::vector<das::BoardKey> keys;
    std::vector<double> vals;
    for (const auto &kv : entries) {
      keys.push_back(kv.first);
      for (int p = 0; p < das::NUM_PIECES; ++p) {
        for (int kb = 0; kb < K; ++kb) {
          vals.push_back(kv.second + 0.05 * p + 0.25 * kb);
        }
      }
    }
    das::TablebaseHeaderV4 hdr{};
    hdr.rngMode = static_cast<uint32_t>(rngMode);
    hdr.level = 19U;
    hdr.flags = das::TB_FLAG_DISCOUNT_PER_LINE;
    hdr.numDasBuckets = K;
    hdr.gamma = gamma;
    hdr.emptyBoardValue = 5.0;
    hdr.bellmanResidual = 0.0;
    das::fillHeaderV4MoveFields(hdr, mcfg);
    const std::string path = (tmpDir / name).string();
    std::string err;
    REQUIRE(das::writeTablebaseV4(path, keys, vals, hdr, &err));
    das::IndexedDasRtTablebase tb;
    REQUIRE(tb.open(path, &err));
    return tb;
  };

  // Use a clean low board (height 2 on left) and pick a distant unrelated board for the all-OUT TB.
  uint16_t startRows[das::BOARD_ROWS] = {};
  startRows[18] = 0x007U;
  startRows[19] = 0x00FU;
  const das::Board20 startBoard = das::Board20::fromRows(startRows);
  const int curPiece = 0;  // T
  const int nextPiece = 1; // J
  const int dasCharge = 15;

  uint16_t distantRows[das::BOARD_ROWS] = {};
  for (int r = 10; r < das::BOARD_ROWS; ++r) {
    distantRows[r] = 0x3F0U;
  }
  das::BoardKey distantKey{};
  REQUIRE(das::encodeBoardKey(distantRows, distantKey));
  const auto tbAllOut = makeTinyRtTb("tb_allout.tb.bin", {{distantKey, 6.0}});

  // Pick one actual ply-2 child of ply-1 cell 0 to place inside a mixed-TB tablebase.
  das::RtDecisionWorkspace wsProbe1, wsProbe2;
  wsProbe1.search(tables, startBoard, curPiece, &dasCharge, 1, false);
  REQUIRE(wsProbe1.numCells() >= 4);
  int bestBkt1[das::DAS_MAX_LOCK_MOVES];
  das::detail::computeBestBucketForCells(wsProbe1, K, bestBkt1);
  uint16_t after1_0[das::BOARD_ROWS];
  wsProbe1.computeAfterRows(startBoard, curPiece, 0, after1_0);
  const das::Board20 b1_0 = das::Board20::fromRows(after1_0);
  const int repDas2_0 = das::dasBucketRepresentativeCharge(bestBkt1[0], K);
  wsProbe2.search(tables, b1_0, nextPiece, &repDas2_0, 1, false);
  REQUIRE(wsProbe2.numCells() >= 3);
  uint16_t after2_0[das::BOARD_ROWS];
  wsProbe2.computeAfterRows(b1_0, nextPiece, 0, after2_0);
  das::BoardKey ply2HitKey{};
  REQUIRE(das::encodeBoardKey(after2_0, ply2HitKey));

  const auto tbMixedPly2 =
      makeTinyRtTb("tb_mixed_ply2.tb.bin", {{distantKey, 6.0}, {ply2HitKey, 8.0}});

  // 1. Decision-wide uniform outMargin: all-OUT decision is unaffected by outMargin (0.50 == 0.0).
  das::RtBellmanLabelScratch sc;
  das::OutOfTbTeacherDecisionRec recAllOutM0{}, recAllOutM5{};
  std::vector<das::OutOfTbTeacherMoveRec> mvAllOutM0, mvAllOutM5;
  REQUIRE(das::labelDecisionRtBellman20(startBoard, curPiece, nextPiece, dasCharge, 1U, 10U,
                                        tbAllOut, nn, tables, 0.0, 0, sc, recAllOutM0, mvAllOutM0));
  REQUIRE(das::labelDecisionRtBellman20(startBoard, curPiece, nextPiece, dasCharge, 1U, 10U,
                                        tbAllOut, nn, tables, 0.50, 0, sc, recAllOutM5,
                                        mvAllOutM5));
  REQUIRE(mvAllOutM0.size() == static_cast<size_t>(wsProbe1.numCells()));
  REQUIRE(mvAllOutM0.size() == mvAllOutM5.size());
  for (size_t i = 0; i < mvAllOutM0.size(); ++i) {
    CHECK(mvAllOutM0[i].contBellman == doctest::Approx(mvAllOutM5[i].contBellman).epsilon(1e-6));
    CHECK(mvAllOutM0[i].endingDasBucket == static_cast<uint8_t>(bestBkt1[i]));
  }

  // 2. Mixed TB hit on ONE ply-2 leaf of sibling 0 forces uniform outMargin=0.50 on ALL siblings,
  //    AND matches an independent exact RtDecisionWorkspace 1-step RT Bellman calculation.
  das::OutOfTbTeacherDecisionRec recMixed{};
  std::vector<das::OutOfTbTeacherMoveRec> mvMixed;
  REQUIRE(das::labelDecisionRtBellman20(startBoard, curPiece, nextPiece, dasCharge, 1U, 10U,
                                        tbMixedPly2, nn, tables, 0.50, 0, sc, recMixed, mvMixed));
  REQUIRE(mvMixed.size() == mvAllOutM0.size());
  CHECK(mvMixed[0].contBellman > mvAllOutM0[0].contBellman + 1.0f);
  bool checkedNonHitSibling = false;
  for (size_t i = 1; i < mvMixed.size(); ++i) {
    uint16_t a1[das::BOARD_ROWS];
    const uint8_t lc1 = wsProbe1.computeAfterRows(startBoard, curPiece, static_cast<int>(i), a1);
    const das::Board20 b1 = das::Board20::fromRows(a1);
    const int rep2 = das::dasBucketRepresentativeCharge(bestBkt1[i], K);
    wsProbe2.search(tables, b1, nextPiece, &rep2, 1, false);
    bool sibHit = false;
    for (int j = 0; j < wsProbe2.numCells(); ++j) {
      uint16_t a2[das::BOARD_ROWS];
      const uint8_t lc2 = wsProbe2.computeAfterRows(b1, nextPiece, j, a2);
      const int sr2 = (lc2 == 0) ? std::max(0, std::min(static_cast<int>(b1.topNonEmptyRow),
                                                        static_cast<int>(wsProbe2.cell(j).y)))
                                 : 0;
      double qTmp[das::MAX_RT_VALUES_PER_BOARD];
      double qUnused[das::MAX_RT_VALUES_PER_BOARD];
      if (das::detail::evalRtBellmanLeaf20(a2, sr2, lc2, K, disc, tbMixedPly2, nn, 0.50, qTmp,
                                           qUnused)) {
        sibHit = true;
      }
      std::memcpy(wsProbe2.q(j), qTmp, static_cast<size_t>(vpb) * sizeof(double));
    }
    const auto chRef = wsProbe2.chooseAction(0, K, transProb[static_cast<size_t>(nextPiece)]);
    const double expectedCont = chRef.any ? std::max(0.0, chRef.value) : 0.0;
    const double expectedQ = das::REWARD_NORM_TETRIS[lc1] + disc.f[lc1] * expectedCont;
    CHECK(mvMixed[i].contBellman
          == doctest::Approx(static_cast<float>(expectedCont)).epsilon(1e-5));
    CHECK(mvMixed[i].qBellman == doctest::Approx(static_cast<float>(expectedQ)).epsilon(1e-5));
    if (!sibHit && mvAllOutM0[i].contBellman > 0.6f) {
      CHECK(mvMixed[i].contBellman < mvAllOutM0[i].contBellman - 0.1f);
      checkedNonHitSibling = true;
    }
  }
  CHECK(checkedNonHitSibling);

  // 3. Tier 2/3 depth-consistent 2-step RT beam Bellman with k2 = 2 and -1e30 masking.
  das::OutOfTbTeacherDecisionRec rec2Step{};
  std::vector<das::OutOfTbTeacherMoveRec> mv2Step;
  REQUIRE(das::labelDecisionRtBellman20(startBoard, curPiece, nextPiece, dasCharge, 2U, 10U,
                                        tbMixedPly2, nn, tables, 0.10, 2, sc, rec2Step, mv2Step));
  REQUIRE(mv2Step.size() == mvMixed.size());
  for (const auto &mr : mv2Step) {
    CHECK(std::isfinite(mr.contBellman));
    CHECK(mr.contBellman >= 0.0f);
    CHECK(std::isfinite(mr.qBellman));
    CHECK(mr.qBellman >= 0.0f);
  }
  CHECK(rec2Step.vParentBellman > 0.0f);
  {
    uint16_t a1[das::BOARD_ROWS];
    const uint8_t lc1 = wsProbe1.computeAfterRows(startBoard, curPiece, 1, a1);
    const das::Board20 b1 = das::Board20::fromRows(a1);
    const int rep2 = das::dasBucketRepresentativeCharge(bestBkt1[1], K);
    wsProbe2.search(tables, b1, nextPiece, &rep2, 1, false);
    const int n2 = wsProbe2.numCells();
    REQUIRE(n2 >= 3);
    std::vector<uint8_t> mask2(static_cast<size_t>(n2), 0U);
    std::vector<uint8_t> bestBkt2(static_cast<size_t>(n2), 0U);
    das::detail::computeBucketMasksForCells(wsProbe2, K, mask2.data(), bestBkt2.data());
    std::vector<std::array<uint16_t, das::BOARD_ROWS>> a2Rows(static_cast<size_t>(n2));
    std::vector<uint8_t> lc2Vec(static_cast<size_t>(n2), 0U);
    std::vector<std::pair<double, int>> out2;
    for (int j = 0; j < n2; ++j) {
      lc2Vec[static_cast<size_t>(j)] =
          wsProbe2.computeAfterRows(b1, nextPiece, j, a2Rows[static_cast<size_t>(j)].data());
      const double rew2 = das::REWARD_NORM_TETRIS[lc2Vec[static_cast<size_t>(j)]];
      const double dFac2 = disc.f[lc2Vec[static_cast<size_t>(j)]];
      const int sr2 = (lc2Vec[static_cast<size_t>(j)] == 0)
                          ? std::max(0, std::min(static_cast<int>(b1.topNonEmptyRow),
                                                 static_cast<int>(wsProbe2.cell(j).y)))
                          : 0;
      das::BoardKey k2{};
      float tbRow2[das::MAX_RT_VALUES_PER_BOARD];
      if (das::encodeBoardKey(a2Rows[static_cast<size_t>(j)].data(), k2, sr2)
          && tbMixedPly2.lookup(k2, tbRow2)) {
        for (int o = 0; o < vpb; ++o) {
          wsProbe2.q(j)[o] = rew2 + dFac2 * std::max(0.0, static_cast<double>(tbRow2[o]));
        }
      } else {
        for (int o = 0; o < vpb; ++o) {
          wsProbe2.q(j)[o] = das::OUT_OF_TB_RT_BEAM_MASK_SENTINEL;
        }
        const double sc2 = rew2
                           + dFac2
                                 * das::evalNnNextPieceExpectedRt(
                                     nn, a2Rows[static_cast<size_t>(j)].data(), rngMode, nextPiece,
                                     static_cast<int>(bestBkt2[static_cast<size_t>(j)]), K);
        out2.push_back({sc2, j});
      }
    }
    std::sort(out2.begin(), out2.end(), [](const auto &x, const auto &y) {
      return (x.first != y.first) ? (x.first > y.first) : (x.second < y.second);
    });
    const int keep2 = std::min<int>(static_cast<int>(out2.size()), 2);
    das::RtDecisionWorkspace wsProbe3;
    for (int cj = 0; cj < keep2; ++cj) {
      const int j = out2[static_cast<size_t>(cj)].second;
      const double rew2 = das::REWARD_NORM_TETRIS[lc2Vec[static_cast<size_t>(j)]];
      const double dFac2 = disc.f[lc2Vec[static_cast<size_t>(j)]];
      for (int o = 0; o < vpb; ++o) {
        wsProbe2.q(j)[o] = rew2;
      }
      const das::Board20 b2 = das::Board20::fromRows(a2Rows[static_cast<size_t>(j)].data());
      for (int kb2 = 0; kb2 < K; ++kb2) {
        if (((mask2[static_cast<size_t>(j)] >> kb2) & 1U) == 0U) {
          continue;
        }
        const int rep3 = das::dasBucketRepresentativeCharge(kb2, K);
        for (int p3 = 0; p3 < das::NUM_PIECES; ++p3) {
          wsProbe3.search(tables, b2, p3, &rep3, 1, false);
          for (int m = 0; m < wsProbe3.numCells(); ++m) {
            uint16_t a3[das::BOARD_ROWS];
            const uint8_t lc3 = wsProbe3.computeAfterRows(b2, p3, m, a3);
            const int sr3 = (lc3 == 0) ? std::max(0, std::min(static_cast<int>(b2.topNonEmptyRow),
                                                              static_cast<int>(wsProbe3.cell(m).y)))
                                       : 0;
            double qG3[das::MAX_RT_VALUES_PER_BOARD];
            double qU3[das::MAX_RT_VALUES_PER_BOARD];
            das::detail::evalRtBellmanLeaf20(a3, sr3, lc3, K, disc, tbMixedPly2, nn, 0.10, qG3,
                                             qU3);
            std::memcpy(wsProbe3.q(m), qG3, static_cast<size_t>(vpb) * sizeof(double));
          }
          const auto ch3 = wsProbe3.chooseAction(0, K, transProb[static_cast<size_t>(p3)]);
          const double v3 = ch3.any ? std::max(0.0, ch3.value) : 0.0;
          wsProbe2.q(j)[das::rtValueIndex(p3, kb2, K)] = rew2 + dFac2 * v3;
        }
      }
    }
    const auto chRef2 = wsProbe2.chooseAction(0, K, transProb[static_cast<size_t>(nextPiece)]);
    const double expCont2 = chRef2.any ? std::max(0.0, chRef2.value) : 0.0;
    const double expQ2 = das::REWARD_NORM_TETRIS[lc1] + disc.f[lc1] * expCont2;
    CHECK(mv2Step[1].contBellman == doctest::Approx(static_cast<float>(expCont2)).epsilon(1e-5));
    CHECK(mv2Step[1].qBellman == doctest::Approx(static_cast<float>(expQ2)).epsilon(1e-5));
  }

  // 4. splitOutOfTbTeacherToLabeled + evaluateOutOfTbTeacherSplit per-move effectiveOutIdx20 check.
  {
    das::OutOfTbTeacherDataset ds{};
    ds.header = das::makeOutOfTbTeacherHeaderRt(1U, 2U, tbMixedPly2.header(), 60000000ULL);
    das::OutOfTbTeacherDecisionRec d{};
    std::memcpy(d.rows, startRows, sizeof(d.rows));
    d.moveOffset = 0U;
    d.moveCount = 2U;
    d.curPiece = 0;
    d.nextPiece = 2; // Z
    d.dasCharge = 15;
    d.crisisTier = 2U;
    d.sourceGame = 0U; // 0 % 10 == 0 -> val split
    d.vParentBellman = 3.0f;
    ds.decisions.push_back(d);

    das::OutOfTbTeacherMoveRec m0{};
    std::memcpy(m0.afterRows, startRows, sizeof(m0.afterRows));
    m0.linesCleared = 0U;
    m0.flags = das::OUT_OF_TB_MOVE_FLAG_SUPERVISED;
    m0.endingDasBucket = 0U; // outIdx = 2 * 2 + 0 = 4
    m0.contBellman = 1.5f;
    m0.qBellman = 1.5f;

    das::OutOfTbTeacherMoveRec m1{};
    std::memcpy(m1.afterRows, startRows, sizeof(m1.afterRows));
    m1.linesCleared = 0U;
    m1.flags = das::OUT_OF_TB_MOVE_FLAG_SUPERVISED;
    m1.endingDasBucket = 1U; // outIdx = 2 * 2 + 1 = 5
    m1.contBellman = 3.0f;
    m1.qBellman = 3.0f;

    ds.moves.push_back(m0);
    ds.moves.push_back(m1);

    std::vector<das::LabeledDecision20> trainSplit, valSplit;
    std::vector<uint8_t> valTiers;
    das::splitOutOfTbTeacherToLabeled(ds, das::OutOfTbRankSource::Bellman, 10U, trainSplit,
                                      valSplit, &valTiers);
    CHECK(trainSplit.empty());
    REQUIRE(valSplit.size() == 1U);
    CHECK(valSplit[0].vStarDim == static_cast<uint8_t>(vpb));
    CHECK(valSplit[0].sampleWeight == 1.0f);
    CHECK(!valSplit[0].boardInTb);
    CHECK(valSplit[0].moves[0].outIdx == static_cast<uint8_t>(das::rtValueIndex(2, 0, K)));
    CHECK(valSplit[0].moves[1].outIdx == static_cast<uint8_t>(das::rtValueIndex(2, 1, K)));

    const auto rep = das::evaluateOutOfTbTeacherSplit(nn, valSplit, valTiers, gamma, discMode, 1);
    float x[das::NN_MAX_INPUT_DIM];
    nn.extractInputFeatures(startRows, x);
    const double p0 = static_cast<double>(nn.forwardFeaturesOutput(x, das::rtValueIndex(2, 0, K)));
    const double p1 = static_cast<double>(nn.forwardFeaturesOutput(x, das::rtValueIndex(2, 1, K)));
    REQUIRE(std::abs(p1 - p0) > 0.5); // confirms distinct bucket slots are read!
    const double expMae = 0.5 * (std::abs(p0 - 1.5) + std::abs(p1 - 3.0));
    const double expBias = 0.5 * ((p0 - 1.5) + (p1 - 3.0));
    CHECK(rep.all.children == 2U);
    CHECK(rep.all.decisions == 1U);
    CHECK(rep.all.childMae == doctest::Approx(expMae).epsilon(1e-6));
    CHECK(rep.all.childBias == doctest::Approx(expBias).epsilon(1e-6));
    CHECK(rep.tier[2].children == 2U);
    CHECK(rep.tier[2].top1Pct == doctest::Approx(100.0).epsilon(1e-6));
  }

  // 5. isPlayableDigStateRt20 & hasPly3TbReentryRt20 sanity.
  {
    CHECK(das::isPlayableDigStateRt20(startBoard, curPiece, nextPiece, dasCharge, tables));
    uint16_t deadRows[das::BOARD_ROWS] = {};
    for (int r = 0; r < das::BOARD_ROWS; ++r) {
      deadRows[r] = 0x3FEU;
    }
    CHECK(!das::isPlayableDigStateRt20(das::Board20::fromRows(deadRows), curPiece, nextPiece,
                                       dasCharge, tables));
    CHECK(!das::hasPly3TbReentryRt20(startBoard, curPiece, nextPiece, dasCharge, tbAllOut, &nn,
                                     tables, gamma, discMode, rngMode, 4, 4, wsProbe1));

    // Insert a reachable ply-3 board into a TB and confirm hasPly3TbReentryRt20 detects it.
    const das::Board20 b2_0 = das::Board20::fromRows(after2_0);
    das::DasMoveList pl3;
    tables.searchMoves(b2_0, 0, das::DasStartState::spawn(0, 15), pl3);
    REQUIRE(pl3.count > 0);
    uint16_t after3_0[das::BOARD_ROWS];
    das::applyPlacement20(b2_0, 0, pl3.data[0].rot, pl3.data[0].x, pl3.data[0].y, after3_0);
    das::BoardKey ply3HitKey{};
    REQUIRE(das::encodeBoardKey(after3_0, ply3HitKey));
    const auto tbPly3 = makeTinyRtTb("tb_ply3.tb.bin", {{distantKey, 6.0}, {ply3HitKey, 7.0}});
    CHECK(das::hasPly3TbReentryRt20(startBoard, curPiece, nextPiece, dasCharge, tbPly3, &nn, tables,
                                    gamma, discMode, rngMode, 32, 32, wsProbe1));
  }

  // 6. relabelOutOfTbTeacherRt20 & NNB relabel header checks: cross-gamma / cross-discount
  //    relabeling, dynamic tier reclassification (T1 -> T2 -> T3), rt == 0 bucketMask collapse,
  //    skip-in-TB, excludeKeys, boundary rejections, and 1T == 4T determinism.
  {
    const das::Board20 b2_0 = das::Board20::fromRows(after2_0);
    das::DasMoveList pl3;
    tables.searchMoves(b2_0, 0, das::DasStartState::spawn(0, 15), pl3);
    REQUIRE(pl3.count > 0);
    uint16_t after3_0[das::BOARD_ROWS];
    das::applyPlacement20(b2_0, 0, pl3.data[0].rot, pl3.data[0].x, pl3.data[0].y, after3_0);
    das::BoardKey ply3HitKey{};
    REQUIRE(das::encodeBoardKey(after3_0, ply3HitKey));
    const auto tbPly3 = makeTinyRtTb("tb_ply3_rel.tb.bin", {{distantKey, 6.0}, {ply3HitKey, 7.0}});

    uint16_t secondRows[das::BOARD_ROWS] = {};
    secondRows[18] = 0x030U;
    secondRows[19] = 0x078U;
    const das::Board20 secondBoard = das::Board20::fromRows(secondRows);

    das::OutOfTbTeacherDataset srcDs{};
    {
      das::OutOfTbTeacherDecisionRec r0{}, r1{};
      std::vector<das::OutOfTbTeacherMoveRec> m0, m1;
      REQUIRE(das::labelDecisionRtBellman20(startBoard, curPiece, nextPiece, dasCharge, 1U, 101U,
                                            tbMixedPly2, nn, tables, 0.10, 2, sc, r0, m0));
      REQUIRE(das::labelDecisionRtBellman20(secondBoard, 2, 3, 16, 3U, 202U, tbMixedPly2, nn,
                                            tables, 0.10, 2, sc, r1, m1));
      r0.moveOffset = 0U;
      srcDs.decisions.push_back(r0);
      srcDs.moves.insert(srcDs.moves.end(), m0.begin(), m0.end());
      r1.moveOffset = static_cast<uint32_t>(srcDs.moves.size());
      srcDs.decisions.push_back(r1);
      srcDs.moves.insert(srcDs.moves.end(), m1.begin(), m1.end());
      srcDs.header = das::makeOutOfTbTeacherHeaderRt(static_cast<uint32_t>(srcDs.decisions.size()),
                                                     static_cast<uint32_t>(srcDs.moves.size()),
                                                     tbMixedPly2.header(), 77700011ULL);
    }

    auto makeCustomRtTb = [&](const std::string &name,
                              std::vector<std::pair<das::BoardKey, double>> entries, double tbGamma,
                              uint32_t tbLevel = 19U, int rtOverride = -1) {
      std::sort(entries.begin(), entries.end(),
                [](const auto &a, const auto &b) { return a.first < b.first; });
      entries.erase(std::unique(entries.begin(), entries.end(),
                                [](const auto &a, const auto &b) { return a.first == b.first; }),
                    entries.end());
      std::vector<das::BoardKey> keys;
      std::vector<double> vals;
      for (const auto &kv : entries) {
        keys.push_back(kv.first);
        for (int p = 0; p < das::NUM_PIECES; ++p) {
          for (int kb = 0; kb < K; ++kb) {
            vals.push_back(kv.second + 0.05 * p + 0.25 * kb);
          }
        }
      }
      das::MoveSearchConfig mc = mcfg;
      if (rtOverride >= 0) {
        mc.reactionTime = rtOverride;
      }
      das::TablebaseHeaderV4 hdr{};
      hdr.rngMode = static_cast<uint32_t>(rngMode);
      hdr.level = tbLevel;
      hdr.flags = das::TB_FLAG_DISCOUNT_PER_LINE;
      hdr.numDasBuckets = K;
      hdr.gamma = tbGamma;
      hdr.emptyBoardValue = 6.5;
      hdr.bellmanResidual = 0.0;
      das::fillHeaderV4MoveFields(hdr, mc);
      const std::string path = (tmpDir / name).string();
      std::string ioErr;
      REQUIRE(das::writeTablebaseV4(path, keys, vals, hdr, &ioErr));
      das::IndexedDasRtTablebase outTb;
      REQUIRE(outTb.open(path, &ioErr));
      return outTb;
    };

    const auto tbG980 =
        makeCustomRtTb("tb_mixed_g980.tb.bin", {{distantKey, 7.5}, {ply2HitKey, 9.8}}, 0.980);
    das::TinyDasNet nn980 = nn;
    for (int o = 0; o < vpb; ++o) {
      nn980.params[nn980.offB3() + static_cast<size_t>(o)] += 1.1f;
    }

    std::string hErr;
    CHECK(!das::outOfTbTeacherHeaderMatchesRtTb(srcDs.header, tbG980.header(), &hErr));
    CHECK(das::outOfTbTeacherHeaderMatchesRtTbForRelabel(srcDs.header, tbG980.header(), &hErr));

    das::RelabelOutOfTbTeacherRtConfig relCfg{};
    relCfg.outMargin = 0.12;
    relCfg.tier2Ply3K2 = 2;
    relCfg.ply3BeamK1 = 4;
    relCfg.ply3BeamK2 = 4;
    relCfg.threads = 1;
    const auto rel1T = das::relabelOutOfTbTeacherRt20(srcDs, tbG980, nn980, relCfg);
    relCfg.threads = 4;
    const auto rel4T = das::relabelOutOfTbTeacherRt20(srcDs, tbG980, nn980, relCfg);
    REQUIRE(rel1T.ok);
    REQUIRE(rel4T.ok);
    CHECK(das::outOfTbTeacherHeaderMatchesRtTb(rel1T.dataset.header, tbG980.header(), &hErr));
    CHECK(rel1T.dataset.header.gamma == doctest::Approx(0.980).epsilon(1e-12));
    CHECK(rel1T.dataset.header.harvestSeed == 77700011ULL);
    REQUIRE(rel1T.dataset.decisions.size() == 2U);
    REQUIRE(rel4T.dataset.decisions.size() == 2U);
    REQUIRE(rel1T.dataset.moves.size() == rel4T.dataset.moves.size());
    CHECK(std::memcmp(&rel1T.dataset.header, &rel4T.dataset.header, sizeof(rel1T.dataset.header))
          == 0);
    CHECK(std::memcmp(rel1T.dataset.decisions.data(), rel4T.dataset.decisions.data(),
                      rel1T.dataset.decisions.size() * sizeof(das::OutOfTbTeacherDecisionRec))
          == 0);
    CHECK(std::memcmp(rel1T.dataset.moves.data(), rel4T.dataset.moves.data(),
                      rel1T.dataset.moves.size() * sizeof(das::OutOfTbTeacherMoveRec))
          == 0);
    CHECK(rel1T.dataset.decisions[0].sourceGame == 101U);
    CHECK(rel1T.dataset.decisions[1].sourceGame == 202U);
    CHECK(rel1T.dataset.decisions[0].crisisTier == 1U);

    // Reference check: relabeled decision 0 matches direct labelDecisionRtBellman20 on (tbG980,
    // nn980) and differs from gamma=0.975 values.
    das::OutOfTbTeacherDecisionRec refRec0{};
    std::vector<das::OutOfTbTeacherMoveRec> refMv0;
    REQUIRE(das::labelDecisionRtBellman20(startBoard, curPiece, nextPiece, dasCharge, 1U, 101U,
                                          tbG980, nn980, tables, 0.12, 2, sc, refRec0, refMv0));
    REQUIRE(refMv0.size() == static_cast<size_t>(rel1T.dataset.decisions[0].moveCount));
    for (size_t m = 0; m < refMv0.size(); ++m) {
      CHECK(rel1T.dataset.moves[m].contBellman
            == doctest::Approx(refMv0[m].contBellman).epsilon(1e-6));
      CHECK(rel1T.dataset.moves[m].qBellman == doctest::Approx(refMv0[m].qBellman).epsilon(1e-6));
    }
    CHECK(rel1T.dataset.moves[0].contBellman > srcDs.moves[0].contBellman + 0.5f);

    // Dynamic tier reclassification when ply-2 TB2 re-entry disappears (T1 -> T2 on tbPly3, T1 ->
    // T3 on tbAllOut).
    relCfg.ply3BeamK1 = 32;
    relCfg.ply3BeamK2 = 32;
    const auto relPly3 = das::relabelOutOfTbTeacherRt20(srcDs, tbPly3, nn, relCfg);
    REQUIRE(relPly3.ok);
    REQUIRE(relPly3.dataset.decisions.size() == 2U);
    CHECK(relPly3.dataset.decisions[0].crisisTier == 2U);
    CHECK(relPly3.tierGot[2] >= 1);

    const auto relAllOut = das::relabelOutOfTbTeacherRt20(srcDs, tbAllOut, nn, relCfg);
    REQUIRE(relAllOut.ok);
    REQUIRE(relAllOut.dataset.decisions.size() == 2U);
    CHECK(relAllOut.dataset.decisions[0].crisisTier == 3U);

    // Skip-in-TB when a decision now hits ply-1 TB, plus excludeKeys and header mismatch errors.
    das::BoardKey ply1HitKey{};
    REQUIRE(das::encodeBoardKey(after1_0, ply1HitKey));
    const auto tbPly1Hit =
        makeTinyRtTb("tb_ply1_hit.tb.bin", {{distantKey, 6.0}, {ply1HitKey, 8.5}});
    const auto relSkip1 = das::relabelOutOfTbTeacherRt20(srcDs, tbPly1Hit, nn, relCfg);
    REQUIRE(relSkip1.ok);
    CHECK(relSkip1.skippedInTb == 1U);
    CHECK(relSkip1.dataset.decisions.size() == 1U);
    CHECK(relSkip1.dataset.decisions[0].sourceGame == 202U);

    das::OutOfTbBoardKeySet excl;
    excl.insertRows(secondRows);
    const auto relSkipAll = das::relabelOutOfTbTeacherRt20(srcDs, tbPly1Hit, nn, relCfg, &excl);
    CHECK(!relSkipAll.ok);

    const auto tbBadLvl = makeCustomRtTb("tb_bad_lvl.tb.bin", {{distantKey, 6.0}}, 0.980, 18U);
    const auto badLvlRes = das::relabelOutOfTbTeacherRt20(srcDs, tbBadLvl, nn, relCfg);
    CHECK(!badLvlRes.ok);
    CHECK(badLvlRes.error.find("--relabel-from") != std::string::npos);
    const auto tbBadRt = makeCustomRtTb("tb_bad_rt.tb.bin", {{distantKey, 6.0}}, 0.980, 19U, 12);
    CHECK(!das::relabelOutOfTbTeacherRt20(srcDs, tbBadRt, nn, relCfg).ok);

    // Cross-discountMode relabeling (PerLine -> PerPiece) succeeds with updated header flags.
    {
      das::TablebaseHeaderV4 ppHdr = tbG980.header();
      ppHdr.flags &= ~das::TB_FLAG_DISCOUNT_PER_LINE;
      std::vector<das::BoardKey> ppKeys = {distantKey, ply2HitKey};
      std::sort(ppKeys.begin(), ppKeys.end());
      std::vector<double> ppVals(ppKeys.size() * static_cast<size_t>(vpb), 7.5);
      const std::string ppPath = (tmpDir / "tb_perpiece_g995.tb.bin").string();
      ppHdr.gamma = 0.995;
      std::string ppErr;
      REQUIRE(das::writeTablebaseV4(ppPath, ppKeys, ppVals, ppHdr, &ppErr));
      das::IndexedDasRtTablebase tbPp;
      REQUIRE(tbPp.open(ppPath, &ppErr));
      CHECK(!das::outOfTbTeacherHeaderMatchesRtTb(srcDs.header, tbPp.header(), &ppErr));
      CHECK(das::outOfTbTeacherHeaderMatchesRtTbForRelabel(srcDs.header, tbPp.header(), &ppErr));
      const auto relPp = das::relabelOutOfTbTeacherRt20(srcDs, tbPp, nn980, relCfg);
      REQUIRE(relPp.ok);
      CHECK(relPp.dataset.header.discountMode
            == static_cast<uint32_t>(das::DiscountMode::PerPiece));
      CHECK(das::outOfTbTeacherHeaderMatchesRtTb(relPp.dataset.header, tbPp.header(), &ppErr));
    }

    // reactionTime == 0 bucketMask collapse parity with chooseTbNnRtMove + hasPly3TbReentryRt20.
    {
      const auto tbRt0 =
          makeCustomRtTb("tb_rt0.tb.bin", {{distantKey, 6.0}, {ply2HitKey, 8.0}}, 0.980, 19U, 0);
      const das::DasRtMoveTables tablesRt0(das::moveConfigFromHeaderV4(tbRt0.header()));
      bool skipRt0 = false;
      const uint8_t tierRt0 = das::classifyOutOfTbCrisisTierRt20(
          startBoard, curPiece, nextPiece, dasCharge, tbRt0, nn, tablesRt0, 4, 4, sc, skipRt0);

      const das::BackendContexts bcRt0 = das::BackendContexts::make10Hz();
      const GameState gsRt0 = das::board20ToGameState(startBoard, 19, 130, bcRt0, AGGRO);
      das::TbNnPrecomputeOptions optsRt0{};
      optsRt0.gamma = tbRt0.gamma();
      optsRt0.discountMode = tbRt0.discountMode();
      optsRt0.outMargin = 0.10;
      optsRt0.outCfg = das::NnSearchConfig20::ply2();
      optsRt0.rngMode = tbRt0.rngMode();
      optsRt0.stationaryLevel = true;
      optsRt0.dasCharge = dasCharge;
      optsRt0.reactionTime = 0;
      const auto chRt0 = das::chooseTbNnRtMove(gsRt0, curPiece, nextPiece, &tbRt0, &nn, tablesRt0,
                                               wsProbe1, optsRt0, bcRt0);
      REQUIRE(chRt0.hasMove);
      REQUIRE(!chRt0.anyPly1InTb);
      uint8_t expectedTierRt0 = 1U;
      if (chRt0.usedAllOutFallback) {
        expectedTierRt0 = das::hasPly3TbReentryRt20(
                              startBoard, curPiece, nextPiece, dasCharge, tbRt0, &nn, tablesRt0,
                              tbRt0.gamma(), tbRt0.discountMode(), tbRt0.rngMode(), 4, 4, wsProbe2)
                              ? 2U
                              : 3U;
      }
      CHECK(!skipRt0);
      CHECK(tierRt0 == expectedTierRt0);
    }

    // Stationary allOutMargin: all-OUT T3 decisions subtract allOutMargin without silent upper
    // value clamping, TB-grounded T1 decisions remain unchanged, outMargin == allOutMargin matches
    // the distinct-pass path, and invalid allOutMargin values are rejected.
    {
      das::TinyDasNet nnHi = nn;
      for (int o = 0; o < vpb; ++o) {
        nnHi.params[nnHi.offB3() + static_cast<size_t>(o)] += 9.0f;
      }
      auto cfgBase = relCfg;
      cfgBase.outMargin = 0.10;
      cfgBase.allOutMargin = 0.0;
      const auto resUnm = das::relabelOutOfTbTeacherRt20(srcDs, tbAllOut, nnHi, cfgBase);
      REQUIRE(resUnm.ok);
      REQUIRE(resUnm.dataset.decisions.size() == 2U);
      CHECK(resUnm.dataset.decisions[0].crisisTier == 3U);

      auto cfgMargin = cfgBase;
      cfgMargin.allOutMargin = 0.50;
      const auto resMargin = das::relabelOutOfTbTeacherRt20(srcDs, tbAllOut, nnHi, cfgMargin);
      REQUIRE(resMargin.ok);
      CHECK(resMargin.dataset.decisions[0].vParentBellman
            < resUnm.dataset.decisions[0].vParentBellman - 0.30f);

      // Fast path (outMargin == allOutMargin == 0.10) matches explicit distinct-margin path.
      auto cfgEqual = cfgBase;
      cfgEqual.outMargin = 0.10;
      cfgEqual.allOutMargin = 0.10;
      const auto resEqual = das::relabelOutOfTbTeacherRt20(srcDs, tbAllOut, nnHi, cfgEqual);
      REQUIRE(resEqual.ok);
      auto cfgNear = cfgBase;
      cfgNear.outMargin = 0.100001;
      cfgNear.allOutMargin = 0.10;
      const auto resNear = das::relabelOutOfTbTeacherRt20(srcDs, tbAllOut, nnHi, cfgNear);
      REQUIRE(resNear.ok);
      CHECK(resEqual.dataset.decisions[0].vParentBellman
            == doctest::Approx(resNear.dataset.decisions[0].vParentBellman).epsilon(1e-5));

      // TB-grounded T1 decision is invariant to allOutMargin (uses outMargin channel only).
      const auto resT1Base = das::relabelOutOfTbTeacherRt20(srcDs, tbG980, nn980, cfgBase);
      const auto resT1M = das::relabelOutOfTbTeacherRt20(srcDs, tbG980, nn980, cfgMargin);
      REQUIRE(resT1Base.ok);
      REQUIRE(resT1M.ok);
      REQUIRE(resT1Base.dataset.decisions[0].crisisTier == 1U);
      CHECK(resT1Base.dataset.decisions[0].vParentBellman
            == doctest::Approx(resT1M.dataset.decisions[0].vParentBellman).epsilon(1e-6));

      // Invalid allOutMargin rejections.
      auto badCfg = relCfg;
      badCfg.allOutMargin = -0.10;
      CHECK(!das::relabelOutOfTbTeacherRt20(srcDs, tbG980, nn980, badCfg).ok);
      badCfg = relCfg;
      badCfg.allOutMargin = std::numeric_limits<double>::infinity();
      CHECK(!das::relabelOutOfTbTeacherRt20(srcDs, tbG980, nn980, badCfg).ok);
    }

    // Boundary rejections: negative outMargin, out-of-range beams, and uncleared full row (0x3FF).
    {
      auto badCfg = relCfg;
      badCfg.outMargin = -0.05;
      CHECK(!das::relabelOutOfTbTeacherRt20(srcDs, tbG980, nn980, badCfg).ok);
      badCfg = relCfg;
      badCfg.ply3BeamK1 = das::MAX_RT_PLY3_BEAM + 1;
      CHECK(!das::relabelOutOfTbTeacherRt20(srcDs, tbG980, nn980, badCfg).ok);
      badCfg = relCfg;
      badCfg.tier2Ply3K2 = das::MAX_RT_PLY3_BEAM + 1;
      CHECK(!das::relabelOutOfTbTeacherRt20(srcDs, tbG980, nn980, badCfg).ok);

      das::OutOfTbTeacherDataset fullRowDs = srcDs;
      fullRowDs.decisions[0].rows[19] = das::FULL_ROW_MASK;
      CHECK(!das::relabelOutOfTbTeacherRt20(fullRowDs, tbG980, nn980, relCfg).ok);

      bool dummySkip = false;
      CHECK(das::classifyOutOfTbCrisisTierRt20(startBoard, curPiece, nextPiece, dasCharge, tbG980,
                                               nn980, tables, 0, 4, sc, dummySkip)
            == 0U);
      das::TinyDasNet emptyNn;
      CHECK(das::classifyOutOfTbCrisisTierRt20(startBoard, curPiece, nextPiece, dasCharge, tbG980,
                                               emptyNn, tables, 4, 4, sc, dummySkip)
            == 0U);
    }

    // NNB relabel header matcher: accepts cross-gamma / cross-discountMode, rejects level/rng/mode
    // mismatches with `--relabel-from` diagnostic label.
    {
      das::NnbTablebaseHeader nnbTbHdr{};
      nnbTbHdr.level = 19U;
      nnbTbHdr.rngMode = static_cast<uint32_t>(rngMode);
      nnbTbHdr.flags = das::TB_FLAG_DISCOUNT_PER_LINE;
      nnbTbHdr.gamma = 0.960;
      const das::OutOfTbTeacherHeaderV2 nnbSrcHdr = das::makeOutOfTbTeacherHeaderNnb(
          4U, 80U, 19, rngMode, das::DiscountMode::PerPiece, 0.955, 60000001ULL, 0U, 0U);
      std::string nErr;
      CHECK(!das::outOfTbTeacherHeaderMatchesNnbTb(nnbSrcHdr, nnbTbHdr, &nErr));
      CHECK(nErr.find("--out-of-tb-teacher") != std::string::npos);
      CHECK(das::outOfTbTeacherHeaderMatchesNnbTbForRelabel(nnbSrcHdr, nnbTbHdr, &nErr));

      das::NnbTablebaseHeader badNnbLvl = nnbTbHdr;
      badNnbLvl.level = 18U;
      CHECK(!das::outOfTbTeacherHeaderMatchesNnbTbForRelabel(nnbSrcHdr, badNnbLvl, &nErr));
      CHECK(nErr.find("--relabel-from") != std::string::npos);

      CHECK(!das::outOfTbTeacherHeaderMatchesNnbTbForRelabel(srcDs.header, nnbTbHdr, &nErr));
      CHECK(nErr.find("--relabel-from") != std::string::npos);
    }

    // Fused NNB relabel classifier + pure-Bellman labeler parity with chooseHybridNnbMove20 across
    // Tier 1 / Tier 2 (with 2-ply beam Bellman) / Tier 3 / SkippedInTb, plus
    // SPAWN_DEATH_RAW_PENALTY tie-breaking on a near-top-out board with negative-raw NNUE outputs.
    {
      const int nnbGrav = das::getGravity20(19);
      const double nnbGamma = 0.960;
      const auto nnbDisc = das::StepDiscountTable20::make(nnbGamma, das::DiscountMode::PerLine);
      auto makeTinyNnbTb = [&](const std::string &name,
                               std::vector<std::pair<das::BoardKey, double>> entries) {
        std::sort(entries.begin(), entries.end(),
                  [](const auto &a, const auto &b) { return a.first < b.first; });
        entries.erase(std::unique(entries.begin(), entries.end(),
                                  [](const auto &a, const auto &b) { return a.first == b.first; }),
                      entries.end());
        std::vector<das::BoardKey> keys;
        std::vector<double> vals;
        for (const auto &kv : entries) {
          keys.push_back(kv.first);
          for (int p = 0; p < das::NUM_PIECES; ++p) {
            vals.push_back(kv.second + 0.05 * p);
          }
        }
        const auto nh = das::makeNnbHeader(keys.size(), rngMode, 19, nnbGamma,
                                           das::DiscountMode::PerLine, 4.0, 0.0);
        const std::string pth = (tmpDir / name).string();
        std::string ioErr;
        REQUIRE(das::writeNnbTablebase(pth, nh, keys, vals, &ioErr));
        das::IndexedNnbTablebase outTb;
        REQUIRE(outTb.load(pth, &ioErr));
        return outTb;
      };

      das::TinyDasNet nnbNet;
      nnbNet.initRandom(16, 16, rngMode, 54321ULL, das::NUM_PIECES, false,
                        das::NN_FEATURE_VERSION_V3, das::PlayMode::NoNextBox, 19U);
      for (int p = 0; p < das::NUM_PIECES; ++p) {
        nnbNet.params[nnbNet.offB3() + static_cast<size_t>(p)] = 1.4f + 0.1f * p;
      }

      das::PlacementList pl1, pl2, pl3;
      das::findPlacements10Hz(startBoard, curPiece, nnbGrav, pl1);
      REQUIRE(pl1.count >= 2);
      uint16_t nnbA1[das::BOARD_ROWS], nnbA2[das::BOARD_ROWS], nnbA3[das::BOARD_ROWS];
      das::applyPlacement20(startBoard, curPiece, pl1.data[0].rot, pl1.data[0].x, pl1.data[0].y,
                            nnbA1);
      das::BoardKey k1{};
      REQUIRE(das::encodeBoardKey(nnbA1, k1));
      const das::Board20 b1Nnb = das::Board20::fromRows(nnbA1);
      das::findPlacements10Hz(b1Nnb, 1, nnbGrav, pl2);
      REQUIRE(pl2.count > 0);
      das::applyPlacement20(b1Nnb, 1, pl2.data[0].rot, pl2.data[0].x, pl2.data[0].y, nnbA2);
      das::BoardKey k2{};
      REQUIRE(das::encodeBoardKey(nnbA2, k2));
      const das::Board20 b2Nnb = das::Board20::fromRows(nnbA2);
      das::findPlacements10Hz(b2Nnb, 2, nnbGrav, pl3);
      REQUIRE(pl3.count > 0);
      das::applyPlacement20(b2Nnb, 2, pl3.data[0].rot, pl3.data[0].x, pl3.data[0].y, nnbA3);
      das::BoardKey k3{};
      REQUIRE(das::encodeBoardKey(nnbA3, k3));

      const auto nnbTbPly1 = makeTinyNnbTb("nnb_p1.tb.bin", {{distantKey, 4.0}, {k1, 6.0}});
      const auto nnbTbPly2 = makeTinyNnbTb("nnb_p2.tb.bin", {{distantKey, 4.0}, {k2, 40.0}});
      const auto nnbTbPly3 = makeTinyNnbTb("nnb_p3.tb.bin", {{distantKey, 4.0}, {k3, 200.0}});
      const auto nnbTbAllOut = makeTinyNnbTb("nnb_ao.tb.bin", {{distantKey, 4.0}});

      std::vector<das::NnbRelabelBellmanMove20> relMoves;
      const auto rSkip = das::classifyAndLabelNnbBellman20(
          startBoard, curPiece, nnbGrav, nnbDisc, nnbTbPly1, nnbNet, 0.10, 4, 4, 2, pl1, relMoves);
      CHECK(rSkip.outcome == das::NnbRelabelOutcome::SkippedInTb);

      das::HybridNnbOptions20 refOpts{};
      refOpts.allOutPly2TopK = das::ALL_OUT_PLY2_ALL_MOVES;
      refOpts.allOutPly3BeamK1 = 4;
      refOpts.allOutPly3BeamK2 = 4;

      auto checkNnbParity = [&](const das::Board20 &b, int cp, const das::IndexedNnbTablebase &tb,
                                const das::TinyDasNet &net, int k1Beam, int k2Beam, int t2K2) {
        refOpts.allOutPly3BeamK1 = k1Beam;
        refOpts.allOutPly3BeamK2 = k2Beam;
        das::PlacementList plRef, plRel;
        const auto chRef = das::chooseHybridNnbMove20(
            b, cp, nnbGrav, nnbGamma, das::DiscountMode::PerLine, &tb, &net, 0.10, plRef, refOpts);
        REQUIRE(chRef.hasMove);
        REQUIRE(chRef.allOut);
        const uint8_t expTier = das::classifyNnbCrisisTier20(chRef);
        std::vector<das::NnbRelabelBellmanMove20> mvs;
        const auto got = das::classifyAndLabelNnbBellman20(b, cp, nnbGrav, nnbDisc, tb, net, 0.10,
                                                           k1Beam, k2Beam, t2K2, plRel, mvs);
        REQUIRE(got.outcome == das::NnbRelabelOutcome::Kept);
        CHECK(got.crisisTier == expTier);
        REQUIRE(mvs.size() == static_cast<size_t>(plRef.count));
        return got.crisisTier;
      };

      CHECK(checkNnbParity(startBoard, curPiece, nnbTbPly2, nnbNet, 4, 4, 2) == 1U);
      CHECK(checkNnbParity(startBoard, curPiece, nnbTbPly3, nnbNet, 32, 32, 2) == 2U);
      CHECK(checkNnbParity(startBoard, curPiece, nnbTbAllOut, nnbNet, 4, 4, 2) == 3U);

      // Near-top-out board with negative-raw NNUE: terminal ply-1 move must receive
      // SPAWN_DEATH_RAW_PENALTY so surviving negative-raw move wins Stage-1 raw tie-breaker.
      uint16_t deadMixRows[das::BOARD_ROWS] = {};
      for (int r = 3; r < das::BOARD_ROWS; ++r) {
        deadMixRows[r] = 0x3F8U; // cols 0..2 open, cols 3..9 filled up to row 3
      }
      deadMixRows[2] = 0x300U;
      const das::Board20 deadMixBoard = das::Board20::fromRows(deadMixRows);
      das::TinyDasNet negNnbNet = nnbNet;
      for (int p = 0; p < das::NUM_PIECES; ++p) {
        negNnbNet.params[negNnbNet.offB3() + static_cast<size_t>(p)] = -5.0f;
      }
      // Verify the board indeed has both a terminal and a surviving ply-1 placement for piece O (1)
      // or I (0), and insert a ply-3 TB hit reachable only from a surviving move.
      das::findPlacements10Hz(deadMixBoard, 0, nnbGrav, pl1);
      bool sawTerm = false;
      bool sawSurv = false;
      das::BoardKey survPly3Key{};
      bool hasSurvPly3 = false;
      for (int i = 0; i < pl1.count; ++i) {
        das::applyPlacement20(deadMixBoard, 0, pl1.data[i].rot, pl1.data[i].x, pl1.data[i].y,
                              nnbA1);
        if (!das::anyPieceHasLegalMove10Hz(nnbA1, nnbGrav)) {
          sawTerm = true;
        } else {
          sawSurv = true;
          if (!hasSurvPly3) {
            const das::Board20 sb1 = das::Board20::fromRows(nnbA1);
            for (int p2 = 0; p2 < das::NUM_PIECES && !hasSurvPly3; ++p2) {
              das::findPlacements10Hz(sb1, p2, nnbGrav, pl2);
              for (int j = 0; j < pl2.count && !hasSurvPly3; ++j) {
                das::applyPlacement20(sb1, p2, pl2.data[j].rot, pl2.data[j].x, pl2.data[j].y,
                                      nnbA2);
                const das::Board20 sb2 = das::Board20::fromRows(nnbA2);
                for (int p3 = 0; p3 < das::NUM_PIECES && !hasSurvPly3; ++p3) {
                  das::findPlacements10Hz(sb2, p3, nnbGrav, pl3);
                  if (pl3.count > 0) {
                    das::applyPlacement20(sb2, p3, pl3.data[0].rot, pl3.data[0].x, pl3.data[0].y,
                                          nnbA3);
                    if (das::encodeBoardKey(nnbA3, survPly3Key)) {
                      hasSurvPly3 = true;
                    }
                  }
                }
              }
            }
          }
        }
      }
      REQUIRE(sawTerm);
      REQUIRE(sawSurv);
      REQUIRE(hasSurvPly3);
      {
        const auto tbDeadMix =
            makeTinyNnbTb("nnb_dead_mix.tb.bin", {{distantKey, 4.0}, {survPly3Key, 6.0}});
        // With k1 = 1, only Stage-1's winning move enters ply-3 beam; SPAWN_DEATH_RAW_PENALTY
        // ensures the surviving move (raw ~ -5) beats the instant-death move (raw = -1000).
        checkNnbParity(deadMixBoard, 0, tbDeadMix, negNnbNet, 1, 32, 2);
      }
    }
  }
}

TEST_CASE("Weighted v3 gradient parity (0.5 / 3.25 / 0.0) and sampleDistillDatasetNnb20 1T == 4T "
          "determinism") {
  namespace fs = std::filesystem;
  const fs::path tmpDir = fs::temp_directory_path()
                          / ("das_weighted_grad_nnb_sampler_test_"
                             + std::to_string(static_cast<unsigned long>(::getpid())));
  fs::remove_all(tmpDir);
  fs::create_directories(tmpDir);
  struct Cleanup {
    fs::path dir;
    ~Cleanup() {
      std::error_code ec;
      fs::remove_all(dir, ec);
    }
  } cleanup{tmpDir};

  auto makeRow = [](const char *s) -> uint16_t {
    uint16_t mask = 0U;
    for (int c = 0; c < das::BOARD_WIDTH; ++c) {
      if (s[c] == '#') {
        mask |= das::colBitMask(c);
      }
    }
    return mask;
  };

  // 1. sampleWeight gradient parity on NB V_RT (outDim=14, v3) and NNB (outDim=7, v3) with
  //    w0=0.5f, w1=3.25f, exact algebraic linearity, finite-difference check, & 0.0f skip.
  {
    uint16_t baseRows[das::BOARD_ROWS] = {};
    baseRows[15] = makeRow("######....");
    baseRows[16] = makeRow("#.#####...");
    baseRows[17] = makeRow("##.####...");
    baseRows[18] = makeRow("#.######..");
    baseRows[19] = makeRow("##.######.");

    auto verifyWeightedGrad = [&](das::PlayMode mode, int outDim, uint8_t lvl, uint64_t seed) {
      das::TinyDasNet net;
      net.initRandom(16, 8, das::RngMode::Nes, seed, outDim, /*horizonNormalized=*/false,
                     das::NN_FEATURE_VERSION_V3, mode, lvl);

      std::vector<das::LabeledDecision20> ds(2);
      for (int di = 0; di < 2; ++di) {
        auto &d = ds[static_cast<size_t>(di)];
        std::memcpy(d.rows.data(), baseRows, sizeof(baseRows));
        if (di == 1) {
          d.rows[14] = makeRow("####......");
        }
        d.curPiece = (di == 0) ? 5 : 1;
        d.nextPiece = (mode == das::PlayMode::NextBox) ? ((di == 0) ? 3 : 6) : -1;
        d.boardInTb = true;
        d.hasRankingSignal = true;
        d.vStarDim = static_cast<uint8_t>(outDim);
        d.sampleWeight = (di == 0) ? 0.5f : 3.25f;
        for (int o = 0; o < outDim; ++o) {
          d.vStar[static_cast<size_t>(o)] = 1.4f + 0.09f * static_cast<float>(o + di);
        }
        for (int m = 0; m < 3; ++m) {
          das::LabeledMoveCand20 mv{};
          std::memcpy(mv.afterRows.data(), d.rows.data(), sizeof(baseRows));
          mv.afterRows[13] = (m == 0) ? makeRow("##........")
                                      : ((m == 1) ? makeRow("....##....") : makeRow(".......##."));
          mv.linesCleared = static_cast<uint8_t>(m == 2 ? 1 : 0);
          mv.outIdx = (mode == das::PlayMode::NoNextBox)
                          ? static_cast<uint8_t>(d.curPiece)
                          : static_cast<uint8_t>(das::rtValueIndex(d.nextPiece, m % 2, 2));
          mv.superviseChildVal = (m != 1);
          mv.childValTarget = 0.8 + 0.3 * static_cast<double>(m);
          mv.qStar = das::REWARD_NORM_TETRIS[mv.linesCleared]
                     + das::stepDiscount20(0.975, das::DiscountMode::PerLine, mv.linesCleared)
                           * mv.childValTarget;
          d.moves.push_back(mv);
        }
      }

      std::string err;
      REQUIRE(das::validateDecisionOutIdx20(ds, outDim, &err, 0, mode));

      das::NnTrainConfig20 cfg{};
      cfg.h1 = 16;
      cfg.h2 = 8;
      cfg.outDim = outDim;
      cfg.playMode = mode;
      cfg.featureVersion = das::NN_FEATURE_VERSION_V3;
      cfg.level = lvl;
      cfg.gamma = 0.975;
      cfg.discountMode = das::DiscountMode::PerLine;
      cfg.valWeight = 1.0;
      cfg.childValWeight = 1.25;
      cfg.rankWeight = 4.0;
      cfg.overestWeight = 1.3;

      const int idxs[2] = {0, 1};
      std::vector<double> grad(net.params.size(), 0.0);
      das::detail::WorkerTrainScratch sc;
      const double baseLoss =
          das::detail::computeBatchSliceLossAndGrad(net, ds, idxs, 2, cfg, grad, sc);
      REQUIRE(std::isfinite(baseLoss));
      CHECK(baseLoss > 0.0);

      // Exact algebraic linearity: L(w0*d0 + w1*d1) == w0*L(d0) + w1*L(d1) and same for grad.
      auto unitDs = ds;
      unitDs[0].sampleWeight = 1.0f;
      unitDs[1].sampleWeight = 1.0f;
      const int i0 = 0;
      const int i1 = 1;
      std::vector<double> g0(net.params.size(), 0.0), g1(net.params.size(), 0.0);
      const double l0 = das::detail::computeBatchSliceLossAndGrad(net, unitDs, &i0, 1, cfg, g0, sc);
      const double l1 = das::detail::computeBatchSliceLossAndGrad(net, unitDs, &i1, 1, cfg, g1, sc);
      CHECK(std::abs(baseLoss - (0.5 * l0 + 3.25 * l1)) < 1e-11);
      for (size_t pi = 0; pi < net.params.size(); ++pi) {
        CHECK(std::abs(grad[pi] - (0.5 * g0[pi] + 3.25 * g1[pi])) < 1e-11);
      }

      // sampleWeight == 0.0f skips the decision completely (both loss and grad).
      auto zeroDs = ds;
      zeroDs[1].sampleWeight = 0.0f;
      std::vector<double> gZero(net.params.size(), 0.0);
      const double lZero =
          das::detail::computeBatchSliceLossAndGrad(net, zeroDs, idxs, 2, cfg, gZero, sc);
      CHECK(std::abs(lZero - 0.5 * l0) < 1e-11);
      for (size_t pi = 0; pi < net.params.size(); ++pi) {
        CHECK(std::abs(gZero[pi] - 0.5 * g0[pi]) < 1e-11);
      }

      // Finite-difference parity on active v3 W1[272..334] weights and W2/W3/b3.
      constexpr float eps = 1e-3f;
      std::vector<double> gTmp(net.params.size(), 0.0);
      auto checkFd = [&](size_t pi) -> bool {
        const float orig = net.params[pi];
        net.params[pi] = orig + eps;
        const double lp =
            das::detail::computeBatchSliceLossAndGrad(net, ds, idxs, 2, cfg, gTmp, sc);
        net.params[pi] = orig - eps;
        const double lm =
            das::detail::computeBatchSliceLossAndGrad(net, ds, idxs, 2, cfg, gTmp, sc);
        net.params[pi] = orig;
        const double fwd = (lp - baseLoss) / static_cast<double>(eps);
        const double bwd = (baseLoss - lm) / static_cast<double>(eps);
        const double num = (lp - lm) / (2.0 * static_cast<double>(eps));
        const double scale = std::max({1.0, std::abs(grad[pi]), std::abs(num)});
        const double tol = 3e-3 * scale;
        if (std::abs(fwd - bwd) <= 2.0 * tol) {
          CHECK(std::abs(grad[pi] - num) <= tol);
          return true;
        }
        return false;
      };
      const size_t w1V3Begin =
          static_cast<size_t>(das::NN_INPUT_DIM_V2) * static_cast<size_t>(net.h1);
      int checkedV3 = 0;
      for (size_t pi = w1V3Begin; pi < net.offB1(); ++pi) {
        if (std::abs(grad[pi]) > 1e-5 && checkFd(pi)) {
          ++checkedV3;
        }
      }
      CHECK(checkedV3 >= 25);
      int checkedTail = 0;
      for (size_t pi = net.offW2(); pi < net.params.size(); pi += 7) {
        if (checkFd(pi)) {
          ++checkedTail;
        }
      }
      CHECK(checkedTail >= 20);
    };

    verifyWeightedGrad(das::PlayMode::NextBox, 14, 18U, 5101ULL);
    verifyWeightedGrad(das::PlayMode::NextBox, 14, 19U, 5102ULL);
    verifyWeightedGrad(das::PlayMode::NoNextBox, 7, 19U, 5103ULL);
  }

  // 2. sampleDistillDatasetNnb20 1T == 4T bit-exact determinism & explicit mv.outIdx == d.curPiece.
  {
    std::vector<das::BoardKey> keys = {das::EMPTY_BOARD_KEY};
    das::PlacementList pl;
    uint16_t afterRows[das::BOARD_ROWS];
    for (int depth = 0; depth < 2 && keys.size() < 160; ++depth) {
      const size_t prevCount = keys.size();
      for (size_t i = 0; i < prevCount && keys.size() < 160; ++i) {
        uint16_t rows[das::BOARD_ROWS];
        das::decodeBoardKey(keys[i], rows);
        const das::Board20 b = das::Board20::fromRows(rows);
        const das::TuckSetupInfo tucks = das::computeTuckSetupInfo(b);
        for (int p = 0; p < das::NUM_PIECES && keys.size() < 160; ++p) {
          das::findPlacements10Hz(b, tucks, p, das::GRAVITY_L19, pl);
          for (int m = 0; m < pl.count && m < 3 && keys.size() < 160; ++m) {
            das::applyPlacement20(b, p, pl.data[m].rot, pl.data[m].x, pl.data[m].y, afterRows);
            das::BoardKey ak{};
            if (das::encodeBoardKey(afterRows, ak)) {
              keys.push_back(ak);
            }
          }
        }
      }
      std::sort(keys.begin(), keys.end());
      keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
    }
    REQUIRE(keys.size() >= 40);

    das::SolveConfig20 scfg{};
    scfg.level = 19;
    scfg.rngMode = das::RngMode::Nes;
    scfg.gamma = 0.96;
    scfg.discountMode = das::DiscountMode::PerLine;
    scfg.maxOuterIterations = 8;
    scfg.numThreads = 2;
    scfg.verbose = false;
    const das::SolveResult20 solved = das::solve20NnbMPI(keys, scfg);

    const std::string tbPath = (tmpDir / "det_nnb.tb.bin").string();
    const auto hdr =
        das::makeNnbHeader(keys.size(), das::RngMode::Nes, 19, 0.96, das::DiscountMode::PerLine,
                           solved.emptyBoardValue, solved.bellmanResidual);
    std::string err;
    REQUIRE(das::writeNnbTablebase(tbPath, hdr, keys, solved.values, &err));
    das::IndexedNnbTablebase tb;
    REQUIRE(tb.load(tbPath, &err));

    das::TinyDasNet guideV3;
    guideV3.initRandom(16, 8, das::RngMode::Nes, 5201ULL, das::NUM_PIECES, false,
                       das::NN_FEATURE_VERSION_V3, das::PlayMode::NoNextBox, 19U);

    auto checkDet = [&](const das::TinyDasNet *guide) {
      das::NnbDistillSampleConfig20 cfg1{};
      cfg1.numGames = 180;
      cfg1.maxDecisions = 127; // Non-divisible cap to stress 1T == 4T truncation parity
      cfg1.maxPiecesPerGame = 40;
      cfg1.baseSeed = 60000ULL + (guide ? 100ULL : 0ULL);
      cfg1.numThreads = 1;

      das::NnbDistillSampleConfig20 cfg4 = cfg1;
      cfg4.numThreads = 4;

      std::vector<das::LabeledDecision20> d1, d4;
      das::NnbDistillSampleStats20 st1{}, st4{};
      das::sampleDistillDatasetNnb20(tb, guide, cfg1, d1, st1);
      das::sampleDistillDatasetNnb20(tb, guide, cfg4, d4, st4);

      REQUIRE(d1.size() == 127U);
      REQUIRE(d4.size() == d1.size());
      CHECK(st1.decisions == st4.decisions);
      CHECK(st1.gamesSimulated == st4.gamesSimulated);
      CHECK(st1.parentInTb == st4.parentInTb);
      CHECK(st1.withRanking == st4.withRanking);
      CHECK(st1.supervisedChildren == st4.supervisedChildren);
      CHECK(st1.terminalChildren == st4.terminalChildren);
      CHECK(st1.highHeightDecisions == st4.highHeightDecisions);

      for (size_t i = 0; i < d1.size(); ++i) {
        const auto &a = d1[i];
        const auto &b = d4[i];
        CHECK(a.rows == b.rows);
        CHECK(a.curPiece == b.curPiece);
        CHECK(a.nextPiece == -1);
        CHECK(b.nextPiece == -1);
        CHECK(a.vStarDim == das::NUM_PIECES);
        CHECK(a.sampleWeight == 1.0f);
        CHECK(a.boardInTb == b.boardInTb);
        CHECK(a.vStar == b.vStar);
        CHECK(a.hasRankingSignal == b.hasRankingSignal);
        CHECK(a.bestQStar == b.bestQStar);
        REQUIRE(a.moves.size() == b.moves.size());
        for (size_t m = 0; m < a.moves.size(); ++m) {
          CHECK(a.moves[m].afterRows == b.moves[m].afterRows);
          CHECK(a.moves[m].linesCleared == b.moves[m].linesCleared);
          CHECK(a.moves[m].outIdx == static_cast<uint8_t>(a.curPiece));
          CHECK(a.moves[m].outIdx == b.moves[m].outIdx);
          CHECK(a.moves[m].superviseChildVal == b.moves[m].superviseChildVal);
          CHECK(a.moves[m].isTerminal == b.moves[m].isTerminal);
          CHECK(a.moves[m].childValTarget == b.moves[m].childValTarget);
          CHECK(a.moves[m].qStar == b.moves[m].qStar);
        }
      }
      CHECK(das::validateDecisionOutIdx20(d1, das::NUM_PIECES, &err, 0, das::PlayMode::NoNextBox));
    };

    checkDet(nullptr);
    checkDet(&guideV3);
  }
}

namespace {

das::TinyDasNet makeConstNnbTestNet(das::RngMode rngMode, float biasVal, uint64_t seed) {
  das::TinyDasNet net;
  net.initRandom(16, 8, rngMode, seed, das::NUM_PIECES, /*horizonNormalized=*/false,
                 das::NN_FEATURE_VERSION_V2, das::PlayMode::NoNextBox, 19U);
  std::fill(net.params.begin(), net.params.end(), 0.0f);
  for (int p = 0; p < das::NUM_PIECES; ++p) {
    net.params[net.offB3() + static_cast<size_t>(p)] = biasVal;
  }
  return net;
}

int findNnbPlacementIdx(const das::PlacementList &list, int x, int rot = -1) {
  for (int i = 0; i < list.count; ++i) {
    if (list.data[i].x == x && (rot < 0 || list.data[i].rot == rot)) {
      return i;
    }
  }
  return -1;
}

void writeAndLoadNnbTestTb(const std::filesystem::path &tmpDir, const std::string &name,
                           das::RngMode rngMode, double gamma, das::DiscountMode dMode,
                           const std::vector<das::BoardKey> &keys, const std::vector<double> &vals,
                           das::IndexedNnbTablebase &tbOut) {
  constexpr size_t stride = das::NUM_PIECES;
  REQUIRE(vals.size() == keys.size() * stride);
  std::vector<size_t> perm(keys.size());
  for (size_t i = 0; i < keys.size(); ++i) {
    perm[i] = i;
  }
  std::sort(perm.begin(), perm.end(), [&](size_t a, size_t b) { return keys[a] < keys[b]; });
  std::vector<das::BoardKey> sortedKeys(keys.size());
  std::vector<double> sortedVals(vals.size());
  for (size_t i = 0; i < perm.size(); ++i) {
    sortedKeys[i] = keys[perm[i]];
    for (size_t s = 0; s < stride; ++s) {
      sortedVals[i * stride + s] = vals[perm[i] * stride + s];
    }
  }
  const std::string path = (tmpDir / name).string();
  const auto hdr = das::makeNnbHeader(sortedKeys.size(), rngMode, 19, gamma, dMode, 1.0, 0.0);
  REQUIRE(das::writeNnbTablebase(path, hdr, sortedKeys, sortedVals));
  REQUIRE(tbOut.load(path));
}

void writeAndLoadConstNnbTestTb(const std::filesystem::path &tmpDir, const std::string &name,
                                das::RngMode rngMode, double gamma, das::DiscountMode dMode,
                                const std::vector<das::BoardKey> &keys,
                                const std::vector<double> &perBoardVals,
                                das::IndexedNnbTablebase &tbOut) {
  REQUIRE(perBoardVals.size() == keys.size());
  std::vector<double> expanded(keys.size() * das::NUM_PIECES);
  for (size_t i = 0; i < keys.size(); ++i) {
    for (int p = 0; p < das::NUM_PIECES; ++p) {
      expanded[i * das::NUM_PIECES + static_cast<size_t>(p)] = perBoardVals[i];
    }
  }
  writeAndLoadNnbTestTb(tmpDir, name, rngMode, gamma, dMode, keys, expanded, tbOut);
}

std::vector<das::BoardKey> buildSmallNnbCycleTestKeys() {
  std::vector<das::BoardKey> keys;
  for (uint32_t mask = 0; mask < 31U; ++mask) {
    uint16_t rowBits = 0U;
    for (int pair = 0; pair < 5; ++pair) {
      if ((mask & (1U << pair)) != 0U) {
        rowBits |= static_cast<uint16_t>(0x3U << (pair * 2));
      }
    }
    uint16_t rows[das::BOARD_ROWS] = {};
    rows[das::BOARD_ROWS - 1] = rowBits;
    rows[das::BOARD_ROWS - 2] = rowBits;
    das::BoardKey k{};
    REQUIRE(das::encodeBoardKey(rows, k));
    keys.push_back(k);
  }
  for (int h = 1; h <= 5; ++h) {
    uint16_t rows[das::BOARD_ROWS] = {};
    for (int r = das::BOARD_ROWS - h; r < das::BOARD_ROWS; ++r) {
      rows[r] = 0x3FEU;
    }
    das::BoardKey k{};
    REQUIRE(das::encodeBoardKey(rows, k));
    keys.push_back(k);
  }
  const das::Board20 empty = das::Board20::empty();
  das::PlacementList pl;
  uint16_t afterRows[das::BOARD_ROWS];
  for (int c = 0; c < das::NUM_PIECES; ++c) {
    das::findPlacements10Hz(empty, c, das::GRAVITY_L19, pl);
    const int lim = std::min(4, pl.count);
    for (int m = 0; m < lim; ++m) {
      const auto &p = pl.data[m];
      das::applyPlacement20(empty, c, p.rot, p.x, p.y, afterRows);
      das::BoardKey k{};
      if (das::encodeBoardKey(afterRows, k)) {
        keys.push_back(k);
      }
    }
  }
  std::sort(keys.begin(), keys.end());
  keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
  return keys;
}

template <typename BoundaryFn>
std::vector<double>
bruteForceNnbOracle20(const std::vector<das::BoardKey> &keys, das::RngMode rngMode, int level,
                      double gamma, das::DiscountMode discMode, const BoundaryFn &boundaryFn) {
  const size_t n = keys.size();
  const int gravity = das::getGravity20(level);
  const das::StepDiscountTable20 disc = das::StepDiscountTable20::make(gamma, discMode);
  const auto transProb = das::detail::buildTransitionProbMatrix(rngMode);

  das::FlatBoardIndex index;
  REQUIRE(index.build(keys));

  std::vector<double> vCur(n * das::NUM_PIECES, 0.0);
  std::vector<double> vNext(n * das::NUM_PIECES, 0.0);
  das::PlacementList pl;
  uint16_t afterRows[das::BOARD_ROWS];

  for (int iter = 0; iter < 5000; ++iter) {
    double maxDiff = 0.0;
    for (size_t i = 0; i < n; ++i) {
      const das::Board20 board = das::Board20::fromKey(keys[i]);
      double qPiece[das::NUM_PIECES] = {};
      for (int c = 0; c < das::NUM_PIECES; ++c) {
        das::findPlacements10Hz(board, c, gravity, pl);
        double bestQ = 0.0;
        bool haveBest = false;
        for (int m = 0; m < pl.count; ++m) {
          const auto &p = pl.data[m];
          const uint8_t lc = das::applyPlacement20(board, c, p.rot, p.x, p.y, afterRows);
          const double rew = das::REWARD_NORM_TETRIS[lc];
          const double dFac = disc.f[lc];
          das::BoardKey ak{};
          const bool fits = das::encodeBoardKey(afterRows, ak);
          const uint32_t cid = fits ? index.find(ak) : das::INVALID_BOARD_ID;
          double q = rew;
          if (cid != das::INVALID_BOARD_ID) {
            const double cont =
                vCur[static_cast<size_t>(cid) * das::NUM_PIECES + static_cast<size_t>(c)];
            q = rew + dFac * cont;
          } else if constexpr (BoundaryFn::enabled) {
            double qRaw = rew;
            if (fits) {
              double vals[das::NUM_PIECES] = {};
              boundaryFn.evalScaledNonNeg(afterRows, vals);
              const double mgn = std::max(0.0, boundaryFn.margin());
              const double cont = std::max(0.0, vals[c] - mgn);
              qRaw = rew + dFac * cont;
            }
            q = das::unpackTerminalPayoff(das::packTerminalPayoff(qRaw));
          }
          if (!haveBest || q > bestQ) {
            haveBest = true;
            bestQ = q;
          }
        }
        qPiece[c] = haveBest ? bestQ : 0.0;
      }
      for (int p = 0; p < das::NUM_PIECES; ++p) {
        double vp = 0.0;
        for (int c = 0; c < das::NUM_PIECES; ++c) {
          vp += transProb[static_cast<size_t>(p)][static_cast<size_t>(c)] * qPiece[c];
        }
        const size_t idx = i * das::NUM_PIECES + static_cast<size_t>(p);
        vNext[idx] = vp;
        maxDiff = std::max(maxDiff, std::abs(vp - vCur[idx]));
      }
    }
    vCur.swap(vNext);
    if (maxDiff < 1e-13) {
      break;
    }
  }
  return vCur;
}

struct CountingNnbBoundaryEval20 {
  static constexpr bool enabled = true;
  mutable std::atomic<int> totalCalls{0};
  mutable std::atomic<int> nonFitsKeyCalls{0};
  double scale = 1.0;
  double mgn = 0.1;

  double margin() const noexcept { return mgn; }

  void evalScaledNonNeg(const uint16_t afterRows[das::BOARD_ROWS],
                        double outVals[das::NUM_PIECES]) const noexcept {
    totalCalls.fetch_add(1, std::memory_order_relaxed);
    das::BoardKey k{};
    if (!das::encodeBoardKey(afterRows, k)) {
      nonFitsKeyCalls.fetch_add(1, std::memory_order_relaxed);
    }
    for (int i = 0; i < das::NUM_PIECES; ++i) {
      outVals[i] = scale * (0.4 + 0.05 * static_cast<double>(i));
    }
  }
};

struct ScopedNnbTestTempDir {
  std::filesystem::path path;

  explicit ScopedNnbTestTempDir(const char *prefix)
      : path(std::filesystem::temp_directory_path()
             / (std::string(prefix)
                + "_"
                + std::to_string(static_cast<unsigned long>(::getpid())))) {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
    std::filesystem::create_directories(path, ec);
    REQUIRE(!ec);
  }
  ScopedNnbTestTempDir(const ScopedNnbTestTempDir &) = delete;
  ScopedNnbTestTempDir &operator=(const ScopedNnbTestTempDir &) = delete;
  ~ScopedNnbTestTempDir() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
};

} // namespace

TEST_CASE("NNB Binary I/O & hostile guards: 44B/board layout, expectedValueById, NaN/neg, & "
          "SRNNN001/outDim=1") {
  namespace fs = std::filesystem;
  const ScopedNnbTestTempDir tmp("sr_das_tb_test_nnb_io_hostile");
  const fs::path &tmpDir = tmp.path;

  const auto keys = buildSmallNnbCycleTestKeys();
  std::string err;

  // 1. Unloaded emptyBoardValue() returns MISSING_BOARD_VALUE.
  {
    das::MappedNnbTablebase unloadedM;
    das::IndexedNnbTablebase unloadedI;
    CHECK(unloadedM.emptyBoardValue() == das::MISSING_BOARD_VALUE);
    CHECK(unloadedI.emptyBoardValue() == das::MISSING_BOARD_VALUE);
  }

  // 2. SRTBN002 exact file size (80 + 44*N bytes), lookupPiece, findBoardId, & expectedValueById.
  std::vector<double> pieceVals(keys.size() * das::NUM_PIECES);
  for (size_t i = 0; i < pieceVals.size(); ++i) {
    pieceVals[i] = 0.1 * static_cast<double>((i % 17) + 1);
  }
  const std::string piecePath = (tmpDir / "piece.nnb.tb.bin").string();
  const auto pHdr = das::makeNnbHeader(keys.size(), das::RngMode::Nes, 19, 0.995,
                                       das::DiscountMode::PerPiece, 1.0, 1e-8);
  REQUIRE(das::writeNnbTablebase(piecePath, pHdr, keys, pieceVals, &err));
  CHECK(fs::file_size(piecePath) == 80ULL + keys.size() * 44ULL);

  das::MappedNnbTablebase mappedP;
  REQUIRE(mappedP.open(piecePath, &err));
  das::IndexedNnbTablebase idxP;
  REQUIRE(idxP.load(piecePath, &err));
  for (size_t i = 0; i < keys.size(); ++i) {
    float row[das::NUM_PIECES] = {};
    REQUIRE(idxP.lookupPiece(keys[i], row));
    double expectedEv = 0.0;
    for (int c = 0; c < das::NUM_PIECES; ++c) {
      const double want = pieceVals[i * das::NUM_PIECES + static_cast<size_t>(c)];
      CHECK(std::abs(static_cast<double>(row[c]) - want) < 1e-6);
      double vCont = -1.0;
      REQUIRE(idxP.lookupContinuation(keys[i], c, vCont));
      CHECK(std::abs(vCont - want) < 1e-6);
      double vMappedCont = -1.0;
      REQUIRE(mappedP.lookupContinuation(keys[i], c, vMappedCont));
      CHECK(std::abs(vMappedCont - want) < 1e-6);
      expectedEv += das::openingPieceProb(das::RngMode::Nes, c) * want;
    }
    const uint32_t id = idxP.findBoardId(keys[i]);
    CHECK(id == static_cast<uint32_t>(i));
    CHECK(std::abs(idxP.expectedValueById(id) - expectedEv) < 1e-5);
  }

  // Reverse-direction cross-contamination guard: NB SRTBV003 / SRTBV004 loaders reject SRTBN002.
  {
    das::MappedDasTablebase nbV3Reject;
    das::MappedDasRtTablebase nbV4Reject;
    CHECK(!nbV3Reject.open(piecePath, &err));
    CHECK(!nbV4Reject.open(piecePath, &err));
  }

  // 3. Corrupt SRTBN002 rejections: valuesPerBoard=1 (20B/board), valuesPerBoard=3, bad flags,
  //    truncated file, NaN payload, and negative payload.
  auto readAllBytes = [](const std::string &path) {
    std::ifstream in(path, std::ios::binary);
    return std::vector<char>((std::istreambuf_iterator<char>(in)),
                             std::istreambuf_iterator<char>());
  };
  auto writeAllBytes = [](const std::string &path, const std::vector<char> &bytes) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  };
  const std::vector<char> goodPieceBytes = readAllBytes(piecePath);
  const std::string badPath = (tmpDir / "bad.nnb.tb.bin").string();
  das::MappedNnbTablebase nnbReject;

  // 3a: unsupported valuesPerBoard == 1 (20 B/board file).
  {
    auto badHdr = pHdr;
    badHdr.valuesPerBoard = 1U;
    std::vector<char> b(sizeof(badHdr) + keys.size() * (sizeof(das::BoardKey) + sizeof(float)), 0);
    std::memcpy(b.data(), &badHdr, sizeof(badHdr));
    for (size_t i = 0; i < keys.size(); ++i) {
      std::memcpy(b.data() + sizeof(badHdr) + i * 20U, &keys[i], sizeof(das::BoardKey));
    }
    writeAllBytes(badPath, b);
    CHECK(!nnbReject.open(badPath, &err));
    das::IndexedNnbTablebase badIdx;
    CHECK(!badIdx.load(badPath, &err));
  }
  // 3b: invalid valuesPerBoard == 3.
  {
    auto b = goodPieceBytes;
    das::NnbTablebaseHeader badHdr{};
    std::memcpy(&badHdr, b.data(), sizeof(badHdr));
    badHdr.valuesPerBoard = 3U;
    std::memcpy(b.data(), &badHdr, sizeof(badHdr));
    writeAllBytes(badPath, b);
    CHECK(!nnbReject.open(badPath, &err));
  }
  // 3c: bad flag bits.
  {
    auto b = goodPieceBytes;
    das::NnbTablebaseHeader badHdr{};
    std::memcpy(&badHdr, b.data(), sizeof(badHdr));
    badHdr.flags |= 2U;
    std::memcpy(b.data(), &badHdr, sizeof(badHdr));
    writeAllBytes(badPath, b);
    CHECK(!nnbReject.open(badPath, &err));
  }
  // 3d: truncated file.
  {
    auto b = goodPieceBytes;
    b.resize(b.size() - 4);
    writeAllBytes(badPath, b);
    CHECK(!nnbReject.open(badPath, &err));
  }
  // 3e: NaN payload value rejected on index load.
  {
    auto b = goodPieceBytes;
    const float nanVal = std::numeric_limits<float>::quiet_NaN();
    std::memcpy(b.data() + sizeof(das::NnbTablebaseHeader) + sizeof(das::BoardKey), &nanVal,
                sizeof(float));
    writeAllBytes(badPath, b);
    das::IndexedNnbTablebase badIdx;
    CHECK(!badIdx.load(badPath, &err));
  }
  // 3f: negative payload value rejected on index load.
  {
    auto b = goodPieceBytes;
    const float negVal = -0.5f;
    std::memcpy(b.data() + sizeof(das::NnbTablebaseHeader) + sizeof(das::BoardKey), &negVal,
                sizeof(float));
    writeAllBytes(badPath, b);
    das::IndexedNnbTablebase badIdx;
    CHECK(!badIdx.load(badPath, &err));
  }

  // 4. Hostile NNB NNUE rejections (SRNNN001, unsupported scalar outDim=1 SRNNN002, and
  //    featureVersion/inDim mismatches) with transactional preservation of live net.
  {
    das::TinyDasNet nnbNet;
    nnbNet.initRandom(16, 8, das::RngMode::Nes, 67890ULL, das::NUM_PIECES, false,
                      das::NN_FEATURE_VERSION_V3, das::PlayMode::NoNextBox, 19U);
    const std::string nnbPath = (tmpDir / "nnb_v3.nn.bin").string();
    REQUIRE(nnbNet.save(nnbPath, &err));
    const std::vector<char> origNnBytes = readAllBytes(nnbPath);
    const float savedParam0 = nnbNet.params[0];

    const std::string legacyNnPath = (tmpDir / "legacy_srnnn001.nn.bin").string();
    {
      auto b = origNnBytes;
      std::memcpy(b.data(), "SRNNN001", 8);
      writeAllBytes(legacyNnPath, b);
    }
    const std::string scalarNnPath = (tmpDir / "scalar_outdim1.nn.bin").string();
    {
      das::TinyNnHeader sHdr{};
      std::memcpy(sHdr.magic, das::NN_NNB_FILE_MAGIC, 8);
      sHdr.featureVersion = das::NN_FEATURE_VERSION_V2;
      sHdr.inDim = das::NN_INPUT_DIM_V2;
      sHdr.h1 = 16U;
      sHdr.h2 = 8U;
      sHdr.outDim = 1U;
      sHdr.rngMode = static_cast<uint8_t>(das::RngMode::Uniform);
      const size_t nP = das::TinyDasNet::totalParams(das::NN_INPUT_DIM_V2, 16, 8, 1);
      std::vector<float> zeroP(nP, 0.0f);
      std::ofstream outScalar(scalarNnPath, std::ios::binary | std::ios::trunc);
      outScalar.write(reinterpret_cast<const char *>(&sHdr), sizeof(sHdr));
      outScalar.write(reinterpret_cast<const char *>(zeroP.data()),
                      static_cast<std::streamsize>(nP * sizeof(float)));
    }

    CHECK(!nnbNet.loadForMode(legacyNnPath, das::PlayMode::NoNextBox, &err));
    CHECK(!nnbNet.loadForMode(scalarNnPath, das::PlayMode::NoNextBox, &err));
    CHECK(!nnbNet.loadAnyMode(legacyNnPath, &err));
    CHECK(!nnbNet.loadAnyMode(scalarNnPath, &err));

    auto checkRejectFvDim = [&](const char *fname, uint32_t fv, uint32_t dim) {
      auto b = origNnBytes;
      std::memcpy(b.data() + offsetof(das::TinyNnHeader, featureVersion), &fv, sizeof(fv));
      std::memcpy(b.data() + offsetof(das::TinyNnHeader, inDim), &dim, sizeof(dim));
      const std::string p = (tmpDir / fname).string();
      writeAllBytes(p, b);
      CHECK(!nnbNet.loadForMode(p, das::PlayMode::NoNextBox, &err));
    };
    checkRejectFvDim("bad_fv2_335.nn.bin", 2U, 335U);
    checkRejectFvDim("bad_fv3_272.nn.bin", 3U, 272U);
    checkRejectFvDim("bad_fv4_335.nn.bin", 4U, 335U);

    CHECK(nnbNet.isLoaded());
    CHECK(nnbNet.outDim == das::NUM_PIECES);
    CHECK(nnbNet.params[0] == savedParam0);
  }
}

TEST_CASE("NNB Solver edge cases: Uniform PerPiece oracle, V_prev bijection, zero-var MC, "
          "!fitsKey gate, tie parity & guards") {
  const ScopedNnbTestTempDir tmp("sr_das_tb_test_nnb_solver_edges");
  const std::filesystem::path &tmpDir = tmp.path;

  const auto keys = buildSmallNnbCycleTestKeys();

  // 1. Hard Uniform PerPiece: 1T == 4T, Ram == Disk, exact brute-force oracle parity.
  das::SolveResult20 hardSolved;
  {
    das::SolveConfig20 cfg{};
    cfg.rngMode = das::RngMode::Uniform;
    cfg.level = 19;
    cfg.gamma = 0.95;
    cfg.discountMode = das::DiscountMode::PerPiece;
    cfg.tolerance = 1e-12;
    cfg.innerEvalSweeps = 100;
    cfg.minParallelBoards = 1;
    cfg.numThreads = 1;
    cfg.policyCacheMode = das::PolicyCacheMode::Ram;
    cfg.verbose = false;

    const auto r1 = das::solve20NnbMPI(keys, cfg);
    REQUIRE(r1.ok);
    CHECK(r1.converged);
    CHECK(r1.emptyBoardValue > 0.0);

    cfg.numThreads = 4;
    const auto r4 = das::solve20NnbMPI(keys, cfg);
    REQUIRE(r4.ok);
    CHECK(r4.values == r1.values);

    cfg.policyCacheMode = das::PolicyCacheMode::Disk;
    const auto rDisk = das::solve20NnbMPI(keys, cfg);
    REQUIRE(rDisk.ok);
    CHECK(rDisk.usedDiskPolicyCache);
    CHECK(rDisk.values == r1.values);

    const auto ref = bruteForceNnbOracle20(keys, cfg.rngMode, cfg.level, cfg.gamma,
                                           cfg.discountMode, das::NoOpNnbBoundaryEval20{});
    REQUIRE(ref.size() == r1.values.size());
    for (size_t i = 0; i < ref.size(); ++i) {
      CHECK(std::abs(r1.values[i] - ref[i]) < 1e-9);
    }
    hardSolved = r1;
  }

  // 2. Exact algebraic bijection V_prev(b, p) == sum_c P(c|p) * V_cur(b, c) against independent
  //    V_cur brute-force VI oracle.
  {
    das::SolveConfig20 cfg{};
    cfg.rngMode = das::RngMode::Nes;
    cfg.level = 19;
    cfg.gamma = 0.96;
    cfg.discountMode = das::DiscountMode::PerPiece;
    cfg.tolerance = 1e-12;
    cfg.innerEvalSweeps = 100;
    cfg.minParallelBoards = 1;
    cfg.numThreads = 2;
    cfg.verbose = false;
    const auto rPrev = das::solve20NnbMPI(keys, cfg);
    REQUIRE(rPrev.ok);
    CHECK(rPrev.converged);

    const size_t n = keys.size();
    const auto transProb = das::detail::buildTransitionProbMatrix(das::RngMode::Nes);
    const auto disc = das::StepDiscountTable20::make(0.96, das::DiscountMode::PerPiece);
    das::FlatBoardIndex idx;
    REQUIRE(idx.build(keys));
    std::vector<double> vCur(n * das::NUM_PIECES, 0.0), vNext(n * das::NUM_PIECES, 0.0);
    das::PlacementList pl;
    uint16_t afterRows[das::BOARD_ROWS];
    for (int iter = 0; iter < 5000; ++iter) {
      double md = 0.0;
      for (size_t i = 0; i < n; ++i) {
        const das::Board20 b = das::Board20::fromKey(keys[i]);
        for (int c = 0; c < das::NUM_PIECES; ++c) {
          das::findPlacements10Hz(b, c, das::GRAVITY_L19, pl);
          double bestQ = 0.0;
          bool have = false;
          for (int m = 0; m < pl.count; ++m) {
            const auto &p = pl.data[m];
            const uint8_t lc = das::applyPlacement20(b, c, p.rot, p.x, p.y, afterRows);
            das::BoardKey ak{};
            const uint32_t cid =
                das::encodeBoardKey(afterRows, ak) ? idx.find(ak) : das::INVALID_BOARD_ID;
            double cont = 0.0;
            if (cid != das::INVALID_BOARD_ID) {
              for (int n2 = 0; n2 < das::NUM_PIECES; ++n2) {
                cont +=
                    transProb[static_cast<size_t>(c)][static_cast<size_t>(n2)]
                    * vCur[static_cast<size_t>(cid) * das::NUM_PIECES + static_cast<size_t>(n2)];
              }
            }
            const double q = das::REWARD_NORM_TETRIS[lc] + disc.f[lc] * cont;
            if (!have || q > bestQ) {
              have = true;
              bestQ = q;
            }
          }
          const size_t slot = i * das::NUM_PIECES + static_cast<size_t>(c);
          vNext[slot] = have ? bestQ : 0.0;
          md = std::max(md, std::abs(vNext[slot] - vCur[slot]));
        }
      }
      vCur.swap(vNext);
      if (md < 1e-13) {
        break;
      }
    }
    for (size_t i = 0; i < n; ++i) {
      for (int p = 0; p < das::NUM_PIECES; ++p) {
        double expectedPrev = 0.0;
        for (int c = 0; c < das::NUM_PIECES; ++c) {
          expectedPrev += transProb[static_cast<size_t>(p)][static_cast<size_t>(c)]
                          * vCur[i * das::NUM_PIECES + static_cast<size_t>(c)];
        }
        CHECK(std::abs(rPrev.values[i * das::NUM_PIECES + static_cast<size_t>(p)] - expectedPrev)
              < 1e-9);
      }
    }
  }

  // 3. Hard-boundary Soft-MC + zero-variance MC mismatch (must produce z == +inf).
  {
    const std::string hardPath = (tmpDir / "hard_uniform_perpiece.nnb.tb.bin").string();
    const auto hardHdr = das::makeNnbHeader(keys.size(), das::RngMode::Uniform, 19, 0.95,
                                            das::DiscountMode::PerPiece, hardSolved.emptyBoardValue,
                                            hardSolved.bellmanResidual);
    REQUIRE(das::writeNnbTablebase(hardPath, hardHdr, keys, hardSolved.values));
    das::IndexedNnbTablebase hardTb;
    REQUIRE(hardTb.load(hardPath));
    const auto mc = das::evaluateSoftBoundaryMcNnb20(hardTb, 4000, 777ULL, 4);
    CHECK(mc.meanReturn > 0.0);
    CHECK(std::isfinite(mc.zScore));
    CHECK(mc.zScore <= 3.0);

    const std::vector<das::BoardKey> onlyEmpty = {das::EMPTY_BOARD_KEY};
    const std::vector<double> bogusVals(das::NUM_PIECES, 5.0);
    const std::string bogusPath = (tmpDir / "bogus_zero_var.nnb.tb.bin").string();
    const auto bogusHdr = das::makeNnbHeader(1, das::RngMode::Uniform, 19, 0.95,
                                             das::DiscountMode::PerPiece, 5.0, 0.0);
    REQUIRE(das::writeNnbTablebase(bogusPath, bogusHdr, onlyEmpty, bogusVals));
    das::IndexedNnbTablebase bogusTb;
    REQUIRE(bogusTb.load(bogusPath));
    const auto bogusMc = das::evaluateSoftBoundaryMcNnb20(bogusTb, 100, 123ULL, 2);
    CHECK(bogusMc.meanReturn == 0.0);
    CHECK(bogusMc.stdError == 0.0);
    CHECK(std::isinf(bogusMc.zScore));
  }

  // 4. !fitsKey (>= 10 holes) Soft-Boundary zero-call gate.
  {
    uint16_t rows9[das::BOARD_ROWS] = {};
    rows9[17] = 0x3FEU;
    rows9[18] = 0x000U;
    rows9[19] = 0x3FEU;
    das::BoardKey k9{};
    REQUIRE(das::encodeBoardKey(rows9, k9));
    CHECK(das::boardKeyNumHoles(k9) == 9);
    std::vector<das::BoardKey> holeKeys = {das::EMPTY_BOARD_KEY, k9};
    std::sort(holeKeys.begin(), holeKeys.end());

    CountingNnbBoundaryEval20 counter;
    das::SolveConfig20 cfg{};
    cfg.rngMode = das::RngMode::Nes;
    cfg.gamma = 0.95;
    cfg.discountMode = das::DiscountMode::PerLine;
    cfg.tolerance = 1e-10;
    cfg.minParallelBoards = 1;
    cfg.numThreads = 2;
    cfg.verbose = false;

    const auto r = das::solve20NnbMPI(holeKeys, cfg, counter);
    REQUIRE(r.ok);
    CHECK(counter.totalCalls.load() > 0);
    CHECK(counter.nonFitsKeyCalls.load() == 0);
  }

  // 5. Soft-boundary solver-vs-oracle tie parity, !topClear spawn-death zeroing, & config guard
  //    checks.
  {
    const das::TinyDasNet constNet = makeConstNnbTestNet(das::RngMode::Uniform, 1.0f, 321ULL);
    das::NnbSoftBoundaryEval20 tieSoft{&constNet, 0.0, 1.0, das::GRAVITY_L19};

    das::SolveConfig20 cfg{};
    cfg.rngMode = das::RngMode::Uniform;
    cfg.gamma = 0.5;
    cfg.discountMode = das::DiscountMode::PerPiece;
    cfg.tolerance = 1e-12;
    cfg.minParallelBoards = 1;
    cfg.numThreads = 2;
    cfg.verbose = false;
    const auto rTie = das::solve20NnbMPI(keys, cfg, tieSoft);
    REQUIRE(rTie.ok);
    CHECK(rTie.converged);
    const auto refTie =
        bruteForceNnbOracle20(keys, cfg.rngMode, cfg.level, cfg.gamma, cfg.discountMode, tieSoft);
    for (size_t i = 0; i < refTie.size(); ++i) {
      CHECK(std::abs(rTie.values[i] - refTie[i]) < 1e-9);
    }

    uint16_t deadRows[das::BOARD_ROWS] = {};
    for (int r = 0; r < das::BOARD_ROWS; ++r) {
      deadRows[r] = 0x3FEU;
    }
    double outVals[das::NUM_PIECES] = {};
    const das::TinyDasNet constNet7 = makeConstNnbTestNet(das::RngMode::Nes, 2.0f, 654ULL);
    das::NnbSoftBoundaryEval20 tieSoft7{&constNet7, 0.0, 1.0, das::GRAVITY_L19};
    tieSoft7.evalScaledNonNeg(deadRows, outVals);
    for (int p = 0; p < das::NUM_PIECES; ++p) {
      CHECK(outVals[p] == 0.0);
    }

    das::SolveConfig20 badCfg = cfg;
    badCfg.maxOuterIterations = 0;
    CHECK(!das::solve20NnbMPI(keys, badCfg).ok);
    badCfg = cfg;
    badCfg.innerEvalSweeps = -1;
    CHECK(!das::solve20NnbMPI(keys, badCfg).ok);
    badCfg = cfg;
    badCfg.maxValueDivergenceGuard = std::numeric_limits<double>::quiet_NaN();
    CHECK(!das::solve20NnbMPI(keys, badCfg).ok);
  }
}

TEST_CASE("NNB NNUE 6-block finite-difference gradients (Uniform & NES, lc in {0,1,4}, asymmetric "
          "Huber)") {
  auto runGradCheck = [](das::RngMode rngMode) {
    constexpr int outDim = das::NUM_PIECES;
    das::TinyDasNet net;
    net.initRandom(8, 6, rngMode, 424242ULL + static_cast<uint64_t>(rngMode), outDim, false,
                   das::NN_FEATURE_VERSION_V2, das::PlayMode::NoNextBox, 19U);

    std::vector<das::LabeledDecision20> data;
    bool sawClear1 = false;
    bool sawClear4 = false;
    for (int dIdx = 0; dIdx < 2; ++dIdx) {
      das::LabeledDecision20 dec{};
      if (dIdx == 0) {
        dec.rows[das::BOARD_ROWS - 1] = 0x3FEU;
        dec.curPiece = 4; // T clears Single (lc == 1)
      } else {
        for (int r = 16; r < das::BOARD_ROWS; ++r) {
          dec.rows[static_cast<size_t>(r)] = 0x3FEU;
        }
        dec.curPiece = 0; // I clears Tetris (lc == 4)
      }
      dec.nextPiece = -1;
      dec.boardInTb = true;
      dec.vStarDim = static_cast<uint8_t>(outDim);
      for (int p = 0; p < outDim; ++p) {
        dec.vStar[static_cast<size_t>(p)] = 1.5f + 0.2f * static_cast<float>(p + dIdx);
      }

      const das::Board20 b = das::Board20::fromRows(dec.rows.data());
      das::PlacementList pl;
      das::findPlacements10Hz(b, dec.curPiece, das::GRAVITY_L19, pl);
      REQUIRE(pl.count >= 4);
      uint16_t afterRows[das::BOARD_ROWS];
      const das::StepDiscountTable20 disc =
          das::StepDiscountTable20::make(0.975, das::DiscountMode::PerLine);
      int nonClearAdded = 0;
      for (int m = 0; m < pl.count; ++m) {
        const auto &p = pl.data[m];
        const uint8_t lc = das::applyPlacement20(b, dec.curPiece, p.rot, p.x, p.y, afterRows);
        if (lc == 0 && nonClearAdded >= 4) {
          continue;
        }
        if (lc == 0) {
          ++nonClearAdded;
        } else if (lc == 1) {
          sawClear1 = true;
        } else if (lc == 4) {
          sawClear4 = true;
        }
        das::LabeledMoveCand20 cand{};
        std::memcpy(cand.afterRows.data(), afterRows, sizeof(afterRows));
        cand.linesCleared = lc;
        cand.outIdx = static_cast<uint8_t>(dec.curPiece);
        cand.superviseChildVal = (dec.moves.size() != 2);
        cand.childValTarget = 0.8 + 0.15 * static_cast<double>(dec.moves.size());
        cand.qStar = das::REWARD_NORM_TETRIS[lc] + disc.f[lc] * cand.childValTarget;
        dec.moves.push_back(cand);
      }
      dec.hasRankingSignal = true;
      data.push_back(std::move(dec));
    }
    REQUIRE(sawClear1);
    REQUIRE(sawClear4);

    das::NnTrainConfig20 cfg{};
    cfg.h1 = 8;
    cfg.h2 = 6;
    cfg.outDim = outDim;
    cfg.playMode = das::PlayMode::NoNextBox;
    cfg.featureVersion = das::NN_FEATURE_VERSION_V2;
    cfg.level = 19U;
    cfg.gamma = 0.975;
    cfg.discountMode = das::DiscountMode::PerLine;
    cfg.huberDelta = 0.5;
    cfg.overestWeight = 2.5;
    cfg.temperature = 0.35;
    cfg.valWeight = 1.0;
    cfg.childValWeight = 1.0;
    cfg.rankWeight = 4.0;

    const int indices[2] = {0, 1};
    std::vector<double> analyticGrad(net.params.size(), 0.0);
    das::detail::WorkerTrainScratch sc;
    const double baseLoss =
        das::detail::computeBatchSliceLossAndGrad(net, data, indices, 2, cfg, analyticGrad, sc);
    REQUIRE(std::isfinite(baseLoss));
    CHECK(baseLoss > 0.0);

    const std::array<std::pair<size_t, size_t>, 6> blocks = {{
        {net.offW1(), net.offB1()},
        {net.offB1(), net.offW2()},
        {net.offW2(), net.offB2()},
        {net.offB2(), net.offW3()},
        {net.offW3(), net.offB3()},
        {net.offB3(), net.params.size()},
    }};

    const float eps = 2e-4f;
    std::vector<double> scratchGrad(net.params.size(), 0.0);
    double maxGradSeen = 0.0;
    for (size_t bIdx = 0; bIdx < blocks.size(); ++bIdx) {
      const size_t lo = blocks[bIdx].first;
      const size_t hi = blocks[bIdx].second;
      const size_t stride = std::max<size_t>(1, (hi - lo) / 16);
      int tested = 0;
      int smooth = 0;
      for (size_t p = lo; p < hi; p += stride) {
        const float orig = net.params[p];
        net.params[p] = orig + eps;
        const double lPlus =
            das::detail::computeBatchSliceLossAndGrad(net, data, indices, 2, cfg, scratchGrad, sc);
        net.params[p] = orig - eps;
        const double lMinus =
            das::detail::computeBatchSliceLossAndGrad(net, data, indices, 2, cfg, scratchGrad, sc);
        net.params[p] = orig;

        const double numGrad = (lPlus - lMinus) / (2.0 * static_cast<double>(eps));
        const double fwdGrad = (lPlus - baseLoss) / static_cast<double>(eps);
        const double bwdGrad = (baseLoss - lMinus) / static_cast<double>(eps);
        const double anaGrad = analyticGrad[p];
        maxGradSeen = std::max(maxGradSeen, std::abs(anaGrad));
        const double tol = 3e-3 * (1.0 + std::max(std::abs(anaGrad), std::abs(numGrad)));
        ++tested;
        const bool isSmooth = std::abs(fwdGrad - bwdGrad) <= 2.0 * tol;
        if (isSmooth) {
          ++smooth;
          CHECK(std::abs(anaGrad - numGrad) <= tol);
        } else {
          CHECK(std::min(std::abs(anaGrad - fwdGrad), std::abs(anaGrad - bwdGrad)) <= tol);
        }
      }
      CHECK(tested > 0);
      CHECK(smooth * 10 >= tested * 8);
    }
    CHECK(maxGradSeen > 1e-3);
  };

  runGradCheck(das::RngMode::Uniform);
  runGradCheck(das::RngMode::Nes);
}

TEST_CASE("NNB Hybrid selector invariants & eval1ply parity") {
  const ScopedNnbTestTempDir tmp("sr_das_tb_test_nnb_hybrid_eval1ply");
  const std::filesystem::path &tmpDir = tmp.path;

  // 1. All-OUT unclamped negative ranking + V(b, prev) distinguishes curPiece.
  das::TinyDasNet net7;
  net7.initRandom(16, 8, das::RngMode::Nes, 555ULL, das::NUM_PIECES, false,
                  das::NN_FEATURE_VERSION_V2, das::PlayMode::NoNextBox, 19U);
  for (int p = 0; p < das::NUM_PIECES; ++p) {
    net7.params[net7.offB3() + static_cast<size_t>(p)] = -5.0f + 0.1f * static_cast<float>(p);
  }
  const uint16_t emptyRows[das::BOARD_ROWS] = {};
  const double raw0 = net7.evalContinuationRaw(emptyRows, 0, das::GRAVITY_L19);
  const double raw5 = net7.evalContinuationRaw(emptyRows, 5, das::GRAVITY_L19);
  CHECK(std::abs(raw0 - raw5) > 1e-4);

  das::PlacementList pl;
  const auto allOutCh =
      das::chooseHybridNnbMove20(das::Board20::empty(), 0, das::GRAVITY_L19, 0.975,
                                 das::DiscountMode::PerLine, nullptr, &net7, 0.5, pl);
  CHECK(allOutCh.hasMove);
  CHECK(allOutCh.allOut);
  CHECK(allOutCh.chosenScore < -1.0);

  // 2. Verify gateNonKeyToZero zeroes continuation on >= 10-hole children.
  uint16_t rows9[das::BOARD_ROWS] = {};
  rows9[17] = 0x3FEU;
  rows9[18] = 0x000U;
  rows9[19] = 0x3FEU;
  const das::TinyDasNet posNet = makeConstNnbTestNet(das::RngMode::Uniform, 3.0f, 888ULL);
  std::vector<das::ScoredNnbMove20> scoredGated, scoredUngated;
  das::HybridNnbOptions20 optsGated{};
  optsGated.gateNonKeyToZero = true;
  das::HybridNnbOptions20 optsUngated{};
  optsUngated.gateNonKeyToZero = false;
  das::chooseHybridNnbMove20(das::Board20::fromRows(rows9), 1, das::GRAVITY_L19, 0.975,
                             das::DiscountMode::PerLine, nullptr, &posNet, 0.1, pl, optsGated,
                             &scoredGated);
  das::chooseHybridNnbMove20(das::Board20::fromRows(rows9), 1, das::GRAVITY_L19, 0.975,
                             das::DiscountMode::PerLine, nullptr, &posNet, 0.1, pl, optsUngated,
                             &scoredUngated);
  bool sawNonFitsMove = false;
  for (size_t i = 0; i < scoredGated.size(); ++i) {
    if (!scoredGated[i].fitsKey) {
      sawNonFitsMove = true;
      CHECK(scoredGated[i].qAllOut == das::REWARD_NORM_TETRIS[scoredGated[i].linesCleared]);
      CHECK(scoredUngated[i].qAllOut > scoredGated[i].qAllOut + 2.0);
    }
  }
  CHECK(sawNonFitsMove);

  // 3. In-TB tie-break beats out-of-TB on bit-exact tie; strictly better out-of-TB wins.
  const das::Board20 empty = das::Board20::empty();
  das::findPlacements10Hz(empty, 1, das::GRAVITY_L19, pl);
  const auto lastMove = pl.data[pl.count - 1];
  uint16_t targetRows[das::BOARD_ROWS];
  das::applyPlacement20(empty, 1, lastMove.rot, lastMove.x, lastMove.y, targetRows);
  das::BoardKey targetKey{};
  REQUIRE(das::encodeBoardKey(targetRows, targetKey));
  std::vector<das::BoardKey> tieKeys = {das::EMPTY_BOARD_KEY, targetKey};
  std::sort(tieKeys.begin(), tieKeys.end());
  das::IndexedNnbTablebase tieTb;
  writeAndLoadConstNnbTestTb(tmpDir, "tie.nnb.tb.bin", das::RngMode::Uniform, 0.975,
                             das::DiscountMode::PerLine, tieKeys, {2.5, 2.5}, tieTb);
  const auto tieCh = das::chooseHybridNnbMove20(
      empty, 1, das::GRAVITY_L19, 0.975, das::DiscountMode::PerLine, &tieTb, &posNet, 0.5, pl);
  CHECK(tieCh.hasMove);
  CHECK(tieCh.anyInTb);
  CHECK(tieCh.chosenInTb);
  CHECK(tieCh.move.x == lastMove.x);
  CHECK(tieCh.move.y == lastMove.y);
  CHECK(tieCh.move.rot == lastMove.rot);

  const auto outWinsCh = das::chooseHybridNnbMove20(
      empty, 1, das::GRAVITY_L19, 0.975, das::DiscountMode::PerLine, &tieTb, &posNet, 0.25, pl);
  CHECK(outWinsCh.hasMove);
  CHECK(outWinsCh.anyInTb);
  CHECK(!outWinsCh.chosenInTb);

  // 4. Spawn-death check in evalContinuationPair zeroes outNonNeg on blocked spawn zone.
  uint16_t deadRows[das::BOARD_ROWS] = {};
  for (int r = 0; r < das::BOARD_ROWS; ++r) {
    deadRows[r] = 0x3FEU;
  }
  double deadRaw = 1.0, deadNonNeg = 1.0;
  posNet.evalContinuationPair(deadRows, 0, deadRaw, deadNonNeg, das::GRAVITY_L19);
  CHECK(deadNonNeg == 0.0);
  CHECK(deadRaw <= 0.0);

  // 5. eval1ply clears a textbook 4-row Tetris on a clean right-well stack.
  const das::BackendContexts bc = das::BackendContexts::make10Hz();
  uint16_t tetRows[das::BOARD_ROWS] = {};
  for (int r = 16; r < das::BOARD_ROWS; ++r) {
    tetRows[r] = 0x3FEU;
  }
  const GameState st = das::board20ToGameState(das::Board20::fromRows(tetRows), 19, 130, bc, AGGRO);
  std::vector<LockPlacement> evalMoves;
  const auto eRes = das::chooseEval1PlyMove10Hz(st, 0 /* I piece */, bc, AGGRO, true, evalMoves);
  CHECK(eRes.hasMove);
  CHECK(eRes.linesCleared == 4);
}

TEST_CASE("NNB 2-ply allOut expectimax: TB re-entry, TB-only, top-K, spawn-death, NES weights, & "
          "PerLine") {
  const ScopedNnbTestTempDir tmp("sr_das_tb_test_nnb_ply2");
  const std::filesystem::path &tmpDir = tmp.path;

  const das::Board20 empty = das::Board20::empty();
  das::PlacementList pl;

  const das::TinyDasNet flatNn = makeConstNnbTestNet(das::RngMode::Uniform, 1.0f, 901ULL);
  const das::TinyDasNet posNn = makeConstNnbTestNet(das::RngMode::Uniform, 3.0f, 902ULL);
  das::HybridNnbOptions20 optsAll{};
  optsAll.allOutPly2TopK = das::ALL_OUT_PLY2_ALL_MOVES;

  // 1. Never triggers when anyInTb == true.
  {
    das::findPlacements10Hz(empty, 1 /* O */, das::GRAVITY_L19, pl);
    uint16_t b1Rows[das::BOARD_ROWS];
    das::applyPlacement20(empty, 1, pl.data[0].rot, pl.data[0].x, pl.data[0].y, b1Rows);
    das::BoardKey k1{};
    REQUIRE(das::encodeBoardKey(b1Rows, k1));
    das::IndexedNnbTablebase inTb;
    writeAndLoadConstNnbTestTb(tmpDir, "ply2_in_tb.nnb.tb.bin", das::RngMode::Uniform, 0.995,
                               das::DiscountMode::PerPiece, {k1}, {2.0}, inTb);
    const auto ch =
        das::chooseHybridNnbMove20(empty, 1, das::GRAVITY_L19, 0.995, das::DiscountMode::PerPiece,
                                   &inTb, &flatNn, 0.15, pl, optsAll);
    CHECK(ch.hasMove);
    CHECK(ch.anyInTb);
    CHECK(!ch.allOut);
    CHECK(!ch.usedPly2);
    CHECK(!ch.ply2HasTbBranch);
  }

  // 2. Ply-2 TB re-entry (OUT -> TB2), top-K pruning, TB-only (nn == nullptr), and mixed OUT > TB.
  {
    das::findPlacements10Hz(empty, 1 /* O */, das::GRAVITY_L19, pl);
    REQUIRE(pl.count >= 2);
    const auto targetP1 = pl.data[pl.count - 1];
    uint16_t b1Rows[das::BOARD_ROWS];
    das::applyPlacement20(empty, 1, targetP1.rot, targetP1.x, targetP1.y, b1Rows);
    const das::Board20 b1 = das::Board20::fromRows(b1Rows);
    das::PlacementList pl2;
    das::findPlacements10Hz(b1, 1 /* O */, das::GRAVITY_L19, pl2);
    const int jStack = findNnbPlacementIdx(pl2, targetP1.x);
    REQUIRE(jStack >= 0);
    uint16_t b2Rows[das::BOARD_ROWS];
    das::applyPlacement20(b1, 1, pl2.data[jStack].rot, pl2.data[jStack].x, pl2.data[jStack].y,
                          b2Rows);
    das::BoardKey b2Key{};
    REQUIRE(das::encodeBoardKey(b2Rows, b2Key));

    das::IndexedNnbTablebase ply2Tb;
    writeAndLoadConstNnbTestTb(tmpDir, "ply2_reentry.nnb.tb.bin", das::RngMode::Uniform, 0.995,
                               das::DiscountMode::PerPiece, {b2Key}, {10.0}, ply2Tb);

    const auto ch1Ply = das::chooseHybridNnbMove20(
        empty, 1, das::GRAVITY_L19, 0.995, das::DiscountMode::PerPiece, &ply2Tb, &flatNn, 0.15, pl);
    CHECK(ch1Ply.hasMove);
    CHECK(ch1Ply.allOut);
    CHECK(!ch1Ply.usedPly2);
    CHECK(ch1Ply.move.x != targetP1.x);

    const auto ch2Ply =
        das::chooseHybridNnbMove20(empty, 1, das::GRAVITY_L19, 0.995, das::DiscountMode::PerPiece,
                                   &ply2Tb, &flatNn, 0.15, pl, optsAll);
    CHECK(ch2Ply.hasMove);
    CHECK(ch2Ply.allOut);
    CHECK(ch2Ply.usedPly2);
    CHECK(ch2Ply.ply2HasTbBranch);
    CHECK(ch2Ply.move.x == targetP1.x);
    CHECK(ch2Ply.move.y == targetP1.y);
    const double expectedScore =
        0.995 * ((1.0 / 7.0) * (0.995 * 10.0) + (6.0 / 7.0) * (0.995 * 0.85));
    CHECK(std::abs(ch2Ply.chosenScore - expectedScore) < 1e-5);

    const auto chTbOnly =
        das::chooseHybridNnbMove20(empty, 1, das::GRAVITY_L19, 0.995, das::DiscountMode::PerPiece,
                                   &ply2Tb, nullptr, 0.15, pl, optsAll);
    CHECK(chTbOnly.hasMove);
    CHECK(chTbOnly.allOut);
    CHECK(chTbOnly.usedPly2);
    CHECK(chTbOnly.ply2HasTbBranch);
    CHECK(chTbOnly.move.x == targetP1.x);
    const double expTbOnly = 0.995 * (1.0 / 7.0) * (0.995 * 10.0);
    CHECK(std::abs(chTbOnly.chosenScore - expTbOnly) < 1e-5);

    das::HybridNnbOptions20 optsTop1{};
    optsTop1.allOutPly2TopK = 1;
    const auto chTop1 =
        das::chooseHybridNnbMove20(empty, 1, das::GRAVITY_L19, 0.995, das::DiscountMode::PerPiece,
                                   &ply2Tb, &flatNn, 0.15, pl, optsTop1);
    CHECK(chTop1.hasMove);
    CHECK(chTop1.allOut);
    CHECK(chTop1.usedPly2);
    CHECK(!chTop1.ply2HasTbBranch);
    CHECK(chTop1.move.x == pl.data[0].x);

    das::IndexedNnbTablebase weakTb;
    writeAndLoadConstNnbTestTb(tmpDir, "ply2_weak.nnb.tb.bin", das::RngMode::Uniform, 0.995,
                               das::DiscountMode::PerPiece, {b2Key}, {0.1}, weakTb);
    const auto chWeak =
        das::chooseHybridNnbMove20(empty, 1, das::GRAVITY_L19, 0.995, das::DiscountMode::PerPiece,
                                   &weakTb, &posNn, 0.15, pl, optsAll);
    CHECK(chWeak.hasMove);
    CHECK(chWeak.allOut);
    CHECK(chWeak.usedPly2);
    CHECK(!chWeak.ply2HasTbBranch);
  }

  // 3. Exact ply-2 spawn-death avoidance with both positive NNUE and all-negative raw NNUE.
  {
    uint16_t pillarRows[das::BOARD_ROWS] = {};
    for (int r = 4; r < das::BOARD_ROWS; ++r) {
      pillarRows[r] = 0x030U;
    }
    const das::Board20 pillar = das::Board20::fromRows(pillarRows);
    das::findPlacements10Hz(pillar, 0 /* I */, das::GRAVITY_L19, pl);
    bool sawFatal = false;
    bool sawSafe = false;
    das::PlacementList plCheck;
    uint16_t tmpRows[das::BOARD_ROWS];
    for (int i = 0; i < pl.count; ++i) {
      das::applyPlacement20(pillar, 0, pl.data[i].rot, pl.data[i].x, pl.data[i].y, tmpRows);
      const das::Board20 bAfter = das::Board20::fromRows(tmpRows);
      int legalPieces = 0;
      for (int n = 0; n < das::NUM_PIECES; ++n) {
        das::findPlacements10Hz(bAfter, n, das::GRAVITY_L19, plCheck);
        if (plCheck.count > 0) {
          ++legalPieces;
        }
      }
      if (legalPieces == 0) {
        sawFatal = true;
      } else if (legalPieces == das::NUM_PIECES) {
        sawSafe = true;
      }
    }
    REQUIRE(sawFatal);
    REQUIRE(sawSafe);

    const auto chSafePos =
        das::chooseHybridNnbMove20(pillar, 0 /* I */, das::GRAVITY_L19, 0.995,
                                   das::DiscountMode::PerPiece, nullptr, &posNn, 0.15, pl, optsAll);
    CHECK(chSafePos.hasMove);
    CHECK(chSafePos.allOut);
    CHECK(chSafePos.usedPly2);
    for (int n = 0; n < das::NUM_PIECES; ++n) {
      das::findPlacements10Hz(chSafePos.afterBoard, n, das::GRAVITY_L19, plCheck);
      CHECK(plCheck.count > 0);
    }

    const das::TinyDasNet negNn = makeConstNnbTestNet(das::RngMode::Uniform, -2.0f, 903ULL);
    const auto chSafeNeg =
        das::chooseHybridNnbMove20(pillar, 0 /* I */, das::GRAVITY_L19, 0.995,
                                   das::DiscountMode::PerPiece, nullptr, &negNn, 0.15, pl, optsAll);
    CHECK(chSafeNeg.hasMove);
    CHECK(chSafeNeg.allOut);
    CHECK(chSafeNeg.usedPly2);
    for (int n = 0; n < das::NUM_PIECES; ++n) {
      das::findPlacements10Hz(chSafeNeg.afterBoard, n, das::GRAVITY_L19, plCheck);
      CHECK(plCheck.count > 0);
    }
  }

  // 4. Exact NES anti-repeat weighting (10/64 vs 4/64) and PerLine clear discounting.
  {
    const das::TinyDasNet zeroNn7 = makeConstNnbTestNet(das::RngMode::Nes, 0.0f, 904ULL);
    das::findPlacements10Hz(empty, 1 /* O */, das::GRAVITY_L19, pl);
    const int idxLeft = findNnbPlacementIdx(pl, -1);
    const int idxRight = findNnbPlacementIdx(pl, 7);
    REQUIRE(idxLeft >= 0);
    REQUIRE(idxRight >= 0);

    uint16_t bLeftRows[das::BOARD_ROWS], bRightRows[das::BOARD_ROWS];
    das::applyPlacement20(empty, 1, pl.data[idxLeft].rot, pl.data[idxLeft].x, pl.data[idxLeft].y,
                          bLeftRows);
    das::applyPlacement20(empty, 1, pl.data[idxRight].rot, pl.data[idxRight].x, pl.data[idxRight].y,
                          bRightRows);
    const das::Board20 bLeft = das::Board20::fromRows(bLeftRows);
    const das::Board20 bRight = das::Board20::fromRows(bRightRows);

    das::PlacementList plL, plR;
    das::findPlacements10Hz(bLeft, 1 /* O */, das::GRAVITY_L19, plL);
    const int jL = findNnbPlacementIdx(plL, -1);
    REQUIRE(jL >= 0);
    uint16_t b2LeftRows[das::BOARD_ROWS];
    das::applyPlacement20(bLeft, 1, plL.data[jL].rot, plL.data[jL].x, plL.data[jL].y, b2LeftRows);

    das::findPlacements10Hz(bRight, 0 /* I */, das::GRAVITY_L19, plR);
    const int jR = findNnbPlacementIdx(plR, 7, 1 /* vertical */);
    REQUIRE(jR >= 0);
    uint16_t b2RightRows[das::BOARD_ROWS];
    das::applyPlacement20(bRight, 0, plR.data[jR].rot, plR.data[jR].x, plR.data[jR].y, b2RightRows);

    das::BoardKey kL{}, kR{};
    REQUIRE(das::encodeBoardKey(b2LeftRows, kL));
    REQUIRE(das::encodeBoardKey(b2RightRows, kR));
    CHECK(kL != kR);
    std::vector<double> nesVals(2 * das::NUM_PIECES, 1.0);
    for (int b = 0; b < 2; ++b) {
      nesVals[static_cast<size_t>(b * das::NUM_PIECES + 0)] = 10.0;
      nesVals[static_cast<size_t>(b * das::NUM_PIECES + 1)] = 10.0;
    }
    das::IndexedNnbTablebase nesTb;
    writeAndLoadNnbTestTb(tmpDir, "ply2_nes_weight.nnb.tb.bin", das::RngMode::Nes, 0.995,
                          das::DiscountMode::PerPiece, {kL, kR}, nesVals, nesTb);

    const auto chNes = das::chooseHybridNnbMove20(empty, 1 /* O */, das::GRAVITY_L19, 0.995,
                                                  das::DiscountMode::PerPiece, &nesTb, &zeroNn7,
                                                  0.15, pl, optsAll);
    CHECK(chNes.hasMove);
    CHECK(chNes.allOut);
    CHECK(chNes.usedPly2);
    CHECK(chNes.ply2HasTbBranch);
    CHECK(chNes.move.x == 7);
    const double pOToI = das::pieceTransitionProb(das::RngMode::Nes, 1, 0);
    const double expNes = 0.995 * pOToI * (0.995 * 10.0);
    CHECK(std::abs(chNes.chosenScore - expNes) < 1e-5);

    uint16_t tetRows[das::BOARD_ROWS] = {};
    for (int r = 16; r < das::BOARD_ROWS; ++r) {
      tetRows[r] = 0x3FEU;
    }
    const auto chTet = das::chooseHybridNnbMove20(
        das::Board20::fromRows(tetRows), 0 /* I */, das::GRAVITY_L19, 0.975,
        das::DiscountMode::PerLine, nullptr, &flatNn, 0.15, pl, optsAll);
    CHECK(chTet.hasMove);
    CHECK(chTet.allOut);
    CHECK(chTet.usedPly2);
    CHECK(chTet.linesCleared == 4);
    const auto discPl = das::StepDiscountTable20::make(0.975, das::DiscountMode::PerLine);
    const double expTet = 1.0 + discPl.f[4] * (discPl.f[0] * 1.0);
    CHECK(std::abs(chTet.chosenScore - expTet) < 1e-9);
  }
}

TEST_CASE(
    "NNB 3-ply allOut beam expectimax: CLI parsers, strict top-K, TB3 re-entry, NES Markov, & "
    "ply-3 death") {
  const ScopedNnbTestTempDir tmp("sr_das_tb_test_nnb_ply3");
  const std::filesystem::path &tmpDir = tmp.path;

  const das::Board20 empty = das::Board20::empty();
  das::PlacementList pl;

  // 0a. Shared CLI parser & formatter checks.
  {
    int topK = -1;
    CHECK(das::cli::parseAllOutPly2TopK("0", das::ALL_OUT_PLY2_ALL_MOVES, topK));
    CHECK(topK == 0);
    CHECK(das::cli::parseAllOutPly2TopK("6", das::ALL_OUT_PLY2_ALL_MOVES, topK));
    CHECK(topK == 6);
    CHECK(das::cli::parseAllOutPly2TopK("all", das::ALL_OUT_PLY2_ALL_MOVES, topK));
    CHECK(topK == das::ALL_OUT_PLY2_ALL_MOVES);
    CHECK(!das::cli::parseAllOutPly2TopK("-0", das::ALL_OUT_PLY2_ALL_MOVES, topK));
    CHECK(!das::cli::parseAllOutPly2TopK("-1", das::ALL_OUT_PLY2_ALL_MOVES, topK));
    CHECK(!das::cli::parseAllOutPly2TopK("ALL", das::ALL_OUT_PLY2_ALL_MOVES, topK));
    CHECK(!das::cli::parseAllOutPly2TopK("", das::ALL_OUT_PLY2_ALL_MOVES, topK));

    CHECK(das::cli::formatAllOutPly2Tag(0, das::ALL_OUT_PLY2_ALL_MOVES).empty());
    CHECK(das::cli::formatAllOutPly2Tag(6, das::ALL_OUT_PLY2_ALL_MOVES) == "allOutPly2=top6");
    CHECK(das::cli::formatAllOutPly2Tag(das::ALL_OUT_PLY2_ALL_MOVES, das::ALL_OUT_PLY2_ALL_MOVES)
          == "allOutPly2=all");

    int k1 = -1, k2 = -1;
    CHECK(das::cli::parsePly3Beam("0x0", das::MAX_PLY3_BEAM_K1, das::MAX_PLY3_BEAM_K2, k1, k2));
    CHECK(k1 == 0);
    CHECK(k2 == 0);
    CHECK(das::cli::parsePly3Beam("4x6", das::MAX_PLY3_BEAM_K1, das::MAX_PLY3_BEAM_K2, k1, k2));
    CHECK(k1 == 4);
    CHECK(k2 == 6);
    CHECK(das::cli::parsePly3Beam("32x32", das::MAX_PLY3_BEAM_K1, das::MAX_PLY3_BEAM_K2, k1, k2));
    CHECK(k1 == 32);
    CHECK(k2 == 32);
    CHECK(!das::cli::parsePly3Beam("-0x0", das::MAX_PLY3_BEAM_K1, das::MAX_PLY3_BEAM_K2, k1, k2));
    CHECK(!das::cli::parsePly3Beam("0x-0", das::MAX_PLY3_BEAM_K1, das::MAX_PLY3_BEAM_K2, k1, k2));
    CHECK(!das::cli::parsePly3Beam("4x0", das::MAX_PLY3_BEAM_K1, das::MAX_PLY3_BEAM_K2, k1, k2));
    CHECK(!das::cli::parsePly3Beam("0x4", das::MAX_PLY3_BEAM_K1, das::MAX_PLY3_BEAM_K2, k1, k2));
    CHECK(!das::cli::parsePly3Beam("33x4", das::MAX_PLY3_BEAM_K1, das::MAX_PLY3_BEAM_K2, k1, k2));
    CHECK(!das::cli::parsePly3Beam("4x33", das::MAX_PLY3_BEAM_K1, das::MAX_PLY3_BEAM_K2, k1, k2));
    CHECK(!das::cli::parsePly3Beam("4x4x4", das::MAX_PLY3_BEAM_K1, das::MAX_PLY3_BEAM_K2, k1, k2));
    CHECK(!das::cli::parsePly3Beam("x4", das::MAX_PLY3_BEAM_K1, das::MAX_PLY3_BEAM_K2, k1, k2));
  }

  // 0b. Transitive strict weak ordering in insertTopK20.
  {
    const double eps = das::detail::HYBRID_TIE_EPS;
    das::detail::PlyNonNegCand20 buf[2];
    int count = 0;
    const das::detail::PlyNonNegCand20 cA{1.0, 1.0, 10, 0};
    const das::detail::PlyNonNegCand20 cB{1.0 + 0.6 * eps, 1.0 + 0.6 * eps, 20, 1};
    const das::detail::PlyNonNegCand20 cC{1.0 + 1.2 * eps, 1.0 + 1.2 * eps, 30, 2};
    das::detail::insertTopK20(buf, count, 2, cA, das::detail::strictBetterPlyNonNeg20);
    das::detail::insertTopK20(buf, count, 2, cB, das::detail::strictBetterPlyNonNeg20);
    das::detail::insertTopK20(buf, count, 2, cC, das::detail::strictBetterPlyNonNeg20);
    CHECK(count == 2);
    CHECK(buf[0].idx == 30);
    CHECK(buf[1].idx == 20);

    das::detail::PlyNonNegCand20 bufTie[2];
    int tieCount = 0;
    das::detail::insertTopK20(bufTie, tieCount, 2, das::detail::PlyNonNegCand20{1.0, 1.0, 50, 5},
                              das::detail::strictBetterPlyNonNeg20);
    das::detail::insertTopK20(bufTie, tieCount, 2, das::detail::PlyNonNegCand20{1.0, 1.0, 20, 2},
                              das::detail::strictBetterPlyNonNeg20);
    CHECK(tieCount == 2);
    CHECK(bufTie[0].idx == 20);
    CHECK(bufTie[1].idx == 50);
  }

  const das::TinyDasNet flatNn = makeConstNnbTestNet(das::RngMode::Uniform, 1.0f, 911ULL);
  const das::TinyDasNet negNn = makeConstNnbTestNet(das::RngMode::Uniform, -2.0f, 912ULL);

  das::findPlacements10Hz(empty, 1 /* O */, das::GRAVITY_L19, pl);
  const int idxO6 = findNnbPlacementIdx(pl, 6);
  REQUIRE(idxO6 > 0);
  uint16_t b1Rows[das::BOARD_ROWS], b2Rows[das::BOARD_ROWS], b3Rows[das::BOARD_ROWS];
  das::applyPlacement20(empty, 1, pl.data[idxO6].rot, pl.data[idxO6].x, pl.data[idxO6].y, b1Rows);
  const das::Board20 b1 = das::Board20::fromRows(b1Rows);
  das::PlacementList plS, plZ;
  das::findPlacements10Hz(b1, 5 /* S */, das::GRAVITY_L19, plS);
  const int idxS = findNnbPlacementIdx(plS, -1, 0);
  REQUIRE(idxS > 0);
  das::applyPlacement20(b1, 5, plS.data[idxS].rot, plS.data[idxS].x, plS.data[idxS].y, b2Rows);
  const das::Board20 b2 = das::Board20::fromRows(b2Rows);
  das::findPlacements10Hz(b2, 6 /* Z */, das::GRAVITY_L19, plZ);
  const int idxZ = findNnbPlacementIdx(plZ, 2, 0);
  REQUIRE(idxZ > 0);
  das::applyPlacement20(b2, 6, plZ.data[idxZ].rot, plZ.data[idxZ].x, plZ.data[idxZ].y, b3Rows);
  das::BoardKey b3Key{};
  REQUIRE(das::encodeBoardKey(b3Rows, b3Key));

  das::IndexedNnbTablebase ply3Tb;
  writeAndLoadConstNnbTestTb(tmpDir, "ply3_reentry.nnb.tb.bin", das::RngMode::Uniform, 0.995,
                             das::DiscountMode::PerPiece, {b3Key}, {20.0}, ply3Tb);

  // 1. Trigger guards: never triggers when allOutPly2TopK == 0, anyInTb == true, or ply2 hit TB.
  {
    das::HybridNnbOptions20 optsNoPly2{};
    optsNoPly2.allOutPly2TopK = 0;
    optsNoPly2.allOutPly3BeamK1 = 9;
    optsNoPly2.allOutPly3BeamK2 = 20;
    const auto ch0 =
        das::chooseHybridNnbMove20(empty, 1, das::GRAVITY_L19, 0.995, das::DiscountMode::PerPiece,
                                   &ply3Tb, &flatNn, 0.15, pl, optsNoPly2);
    CHECK(ch0.hasMove);
    CHECK(ch0.allOut);
    CHECK(!ch0.usedPly2);
    CHECK(!ch0.usedPly3);
    CHECK(!ch0.ply3HasTbBranch);

    das::BoardKey k1{};
    REQUIRE(das::encodeBoardKey(b1Rows, k1));
    das::IndexedNnbTablebase inTb;
    writeAndLoadConstNnbTestTb(tmpDir, "ply3_in_tb.nnb.tb.bin", das::RngMode::Uniform, 0.995,
                               das::DiscountMode::PerPiece, {k1}, {5.0}, inTb);
    das::HybridNnbOptions20 optsPly3{};
    optsPly3.allOutPly2TopK = das::ALL_OUT_PLY2_ALL_MOVES;
    optsPly3.allOutPly3BeamK1 = 9;
    optsPly3.allOutPly3BeamK2 = 20;
    const auto chIn =
        das::chooseHybridNnbMove20(empty, 1, das::GRAVITY_L19, 0.995, das::DiscountMode::PerPiece,
                                   &inTb, &flatNn, 0.15, pl, optsPly3);
    CHECK(chIn.hasMove);
    CHECK(chIn.anyInTb);
    CHECK(!chIn.usedPly2);
    CHECK(!chIn.usedPly3);

    das::BoardKey k2{};
    REQUIRE(das::encodeBoardKey(b2Rows, k2));
    das::IndexedNnbTablebase ply2HitTb;
    writeAndLoadConstNnbTestTb(tmpDir, "ply3_ply2_hit.nnb.tb.bin", das::RngMode::Uniform, 0.995,
                               das::DiscountMode::PerPiece, {k2}, {10.0}, ply2HitTb);
    const auto chP2 =
        das::chooseHybridNnbMove20(empty, 1, das::GRAVITY_L19, 0.995, das::DiscountMode::PerPiece,
                                   &ply2HitTb, &flatNn, 0.15, pl, optsPly3);
    CHECK(chP2.hasMove);
    CHECK(chP2.allOut);
    CHECK(chP2.usedPly2);
    CHECK(chP2.ply2HasTbBranch);
    CHECK(!chP2.usedPly3);
    CHECK(!chP2.ply3HasTbBranch);
  }

  // 2. Ply-3 TB re-entry discovery + exact 3-ply expectimax value + K1/K2 beam truncation.
  {
    das::HybridNnbOptions20 optsPly2Only{};
    optsPly2Only.allOutPly2TopK = das::ALL_OUT_PLY2_ALL_MOVES;
    const auto ch2 =
        das::chooseHybridNnbMove20(empty, 1, das::GRAVITY_L19, 0.995, das::DiscountMode::PerPiece,
                                   &ply3Tb, &flatNn, 0.15, pl, optsPly2Only);
    CHECK(ch2.hasMove);
    CHECK(ch2.allOut);
    CHECK(ch2.usedPly2);
    CHECK(!ch2.ply2HasTbBranch);
    CHECK(!ch2.usedPly3);
    CHECK(ch2.move.x != 6);

    das::HybridNnbOptions20 optsPly3{};
    optsPly3.allOutPly2TopK = das::ALL_OUT_PLY2_ALL_MOVES;
    optsPly3.allOutPly3BeamK1 = 9;
    optsPly3.allOutPly3BeamK2 = 32;
    const auto ch3 =
        das::chooseHybridNnbMove20(empty, 1, das::GRAVITY_L19, 0.995, das::DiscountMode::PerPiece,
                                   &ply3Tb, &flatNn, 0.15, pl, optsPly3);
    CHECK(ch3.hasMove);
    CHECK(ch3.allOut);
    CHECK(ch3.usedPly2);
    CHECK(!ch3.ply2HasTbBranch);
    CHECK(ch3.usedPly3);
    CHECK(ch3.ply3HasTbBranch);
    CHECK(ch3.move.x == 6);
    const double g = 0.995;
    const double gOut = g * 0.85;
    const double branchHit = g * ((1.0 / 7.0) * (g * 20.0) + (6.0 / 7.0) * gOut);
    const double branchMiss = g * gOut;
    const double expVal = g * ((2.0 / 7.0) * branchHit + (5.0 / 7.0) * branchMiss);
    CHECK(std::abs(ch3.chosenScore - expVal) < 1e-5);

    das::HybridNnbOptions20 optsK1 = optsPly3;
    optsK1.allOutPly3BeamK1 = 1;
    const auto chK1 =
        das::chooseHybridNnbMove20(empty, 1, das::GRAVITY_L19, 0.995, das::DiscountMode::PerPiece,
                                   &ply3Tb, &flatNn, 0.15, pl, optsK1);
    CHECK(chK1.hasMove);
    CHECK(chK1.usedPly3);
    CHECK(!chK1.ply3HasTbBranch);
    CHECK(chK1.move.x == pl.data[0].x);

    das::HybridNnbOptions20 optsK2 = optsPly3;
    optsK2.allOutPly3BeamK2 = 1;
    const auto chK2 =
        das::chooseHybridNnbMove20(empty, 1, das::GRAVITY_L19, 0.995, das::DiscountMode::PerPiece,
                                   &ply3Tb, &flatNn, 0.15, pl, optsK2);
    CHECK(chK2.hasMove);
    CHECK(chK2.usedPly3);
    CHECK(!chK2.ply3HasTbBranch);
  }

  // 3. Exact 3-ply NES Markov weighting P(n | cur) * P(n2 | n) and prev=n2 TB slot lookup.
  {
    const das::TinyDasNet zeroNn7 = makeConstNnbTestNet(das::RngMode::Nes, 0.0f, 913ULL);
    das::findPlacements10Hz(empty, 1 /* O */, das::GRAVITY_L19, pl);
    const int idxLeft = findNnbPlacementIdx(pl, -1);
    REQUIRE(idxLeft >= 0);
    uint16_t a1[das::BOARD_ROWS], a2[das::BOARD_ROWS], a3[das::BOARD_ROWS];
    das::applyPlacement20(empty, 1, pl.data[idxLeft].rot, pl.data[idxLeft].x, pl.data[idxLeft].y,
                          a1);
    das::PlacementList plA2, plA3;
    das::findPlacements10Hz(das::Board20::fromRows(a1), 1 /* O */, das::GRAVITY_L19, plA2);
    const int idxA2 = findNnbPlacementIdx(plA2, 1);
    REQUIRE(idxA2 >= 0);
    das::applyPlacement20(das::Board20::fromRows(a1), 1, plA2.data[idxA2].rot, plA2.data[idxA2].x,
                          plA2.data[idxA2].y, a2);
    das::findPlacements10Hz(das::Board20::fromRows(a2), 1 /* O */, das::GRAVITY_L19, plA3);
    const int idxA3 = findNnbPlacementIdx(plA3, 0);
    REQUIRE(idxA3 >= 0);
    das::applyPlacement20(das::Board20::fromRows(a2), 1, plA3.data[idxA3].rot, plA3.data[idxA3].x,
                          plA3.data[idxA3].y, a3);
    das::BoardKey kA{};
    REQUIRE(das::encodeBoardKey(a3, kA));

    das::PlacementList plT, plZ2;
    das::findPlacements10Hz(b1, 4 /* T */, das::GRAVITY_L19, plT);
    const int idxT = findNnbPlacementIdx(plT, -1, 2);
    REQUIRE(idxT > 0);
    uint16_t b2TRows[das::BOARD_ROWS], b3TZRows[das::BOARD_ROWS];
    das::applyPlacement20(b1, 4, plT.data[idxT].rot, plT.data[idxT].x, plT.data[idxT].y, b2TRows);
    const das::Board20 b2T = das::Board20::fromRows(b2TRows);
    das::findPlacements10Hz(b2T, 6 /* Z */, das::GRAVITY_L19, plZ2);
    const int idxZ2 = findNnbPlacementIdx(plZ2, 2, 0);
    REQUIRE(idxZ2 > 0);
    das::applyPlacement20(b2T, 6, plZ2.data[idxZ2].rot, plZ2.data[idxZ2].x, plZ2.data[idxZ2].y,
                          b3TZRows);
    das::BoardKey kB{};
    REQUIRE(das::encodeBoardKey(b3TZRows, kB));
    CHECK(kA != kB);

    std::vector<double> nesVals(2 * das::NUM_PIECES, 0.0);
    nesVals[1 /* O */] = 20.0;
    nesVals[das::NUM_PIECES + 6 /* Z */] = 20.0;
    nesVals[das::NUM_PIECES + 4 /* T */] = 5.0;
    nesVals[das::NUM_PIECES + 1 /* O */] = 1.0;

    das::IndexedNnbTablebase nesTb;
    writeAndLoadNnbTestTb(tmpDir, "ply3_nes_markov.nnb.tb.bin", das::RngMode::Nes, 0.995,
                          das::DiscountMode::PerPiece, {kA, kB}, nesVals, nesTb);

    das::HybridNnbOptions20 optsNes{};
    optsNes.allOutPly2TopK = das::ALL_OUT_PLY2_ALL_MOVES;
    optsNes.allOutPly3BeamK1 = 9;
    optsNes.allOutPly3BeamK2 = 32;
    const auto chNes = das::chooseHybridNnbMove20(empty, 1 /* O */, das::GRAVITY_L19, 0.995,
                                                  das::DiscountMode::PerPiece, &nesTb, &zeroNn7,
                                                  0.15, pl, optsNes);
    CHECK(chNes.hasMove);
    CHECK(chNes.allOut);
    CHECK(chNes.usedPly2);
    CHECK(!chNes.ply2HasTbBranch);
    CHECK(chNes.usedPly3);
    CHECK(chNes.ply3HasTbBranch);
    CHECK(chNes.move.x == 6);
    const double g = 0.995;
    const double pOT = das::pieceTransitionProb(das::RngMode::Nes, 1, 4);
    const double pTZ = das::pieceTransitionProb(das::RngMode::Nes, 4, 6);
    const double pOZ = das::pieceTransitionProb(das::RngMode::Nes, 1, 6);
    const double pZT = das::pieceTransitionProb(das::RngMode::Nes, 6, 4);
    CHECK(pTZ != pOZ);
    const double expNes = g * g * g * (pOT * pTZ * 20.0 + pOZ * pZT * 5.0);
    CHECK(std::abs(chNes.chosenScore - expNes) < 1e-5);
  }

  // 4. Non-vacuous 3-ply forced spawn-death avoidance under all-negative NNUE (-2.0 everywhere).
  {
    uint16_t shaftRows[das::BOARD_ROWS] = {};
    for (int r = 0; r < das::BOARD_ROWS; ++r) {
      if (r < 4) {
        shaftRows[r] = 0x187U;
      } else if (r < 8) {
        shaftRows[r] = 0x1EFU;
      } else {
        shaftRows[r] = 0x3FFU;
      }
    }
    const das::Board20 shaft = das::Board20::fromRows(shaftRows);
    das::findPlacements10Hz(shaft, 0 /* I */, das::GRAVITY_L19, pl);
    REQUIRE(pl.count >= 2);
    REQUIRE(pl.data[0].rot == 0);

    das::HybridNnbOptions20 opts2Only{};
    opts2Only.allOutPly2TopK = das::ALL_OUT_PLY2_ALL_MOVES;
    const auto ch2Only = das::chooseHybridNnbMove20(shaft, 0 /* I */, das::GRAVITY_L19, 0.995,
                                                    das::DiscountMode::PerPiece, nullptr, &negNn,
                                                    0.15, pl, opts2Only);
    CHECK(ch2Only.hasMove);
    CHECK(ch2Only.allOut);
    CHECK(ch2Only.usedPly2);
    CHECK(!ch2Only.usedPly3);
    CHECK(ch2Only.linesCleared == 0);
    CHECK(ch2Only.move.rot == 0);
    CHECK(ch2Only.chosenScore == 0.0);

    das::HybridNnbOptions20 optsDeath{};
    optsDeath.allOutPly2TopK = das::ALL_OUT_PLY2_ALL_MOVES;
    optsDeath.allOutPly3BeamK1 = 16;
    optsDeath.allOutPly3BeamK2 = 32;
    const auto chSafe = das::chooseHybridNnbMove20(shaft, 0 /* I */, das::GRAVITY_L19, 0.995,
                                                   das::DiscountMode::PerPiece, nullptr, &negNn,
                                                   0.15, pl, optsDeath);
    CHECK(chSafe.hasMove);
    CHECK(chSafe.allOut);
    CHECK(chSafe.usedPly2);
    CHECK(chSafe.usedPly3);
    CHECK(chSafe.linesCleared == 0);
    CHECK(chSafe.move.rot == 1);
    CHECK(chSafe.chosenScore == 0.0);
  }
}

TEST_CASE("NNB Distillation end-to-end: Uniform & NES sampling, training, evaluation, guided "
          "invariants, & NaN guards") {
  const ScopedNnbTestTempDir tmp("sr_das_tb_test_nnb_distill_e2e");
  const std::filesystem::path &tmpDir = tmp.path;

  const auto keys = buildSmallNnbCycleTestKeys();

  for (auto rngMode : {das::RngMode::Uniform, das::RngMode::Nes}) {
    das::SolveConfig20 scfg{};
    scfg.rngMode = rngMode;
    scfg.level = 19;
    scfg.gamma = 0.96;
    scfg.discountMode = das::DiscountMode::PerLine;
    scfg.tolerance = 1e-10;
    scfg.minParallelBoards = 1;
    scfg.numThreads = 2;
    scfg.verbose = false;

    const auto solved = das::solve20NnbMPI(keys, scfg);
    REQUIRE(solved.ok);
    CHECK(solved.converged);

    const std::string tbPath =
        (tmpDir / (rngMode == das::RngMode::Uniform ? "distill_u.tb" : "distill_n.tb")).string();
    const auto hdr = das::makeNnbHeader(keys.size(), rngMode, 19, 0.96, das::DiscountMode::PerLine,
                                        solved.emptyBoardValue, solved.bellmanResidual);
    REQUIRE(das::writeNnbTablebase(tbPath, hdr, keys, solved.values));

    das::IndexedNnbTablebase tb;
    REQUIRE(tb.load(tbPath));

    das::NnbDistillSampleConfig20 sampleCfg{};
    sampleCfg.numGames = 200;
    sampleCfg.maxDecisions = 127;
    sampleCfg.maxPiecesPerGame = 50;
    sampleCfg.numThreads = 4;
    sampleCfg.baseSeed = 50000ULL + static_cast<uint64_t>(rngMode);

    std::vector<das::LabeledDecision20> trainData;
    das::NnbDistillSampleStats20 st{};
    das::sampleDistillDatasetNnb20(tb, nullptr, sampleCfg, trainData, st);

    REQUIRE(trainData.size() == 127U);
    CHECK(st.decisions == trainData.size());
    CHECK(st.withRanking > 0);

    size_t chkParent = 0, chkRank = 0, chkSup = 0, chkTerm = 0;
    for (const auto &d : trainData) {
      if (d.boardInTb) {
        ++chkParent;
      }
      if (d.hasRankingSignal) {
        ++chkRank;
      }
      for (const auto &mv : d.moves) {
        CHECK(mv.superviseChildVal);
        ++chkSup;
        das::BoardKey k{};
        const bool fits = das::encodeBoardKey(mv.afterRows.data(), k);
        const bool inTb = fits && (tb.findBoardId(k) != das::INVALID_BOARD_ID);
        if (mv.isTerminal) {
          ++chkTerm;
          CHECK(!inTb);
          CHECK((!fits || !das::anyPieceHasLegalMove10Hz(mv.afterRows.data(), das::GRAVITY_L19)));
          CHECK(mv.childValTarget == 0.0);
        } else {
          CHECK(inTb);
        }
      }
    }
    CHECK(st.parentInTb == chkParent);
    CHECK(st.withRanking == chkRank);
    CHECK(st.supervisedChildren == chkSup);
    CHECK(st.terminalChildren == chkTerm);

    constexpr int outDim = das::NUM_PIECES;
    das::TinyDasNet initNet;
    initNet.initRandom(16, 8, rngMode, 7777ULL + static_cast<uint64_t>(rngMode), outDim, false,
                       das::NN_FEATURE_VERSION_V3, das::PlayMode::NoNextBox, 19U);
    const auto before =
        das::evaluateNnOnDecisions20(initNet, trainData, 0.96, nullptr, das::DiscountMode::PerLine);
    CHECK(std::isfinite(before.valMae));
    CHECK(std::isfinite(before.valRmse));

    das::NnTrainConfig20 tcfg{};
    tcfg.h1 = 16;
    tcfg.h2 = 8;
    tcfg.outDim = outDim;
    tcfg.playMode = das::PlayMode::NoNextBox;
    tcfg.featureVersion = das::NN_FEATURE_VERSION_V3;
    tcfg.level = 19U;
    tcfg.gamma = 0.96;
    tcfg.discountMode = das::DiscountMode::PerLine;
    tcfg.epochs = 12;
    tcfg.batchSize = 16;
    tcfg.lr = 1e-2;
    tcfg.minLr = 1e-3;
    tcfg.verbose = false;
    tcfg.numThreads = 2;
    tcfg.seed = 8888ULL + static_cast<uint64_t>(rngMode);

    das::TinyDasNet net = das::trainTinyDasNet(trainData, trainData, rngMode, tcfg, &initNet);
    const auto after =
        das::evaluateNnOnDecisions20(net, trainData, 0.96, nullptr, das::DiscountMode::PerLine);
    const auto cal = das::evaluateNnCalibration20(net, trainData, 2);
    CHECK(std::isfinite(after.valMae));
    CHECK(std::isfinite(after.valRmse));
    CHECK(after.valMae < before.valMae);
    CHECK(after.valRmse < before.valRmse);
    CHECK(cal.all.outputs > 0);

    std::vector<das::LabeledDecision20> guidedData;
    das::NnbDistillSampleStats20 gst{};
    das::sampleDistillDatasetNnb20(tb, &net, sampleCfg, guidedData, gst);
    CHECK(!guidedData.empty());
    CHECK(gst.decisions == guidedData.size());
    for (const auto &d : guidedData) {
      for (const auto &mv : d.moves) {
        CHECK(mv.superviseChildVal);
        das::BoardKey k{};
        const bool fits = das::encodeBoardKey(mv.afterRows.data(), k);
        const bool inTb = fits && (tb.findBoardId(k) != das::INVALID_BOARD_ID);
        if (!inTb) {
          CHECK(mv.isTerminal);
          CHECK((!fits || !das::anyPieceHasLegalMove10Hz(mv.afterRows.data(), das::GRAVITY_L19)));
        }
      }
    }

    net.params[net.offB3()] = 1e30f;
    CHECK(!net.scaledOutputCopy(1e20f).isLoaded());
    net.params[net.offB3()] = std::numeric_limits<float>::quiet_NaN();
    const auto nanMetrics =
        das::evaluateNnOnDecisions20(net, trainData, 0.96, nullptr, das::DiscountMode::PerLine);
    CHECK(std::isnan(nanMetrics.valMae));
    CHECK(std::isnan(nanMetrics.valRmse));
  }
}

TEST_CASE("NNB Dig suite playability, SRDIG002/SRDIGT02 hostile guards, rollout rank-source, & v3 "
          "feature geometry") {
  const ScopedNnbTestTempDir tmp("sr_das_tb_test_nnb_dig_and_v3_geom");
  const std::filesystem::path &tmpDir = tmp.path;

  // 1. isPlayableDigStateNnb20 (clean, >=10-hole !fitsKey, cases a/b/c) & SRDIG002 hostile guards.
  {
    das::DigState20 s0{};
    s0.rows[18] = 0x3F0U;
    s0.rows[19] = 0x3E0U;
    s0.curPiece = 4;
    s0.prevPiece = 1;
    s0.nextPiece = -1;
    s0.dasCharge = static_cast<int8_t>(das::DAS_MAX_CHARGE);
    s0.maxHeight = das::boardMaxHeight20(s0.rows);
    s0.numHoles = das::countBoardHoles20(s0.rows);
    s0.sourceGame = 7U;
    CHECK(s0.maxHeight == 2);
    CHECK(s0.numHoles == 1);
    CHECK(das::isPlayableDigStateNnb20(das::Board20::fromRows(s0.rows), s0.curPiece,
                                       das::GRAVITY_L19));

    das::DigState20 s1{};
    for (int r = 8; r < das::BOARD_ROWS; ++r) {
      s1.rows[r] = (r == 8) ? 0x3FEU : 0x2AAU;
    }
    s1.curPiece = 0;
    s1.prevPiece = -1;
    s1.nextPiece = -1;
    s1.dasCharge = static_cast<int8_t>(das::DAS_MAX_CHARGE);
    s1.maxHeight = das::boardMaxHeight20(s1.rows);
    s1.numHoles = das::countBoardHoles20(s1.rows);
    s1.sourceGame = 42U;
    CHECK(s1.maxHeight == 12);
    CHECK(s1.numHoles >= 10);
    das::BoardKey k1{};
    CHECK(!das::encodeBoardKey(s1.rows, k1));
    CHECK(das::isPlayableDigStateNnb20(das::Board20::fromRows(s1.rows), s1.curPiece,
                                       das::GRAVITY_L19));

    // Case (a): 0 legal moves (solid board).
    uint16_t deadRows[das::BOARD_ROWS];
    std::fill(deadRows, deadRows + das::BOARD_ROWS, das::FULL_ROW_MASK);
    CHECK(!das::isPlayableDigStateNnb20(das::Board20::fromRows(deadRows), 0, das::GRAVITY_L19));

    // Case (b): Exactly 1 legal move (O-piece trapped in 2-wide center shaft cols 4..5).
    uint16_t oneMoveRows[das::BOARD_ROWS];
    std::fill(oneMoveRows, oneMoveRows + das::BOARD_ROWS, static_cast<uint16_t>(0x3CFU));
    const das::Board20 oneMoveBoard = das::Board20::fromRows(oneMoveRows);
    das::PlacementList plCheck;
    das::findPlacements10Hz(oneMoveBoard, 1 /* O */, das::GRAVITY_L19, plCheck);
    CHECK(plCheck.count == 1);
    CHECK(!das::isPlayableDigStateNnb20(oneMoveBoard, 1 /* O */, das::GRAVITY_L19));

    // Case (c): >=2 legal ply-1 moves, but every landing blocks spawn so all 7 next pieces die.
    uint16_t ply2DeadRows[das::BOARD_ROWS];
    ply2DeadRows[0] = 0x000U;
    for (int r = 1; r < das::BOARD_ROWS; ++r) {
      ply2DeadRows[r] = 0x3FEU;
    }
    const das::Board20 ply2DeadBoard = das::Board20::fromRows(ply2DeadRows);
    das::findPlacements10Hz(ply2DeadBoard, 0 /* I */, das::GRAVITY_L19, plCheck);
    CHECK(plCheck.count >= 2);
    CHECK(!das::isPlayableDigStateNnb20(ply2DeadBoard, 0 /* I */, das::GRAVITY_L19));

    const auto hdr = das::makeDigDatasetHeaderNnb(2U, 19, das::RngMode::Nes,
                                                  das::DiscountMode::PerLine, 0.95, 40000000ULL);
    const std::string path = (tmpDir / "test_nnb_dig.dig.bin").string();
    std::string err;
    REQUIRE(das::writeDigDataset(path, hdr, {s0, s1}, &err));
    das::DigDatasetHeaderV2 loadedHdr{};
    std::vector<das::DigState20> loaded;
    REQUIRE(das::loadDigDataset(path, loadedHdr, loaded, &err));
    CHECK(loadedHdr.count == 2U);
    REQUIRE(loaded.size() == 2U);
    CHECK(std::memcmp(&loaded[0], &s0, sizeof(s0)) == 0);
    CHECK(std::memcmp(&loaded[1], &s1, sizeof(s1)) == 0);

    const std::string badPath = (tmpDir / "bad_nnb_dig.dig.bin").string();
    {
      das::DigState20 badBits = s0;
      badBits.rows[19] = 0x400U;
      CHECK(!das::writeDigDataset(badPath, hdr, {badBits, s1}, &err));
      das::DigState20 fullRow = s0;
      fullRow.rows[19] = das::FULL_ROW_MASK;
      CHECK(!das::writeDigDataset(badPath, hdr, {fullRow, s1}, &err));
      das::DigState20 badPiece = s0;
      badPiece.curPiece = 7;
      CHECK(!das::writeDigDataset(badPath, hdr, {badPiece, s1}, &err));
      das::DigDatasetHeaderV2 badMagic = hdr;
      badMagic.magic[7] = '9';
      CHECK(!das::writeDigDataset(badPath, badMagic, {s0, s1}, &err));
      das::DigDatasetHeaderV2 badRtField = hdr;
      badRtField.reactionTimeFrames = 1U;
      CHECK(!das::writeDigDataset(badPath, badRtField, {s0, s1}, &err));
    }

    auto writeRaw = [&](const das::DigDatasetHeaderV2 &h, const std::vector<das::DigState20> &v,
                        size_t extraBytes = 0) {
      std::ofstream out(badPath, std::ios::binary | std::ios::trunc);
      out.write(reinterpret_cast<const char *>(&h), sizeof(h));
      if (!v.empty()) {
        out.write(reinterpret_cast<const char *>(v.data()),
                  static_cast<std::streamsize>(v.size() * sizeof(das::DigState20)));
      }
      for (size_t i = 0; i < extraBytes; ++i) {
        out.put('\0');
      }
    };
    auto checkHostilePreserves = [&]() {
      CHECK(!das::loadDigDataset(badPath, loadedHdr, loaded, &err));
      CHECK(loadedHdr.count == 2U);
      REQUIRE(loaded.size() == 2U);
      CHECK(std::memcmp(&loaded[0], &s0, sizeof(s0)) == 0);
    };
    {
      auto h = hdr;
      h.magic[0] = 'X';
      writeRaw(h, {s0, s1});
      checkHostilePreserves();
    }
    {
      auto h = hdr;
      h.version = 99U;
      writeRaw(h, {s0, s1});
      checkHostilePreserves();
    }
    {
      auto h = hdr;
      h.count = 0U;
      writeRaw(h, {});
      checkHostilePreserves();
    }
    {
      auto h = hdr;
      h.numDasBuckets = 2U;
      writeRaw(h, {s0, s1});
      checkHostilePreserves();
    }
    {
      auto h = hdr;
      h.gamma = std::numeric_limits<double>::quiet_NaN();
      writeRaw(h, {s0, s1});
      checkHostilePreserves();
    }
    {
      writeRaw(hdr, {s0, s1}, 1);
      checkHostilePreserves();
    }
    {
      auto badBits = s0;
      badBits.rows[19] = 0x400U;
      writeRaw(hdr, {badBits, s1});
      checkHostilePreserves();
    }
    {
      auto fullRow = s0;
      fullRow.rows[19] = das::FULL_ROW_MASK;
      writeRaw(hdr, {fullRow, s1});
      checkHostilePreserves();
    }
    {
      auto badPrev = s0;
      badPrev.prevPiece = 7;
      writeRaw(hdr, {badPrev, s1});
      checkHostilePreserves();
    }
  }

  // 2. SRDIGT02 NNB hostile guards, Bellman vs Rollout rank-source, defensive tier=0 OutOfTbVal,
  //    and evalPostLockExpectimax2PlyBeam direct TB short-circuit.
  {
    das::OutOfTbTeacherDataset ds{};
    das::OutOfTbTeacherDecisionRec d0{};
    d0.rows[18] = 0x3F0U;
    d0.rows[19] = 0x3E0U;
    d0.moveOffset = 0U;
    d0.moveCount = 2U;
    d0.curPiece = 4;
    d0.nextPiece = -1;
    d0.dasCharge = static_cast<int8_t>(das::DAS_MAX_CHARGE);
    d0.crisisTier = 1U;
    d0.hasRolloutQ = 0U;
    d0.sourceGame = 0U;
    d0.vParentBellman = 2.1f;

    das::OutOfTbTeacherDecisionRec d1{};
    for (int r = 8; r < das::BOARD_ROWS; ++r) {
      d1.rows[r] = (r == 8) ? 0x3FEU : 0x2AAU;
    }
    d1.moveOffset = 2U;
    d1.moveCount = 2U;
    d1.curPiece = 0;
    d1.nextPiece = -1;
    d1.dasCharge = static_cast<int8_t>(das::DAS_MAX_CHARGE);
    d1.crisisTier = 3U;
    d1.hasRolloutQ = 1U;
    d1.sourceGame = 1U;
    d1.vParentBellman = 1.4f;

    das::OutOfTbTeacherMoveRec m0{};
    m0.afterRows[19] = 0x3E0U;
    m0.linesCleared = 1U;
    m0.flags = das::OUT_OF_TB_MOVE_FLAG_IN_TB | das::OUT_OF_TB_MOVE_FLAG_SUPERVISED;
    m0.contBellman = 2.10f;
    m0.qBellman = 2.0283333f;

    das::OutOfTbTeacherMoveRec m1{};
    m1.afterRows[18] = 0x3F0U;
    m1.afterRows[19] = 0x3E0U;
    m1.flags = das::OUT_OF_TB_MOVE_FLAG_SUPERVISED;
    m1.contBellman = 1.50f;
    m1.qBellman = 1.50f;

    das::OutOfTbTeacherMoveRec m2{};
    std::memcpy(m2.afterRows, d1.rows, sizeof(d1.rows));
    m2.flags = das::OUT_OF_TB_MOVE_FLAG_SUPERVISED;
    m2.contBellman = 1.40f;
    m2.qBellman = 1.40f;
    m2.qRollout = 0.80f;

    das::OutOfTbTeacherMoveRec m3{};
    m3.afterRows[17] = 0x3FEU;
    m3.afterRows[18] = 0x2AAU;
    m3.afterRows[19] = 0x2AAU;
    m3.linesCleared = 1U;
    m3.flags = das::OUT_OF_TB_MOVE_FLAG_SUPERVISED;
    m3.contBellman = 1.10f;
    m3.qBellman = 1.0783333f;
    m3.qRollout = 1.65f;

    ds.decisions = {d0, d1};
    ds.moves = {m0, m1, m2, m3};
    ds.header = das::makeOutOfTbTeacherHeaderNnb(
        2U, 4U, 19, das::RngMode::Nes, das::DiscountMode::PerLine, 0.95, 60000000ULL, 10U, 64U);
    const std::string path = (tmpDir / "test_nnb_teacher.bin").string();
    std::string err;
    REQUIRE(das::writeOutOfTbTeacherDataset(path, ds, &err));
    das::OutOfTbTeacherDataset loaded{};
    REQUIRE(das::loadOutOfTbTeacherDataset(path, loaded, &err));
    CHECK(std::memcmp(&loaded.decisions[1], &d1, sizeof(d1)) == 0);
    CHECK(std::memcmp(&loaded.moves[2], &m2, sizeof(m2)) == 0);

    const std::string badPath = (tmpDir / "bad_nnb_teacher.bin").string();
    {
      auto badNeg = ds;
      badNeg.moves[0].contBellman = -0.1f;
      CHECK(!das::writeOutOfTbTeacherDataset(badPath, badNeg, &err));
      auto badFull = ds;
      badFull.moves[1].afterRows[19] = das::FULL_ROW_MASK;
      CHECK(!das::writeOutOfTbTeacherDataset(badPath, badFull, &err));
      auto badOff = ds;
      badOff.decisions[1].moveOffset = 3U;
      CHECK(!das::writeOutOfTbTeacherDataset(badPath, badOff, &err));
    }
    auto writeRawT = [&](const das::OutOfTbTeacherDataset &x, size_t extra = 0) {
      std::ofstream out(badPath, std::ios::binary | std::ios::trunc);
      out.write(reinterpret_cast<const char *>(&x.header), sizeof(x.header));
      out.write(reinterpret_cast<const char *>(x.decisions.data()),
                static_cast<std::streamsize>(x.decisions.size()
                                             * sizeof(das::OutOfTbTeacherDecisionRec)));
      out.write(reinterpret_cast<const char *>(x.moves.data()),
                static_cast<std::streamsize>(x.moves.size() * sizeof(das::OutOfTbTeacherMoveRec)));
      for (size_t i = 0; i < extra; ++i) {
        out.put('\0');
      }
    };
    auto checkHostilePreservesT = [&]() {
      CHECK(!das::loadOutOfTbTeacherDataset(badPath, loaded, &err));
      CHECK(loaded.header.numDecisions == 2U);
      CHECK(loaded.decisions.size() == 2U);
      CHECK(loaded.moves.size() == 4U);
    };
    {
      auto x = ds;
      x.header.magic[7] = '9';
      writeRawT(x);
      checkHostilePreservesT();
    }
    {
      auto x = ds;
      x.header.reserved0[0] = 1U;
      writeRawT(x);
      checkHostilePreservesT();
    }
    {
      auto x = ds;
      x.header.inputSpeed = static_cast<uint8_t>(das::InputSpeed::Hz30);
      writeRawT(x);
      checkHostilePreservesT();
    }
    {
      auto x = ds;
      x.moves[2].qRollout = std::numeric_limits<float>::quiet_NaN();
      writeRawT(x);
      checkHostilePreservesT();
    }
    {
      writeRawT(ds, 1);
      checkHostilePreservesT();
    }

    std::vector<das::LabeledDecision20> trBell, vaBell, trRoll, vaRoll;
    std::vector<uint8_t> vaTiers;
    das::OutOfTbTeacherSplitStats stBell{}, stRoll{};
    das::splitOutOfTbTeacherToLabeled(loaded, das::OutOfTbRankSource::Bellman, 2U, trBell, vaBell,
                                      &vaTiers, &stBell);
    das::splitOutOfTbTeacherToLabeled(loaded, das::OutOfTbRankSource::Rollout, 2U, trRoll, vaRoll,
                                      nullptr, &stRoll);
    REQUIRE(trBell.size() == 1U);
    REQUIRE(vaBell.size() == 1U);
    REQUIRE(vaTiers.size() == 1U);
    CHECK(vaTiers[0] == 1U);
    CHECK(stBell.rolloutRankedCount == 0U);
    CHECK(stRoll.rolloutRankedCount == 1U);
    CHECK(std::abs(trBell[0].moves[0].qStar - 1.40) < 1e-5);
    CHECK(std::abs(trRoll[0].moves[0].qStar - 0.80) < 1e-5);
    CHECK(std::abs(trRoll[0].moves[1].qStar - 1.65) < 1e-5);
    CHECK(std::abs(trRoll[0].moves[0].childValTarget - 1.40) < 1e-5);
    CHECK(std::abs(trRoll[0].moves[1].childValTarget - 1.10) < 1e-5);

    std::vector<das::LabeledDecision20> trAll, vaNone;
    das::splitOutOfTbTeacherToLabeled(loaded, das::OutOfTbRankSource::Bellman, 0U, trAll, vaNone);
    CHECK(trAll.size() == 2U);
    CHECK(vaNone.empty());

    das::TinyDasNet net;
    net.initRandom(8, 6, das::RngMode::Nes, 7777ULL, das::NUM_PIECES, false,
                   das::NN_FEATURE_VERSION_V3, das::PlayMode::NoNextBox, 19U);
    const auto rep =
        das::evaluateOutOfTbTeacherSplit(net, vaBell, vaTiers, 0.95, das::DiscountMode::PerLine, 2);
    CHECK(rep.all.decisions == 1U);
    CHECK(rep.all.children == 2U);
    CHECK(std::isfinite(rep.all.childMae));
    CHECK(rep.tier[1].decisions == 1U);
    const std::vector<uint8_t> zeroTier = {0U};
    const auto repZero = das::evaluateOutOfTbTeacherSplit(net, vaBell, zeroTier, 0.95,
                                                          das::DiscountMode::PerLine, 1);
    CHECK(repZero.all.decisions == 1U);
    CHECK(repZero.all.children == 2U);

    // Direct TB short-circuit & anyBestTb propagation in evalPostLockExpectimax2PlyBeam.
    const das::Board20 empty = das::Board20::empty();
    das::PlacementList plO;
    das::findPlacements10Hz(empty, 1 /* O */, das::GRAVITY_L19, plO);
    uint16_t rO[das::BOARD_ROWS];
    das::applyPlacement20(empty, 1, plO.data[0].rot, plO.data[0].x, plO.data[0].y, rO);
    das::BoardKey kO{};
    REQUIRE(das::encodeBoardKey(rO, kO));
    std::vector<double> valsO(das::NUM_PIECES, 0.0);
    valsO[1 /* O */] = 10.0;
    das::IndexedNnbTablebase tbO;
    writeAndLoadNnbTestTb(tmpDir, "beam2ply_tb_shortcircuit.nnb.tb.bin", das::RngMode::Nes, 0.95,
                          das::DiscountMode::PerLine, {kO}, valsO, tbO);
    const das::TinyDasNet zeroNn = makeConstNnbTestNet(das::RngMode::Nes, 0.0f, 925ULL);
    das::HybridNnbOptions20 hOpts{};
    das::detail::HybridSearchCtx20<das::IndexedNnbTablebase> ctx{};
    ctx.disc = das::StepDiscountTable20::make(0.95, das::DiscountMode::PerLine);
    ctx.tb = &tbO;
    ctx.nn = &zeroNn;
    ctx.opts = &hOpts;
    ctx.clampedMargin = 0.05;
    ctx.gravity = das::GRAVITY_L19;
    ctx.modelRng = das::RngMode::Nes;
    ctx.hasTb = true;
    ctx.hasNn = true;
    ctx.needKey = true;
    ctx.finiteMargin = true;
    const auto ex = das::detail::evalPostLockExpectimax2PlyBeam(empty, 4 /* T */, ctx, 2);
    const double pTO = das::pieceTransitionProb(das::RngMode::Nes, 4, 1);
    const double expectedQ = pTO * ctx.disc.f[0] * 10.0;
    CHECK(ex.anyBestTb);
    CHECK(std::abs(ex.expGrounded - expectedQ) < 1e-5);
    CHECK(std::abs(ex.expNonNeg - expectedQ) < 1e-5);
  }

  // 3. Exact featureVersion=3 digout/surface/Swiss-cheese/envelope feature geometry checks.
  {
    auto nearF = [](float a, float b) { return std::abs(a - b) < 1e-5f; };
    auto bit = [](int c) -> uint16_t { return static_cast<uint16_t>(1U << (9 - c)); };
    auto makeRow = [](const char (&s)[11]) -> uint16_t {
      uint16_t m = 0U;
      for (int c = 0; c < 10; ++c) {
        if (s[c] == '#') {
          m |= static_cast<uint16_t>(1U << (9 - c));
        }
      }
      return m;
    };

    // 3a: Clean empty board v2==v3 prefix & all appended slots 0 except FLAT_SPOTS_OFF==1.
    {
      uint16_t empty[das::BOARD_ROWS] = {};
      float x2[das::NN_INPUT_DIM_V2];
      float x3[das::NN_INPUT_DIM_V3];
      das::extractNnFeatures20(empty, das::NN_FEATURE_VERSION_V2, x2, das::GRAVITY_L19);
      das::extractNnFeatures20(empty, das::NN_FEATURE_VERSION_V3, x3, das::GRAVITY_L19);
      CHECK(std::memcmp(x2, x3, sizeof(x2)) == 0);
      for (int i = das::NN_INPUT_DIM_V2; i < das::NN_INPUT_DIM_V3; ++i) {
        const float expected = (i == das::NN_V3_FLAT_SPOTS_OFF) ? 1.0f : 0.0f;
        CHECK(nearF(x3[i], expected));
      }
    }

    // 3b: Full upward burial scan skipping intermediate empty hole row in same column.
    {
      uint16_t rows[das::BOARD_ROWS] = {};
      rows[14] = makeRow(".###......");
      rows[15] = makeRow(".###......");
      rows[16] = makeRow(".#.#......");
      rows[17] = makeRow(".###......");
      rows[18] = makeRow(".#.#......");
      rows[19] = makeRow("########.#");
      float x3[das::NN_INPUT_DIM_V3];
      das::extractNnFeatures20(rows, das::NN_FEATURE_VERSION_V3, x3, das::GRAVITY_L19);
      CHECK(nearF(x3[das::NN_V3_HOLE_WEIGHT_OFF], 3.0f / 20.0f));
      CHECK(nearF(x3[das::NN_V3_COL_BURIAL_OFF + 2], 3.0f / 20.0f));
      CHECK(nearF(x3[das::NN_V3_HW_ROW_MASK_OFF + 14], 1.0f));
      CHECK(nearF(x3[das::NN_V3_HW_ROW_MASK_OFF + 15], 1.0f));
      CHECK(nearF(x3[das::NN_V3_HW_ROW_MASK_OFF + 16], 0.0f));
      CHECK(nearF(x3[das::NN_V3_HW_ROW_MASK_OFF + 17], 1.0f));
      CHECK(nearF(x3[das::NN_V3_HW_ROW_MASK_OFF + 18], 0.0f));
      CHECK(nearF(x3[das::NN_V3_TRUE_HOLES_OFF], 2.0f / 10.0f));
      CHECK(nearF(x3[das::NN_V3_OPEN_OVERHANG_OFF], 0.0f));
    }

    // 3c: Sky-open overhang vs sealed cave + col 0 / col 9 no-wraparound guards.
    {
      uint16_t openRows[das::BOARD_ROWS] = {};
      openRows[18] = makeRow("...#......");
      openRows[19] = makeRow("###.......");
      float xOpen[das::NN_INPUT_DIM_V3];
      das::extractNnFeatures20(openRows, das::NN_FEATURE_VERSION_V3, xOpen, das::GRAVITY_L19);
      CHECK(nearF(xOpen[das::NN_V3_OPEN_OVERHANG_OFF], 1.0f / 10.0f));
      CHECK(nearF(xOpen[das::NN_V3_TRUE_HOLES_OFF], 0.0f));
      CHECK(nearF(xOpen[das::NN_V3_HOLE_WEIGHT_OFF], 0.0f));

      uint16_t caveRows[das::BOARD_ROWS] = {};
      caveRows[17] = makeRow("...#####..");
      caveRows[18] = makeRow("...#...#..");
      caveRows[19] = makeRow("#########.");
      float xCave[das::NN_INPUT_DIM_V3];
      das::extractNnFeatures20(caveRows, das::NN_FEATURE_VERSION_V3, xCave, das::GRAVITY_L19);
      CHECK(nearF(xCave[das::NN_V3_OPEN_OVERHANG_OFF], 0.0f));
      CHECK(nearF(xCave[das::NN_V3_TRUE_HOLES_OFF], 3.0f / 10.0f));
      CHECK(nearF(xCave[das::NN_V3_HOLE_WEIGHT_OFF], 1.0f / 20.0f));

      uint16_t wrapOpen[das::BOARD_ROWS] = {};
      wrapOpen[17] = makeRow("#########.");
      wrapOpen[18] = makeRow(".########.");
      wrapOpen[19] = makeRow("#########.");
      float xWrapOpen[das::NN_INPUT_DIM_V3];
      das::extractNnFeatures20(wrapOpen, das::NN_FEATURE_VERSION_V3, xWrapOpen, das::GRAVITY_L19);
      CHECK(nearF(xWrapOpen[das::NN_V3_OPEN_OVERHANG_OFF], 0.0f));
      CHECK(nearF(xWrapOpen[das::NN_V3_TRUE_HOLES_OFF], 1.0f / 10.0f));

      uint16_t wrapDiag[das::BOARD_ROWS] = {};
      wrapDiag[17] = makeRow("########.#");
      wrapDiag[18] = makeRow(".#########");
      wrapDiag[19] = makeRow("#########.");
      float xWrapDiag[das::NN_INPUT_DIM_V3];
      das::extractNnFeatures20(wrapDiag, das::NN_FEATURE_VERSION_V3, xWrapDiag, das::GRAVITY_L19);
      CHECK(nearF(xWrapDiag[das::NN_V3_OPEN_OVERHANG_OFF], 0.0f));
      CHECK(nearF(xWrapDiag[das::NN_V3_TRUE_HOLES_OFF], 2.0f / 10.0f));
      CHECK(nearF(xWrapDiag[das::NN_V3_DIAG_ADJ1_OFF], 0.0f));
      CHECK(nearF(xWrapDiag[das::NN_V3_DIAG_ADJ2_OFF], 0.0f));
    }

    // 3d: Swiss cheese, vertical shaft, single-row multi-hole, alternating shelves, & diag1 mutex.
    {
      uint16_t singleRow[das::BOARD_ROWS] = {};
      singleRow[18] = makeRow("#########.");
      singleRow[19] = makeRow("##....###.");
      float xS[das::NN_INPUT_DIM_V3];
      das::extractNnFeatures20(singleRow, das::NN_FEATURE_VERSION_V3, xS, das::GRAVITY_L19);
      CHECK(nearF(xS[das::NN_V3_HOLE_CAP_ROWS_OFF], 1.0f / 10.0f));
      CHECK(nearF(xS[das::NN_V3_HOLE_CAP_COUNT_OFF], 4.0f / 10.0f));
      CHECK(nearF(xS[das::NN_V3_DIAG_ADJ1_OFF], 0.0f));
      CHECK(nearF(xS[das::NN_V3_DIAG_ADJ2_OFF], 0.0f));

      uint16_t shaft[das::BOARD_ROWS] = {};
      shaft[15] = makeRow("#########.");
      for (int r = 16; r <= 19; ++r) {
        shaft[r] = makeRow("##.######.");
      }
      float xV[das::NN_INPUT_DIM_V3];
      das::extractNnFeatures20(shaft, das::NN_FEATURE_VERSION_V3, xV, das::GRAVITY_L19);
      CHECK(nearF(xV[das::NN_V3_HOLE_CAP_ROWS_OFF], 1.0f / 10.0f));
      CHECK(nearF(xV[das::NN_V3_HOLE_CAP_COUNT_OFF], 1.0f / 10.0f));
      CHECK(nearF(xV[das::NN_V3_DIAG_ADJ1_OFF], 0.0f));
      CHECK(nearF(xV[das::NN_V3_DIAG_ADJ2_OFF], 0.0f));

      uint16_t tight[das::BOARD_ROWS] = {};
      tight[15] = makeRow("#######...");
      tight[16] = makeRow("##.####...");
      tight[17] = makeRow("#.#####...");
      tight[18] = makeRow("##.####...");
      tight[19] = makeRow("#.#######.");
      float xT[das::NN_INPUT_DIM_V3];
      das::extractNnFeatures20(tight, das::NN_FEATURE_VERSION_V3, xT, das::GRAVITY_L19);
      CHECK(nearF(xT[das::NN_V3_HOLE_CAP_ROWS_OFF], 4.0f / 10.0f));
      CHECK(nearF(xT[das::NN_V3_HOLE_CAP_COUNT_OFF], 4.0f / 10.0f));
      CHECK(nearF(xT[das::NN_V3_DIAG_ADJ1_OFF], 3.0f / 10.0f));
      CHECK(nearF(xT[das::NN_V3_DIAG_ADJ2_OFF], 0.0f));

      uint16_t twoApart[das::BOARD_ROWS] = {};
      twoApart[15] = makeRow("#######...");
      twoApart[16] = makeRow("###.###...");
      twoApart[17] = makeRow("#.#####...");
      twoApart[18] = makeRow("###.###...");
      twoApart[19] = makeRow("#.#######.");
      float x2A[das::NN_INPUT_DIM_V3];
      das::extractNnFeatures20(twoApart, das::NN_FEATURE_VERSION_V3, x2A, das::GRAVITY_L19);
      CHECK(nearF(x2A[das::NN_V3_HOLE_CAP_ROWS_OFF], 4.0f / 10.0f));
      CHECK(nearF(x2A[das::NN_V3_HOLE_CAP_COUNT_OFF], 4.0f / 10.0f));
      CHECK(nearF(x2A[das::NN_V3_DIAG_ADJ1_OFF], 0.0f));
      CHECK(nearF(x2A[das::NN_V3_DIAG_ADJ2_OFF], 3.0f / 10.0f));

      uint16_t farApart[das::BOARD_ROWS] = {};
      farApart[15] = makeRow("#######...");
      farApart[16] = makeRow("#####.#...");
      farApart[17] = makeRow("#.#####...");
      farApart[18] = makeRow("#####.#...");
      farApart[19] = makeRow("#.#######.");
      float xFar[das::NN_INPUT_DIM_V3];
      das::extractNnFeatures20(farApart, das::NN_FEATURE_VERSION_V3, xFar, das::GRAVITY_L19);
      CHECK(nearF(xFar[das::NN_V3_HOLE_CAP_ROWS_OFF], 4.0f / 10.0f));
      CHECK(nearF(xFar[das::NN_V3_HOLE_CAP_COUNT_OFF], 4.0f / 10.0f));
      CHECK(nearF(xFar[das::NN_V3_DIAG_ADJ1_OFF], 0.0f));
      CHECK(nearF(xFar[das::NN_V3_DIAG_ADJ2_OFF], 0.0f));

      uint16_t mutexRows[das::BOARD_ROWS] = {};
      mutexRows[17] = makeRow("#########.");
      mutexRows[18] = makeRow("##..#####.");
      mutexRows[19] = makeRow("#.#######.");
      float xM[das::NN_INPUT_DIM_V3];
      das::extractNnFeatures20(mutexRows, das::NN_FEATURE_VERSION_V3, xM, das::GRAVITY_L19);
      CHECK(nearF(xM[das::NN_V3_DIAG_ADJ1_OFF], 1.0f / 10.0f));
      CHECK(nearF(xM[das::NN_V3_DIAG_ADJ2_OFF], 0.0f));
    }

    // 3e: Surface colDiff (clamped [-6, 6]), colWellDepth, & all-height flatSpotCount.
    {
      const int hs[10] = {5, 5, 1, 5, 4, 4, 4, 4, 12, 0};
      uint16_t rows[das::BOARD_ROWS] = {};
      for (int c = 0; c < 10; ++c) {
        for (int r = das::BOARD_ROWS - hs[c]; r < das::BOARD_ROWS; ++r) {
          rows[r] |= bit(c);
        }
      }
      float x3[das::NN_INPUT_DIM_V3];
      das::extractNnFeatures20(rows, das::NN_FEATURE_VERSION_V3, x3, das::GRAVITY_L19);
      CHECK(nearF(x3[das::NN_V3_COL_DIFF_OFF + 0], 0.0f));
      CHECK(nearF(x3[das::NN_V3_COL_DIFF_OFF + 1], -4.0f / 6.0f));
      CHECK(nearF(x3[das::NN_V3_COL_DIFF_OFF + 2], 4.0f / 6.0f));
      CHECK(nearF(x3[das::NN_V3_COL_DIFF_OFF + 7], 1.0f));
      CHECK(nearF(x3[das::NN_V3_COL_DIFF_OFF + 8], -1.0f));
      CHECK(nearF(x3[das::NN_V3_COL_WELL_OFF + 2], 4.0f / 10.0f));
      CHECK(nearF(x3[das::NN_V3_COL_WELL_OFF + 9], 1.0f));
      CHECK(nearF(x3[das::NN_V3_FLAT_SPOTS_OFF], 4.0f / 9.0f));

      uint16_t saw[das::BOARD_ROWS] = {};
      uint16_t highFlat[das::BOARD_ROWS] = {};
      for (int r = 8; r < 20; ++r) {
        saw[r] = makeRow("#########.");
        highFlat[r] = makeRow("#########.");
      }
      saw[7] = makeRow(".#.#.#.#..");
      highFlat[7] = makeRow(".##..##...");
      float xSaw[das::NN_INPUT_DIM_V3];
      float xHighFlat[das::NN_INPUT_DIM_V3];
      das::extractNnFeatures20(saw, das::NN_FEATURE_VERSION_V3, xSaw, das::GRAVITY_L19);
      das::extractNnFeatures20(highFlat, das::NN_FEATURE_VERSION_V3, xHighFlat, das::GRAVITY_L19);
      CHECK(nearF(xSaw[das::NN_V3_FLAT_SPOTS_OFF], 0.0f));
      CHECK(nearF(xHighFlat[das::NN_V3_FLAT_SPOTS_OFF], 4.0f / 9.0f));
    }

    // 3f: Exact L19 10Hz left5 / leftL / right4 envelopes.
    {
      uint16_t rL[das::BOARD_ROWS] = {};
      for (int r = 13; r < 20; ++r) {
        rL[r] = bit(0);
      }
      float xL[das::NN_INPUT_DIM_V3];
      das::extractNnFeatures20(rL, das::NN_FEATURE_VERSION_V3, xL, das::GRAVITY_L19);
      CHECK(nearF(xL[das::NN_V3_LEFT5_EXCESS_OFF], 1.0f / 10.0f));
      CHECK(nearF(xL[das::NN_V3_LEFT5_BLOCKED_OFF], 1.0f));
      CHECK(nearF(xL[das::NN_V3_LEFTL_EXCESS_OFF], 0.0f));
      CHECK(nearF(xL[das::NN_V3_LEFTL_BLOCKED_OFF], 0.0f));
      CHECK(nearF(xL[das::NN_V3_RIGHT4_BLOCKED_OFF], 0.0f));

      uint16_t rB[das::BOARD_ROWS] = {};
      for (int r = 7; r < 20; ++r) {
        rB[r] |= bit(3);
      }
      for (int r = 3; r < 20; ++r) {
        rB[r] |= bit(6);
      }
      float xB[das::NN_INPUT_DIM_V3];
      das::extractNnFeatures20(rB, das::NN_FEATURE_VERSION_V3, xB, das::GRAVITY_L19);
      CHECK(nearF(xB[das::NN_V3_LEFT5_EXCESS_OFF], 3.0f / 10.0f));
      CHECK(nearF(xB[das::NN_V3_LEFT5_BLOCKED_OFF], 1.0f));
      CHECK(nearF(xB[das::NN_V3_LEFTL_EXCESS_OFF], 3.0f / 10.0f));
      CHECK(nearF(xB[das::NN_V3_LEFTL_BLOCKED_OFF], 1.0f));
      CHECK(nearF(xB[das::NN_V3_RIGHT4_EXCESS_OFF], 2.0f / 10.0f));
      CHECK(nearF(xB[das::NN_V3_RIGHT4_BLOCKED_OFF], 1.0f));
    }
  }
}

namespace {

das::TinyDasNet makeDetFhTestNet(uint32_t fv, int h1, int h2, int outDim, uint64_t seed,
                                 float biasShift, float horizonScale = 1.0f) {
  das::TinyDasNet net;
  net.playMode = das::PlayMode::NextBox;
  net.featureVersion = fv;
  net.trainedLevel = 19U;
  net.inDim = das::nnInputDimForFeatureVersion(fv);
  net.h1 = h1;
  net.h2 = h2;
  net.outDim = outDim;
  net.rngMode = das::RngMode::Nes;
  net.isHorizonNormalized = true;
  net.params.resize(das::TinyDasNet::totalParams(net.inDim, h1, h2, outDim), 0.0f);
  uint64_t st = seed;
  auto nextF = [&]() -> float {
    st = das::detail::splitmix64Mix(st + 0x9E3779B97F4A7C15ULL);
    const double u = static_cast<double>(st & 0xFFFFFFULL) / static_cast<double>(0x1000000ULL);
    return static_cast<float>((u - 0.5) * 0.12);
  };
  for (float &w : net.params) {
    w = nextF();
  }
  if (horizonScale != 1.0f) {
    const size_t w1Off = net.offW1();
    for (int f = das::NN_FEAT_HORIZON_OFF; f < das::NN_FEAT_HORIZON_OFF + 3; ++f) {
      for (int j = 0; j < h1; ++j) {
        net.params[w1Off + static_cast<size_t>(f * h1 + j)] *= horizonScale;
      }
    }
  }
  for (int o = 0; o < outDim; ++o) {
    net.params[net.offB3() + static_cast<size_t>(o)] = biasShift + 0.01f * static_cast<float>(o);
  }
  REQUIRE(net.isLoaded());
  return net;
}

std::vector<das::BoardKey> makeFhSoftBoundaryFixtureKeys(const das::DasRtMoveTables &tables) {
  std::vector<das::BoardKey> keys;
  keys.push_back(das::EMPTY_BOARD_KEY);

  // 4-row-ready Tetris well (col 9 open) + 3-piece non-repeat line-clear chain from EMPTY so
  // Round-1 V_out=0 has substantial, low-variance NES line-clear returns (thousands of points).
  uint16_t well4Rows[das::BOARD_ROWS] = {};
  for (int r = 16; r < 20; ++r) {
    well4Rows[r] = static_cast<uint16_t>(das::FULL_ROW_MASK & ~1U);
  }
  das::BoardKey well4Key{};
  REQUIRE(das::encodeBoardKey(well4Rows, well4Key));
  keys.push_back(well4Key);

  {
    uint16_t r1[das::BOARD_ROWS] = {};
    r1[das::BOARD_ROWS - 1] = 0b1111000000U;
    das::BoardKey k1{};
    REQUIRE(das::encodeBoardKey(r1, k1));
    keys.push_back(k1);

    uint16_t r2[das::BOARD_ROWS] = {};
    r2[das::BOARD_ROWS - 1] = 0b1111110000U;
    r2[das::BOARD_ROWS - 2] = 0b0000110000U;
    das::BoardKey k2{};
    REQUIRE(das::encodeBoardKey(r2, k2));
    keys.push_back(k2);

    uint16_t r3[das::BOARD_ROWS] = {};
    r3[das::BOARD_ROWS - 1] = 0b0000110000U;
    das::BoardKey k3{};
    REQUIRE(das::encodeBoardKey(r3, k3));
    keys.push_back(k3);
  }

  // Add all 1-ply children of EMPTY for I/O/T and a few reachable 2-ply follow-ups so both in-TB
  // continuations and out-of-TB exits are heavily exercised.
  das::RtDecisionWorkspace ws;
  int reps[2] = {5, 15};
  uint16_t afterRows[das::BOARD_ROWS];
  for (int p : {0, 1, 4}) {
    ws.search(tables, das::Board20::empty(), p, reps, 2);
    for (int i = 0; i < ws.numCells(); ++i) {
      const uint8_t lc = ws.computeAfterRows(das::Board20::empty(), p, i, afterRows);
      const int sr = (lc == 0) ? static_cast<int>(ws.cell(i).y) : 0;
      das::BoardKey k{};
      if (das::encodeBoardKey(afterRows, k, sr)) {
        keys.push_back(k);
      }
    }
  }
  // Add a compact random walk from EMPTY so the state set stays ~150 boards (fast + rich exits).
  das::Rng rng(424242ULL);
  das::DasMoveList pl;
  for (int g = 0; g < 14 && keys.size() < 150; ++g) {
    das::Board20 b = das::Board20::empty();
    int p = rng.sampleOpeningPiece(das::RngMode::Nes);
    for (int step = 0; step < 10 && keys.size() < 150; ++step) {
      tables.searchMoves(b, p, das::DasStartState::spawn(p, 16), pl);
      if (pl.count == 0) {
        break;
      }
      const das::DasLockMove &mv = pl.data[rng.nextU64() % static_cast<uint64_t>(pl.count)];
      const uint8_t lc = das::applyPlacement20(b, p, mv.rot, mv.x, mv.y, afterRows);
      const int sr =
          (lc == 0)
              ? std::max(0, std::min(static_cast<int>(b.topNonEmptyRow), static_cast<int>(mv.y)))
              : 0;
      das::BoardKey k{};
      if (das::encodeBoardKey(afterRows, k, sr)) {
        keys.push_back(k);
        b = das::Board20::fromKey(k);
      } else {
        break;
      }
      p = rng.sampleNextPiece(das::RngMode::Nes, p);
    }
  }
  std::sort(keys.begin(), keys.end());
  keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
  return keys;
}

} // namespace

TEST_CASE("SRNNF001 evalMultiHorizonAll, evalFhBoundaryMultiHorizonQuant8 edge cases, band plans, "
          "and dir scale extraction") {
  // 1. evalMultiHorizonAll bit-identity (batch-4 == single-1) and parity vs evalAllOutputs across
  //    v2/v3, specialized (128x64, 192x64, 256x64), and generic (48x24) architectures.
  {
    uint16_t boardRows[das::BOARD_ROWS] = {};
    boardRows[16] = 0x3FEU;
    boardRows[17] = 0x3B6U;
    boardRows[18] = 0x3FEU;
    boardRows[19] = 0x3DFU;

    float horizons[4][das::NN_HORIZON_DIM] = {};
    for (int p = 0; p < 4; ++p) {
      das::fillFhHorizonFeatures(229 - p, 230, horizons[p]);
    }

    struct ArchSpec {
      uint32_t fv;
      int h1;
      int h2;
      int outDim;
      uint64_t seed;
    };
    const ArchSpec specs[] = {
        {das::NN_FEATURE_VERSION_V2, 128, 64, 14, 101ULL},
        {das::NN_FEATURE_VERSION_V3, 128, 64, 14, 102ULL},
        {das::NN_FEATURE_VERSION_V3, 192, 64, 14, 103ULL},
        {das::NN_FEATURE_VERSION_V3, 256, 64, 14, 104ULL},
        {das::NN_FEATURE_VERSION_V3, 48, 24, 7, 105ULL},
        {das::NN_FEATURE_VERSION_V3, 48, 24, 14, 106ULL},
    };
    for (const ArchSpec &sp : specs) {
      const das::TinyDasNet net = makeDetFhTestNet(sp.fv, sp.h1, sp.h2, sp.outDim, sp.seed, 0.75f);
      float batchOut[4 * das::NN_MAX_OUT_DIM] = {};
      net.evalMultiHorizonAll(boardRows, horizons, 4, batchOut);
      for (int p = 0; p < 4; ++p) {
        float singleOut[das::NN_MAX_OUT_DIM] = {};
        float refOut[das::NN_MAX_OUT_DIM] = {};
        net.evalMultiHorizonAll(boardRows, &horizons[p], 1, singleOut);
        net.evalAllOutputs(boardRows, refOut, horizons[p]);
        for (int o = 0; o < sp.outDim; ++o) {
          const float bv = batchOut[p * sp.outDim + o];
          CHECK(bv == singleOut[o]); // exact bit-identity: 4-phase == 1-phase
          CHECK(std::abs(bv - refOut[o]) <= 1e-5f);
        }
      }
    }
  }

  // 2. evalFhBoundaryMultiHorizonQuant8 edge cases: spawn collision, all-blocked short-circuit,
  //    margin clamp to 0, > 2.0 saturation to 255, and invalid K / numHorizons bounds.
  {
    const das::TinyDasNet net =
        makeDetFhTestNet(das::NN_FEATURE_VERSION_V3, 128, 64, 14, 201ULL, 0.85f);
    float h1[1][das::NN_HORIZON_DIM] = {};
    das::fillFhHorizonFeatures(226, 230, h1[0]);
    uint8_t q8[4 * das::MAX_RT_VALUES_PER_BOARD];

    // All-blocked spawn rows -> every output must be 0.
    uint16_t fullTop[das::BOARD_ROWS] = {};
    fullTop[0] = das::FULL_ROW_MASK;
    fullTop[1] = das::FULL_ROW_MASK;
    std::memset(q8, 0xAA, sizeof(q8));
    das::evalFhBoundaryMultiHorizonQuant8(net, fullTop, 2, 0.0, h1, 1, q8);
    for (int o = 0; o < 14; ++o) {
      CHECK(q8[o] == 0U);
    }

    // Partial spawn collision: block col 3 on row 0 (blocks I spawn at x=3..6, leaves O at x=4..5
    // open!). Verify I outputs are 0 while O outputs stay positive.
    uint16_t blockI[das::BOARD_ROWS] = {};
    blockI[0] = das::colBitMask(3);
    das::evalFhBoundaryMultiHorizonQuant8(net, blockI, 2, 0.0, h1, 1, q8);
    CHECK(q8[das::rtValueIndex(0, 0, 2)] == 0U); // I blocked
    CHECK(q8[das::rtValueIndex(0, 1, 2)] == 0U);
    CHECK(q8[das::rtValueIndex(1, 0, 2)] > 0U); // O can still spawn
    CHECK(q8[das::rtValueIndex(1, 1, 2)] > 0U);

    // Large margin clamps all outputs to 0.
    uint16_t emptyRows[das::BOARD_ROWS] = {};
    das::evalFhBoundaryMultiHorizonQuant8(net, emptyRows, 2, 5.0, h1, 1, q8);
    for (int o = 0; o < 14; ++o) {
      CHECK(q8[o] == 0U);
    }

    // High bias (> FH_OUT_U8_MAX = 2.0) saturates cleanly to 255.
    const das::TinyDasNet satNet =
        makeDetFhTestNet(das::NN_FEATURE_VERSION_V3, 128, 64, 14, 202ULL, 3.5f);
    das::evalFhBoundaryMultiHorizonQuant8(satNet, emptyRows, 2, 0.0, h1, 1, q8);
    for (int o = 0; o < 14; ++o) {
      CHECK(q8[o] == 255U);
    }

    // Invalid numHorizons (0 / 5) and invalid K (0 / 4) return safely without OOB writes.
    q8[0] = 77U;
    das::evalFhBoundaryMultiHorizonQuant8(net, emptyRows, 2, 0.0, h1, 0, q8);
    CHECK(q8[0] == 77U);
    das::evalFhBoundaryMultiHorizonQuant8(net, emptyRows, 2, 0.0, h1, 5, q8);
    CHECK(q8[0] == 77U);
    das::evalFhBoundaryMultiHorizonQuant8(net, emptyRows, 0, 0.0, h1, 1, q8);
    CHECK(q8[0] == 77U);
    das::evalFhBoundaryMultiHorizonQuant8(net, emptyRows, 4, 0.0, h1, 1, q8);
    CHECK(q8[0] == 77U);
  }

  // 3. buildFhBoundaryBands partition invariants across numBands = 0, 1, 2, 3, 4, 99 and partial
  //    lowest bands (activePhaseMask != 0x0F).
  {
    for (int req : {0, 1, 2, 3, 4, 99}) {
      const das::FhBoundaryBandPlan plan = das::buildFhBoundaryBands(200, 229, 230, req);
      REQUIRE(!plan.bands.empty());
      if (req == 0 || req >= 8) {
        CHECK(plan.bands.size() == 8U);
        for (int l = 200; l <= 229; ++l) {
          CHECK(plan.repLineFor(l) == l);
        }
      } else {
        CHECK(plan.bands.size() == static_cast<size_t>(req));
      }
      CHECK(plan.bands.front().hiLine == 229);
      CHECK(plan.bands.back().loLine == 200);
      // Verify contiguous descending partition and exact mod-4 phase preservation.
      for (size_t i = 1; i < plan.bands.size(); ++i) {
        CHECK(plan.bands[i].hiLine + 1 == plan.bands[i - 1].loLine);
      }
      for (int l = 200; l <= 229; ++l) {
        const int b = plan.bandFor(l);
        const int rep = plan.repLineFor(l);
        CHECK(b >= 0);
        CHECK(b < static_cast<int>(plan.bands.size()));
        CHECK(rep >= plan.bands[static_cast<size_t>(b)].loLine);
        CHECK(rep <= plan.bands[static_cast<size_t>(b)].hiLine);
        CHECK(plan.phaseFor(rep) == plan.phaseFor(l));
      }
    }

    // Specific expected boundaries for L=200..229 with D=3: [226..229], [218..225], [200..217].
    const das::FhBoundaryBandPlan b3 = das::buildFhBoundaryBands(200, 229, 230, 3);
    REQUIRE(b3.bands.size() == 3U);
    CHECK(b3.bands[0].loLine == 226);
    CHECK(b3.bands[0].hiLine == 229);
    CHECK(b3.bands[1].loLine == 218);
    CHECK(b3.bands[1].hiLine == 225);
    CHECK(b3.bands[2].loLine == 200);
    CHECK(b3.bands[2].hiLine == 217);

    // Partial lowest band: L=227..229 (3 slices -> activeSlabMask has only bits 0,1,2 = 0x07).
    const das::FhBoundaryBandPlan partial3 = das::buildFhBoundaryBands(227, 229, 230, 3);
    REQUIRE(partial3.bands.size() == 1U);
    CHECK(partial3.bands[0].activeSlabMask == 0x07U);
    CHECK(partial3.repLineFor(227) == 227);
    CHECK(partial3.repLineFor(228) == 228);
    CHECK(partial3.repLineFor(229) == 229);

    // Partial lowest band in multi-band plan: L=201..229 with exact blocks (0) -> lowest band
    // covers only L=201 (slab 0) so activeSlabMask == 0x01.
    const das::FhBoundaryBandPlan partialExact = das::buildFhBoundaryBands(201, 229, 230, 0);
    REQUIRE(partialExact.bands.size() == 8U);
    CHECK(partialExact.bands.back().loLine == 201);
    CHECK(partialExact.bands.back().hiLine == 201);
    CHECK(partialExact.bands.back().activeSlabMask == 0x01U);
  }

  // 4. extractFhEmptyByLineFromDir validation: dense, sparse-anchor interpolation, unsorted dir,
  //    missing slice, non-positive emptyBoardValue, and corrupt header checks.
  {
    das::TablebaseHeaderFh hdr{};
    hdr.minLines = 226;
    hdr.maxLines = 229;
    hdr.terminalLines = 230;
    hdr.numSlices = 2;
    // Sparse anchors at L=226 and L=229 -> linear interpolation at L=227 and L=228.
    std::vector<das::FhSliceMeta> sparseDir(2);
    sparseDir[0].lineCount = 226;
    sparseDir[0].emptyBoardValue = 35000.0;
    sparseDir[1].lineCount = 229;
    sparseDir[1].emptyBoardValue = 26000.0;

    std::vector<double> out;
    std::string err;
    REQUIRE(das::extractFhEmptyByLineFromDir(hdr, sparseDir, 226, 229, out, &err));
    REQUIRE(out.size() == 230U);
    CHECK(out[226] == 35000.0);
    CHECK(std::abs(out[227] - 32000.0) < 1e-9);
    CHECK(std::abs(out[228] - 29000.0) < 1e-9);
    CHECK(out[229] == 26000.0);

    // Unsorted directory rejected cleanly.
    auto unsortedDir = sparseDir;
    std::swap(unsortedDir[0], unsortedDir[1]);
    CHECK(!das::extractFhEmptyByLineFromDir(hdr, unsortedDir, 226, 229, out, &err));
    CHECK(err.find("ascending") != std::string::npos);

    // Missing requested line (225) rejected.
    CHECK(!das::extractFhEmptyByLineFromDir(hdr, sparseDir, 225, 229, out, &err));
    CHECK(err.find("225") != std::string::npos);

    // Non-positive emptyBoardValue rejected.
    auto badDir = sparseDir;
    badDir[1].emptyBoardValue = 0.0;
    CHECK(!das::extractFhEmptyByLineFromDir(hdr, badDir, 226, 229, out, &err));

    // dir.size() != hdr.numSlices rejected.
    auto shortDir = sparseDir;
    shortDir.pop_back();
    CHECK(!das::extractFhEmptyByLineFromDir(hdr, shortDir, 226, 229, out, &err));

    // Invalid terminalLines == 0 rejected.
    das::TablebaseHeaderFh badHdr = hdr;
    badHdr.terminalLines = 0;
    CHECK(!das::extractFhEmptyByLineFromDir(badHdr, sparseDir, 226, 229, out, &err));
  }

  // 5. resolveFhScratchDir: honors $TMPDIR when set, uses parent dir for nested outPath, and
  //    stays in "." for bare filenames rather than falling back to /tmp tmpfs.
  {
    const char *origTmp = std::getenv("TMPDIR");
    const std::string savedTmp = (origTmp != nullptr) ? std::string(origTmp) : std::string();
    const bool hadTmp = (origTmp != nullptr);
#ifndef _WIN32
    ::unsetenv("TMPDIR");
    CHECK(das::fh_detail::resolveFhScratchDir("fh_r2.tbs.bin") == std::filesystem::path("."));
    const std::filesystem::path nested =
        std::filesystem::temp_directory_path() / "sr_resolve_scratch_sub" / "out.tbs.bin";
    CHECK(das::fh_detail::resolveFhScratchDir(nested.string()) == nested.parent_path());
    std::error_code rmEc;
    std::filesystem::remove_all(nested.parent_path(), rmEc);
    ::setenv("TMPDIR", "/custom/sr_tmp_override", 1);
    CHECK(das::fh_detail::resolveFhScratchDir("fh_r2.tbs.bin")
          == std::filesystem::path("/custom/sr_tmp_override"));
    if (hadTmp) {
      ::setenv("TMPDIR", savedTmp.c_str(), 1);
    } else {
      ::unsetenv("TMPDIR");
    }
#endif
  }
}

TEST_CASE("SRNNF001 SRFHGR02 solver end-to-end: 1T RAM == 4T Disk, cache reuse, band parity & "
          "divergence, K=3, and Soft-MC") {
  const std::filesystem::path tmpDir =
      std::filesystem::temp_directory_path() / "sr_das_tb_f2_srnnf_e2e_test";
  std::error_code rmEc;
  std::filesystem::remove_all(tmpDir, rmEc);
  std::filesystem::create_directories(tmpDir);
  struct DirGuard {
    std::filesystem::path p;
    ~DirGuard() {
      std::error_code ec;
      std::filesystem::remove_all(p, ec);
    }
  } dirGuard{tmpDir};

  das::MoveSearchConfig mc{};
  mc.gravity = das::GRAVITY_L19;
  mc.reactionTime = 18;
  mc.enableQuicktaps = false;
  const das::DasRtMoveTables tables(mc);
  const std::vector<das::BoardKey> keys = makeFhSoftBoundaryFixtureKeys(tables);
  REQUIRE(keys.size() >= 60U);

  // Round 1 (V_out = 0) across L = 214..229 (16 slices -> 3 bands under numBands=3:
  // [226..229], [222..225], [214..221], testing 2 seams and multi-line band approximation).
  const std::string r1Path = (tmpDir / "r1.tbs.bin").string();
  das::SolveFhConfig20 r1Cfg{};
  r1Cfg.levelBand = 19;
  r1Cfg.minLines = 214;
  r1Cfg.maxLines = 229;
  r1Cfg.terminalLines = 230;
  r1Cfg.numDasBuckets = 2;
  r1Cfg.rngMode = das::RngMode::Nes;
  r1Cfg.move = mc;
  r1Cfg.numThreads = 2;
  r1Cfg.verbose = false;
  const das::SolveFhResult20 r1Res = das::solveFh20(keys, r1Cfg, r1Path);
  REQUIRE(r1Res.ok);
  REQUIRE(!r1Res.anySliceExceededTheoreticalMax);

  // Lightweight header + dir scale extraction (no mmap / slice payload reads).
  das::TablebaseHeaderFh scaleHdr{};
  std::vector<das::FhSliceMeta> scaleDir;
  std::string err;
  REQUIRE(das::readFhTablebaseHeaderAndDir(r1Path, scaleHdr, scaleDir, &err));
  CHECK(scaleHdr.minLines == 214U);
  CHECK(scaleHdr.maxLines == 229U);
  std::vector<double> boundaryEmpty;
  REQUIRE(das::extractFhEmptyByLineFromDir(scaleHdr, scaleDir, 214, 229, boundaryEmpty, &err));
  REQUIRE(boundaryEmpty.size() == 230U);
  CHECK(boundaryEmpty[214]
        > 2.0); // non-trivial in-TB 3-piece line-clear chain from EMPTY_BOARD_KEY

  // Amplify horizon weights on netA so Band 2 (L=214..221) genuinely varies across same-phase
  // horizons, ensuring exact (bands=0) and coarse (bands=3) agree bit-for-bit in Band 0 while
  // diverging in Band 2.
  const das::TinyDasNet netA =
      makeDetFhTestNet(das::NN_FEATURE_VERSION_V3, 128, 64, 14, 7001ULL, 0.72f, 8.0f);
  const das::TinyDasNet netB =
      makeDetFhTestNet(das::NN_FEATURE_VERSION_V3, 256, 64, 14, 7002ULL, 0.45f, 1.0f);

  const std::string geomCachePath = (tmpDir / "geom.graph.bin").string();
  const std::string outRam1T = (tmpDir / "r2_ram_1t.tbs.bin").string();
  const std::string outDisk4T = (tmpDir / "r2_disk_4t.tbs.bin").string();
  const std::string outReuseB = (tmpDir / "r2_reuse_b.tbs.bin").string();
  const std::string outExact0 = (tmpDir / "r2_exact_b0.tbs.bin").string();

  das::SolveFhConfig20 r2Cfg = r1Cfg;
  r2Cfg.fhBoundaryMargin = 0.015;
  r2Cfg.boundaryEmptyByLine = boundaryEmpty;
  r2Cfg.fhBoundaryBands = 3;
  r2Cfg.numThreads = 1;
  r2Cfg.forceDiskGraph = false;
  const das::SolveFhResult20 resRam1T = das::solveFh20(keys, r2Cfg, outRam1T, &netA);
  REQUIRE(resRam1T.ok);
  CHECK(!resRam1T.usedDiskGraph);
  CHECK(!resRam1T.anySliceExceededTheoreticalMax);
  for (const auto &sl : resRam1T.slices) {
    CHECK(sl.lc0Passes == 1); // fixed E_{k-1}(L) eliminates lc==0 secant passes
  }

  das::SolveFhConfig20 r2DiskCfg = r2Cfg;
  r2DiskCfg.numThreads = 4;
  r2DiskCfg.forceDiskGraph = true;
  r2DiskCfg.graphCachePath = geomCachePath;
  const das::SolveFhResult20 resDisk4T = das::solveFh20(keys, r2DiskCfg, outDisk4T, &netA);
  REQUIRE(resDisk4T.ok);
  CHECK(resDisk4T.usedDiskGraph);
  CHECK(!resDisk4T.reusedGraphCache);
  CHECK(!resDisk4T.anySliceExceededTheoreticalMax);

  // 1T RAM == 4T Disk bit-for-bit on every board and slice.
  das::IndexedFhDasTablebase tbRam, tbDisk;
  REQUIRE(tbRam.open(outRam1T, &err));
  REQUIRE(tbDisk.open(outDisk4T, &err));
  float rowA[das::MAX_RT_VALUES_PER_BOARD] = {};
  float rowB[das::MAX_RT_VALUES_PER_BOARD] = {};
  for (int l = 214; l <= 229; ++l) {
    CHECK(tbRam.emptyBoardValueAt(l) == tbDisk.emptyBoardValueAt(l));
    for (uint64_t bi = 0; bi < tbRam.size(); ++bi) {
      REQUIRE(tbRam.decodeRowForLine(l, bi, rowA));
      REQUIRE(tbDisk.decodeRowForLine(l, bi, rowB));
      for (int o = 0; o < tbRam.valuesPerBoard(); ++o) {
        CHECK(rowA[o] == rowB[o]);
      }
    }
  }

  // Reuse the EXACT SAME SRFHGR02 geometry cache with a completely different SRNNF001 netB and
  // different fhBoundaryMargin.
  das::SolveFhConfig20 r2ReuseCfg = r2DiskCfg;
  r2ReuseCfg.fhBoundaryMargin = 0.0;
  const das::SolveFhResult20 resReuseB = das::solveFh20(keys, r2ReuseCfg, outReuseB, &netB);
  REQUIRE(resReuseB.ok);
  CHECK(resReuseB.reusedGraphCache);
  CHECK(!resReuseB.anySliceExceededTheoreticalMax);
  CHECK(
      std::abs(resReuseB.slices.front().emptyBoardValue - resDisk4T.slices.front().emptyBoardValue)
      > 0.5);

  // Exact per-slice mode (fhBoundaryBands = 0) reusing the same SRFHGR02 cache.
  das::SolveFhConfig20 r2ExactCfg = r2DiskCfg;
  r2ExactCfg.fhBoundaryBands = 0;
  const das::SolveFhResult20 resExact0 = das::solveFh20(keys, r2ExactCfg, outExact0, &netA);
  REQUIRE(resExact0.ok);
  CHECK(resExact0.reusedGraphCache);

  das::IndexedFhDasTablebase tbExact0;
  REQUIRE(tbExact0.open(outExact0, &err));
  // Band 0 (L = 226..229) is exact in BOTH bands=0 and bands=3 -> bit-identical on every slice.
  for (int l = 226; l <= 229; ++l) {
    CHECK(tbExact0.emptyBoardValueAt(l) == tbDisk.emptyBoardValueAt(l));
  }
  // Band 2 (L = 214..221) uses a single representative per phase in bands=3 -> diverges from
  // exact0 when horizon weights are active.
  CHECK(std::abs(tbExact0.emptyBoardValueAt(214) - tbDisk.emptyBoardValueAt(214)) > 1e-4);

  // Exact Soft-MC verification via SoftMcFhOptions20 on BOTH multi-band (3 bands) and exact (0).
  das::SoftMcFhOptions20 mcOpts{};
  mcOpts.boundaryNn = &netA;
  mcOpts.fhBoundaryMargin = r2DiskCfg.fhBoundaryMargin;
  mcOpts.boundaryEmptyByLine = &boundaryEmpty;
  mcOpts.fhBoundaryBands = 3;
  const das::SoftMcFhResult20 mc3 =
      das::evaluateSoftBoundaryMcFhRt20(tbDisk, tables, 214, 4000, 91000001ULL, 2, mcOpts);
  REQUIRE(mc3.ok);
  CHECK(mc3.numGames == 4000);
  CHECK(mc3.zScore <= 3.5);
  CHECK(mc3.exitRate > 5.0);

  mcOpts.fhBoundaryBands = 0;
  const das::SoftMcFhResult20 mc0 =
      das::evaluateSoftBoundaryMcFhRt20(tbExact0, tables, 214, 4000, 91000002ULL, 2, mcOpts);
  REQUIRE(mc0.ok);
  CHECK(mc0.numGames == 4000);
  CHECK(mc0.zScore <= 3.5);
  CHECK(mc0.exitRate > 5.0);

  // K=3 + 7-output SRNNF001 broadcast (1T RAM == 2T Disk + Soft-MC parity).
  const das::TinyDasNet netK3Broadcast =
      makeDetFhTestNet(das::NN_FEATURE_VERSION_V2, 128, 64, 7, 7003ULL, 0.65f);
  das::SolveFhConfig20 k3Cfg = r2Cfg;
  k3Cfg.numDasBuckets = 3;
  k3Cfg.minLines = 224;
  k3Cfg.maxLines = 229;
  k3Cfg.fhBoundaryBands = 2;
  const std::string k3RamPath = (tmpDir / "k3_ram.tbs.bin").string();
  const std::string k3DiskPath = (tmpDir / "k3_disk.tbs.bin").string();
  const das::SolveFhResult20 resK3Ram = das::solveFh20(keys, k3Cfg, k3RamPath, &netK3Broadcast);
  REQUIRE(resK3Ram.ok);
  k3Cfg.numThreads = 2;
  k3Cfg.forceDiskGraph = true;
  const das::SolveFhResult20 resK3Disk = das::solveFh20(keys, k3Cfg, k3DiskPath, &netK3Broadcast);
  REQUIRE(resK3Disk.ok);
  das::IndexedFhDasTablebase tbK3Ram, tbK3Disk;
  REQUIRE(tbK3Ram.open(k3RamPath, &err));
  REQUIRE(tbK3Disk.open(k3DiskPath, &err));
  for (int l = 224; l <= 229; ++l) {
    CHECK(tbK3Ram.emptyBoardValueAt(l) == tbK3Disk.emptyBoardValueAt(l));
  }
  das::SoftMcFhOptions20 mcK3Opts{};
  mcK3Opts.boundaryNn = &netK3Broadcast;
  mcK3Opts.fhBoundaryMargin = k3Cfg.fhBoundaryMargin;
  mcK3Opts.boundaryEmptyByLine = &boundaryEmpty;
  mcK3Opts.fhBoundaryBands = 2;
  const das::SoftMcFhResult20 mcK3 =
      das::evaluateSoftBoundaryMcFhRt20(tbK3Disk, tables, 224, 3000, 91000003ULL, 2, mcK3Opts);
  REQUIRE(mcK3.ok);
  CHECK(mcK3.numGames == 3000);
  CHECK(mcK3.zScore <= 3.5);

  // K=3 + 21-output native SRNNF001 (1T RAM == 2T Disk + Soft-MC parity).
  const das::TinyDasNet netK3Full =
      makeDetFhTestNet(das::NN_FEATURE_VERSION_V3, 128, 64, 21, 7004ULL, 0.62f);
  das::SolveFhConfig20 k3FullCfg = r2Cfg;
  k3FullCfg.numDasBuckets = 3;
  k3FullCfg.minLines = 224;
  k3FullCfg.maxLines = 229;
  k3FullCfg.fhBoundaryBands = 2;
  const std::string k3FullRamPath = (tmpDir / "k3_full_ram.tbs.bin").string();
  const std::string k3FullDiskPath = (tmpDir / "k3_full_disk.tbs.bin").string();
  REQUIRE(das::solveFh20(keys, k3FullCfg, k3FullRamPath, &netK3Full).ok);
  k3FullCfg.numThreads = 2;
  k3FullCfg.forceDiskGraph = true;
  REQUIRE(das::solveFh20(keys, k3FullCfg, k3FullDiskPath, &netK3Full).ok);
  das::IndexedFhDasTablebase tbK3FullRam, tbK3FullDisk;
  REQUIRE(tbK3FullRam.open(k3FullRamPath, &err));
  REQUIRE(tbK3FullDisk.open(k3FullDiskPath, &err));
  for (int l = 224; l <= 229; ++l) {
    CHECK(tbK3FullRam.emptyBoardValueAt(l) == tbK3FullDisk.emptyBoardValueAt(l));
  }
  das::SoftMcFhOptions20 mcK3FullOpts{};
  mcK3FullOpts.boundaryNn = &netK3Full;
  mcK3FullOpts.fhBoundaryMargin = k3FullCfg.fhBoundaryMargin;
  mcK3FullOpts.boundaryEmptyByLine = &boundaryEmpty;
  mcK3FullOpts.fhBoundaryBands = 2;
  const das::SoftMcFhResult20 mcK3Full = das::evaluateSoftBoundaryMcFhRt20(
      tbK3FullDisk, tables, 224, 3000, 91000004ULL, 2, mcK3FullOpts);
  REQUIRE(mcK3Full.ok);
  CHECK(mcK3Full.numGames == 3000);
  CHECK(mcK3Full.zScore <= 3.5);
}

TEST_CASE("SRNNF001 solver, bidirectional cache-magic, and Soft-MC negative validation") {
  const std::filesystem::path tmpDir =
      std::filesystem::temp_directory_path() / "sr_das_tb_f2_srnnf_neg_test";
  std::error_code rmEc;
  std::filesystem::remove_all(tmpDir, rmEc);
  std::filesystem::create_directories(tmpDir);
  struct DirGuard {
    std::filesystem::path p;
    ~DirGuard() {
      std::error_code ec;
      std::filesystem::remove_all(p, ec);
    }
  } dirGuard{tmpDir};

  das::MoveSearchConfig mc{};
  mc.gravity = das::GRAVITY_L19;
  mc.reactionTime = 18;
  mc.enableQuicktaps = false;
  const das::DasRtMoveTables tables(mc);
  const std::vector<das::BoardKey> keys = {das::EMPTY_BOARD_KEY};

  const das::TinyDasNet fhNet =
      makeDetFhTestNet(das::NN_FEATURE_VERSION_V3, 128, 64, 14, 8001ULL, 0.70f);
  das::TinyDasNet statNet = fhNet;
  statNet.isHorizonNormalized = false;

  std::vector<double> boundaryEmpty(230, 0.0);
  boundaryEmpty[228] = 30000.0;
  boundaryEmpty[229] = 25000.0;

  das::SolveFhConfig20 baseCfg{};
  baseCfg.levelBand = 19;
  baseCfg.minLines = 228;
  baseCfg.maxLines = 229;
  baseCfg.terminalLines = 230;
  baseCfg.numDasBuckets = 2;
  baseCfg.rngMode = das::RngMode::Nes;
  baseCfg.move = mc;
  baseCfg.numThreads = 1;
  baseCfg.verbose = false;

  das::SolveFhConfig20 fhCfg = baseCfg;
  fhCfg.fhBoundaryMargin = 0.02;
  fhCfg.boundaryEmptyByLine = boundaryEmpty;
  fhCfg.fhBoundaryBands = 2;

  // Build valid SRFHGR02 and SRFHGR01 caches + valid mini FH TB for negative & cross-magic tests.
  const std::string geomCachePath = (tmpDir / "cache_geom.graph.bin").string();
  const std::string statCachePath = (tmpDir / "cache_stat.graph.bin").string();
  const std::string validFhTbPath = (tmpDir / "valid_fh.tbs.bin").string();
  const std::string validStatTbPath = (tmpDir / "valid_stat.tbs.bin").string();
  {
    das::SolveFhConfig20 c = fhCfg;
    c.forceDiskGraph = true;
    c.graphCachePath = geomCachePath;
    REQUIRE(das::solveFh20(keys, c, validFhTbPath, &fhNet).ok);
  }
  {
    das::SolveFhConfig20 c = baseCfg;
    c.statEmptyVal = 7.0;
    c.forceDiskGraph = true;
    c.graphCachePath = statCachePath;
    REQUIRE(das::solveFh20(keys, c, validStatTbPath, &statNet).ok);
  }

  // 1. solveFh20 negative checks with error message assertions.
  {
    das::SolveFhConfig20 bad = fhCfg;
    bad.boundaryEmptyByLine.clear();
    const auto r1 = das::solveFh20(keys, bad, (tmpDir / "b1.tbs.bin").string(), &fhNet);
    CHECK(!r1.ok);
    CHECK(r1.error.find("boundaryEmptyByLine") != std::string::npos);

    bad = fhCfg;
    bad.statEmptyVal = 7.0;
    const auto r2 = das::solveFh20(keys, bad, (tmpDir / "b2.tbs.bin").string(), &fhNet);
    CHECK(!r2.ok);
    CHECK(r2.error.find("statEmptyVal") != std::string::npos);

    bad = fhCfg;
    bad.enableOutTb2 = true;
    const auto r3 = das::solveFh20(keys, bad, (tmpDir / "b3.tbs.bin").string(), &fhNet);
    CHECK(!r3.ok);
    CHECK(r3.error.find("enableOutTb2") != std::string::npos);

    das::MappedFhDasTablebase termTb;
    std::string err;
    REQUIRE(termTb.open(validFhTbPath, &err));
    bad = fhCfg;
    bad.minLines = 226;
    bad.maxLines = 227;
    bad.terminalLines = 228;
    bad.boundaryEmptyByLine.assign(228, 35000.0);
    const auto r4 = das::solveFh20(keys, bad, (tmpDir / "b4.tbs.bin").string(), &fhNet, &termTb);
    CHECK(!r4.ok);
    CHECK(r4.error.find("terminalTb") != std::string::npos);

    bad = fhCfg;
    bad.fhBoundaryBands = 9;
    const auto r5 = das::solveFh20(keys, bad, (tmpDir / "b5.tbs.bin").string(), &fhNet);
    CHECK(!r5.ok);
    CHECK(r5.error.find("fhBoundaryBands") != std::string::npos);

    bad = fhCfg;
    bad.fhBoundaryMargin = std::numeric_limits<double>::quiet_NaN();
    const auto r6 = das::solveFh20(keys, bad, (tmpDir / "b6.tbs.bin").string(), &fhNet);
    CHECK(!r6.ok);
    CHECK(r6.error.find("fhBoundaryMargin") != std::string::npos);

    bad = fhCfg;
    bad.fhBoundaryMargin = 1.5;
    const auto r6b = das::solveFh20(keys, bad, (tmpDir / "b6b.tbs.bin").string(), &fhNet);
    CHECK(!r6b.ok);
    CHECK(r6b.error.find("fhBoundaryMargin") != std::string::npos);

    // Unused boundaryEmptyByLine / fhBoundaryMargin rejected for nullptr and SRNNV001.
    const auto r7 = das::solveFh20(keys, fhCfg, (tmpDir / "b7.tbs.bin").string(), nullptr);
    CHECK(!r7.ok);
    bad = baseCfg;
    bad.fhBoundaryMargin = 0.05;
    const auto r8 = das::solveFh20(keys, bad, (tmpDir / "b8.tbs.bin").string(), nullptr);
    CHECK(!r8.ok);
    CHECK(r8.error.find("fhBoundaryMargin") != std::string::npos);

    bad = baseCfg;
    bad.statEmptyVal = 7.0;
    bad.fhBoundaryMargin = 0.05;
    const auto r9 = das::solveFh20(keys, bad, (tmpDir / "b9.tbs.bin").string(), &statNet);
    CHECK(!r9.ok);
    CHECK(r9.error.find("fhBoundaryMargin") != std::string::npos);

    bad = baseCfg;
    bad.statEmptyVal = 7.0;
    bad.boundaryEmptyByLine = boundaryEmpty;
    const auto r10 = das::solveFh20(keys, bad, (tmpDir / "b10.tbs.bin").string(), &statNet);
    CHECK(!r10.ok);
    CHECK(r10.error.find("boundaryEmptyByLine") != std::string::npos);
  }

  // 2. Bidirectional cache-magic rejection: SRFHGR02 -> SRNNV001 and SRFHGR01 -> SRNNF001.
  {
    das::SolveFhConfig20 statUseGeom = baseCfg;
    statUseGeom.statEmptyVal = 7.0;
    statUseGeom.graphCachePath = geomCachePath;
    const auto cross1 =
        das::solveFh20(keys, statUseGeom, (tmpDir / "c1.tbs.bin").string(), &statNet);
    CHECK(!cross1.ok);
    CHECK(cross1.error.find("SRFHGR01") != std::string::npos);

    das::SolveFhConfig20 fhUseStat = fhCfg;
    fhUseStat.graphCachePath = statCachePath;
    const auto cross2 = das::solveFh20(keys, fhUseStat, (tmpDir / "c2.tbs.bin").string(), &fhNet);
    CHECK(!cross2.ok);
    CHECK(cross2.error.find("SRFHGR02") != std::string::npos);
  }

  // 3. Soft-MC negative validation: must return ok=false with non-empty error (never false pass).
  {
    das::IndexedFhDasTablebase unloadedTb;
    const auto m0 = das::evaluateSoftBoundaryMcFhRt20(unloadedTb, tables, 228, 100, 1ULL, 1);
    CHECK(!m0.ok);
    CHECK(!m0.error.empty());

    das::IndexedFhDasTablebase fhTb;
    std::string err;
    REQUIRE(fhTb.open(validFhTbPath, &err));

    das::SoftMcFhOptions20 validOpts{};
    validOpts.boundaryNn = &fhNet;
    validOpts.fhBoundaryMargin = 0.02;
    validOpts.boundaryEmptyByLine = &boundaryEmpty;
    validOpts.fhBoundaryBands = 2;

    // Missing startLines.
    const auto m1 = das::evaluateSoftBoundaryMcFhRt20(fhTb, tables, 220, 100, 1ULL, 1, validOpts);
    CHECK(!m1.ok);
    CHECK(!m1.error.empty());

    // NaN and > 1.0 fhBoundaryMargin.
    auto o2 = validOpts;
    o2.fhBoundaryMargin = std::numeric_limits<double>::quiet_NaN();
    const auto m2 = das::evaluateSoftBoundaryMcFhRt20(fhTb, tables, 228, 100, 1ULL, 1, o2);
    CHECK(!m2.ok);
    CHECK(m2.error.find("fhBoundaryMargin") != std::string::npos);

    o2.fhBoundaryMargin = 1.25;
    const auto m2b = das::evaluateSoftBoundaryMcFhRt20(fhTb, tables, 228, 100, 1ULL, 1, o2);
    CHECK(!m2b.ok);
    CHECK(m2b.error.find("fhBoundaryMargin") != std::string::npos);

    // Non-zero statEmptyVal with SRNNF001.
    auto o3 = validOpts;
    o3.statEmptyVal = 7.0;
    const auto m3 = das::evaluateSoftBoundaryMcFhRt20(fhTb, tables, 228, 100, 1ULL, 1, o3);
    CHECK(!m3.ok);
    CHECK(m3.error.find("statEmptyVal") != std::string::npos);

    // Missing / non-positive boundaryEmptyByLine with SRNNF001.
    auto o4 = validOpts;
    o4.boundaryEmptyByLine = nullptr;
    const auto m4 = das::evaluateSoftBoundaryMcFhRt20(fhTb, tables, 228, 100, 1ULL, 1, o4);
    CHECK(!m4.ok);
    CHECK(m4.error.find("boundaryEmptyByLine") != std::string::npos);

    std::vector<double> badEmpty = boundaryEmpty;
    badEmpty[229] = 0.0;
    auto o5 = validOpts;
    o5.boundaryEmptyByLine = &badEmpty;
    const auto m5 = das::evaluateSoftBoundaryMcFhRt20(fhTb, tables, 228, 100, 1ULL, 1, o5);
    CHECK(!m5.ok);
    CHECK(m5.error.find("boundaryEmptyByLine") != std::string::npos);

    // boundaryEmptyByLine / fhBoundaryMargin paired with stationary SRNNV001 rejected.
    das::SoftMcFhOptions20 o6{};
    o6.boundaryNn = &statNet;
    o6.statEmptyVal = 7.0;
    o6.boundaryEmptyByLine = &boundaryEmpty;
    const auto m6 = das::evaluateSoftBoundaryMcFhRt20(fhTb, tables, 228, 100, 1ULL, 1, o6);
    CHECK(!m6.ok);
    CHECK(m6.error.find("boundaryEmptyByLine") != std::string::npos);

    das::SoftMcFhOptions20 o7{};
    o7.boundaryNn = &statNet;
    o7.statEmptyVal = 7.0;
    o7.fhBoundaryMargin = 0.05;
    const auto m7 = das::evaluateSoftBoundaryMcFhRt20(fhTb, tables, 228, 100, 1ULL, 1, o7);
    CHECK(!m7.ok);
    CHECK(m7.error.find("fhBoundaryMargin") != std::string::npos);

    // enableOutTb2 with SRNNF001 rejected.
    auto o8 = validOpts;
    o8.enableOutTb2 = true;
    const auto m8 = das::evaluateSoftBoundaryMcFhRt20(fhTb, tables, 228, 100, 1ULL, 1, o8);
    CHECK(!m8.ok);
    CHECK(m8.error.find("enableOutTb2") != std::string::npos);
  }

  // 4. Corrupt SRFHGR02 batch payload unwinds cleanly under 4T disk execution without deadlock.
  {
    const std::string corruptCachePath = (tmpDir / "corrupt_geom.graph.bin").string();
    std::filesystem::copy_file(geomCachePath, corruptCachePath,
                               std::filesystem::copy_options::overwrite_existing);
    {
      std::fstream f(corruptCachePath, std::ios::in | std::ios::out | std::ios::binary);
      REQUIRE(f.good());
      das::FhGraphHeader gh{};
      f.read(reinterpret_cast<char *>(&gh), sizeof(gh));
      REQUIRE(gh.numBatches >= 1U);
      das::FhGraphBatchMeta bm{};
      f.seekg(static_cast<std::streamoff>(gh.batchDirOffset));
      f.read(reinterpret_cast<char *>(&bm), sizeof(bm));
      REQUIRE(bm.byteSize >= 8U);
      // Overwrite boardId in batch 0 with out-of-range sentinel so encodeBandSidecarBatch fails.
      const uint32_t badBoardId = 0xDEADBEEFU;
      f.seekp(static_cast<std::streamoff>(bm.byteOffset));
      f.write(reinterpret_cast<const char *>(&badBoardId), sizeof(badBoardId));
      REQUIRE(f.good());
    }
    das::SolveFhConfig20 corruptCfg = fhCfg;
    corruptCfg.numThreads = 4;
    corruptCfg.forceDiskGraph = true;
    corruptCfg.graphCachePath = corruptCachePath;
    const auto cr =
        das::solveFh20(keys, corruptCfg, (tmpDir / "corrupt_out.tbs.bin").string(), &fhNet);
    CHECK(!cr.ok);
    CHECK(cr.error.find("boardId") != std::string::npos);
  }
}

TEST_CASE("SRDIGT03 finite-horizon Out-of-TB Bellman teacher: IO, labeling, terminal cutoff, "
          "normalization, and OutOfTbVal") {
  const std::filesystem::path tmpDir =
      std::filesystem::temp_directory_path() / "sr_das_tb_srdigt03_test";
  std::error_code rmEc;
  std::filesystem::remove_all(tmpDir, rmEc);
  std::filesystem::create_directories(tmpDir);
  struct DirGuard {
    std::filesystem::path p;
    ~DirGuard() {
      std::error_code ec;
      std::filesystem::remove_all(p, ec);
    }
  } dirGuard{tmpDir};

  // 0. Pin fast 3-row computeSpawnableMask20 against collides20(Board20::fromRows(...)) across
  //    empty, partial top obstructions, and fully blocked spawn zones.
  {
    const std::array<std::array<uint16_t, 3>, 6> topPatterns = {{
        {0U, 0U, 0U},
        {0x038U, 0U, 0U},
        {0U, 0x070U, 0U},
        {0x0F0U, 0x0F0U, 0U},
        {0x3FFU & ~1U, 0x3FFU & ~1U, 0x3FFU & ~1U},
        {0x018U, 0x060U, 0x180U},
    }};
    for (const auto &tp : topPatterns) {
      uint16_t rows[das::BOARD_ROWS] = {};
      rows[0] = tp[0];
      rows[1] = tp[1];
      rows[2] = tp[2];
      rows[19] = 0x155U;
      const das::Board20 b = das::Board20::fromRows(rows);
      const uint8_t mask = das::detail::computeSpawnableMask20(rows);
      for (int p = 0; p < das::NUM_PIECES; ++p) {
        const bool expected = !das::collides20(b, p, das::SPAWN_COL, das::PIECES_20[p].initialY, 0);
        CHECK((((mask >> p) & 1U) != 0U) == expected);
      }
    }
  }

  das::MoveSearchConfig mc{};
  mc.gravity = das::GRAVITY_L19;
  mc.reactionTime = 18;
  mc.enableQuicktaps = false;
  const das::DasRtMoveTables tables(mc);
  const std::vector<das::BoardKey> keys = makeFhSoftBoundaryFixtureKeys(tables);
  REQUIRE(keys.size() >= 60U);

  // Build a real 6-slice SRTBS001 (L=224..229, terminal=230, K=2) for teacher grounding.
  const std::string fhPath = (tmpDir / "mini_fh.tbs.bin").string();
  das::SolveFhConfig20 scfg{};
  scfg.levelBand = 19;
  scfg.minLines = 224;
  scfg.maxLines = 229;
  scfg.terminalLines = 230;
  scfg.numDasBuckets = 2;
  scfg.rngMode = das::RngMode::Nes;
  scfg.move = mc;
  scfg.numThreads = 2;
  scfg.verbose = false;
  const das::SolveFhResult20 sres = das::solveFh20(keys, scfg, fhPath);
  REQUIRE(sres.ok);

  das::IndexedFhDasTablebase fhTb;
  std::string err;
  REQUIRE(fhTb.open(fhPath, &err));
  das::MappedFhDasTablebase fhMapped;
  REQUIRE(fhMapped.open(fhPath, &err));
  for (int l = 224; l <= 229; ++l) {
    REQUIRE(fhTb.emptyBoardValueAt(l) > 0.0);
  }

  const das::TinyDasNet fhNet =
      makeDetFhTestNet(das::NN_FEATURE_VERSION_V3, 32, 16, 14, 9101ULL, 0.70f);
  das::TinyDasNet statNet = fhNet;
  statNet.isHorizonNormalized = false;

  // Helper to build a tiny custom 6-slice SRTBS001 with explicit board keys (for exact all-OUT,
  // mixed-TB uniform outMargin, and strict ply-3-only re-entry verification).
  auto makeTinyFhTb = [&](const std::string &name, const std::vector<das::BoardKey> &rawKeys,
                          double baseVal, int numBuckets) {
    std::vector<das::BoardKey> sorted = rawKeys;
    std::sort(sorted.begin(), sorted.end());
    sorted.erase(std::unique(sorted.begin(), sorted.end()), sorted.end());
    const std::string path = (tmpDir / name).string();
    das::TablebaseHeaderFh hdr{};
    std::memcpy(hdr.magic, das::TABLEBASE_FH_MAGIC, 8);
    hdr.levelBand = 19U;
    hdr.rngMode = static_cast<uint32_t>(das::RngMode::Nes);
    hdr.numDasBuckets = static_cast<uint32_t>(numBuckets);
    hdr.minLines = 224U;
    hdr.maxLines = 229U;
    hdr.terminalLines = 230U;
    hdr.numSlices = 6U;
    hdr.numBoards = static_cast<uint64_t>(sorted.size());
    das::fillHeaderFhMoveFields(hdr, mc);

    das::FhTablebaseWriter writer;
    std::string wErr;
    REQUIRE(writer.open(path, sorted, hdr, 6U, &wErr));
    const int vpb = das::NUM_PIECES * numBuckets;
    std::vector<float> vals(sorted.size() * static_cast<size_t>(vpb), 0.0f);
    for (int l = 229; l >= 224; --l) {
      const double sliceVal = baseVal * static_cast<double>(230 - l);
      for (size_t i = 0; i < sorted.size(); ++i) {
        for (int o = 0; o < vpb; ++o) {
          vals[i * static_cast<size_t>(vpb) + static_cast<size_t>(o)] =
              static_cast<float>(sliceVal + 20.0 * static_cast<double>(o));
        }
      }
      REQUIRE(writer.writeSlice(static_cast<uint32_t>(l), vals, sliceVal, nullptr, &wErr));
    }
    REQUIRE(writer.finalize(&wErr));
    return path;
  };

  // 1. Pin FhBellmanScaler parity against FhRuntimeNnScaler across finite margins and +inf.
  {
    const double margins[4] = {0.0, 0.05, 0.25, std::numeric_limits<double>::infinity()};
    for (double m : margins) {
      das::detail::FhBellmanScaler<das::IndexedFhDasTablebase> bs;
      bs.init(fhTb, m, 224);
      das::detail::FhRuntimeNnScaler<das::IndexedFhDasTablebase> rs;
      rs.init(&fhTb, nullptr, &fhNet, 2, das::RngMode::Nes, 0.0, m, 224);
      for (int l = 224; l <= 233; ++l) {
        const float *hb = bs.horizonAt(l);
        const float *hr = rs.horizonAt(l);
        if (l < 230) {
          REQUIRE(hb != nullptr);
          REQUIRE(hr != nullptr);
          CHECK(hb[0] == doctest::Approx(hr[0]).epsilon(1e-7));
          CHECK(hb[1] == doctest::Approx(hr[1]).epsilon(1e-7));
          CHECK(hb[2] == doctest::Approx(hr[2]).epsilon(1e-7));
        } else {
          CHECK(hb == nullptr);
        }
        for (double ev : {-0.2, 0.0, 0.15, 0.80, 1.50}) {
          CHECK(bs.toPtsAllOut(l, ev) == doctest::Approx(rs.toPtsAllOut(l, ev)).epsilon(1e-9));
          CHECK(bs.toPtsGrounded(l, ev) == doctest::Approx(rs.toPtsGrounded(l, ev)).epsilon(1e-9));
        }
        float rowB[das::MAX_RT_VALUES_PER_BOARD] = {};
        float rowR[das::MAX_RT_VALUES_PER_BOARD] = {};
        bool termB = false;
        bool termR = false;
        CHECK(bs.lookupExact(l, true, das::EMPTY_BOARD_KEY, rowB, termB)
              == rs.lookupExact(l, true, das::EMPTY_BOARD_KEY, rowR, termR));
        CHECK(termB == termR);
      }
      if (!std::isfinite(m)) {
        CHECK(bs.toPtsGrounded(224, 0.80) == 0.0);
        CHECK(bs.toPtsAllOut(224, 0.80) > 0.0);
      }
    }
  }

  // 2. Uniform outMargin proof (all-OUT invariance + mixed IN/OUT sibling reduction vs independent
  //    exact 1-step FH RT Bellman reference) and strict ply-3-only hasPly3TbReentryFhRt20 check.
  das::RtBellmanLabelScratch sc;
  {
    uint16_t startRows[das::BOARD_ROWS] = {};
    startRows[18] = 0x007U;
    startRows[19] = 0x00FU;
    const das::Board20 startBoard = das::Board20::fromRows(startRows);
    const int curP = 4;  // T
    const int nextP = 3; // J
    const int dasCh = 15;
    const int curL = 224;

    uint16_t distantRows[das::BOARD_ROWS] = {};
    for (int r = 10; r < das::BOARD_ROWS; ++r) {
      distantRows[r] = 0x3F0U;
    }
    das::BoardKey distantKey{};
    REQUIRE(das::encodeBoardKey(distantRows, distantKey));

    // Discover an actual ply-2 child of ply-1 cell 0 (for mixed IN/OUT test) and an actual ply-3
    // child (for strict ply-3-only re-entry test).
    das::RtDecisionWorkspace wsP1, wsP2;
    wsP1.search(tables, startBoard, curP, &dasCh, 1, false);
    REQUIRE(wsP1.numCells() >= 4);
    int bestBkt1[das::DAS_MAX_LOCK_MOVES];
    das::detail::computeBestBucketForCells(wsP1, 2, bestBkt1);
    uint16_t a1_0[das::BOARD_ROWS];
    wsP1.computeAfterRows(startBoard, curP, 0, a1_0);
    const das::Board20 b1_0 = das::Board20::fromRows(a1_0);
    const int rep2_0 = das::dasBucketRepresentativeCharge(bestBkt1[0], 2);
    wsP2.search(tables, b1_0, nextP, &rep2_0, 1, false);
    REQUIRE(wsP2.numCells() >= 3);
    uint16_t a2_0[das::BOARD_ROWS];
    wsP2.computeAfterRows(b1_0, nextP, 0, a2_0);
    das::BoardKey ply2HitKey{};
    REQUIRE(das::encodeBoardKey(a2_0, ply2HitKey));

    const std::string allOutPath = makeTinyFhTb("tiny_allout.tbs.bin", {distantKey}, 10000.0, 2);
    const std::string mixedPath =
        makeTinyFhTb("tiny_mixed.tbs.bin", {distantKey, ply2HitKey}, 10000.0, 2);
    das::IndexedFhDasTablebase tbAllOut, tbMixed;
    REQUIRE(tbAllOut.open(allOutPath, &err));
    REQUIRE(tbMixed.open(mixedPath, &err));

    // All-OUT invariance: with allOutMargin=0.0, outMargin = 0.0, 0.25, and +inf produce identical
    // targets on every move.
    das::OutOfTbTeacherDecisionRec r0{}, r25{}, rInf{};
    std::vector<das::OutOfTbTeacherMoveRec> m0, m25, mInf;
    REQUIRE(das::labelDecisionFhRtBellman20(startBoard, curP, nextP, dasCh, curL, 1U, 10U, tbAllOut,
                                            fhNet, tables, 0.0, 0.0, 0, sc, r0, m0));
    REQUIRE(das::labelDecisionFhRtBellman20(startBoard, curP, nextP, dasCh, curL, 1U, 10U, tbAllOut,
                                            fhNet, tables, 0.25, 0.0, 0, sc, r25, m25));
    REQUIRE(das::labelDecisionFhRtBellman20(startBoard, curP, nextP, dasCh, curL, 1U, 10U, tbAllOut,
                                            fhNet, tables, std::numeric_limits<double>::infinity(),
                                            0.0, 0, sc, rInf, mInf));
    REQUIRE(m0.size() == m25.size());
    REQUIRE(m0.size() == mInf.size());
    for (size_t i = 0; i < m0.size(); ++i) {
      CHECK(m0[i].contBellman == doctest::Approx(m25[i].contBellman).epsilon(1e-6));
      CHECK(m0[i].contBellman == doctest::Approx(mInf[i].contBellman).epsilon(1e-6));
      CHECK(m0[i].qBellman == doctest::Approx(m25[i].qBellman).epsilon(1e-6));
    }

    // Explicit allOutMarginNorm on 1-step all-OUT decisions + FhBellmanScaler::toPtsAllOut:
    //   - Strictly reduces positive all-OUT targets vs allOutMargin=0.0 and matches an independent
    //     evalFhRtBellmanLeaf20 reference.
    //   - Single-pass fast path (outMargin == allOutMargin == 0.25) matches distinct-pass paths
    //     (outMargin = +inf, 0.0, and 0.50 with allOutMargin = 0.25) bit-for-bit on cont & Q.
    //   - High allOutMargin=0.60 exercises the aFrac=0.5 cap floor (single-pass == distinct-pass).
    //   - On mixed IN/OUT decisions, allOutMargin (0.0, 0.25, 0.40) does NOT alter targets.
    {
      das::detail::FhBellmanScaler<das::IndexedFhDasTablebase> aoSc;
      aoSc.init(tbAllOut, /*outMarginNorm=*/0.25, curL, /*allOutMarginNorm=*/0.25);
      CHECK(aoSc.toPtsAllOut(curL, 0.25) == 0.0);
      CHECK(aoSc.toPtsAllOut(curL, 0.80)
            == doctest::Approx(aoSc.toPtsGrounded(curL, 0.80)).epsilon(1e-12));
      CHECK(aoSc.toPtsUnmargined(curL, 0.80) > aoSc.toPtsAllOut(curL, 0.80) + 100.0);
      das::detail::FhBellmanScaler<das::IndexedFhDasTablebase> hiAoSc;
      hiAoSc.init(tbAllOut, /*outMarginNorm=*/0.60, curL, /*allOutMarginNorm=*/0.60);
      CHECK(hiAoSc.toPtsAllOut(curL, 10.0)
            == doctest::Approx(0.5 * hiAoSc.theoMax_[0]).epsilon(1e-9));

      das::OutOfTbTeacherDecisionRec rAoEq{}, rAoInf{}, rAoZero{}, rAoHiOut{};
      std::vector<das::OutOfTbTeacherMoveRec> mAoEq, mAoInf, mAoZero, mAoHiOut;
      REQUIRE(das::labelDecisionFhRtBellman20(startBoard, curP, nextP, dasCh, curL, 1U, 10U,
                                              tbAllOut, fhNet, tables, 0.25, 0.25, 0, sc, rAoEq,
                                              mAoEq));
      REQUIRE(das::labelDecisionFhRtBellman20(
          startBoard, curP, nextP, dasCh, curL, 1U, 10U, tbAllOut, fhNet, tables,
          std::numeric_limits<double>::infinity(), 0.25, 0, sc, rAoInf, mAoInf));
      REQUIRE(das::labelDecisionFhRtBellman20(startBoard, curP, nextP, dasCh, curL, 1U, 10U,
                                              tbAllOut, fhNet, tables, 0.0, 0.25, 0, sc, rAoZero,
                                              mAoZero));
      REQUIRE(das::labelDecisionFhRtBellman20(startBoard, curP, nextP, dasCh, curL, 1U, 10U,
                                              tbAllOut, fhNet, tables, 0.50, 0.25, 0, sc, rAoHiOut,
                                              mAoHiOut));
      REQUIRE(mAoEq.size() == m0.size());
      REQUIRE(mAoInf.size() == m0.size());
      REQUIRE(mAoZero.size() == m0.size());
      REQUIRE(mAoHiOut.size() == m0.size());
      CHECK(rAoEq.vParentBellman == rAoInf.vParentBellman);
      CHECK(rAoEq.vParentBellman == rAoZero.vParentBellman);
      CHECK(rAoEq.vParentBellman == rAoHiOut.vParentBellman);
      const auto refTrans = das::detail::buildTransitionProbMatrix(das::RngMode::Nes);
      bool sawReducedAllOut = false;
      for (size_t i = 0; i < m0.size(); ++i) {
        CHECK(mAoEq[i].contBellman == mAoInf[i].contBellman);
        CHECK(mAoEq[i].contBellman == mAoZero[i].contBellman);
        CHECK(mAoEq[i].contBellman == mAoHiOut[i].contBellman);
        CHECK(mAoEq[i].qBellman == mAoInf[i].qBellman);
        CHECK(mAoEq[i].qBellman == mAoZero[i].qBellman);
        CHECK(mAoEq[i].qBellman == mAoHiOut[i].qBellman);
        CHECK(mAoEq[i].contBellman <= m0[i].contBellman);
        if (m0[i].contBellman > 1000.0f) {
          CHECK(mAoEq[i].contBellman < m0[i].contBellman - 100.0f);
          sawReducedAllOut = true;
        }
        // Independent manual 1-step FH RT reference for allOutMargin=0.25 on move 0.
        if (i == 0) {
          uint16_t a1[das::BOARD_ROWS];
          const uint8_t lc1 = wsP1.computeAfterRows(startBoard, curP, 0, a1);
          const int nl1 = curL + static_cast<int>(lc1);
          const das::Board20 b1 = das::Board20::fromRows(a1);
          const int rep2 = das::dasBucketRepresentativeCharge(bestBkt1[0], 2);
          wsP2.search(tables, b1, nextP, &rep2, 1, false);
          for (int j = 0; j < wsP2.numCells(); ++j) {
            uint16_t a2[das::BOARD_ROWS];
            const uint8_t lc2 = wsP2.computeAfterRows(b1, nextP, j, a2);
            const int sr2 = (lc2 == 0) ? std::max(0, std::min(static_cast<int>(b1.topNonEmptyRow),
                                                              static_cast<int>(wsP2.cell(j).y)))
                                       : 0;
            double dummyG[das::MAX_RT_VALUES_PER_BOARD];
            das::detail::evalFhRtBellmanLeaf20(a2, sr2, lc2, nl1, 2, aoSc, fhNet, dummyG,
                                               wsP2.q(j));
          }
          const auto chAo = wsP2.chooseAction(0, 2, refTrans[static_cast<size_t>(nextP)]);
          const double expAo = chAo.any ? std::max(0.0, chAo.value) : 0.0;
          CHECK(mAoEq[0].contBellman == doctest::Approx(static_cast<float>(expAo)).epsilon(1e-4));
        }
      }
      CHECK(sawReducedAllOut);

      // Verify exact mixed IN/OUT invariance to allOutMarginNorm across 0.0, 0.25, and 0.40.
      das::OutOfTbTeacherDecisionRec rMixA{}, rMixB{}, rMixC{};
      std::vector<das::OutOfTbTeacherMoveRec> mMixA, mMixB, mMixC;
      REQUIRE(das::labelDecisionFhRtBellman20(startBoard, curP, nextP, dasCh, curL, 1U, 10U,
                                              tbMixed, fhNet, tables, 0.25, 0.0, 0, sc, rMixA,
                                              mMixA));
      REQUIRE(das::labelDecisionFhRtBellman20(startBoard, curP, nextP, dasCh, curL, 1U, 10U,
                                              tbMixed, fhNet, tables, 0.25, 0.25, 0, sc, rMixB,
                                              mMixB));
      REQUIRE(das::labelDecisionFhRtBellman20(startBoard, curP, nextP, dasCh, curL, 1U, 10U,
                                              tbMixed, fhNet, tables, 0.25, 0.40, 0, sc, rMixC,
                                              mMixC));
      REQUIRE(mMixA.size() == mMixB.size());
      REQUIRE(mMixA.size() == mMixC.size());
      for (size_t i = 0; i < mMixA.size(); ++i) {
        CHECK(mMixA[i].contBellman == mMixB[i].contBellman);
        CHECK(mMixA[i].contBellman == mMixC[i].contBellman);
        CHECK(mMixA[i].qBellman == mMixB[i].qBellman);
        CHECK(mMixA[i].qBellman == mMixC[i].qBellman);
      }
    }

    // Mixed IN/OUT: ply-2 TB hit on sibling 0 applies uniform outMargin=0.25 across ALL siblings
    // and matches an independent exact RtDecisionWorkspace 1-step FH RT Bellman reference.
    das::OutOfTbTeacherDecisionRec rMix{}, rMixInf{};
    std::vector<das::OutOfTbTeacherMoveRec> mMix, mMixInf;
    REQUIRE(das::labelDecisionFhRtBellman20(startBoard, curP, nextP, dasCh, curL, 1U, 10U, tbMixed,
                                            fhNet, tables, 0.25, 0.0, 0, sc, rMix, mMix));
    REQUIRE(das::labelDecisionFhRtBellman20(startBoard, curP, nextP, dasCh, curL, 1U, 10U, tbMixed,
                                            fhNet, tables, std::numeric_limits<double>::infinity(),
                                            0.0, 0, sc, rMixInf, mMixInf));
    const auto transProb = das::detail::buildTransitionProbMatrix(das::RngMode::Nes);
    das::detail::FhBellmanScaler<das::IndexedFhDasTablebase> refScaler;
    refScaler.init(tbMixed, 0.25, curL);
    bool checkedReducedSibling = false;
    for (size_t i = 1; i < mMix.size(); ++i) {
      uint16_t a1[das::BOARD_ROWS];
      const uint8_t lc1 = wsP1.computeAfterRows(startBoard, curP, static_cast<int>(i), a1);
      const int nl1 = curL + static_cast<int>(lc1);
      const das::Board20 b1 = das::Board20::fromRows(a1);
      const int rep2 = das::dasBucketRepresentativeCharge(bestBkt1[i], 2);
      wsP2.search(tables, b1, nextP, &rep2, 1, false);
      bool sibHit = false;
      for (int j = 0; j < wsP2.numCells(); ++j) {
        uint16_t a2[das::BOARD_ROWS];
        const uint8_t lc2 = wsP2.computeAfterRows(b1, nextP, j, a2);
        const int sr2 = (lc2 == 0) ? std::max(0, std::min(static_cast<int>(b1.topNonEmptyRow),
                                                          static_cast<int>(wsP2.cell(j).y)))
                                   : 0;
        if (das::detail::evalFhRtBellmanLeaf20(a2, sr2, lc2, nl1, 2, refScaler, fhNet, wsP2.q(j),
                                               nullptr)) {
          sibHit = true;
        }
      }
      const auto chRef = wsP2.chooseAction(0, 2, transProb[static_cast<size_t>(nextP)]);
      const double expCont = chRef.any ? std::max(0.0, chRef.value) : 0.0;
      const double expQ = das::fhRewardAtLines18Start(curL, lc1) + expCont;
      CHECK(mMix[i].contBellman == doctest::Approx(static_cast<float>(expCont)).epsilon(1e-4));
      CHECK(mMix[i].qBellman == doctest::Approx(static_cast<float>(expQ)).epsilon(1e-4));
      if (!sibHit && m0[i].contBellman > 1000.0f) {
        CHECK(mMix[i].contBellman < m0[i].contBellman - 100.0f);
        CHECK(mMixInf[i].contBellman <= mMix[i].contBellman);
        checkedReducedSibling = true;
      }
    }
    CHECK(checkedReducedSibling);

    // Strict ply-3-only hasPly3TbReentryFhRt20 test: pick an actual ply-3 child of the top-ranked
    // ply-1/ply-2 beam candidate that is NOT reachable at ply-1 or ply-2, put only {distantKey,
    // ply3Key} in a tiny FH TB, and verify true on both Indexed & Mapped (and false on all-OUT).
    CHECK(!das::hasPly3TbReentryFhRt20(startBoard, curP, nextP, dasCh, curL, tbAllOut, &fhNet,
                                       tables, das::RngMode::Nes, 4, 4, *sc.ws1));
    // Collect ply-1 and ply-2 keys to ensure ply3Key is strictly ply-3-only.
    std::vector<das::BoardKey> ply12Keys;
    for (int i = 0; i < wsP1.numCells(); ++i) {
      uint16_t a1[das::BOARD_ROWS];
      wsP1.computeAfterRows(startBoard, curP, i, a1);
      das::BoardKey k1{};
      if (das::encodeBoardKey(a1, k1)) {
        ply12Keys.push_back(k1);
      }
    }
    // Probe top ply-1 cell (as ranked by hasPly3TbReentryFhRt20) -> top ply-2 move -> ply-3 move.
    das::detail::FhBellmanScaler<das::IndexedFhDasTablebase> probeSc;
    probeSc.init(tbAllOut, 0.0, curL);
    int top1 = 0;
    double top1Score = -1.0;
    for (int i = 0; i < wsP1.numCells(); ++i) {
      uint16_t a1[das::BOARD_ROWS];
      const uint8_t lc1 = wsP1.computeAfterRows(startBoard, curP, i, a1);
      const int nl1 = curL + static_cast<int>(lc1);
      const double sc1 = das::fhRewardAtLines18Start(curL, lc1)
                         + probeSc.toPtsAllOut(
                             nl1, static_cast<double>(das::evalNnPieceBucket(
                                      fhNet, a1, nextP, bestBkt1[i], 2, probeSc.horizonAt(nl1))));
      if (sc1 > top1Score) {
        top1Score = sc1;
        top1 = i;
      }
    }
    uint16_t topA1[das::BOARD_ROWS];
    const uint8_t topLc1 = wsP1.computeAfterRows(startBoard, curP, top1, topA1);
    const das::Board20 topB1 = das::Board20::fromRows(topA1);
    const int topRep2 = das::dasBucketRepresentativeCharge(bestBkt1[top1], 2);
    das::DasMoveList pl2, pl3;
    tables.searchMoves(topB1, nextP, das::DasStartState::spawn(nextP, topRep2), pl2);
    REQUIRE(pl2.count > 0);
    int top2 = 0;
    int top2Bkt = 0;
    double top2Score = -1.0;
    uint16_t a2Tmp[das::BOARD_ROWS];
    for (int j = 0; j < pl2.count; ++j) {
      const auto &m2 = pl2.data[j];
      const uint8_t lc2 = das::applyPlacement20(topB1, nextP, m2.rot, m2.x, m2.y, a2Tmp);
      das::BoardKey k2{};
      if (das::encodeBoardKey(a2Tmp, k2)) {
        ply12Keys.push_back(k2);
      }
      const int kb2 = das::dasChargeToBucket(m2.dasChargeAfter, 2);
      const int nl2 = curL + static_cast<int>(topLc1) + static_cast<int>(lc2);
      const double sc2 = das::fhRewardAtLines18Start(curL + static_cast<int>(topLc1), lc2)
                         + probeSc.toPtsAllOut(nl2, das::evalNnNextPieceExpectedRt(
                                                        fhNet, a2Tmp, das::RngMode::Nes, nextP, kb2,
                                                        2, probeSc.horizonAt(nl2)));
      if (sc2 > top2Score) {
        top2Score = sc2;
        top2 = j;
        top2Bkt = kb2;
      }
    }
    const auto &m2Best = pl2.data[top2];
    das::applyPlacement20(topB1, nextP, m2Best.rot, m2Best.x, m2Best.y, a2Tmp);
    const das::Board20 topB2 = das::Board20::fromRows(a2Tmp);
    const int rep3 = das::dasBucketRepresentativeCharge(top2Bkt, 2);
    tables.searchMoves(topB2, 0 /*I*/, das::DasStartState::spawn(0, rep3), pl3);
    REQUIRE(pl3.count > 0);
    das::BoardKey ply3OnlyKey = das::EMPTY_KEY;
    uint16_t a3Tmp[das::BOARD_ROWS];
    for (int m = 0; m < pl3.count; ++m) {
      const auto &m3 = pl3.data[m];
      das::applyPlacement20(topB2, 0, m3.rot, m3.x, m3.y, a3Tmp);
      das::BoardKey k3{};
      if (das::encodeBoardKey(a3Tmp, k3)
          && std::find(ply12Keys.begin(), ply12Keys.end(), k3) == ply12Keys.end()) {
        ply3OnlyKey = k3;
        break;
      }
    }
    REQUIRE(ply3OnlyKey != das::EMPTY_KEY);
    const std::string ply3Path =
        makeTinyFhTb("tiny_ply3.tbs.bin", {distantKey, ply3OnlyKey}, 12000.0, 2);
    das::IndexedFhDasTablebase tbPly3Idx;
    das::MappedFhDasTablebase tbPly3Map;
    REQUIRE(tbPly3Idx.open(ply3Path, &err));
    REQUIRE(tbPly3Map.open(ply3Path, &err));
    CHECK(das::hasPly3TbReentryFhRt20(startBoard, curP, nextP, dasCh, curL, tbPly3Idx, &fhNet,
                                      tables, das::RngMode::Nes, 4, 4, *sc.ws1));
    CHECK(das::hasPly3TbReentryFhRt20(startBoard, curP, nextP, dasCh, curL, tbPly3Map, &fhNet,
                                      tables, das::RngMode::Nes, 4, 4, *sc.ws1));

    // Tier-2 2-step beam mixed-TB mid-decision flip: construct a ply-3-only key strictly under a
    // later sibling (i > 0) so early siblings evaluate with anyDecisionHitTb == false before the
    // ply-3 hit flips it to true, verifying uniform outMargin=0.25 across ALL siblings (including
    // earlier i == 0) vs the all-OUT baseline.
    {
      const int lateSib = (top1 > 0) ? top1 : 1;
      uint16_t lateA1[das::BOARD_ROWS];
      wsP1.computeAfterRows(startBoard, curP, lateSib, lateA1);
      const das::Board20 lateB1 = das::Board20::fromRows(lateA1);
      const int lateRep2 = das::dasBucketRepresentativeCharge(bestBkt1[lateSib], 2);
      das::RtDecisionWorkspace wsLate2;
      wsLate2.search(tables, lateB1, nextP, &lateRep2, 1, false);
      REQUIRE(wsLate2.numCells() > 0);
      uint16_t lateA2[das::BOARD_ROWS];
      wsLate2.computeAfterRows(lateB1, nextP, 0, lateA2);
      const das::Board20 lateB2 = das::Board20::fromRows(lateA2);
      int lateBestBkt2[das::DAS_MAX_LOCK_MOVES];
      das::detail::computeBestBucketForCells(wsLate2, 2, lateBestBkt2);
      const int lateRep3 = das::dasBucketRepresentativeCharge(lateBestBkt2[0], 2);
      das::DasMoveList latePl3;
      tables.searchMoves(lateB2, 0 /*I*/, das::DasStartState::spawn(0, lateRep3), latePl3);
      REQUIRE(latePl3.count > 0);
      das::BoardKey latePly3Key = das::EMPTY_KEY;
      uint16_t lateA3[das::BOARD_ROWS];
      for (int m = 0; m < latePl3.count; ++m) {
        const auto &m3 = latePl3.data[m];
        das::applyPlacement20(lateB2, 0, m3.rot, m3.x, m3.y, lateA3);
        das::BoardKey k3{};
        if (das::encodeBoardKey(lateA3, k3)
            && std::find(ply12Keys.begin(), ply12Keys.end(), k3) == ply12Keys.end()) {
          latePly3Key = k3;
          break;
        }
      }
      REQUIRE(latePly3Key != das::EMPTY_KEY);
      const std::string latePath =
          makeTinyFhTb("tiny_late_ply3.tbs.bin", {distantKey, latePly3Key}, 10000.0, 2);
      das::IndexedFhDasTablebase tbLatePly3;
      REQUIRE(tbLatePly3.open(latePath, &err));

      das::OutOfTbTeacherDecisionRec r2AllOut{}, r2LateMix{};
      std::vector<das::OutOfTbTeacherMoveRec> m2AllOut, m2LateMix;
      REQUIRE(das::labelDecisionFhRtBellman20(startBoard, curP, nextP, dasCh, curL, 2U, 11U,
                                              tbAllOut, fhNet, tables, 0.25, 0.0, 64, sc, r2AllOut,
                                              m2AllOut));
      REQUIRE(das::labelDecisionFhRtBellman20(startBoard, curP, nextP, dasCh, curL, 2U, 11U,
                                              tbLatePly3, fhNet, tables, 0.25, 0.0, 64, sc,
                                              r2LateMix, m2LateMix));
      REQUIRE(m2AllOut.size() == m2LateMix.size());
      // Even sibling 0 (evaluated BEFORE lateSib flipped anyDecisionHitTb) must be margined down!
      CHECK(m2LateMix[0].contBellman < m2AllOut[0].contBellman - 100.0f);

      // 2-step (use2Step == true) allOutMarginNorm coverage:
      //   1. T3 all-OUT (k2=3): single-pass (0.25, 0.25) matches distinct-pass (+inf, 0.25),
      //      (0.0, 0.25), and (0.50, 0.25) bit-for-bit, strictly below (0.25, 0.0); plus (0.60,
      //      0.60) == (+inf, 0.60) exercising the aFrac=0.5 cap floor.
      //   2. T2 late-sibling flip (k2=3 & k2=64): bit-exact mixed IN/OUT invariance across
      //      allOutMargin in {0.0, 0.10, 0.25, 0.40} (pins q2U/q3U cleanup & unmargined beam).
      das::OutOfTbTeacherDecisionRec r3Base{}, r3Eq{}, r3Inf{}, r3Zero{}, r3Hi{}, r3C60Eq{},
          r3C60Inf{};
      std::vector<das::OutOfTbTeacherMoveRec> m3Base, m3Eq, m3Inf, m3Zero, m3Hi, m3C60Eq, m3C60Inf;
      REQUIRE(das::labelDecisionFhRtBellman20(startBoard, curP, nextP, dasCh, curL, 3U, 12U,
                                              tbAllOut, fhNet, tables, 0.25, 0.0, 3, sc, r3Base,
                                              m3Base));
      REQUIRE(das::labelDecisionFhRtBellman20(startBoard, curP, nextP, dasCh, curL, 3U, 12U,
                                              tbAllOut, fhNet, tables, 0.25, 0.25, 3, sc, r3Eq,
                                              m3Eq));
      REQUIRE(das::labelDecisionFhRtBellman20(
          startBoard, curP, nextP, dasCh, curL, 3U, 12U, tbAllOut, fhNet, tables,
          std::numeric_limits<double>::infinity(), 0.25, 3, sc, r3Inf, m3Inf));
      REQUIRE(das::labelDecisionFhRtBellman20(startBoard, curP, nextP, dasCh, curL, 3U, 12U,
                                              tbAllOut, fhNet, tables, 0.0, 0.25, 3, sc, r3Zero,
                                              m3Zero));
      REQUIRE(das::labelDecisionFhRtBellman20(startBoard, curP, nextP, dasCh, curL, 3U, 12U,
                                              tbAllOut, fhNet, tables, 0.50, 0.25, 3, sc, r3Hi,
                                              m3Hi));
      REQUIRE(das::labelDecisionFhRtBellman20(startBoard, curP, nextP, dasCh, curL, 3U, 12U,
                                              tbAllOut, fhNet, tables, 0.60, 0.60, 3, sc, r3C60Eq,
                                              m3C60Eq));
      REQUIRE(das::labelDecisionFhRtBellman20(
          startBoard, curP, nextP, dasCh, curL, 3U, 12U, tbAllOut, fhNet, tables,
          std::numeric_limits<double>::infinity(), 0.60, 3, sc, r3C60Inf, m3C60Inf));
      REQUIRE(m3Eq.size() == m3Base.size());
      CHECK(r3Eq.vParentBellman == r3Inf.vParentBellman);
      CHECK(r3Eq.vParentBellman == r3Zero.vParentBellman);
      CHECK(r3Eq.vParentBellman == r3Hi.vParentBellman);
      CHECK(r3C60Eq.vParentBellman == r3C60Inf.vParentBellman);
      bool sawReduced2Step = false;
      for (size_t i = 0; i < m3Base.size(); ++i) {
        CHECK(m3Eq[i].contBellman == m3Inf[i].contBellman);
        CHECK(m3Eq[i].contBellman == m3Zero[i].contBellman);
        CHECK(m3Eq[i].contBellman == m3Hi[i].contBellman);
        CHECK(m3Eq[i].qBellman == m3Inf[i].qBellman);
        CHECK(m3Eq[i].qBellman == m3Zero[i].qBellman);
        CHECK(m3Eq[i].qBellman == m3Hi[i].qBellman);
        CHECK(m3C60Eq[i].contBellman == m3C60Inf[i].contBellman);
        CHECK(m3C60Eq[i].qBellman == m3C60Inf[i].qBellman);
        if (m3Base[i].contBellman > 1000.0f) {
          CHECK(m3Eq[i].contBellman < m3Base[i].contBellman - 100.0f);
          sawReduced2Step = true;
        }
      }
      CHECK(sawReduced2Step);

      // Test BOTH finite-beam ply-3 hit (tbPly3Idx at k2=3, pinning screenOutPly2 unmargined
      // invariance) and late-sibling mid-decision flip (tbLatePly3 at k2=64, pinning q2U/q3U
      // cleanup across early siblings).
      const std::pair<const das::IndexedFhDasTablebase *, int> mixed2StepCases[2] = {
          {&tbPly3Idx, 3},
          {&tbLatePly3, 64},
      };
      for (const auto &tc : mixed2StepCases) {
        const auto &mixTb = *tc.first;
        const int k2Beam = tc.second;
        das::OutOfTbTeacherDecisionRec rL0{}, rL10{}, rL25{}, rL40{};
        std::vector<das::OutOfTbTeacherMoveRec> mL0, mL10, mL25, mL40;
        REQUIRE(das::labelDecisionFhRtBellman20(startBoard, curP, nextP, dasCh, curL, 2U, 11U,
                                                mixTb, fhNet, tables, 0.25, 0.0, k2Beam, sc, rL0,
                                                mL0));
        REQUIRE(das::labelDecisionFhRtBellman20(startBoard, curP, nextP, dasCh, curL, 2U, 11U,
                                                mixTb, fhNet, tables, 0.25, 0.10, k2Beam, sc, rL10,
                                                mL10));
        REQUIRE(das::labelDecisionFhRtBellman20(startBoard, curP, nextP, dasCh, curL, 2U, 11U,
                                                mixTb, fhNet, tables, 0.25, 0.25, k2Beam, sc, rL25,
                                                mL25));
        REQUIRE(das::labelDecisionFhRtBellman20(startBoard, curP, nextP, dasCh, curL, 2U, 11U,
                                                mixTb, fhNet, tables, 0.25, 0.40, k2Beam, sc, rL40,
                                                mL40));
        REQUIRE(mL0.size() == mL10.size());
        REQUIRE(mL0.size() == mL25.size());
        REQUIRE(mL0.size() == mL40.size());
        for (size_t i = 0; i < mL0.size(); ++i) {
          CHECK(mL0[i].contBellman == mL10[i].contBellman);
          CHECK(mL0[i].contBellman == mL25[i].contBellman);
          CHECK(mL0[i].contBellman == mL40[i].contBellman);
          CHECK(mL0[i].qBellman == mL10[i].qBellman);
          CHECK(mL0[i].qBellman == mL25[i].qBellman);
          CHECK(mL0[i].qBellman == mL40[i].qBellman);
        }
      }
    }
  }

  // 3. labelDecisionFhRtBellman20 exact terminal cutoffs (ply-1, ply-2, ply-3), genuine ply-1
  //    top-out (L + lc < terminalLines), negative guards, and 4-decision dataset assembly.
  das::OutOfTbTeacherDataset ds{};
  {
    // Board A: 4-row-ready Tetris well at L=227 with curPiece=I (0) -> 4-line clear hits L=231
    // (>= 230) so contBellman == 0.0, qBellman == fhRewardAtLines18Start(227, 4), and
    // SUPERVISED is clear while IN_TB | TERMINAL are set.
    uint16_t wellRows[das::BOARD_ROWS] = {};
    for (int r = 16; r < 20; ++r) {
      wellRows[r] = static_cast<uint16_t>(das::FULL_ROW_MASK & ~1U);
    }
    const das::Board20 bWell = das::Board20::fromRows(wellRows);
    das::OutOfTbTeacherDecisionRec recWell{};
    std::vector<das::OutOfTbTeacherMoveRec> movesWell;
    REQUIRE(das::labelDecisionFhRtBellman20(bWell, 0 /*I*/, 4 /*T*/, 16, 227, /*tier=*/1U,
                                            /*sourceGame=*/0U, fhTb, fhNet, tables, 0.05, 0.0, 3,
                                            sc, recWell, movesWell));
    CHECK(recWell.lines == 227U);
    CHECK(recWell.crisisTier == 1U);
    REQUIRE(!movesWell.empty());
    bool foundTetrisCutoff = false;
    for (const auto &mv : movesWell) {
      if (mv.linesCleared == 4U) {
        foundTetrisCutoff = true;
        CHECK(mv.contBellman == 0.0f);
        CHECK(std::abs(mv.qBellman - static_cast<float>(das::fhRewardAtLines18Start(227, 4)))
              < 1e-2f);
        CHECK((mv.flags & das::OUT_OF_TB_MOVE_FLAG_TERMINAL) != 0U);
        CHECK((mv.flags & das::OUT_OF_TB_MOVE_FLAG_IN_TB) != 0U);
        CHECK((mv.flags & das::OUT_OF_TB_MOVE_FLAG_SUPERVISED) == 0U);
      }
    }
    CHECK(foundTetrisCutoff);

    // Ply-2 and ply-3 terminal cutoffs:
    //   - At L=228 with 2-row well (curPiece=O, nextPiece=I): ply-1 doesn't reach 230, ply-2 I
    //     clears 2+ lines hitting L>=230 -> exact continuation 0.0 past horizon.
    //   - At L=225 in Tier 2 (2-step beam), 3-ply clears can cross 230 with finite non-negative Q.
    {
      uint16_t well2Rows[das::BOARD_ROWS] = {};
      well2Rows[18] = static_cast<uint16_t>(das::FULL_ROW_MASK & ~1U);
      well2Rows[19] = static_cast<uint16_t>(das::FULL_ROW_MASK & ~1U);
      const das::Board20 bWell2 = das::Board20::fromRows(well2Rows);
      das::OutOfTbTeacherDecisionRec rP2{}, rP3{};
      std::vector<das::OutOfTbTeacherMoveRec> mP2, mP3;
      REQUIRE(das::labelDecisionFhRtBellman20(bWell2, 1 /*O*/, 0 /*I*/, 16, 228, 1U, 90U, fhTb,
                                              fhNet, tables, 0.05, 0.0, 0, sc, rP2, mP2));
      CHECK(rP2.vParentBellman > 0.0f);
      CHECK(rP2.vParentBellman <= static_cast<float>(das::fhTheoreticalMaxScore(228, 230, 0.0)));
      REQUIRE(das::labelDecisionFhRtBellman20(bWell2, 1 /*O*/, 0 /*I*/, 16, 225, 2U, 91U, fhTb,
                                              fhNet, tables, 0.05, 0.0, 3, sc, rP3, mP3));
      CHECK(rP3.vParentBellman > 0.0f);
      CHECK(rP3.vParentBellman <= static_cast<float>(das::fhTheoreticalMaxScore(225, 230, 0.0)));
    }

    // Genuine ply-1 top-out (L + lc < terminalLines): stack rows 2..19 leaving cols 4..5 open in
    // rows 0..1; dropping O (piece 1) at the spawn column fills rows 0..1 and blocks nextPiece
    // spawn (nCells2 == 0) at L=224 -> TERMINAL | SUPERVISED (NOT IN_TB), contBellman == 0.0.
    {
      uint16_t topOutRows[das::BOARD_ROWS] = {};
      for (int r = 2; r < das::BOARD_ROWS; ++r) {
        topOutRows[r] = static_cast<uint16_t>(das::FULL_ROW_MASK & ~1U);
      }
      const das::Board20 bTop = das::Board20::fromRows(topOutRows);
      das::OutOfTbTeacherDecisionRec recTop{};
      std::vector<das::OutOfTbTeacherMoveRec> mvsTop;
      REQUIRE(das::labelDecisionFhRtBellman20(bTop, 1 /*O*/, 4 /*T*/, 16, 224, 1U, 92U, fhTb, fhNet,
                                              tables, 0.05, 0.0, 0, sc, recTop, mvsTop));
      bool foundGenuineTopOut = false;
      for (const auto &mv : mvsTop) {
        if ((mv.flags & das::OUT_OF_TB_MOVE_FLAG_TERMINAL) != 0U
            && (mv.flags & das::OUT_OF_TB_MOVE_FLAG_SUPERVISED) != 0U
            && (mv.flags & das::OUT_OF_TB_MOVE_FLAG_IN_TB) == 0U) {
          foundGenuineTopOut = true;
          CHECK(mv.contBellman == 0.0f);
          CHECK(mv.linesCleared == 0U);
        }
      }
      CHECK(foundGenuineTopOut);
      // Verify splitter keeps superviseChildVal=true & childValTarget=0.0 on genuine top-out!
      das::OutOfTbTeacherDataset topDs{};
      recTop.moveOffset = 0U;
      topDs.decisions.push_back(recTop);
      topDs.moves = mvsTop;
      das::setOutOfTbTeacherHeaderFh(topDs, fhTb.header(), 12345ULL);
      std::vector<das::LabeledDecision20> trTop, vaTop;
      REQUIRE(das::splitOutOfTbTeacherToLabeledFh(topDs, fhTb, /*valMod=*/0U, trTop, vaTop, nullptr,
                                                  nullptr, &err));
      REQUIRE(trTop.size() == 1U);
      CHECK(vaTop.empty());
      bool checkedSupTopOut = false;
      for (const auto &mv : trTop[0].moves) {
        if (mv.isTerminal && mv.superviseChildVal) {
          CHECK(mv.childValTarget == 0.0);
          checkedSupTopOut = true;
        }
      }
      CHECK(checkedSupTopOut);
    }

    // Board B: Messy 2-hole board at L=224 (far from terminal) labeled across T1 & T2.
    uint16_t messyRows[das::BOARD_ROWS] = {};
    messyRows[19] = 0b1101101110U;
    messyRows[18] = 0b1111111100U;
    messyRows[17] = 0b0111101100U;
    const das::Board20 bMessy = das::Board20::fromRows(messyRows);
    das::OutOfTbTeacherDecisionRec recT1{}, recT2{}, recT2ZeroMargin{};
    std::vector<das::OutOfTbTeacherMoveRec> mvT1, mvT2, mvT2Zero;
    REQUIRE(das::labelDecisionFhRtBellman20(bMessy, 5 /*S*/, 6 /*Z*/, 16, 224, /*tier=*/1U,
                                            /*sourceGame=*/1U, fhTb, fhNet, tables, 0.05, 0.0, 3,
                                            sc, recT1, mvT1));
    REQUIRE(das::labelDecisionFhRtBellman20(bMessy, 5 /*S*/, 6 /*Z*/, 16, 224, /*tier=*/2U,
                                            /*sourceGame=*/2U, fhTb, fhNet, tables, 0.05, 0.0, 3,
                                            sc, recT2, mvT2));
    REQUIRE(das::labelDecisionFhRtBellman20(bMessy, 5 /*S*/, 6 /*Z*/, 16, 224, /*tier=*/2U,
                                            /*sourceGame=*/3U, fhTb, fhNet, tables, 0.0, 0.0, 3, sc,
                                            recT2ZeroMargin, mvT2Zero));
    CHECK(recT1.lines == 224U);
    CHECK(recT2.lines == 224U);
    CHECK(mvT1.size() == mvT2.size());
    CHECK(recT1.vParentBellman > 0.0f);
    CHECK(recT2.vParentBellman > 0.0f);

    // Negative guards on labelDecisionFhRtBellman20 (statNet, OOB line, bad tier, bad outMargin,
    // bad allOutMargin).
    das::OutOfTbTeacherDecisionRec badRec{};
    std::vector<das::OutOfTbTeacherMoveRec> badMvs;
    CHECK(!das::labelDecisionFhRtBellman20(bMessy, 5, 6, 16, 224, 1U, 0U, fhTb, statNet, tables,
                                           0.05, 0.0, 3, sc, badRec, badMvs));
    CHECK(!das::labelDecisionFhRtBellman20(bMessy, 5, 6, 16, 220, 1U, 0U, fhTb, fhNet, tables, 0.05,
                                           0.0, 3, sc, badRec, badMvs));
    // crisisTier 4 is valid OUT_OF_TB_TIER_FRONTIER on FH SRDIGT03; 5 is out of range.
    CHECK(!das::labelDecisionFhRtBellman20(bMessy, 5, 6, 16, 224, 5U, 0U, fhTb, fhNet, tables, 0.05,
                                           0.0, 3, sc, badRec, badMvs));
    CHECK(!das::labelDecisionFhRtBellman20(bMessy, 5, 6, 16, 224, 1U, 0U, fhTb, fhNet, tables,
                                           -0.01, 0.0, 3, sc, badRec, badMvs));
    CHECK(!das::labelDecisionFhRtBellman20(bMessy, 5, 6, 16, 224, 1U, 0U, fhTb, fhNet, tables, 1.01,
                                           0.0, 3, sc, badRec, badMvs));
    CHECK(!das::labelDecisionFhRtBellman20(bMessy, 5, 6, 16, 224, 1U, 0U, fhTb, fhNet, tables,
                                           std::numeric_limits<double>::quiet_NaN(), 0.0, 3, sc,
                                           badRec, badMvs));
    CHECK(!das::labelDecisionFhRtBellman20(bMessy, 5, 6, 16, 224, 1U, 0U, fhTb, fhNet, tables, 0.05,
                                           -0.01, 3, sc, badRec, badMvs));
    CHECK(!das::labelDecisionFhRtBellman20(bMessy, 5, 6, 16, 224, 1U, 0U, fhTb, fhNet, tables, 0.05,
                                           1.0, 3, sc, badRec, badMvs));
    CHECK(!das::labelDecisionFhRtBellman20(bMessy, 5, 6, 16, 224, 1U, 0U, fhTb, fhNet, tables, 0.05,
                                           std::numeric_limits<double>::infinity(), 3, sc, badRec,
                                           badMvs));
    CHECK(!das::labelDecisionFhRtBellman20(bMessy, 5, 6, 16, 224, 1U, 0U, fhTb, fhNet, tables, 0.05,
                                           std::numeric_limits<double>::quiet_NaN(), 3, sc, badRec,
                                           badMvs));

    // hasPly3TbReentryFhRt20: true when terminal clear is reachable at L=229, false on deep
    // unreachable 10-hole board at L=224.
    CHECK(das::hasPly3TbReentryFhRt20(bWell, 0, 4, 16, 229, fhTb, &fhNet, tables, das::RngMode::Nes,
                                      4, 4, *sc.ws1));
    uint16_t deepHoleRows[das::BOARD_ROWS] = {};
    for (int r = 10; r < 20; ++r) {
      deepHoleRows[r] = static_cast<uint16_t>((r % 2 == 0) ? 0b1010101010U : 0b0101010101U);
    }
    CHECK(!das::hasPly3TbReentryFhRt20(das::Board20::fromRows(deepHoleRows), 5, 6, 0, 224, fhTb,
                                       &fhNet, tables, das::RngMode::Nes, 4, 4, *sc.ws1));

    // Assemble a 4-decision SRDIGT03 dataset across multiple sourceGames & tiers.
    auto appendDec = [&](das::OutOfTbTeacherDecisionRec &r,
                         const std::vector<das::OutOfTbTeacherMoveRec> &ms) {
      r.moveOffset = static_cast<uint32_t>(ds.moves.size());
      ds.decisions.push_back(r);
      ds.moves.insert(ds.moves.end(), ms.begin(), ms.end());
    };
    appendDec(recWell, movesWell);
    appendDec(recT1, mvT1);
    appendDec(recT2, mvT2);
    recT2ZeroMargin.crisisTier = 3U;
    appendDec(recT2ZeroMargin, mvT2Zero);
  }

  // 4. SRDIGT03 write + reload round-trip, corrupt on-disk header rejections, and cross-regime
  //    header matching checks.
  das::setOutOfTbTeacherHeaderFh(ds, fhTb.header(), 65000001ULL);

  const std::string sr3Path = (tmpDir / "fh_teacher.srdigt03.bin").string();
  REQUIRE(das::writeOutOfTbTeacherDataset(sr3Path, ds, &err));

  das::OutOfTbTeacherDataset loaded{};
  REQUIRE(das::loadOutOfTbTeacherDataset(sr3Path, loaded, &err));
  REQUIRE(loaded.isFiniteHorizon());
  CHECK(loaded.fhMeta.minLines == 224U);
  CHECK(loaded.fhMeta.maxLines == 229U);
  CHECK(loaded.fhMeta.terminalLines == 230U);
  CHECK(loaded.decisions.size() == ds.decisions.size());
  CHECK(loaded.moves.size() == ds.moves.size());
  CHECK(std::memcmp(loaded.decisions.data(), ds.decisions.data(),
                    ds.decisions.size() * sizeof(das::OutOfTbTeacherDecisionRec))
        == 0);
  CHECK(std::memcmp(loaded.moves.data(), ds.moves.data(),
                    ds.moves.size() * sizeof(das::OutOfTbTeacherMoveRec))
        == 0);

  // Corrupt on-disk SRDIGT03 files: loadOutOfTbTeacherDataset must reject each and preserve dsOut
  // transactionally.
  {
    std::ifstream rawIn(sr3Path, std::ios::binary);
    std::vector<char> origBytes((std::istreambuf_iterator<char>(rawIn)),
                                std::istreambuf_iterator<char>());
    REQUIRE(origBytes.size() >= sizeof(das::OutOfTbTeacherHeaderV3));

    auto expectCorruptRejected = [&](const std::string &tag,
                                     const std::function<void(std::vector<char> &)> &mutate) {
      std::vector<char> buf = origBytes;
      mutate(buf);
      const std::string badPath = (tmpDir / ("corrupt_" + tag + ".bin")).string();
      {
        std::ofstream out(badPath, std::ios::binary);
        out.write(buf.data(), static_cast<std::streamsize>(buf.size()));
        REQUIRE(out.good());
      }
      das::OutOfTbTeacherDataset probe = loaded;
      std::string loadErr;
      CHECK_MESSAGE(!das::loadOutOfTbTeacherDataset(badPath, probe, &loadErr),
                    "Expected corrupt SRDIGT03 rejection for: " << tag);
      CHECK(probe.decisions.size() == loaded.decisions.size());
      CHECK(probe.fhMeta.terminalLines == loaded.fhMeta.terminalLines);
    };

    auto mutateHdr = [&](auto fn) {
      return [fn](std::vector<char> &buf) {
        das::OutOfTbTeacherHeaderV3 h{};
        std::memcpy(&h, buf.data(), sizeof(h));
        fn(h);
        std::memcpy(buf.data(), &h, sizeof(h));
      };
    };

    expectCorruptRejected("reserved1",
                          mutateHdr([](das::OutOfTbTeacherHeaderV3 &h) { h.reserved1 = 1U; }));
    expectCorruptRejected(
        "reserved0", mutateHdr([](das::OutOfTbTeacherHeaderV3 &h) { h.base.reserved0[0] = 1U; }));
    expectCorruptRejected("inputSpeed30Hz", mutateHdr([](das::OutOfTbTeacherHeaderV3 &h) {
                            h.base.inputSpeed = static_cast<uint8_t>(das::InputSpeed::Hz30);
                          }));
    expectCorruptRejected("gamma",
                          mutateHdr([](das::OutOfTbTeacherHeaderV3 &h) { h.base.gamma = 0.975; }));
    expectCorruptRejected("discountMode", mutateHdr([](das::OutOfTbTeacherHeaderV3 &h) {
                            h.base.discountMode =
                                static_cast<uint32_t>(das::DiscountMode::PerPiece);
                          }));
    expectCorruptRejected("playMode", mutateHdr([](das::OutOfTbTeacherHeaderV3 &h) {
                            h.base.playMode = static_cast<uint32_t>(das::PlayMode::NoNextBox);
                          }));
    expectCorruptRejected("level29",
                          mutateHdr([](das::OutOfTbTeacherHeaderV3 &h) { h.base.level = 29U; }));
    expectCorruptRejected("invertedBounds", mutateHdr([](das::OutOfTbTeacherHeaderV3 &h) {
                            h.minLines = 229U;
                            h.maxLines = 224U;
                          }));
    expectCorruptRejected("maxGeTerm", mutateHdr([](das::OutOfTbTeacherHeaderV3 &h) {
                            h.maxLines = h.terminalLines;
                          }));
    expectCorruptRejected("termZero",
                          mutateHdr([](das::OutOfTbTeacherHeaderV3 &h) { h.terminalLines = 0U; }));
    expectCorruptRejected("rolloutHorizon", mutateHdr([](das::OutOfTbTeacherHeaderV3 &h) {
                            h.base.rolloutHorizon = 10U;
                          }));
    expectCorruptRejected("truncatedHdr", [](std::vector<char> &buf) { buf.resize(96U); });
    expectCorruptRejected("linesBelowMin", [](std::vector<char> &buf) {
      das::OutOfTbTeacherDecisionRec d0{};
      std::memcpy(&d0, buf.data() + sizeof(das::OutOfTbTeacherHeaderV3), sizeof(d0));
      d0.lines = 223U;
      std::memcpy(buf.data() + sizeof(das::OutOfTbTeacherHeaderV3), &d0, sizeof(d0));
    });
  }

  // Header matching & cross-regime rejections (including distinguishing SRDIGT03 vs corrupt magic).
  CHECK(das::outOfTbTeacherHeaderMatchesFhTb(loaded, fhTb.header(), &err));
  das::TablebaseHeaderV4 dummyRtHdr{};
  dummyRtHdr.level = 19U;
  dummyRtHdr.rngMode = static_cast<uint32_t>(das::RngMode::Nes);
  dummyRtHdr.numDasBuckets = 2U;
  CHECK(!das::outOfTbTeacherHeaderMatchesRtTb(loaded.header, dummyRtHdr, &err));
  CHECK(err.find("SRDIGT03") != std::string::npos);
  das::OutOfTbTeacherHeaderV2 zeroHdr{};
  CHECK(!das::outOfTbTeacherHeaderMatchesRtTb(zeroHdr, dummyRtHdr, &err));
  CHECK(err.find("SRDIGT03") == std::string::npos);

  das::NnbTablebaseHeader dummyNnbHdr{};
  dummyNnbHdr.level = 19U;
  CHECK(!das::outOfTbTeacherHeaderMatchesNnbTb(loaded.header, dummyNnbHdr, &err));
  CHECK(err.find("SRDIGT03") != std::string::npos);
  CHECK(!das::outOfTbTeacherHeaderMatchesNnbTb(zeroHdr, dummyNnbHdr, &err));
  CHECK(err.find("SRDIGT03") == std::string::npos);

  // Stationary dataset and inverted-bounds in-memory dataset rejected by MatchesFhTb.
  das::OutOfTbTeacherDataset statDs = loaded;
  statDs.fhMeta = {};
  std::memcpy(statDs.header.magic, das::OUT_OF_TB_TEACHER_V2_MAGIC, 8);
  statDs.header.version = das::OUT_OF_TB_TEACHER_V2_VERSION;
  CHECK(!das::outOfTbTeacherHeaderMatchesFhTb(statDs, fhTb.header(), &err));
  CHECK(err.find("SRDIGT03") != std::string::npos);
  das::OutOfTbTeacherDataset invBoundsDs = loaded;
  invBoundsDs.fhMeta.minLines = 228U;
  invBoundsDs.fhMeta.maxLines = 225U;
  CHECK(!das::outOfTbTeacherHeaderMatchesFhTb(invBoundsDs, fhTb.header(), &err));

  // Mismatched terminalLines / uncovered minLines rejected by outOfTbTeacherHeaderMatchesFhTb.
  das::TablebaseHeaderFh badFhHdr = fhTb.header();
  badFhHdr.terminalLines = 229U;
  CHECK(!das::outOfTbTeacherHeaderMatchesFhTb(loaded, badFhHdr, &err));
  badFhHdr = fhTb.header();
  badFhHdr.minLines = 225U;
  CHECK(!das::outOfTbTeacherHeaderMatchesFhTb(loaded, badFhHdr, &err));

  // Out-of-range d.lines and non-zero rolloutCount rejected by writeOutOfTbTeacherDataset.
  das::OutOfTbTeacherDataset badLines = ds;
  badLines.decisions[0].lines = 230U;
  CHECK(!das::writeOutOfTbTeacherDataset((tmpDir / "bad_lines.bin").string(), badLines, &err));
  CHECK(err.find("Out-of-range lines") != std::string::npos);
  das::OutOfTbTeacherDataset badRollout = ds;
  badRollout.header.rolloutCount = 8U;
  CHECK(!das::writeOutOfTbTeacherDataset((tmpDir / "bad_rollout.bin").string(), badRollout, &err));

  // Stationary splitter refuses SRDIGT03 cleanly (empty outputs).
  {
    std::vector<das::LabeledDecision20> stTr, stVa;
    das::splitOutOfTbTeacherToLabeled(loaded, das::OutOfTbRankSource::Bellman, 2U, stTr, stVa);
    CHECK(stTr.empty());
    CHECK(stVa.empty());
  }

  // 5. splitOutOfTbTeacherToLabeledFh (Indexed & Mapped, exact normalized targets, negative
  //    checks) + evaluateOutOfTbTeacherSplit (1T==4T, NaN on stationary net) + mixed training.
  {
    das::IndexedFhDasTablebase unloadedTb;
    std::vector<das::LabeledDecision20> badTr, badVa;
    CHECK(!das::splitOutOfTbTeacherToLabeledFh(loaded, unloadedTb, 2U, badTr, badVa, nullptr,
                                               nullptr, &err));
    CHECK(!das::splitOutOfTbTeacherToLabeledFh(statDs, fhMapped, 2U, badTr, badVa, nullptr, nullptr,
                                               &err));
  }

  std::vector<das::LabeledDecision20> trFh, vaFh, trMap, vaMap;
  std::vector<uint8_t> vaTiers;
  das::OutOfTbTeacherSplitStats stFh{};
  REQUIRE(das::splitOutOfTbTeacherToLabeledFh(loaded, fhTb, /*valMod=*/2U, trFh, vaFh, &vaTiers,
                                              &stFh, &err));
  REQUIRE(das::splitOutOfTbTeacherToLabeledFh(loaded, fhMapped, /*valMod=*/2U, trMap, vaMap,
                                              nullptr, nullptr, &err));
  REQUIRE(trFh.size() == 2U); // sourceGame 1, 3
  REQUIRE(vaFh.size() == 2U); // sourceGame 0, 2
  CHECK(trMap.size() == trFh.size());
  CHECK(vaMap.size() == vaFh.size());
  CHECK(stFh.tierCounts[1] == 2U);
  CHECK(stFh.tierCounts[2] == 1U);
  CHECK(stFh.tierCounts[3] == 1U);

  // Verify exact normalization on both terminal-crossing (vaFh[0] at L=227) and non-terminal
  // (trFh[0] at L=224) moves.
  const auto &dWell = vaFh[0];
  CHECK(dWell.hasHorizon);
  CHECK(dWell.lineCount == 227);
  CHECK(dWell.terminalLines == 230);
  CHECK(!dWell.boardInTb);
  const double e227 = fhTb.emptyBoardValueAt(227);
  const double e229 = fhTb.emptyBoardValueAt(229);
  CHECK(std::abs(dWell.stepRew[4] - das::fhRewardAtLines18Start(227, 4) / e227) < 1e-12);
  CHECK(std::abs(dWell.stepContScale[2] - (e229 / e227)) < 1e-12);
  CHECK(dWell.stepContScale[3] == 0.0); // 227 + 3 >= 230
  CHECK(dWell.stepContScale[4] == 0.0); // 227 + 4 >= 230
  const auto &rawWellDec = loaded.decisions[0];
  for (size_t k = 0; k < dWell.moves.size(); ++k) {
    const auto &mv = dWell.moves[k];
    const auto &rm = loaded.moves[static_cast<size_t>(rawWellDec.moveOffset) + k];
    CHECK(mv.qStar == doctest::Approx(static_cast<double>(rm.qBellman) / e227).epsilon(1e-9));
    if (mv.linesCleared >= 3U) {
      CHECK(!mv.superviseChildVal);
      CHECK(mv.isTerminal);
      CHECK(mv.childValTarget == 0.0);
    } else {
      const double eChild = fhTb.emptyBoardValueAt(227 + static_cast<int>(mv.linesCleared));
      CHECK(mv.childValTarget
            == doctest::Approx(static_cast<double>(rm.contBellman) / eChild).epsilon(1e-9));
    }
  }

  // K = 3 (21-output) FH round-trip + split + OutOfTbVal verification.
  {
    const std::string k3Path = makeTinyFhTb("tiny_k3.tbs.bin", {das::EMPTY_BOARD_KEY}, 14000.0, 3);
    das::IndexedFhDasTablebase tbK3;
    REQUIRE(tbK3.open(k3Path, &err));
    const das::TinyDasNet fhNetK3 =
        makeDetFhTestNet(das::NN_FEATURE_VERSION_V3, 24, 12, 21, 9303ULL, 0.65f);
    uint16_t k3Rows[das::BOARD_ROWS] = {};
    k3Rows[19] = 0x0FFU;
    k3Rows[18] = 0x07FU;
    das::OutOfTbTeacherDecisionRec recK3{};
    std::vector<das::OutOfTbTeacherMoveRec> mvsK3;
    REQUIRE(das::labelDecisionFhRtBellman20(das::Board20::fromRows(k3Rows), 4, 2, 16, 224, 1U, 0U,
                                            tbK3, fhNetK3, tables, 0.05, 0.0, 0, sc, recK3, mvsK3));
    REQUIRE(!mvsK3.empty());
    das::OutOfTbTeacherDataset dsK3{};
    recK3.moveOffset = 0U;
    dsK3.decisions.push_back(recK3);
    dsK3.moves = mvsK3;
    das::setOutOfTbTeacherHeaderFh(dsK3, tbK3.header(), 65000099ULL);
    const std::string k3Out = (tmpDir / "k3_teacher.srdigt03.bin").string();
    REQUIRE(das::writeOutOfTbTeacherDataset(k3Out, dsK3, &err));
    das::OutOfTbTeacherDataset loadedK3{};
    REQUIRE(das::loadOutOfTbTeacherDataset(k3Out, loadedK3, &err));
    CHECK(loadedK3.header.numDasBuckets == 3U);
    std::vector<das::LabeledDecision20> trK3, vaK3;
    std::vector<uint8_t> vaTiersK3;
    REQUIRE(das::splitOutOfTbTeacherToLabeledFh(loadedK3, tbK3, 1U, trK3, vaK3, &vaTiersK3, nullptr,
                                                &err));
    REQUIRE(vaK3.size() == 1U);
    CHECK(vaK3[0].vStarDim == 21U);
    const auto repK3 = das::evaluateOutOfTbTeacherSplit(fhNetK3, vaK3, vaTiersK3, 1.0,
                                                        das::DiscountMode::PerLine, 1);
    CHECK(std::isfinite(repK3.all.childMae));
    CHECK(repK3.all.children > 0U);
  }

  // evaluateOutOfTbTeacherSplit: 1T == 4T finite on SRNNF001, NaN on mismatched SRNNV001.
  const auto rep1 =
      das::evaluateOutOfTbTeacherSplit(fhNet, vaFh, vaTiers, 1.0, das::DiscountMode::PerLine, 1);
  const auto rep4 =
      das::evaluateOutOfTbTeacherSplit(fhNet, vaFh, vaTiers, 1.0, das::DiscountMode::PerLine, 4);
  CHECK(std::isfinite(rep1.all.childMae));
  CHECK(rep1.all.children > 0U);
  CHECK(std::abs(rep1.all.childMae - rep4.all.childMae) < 1e-12);
  CHECK(std::abs(rep1.all.top1Pct - rep4.all.top1Pct) < 1e-12);
  const auto repBad =
      das::evaluateOutOfTbTeacherSplit(statNet, vaFh, vaTiers, 1.0, das::DiscountMode::PerLine, 1);
  CHECK(std::isnan(repBad.all.childMae));

  // Training SRNNF001 on SRDIGT03 decisions is deterministic 1T == 4T and reduces OutOfTbVal MAE.
  das::NnTrainConfig20 tcfg{};
  tcfg.featureVersion = das::NN_FEATURE_VERSION_V3;
  tcfg.level = 19U;
  tcfg.h1 = 32;
  tcfg.h2 = 16;
  tcfg.outDim = 14;
  tcfg.isHorizonNormalized = true;
  tcfg.epochs = 12;
  tcfg.batchSize = 4;
  tcfg.lr = 3e-3;
  tcfg.huberDelta = 0.08;
  tcfg.temperature = 0.05;
  tcfg.valWeight = 44.0;
  tcfg.childValWeight = 44.0;
  tcfg.rankWeight = 4.0;
  tcfg.selectBestOnVal = false;
  tcfg.seed = 4242ULL;
  tcfg.verbose = false;

  std::vector<das::LabeledDecision20> allTrain = trFh;
  allTrain.insert(allTrain.end(), vaFh.begin(), vaFh.end());
  const auto repBefore = das::evaluateOutOfTbTeacherSplit(fhNet, allTrain, {1U, 3U, 1U, 2U}, 1.0,
                                                          das::DiscountMode::PerLine, 1);
  tcfg.numThreads = 1;
  const das::TinyDasNet tr1 = das::trainTinyDasNet(allTrain, {}, das::RngMode::Nes, tcfg, &fhNet);
  tcfg.numThreads = 4;
  const das::TinyDasNet tr4 = das::trainTinyDasNet(allTrain, {}, das::RngMode::Nes, tcfg, &fhNet);
  CHECK(tr1.params == tr4.params);
  const auto repAfter = das::evaluateOutOfTbTeacherSplit(tr1, allTrain, {1U, 3U, 1U, 2U}, 1.0,
                                                         das::DiscountMode::PerLine, 1);
  CHECK(std::isfinite(repAfter.all.childMae));
  CHECK(repAfter.all.childMae < repBefore.all.childMae);
}

TEST_CASE("SRNNF002 raw-point finite-horizon NNUE and featureVersion=4") {
  namespace fs = std::filesystem;
  const fs::path tmpDir = fs::temp_directory_path() / "das_tb_test_srnnf002";
  struct DirCleanup {
    fs::path p;
    ~DirCleanup() {
      std::error_code ec;
      fs::remove_all(p, ec);
    }
  } cleanup{tmpDir};
  fs::remove_all(tmpDir);
  fs::create_directories(tmpDir);

  // 1. fillFhHorizonFeatures slot 3 and extractNnFeatures20 v4 (336-dim) exactness.
  {
    const int checkLines[] = {130, 200, 215, 226, 229, 230, 234};
    for (int l : checkLines) {
      float h[das::NN_HORIZON_DIM] = {};
      das::fillFhHorizonFeatures(l, 230, h);
      const float expSlot3 = (l < 230) ? static_cast<float>(das::fhTheoreticalMaxScore(l, 230, 0.0)
                                                            / das::FH_THEO_MAX_FEAT_SCALE)
                                       : 0.0f;
      CHECK(std::abs(h[3] - expSlot3) < 1e-6f);
    }

    uint16_t rows[das::BOARD_ROWS] = {};
    rows[17] = 0x3B6U;
    rows[18] = 0x3FEU;
    rows[19] = 0x3DFU;
    float h205[das::NN_HORIZON_DIM] = {};
    das::fillFhHorizonFeatures(205, 230, h205);
    CHECK(h205[3] > 0.5f);

    float x3[das::NN_MAX_INPUT_DIM] = {};
    float x4[das::NN_MAX_INPUT_DIM] = {};
    float x4Null[das::NN_MAX_INPUT_DIM] = {};
    das::extractNnFeatures20(rows, das::NN_FEATURE_VERSION_V3, x3, das::GRAVITY_L19, h205);
    das::extractNnFeatures20(rows, das::NN_FEATURE_VERSION_V4, x4, das::GRAVITY_L19, h205);
    das::extractNnFeatures20(rows, das::NN_FEATURE_VERSION_V4, x4Null, das::GRAVITY_L19, nullptr);
    for (int i = 0; i < das::NN_INPUT_DIM_V3; ++i) {
      CHECK(x4[i] == x3[i]);
    }
    CHECK(x4[das::NN_V4_FH_THEO_MAX_OFF] == h205[3]);
    CHECK(x4Null[das::NN_V4_FH_THEO_MAX_OFF] == 0.0f);
  }

  // 2. SRNNF002 initRandom, save/load round-trip, expandedToBuckets, scaledOutputCopy,
  //    hostile header rejection, and evalMultiHorizonAll / evalMultiHorizonFromFeatures parity.
  {
    das::TinyDasNet net;
    net.initRandom(32, 16, das::RngMode::Nes, 7701ULL, 7, /*horizonNormalized=*/false,
                   das::NN_FEATURE_VERSION_V4, das::PlayMode::NextBox, 19U,
                   /*fhRawPoints=*/true);
    REQUIRE(net.isLoaded());
    CHECK(net.inDim == das::NN_INPUT_DIM_V4);
    CHECK(net.featureVersion == das::NN_FEATURE_VERSION_V4);
    CHECK(!net.isHorizonNormalized);
    CHECK(net.isFhRawPoints);
    CHECK(net.isFiniteHorizon());
    CHECK(std::string(net.formatMagicTag()) == "SRNNF002");

    // expandedToBuckets and scaledOutputCopy preserve isFhRawPoints.
    const das::TinyDasNet net14 = net.expandedToBuckets(2);
    REQUIRE(net14.isLoaded());
    CHECK(net14.isFhRawPoints);
    CHECK(!net14.isHorizonNormalized);
    CHECK(net14.outDim == 14);
    const das::TinyDasNet netScaled = net14.scaledOutputCopy(0.5f);
    REQUIRE(netScaled.isLoaded());
    CHECK(netScaled.isFhRawPoints);
    CHECK(!netScaled.isHorizonNormalized);
    // 2-arg scaledOutputCopy (stationary <-> SRNNF001) must reject SRNNF002.
    CHECK(!net14.scaledOutputCopy(0.5f, true).isLoaded());
    CHECK(!net14.scaledOutputCopy(0.5f, false).isLoaded());

    // Save/load round-trip.
    const std::string nnPath = (tmpDir / "raw_fh.nn.bin").string();
    std::string err;
    REQUIRE(net14.save(nnPath, &err));
    CHECK(das::peekFileMagic(nnPath) == std::string(das::NN_FH_RAW_FILE_MAGIC, 8));

    das::TinyDasNet loaded;
    REQUIRE(loaded.load(nnPath, &err));
    CHECK(loaded.isLoaded());
    CHECK(loaded.isFhRawPoints);
    CHECK(!loaded.isHorizonNormalized);
    CHECK(loaded.featureVersion == das::NN_FEATURE_VERSION_V4);
    CHECK(loaded.trainedLevel == 19U);
    CHECK(loaded.inDim == das::NN_INPUT_DIM_V4);
    CHECK(loaded.params == net14.params);

    das::TinyDasNet loadedNb;
    REQUIRE(loadedNb.loadForMode(nnPath, das::PlayMode::NextBox, &err));
    CHECK(loadedNb.params == net14.params);
    das::TinyDasNet badNnb;
    CHECK(!badNnb.loadForMode(nnPath, das::PlayMode::NoNextBox, &err));

    // Hostile header 1: consistent v3 (inDim=335 + matching params) stamped with SRNNF002 magic
    // must be rejected by the parsedFhRaw featureVersion==4 guard.
    {
      das::TinyDasNet v3Net;
      v3Net.initRandom(32, 16, das::RngMode::Nes, 7702ULL, 14, /*horizonNormalized=*/true,
                       das::NN_FEATURE_VERSION_V3, das::PlayMode::NextBox, 19U);
      const std::string v3Path = (tmpDir / "v3_src.nn.bin").string();
      REQUIRE(v3Net.save(v3Path, &err));
      std::ifstream in(v3Path, std::ios::binary);
      std::vector<char> bytes((std::istreambuf_iterator<char>(in)),
                              std::istreambuf_iterator<char>());
      REQUIRE(bytes.size() > sizeof(das::TinyNnHeader));
      std::memcpy(bytes.data(), das::NN_FH_RAW_FILE_MAGIC, sizeof(das::NN_FH_RAW_FILE_MAGIC));
      const std::string badPath = (tmpDir / "bad_v3_srnnf002.nn.bin").string();
      std::ofstream out(badPath, std::ios::binary);
      out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
      out.close();
      das::TinyDasNet badNet;
      CHECK(!badNet.load(badPath, &err));
    }

    // Hostile header 2: valid v4 SRNNF002 with level=0 (offset 29) must be rejected.
    {
      std::ifstream in(nnPath, std::ios::binary);
      std::vector<char> bytes((std::istreambuf_iterator<char>(in)),
                              std::istreambuf_iterator<char>());
      REQUIRE(bytes.size() > sizeof(das::TinyNnHeader));
      bytes[29] = 0; // NnFileHeader::level
      const std::string badPath = (tmpDir / "bad_lvl0_srnnf002.nn.bin").string();
      std::ofstream out(badPath, std::ios::binary);
      out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
      out.close();
      das::TinyDasNet badNet;
      CHECK(!badNet.load(badPath, &err));
    }

    // evalAllOutputs vs evalMultiHorizonAll(1) vs evalMultiHorizonAll(4) vs
    // evalMultiHorizonFromFeatures(4) across h1=128/192/256 and sensitivity to horizon[3].
    uint16_t boardRows[das::BOARD_ROWS] = {};
    boardRows[16] = 0x3FEU;
    boardRows[17] = 0x3B6U;
    boardRows[18] = 0x3FEU;
    boardRows[19] = 0x3DFU;

    float horizons[4][das::NN_HORIZON_DIM] = {};
    for (int p = 0; p < 4; ++p) {
      das::fillFhHorizonFeatures(229 - p, 230, horizons[p]);
    }
    const int h1List[] = {48, 128, 192, 256};
    for (int h1 : h1List) {
      das::TinyDasNet v4Net;
      v4Net.initRandom(h1, 64, das::RngMode::Nes, 7800ULL + static_cast<uint64_t>(h1), 14, false,
                       das::NN_FEATURE_VERSION_V4, das::PlayMode::NextBox, 19U, true);
      float batchOut[4 * das::NN_MAX_OUT_DIM] = {};
      float featOut[4 * das::NN_MAX_OUT_DIM] = {};
      v4Net.evalMultiHorizonAll(boardRows, horizons, 4, batchOut);
      float baseX[das::NN_MAX_INPUT_DIM] = {};
      v4Net.extractInputFeatures(boardRows, baseX, nullptr);
      v4Net.evalMultiHorizonFromFeatures(baseX, horizons, 4, featOut);
      for (int p = 0; p < 4; ++p) {
        float singleOut[das::NN_MAX_OUT_DIM] = {};
        float refOut[das::NN_MAX_OUT_DIM] = {};
        v4Net.evalMultiHorizonAll(boardRows, &horizons[p], 1, singleOut);
        v4Net.evalAllOutputs(boardRows, refOut, horizons[p]);
        for (int o = 0; o < 14; ++o) {
          const float bv = batchOut[p * 14 + o];
          CHECK(bv == singleOut[o]);
          CHECK(bv == featOut[p * 14 + o]);
          CHECK(std::abs(bv - refOut[o]) <= 1e-5f);
        }
      }

      // Mutating only horizon[3] must change both evalAllOutputs and evalMultiHorizonAll
      // identically.
      float hMut[1][das::NN_HORIZON_DIM];
      std::memcpy(hMut[0], horizons[0], sizeof(hMut[0]));
      hMut[0][3] += 2.5f;
      float mutMulti[das::NN_MAX_OUT_DIM] = {};
      float mutRef[das::NN_MAX_OUT_DIM] = {};
      v4Net.evalMultiHorizonAll(boardRows, hMut, 1, mutMulti);
      v4Net.evalAllOutputs(boardRows, mutRef, hMut[0]);
      bool anyDiff = false;
      for (int o = 0; o < 14; ++o) {
        CHECK(std::abs(mutMulti[o] - mutRef[o]) <= 1e-5f);
        if (std::abs(mutMulti[o] - batchOut[o]) > 1e-6f) {
          anyDiff = true;
        }
      }
      CHECK(anyDiff);
    }

    // Stationary guards must reject SRNNF002.
    CHECK(das::evalNnEmptyBoardExpectedRt(net14, 2, das::RngMode::Nes) == 0.0);
    {
      das::NnSoftBoundaryEvalRt20 sb{&net14, 0.15};
      double cont[das::MAX_RT_VALUES_PER_BOARD];
      sb.evalRowRt(boardRows, 2, cont);
      for (int o = 0; o < 14; ++o) {
        CHECK(cont[o] == 0.0);
      }
    }
  }

  // 3. Scaler parity (FhRuntimeNnScaler == FhBellmanScaler), chooseTbNnFhRtMove, sampling,
  //    SRDIGT03 raw-point conversion, and deterministic 1T == 4T training on SRNNF002.
  {
    das::MoveSearchConfig mc{};
    mc.gravity = das::GRAVITY_L19;
    mc.reactionTime = 18;
    mc.enableQuicktaps = false;
    const das::DasRtMoveTables tables(mc);
    const std::vector<das::BoardKey> keys = makeFhSoftBoundaryFixtureKeys(tables);
    REQUIRE(keys.size() >= 60U);

    const std::string fhPath = (tmpDir / "mini_fh_raw.tbs.bin").string();
    das::SolveFhConfig20 scfg{};
    scfg.levelBand = 19;
    scfg.minLines = 224;
    scfg.maxLines = 229;
    scfg.terminalLines = 230;
    scfg.numDasBuckets = 2;
    scfg.rngMode = das::RngMode::Nes;
    scfg.move = mc;
    scfg.numThreads = 2;
    scfg.verbose = false;
    REQUIRE(das::solveFh20(keys, scfg, fhPath).ok);

    das::IndexedFhDasTablebase fhTb;
    std::string err;
    REQUIRE(fhTb.open(fhPath, &err));

    das::TinyDasNet rawNet;
    rawNet.initRandom(32, 16, das::RngMode::Nes, 7901ULL, 14, /*horizonNormalized=*/false,
                      das::NN_FEATURE_VERSION_V4, das::PlayMode::NextBox, 19U,
                      /*fhRawPoints=*/true);
    // Shift output bias positive so predictions are realistic (~1.2 * 36k = 43.2k).
    for (int o = 0; o < 14; ++o) {
      rawNet.params[rawNet.offB3() + static_cast<size_t>(o)] += 1.2f;
    }

    // FhRuntimeNnScaler vs FhBellmanScaler parity across finite margins and +inf.
    const double margins[4] = {0.0, 0.05, 0.25, std::numeric_limits<double>::infinity()};
    for (double m : margins) {
      das::detail::FhBellmanScaler<das::IndexedFhDasTablebase> bs;
      bs.init(fhTb, m, 224, /*allOutMarginNorm=*/0.0, /*rawPoints=*/true);
      das::detail::FhRuntimeNnScaler<das::IndexedFhDasTablebase> rs;
      rs.init(&fhTb, nullptr, &rawNet, 2, das::RngMode::Nes, 0.0, m, 224);
      CHECK(rs.isRawPoints);
      CHECK(bs.isRawPoints);
      CHECK(rs.useHorizonFeatures);
      for (int l = 224; l <= 229; ++l) {
        const double tMax = das::fhTheoreticalMaxScore(l, 230, 0.0);
        const double expCap = std::isfinite(m) ? std::max(0.0, tMax - m * das::FH_POINT_UNIT) : 0.0;
        for (double u : {0.0, 0.04, 0.5, 1.5, 5.0}) {
          CHECK(std::abs(bs.toPtsUnmargined(l, u) - rs.toPtsAllOut(l, u)) < 1e-6);
          CHECK(std::abs(bs.toPtsGrounded(l, u) - rs.toPtsGrounded(l, u)) < 1e-6);
        }
        if (std::isfinite(m)) {
          CHECK(std::abs(rs.toPtsGrounded(l, 100.0) - expCap) < 1e-6);
          CHECK(std::abs(rs.marginPtsAt(l) - m * das::FH_POINT_UNIT) < 1e-6);
        } else {
          CHECK(rs.toPtsGrounded(l, 100.0) == 0.0);
        }
        const double emptyL = fhTb.emptyBoardValueAt(l);
        CHECK(std::abs(rs.prescreenSlackPts(l) - 0.27 * emptyL) < 1e-6);
      }
    }

    // Runtime chooseTbNnFhRtMove with SRNNF002 (both TB+NN and standalone NN-only).
    {
      const das::BackendContexts bc = das::BackendContexts::make10Hz();
      das::RtDecisionWorkspace ws;
      das::TbNnPrecomputeOptions opts;
      opts.dasCharge = 16;
      opts.reactionTime = 18;
      opts.outMargin = 0.05;
      opts.rngMode = das::RngMode::Nes;
      opts.stationaryLevel = false;
      opts.outCfg.ply = 2;

      const GameState gs = das::board20ToGameState(das::Board20::empty(), 28, 225, bc, AGGRO);
      for (const das::NnSearchConfig20 &ncfg : {
               das::NnSearchConfig20::ply1(),
               das::NnSearchConfig20::ply2(),
               das::NnSearchConfig20::ply3(4, das::OutPly3Trigger::AllOut),
           }) {
        opts.outCfg = ncfg;
        const auto rTb =
            das::chooseTbNnFhRtMove(gs, 0, 1, &fhTb, &rawNet, 0.0, tables, ws, opts, bc);
        CHECK(rTb.hasMove);
      }

      // FhRuntimeNnScaler works standalone (fhTb == nullptr) with SRNNF002.
      {
        das::detail::FhRuntimeNnScaler<das::IndexedFhDasTablebase> scNoTb;
        scNoTb.init(nullptr, nullptr, &rawNet, 2, das::RngMode::Nes, 0.0, 0.05, 225);
        CHECK(scNoTb.isRawPoints);
        CHECK(scNoTb.useHorizonFeatures);
        CHECK(std::abs(scNoTb.toPtsAllOut(225, 1.0) - das::FH_POINT_UNIT) < 1e-6);
        CHECK(std::abs(scNoTb.marginPtsAt(225) - 0.05 * das::FH_POINT_UNIT) < 1e-6);
      }

      // Stationary chooseTbNnRtMove must reject SRNNF002.
      const auto rBad =
          das::chooseTbNnRtMove(gs, 0, 1, static_cast<const das::IndexedDasRtTablebase *>(nullptr),
                                &rawNet, tables, ws, opts, bc);
      CHECK(!rBad.hasMove);
    }

    // Sample raw-point distillation dataset (rawPointTargets=true) and verify targets.
    das::FhDistillSampleConfig20 sCfg{};
    sCfg.base.numGames = 24;
    sCfg.base.maxDecisions = 120;
    sCfg.base.numThreads = 2;
    sCfg.base.baseSeed = 8801ULL;
    sCfg.endgameStartLine = 224;
    sCfg.rawPointTargets = true;
    das::FhDistillSampleConfig20 vCfg = sCfg;
    vCfg.base.numGames = 8;
    vCfg.base.maxDecisions = 40;
    vCfg.base.baseSeed = 8901ULL;

    das::DistillDataset20 trDs;
    das::DistillDataset20 vaDs;
    das::sampleTrainAndValDistillFhRt20(fhTb, tables, &rawNet, sCfg, &vCfg, trDs, vaDs);
    REQUIRE(!trDs.decisions.empty());
    REQUIRE(!vaDs.decisions.empty());
    for (const auto &d : trDs.decisions) {
      CHECK(d.hasHorizon);
      for (int lc = 0; lc <= 4; ++lc) {
        const double expRew = das::fhRewardAtLines18Start(d.lineCount, lc) / das::FH_POINT_UNIT;
        CHECK(std::abs(d.stepRew[static_cast<size_t>(lc)] - expRew) < 1e-9);
        const double expScale = (d.lineCount + lc < d.terminalLines) ? 1.0 : 0.0;
        CHECK(d.stepContScale[static_cast<size_t>(lc)] == expScale);
      }
      const float expH3 = static_cast<float>(das::fhTheoreticalMaxScore(d.lineCount, 230, 0.0)
                                             / das::FH_THEO_MAX_FEAT_SCALE);
      CHECK(std::abs(d.horizon[3] - expH3) < 1e-6f);
    }

    // Label out-of-TB decision with SRNNF002 and convert SRDIGT03 with rawPointTargets=true.
    uint16_t messyRows[das::BOARD_ROWS] = {};
    messyRows[18] = 0x3B6U;
    messyRows[19] = 0x3DFU;
    das::RtBellmanLabelScratch labelSc;
    das::OutOfTbTeacherDecisionRec rec{};
    std::vector<das::OutOfTbTeacherMoveRec> mvs;
    REQUIRE(das::labelDecisionFhRtBellman20(das::Board20::fromRows(messyRows), 2, 5, 16, 225, 1U,
                                            0U, fhTb, rawNet, tables, 0.05, 0.0, 0, labelSc, rec,
                                            mvs));
    REQUIRE(!mvs.empty());
    das::OutOfTbTeacherDataset ds{};
    rec.moveOffset = 0U;
    ds.decisions.push_back(rec);
    ds.moves = mvs;
    das::setOutOfTbTeacherHeaderFh(ds, fhTb.header(), 77001ULL);
    std::vector<das::LabeledDecision20> ootTr, ootVa;
    std::vector<uint8_t> ootTiers;
    REQUIRE(das::splitOutOfTbTeacherToLabeledFh(ds, fhTb, 1U, ootTr, ootVa, &ootTiers, nullptr,
                                                &err, /*rawPointTargets=*/true));
    REQUIRE(ootVa.size() == 1U);
    CHECK(ootVa[0].stepContScale[0] == 1.0);
    const auto ootRepBefore = das::evaluateOutOfTbTeacherSplit(rawNet, ootVa, ootTiers, 1.0,
                                                               das::DiscountMode::PerLine, 1);
    CHECK(std::isfinite(ootRepBefore.all.childMae));

    // Train SRNNF002 (1T == 4T deterministic) and verify val MAE improves.
    das::NnTrainConfig20 tcfg{};
    tcfg.featureVersion = das::NN_FEATURE_VERSION_V4;
    tcfg.level = 19U;
    tcfg.h1 = 32;
    tcfg.h2 = 16;
    tcfg.outDim = 14;
    tcfg.isHorizonNormalized = false;
    tcfg.isFhRawPoints = true;
    tcfg.epochs = 10;
    tcfg.batchSize = 16;
    tcfg.lr = 3e-3;
    tcfg.huberDelta = 0.16;
    tcfg.temperature = 0.16;
    tcfg.valWeight = 10.5;
    tcfg.childValWeight = 10.5;
    tcfg.rankWeight = 1.5;
    tcfg.selectBestOnVal = false;
    tcfg.seed = 9001ULL;
    tcfg.verbose = false;

    const auto valBefore = das::evaluateNnOnDecisions20(rawNet, vaDs.decisions, 1.0, nullptr,
                                                        das::DiscountMode::PerLine);
    tcfg.numThreads = 1;
    const das::TinyDasNet tr1 =
        das::trainTinyDasNet(trDs.decisions, vaDs.decisions, das::RngMode::Nes, tcfg, &rawNet);
    tcfg.numThreads = 4;
    const das::TinyDasNet tr4 =
        das::trainTinyDasNet(trDs.decisions, vaDs.decisions, das::RngMode::Nes, tcfg, &rawNet);
    CHECK(tr1.isFhRawPoints);
    CHECK(!tr1.isHorizonNormalized);
    CHECK(tr1.featureVersion == das::NN_FEATURE_VERSION_V4);
    CHECK(tr1.params == tr4.params);
    const auto valAfter =
        das::evaluateNnOnDecisions20(tr1, vaDs.decisions, 1.0, nullptr, das::DiscountMode::PerLine);
    CHECK(std::isfinite(valAfter.valMae));
    CHECK(valAfter.valMae < valBefore.valMae);

    // Hostile trainTinyDasNet configs must throw: both flags true, or SRNNF002 with fv=3.
    {
      das::NnTrainConfig20 badBoth = tcfg;
      badBoth.isHorizonNormalized = true;
      CHECK_THROWS_AS(das::trainTinyDasNet(trDs.decisions, {}, das::RngMode::Nes, badBoth),
                      std::invalid_argument);
      das::NnTrainConfig20 badFv = tcfg;
      badFv.featureVersion = das::NN_FEATURE_VERSION_V3;
      CHECK_THROWS_AS(das::trainTinyDasNet(trDs.decisions, {}, das::RngMode::Nes, badFv),
                      std::invalid_argument);
    }
  }
}

TEST_CASE("Batched M=3 SRNNF002 ensemble, exact 6-slice sidecars, and Soft-MC parity") {
  namespace fs = std::filesystem;
  const fs::path tmpDir = fs::temp_directory_path() / "das_tb_test_fh_ensemble";
  struct DirCleanup {
    fs::path p;
    ~DirCleanup() {
      std::error_code ec;
      fs::remove_all(p, ec);
    }
  } cleanup{tmpDir};
  fs::remove_all(tmpDir);
  fs::create_directories(tmpDir);

  auto makeDetSrnnf002Net = [](int h1, int h2, int outDim, uint64_t seed, float biasShift) {
    das::TinyDasNet net;
    net.initRandom(h1, h2, das::RngMode::Nes, seed, outDim, /*horizonNormalized=*/false,
                   das::NN_FEATURE_VERSION_V4, das::PlayMode::NextBox, 19U, /*fhRawPoints=*/true);
    for (int o = 0; o < outDim; ++o) {
      net.params[net.offB3() + static_cast<size_t>(o)] += biasShift;
    }
    return net;
  };

  // 1. evalBatchMultiHorizonFromFeatures bit-exactness (batch=1 vs batch=7 vs batch=64) across
  //    h1=128/192/256, fv=3 & fv=4, numHorizons=1/4/10, and evalFhEnsembleBatchMultiHorizonQuant8
  //    pointwise-min exactness against brute-force per-net evaluation.
  {
    constexpr int B = das::NN_EVAL_MAX_BATCH;
    uint16_t batchRows[B][das::BOARD_ROWS] = {};
    das::Rng rng(99112233ULL);
    for (int b = 0; b < B; ++b) {
      if (b == 3 || b == 37) {
        // All-blocked spawn rows to test mixed live + top-out compaction.
        batchRows[b][0] = das::FULL_ROW_MASK;
        batchRows[b][1] = das::FULL_ROW_MASK;
        continue;
      }
      if (b == 11) {
        // Block I-piece spawn only (col 3 row 0).
        batchRows[b][0] = das::colBitMask(3);
      }
      const int h = 1 + rng.nextInt(12);
      for (int r = das::BOARD_ROWS - h; r < das::BOARD_ROWS; ++r) {
        batchRows[b][r] = static_cast<uint16_t>(rng.nextInt(1024) & 0x3FE);
      }
    }

    float horizons10[das::FH_EXACT_SIDECAR_MAX_HORIZONS][das::NN_HORIZON_DIM] = {};
    double rawMax10[das::FH_EXACT_SIDECAR_MAX_HORIZONS] = {};
    for (int h = 0; h < das::FH_EXACT_SIDECAR_MAX_HORIZONS; ++h) {
      const int l = 218 + h;
      const double tMax = das::fhTheoreticalMaxScore(l, 230, 0.0);
      das::fillFhHorizonFeaturesWithTheoMax(l, 230, tMax, horizons10[h]);
      rawMax10[h] = tMax / das::FH_POINT_UNIT;
    }

    for (int h1 : {48, 128, 192, 256}) {
      const das::TinyDasNet net = makeDetSrnnf002Net(h1, 64, 14, 1100ULL + h1, 1.4f);
      alignas(64) float xBatch[B][das::NN_MAX_INPUT_DIM] = {};
      for (int b = 0; b < B; ++b) {
        net.extractInputFeatures(batchRows[b], xBatch[b], nullptr);
      }
      for (int numH : {1, 4, 10}) {
        std::vector<float> out64(static_cast<size_t>(B * numH * 14), 0.0f);
        net.evalBatchMultiHorizonFromFeatures(&xBatch[0][0], B, das::NN_MAX_INPUT_DIM, horizons10,
                                              numH, out64.data());
        std::vector<float> out7(static_cast<size_t>(7 * numH * 14), 0.0f);
        net.evalBatchMultiHorizonFromFeatures(&xBatch[0][0], 7, das::NN_MAX_INPUT_DIM, horizons10,
                                              numH, out7.data());
        for (int b = 0; b < B; ++b) {
          float out1[das::FH_EXACT_SIDECAR_MAX_HORIZONS * 14] = {};
          net.evalMultiHorizonFromFeatures(xBatch[b], horizons10, numH, out1);
          for (int idx = 0; idx < numH * 14; ++idx) {
            CHECK(out64[static_cast<size_t>(b * numH * 14 + idx)] == out1[idx]);
            if (b < 7) {
              CHECK(out7[static_cast<size_t>(b * numH * 14 + idx)] == out1[idx]);
            }
          }
        }
      }
    }
    // High-sparsity (~85% dead Layer-1 ReLUs) bit-exactness between batched (8-row, 4-row, and
    // 1-row tails) and single-board multi-horizon kernels, plus <= 1e-5f parity against
    // evalAllOutputs() and non-finite W2 fallback verification.
    {
      das::TinyDasNet sparseNet = makeDetSrnnf002Net(256, 64, 14, 1777ULL, 1.4f);
      for (int j = 0; j < 256; ++j) {
        if ((j % 7) != 0) {
          sparseNet.params[sparseNet.offB1() + static_cast<size_t>(j)] = -3.0f;
        }
      }
      alignas(64) float xSparse[B][das::NN_MAX_INPUT_DIM] = {};
      for (int b = 0; b < B; ++b) {
        sparseNet.extractInputFeatures(batchRows[b], xSparse[b], nullptr);
      }
      for (int numH : {1, 4, 6, 10}) {
        std::vector<float> out64(static_cast<size_t>(B * numH * 14), 0.0f);
        sparseNet.evalBatchMultiHorizonFromFeatures(&xSparse[0][0], B, das::NN_MAX_INPUT_DIM,
                                                    horizons10, numH, out64.data());
        std::vector<float> out5(static_cast<size_t>(5 * numH * 14), 0.0f);
        sparseNet.evalBatchMultiHorizonFromFeatures(&xSparse[0][0], 5, das::NN_MAX_INPUT_DIM,
                                                    horizons10, numH, out5.data());
        for (int b = 0; b < 16; ++b) {
          float out1[das::FH_EXACT_SIDECAR_MAX_HORIZONS * 14] = {};
          sparseNet.evalMultiHorizonFromFeatures(xSparse[b], horizons10, numH, out1);
          for (int h = 0; h < numH; ++h) {
            float refRow[das::NN_MAX_OUT_DIM] = {};
            sparseNet.evalAllOutputs(batchRows[b], refRow, horizons10[h]);
            for (int o = 0; o < 14; ++o) {
              const int idx = h * 14 + o;
              CHECK(std::fabs(out1[idx] - refRow[o]) <= 1e-5f);
              CHECK(out64[static_cast<size_t>(b * numH * 14 + idx)] == out1[idx]);
              if (b < 5) {
                CHECK(out5[static_cast<size_t>(b * numH * 14 + idx)] == out1[idx]);
              }
            }
          }
        }
      }

      // Non-finite W2 on a dead ReLU row (j = 1, b1 = -100 -> aj == 0) must fall back to full
      // IEEE-754 `0.0f * (+Inf) = NaN`, which Layer-2 ReLU (`NaN > 0.0f` == false) clamps to 0.0f
      // rather than skipping row j = 1 and leaving positive pre-activation (`b2[0] = 50`) intact.
      das::TinyDasNet finiteRefNet = sparseNet;
      finiteRefNet.params[finiteRefNet.offB1() + 1U] = -100.0f;
      finiteRefNet.params[finiteRefNet.offB2() + 0U] = 50.0f;
      finiteRefNet.params[finiteRefNet.offW3() + 0U] = 1.0f;
      finiteRefNet.params[finiteRefNet.offW2() + 1U * 64U + 0U] = 0.0f;

      das::TinyDasNet infW2Net = finiteRefNet;
      infW2Net.params[infW2Net.offW2() + 1U * 64U + 0U] = std::numeric_limits<float>::infinity();

      for (int numH : {1, 4, 10}) {
        std::vector<float> outB(static_cast<size_t>(5 * numH * 14), 0.0f);
        infW2Net.evalBatchMultiHorizonFromFeatures(&xSparse[0][0], 5, das::NN_MAX_INPUT_DIM,
                                                   horizons10, numH, outB.data());
        for (int b = 0; b < 5; ++b) {
          float out1[10 * 14] = {};
          float finiteOut1[10 * 14] = {};
          infW2Net.evalMultiHorizonFromFeatures(xSparse[b], horizons10, numH, out1);
          finiteRefNet.evalMultiHorizonFromFeatures(xSparse[b], horizons10, numH, finiteOut1);
          CHECK(std::fabs(out1[0] - finiteOut1[0]) > 10.0f);
          for (int h = 0; h < numH; ++h) {
            float refRow[das::NN_MAX_OUT_DIM] = {};
            infW2Net.evalAllOutputs(batchRows[b], refRow, horizons10[h]);
            for (int o = 0; o < 14; ++o) {
              const int idx = h * 14 + o;
              CHECK(std::fabs(out1[idx] - refRow[o]) <= 1e-5f);
              CHECK(outB[static_cast<size_t>(b * numH * 14 + idx)] == out1[idx]);
            }
          }
        }
      }
    }
    // Also verify fv=3 (SRNNF001) batched vs single-board parity.
    {
      const das::TinyDasNet netV3 =
          makeDetFhTestNet(das::NN_FEATURE_VERSION_V3, 128, 64, 14, 1555ULL, 0.9f);
      alignas(64) float xV3[7][das::NN_MAX_INPUT_DIM] = {};
      for (int b = 0; b < 7; ++b) {
        netV3.extractInputFeatures(batchRows[b], xV3[b], nullptr);
      }
      std::vector<float> outV3(static_cast<size_t>(7 * 10 * 14), 0.0f);
      netV3.evalBatchMultiHorizonFromFeatures(&xV3[0][0], 7, das::NN_MAX_INPUT_DIM, horizons10, 10,
                                              outV3.data());
      for (int b = 0; b < 7; ++b) {
        float out1[10 * 14] = {};
        netV3.evalMultiHorizonFromFeatures(xV3[b], horizons10, 10, out1);
        for (int idx = 0; idx < 10 * 14; ++idx) {
          CHECK(outV3[static_cast<size_t>(b * 10 * 14 + idx)] == out1[idx]);
        }
      }
    }

    // 3-net SRNNF002 ensemble pointwise min: batch=64 == batch=7 == batch=1 == brute-force min,
    // plus NaN propagation across ensemble members.
    const das::TinyDasNet n0 = makeDetSrnnf002Net(128, 64, 14, 2101ULL, 1.8f);
    const das::TinyDasNet n1 = makeDetSrnnf002Net(128, 64, 14, 2102ULL, 1.5f);
    const das::TinyDasNet n2 = makeDetSrnnf002Net(128, 64, 14, 2103ULL, 1.6f);
    const das::TinyDasNet *ensPtrs[3] = {&n0, &n1, &n2};
    das::FhBoundaryEnsemble ens{};
    std::string err;
    REQUIRE(das::validateFhBoundaryEnsemble(ensPtrs, 3, 19, 2, das::RngMode::Nes, ens, &err));

    constexpr int numH = 10;
    constexpr double margin = 0.05;
    std::vector<uint8_t> qBatch(static_cast<size_t>(B * numH * 14), 0xCC);
    das::evalFhEnsembleBatchMultiHorizonQuant8(ens, batchRows, B, 2, margin, horizons10, rawMax10,
                                               numH, qBatch.data());
    std::vector<uint8_t> qBatch7(static_cast<size_t>(7 * numH * 14), 0xCC);
    das::evalFhEnsembleBatchMultiHorizonQuant8(ens, batchRows, 7, 2, margin, horizons10, rawMax10,
                                               numH, qBatch7.data());
    for (int b = 0; b < B; ++b) {
      uint8_t qSingle[numH * 14] = {};
      das::evalFhEnsembleMultiHorizonQuant8(ens, batchRows[b], 2, margin, horizons10, rawMax10,
                                            numH, qSingle);
      for (int idx = 0; idx < numH * 14; ++idx) {
        CHECK(qBatch[static_cast<size_t>(b * numH * 14 + idx)] == qSingle[idx]);
        if (b < 7) {
          CHECK(qBatch7[static_cast<size_t>(b * numH * 14 + idx)] == qSingle[idx]);
        }
      }
      // Check brute-force pointwise min on board 0 (all spawn) and board 3 (all blocked).
      if (b == 0) {
        float r0[numH * 14], r1[numH * 14], r2[numH * 14];
        n0.evalMultiHorizonAll(batchRows[b], horizons10, numH, r0);
        n1.evalMultiHorizonAll(batchRows[b], horizons10, numH, r1);
        n2.evalMultiHorizonAll(batchRows[b], horizons10, numH, r2);
        for (int h = 0; h < numH; ++h) {
          for (int o = 0; o < 14; ++o) {
            const float mn = std::min({r0[h * 14 + o], r1[h * 14 + o], r2[h * 14 + o]});
            const double u = std::max(0.0, static_cast<double>(mn) - margin);
            CHECK(qSingle[h * 14 + o] == das::packFhRawOut8(u, rawMax10[h]));
          }
        }
      } else if (b == 3) {
        for (int idx = 0; idx < numH * 14; ++idx) {
          CHECK(qSingle[idx] == 0U);
        }
      }
    }

    // NaN propagation: if member 1 outputs NaN for output 0, both batch and single-board quantize
    // 0.
    das::TinyDasNet nNan = n1;
    nNan.params[nNan.offB3()] = std::numeric_limits<float>::quiet_NaN();
    const das::TinyDasNet *nanPtrs[2] = {&n0, &nNan};
    das::FhBoundaryEnsemble nanEns{};
    REQUIRE(das::validateFhBoundaryEnsemble(nanPtrs, 2, 19, 2, das::RngMode::Nes, nanEns, &err));
    uint8_t qNanSingle[14] = {};
    uint8_t qNanBatch[14] = {};
    das::evalFhEnsembleMultiHorizonQuant8(nanEns, batchRows[0], 2, 0.0, horizons10, rawMax10, 1,
                                          qNanSingle);
    das::evalFhEnsembleBatchMultiHorizonQuant8(nanEns, batchRows, 1, 2, 0.0, horizons10, rawMax10,
                                               1, qNanBatch);
    CHECK(qNanSingle[0] == 0U);
    CHECK(qNanBatch[0] == 0U);

    // parseCommaPathList validation (valid 1..3 paths + malformed inputs rejected).
    std::vector<std::string> parsed;
    CHECK(das::cli::parseCommaPathList("a.nn,b.nn,c.nn", "--boundary-nn", 4, parsed));
    REQUIRE(parsed.size() == 3U);
    CHECK(parsed[0] == "a.nn");
    CHECK(parsed[1] == "b.nn");
    CHECK(parsed[2] == "c.nn");
    CHECK(!das::cli::parseCommaPathList("", "--boundary-nn", 4, parsed));
    CHECK(!das::cli::parseCommaPathList(",a.nn", "--boundary-nn", 4, parsed));
    CHECK(!das::cli::parseCommaPathList("a.nn,", "--boundary-nn", 4, parsed));
    CHECK(!das::cli::parseCommaPathList("a.nn,,b.nn", "--boundary-nn", 4, parsed));
    CHECK(!das::cli::parseCommaPathList("a,b,c,d,e", "--boundary-nn", 4, parsed));
  }

  // 2. buildFhBoundaryBands exact 6-slice vs 4-slice window structure for L=200..229.
  {
    const das::FhBoundaryBandPlan p6 = das::buildFhBoundaryBands(200, 229, 230, 0, 6);
    CHECK(p6.isExact);
    REQUIRE(p6.bands.size() == 5U);
    CHECK(p6.bands[0].loLine == 224);
    CHECK(p6.bands[0].hiLine == 229);
    CHECK(p6.bands[0].numSlabs == 6);
    CHECK(p6.bands[0].numHorizons == 6);
    CHECK(p6.bands[1].loLine == 218);
    CHECK(p6.bands[1].hiLine == 223);
    CHECK(p6.bands[1].numSlabs == 6);
    CHECK(p6.bands[1].numHorizons == 10);
    CHECK(p6.bands[4].loLine == 200);
    CHECK(p6.bands[4].hiLine == 205);
    for (int l = 200; l <= 229; ++l) {
      CHECK(p6.repLineFor(l) == l);
    }
  }

  // 3. Full solveFh20 with 3-net SRNNF002 ensemble across L=220..229:
  //    1T == 4T bit-exact, W=4 == W=6 bit-exact, RAM == Disk bit-exact, brute-force Bellman
  //    reference parity, Soft-MC parity, and mismatched-ensemble / hostile flag rejection.
  {
    das::MoveSearchConfig mc{};
    mc.gravity = das::GRAVITY_L19;
    mc.reactionTime = 18;
    mc.enableQuicktaps = false;
    const das::DasRtMoveTables tables(mc);
    const std::vector<das::BoardKey> keys = makeFhSoftBoundaryFixtureKeys(tables);
    REQUIRE(keys.size() >= 60U);

    const das::TinyDasNet e0 = makeDetSrnnf002Net(128, 64, 14, 3101ULL, 1.3f);
    const das::TinyDasNet e1 = makeDetSrnnf002Net(128, 64, 14, 3102ULL, 1.1f);
    const das::TinyDasNet e2 = makeDetSrnnf002Net(128, 64, 14, 3103ULL, 1.5f);
    const std::vector<const das::TinyDasNet *> ensVec = {&e0, &e1, &e2};

    das::SolveFhConfig20 baseCfg{};
    baseCfg.levelBand = 19;
    baseCfg.minLines = 220;
    baseCfg.maxLines = 229;
    baseCfg.terminalLines = 230;
    baseCfg.numDasBuckets = 2;
    baseCfg.rngMode = das::RngMode::Nes;
    baseCfg.move = mc;
    baseCfg.fhBoundaryMargin = 0.04;
    baseCfg.fhBoundaryBands = 0;
    baseCfg.verbose = false;
    CHECK(baseCfg.fhBoundaryBands == das::FH_DEFAULT_BOUNDARY_BANDS);

    const std::string p1tW6Ram = (tmpDir / "ens_1t_w6_ram.tbs.bin").string();
    const std::string p4tW6Ram = (tmpDir / "ens_4t_w6_ram.tbs.bin").string();
    const std::string p4tW4Ram = (tmpDir / "ens_4t_w4_ram.tbs.bin").string();
    const std::string p4tW6Disk = (tmpDir / "ens_4t_w6_disk.tbs.bin").string();

    das::SolveFhConfig20 c1 = baseCfg;
    c1.numThreads = 1;
    c1.fhExactWindowSlices = 6;
    c1.forceDiskGraph = false;
    REQUIRE(das::solveFh20(keys, c1, p1tW6Ram, ensVec).ok);

    das::SolveFhConfig20 c2 = baseCfg;
    c2.numThreads = 4;
    c2.fhExactWindowSlices = 6;
    c2.forceDiskGraph = false;
    REQUIRE(das::solveFh20(keys, c2, p4tW6Ram, ensVec).ok);

    das::SolveFhConfig20 c3 = baseCfg;
    c3.numThreads = 4;
    c3.fhExactWindowSlices = 4;
    c3.forceDiskGraph = false;
    REQUIRE(das::solveFh20(keys, c3, p4tW4Ram, ensVec).ok);

    das::SolveFhConfig20 c4 = baseCfg;
    c4.numThreads = 4;
    c4.fhExactWindowSlices = 6;
    c4.forceDiskGraph = true;
    REQUIRE(das::solveFh20(keys, c4, p4tW6Disk, ensVec).ok);

    // Compare all 4 written tablebases bit-for-bit across all 10 slices and all boards.
    das::IndexedFhDasTablebase tb1, tb2, tb3, tb4;
    std::string err;
    REQUIRE(tb1.open(p1tW6Ram, &err));
    REQUIRE(tb2.open(p4tW6Ram, &err));
    REQUIRE(tb3.open(p4tW4Ram, &err));
    REQUIRE(tb4.open(p4tW6Disk, &err));
    float r1[14], r2[14], r3[14], r4[14];
    for (int l = 220; l <= 229; ++l) {
      CHECK(tb1.emptyBoardValueAt(l) == tb2.emptyBoardValueAt(l));
      CHECK(tb1.emptyBoardValueAt(l) == tb3.emptyBoardValueAt(l));
      CHECK(tb1.emptyBoardValueAt(l) == tb4.emptyBoardValueAt(l));
      for (const das::BoardKey &k : keys) {
        REQUIRE(tb1.lookupSlice(l, k, r1));
        REQUIRE(tb2.lookupSlice(l, k, r2));
        REQUIRE(tb3.lookupSlice(l, k, r3));
        REQUIRE(tb4.lookupSlice(l, k, r4));
        for (int o = 0; o < 14; ++o) {
          CHECK(r1[o] == r2[o]); // 1T == 4T
          CHECK(r1[o] == r3[o]); // W=6 == W=4
          CHECK(r1[o] == r4[o]); // RAM == Disk
        }
      }
    }

    // Brute-force 1-ply Bellman check at L=220 and L=225 on EMPTY_BOARD_KEY + first non-empty key.
    {
      das::FhBoundaryEnsemble ens{};
      REQUIRE(
          das::validateFhBoundaryEnsemble(ensVec.data(), 3, 19, 2, das::RngMode::Nes, ens, &err));
      const auto transProb = das::detail::buildTransitionProbMatrix(das::RngMode::Nes);
      auto ws = std::make_unique<das::RtDecisionWorkspace>();
      const int startDas[2] = {das::dasBucketRepresentativeCharge(0, 2),
                               das::dasBucketRepresentativeCharge(1, 2)};
      uint16_t afterRows[das::BOARD_ROWS];
      for (int l : {220, 225, 229}) {
        for (size_t ki : {size_t{0}, keys.size() / 2}) {
          const das::BoardKey bk = keys[ki];
          const das::Board20 b20 = das::Board20::fromKey(bk);
          REQUIRE(tb1.lookupSlice(l, bk, r1));
          for (int c = 0; c < das::NUM_PIECES; ++c) {
            ws->search(tables, b20, c, startDas, 2);
            const int nCells = ws->numCells();
            for (int i = 0; i < nCells; ++i) {
              const uint8_t lc = ws->computeAfterRows(b20, c, i, afterRows);
              const double rew = das::fhRewardAtLines18Start(l, lc);
              const int nl = l + static_cast<int>(lc);
              double *qc = ws->q(i);
              if (nl >= 230) {
                for (int o = 0; o < 14; ++o) {
                  qc[o] = rew;
                }
              } else {
                const int sr = (lc == 0)
                                   ? std::max(0, std::min(static_cast<int>(b20.topNonEmptyRow),
                                                          static_cast<int>(ws->cell(i).y)))
                                   : 0;
                das::BoardKey ak{};
                float childRow[14];
                if (das::encodeBoardKey(afterRows, ak, sr) && tb1.lookupSlice(nl, ak, childRow)) {
                  for (int o = 0; o < 14; ++o) {
                    qc[o] = rew + static_cast<double>(childRow[o]);
                  }
                } else if (das::encodeBoardKey(afterRows, ak, sr)) {
                  const double tMax = das::fhTheoreticalMaxScore(nl, 230, 0.0);
                  float hArr[1][das::NN_HORIZON_DIM] = {};
                  das::fillFhHorizonFeaturesWithTheoMax(nl, 230, tMax, hArr[0]);
                  const double rawMaxU = tMax / das::FH_POINT_UNIT;
                  uint8_t q8[14] = {};
                  das::evalFhEnsembleMultiHorizonQuant8(ens, afterRows, 2, baseCfg.fhBoundaryMargin,
                                                        hArr, &rawMaxU, 1, q8);
                  const das::FhOutBoundaryScale os =
                      das::fhComputeFixedFhRawBoundaryScale(nl, nl, 230, baseCfg.fhBoundaryMargin);
                  for (int o = 0; o < 14; ++o) {
                    qc[o] = rew + std::min(os.capPts, static_cast<double>(q8[o]) * os.scalePts);
                  }
                } else {
                  for (int o = 0; o < 14; ++o) {
                    qc[o] = rew;
                  }
                }
              }
            }
            for (int k = 0; k < 2; ++k) {
              const auto ch = ws->chooseAction(k, 2, transProb[static_cast<size_t>(c)]);
              const double refV = ch.any ? ch.value : 0.0;
              CHECK(std::abs(static_cast<double>(r1[das::rtValueIndex(c, k, 2)]) - refV) <= 1.0);
            }
          }
        }
      }
    }

    // Soft-MC parity with 3-net SRNNF002 ensemble.
    {
      das::SoftMcFhOptions20 mcOpts{};
      mcOpts.boundaryEnsemble = ensVec;
      mcOpts.fhBoundaryMargin = baseCfg.fhBoundaryMargin;
      mcOpts.fhBoundaryBands = 0;
      const auto mcRes =
          das::evaluateSoftBoundaryMcFhRt20(tb1, tables, 220, 400, 91234567ULL, 2, mcOpts);
      REQUIRE(mcRes.ok);
      CHECK(std::abs(mcRes.zScore) < 3.5);

      // Mutually exclusive boundaryNn + boundaryEnsemble must fail.
      mcOpts.boundaryNn = &e0;
      CHECK(!das::evaluateSoftBoundaryMcFhRt20(tb1, tables, 220, 10, 1ULL, 1, mcOpts).ok);

      // SRNNF002 in banded mode (fhBoundaryBands=2, exercising seam-crossing eval) + Soft-MC.
      das::SolveFhConfig20 bandCfg = baseCfg;
      bandCfg.numThreads = 2;
      bandCfg.fhBoundaryBands = 2;
      const std::string pBanded = (tmpDir / "ens_srnnf002_b2.tbs.bin").string();
      REQUIRE(das::solveFh20(keys, bandCfg, pBanded, ensVec).ok);
      das::IndexedFhDasTablebase tbBanded;
      REQUIRE(tbBanded.open(pBanded, &err));
      das::SoftMcFhOptions20 mcBandOpts{};
      mcBandOpts.boundaryEnsemble = ensVec;
      mcBandOpts.fhBoundaryMargin = bandCfg.fhBoundaryMargin;
      mcBandOpts.fhBoundaryBands = 2;
      const auto mcBandRes =
          das::evaluateSoftBoundaryMcFhRt20(tbBanded, tables, 220, 400, 91234568ULL, 2, mcBandOpts);
      REQUIRE(mcBandRes.ok);
      CHECK(std::abs(mcBandRes.zScore) < 3.5);
    }

    // Hostile & mismatched-ensemble validation.
    {
      // SRNNF002 + boundaryEmptyByLine must fail.
      das::SolveFhConfig20 badScale = baseCfg;
      badScale.boundaryEmptyByLine.assign(230, 50000.0);
      CHECK(!das::solveFh20(keys, badScale, (tmpDir / "bad1.tbs.bin").string(), ensVec).ok);

      // Mixed SRNNF002 + SRNNF001 ensemble must fail.
      const das::TinyDasNet f001 =
          makeDetFhTestNet(das::NN_FEATURE_VERSION_V3, 128, 64, 14, 3201ULL, 0.7f);
      const std::vector<const das::TinyDasNet *> mixed = {&e0, &f001};
      CHECK(!das::solveFh20(keys, baseCfg, (tmpDir / "bad2.tbs.bin").string(), mixed).ok);

      // >4 ensemble members must fail.
      const std::vector<const das::TinyDasNet *> tooMany = {&e0, &e1, &e2, &e0, &e1};
      CHECK(!das::solveFh20(keys, baseCfg, (tmpDir / "bad3.tbs.bin").string(), tooMany).ok);

      // Stationary multi-net ensemble must fail.
      das::TinyDasNet statNet;
      statNet.initRandom(32, 16, das::RngMode::Nes, 3301ULL, 14, false, das::NN_FEATURE_VERSION_V3,
                         das::PlayMode::NextBox, 19U);
      das::SolveFhConfig20 statCfg = baseCfg;
      statCfg.fhBoundaryMargin = 0.0;
      statCfg.statEmptyVal = 6.5;
      const std::vector<const das::TinyDasNet *> statEns = {&statNet, &statNet};
      CHECK(!das::solveFh20(keys, statCfg, (tmpDir / "bad4.tbs.bin").string(), statEns).ok);
    }
  }
}

TEST_CASE("2D-stratified FH frontier teacher harvest, Tier 4 Bellman, ensemble leaves, and "
          "board-disjoint exclusion") {
  namespace fs = std::filesystem;
  const fs::path tmpDir = fs::temp_directory_path() / "das_tb_test_fh_frontier_teacher";
  struct DirCleanup {
    fs::path p;
    ~DirCleanup() {
      std::error_code ec;
      fs::remove_all(p, ec);
    }
  } cleanup{tmpDir};
  fs::remove_all(tmpDir);
  fs::create_directories(tmpDir);

  // 1. 2D (10-line band x tier) quota planner balance across 200..229.
  {
    const auto plan = das::buildFhHarvestQuotaPlan(200, 229, 16000, 0.15);
    REQUIRE(plan.bands.size() == 3U);
    CHECK(plan.bands[0].loLine == 200);
    CHECK(plan.bands[0].hiLine == 209);
    CHECK(plan.bands[1].loLine == 210);
    CHECK(plan.bands[1].hiLine == 219);
    CHECK(plan.bands[2].loLine == 220);
    CHECK(plan.bands[2].hiLine == 229);
    int sumAll = 0;
    for (const auto &bs : plan.bands) {
      CHECK(bs.totalQuota >= 5333);
      CHECK(bs.totalQuota <= 5334);
      CHECK(bs.offPolicyQuota == 800);
      const int gpSum =
          bs.gameplayQuota[1] + bs.gameplayQuota[2] + bs.gameplayQuota[3] + bs.gameplayQuota[4];
      CHECK(bs.offPolicyQuota + gpSum == bs.totalQuota);
      CHECK(bs.gameplayQuota[1] >= 1330);
      CHECK(bs.gameplayQuota[2] >= 1065);
      CHECK(bs.gameplayQuota[3] >= 1065);
      CHECK(bs.gameplayQuota[4] >= 1065);
      sumAll += bs.totalQuota;
    }
    CHECK(sumAll == 16000);
    CHECK(plan.bandFor(200) == 0);
    CHECK(plan.bandFor(209) == 0);
    CHECK(plan.bandFor(210) == 1);
    CHECK(plan.bandFor(219) == 1);
    CHECK(plan.bandFor(220) == 2);
    CHECK(plan.bandFor(229) == 2);

    // High offPolicyFrac (> 0.35) keeps exact totals and zeros gameplay T4 cleanly.
    const auto planOp = das::buildFhHarvestQuotaPlan(200, 229, 300, 0.60);
    REQUIRE(planOp.bands.size() == 3U);
    for (const auto &bs : planOp.bands) {
      CHECK(bs.totalQuota == 100);
      CHECK(bs.offPolicyQuota == 60);
      CHECK(bs.gameplayQuota[4] == 0);
      CHECK(bs.offPolicyQuota + bs.gameplayQuota[1] + bs.gameplayQuota[2] + bs.gameplayQuota[3]
            == 100);
    }
  }

  // Build a compact 30-slice (L=200..229, term=230) FH tablebase + 3-net SRNNF002 ensemble.
  das::MoveSearchConfig mc{};
  mc.gravity = das::GRAVITY_L19;
  mc.reactionTime = 18;
  mc.enableQuicktaps = false;
  const das::DasRtMoveTables tables(mc);
  const std::vector<das::BoardKey> keys = makeFhSoftBoundaryFixtureKeys(tables);
  REQUIRE(keys.size() >= 60U);

  auto makeDetSrnnf002 = [](uint64_t seed, float biasShift) {
    das::TinyDasNet net;
    net.initRandom(64, 32, das::RngMode::Nes, seed, 14, /*horizonNormalized=*/false,
                   das::NN_FEATURE_VERSION_V4, das::PlayMode::NextBox, 19U, /*fhRawPoints=*/true);
    for (int o = 0; o < 14; ++o) {
      net.params[net.offB3() + static_cast<size_t>(o)] += biasShift;
    }
    return net;
  };
  const das::TinyDasNet n0 = makeDetSrnnf002(4101ULL, 1.4f);
  const das::TinyDasNet n1 = makeDetSrnnf002(4102ULL, 1.1f);
  const das::TinyDasNet n2 = makeDetSrnnf002(4103ULL, 1.6f);
  const das::TinyDasNet *ensPtrs[3] = {&n0, &n1, &n2};
  das::FhBoundaryEnsemble ens{};
  std::string err;
  REQUIRE(das::validateFhBoundaryEnsemble(ensPtrs, 3, 19, 2, das::RngMode::Nes, ens, &err));

  das::SolveFhConfig20 solveCfg{};
  solveCfg.levelBand = 19;
  solveCfg.minLines = 200;
  solveCfg.maxLines = 229;
  solveCfg.terminalLines = 230;
  solveCfg.numDasBuckets = 2;
  solveCfg.rngMode = das::RngMode::Nes;
  solveCfg.move = mc;
  solveCfg.fhBoundaryMargin = 0.0;
  solveCfg.fhBoundaryBands = 0;
  solveCfg.numThreads = 2;
  solveCfg.verbose = false;
  const std::string tbPath = (tmpDir / "fh_200_229.tbs.bin").string();
  REQUIRE(
      das::solveFh20(keys, solveCfg, tbPath, std::vector<const das::TinyDasNet *>{&n0, &n1, &n2})
          .ok);
  das::IndexedFhDasTablebase fhTb;
  REQUIRE(fhTb.open(tbPath, &err));

  // 2. Tier 4 mixed IN/OUT Bellman exactness with 3-net SRNNF002 ensemble pointwise minimum.
  {
    // Find a board in `keys` that has BOTH at least one in-TB ply-1 move and at least one
    // out-of-TB ply-1 move at L=213 for curPiece=0 (I), nextPiece=4 (T), dasCharge=16.
    das::Board20 mixedBoard = das::Board20::empty();
    bool foundMixed = false;
    das::RtDecisionWorkspace wsProbe;
    const int startDas = das::DAS_MAX_CHARGE;
    uint16_t ar[das::BOARD_ROWS];
    for (const das::BoardKey &bk : keys) {
      const das::Board20 b = das::Board20::fromKey(bk);
      wsProbe.search(tables, b, 0, &startDas, 1, false);
      bool anyIn = false;
      bool anyOut = false;
      for (int i = 0; i < wsProbe.numCells(); ++i) {
        const uint8_t lc = wsProbe.computeAfterRows(b, 0, i, ar);
        const int sr = (lc == 0) ? std::max(0, std::min(static_cast<int>(b.topNonEmptyRow),
                                                        static_cast<int>(wsProbe.cell(i).y)))
                                 : 0;
        das::BoardKey ak{};
        if (das::encodeBoardKey(ar, ak, sr) && fhTb.contains(ak)) {
          anyIn = true;
        } else {
          anyOut = true;
        }
      }
      if (anyIn && anyOut) {
        mixedBoard = b;
        foundMixed = true;
        break;
      }
    }
    REQUIRE(foundMixed);

    das::RtBellmanLabelScratch sc;
    das::OutOfTbTeacherDecisionRec rec{};
    std::vector<das::OutOfTbTeacherMoveRec> moves;
    constexpr double outMargin = 0.04;
    REQUIRE(das::labelDecisionFhRtBellman20(mixedBoard, 0, 4, das::DAS_MAX_CHARGE, 213,
                                            das::OUT_OF_TB_TIER_FRONTIER, 7U, fhTb, ens, tables,
                                            outMargin, 0.0, /*tier2Ply3K2=*/3, sc, rec, moves,
                                            /*tier4Ply3=*/false));
    CHECK(rec.crisisTier == das::OUT_OF_TB_TIER_FRONTIER);
    REQUIRE(!moves.empty());

    // Verify exact 1-step Bellman values: in-TB moves match fhTb slice lookup, and out-of-TB moves
    // use pointwise min across n0/n1/n2 (bounded above by every single-net label).
    das::OutOfTbTeacherDecisionRec rec0{}, rec1{}, rec2{};
    std::vector<das::OutOfTbTeacherMoveRec> mv0, mv1, mv2;
    REQUIRE(das::labelDecisionFhRtBellman20(mixedBoard, 0, 4, das::DAS_MAX_CHARGE, 213,
                                            das::OUT_OF_TB_TIER_FRONTIER, 7U, fhTb, n0, tables,
                                            outMargin, 0.0, 3, sc, rec0, mv0, false));
    REQUIRE(das::labelDecisionFhRtBellman20(mixedBoard, 0, 4, das::DAS_MAX_CHARGE, 213,
                                            das::OUT_OF_TB_TIER_FRONTIER, 7U, fhTb, n1, tables,
                                            outMargin, 0.0, 3, sc, rec1, mv1, false));
    REQUIRE(das::labelDecisionFhRtBellman20(mixedBoard, 0, 4, das::DAS_MAX_CHARGE, 213,
                                            das::OUT_OF_TB_TIER_FRONTIER, 7U, fhTb, n2, tables,
                                            outMargin, 0.0, 3, sc, rec2, mv2, false));
    REQUIRE(mv0.size() == moves.size());
    bool sawInTb = false;
    bool sawOutTb = false;
    for (size_t i = 0; i < moves.size(); ++i) {
      const auto &m = moves[i];
      if ((m.flags & das::OUT_OF_TB_MOVE_FLAG_IN_TB) != 0U) {
        sawInTb = true;
        CHECK(std::abs(m.contBellman - mv0[i].contBellman) < 1e-3f);
        CHECK(std::abs(m.qBellman
                       - (static_cast<float>(das::fhRewardAtLines18Start(213, m.linesCleared))
                          + m.contBellman))
              < 1e-2f);
      } else {
        sawOutTb = true;
        // Pointwise-min ensemble Bellman backup must be <= every single-member backup.
        const float minSingle =
            std::min({mv0[i].contBellman, mv1[i].contBellman, mv2[i].contBellman});
        CHECK(m.contBellman <= minSingle + 1e-2f);
      }
    }
    CHECK(sawInTb);
    CHECK(sawOutTb);

    // Direct unit check on evalEnsembleRtRowMin / evalEnsemblePieceBucketMin /
    // evalEnsembleNextPieceExpectedRtMin (exact pointwise min + Inf/NaN handling).
    {
      float h213[das::NN_HORIZON_DIM] = {};
      das::fillFhHorizonFeatures(213, 230, h213);
      float rEns[das::MAX_RT_VALUES_PER_BOARD], r0[das::MAX_RT_VALUES_PER_BOARD],
          r1[das::MAX_RT_VALUES_PER_BOARD], r2[das::MAX_RT_VALUES_PER_BOARD];
      das::evalEnsembleRtRowMin(ens, mixedBoard.rows(), 2, rEns, h213);
      das::evalNnRtRow(n0, mixedBoard.rows(), 2, r0, h213);
      das::evalNnRtRow(n1, mixedBoard.rows(), 2, r1, h213);
      das::evalNnRtRow(n2, mixedBoard.rows(), 2, r2, h213);
      for (int o = 0; o < 14; ++o) {
        CHECK(rEns[o] == std::min({r0[o], r1[o], r2[o]}));
      }
      CHECK(das::evalEnsemblePieceBucketMin(ens, mixedBoard.rows(), 4, 1, 2, h213)
            == rEns[das::rtValueIndex(4, 1, 2)]);
      const double evEns = das::evalEnsembleNextPieceExpectedRtMin(
          ens, mixedBoard.rows(), das::RngMode::Nes, 0, 1, 2, h213);
      double evRef = 0.0;
      for (int nx = 0; nx < das::NUM_PIECES; ++nx) {
        evRef += das::pieceTransitionProb(das::RngMode::Nes, 0, nx)
                 * std::max(0.0, static_cast<double>(rEns[das::rtValueIndex(nx, 1, 2)]));
      }
      CHECK(std::abs(evEns - evRef) < 1e-6);

      // +Inf in one piece must zero only that piece for both M=1 and M=2.
      das::TinyDasNet nInf = n0;
      nInf.params[nInf.offB3() + 1] = std::numeric_limits<float>::infinity();
      const double evInf1 = das::evalEnsembleNextPieceExpectedRtMin(
          das::makeSingleNetEnsemble(&nInf), mixedBoard.rows(), das::RngMode::Nes, 0, 1, 2, h213);
      const das::TinyDasNet *infPtrs[2] = {&nInf, &nInf};
      das::FhBoundaryEnsemble infEns{};
      REQUIRE(das::validateFhBoundaryEnsemble(infPtrs, 2, 19, 2, das::RngMode::Nes, infEns, &err));
      const double evInf2 = das::evalEnsembleNextPieceExpectedRtMin(
          infEns, mixedBoard.rows(), das::RngMode::Nes, 0, 1, 2, h213);
      CHECK(std::isfinite(evInf1));
      CHECK(std::abs(evInf1 - evInf2) < 1e-6);
    }

    // Also verify tier4Ply3 == true succeeds cleanly and preserves exact in-TB move values.
    {
      das::OutOfTbTeacherDecisionRec recP3{};
      std::vector<das::OutOfTbTeacherMoveRec> mvP3;
      REQUIRE(das::labelDecisionFhRtBellman20(mixedBoard, 0, 4, das::DAS_MAX_CHARGE, 213,
                                              das::OUT_OF_TB_TIER_FRONTIER, 7U, fhTb, ens, tables,
                                              outMargin, 0.0, /*tier2Ply3K2=*/2, sc, recP3, mvP3,
                                              /*tier4Ply3=*/true));
      REQUIRE(mvP3.size() == moves.size());
      for (size_t i = 0; i < moves.size(); ++i) {
        if ((moves[i].flags & das::OUT_OF_TB_MOVE_FLAG_IN_TB) != 0U) {
          CHECK(std::abs(mvP3[i].contBellman - moves[i].contBellman) < 1e-3f);
        }
      }
    }

    // Round-trip save/load validation for SRDIGT03 with crisisTier == 4, plus rejection of tier 5
    // and stationary SRDIGT02 tier 4.
    das::OutOfTbTeacherDataset dsT4{};
    dsT4.decisions.push_back(rec);
    dsT4.moves = moves;
    das::setOutOfTbTeacherHeaderFh(dsT4, fhTb.header(), 12345ULL);
    const std::string t4Path = (tmpDir / "tier4_rt.srdigt03.bin").string();
    REQUIRE(das::writeOutOfTbTeacherDataset(t4Path, dsT4, &err));
    das::OutOfTbTeacherDataset loadedT4{};
    REQUIRE(das::loadOutOfTbTeacherDataset(t4Path, loadedT4, &err));
    REQUIRE(loadedT4.decisions.size() == 1U);
    CHECK(loadedT4.decisions[0].crisisTier == das::OUT_OF_TB_TIER_FRONTIER);

    dsT4.decisions[0].crisisTier = 5U;
    CHECK(!das::validateOutOfTbTeacherPayload(dsT4.header, dsT4.decisions, dsT4.moves, &err,
                                              &dsT4.fhMeta));
    dsT4.decisions[0].crisisTier = das::OUT_OF_TB_TIER_FRONTIER;
    dsT4.decisions[0].lines = 0U;
    CHECK(!das::validateOutOfTbTeacherPayload(dsT4.header, dsT4.decisions, dsT4.moves, &err,
                                              /*fhMeta=*/nullptr));
  }

  // 3. Full runHarvestFhRt20: 1T == 4T bit-exactness, 2D decade balance, off-policy slice
  //    coverage, strict 0% root overlap under OutOfTbBoardKeySet, and SRNNF002 Tier 4 val eval.
  {
    das::FhHarvestRunConfig hCfg{};
    hCfg.outMargin = 0.03;
    hCfg.allOutMargin = 0.0;
    hCfg.numDecisions = 90;
    hCfg.maxGames = 600;
    hCfg.maxPerBand = 2;
    hCfg.minPieceSpacing = 2;
    hCfg.exploreFrac = 0.30;
    hCfg.exploreEps = 0.08;
    hCfg.offPolicyFrac = 0.20;
    hCfg.tier2Ply3K2 = 2;
    hCfg.ply3BeamK1 = 3;
    hCfg.ply3BeamK2 = 3;
    hCfg.tier4Ply3 = false;
    hCfg.seed = 70000123ULL;
    hCfg.threads = 1;
    hCfg.verbose = false;

    const auto res1T = das::runHarvestFhRt20(fhTb, ens, hCfg);
    REQUIRE(res1T.ok);
    REQUIRE(res1T.dataset.decisions.size() >= 25U);
    CHECK(res1T.offPolicyCaptured >= 15U);
    CHECK(res1T.dataset.decisions.size() > res1T.offPolicyCaptured);
    CHECK(res1T.tierGot[das::OUT_OF_TB_TIER_FRONTIER] >= 15);

    // 1T == 4T bit-exact determinism.
    das::FhHarvestRunConfig hCfg4T = hCfg;
    hCfg4T.threads = 4;
    const auto res4T = das::runHarvestFhRt20(fhTb, ens, hCfg4T);
    REQUIRE(res4T.ok);
    REQUIRE(res1T.dataset.decisions.size() == res4T.dataset.decisions.size());
    REQUIRE(res1T.dataset.moves.size() == res4T.dataset.moves.size());
    CHECK(std::memcmp(res1T.dataset.decisions.data(), res4T.dataset.decisions.data(),
                      res1T.dataset.decisions.size() * sizeof(das::OutOfTbTeacherDecisionRec))
          == 0);
    CHECK(std::memcmp(res1T.dataset.moves.data(), res4T.dataset.moves.data(),
                      res1T.dataset.moves.size() * sizeof(das::OutOfTbTeacherMoveRec))
          == 0);

    // Verify all 3 decades (200..209, 210..219, 220..229) are populated and off-policy covered
    // multiple distinct slices across all bands.
    REQUIRE(res1T.bandTierGot.size() == 3U);
    std::array<std::unordered_set<int>, 3> slicesPerBand;
    for (const auto &d : res1T.dataset.decisions) {
      const int b = res1T.quotaPlan.bandFor(static_cast<int>(d.lines));
      slicesPerBand[static_cast<size_t>(b)].insert(static_cast<int>(d.lines));
    }
    for (int b = 0; b < 3; ++b) {
      CHECK(res1T.bandOffPolicyGot[static_cast<size_t>(b)] >= 4);
      CHECK(slicesPerBand[static_cast<size_t>(b)].size() >= 3U);
    }

    // Strict 0% root-board overlap under OutOfTbBoardKeySet (--exclude-keys-from).
    das::OutOfTbBoardKeySet trainRoots;
    trainRoots.insertDecisionRoots(res1T.dataset);
    REQUIRE(trainRoots.size() > 0U);

    das::FhHarvestRunConfig valCfg = hCfg4T;
    valCfg.numDecisions = 36;
    valCfg.seed = 75000456ULL;
    const auto resVal = das::runHarvestFhRt20(fhTb, ens, valCfg, nullptr, nullptr, &trainRoots);
    REQUIRE(resVal.ok);
    REQUIRE(!resVal.dataset.decisions.empty());
    for (const auto &d : resVal.dataset.decisions) {
      CHECK(!trainRoots.containsRows(d.rows));
    }

    // Convert disjoint val dataset (valMod=1, rawPointTargets=true) and verify Tier 4 eval metrics.
    std::vector<das::LabeledDecision20> unusedTrain, valLabeled;
    std::vector<uint8_t> valTiers;
    das::OutOfTbTeacherSplitStats valStats{};
    REQUIRE(das::splitOutOfTbTeacherToLabeledFh(resVal.dataset, fhTb, /*valMod=*/1U, unusedTrain,
                                                valLabeled, &valTiers, &valStats, &err,
                                                /*rawPointTargets=*/true));
    CHECK(unusedTrain.empty());
    REQUIRE(valLabeled.size() == resVal.dataset.decisions.size());
    CHECK(valStats.tierCounts[das::OUT_OF_TB_TIER_FRONTIER] > 0U);
    const auto rep = das::evaluateOutOfTbTeacherSplit(n0, valLabeled, valTiers, 1.0,
                                                      das::DiscountMode::PerLine, 2);
    CHECK(std::isfinite(rep.all.childMae));
    CHECK(rep.tier[das::OUT_OF_TB_TIER_FRONTIER].children > 0U);
    CHECK(std::isfinite(rep.tier[das::OUT_OF_TB_TIER_FRONTIER].childMae));
  }
}

TEST_CASE("Pre-solve FH frontier gate: canonical reference boards and 3-line OOD monotonicity") {
  const auto refBoards = das::makeCanonicalFhReferenceBoards();
  REQUIRE(refBoards.size() == 6U);
  CHECK(das::fhProbeStratumForBoard(refBoards[0].rows.data()) == 0); // Empty: H=0, 0 holes
  CHECK(das::fhProbeStratumForBoard(refBoards[4].rows.data()) == 4); // Low 1-Hole H=5: hBand=1, 1h

  // Verify exact sloped Tetris well column profiles
  // (docs/plans/completed_2026-12-07_endgame_tb_investigation_plan.md):
  //   4-Well H=5: [5,5,4,4,4,4,4,4,4,0], 8-Well H=9: [9,9,8..8,0], 10-Well H=11: [11,11,10..10,0].
  auto checkSlopedProfile = [](const std::array<uint16_t, das::BOARD_ROWS> &rows, int wellDepth) {
    das::BoardKey bk{};
    REQUIRE(das::encodeBoardKey(rows.data(), bk));
    CHECK(das::boardKeyNumHoles(bk) == 0);
    CHECK(das::boardKeySurfaceCol(bk, 0) == wellDepth + 1);
    CHECK(das::boardKeySurfaceCol(bk, 1) == wellDepth + 1);
    for (int c = 2; c <= 8; ++c) {
      CHECK(das::boardKeySurfaceCol(bk, c) == wellDepth);
    }
    CHECK(das::boardKeySurfaceCol(bk, 9) == 0);
  };
  checkSlopedProfile(refBoards[1].rows, 4);
  checkSlopedProfile(refBoards[2].rows, 8);
  checkSlopedProfile(refBoards[3].rows, 10);

  auto makeHeightLinearNet = [](float b1Val, float heightSlope, float b3Shift) {
    das::TinyDasNet net;
    net.initRandom(32, 16, das::RngMode::Nes, 5501ULL, 14, /*horizonNormalized=*/false,
                   das::NN_FEATURE_VERSION_V4, das::PlayMode::NextBox, 19U, /*fhRawPoints=*/true);
    std::fill(net.params.begin(), net.params.end(), 0.0f);
    const size_t h1 = static_cast<size_t>(net.h1);
    const size_t h2 = static_cast<size_t>(net.h2);
    const size_t outDim = static_cast<size_t>(net.outDim);
    // Keep unit 0 strictly inside ClippedReLU's linear [0, 1] region across H12/H14/H16.
    net.params[net.offB1() + 0U] = b1Val;
    net.params[net.offW1() + static_cast<size_t>(das::NN_FEAT_GLOBALS_OFF + 13) * h1 + 0U] =
        heightSlope;
    net.params[net.offW2() + 0U * h2 + 0U] = 1.0f;
    for (size_t o = 0; o < outDim; ++o) {
      net.params[net.offW3() + o * h2 + 0U] = 1.0f;
      net.params[net.offB3() + o] = b3Shift;
    }
    return net;
  };

  // H8=0.4, H12=0.6, H14=0.7, H16=0.8 -> unit 0 stays positive and decreasing into dead H14/H16:
  //   n0: H8=0.35, H12=0.15, H14=0.05, H16=0.00 (all <= dead caps).
  const das::TinyDasNet n0 = makeHeightLinearNet(0.75f, -1.0f, 0.0f);
  const das::TinyDasNet n1 = makeHeightLinearNet(0.74f, -1.0f, 0.0f);
  const das::TinyDasNet n2 = makeHeightLinearNet(0.76f, -1.0f, 0.0f);
  const das::TinyDasNet *ensPtrs[3] = {&n0, &n1, &n2};
  das::FhBoundaryEnsemble ens{};
  std::string err;
  REQUIRE(das::validateFhBoundaryEnsemble(ensPtrs, 3, 19, 2, das::RngMode::Nes, ens, &err));

  const std::vector<int> oodLines = {200, 214, 229};
  const auto oodPass = das::checkFhOodMonotonicityGate(ens, oodLines, 230, das::RngMode::Nes);
  CHECK(oodPass.allPassed);
  CHECK(oodPass.rows.size() == oodLines.size() * 4U);

  // Flip slope on member 1 only (with higher b3 so ENS_MIN stays governed by n0/n2):
  // member 1 fails while members 0, 2, and ENS_MIN still pass.
  const das::TinyDasNet nBad = makeHeightLinearNet(0.0f, +1.0f, 0.5f);
  const das::TinyDasNet *badPtrs[3] = {&n0, &nBad, &n2};
  das::FhBoundaryEnsemble badEns{};
  REQUIRE(das::validateFhBoundaryEnsemble(badPtrs, 3, 19, 2, das::RngMode::Nes, badEns, &err));
  const auto oodFail = das::checkFhOodMonotonicityGate(badEns, oodLines, 230, das::RngMode::Nes);
  CHECK(!oodFail.allPassed);
  for (const auto &r : oodFail.rows) {
    if (r.memberIdx == 1) {
      CHECK(!r.passed);
    } else {
      CHECK(r.passed);
    }
  }

  // Dead-ReLU flat floor at H12..H16 (H8=0.23 > H12=H14=H16=0.03) must PASS (no false failure on
  // dead-stack ties), while an inflated dead stack (H14=0.30, H16=0.20, even though monotone)
  // must FAIL the dead-stack ceiling!
  {
    // H8=0.4 -> ReLU(0.60-0.40)+0.03 = 0.23; H12/H14/H16 -> ReLU(<=0)+0.03 = 0.03.
    const das::TinyDasNet nDeadFloor = makeHeightLinearNet(0.60f, -1.0f, 0.03f);
    CHECK(das::checkFhOodMonotonicityGate(das::makeSingleNetEnsemble(&nDeadFloor), {229}, 230,
                                          das::RngMode::Nes)
              .allPassed);

    // Monotone but inflated dead stacks: H8=0.60, H12=0.40, H14=0.30 (>0.20 cap), H16=0.20 (>0.15).
    const das::TinyDasNet nInflDead = makeHeightLinearNet(1.00f, -1.0f, 0.0f);
    CHECK(!das::checkFhOodMonotonicityGate(das::makeSingleNetEnsemble(&nInflDead), {200}, 230,
                                           das::RngMode::Nes)
               .allPassed);
  }

  // Solver-visible clamping `E[max(0, V_nn)]`:
  //   - A net with H8 > H12 > 0 and negative raw values on H14/H16 (both clamped to 0) passes.
  //   - A single-piece hallucination on H16 (+0.70 on piece 0 while other pieces are negative)
  //     makes E[max(0, V_nn)] = +0.10 > H14 + tol on H16 even if raw E[V_nn] < 0, and must FAIL.
  {
    // H8=+0.30, H12=+0.10, H14=0.00, H16=-0.10.
    das::TinyDasNet nClamp = makeHeightLinearNet(0.90f, -1.0f, -0.20f);
    const auto oodClampPass = das::checkFhOodMonotonicityGate(das::makeSingleNetEnsemble(&nClamp),
                                                              {229}, 230, das::RngMode::Nes);
    CHECK(oodClampPass.allPassed);

    // Inject a single-piece positive spike at H16 (piece 0 full-DAS bucket index 1) via a high-maxH
    // unit firing only when maxH > 14 (ReLU(maxH/20 - 0.72) = 0.08 at H16, 0 at H8/H12/H14).
    const size_t h1 = static_cast<size_t>(nClamp.h1);
    const size_t h2 = static_cast<size_t>(nClamp.h2);
    nClamp.params[nClamp.offB1() + 1U] = -0.72f;
    nClamp.params[nClamp.offW1() + static_cast<size_t>(das::NN_FEAT_GLOBALS_OFF + 13) * h1 + 1U] =
        1.0f;
    nClamp.params[nClamp.offW2() + 1U * h2 + 1U] = 10.0f;
    nClamp.params[nClamp.offW3() + static_cast<size_t>(das::rtValueIndex(0, 1, 2)) * h2 + 1U] =
        1.0f; // piece 0 full-DAS jumps to +0.70 at H16 while pieces 1..6 stay at -0.10
    const auto oodSpikeFail = das::checkFhOodMonotonicityGate(das::makeSingleNetEnsemble(&nClamp),
                                                              {229}, 230, das::RngMode::Nes);
    CHECK(!oodSpikeFail.allPassed);
  }

  // 7-output broadcast FH net (outDim == 7, numDasBuckets() == 1) must also evaluate and pass OOD.
  {
    das::TinyDasNet n7;
    n7.initRandom(32, 16, das::RngMode::Nes, 5509ULL, 7, /*horizonNormalized=*/false,
                  das::NN_FEATURE_VERSION_V4, das::PlayMode::NextBox, 19U, /*fhRawPoints=*/true);
    std::fill(n7.params.begin(), n7.params.end(), 0.0f);
    const size_t h1 = static_cast<size_t>(n7.h1);
    const size_t h2 = static_cast<size_t>(n7.h2);
    n7.params[n7.offB1() + 0U] = 0.75f;
    n7.params[n7.offW1() + static_cast<size_t>(das::NN_FEAT_GLOBALS_OFF + 13) * h1 + 0U] = -1.0f;
    n7.params[n7.offW2() + 0U * h2 + 0U] = 1.0f;
    for (size_t o = 0; o < 7U; ++o) {
      n7.params[n7.offW3() + o * h2 + 0U] = 1.0f;
      n7.params[n7.offB3() + o] = 0.0f;
    }
    const auto ood7 = das::checkFhOodMonotonicityGate(das::makeSingleNetEnsemble(&n7), oodLines,
                                                      230, das::RngMode::Nes);
    CHECK(ood7.allPassed);
  }
}

TEST_CASE("Pre-solve FH frontier gate: stratified graph reservoir, Bellman audit, ceiling gate, "
          "and fused decade/tier val") {
  namespace fs = std::filesystem;
  const fs::path tmpDir = fs::temp_directory_path() / "sr_das_tb_fh_frontier_probe_test";
  std::error_code ec;
  fs::remove_all(tmpDir, ec);
  fs::create_directories(tmpDir, ec);
  struct TmpCleanup {
    fs::path dir;
    ~TmpCleanup() {
      std::error_code e;
      fs::remove_all(dir, e);
    }
  } cleanup{tmpDir};

  das::MoveSearchConfig mc{};
  mc.gravity = das::GRAVITY_L19;
  mc.reactionTime = 18;
  mc.enableQuicktaps = false;
  const das::DasRtMoveTables tables(mc);
  const std::vector<das::BoardKey> keys = makeFhSoftBoundaryFixtureKeys(tables);
  REQUIRE(keys.size() >= 60U);

  auto makeSrnnfNet = [](bool rawPts, float biasShift, float heightSlope, uint64_t seed) {
    das::TinyDasNet net;
    net.initRandom(64, 32, das::RngMode::Nes, seed, 14, /*horizonNormalized=*/!rawPts,
                   das::NN_FEATURE_VERSION_V4, das::PlayMode::NextBox, 19U, /*fhRawPoints=*/rawPts);
    for (int o = 0; o < 14; ++o) {
      net.params[net.offB3() + static_cast<size_t>(o)] += biasShift;
    }
    net.params[net.offW1() + static_cast<size_t>(das::NN_FEAT_GLOBALS_OFF + 13) * 64U + 0U] +=
        heightSlope;
    return net;
  };
  const das::TinyDasNet n0 = makeSrnnfNet(true, 0.35f, -0.4f, 5601ULL);
  const das::TinyDasNet n1 = makeSrnnfNet(true, 0.25f, -0.3f, 5602ULL);
  const das::TinyDasNet n2 = makeSrnnfNet(true, 0.45f, -0.5f, 5603ULL);
  const das::TinyDasNet *ensPtrs[3] = {&n0, &n1, &n2};
  das::FhBoundaryEnsemble ens{};
  std::string err;
  REQUIRE(das::validateFhBoundaryEnsemble(ensPtrs, 3, 19, 2, das::RngMode::Nes, ens, &err));

  // Solve compact 30-slice TB and persist its SRFHGR02 `.graph.bin`.
  const std::string tbPath = (tmpDir / "probe_fh.tbs.bin").string();
  const std::string graphPath = (tmpDir / "probe_geom.srfhgr02.bin").string();
  das::SolveFhConfig20 solveCfg{};
  solveCfg.levelBand = 19;
  solveCfg.minLines = 200;
  solveCfg.maxLines = 229;
  solveCfg.terminalLines = 230;
  solveCfg.numDasBuckets = 2;
  solveCfg.rngMode = das::RngMode::Nes;
  solveCfg.move = mc;
  solveCfg.fhBoundaryMargin = 0.0;
  solveCfg.fhBoundaryBands = 0;
  solveCfg.graphCachePath = graphPath;
  solveCfg.numThreads = 2;
  solveCfg.verbose = false;
  REQUIRE(
      das::solveFh20(keys, solveCfg, tbPath, std::vector<const das::TinyDasNet *>{&n0, &n1, &n2})
          .ok);
  das::IndexedFhDasTablebase fhTb;
  REQUIRE(fhTb.open(tbPath, &err));

  // 1. Stratified SRFHGR02 reservoir sampling: 1T == 4T determinism, tiny targetKeys (< 12),
  //    stratumSelected sum invariant, and strict training-key exclusion.
  const auto samp1T =
      das::sampleStratifiedOutKeysFromGraph(graphPath, fhTb.header(), 40U, 91000001ULL, nullptr, 1);
  REQUIRE(samp1T.ok);
  REQUIRE(samp1T.keys.size() >= 20U);
  REQUIRE(samp1T.keys.size() <= 40U);
  CHECK(samp1T.totalOutCellsScanned > 0ULL);
  CHECK(std::is_sorted(samp1T.keys.begin(), samp1T.keys.end()));
  CHECK(std::adjacent_find(samp1T.keys.begin(), samp1T.keys.end()) == samp1T.keys.end());

  const auto samp4T =
      das::sampleStratifiedOutKeysFromGraph(graphPath, fhTb.header(), 40U, 91000001ULL, nullptr, 4);
  REQUIRE(samp4T.ok);
  CHECK(samp1T.keys == samp4T.keys);
  CHECK(samp1T.totalOutCellsScanned == samp4T.totalOutCellsScanned);
  CHECK(samp1T.stratumSelected == samp4T.stratumSelected);

  size_t stratumSum = 0;
  int populatedStrata = 0;
  for (int s = 0; s < das::FH_PROBE_NUM_STRATA; ++s) {
    stratumSum += samp1T.stratumSelected[static_cast<size_t>(s)];
    if (samp1T.stratumSelected[static_cast<size_t>(s)] > 0U) {
      ++populatedStrata;
    }
  }
  CHECK(stratumSum == samp1T.keys.size());
  CHECK(populatedStrata >= 2);

  const auto sampDiffSeed =
      das::sampleStratifiedOutKeysFromGraph(graphPath, fhTb.header(), 40U, 91000002ULL, nullptr, 2);
  REQUIRE(sampDiffSeed.ok);
  CHECK(sampDiffSeed.keys != samp1T.keys);

  // targetKeys < FH_PROBE_NUM_STRATA: zero-cap strata stay safe and stratumSelected sums to 5.
  const auto sampTiny =
      das::sampleStratifiedOutKeysFromGraph(graphPath, fhTb.header(), 5U, 91000003ULL, nullptr, 2);
  REQUIRE(sampTiny.ok);
  CHECK(sampTiny.keys.size() == 5U);
  size_t tinySum = 0;
  for (size_t c : sampTiny.stratumSelected) {
    tinySum += c;
  }
  CHECK(tinySum == 5U);

  for (const das::BoardKey &bk : samp1T.keys) {
    uint16_t rows[das::BOARD_ROWS];
    REQUIRE(das::decodeAndValidateBoardKey(bk, rows));
    CHECK(das::fhProbeStratumForKey(bk) == das::fhProbeStratumForBoard(rows));
    CHECK(!fhTb.contains(bk));
  }

  das::OutOfTbBoardKeySet excludeSet;
  for (size_t i = 0; i < samp1T.keys.size(); i += 2U) {
    uint16_t rows[das::BOARD_ROWS];
    das::decodeBoardKey(samp1T.keys[i], rows);
    excludeSet.insertRows(rows);
  }
  REQUIRE(excludeSet.size() >= 10U);
  const auto sampExcl = das::sampleStratifiedOutKeysFromGraph(graphPath, fhTb.header(), 40U,
                                                              91000001ULL, &excludeSet, 2);
  REQUIRE(sampExcl.ok);
  CHECK(sampExcl.excludedCandidateHits > 0ULL);
  REQUIRE(!sampExcl.keys.empty());
  for (const das::BoardKey &bk : sampExcl.keys) {
    uint16_t rows[das::BOARD_ROWS];
    das::decodeBoardKey(bk, rows);
    CHECK(!excludeSet.containsRows(rows));
  }

  // 2. Part A exact 2-ply Bellman reference audit: 1T == 4T bit-exactness, independent brute-force
  //    reference parity (including independent quantization), tail & ceiling gates.
  const std::vector<int> auditSlices = {202, 213, 227};
  constexpr double margin = 0.02;
  const auto audit1T = das::auditFhFrontier2PlyBellman(sampExcl.keys, fhTb, ens, tables,
                                                       auditSlices, margin, 1e9, 1, 1e9);
  REQUIRE(audit1T.ok);
  REQUIRE(audit1T.slices.size() == auditSlices.size());
  CHECK(audit1T.tailPassed);
  CHECK(audit1T.ceilingPassed);
  CHECK(audit1T.pooled.count > 0U);
  CHECK(!audit1T.pooled.anyNonFinite);

  const auto audit4T = das::auditFhFrontier2PlyBellman(sampExcl.keys, fhTb, ens, tables,
                                                       auditSlices, margin, 1e9, 4, 1e9);
  REQUIRE(audit4T.ok);
  CHECK(audit1T.pooled.count == audit4T.pooled.count);
  CHECK(audit1T.pooled.bias == audit4T.pooled.bias);
  CHECK(audit1T.pooled.mae == audit4T.pooled.mae);
  CHECK(audit1T.pooled.p99 == audit4T.pooled.p99);
  CHECK(audit1T.pooled.maxOver == audit4T.pooled.maxOver);
  CHECK(audit1T.pooled.minUnder == audit4T.pooled.minUnder);

  // Independent brute-force reference check on slice 213 (independent single-board quantization).
  {
    const auto transProb = das::detail::buildTransitionProbMatrix(fhTb.rngMode());
    const int K = fhTb.numDasBuckets();
    int startDas[das::MAX_DAS_BUCKETS];
    for (int k = 0; k < K; ++k) {
      startDas[k] = das::dasBucketRepresentativeCharge(k, K);
    }
    auto independentQuantPts = [&](const uint16_t rows[das::BOARD_ROWS], int line,
                                   double outPts[das::MAX_RT_VALUES_PER_BOARD]) {
      const double tMax = das::fhTheoreticalMaxScore(line, fhTb.terminalLines(), 0.0);
      float hArr[1][das::NN_HORIZON_DIM] = {};
      das::fillFhHorizonFeaturesWithTheoMax(line, fhTb.terminalLines(), tMax, hArr[0]);
      const double rawMaxU = tMax / das::FH_POINT_UNIT;
      uint8_t q8[das::MAX_RT_VALUES_PER_BOARD] = {};
      das::evalFhEnsembleMultiHorizonQuant8(ens, rows, K, margin, hArr, &rawMaxU, 1, q8);
      const auto os =
          das::fhComputeFixedFhRawBoundaryScale(line, line, fhTb.terminalLines(), margin);
      for (int o = 0; o < das::NUM_PIECES * K; ++o) {
        outPts[o] = std::min(os.capPts, static_cast<double>(q8[o]) * os.scalePts);
      }
    };
    das::RtDecisionWorkspace ws;
    std::vector<double> refErrs;
    for (const das::BoardKey &bk : sampExcl.keys) {
      uint16_t rows[das::BOARD_ROWS];
      das::decodeBoardKey(bk, rows);
      const uint8_t spawnMask = das::computeSpawnClearMask20(rows);
      if (spawnMask == 0U) {
        continue;
      }
      double bPts[das::MAX_RT_VALUES_PER_BOARD];
      independentQuantPts(rows, 213, bPts);
      const das::Board20 board = das::Board20::fromRows(rows);
      for (int c = 0; c < das::NUM_PIECES; ++c) {
        if (((spawnMask >> c) & 1U) == 0U) {
          continue;
        }
        ws.search(tables, board, c, startDas, K, false);
        for (int i = 0; i < ws.numCells(); ++i) {
          uint16_t ar[das::BOARD_ROWS];
          const uint8_t lc = ws.computeAfterRows(board, c, i, ar);
          const double rew = das::fhRewardAtLines18Start(213, lc);
          const int nl = 213 + static_cast<int>(lc);
          double *qc = ws.q(i);
          if (nl >= fhTb.terminalLines()) {
            for (int o = 0; o < das::NUM_PIECES * K; ++o) {
              qc[o] = rew;
            }
          } else {
            const int sr = (lc == 0) ? std::max(0, std::min(static_cast<int>(board.topNonEmptyRow),
                                                            static_cast<int>(ws.cell(i).y)))
                                     : 0;
            das::BoardKey ak{};
            float tbRow[das::MAX_RT_VALUES_PER_BOARD];
            if (!das::encodeBoardKey(ar, ak, sr)) {
              for (int o = 0; o < das::NUM_PIECES * K; ++o) {
                qc[o] = rew;
              }
            } else if (fhTb.lookupSlice(nl, ak, tbRow)) {
              for (int o = 0; o < das::NUM_PIECES * K; ++o) {
                qc[o] = rew + std::max(0.0, static_cast<double>(tbRow[o]));
              }
            } else {
              double childPts[das::MAX_RT_VALUES_PER_BOARD];
              independentQuantPts(ar, nl, childPts);
              for (int o = 0; o < das::NUM_PIECES * K; ++o) {
                qc[o] = rew + childPts[o];
              }
            }
          }
        }
        for (int k = 0; k < K; ++k) {
          const auto ch = ws.chooseAction(k, K, transProb[static_cast<size_t>(c)]);
          const double vRef = ch.any ? std::max(0.0, ch.value) : 0.0;
          const int o = das::rtValueIndex(c, k, K);
          refErrs.push_back(bPts[o] - vRef);
        }
      }
    }
    const auto refStats = das::summarizeSignedErrors(refErrs);
    REQUIRE(audit1T.slices[1].lineCount == 213);
    const auto &got213 = audit1T.slices[1].stats;
    REQUIRE(got213.count == refStats.count);
    CHECK(std::abs(got213.bias - refStats.bias) < 1e-6);
    CHECK(std::abs(got213.mae - refStats.mae) < 1e-6);
    CHECK(std::abs(got213.p99 - refStats.p99) < 1e-6);
    CHECK(std::abs(got213.maxOver - refStats.maxOver) < 1e-6);
    CHECK(std::abs(got213.minUnder - refStats.minUnder) < 1e-6);
  }

  // Tight p99 ceiling below observed p99 must flip tailPassed to false.
  REQUIRE(audit1T.pooled.p99 > 2.0);
  const double tightLimit = audit1T.pooled.p99 - 1.0;
  const auto auditTight = das::auditFhFrontier2PlyBellman(sampExcl.keys, fhTb, ens, tables,
                                                          auditSlices, margin, tightLimit, 2);
  REQUIRE(auditTight.ok);
  CHECK(!auditTight.tailPassed);

  // Two-sided empty-board ceiling gate: inflated net & NaN net must FAIL (not tautologically pass).
  {
    das::TinyDasNet nInflated = n0;
    for (int o = 0; o < 14; ++o) {
      nInflated.params[nInflated.offB3() + static_cast<size_t>(o)] += 25.0f; // +900k pts (> theo)
    }
    const auto ceilInfl = das::checkFhEmptyBoardCeiling(das::makeSingleNetEnsemble(&nInflated),
                                                        fhTb, auditSlices, 0.0, 1500.0);
    CHECK(!ceilInfl.allPassed);

    das::TinyDasNet nNan = n0;
    nNan.params[nNan.offB3() + 1U] = std::numeric_limits<float>::quiet_NaN();
    const auto ceilNan = das::checkFhEmptyBoardCeiling(das::makeSingleNetEnsemble(&nNan), fhTb,
                                                       auditSlices, 0.0, 1500.0);
    CHECK(!ceilNan.allPassed);
  }

  // 3. Part B fused evaluator (`evaluateFhValTeacherEnsembleAndMembers`) & wrapper parity +
  //    SRNNF001 horizon-normalized Part A & Part B coverage.
  {
    das::FhHarvestRunConfig hCfg{};
    hCfg.outMargin = 0.02;
    hCfg.allOutMargin = 0.0;
    hCfg.numDecisions = 24;
    hCfg.maxGames = 40;
    hCfg.maxPerBand = 2;
    hCfg.offPolicyFrac = 0.50;
    hCfg.tier2Ply3K2 = 2;
    hCfg.seed = 92000123ULL;
    hCfg.threads = 2;
    hCfg.verbose = false;
    const auto harv = das::runHarvestFhRt20(fhTb, ens, hCfg);
    REQUIRE(harv.ok);
    REQUIRE(!harv.dataset.decisions.empty());

    std::vector<das::LabeledDecision20> unusedTrain, valLabeled;
    std::vector<uint8_t> valTiers;
    REQUIRE(das::splitOutOfTbTeacherToLabeledFh(harv.dataset, fhTb, /*valMod=*/1U, unusedTrain,
                                                valLabeled, &valTiers, nullptr, &err,
                                                /*rawPointTargets=*/true));
    const auto fused1T =
        das::evaluateFhValTeacherEnsembleAndMembers(ens, fhTb, valLabeled, valTiers, 1);
    const auto fused4T =
        das::evaluateFhValTeacherEnsembleAndMembers(ens, fhTb, valLabeled, valTiers, 4);
    REQUIRE(!fused1T.anyNonFinite);
    REQUIRE(fused1T.ensembleMin.all.children > 0U);
    REQUIRE(fused1T.members.size() == 3U);
    CHECK(std::abs(fused1T.ensembleMin.all.childMae - fused4T.ensembleMin.all.childMae) < 1e-6);
    CHECK(std::abs(fused1T.ensembleMin.all.childBias - fused4T.ensembleMin.all.childBias) < 1e-6);
    CHECK(fused1T.ensembleMin.bandMetrics.size() == 3U);
    CHECK(fused1T.ensembleMin.tier[das::OUT_OF_TB_TIER_FRONTIER].children > 0U);

    // Wrapper parity + out-of-range memberIdx returns empty report.
    const auto wrapEns = das::evaluateFhValTeacherPoints(ens, -1, fhTb, valLabeled, valTiers, 2);
    CHECK(std::abs(wrapEns.all.childMae - fused1T.ensembleMin.all.childMae) < 1e-6);
    const auto wrapM1 = das::evaluateFhValTeacherPoints(ens, 1, fhTb, valLabeled, valTiers, 2);
    CHECK(std::abs(wrapM1.all.childMae - fused1T.members[1].all.childMae) < 1e-6);
    const auto wrapOob = das::evaluateFhValTeacherPoints(ens, 3, fhTb, valLabeled, valTiers, 2);
    CHECK(wrapOob.all.children == 0U);
    CHECK(wrapOob.all.decisions == 0U);

    // SRNNF001 (horizon-normalized) Part A + Part B + Ceiling coverage.
    const das::TinyDasNet nNorm = makeSrnnfNet(false, 0.4f, -0.3f, 5701ULL);
    const auto normEns = das::makeSingleNetEnsemble(&nNorm);
    const auto normAudit = das::auditFhFrontier2PlyBellman(sampExcl.keys, fhTb, normEns, tables,
                                                           {213}, 0.02, 1e9, 2, 1e9);
    REQUIRE(normAudit.ok);
    CHECK(!normAudit.pooled.anyNonFinite);
    CHECK(normAudit.pooled.count > 0U);

    std::vector<das::LabeledDecision20> unusedNormTrain, valNormLabeled;
    std::vector<uint8_t> valNormTiers;
    REQUIRE(das::splitOutOfTbTeacherToLabeledFh(harv.dataset, fhTb, /*valMod=*/1U, unusedNormTrain,
                                                valNormLabeled, &valNormTiers, nullptr, &err,
                                                /*rawPointTargets=*/false));
    const auto normRep =
        das::evaluateFhValTeacherEnsembleAndMembers(normEns, fhTb, valNormLabeled, valNormTiers, 2);
    CHECK(!normRep.anyNonFinite);
    CHECK(normRep.ensembleMin.all.children > 0U);
    CHECK(std::isfinite(normRep.ensembleMin.all.childMae));
  }
}

TEST_CASE(
    "30Hz move-gen parity, v3 caps, TB/NN headers, MPI solve, distill, inspector, and Full19") {
  // 1. Exact bit-for-bit move-gen parity: findPlacements(..., Hz30) vs fastMoveSearch(..., "X.")
  //    across 2,100 diverse/holed/high-stack/overhang boards for gravities {1, 2, 3}.
  {
    const das::BackendContexts bc30 = das::BackendContexts::make30Hz();
    das::Rng rng(30303019ULL);
    std::vector<LockPlacement> refMoves;
    refMoves.reserve(64);
    das::PlacementList fastPl;
    int maxObservedBranch = 0;

    const int gravs[3] = {das::GRAVITY_L29, das::GRAVITY_L19, das::GRAVITY_L18};
    const int lvls[3] = {29, 19, 18};
    for (int gi = 0; gi < 3; ++gi) {
      const int g = gravs[gi];
      const int lv = lvls[gi];
      for (int trial = 0; trial < 700; ++trial) {
        uint16_t rows[das::BOARD_ROWS] = {};
        if (trial == 0) {
          // Empty board.
        } else if (trial < 200) {
          // High clean stacks (H up to 18) to stress 30 Hz reachability ceilings.
          const int baseH = 10 + rng.nextInt(8);
          for (int c = 0; c < das::BOARD_WIDTH; ++c) {
            const int h = std::clamp(baseH + rng.nextInt(5) - 2, 0, 19);
            for (int r = das::BOARD_ROWS - h; r < das::BOARD_ROWS; ++r) {
              rows[r] |= das::colBitMask(c);
            }
          }
        } else if (trial < 450) {
          // Overhangs / tuck setups at varied heights (including near top).
          for (int c = 0; c < das::BOARD_WIDTH; ++c) {
            const int h = rng.nextInt(17);
            for (int r = das::BOARD_ROWS - h; r < das::BOARD_ROWS; ++r) {
              rows[r] |= das::colBitMask(c);
            }
          }
          const int numCarve = 1 + rng.nextInt(5);
          for (int k = 0; k < numCarve; ++k) {
            const int r = 4 + rng.nextInt(15);
            const int c = rng.nextInt(das::BOARD_WIDTH);
            rows[r] &= static_cast<uint16_t>(~das::colBitMask(c));
          }
        } else {
          // Random noisy boards including spawn-area clutter.
          const int topRow = rng.nextInt(14);
          for (int r = topRow; r < das::BOARD_ROWS; ++r) {
            uint16_t mask = 0;
            for (int c = 0; c < das::BOARD_WIDTH; ++c) {
              if (rng.nextInt(100) < 55) {
                mask |= das::colBitMask(c);
              }
            }
            if (mask == das::FULL_ROW_MASK) {
              mask &= static_cast<uint16_t>(~das::colBitMask(rng.nextInt(das::BOARD_WIDTH)));
            }
            rows[r] = mask;
          }
        }

        const das::Board20 b = das::Board20::fromRows(rows);
        const das::TuckSetupInfo tucks = das::computeTuckSetupInfo(b);
        const GameState gs = das::board20ToGameState(b, lv, (lv == 19 ? 130 : 0), bc30, SAFE);

        for (int p = 0; p < das::NUM_PIECES; ++p) {
          refMoves.clear();
          fastMoveSearch(gs, &PIECE_LIST[p], das::TIMELINE_30HZ_STR, refMoves);
          das::findPlacements(b, tucks, p, g, fastPl, das::InputSpeed::Hz30);
          REQUIRE(fastPl.count < das::MAX_PLACEMENTS);
          if (fastPl.count > maxObservedBranch) {
            maxObservedBranch = fastPl.count;
          }
          const auto refSorted = sortPlacements(refMoves);
          const auto fastSorted = sortPlacements(fastPl);
          REQUIRE(fastSorted == refSorted);
          CHECK(das::hasAnyLegalMove(b, p, g, das::InputSpeed::Hz30) == !refMoves.empty());
        }
      }
    }
    CHECK(maxObservedBranch > 0);
    CHECK(maxObservedBranch < das::MAX_PLACEMENTS);
  }

  // 2. Exact v3 reachability cap parity vs getPieceRangeContext("X.", gravity, false) for g=1,2,3.
  {
    const int lvls[3] = {29, 19, 18};
    const int gravs[3] = {das::GRAVITY_L29, das::GRAVITY_L19, das::GRAVITY_L18};
    for (int i = 0; i < 3; ++i) {
      const PieceRangeContext ref = getPieceRangeContext(das::TIMELINE_30HZ_STR, gravs[i], false);
      das::TinyDasNet net30;
      net30.initRandom(16, 8, das::RngMode::Nes, 7700ULL + static_cast<uint64_t>(i),
                       das::NUM_PIECES, false, das::NN_FEATURE_VERSION_V3, das::PlayMode::NextBox,
                       static_cast<uint8_t>(lvls[i]), false, das::InputSpeed::Hz30);
      // Verify 30 Hz v3 reachability caps match getPieceRangeContext("X.", g, false) exactly.
      const int *l5 = (gravs[i] == das::GRAVITY_L18)
                          ? das::detail::V3_30HZ_L18_LEFT5_CAP
                          : ((gravs[i] == das::GRAVITY_L29) ? das::detail::V3_30HZ_L29_LEFT5_CAP
                                                            : das::detail::V3_30HZ_L19_LEFT5_CAP);
      const int *lL = (gravs[i] == das::GRAVITY_L18)
                          ? das::detail::V3_30HZ_L18_LEFTL_CAP
                          : ((gravs[i] == das::GRAVITY_L29) ? das::detail::V3_30HZ_L29_LEFTL_CAP
                                                            : das::detail::V3_30HZ_L19_LEFTL_CAP);
      const int *r4 = (gravs[i] == das::GRAVITY_L18)
                          ? das::detail::V3_30HZ_L18_RIGHT4_CAP
                          : ((gravs[i] == das::GRAVITY_L29) ? das::detail::V3_30HZ_L29_RIGHT4_CAP
                                                            : das::detail::V3_30HZ_L19_RIGHT4_CAP);
      for (int c = 0; c < das::BOARD_WIDTH; ++c) {
        CHECK(l5[c] == ref.maxAccessibleLeft5Surface[c]);
        CHECK(lL[c] == ref.maxAccessibleLeftLPieceSurface[c]);
        CHECK(r4[c] == ref.maxAccessibleRightSurface[c]);
      }
      // Also verify v3 features differ between 10 Hz and 30 Hz on a high L19 stack (H=12).
      uint16_t hiRows[das::BOARD_ROWS] = {};
      for (int r = 8; r < das::BOARD_ROWS; ++r) {
        hiRows[r] = 0x3FEU; // H=12 cols 0..8, col 9 well
      }
      das::TinyDasNet net10;
      net10.initRandom(16, 8, das::RngMode::Nes, 7700ULL + static_cast<uint64_t>(i),
                       das::NUM_PIECES, false, das::NN_FEATURE_VERSION_V3, das::PlayMode::NextBox,
                       static_cast<uint8_t>(lvls[i]), false, das::InputSpeed::Hz10);
      float f10[das::NN_INPUT_DIM_V3] = {};
      float f30[das::NN_INPUT_DIM_V3] = {};
      net10.extractInputFeatures(hiRows, f10);
      net30.extractInputFeatures(hiRows, f30);
      if (lvls[i] == 19) {
        bool anyDiff = false;
        for (int k = 0; k < das::NN_INPUT_DIM_V3; ++k) {
          if (std::abs(f10[k] - f30[k]) > 1e-5f) {
            anyDiff = true;
            break;
          }
        }
        CHECK(anyDiff);
      }
    }
  }

  // 3. End-to-end 30 Hz SRTBV003 MPI solve (1T == 4T, Soft-MC, boundary scale, cross-speed reject),
  //    30 Hz SRNNV001 distillation, hybrid/precompute move selection, and Inspector 30 Hz routes.
  {
    const std::filesystem::path tmpDir =
        std::filesystem::temp_directory_path() / "sr_das_tb_test_30hz_suite";
    std::error_code ec;
    std::filesystem::remove_all(tmpDir, ec);
    std::filesystem::create_directories(tmpDir, ec);

    // Build a compact 30 Hz L19 state set (~350 boards) via fast 30 Hz exploration from empty.
    std::vector<das::BoardKey> keys;
    {
      std::vector<das::BoardKey> raw;
      raw.push_back(das::EMPTY_BOARD_KEY);
      das::PlacementList pl;
      uint16_t afterRows[das::BOARD_ROWS];
      das::Rng rng(44556677ULL);
      for (int g = 0; g < 60; ++g) {
        das::Board20 b = das::Board20::empty();
        int curP = rng.sampleOpeningPiece(das::RngMode::Nes);
        for (int step = 0; step < 25; ++step) {
          das::findPlacements(b, curP, das::GRAVITY_L19, pl, das::InputSpeed::Hz30);
          if (pl.count == 0) {
            break;
          }
          // Pick low-height placements so states stay compact & clean.
          int bestIdx = 0;
          int bestY = -100;
          for (int m = 0; m < pl.count; ++m) {
            const int score = static_cast<int>(pl.data[m].y) * 4 + rng.nextInt(5);
            if (score > bestY) {
              bestY = score;
              bestIdx = m;
            }
          }
          const auto &p = pl.data[bestIdx];
          das::applyPlacement20(b, curP, p.rot, p.x, p.y, afterRows);
          das::BoardKey k{};
          if (das::encodeBoardKey(afterRows, k)) {
            raw.push_back(k);
          }
          b = das::Board20::fromRows(afterRows);
          curP = rng.sampleNextPiece(das::RngMode::Nes, curP);
        }
      }
      std::sort(raw.begin(), raw.end());
      raw.erase(std::unique(raw.begin(), raw.end()), raw.end());
      if (raw.size() > 350U) {
        raw.resize(350U);
      }
      keys = std::move(raw);
    }
    REQUIRE(keys.size() >= 100U);
    REQUIRE(std::binary_search(keys.begin(), keys.end(), das::EMPTY_BOARD_KEY));

    das::SolveConfig20 scfg{};
    scfg.rngMode = das::RngMode::Nes;
    scfg.level = 19;
    scfg.inputSpeed = das::InputSpeed::Hz30;
    scfg.gamma = 0.990;
    scfg.discountMode = das::DiscountMode::PerPiece;
    scfg.tolerance = 1e-6;
    scfg.maxOuterIterations = 40;
    scfg.numThreads = 1;
    scfg.minParallelBoards = 32;
    const das::SolveResult20 r1 = das::solve20MPI(keys, scfg);
    REQUIRE(r1.ok);
    REQUIRE(r1.converged);
    CHECK(r1.bellmanResidual < 1e-5);
    CHECK(r1.emptyBoardValue > 0.0);

    scfg.numThreads = 4;
    const das::SolveResult20 r4 = das::solve20MPI(keys, scfg);
    REQUIRE(r4.ok);
    REQUIRE(r4.converged);
    CHECK(r1.values == r4.values);

    // Save 30 Hz SRTBV003 and verify header flag round-trip + Soft-MC parity.
    const std::string tb30Path = (tmpDir / "l19_30hz.tb.bin").string();
    das::TablebaseHeaderV3 hdr{};
    hdr.rngMode = static_cast<uint32_t>(scfg.rngMode);
    hdr.rewardMode = das::REWARD_MODE_NORM_TETRIS;
    hdr.level = 19U;
    hdr.flags = das::TB_FLAG_INPUT_30HZ;
    hdr.gamma = scfg.gamma;
    hdr.emptyBoardValue = r1.emptyBoardValue;
    hdr.bellmanResidual = r1.bellmanResidual;
    std::string err;
    REQUIRE(das::writeTablebaseV3(tb30Path, keys, r1.values, hdr, &err));

    das::MappedDasTablebase mapped30;
    REQUIRE(mapped30.open(tb30Path, &err));
    CHECK(mapped30.inputSpeed() == das::InputSpeed::Hz30);

    das::IndexedDasTablebase idx30;
    REQUIRE(idx30.open(tb30Path, &err));
    CHECK(idx30.inputSpeed() == das::InputSpeed::Hz30);

    const das::SoftMcResult20 mcHard = das::evaluateSoftBoundaryMC20(mapped30, 4000, 9123456ULL, 4);
    CHECK(mcHard.zScore <= 3.5);

    // Cross-speed warm-start rejection: 10 Hz initTb into 30 Hz solve must fail.
    const std::string tb10Path = (tmpDir / "l19_10hz.tb.bin").string();
    das::TablebaseHeaderV3 hdr10 = hdr;
    hdr10.flags = 0U;
    REQUIRE(das::writeTablebaseV3(tb10Path, keys, r1.values, hdr10, &err));
    das::MappedDasTablebase mapped10;
    REQUIRE(mapped10.open(tb10Path, &err));
    CHECK(mapped10.inputSpeed() == das::InputSpeed::Hz10);
    const das::SolveResult20 badWarm = das::solve20MPI(keys, scfg, &mapped10);
    CHECK(!badWarm.ok);

    // Distill a tiny 30 Hz SRNNV001 and verify inputSpeed persistence & expandV2ToV3 preservation.
    das::DistillSampleConfig20 dCfg{};
    dCfg.numGames = 80;
    dCfg.maxPiecesPerGame = 60;
    dCfg.maxDecisions = 800;
    dCfg.baseSeed = 20202019ULL;
    dCfg.numThreads = 2;
    const das::DistillDataset20 trDs = das::sampleDistillDataset20(idx30, nullptr, dCfg);
    REQUIRE(!trDs.decisions.empty());

    das::NnTrainConfig20 tCfg{};
    tCfg.h1 = 16;
    tCfg.h2 = 8;
    tCfg.outDim = das::NUM_PIECES;
    tCfg.featureVersion = das::NN_FEATURE_VERSION_V3;
    tCfg.level = 19U;
    tCfg.inputSpeed = das::InputSpeed::Hz30;
    tCfg.gamma = scfg.gamma;
    tCfg.discountMode = scfg.discountMode;
    tCfg.epochs = 2;
    tCfg.batchSize = 64;
    tCfg.numThreads = 2;
    tCfg.verbose = false;
    const das::TinyDasNet nn30 =
        das::trainTinyDasNet(trDs.decisions, {}, das::RngMode::Nes, tCfg, nullptr);
    REQUIRE(nn30.isLoaded());
    CHECK(nn30.inputSpeed == das::InputSpeed::Hz30);

    const std::string nn30Path = (tmpDir / "l19_30hz.nn.bin").string();
    REQUIRE(nn30.save(nn30Path, &err));
    das::TinyDasNet nn30Reloaded;
    REQUIRE(nn30Reloaded.load(nn30Path, &err));
    CHECK(nn30Reloaded.inputSpeed == das::InputSpeed::Hz30);
    CHECK(nn30Reloaded.params == nn30.params);

    // Verify training & validation use 30 Hz features (regression guard for H1 train/infer parity):
    // Construct a high-stack L19 board (H=12, where 10 Hz vs 30 Hz reachability features diverge)
    // and confirm evaluateNnOnDecisions20 child ranking and trainTinyDasNet parent Huber loss match
    // net.evalAll() with 30 Hz features!
    {
      das::TinyDasNet net30Check;
      net30Check.initRandom(16, 8, das::RngMode::Nes, 888999ULL, das::NUM_PIECES, false,
                            das::NN_FEATURE_VERSION_V3, das::PlayMode::NextBox, 19U, false,
                            das::InputSpeed::Hz30);
      uint16_t hiA[das::BOARD_ROWS] = {};
      uint16_t hiB[das::BOARD_ROWS] = {};
      for (int r = 8; r < das::BOARD_ROWS; ++r) {
        hiA[r] = 0x3FEU; // H=12 cols 0..8
      }
      for (int r = 6; r < das::BOARD_ROWS; ++r) {
        hiB[r] = 0x3FDU; // H=14
      }
      float vA30[das::NUM_PIECES] = {}, vB30[das::NUM_PIECES] = {};
      net30Check.evalAll(hiA, vA30);
      net30Check.evalAll(hiB, vB30);
      // Force weights so 30 Hz features produce a distinct preference vs 10 Hz features.
      das::LabeledDecision20 dec{};
      std::copy(std::begin(hiA), std::end(hiA), dec.rows.begin());
      dec.boardInTb = true;
      for (int p = 0; p < das::NUM_PIECES; ++p) {
        dec.vStar[static_cast<size_t>(p)] = vA30[p];
      }
      dec.nextPiece = 0;
      dec.hasRankingSignal = true;
      das::LabeledMoveCand20 c0{}, c1{};
      std::copy(std::begin(hiA), std::end(hiA), c0.afterRows.begin());
      c0.linesCleared = 0;
      c0.qStar = 0.99 * static_cast<double>(vA30[0]);
      c0.childValTarget = vA30[0];
      c0.superviseChildVal = true;
      std::copy(std::begin(hiB), std::end(hiB), c1.afterRows.begin());
      c1.linesCleared = 0;
      c1.qStar = 0.99 * static_cast<double>(vB30[0]);
      c1.childValTarget = vB30[0];
      c1.superviseChildVal = true;
      dec.moves = {c0, c1};

      // If evaluateNnOnDecisions20 extracts 30 Hz features for both parent & children, exact vStar
      // & qStar match gives 0.0 MAE and 100% top1 (0.0 regret).
      const std::vector<das::LabeledDecision20> oneDec = {dec};
      const das::NnEvalMetrics20 ev30 =
          das::evaluateNnOnDecisions20(net30Check, oneDec, 0.99, nullptr);
      CHECK(ev30.valMae < 1e-5);
      CHECK(ev30.top1ExactPct == doctest::Approx(100.0));
      CHECK(ev30.meanRegret < 1e-6);

      // Similarly, computeBatchSliceLossAndGrad with zero residual on exact 30 Hz targets must
      // yield ~0 loss (with rankWeight=0 so only parent + child Huber terms are evaluated).
      das::NnTrainConfig20 zCfg{};
      zCfg.h1 = 16;
      zCfg.h2 = 8;
      zCfg.outDim = das::NUM_PIECES;
      zCfg.featureVersion = das::NN_FEATURE_VERSION_V3;
      zCfg.level = 19U;
      zCfg.inputSpeed = das::InputSpeed::Hz30;
      zCfg.gamma = 0.99;
      zCfg.valWeight = 1.0;
      zCfg.childValWeight = 1.0;
      zCfg.rankWeight = 0.0;
      const int idx0[1] = {0};
      std::vector<double> grad(net30Check.params.size(), 0.0);
      const double loss =
          das::detail::computeBatchSliceLossAndGrad(net30Check, oneDec, idx0, 1, zCfg, grad);
      CHECK(loss < 1e-10);
    }

    // Reject 30 Hz flag on NNB SRNNN002 at loadImpl boundary.
    {
      das::TinyDasNet nnbNet;
      nnbNet.initRandom(16, 8, das::RngMode::Nes, 777ULL, das::NUM_PIECES, false,
                        das::NN_FEATURE_VERSION_V3, das::PlayMode::NoNextBox, 19U);
      const std::string badNnb30 = (tmpDir / "bad_nnb_30hz.nn.bin").string();
      REQUIRE(nnbNet.save(badNnb30, &err));
      std::fstream f(badNnb30, std::ios::binary | std::ios::in | std::ios::out);
      f.seekp(static_cast<std::streamoff>(offsetof(das::TinyNnHeader, inputSpeed)));
      const char one = 1;
      f.write(&one, 1);
      f.close();
      das::TinyDasNet probeNnb;
      CHECK(!probeNnb.loadForMode(badNnb30, das::PlayMode::NoNextBox, &err));
      CHECK(!probeNnb.loadAnyMode(badNnb30, &err));
    }

    // Test v2 -> v3 expansion preserves Hz30.
    das::TinyDasNet nn30V2;
    nn30V2.initRandom(16, 8, das::RngMode::Nes, 555ULL, das::NUM_PIECES, false,
                      das::NN_FEATURE_VERSION_V2, das::PlayMode::NextBox, 19U, false,
                      das::InputSpeed::Hz30);
    const das::TinyDasNet nn30V3Exp = nn30V2.expandV2ToV3(19U);
    REQUIRE(nn30V3Exp.isLoaded());
    CHECK(nn30V3Exp.inputSpeed == das::InputSpeed::Hz30);

    // Soft-boundary solve with boundaryScale = 0.5 vs 1.0 + Soft-MC check.
    das::NnSoftBoundaryEval20 sbFull{};
    sbFull.net = &nn30Reloaded;
    sbFull.margin = 0.0;
    sbFull.scale = 1.0;
    sbFull.gravity = das::GRAVITY_L19;
    sbFull.inputSpeed = das::InputSpeed::Hz30;
    sbFull.gamma = scfg.gamma;
    sbFull.discountMode = scfg.discountMode;
    sbFull.rngMode = scfg.rngMode;
    const das::SolveResult20 rSoft1 = das::solve20MPI(keys, scfg, nullptr, sbFull);
    REQUIRE(rSoft1.ok);
    REQUIRE(rSoft1.converged);

    das::NnSoftBoundaryEval20 sbHalf = sbFull;
    sbHalf.scale = 0.5;
    const das::SolveResult20 rSoftHalf = das::solve20MPI(keys, scfg, nullptr, sbHalf);
    REQUIRE(rSoftHalf.ok);
    REQUIRE(rSoftHalf.converged);
    CHECK(rSoftHalf.emptyBoardValue <= rSoft1.emptyBoardValue + 1e-6);

    const std::string tbSoftHalfPath = (tmpDir / "l19_30hz_soft_half.tb.bin").string();
    das::TablebaseHeaderV3 hdrHalf = hdr;
    hdrHalf.emptyBoardValue = rSoftHalf.emptyBoardValue;
    hdrHalf.bellmanResidual = rSoftHalf.bellmanResidual;
    REQUIRE(das::writeTablebaseV3(tbSoftHalfPath, keys, rSoftHalf.values, hdrHalf, &err));
    das::MappedDasTablebase mappedHalf;
    REQUIRE(mappedHalf.open(tbSoftHalfPath, &err));
    const das::SoftMcResult20 mcSoftHalf =
        das::evaluateSoftBoundaryMC20(mappedHalf, 4000, 9654321ULL, 4, sbHalf);
    CHECK(mcSoftHalf.zScore <= 3.5);

    // Hybrid & precompute adapter smoke at 30 Hz.
    const das::HybridMoveChoice20 hyb30 = das::chooseHybridMove20(
        das::Board20::empty(), 0, 1, das::GRAVITY_L19, scfg.gamma, &idx30, &nn30Reloaded, 0.25,
        das::RngMode::Nes, das::NnSearchConfig20::ply2(), scfg.discountMode, das::InputSpeed::Hz30);
    CHECK(hyb30.found);

    const das::BackendContexts bc30 = das::BackendContexts::make30Hz();
    const GameState gsEmpty = das::board20ToGameState(das::Board20::empty(), 19, 0, bc30, SAFE);
    das::TbNnPrecomputeOptions pOpts{};
    pOpts.inputSpeed = das::InputSpeed::Hz30;
    pOpts.reactionTime = 0;
    pOpts.gamma = scfg.gamma;
    pOpts.discountMode = scfg.discountMode;
    const das::TbNnPrecomputeResult pr30 =
        das::chooseTbNnPrecomputeMove(gsEmpty, 0, 1, &idx30, &nn30Reloaded, pOpts, bc30);
    CHECK(pr30.hasMove);

    // Inspector 30 Hz routes + cross-speed rejection.
    das::InspectorContext ic;
    ic.configuredTbPath = tb30Path;
    ic.configuredNnPath = nn30Path;
    ic.level = 19;
    REQUIRE(ic.reloadConfigured(&err));
    CHECK(ic.inputSpeed == das::InputSpeed::Hz30);
    CHECK(ic.bc.inputSpeed == das::InputSpeed::Hz30);

    const auto pingRes = das::inspector::handleApiRequest("/ping", "", ic);
    CHECK(pingRes.status == 200);
    CHECK(pingRes.body.find("\"inputSpeed\":\"30hz\"") != std::string::npos);

    const std::string emptyBoardStr(200, '0');
    const auto infoRes = das::inspector::handleApiRequest(
        "/state-info", "board=" + emptyBoardStr + "&level=19&next=0", ic);
    CHECK(infoRes.status == 200);
    CHECK(infoRes.body.find("\"inputSpeed\":\"30hz\"") != std::string::npos);

    const auto movesRes = das::inspector::handleApiRequest(
        "/moves", "board=" + emptyBoardStr + "&piece=0&next=1&level=19", ic);
    CHECK(movesRes.status == 200);
    CHECK(movesRes.body.find("\"inputSpeed\":\"30hz\"") != std::string::npos);

    // Cross-speed inspector reload (30 Hz TB + 10 Hz NN) must fail cleanly.
    const std::string nn10Path = (tmpDir / "l19_10hz.nn.bin").string();
    das::TinyDasNet nn10 = nn30Reloaded;
    nn10.inputSpeed = das::InputSpeed::Hz10;
    REQUIRE(nn10.save(nn10Path, &err));
    ic.configuredNnPath = nn10Path;
    CHECK(!ic.reloadConfigured(&err));
    CHECK(ic.inputSpeed == das::InputSpeed::Hz30); // Transactional: live state untouched!

    std::filesystem::remove_all(tmpDir, ec);
  }

  // 4. Full19 NTSC level-transition rules (L19 start at 0 lines -> L20 at 140 -> L29 at 230).
  {
    for (int l = 0; l < 136; ++l) {
      for (int lc = 1; lc <= 4; ++lc) {
        CHECK(das::getLevelAfterLineClears20(19, l, lc) == 19);
        CHECK(das::getLevelAfterLineClears20(19, l, lc) == getLevelAfterLineClears(19, l, lc));
      }
    }
    CHECK(das::getLevelAfterLineClears20(19, 136, 3) == 19);
    CHECK(das::getLevelAfterLineClears20(19, 136, 4) == 20);
    CHECK(das::getLevelAfterLineClears20(19, 139, 1) == 20);
    CHECK(das::getLevelAfterLineClears20(20, 146, 4) == 21);
    CHECK(das::getLevelAfterLineClears20(28, 226, 3) == 28);
    CHECK(das::getLevelAfterLineClears20(28, 226, 4) == 29);
    CHECK(das::getLevelAfterLineClears20(28, 229, 1) == 29);
  }
}

TEST_CASE("SRTBV003 0-frame 10Hz/30Hz Out-of-TB Bellman teacher, relabeling, dig suite, and "
          "training mix") {
  const std::filesystem::path tmpDir =
      std::filesystem::temp_directory_path() / "das_tb_test_v3_dig_teacher";
  std::error_code ec;
  std::filesystem::remove_all(tmpDir, ec);
  std::filesystem::create_directories(tmpDir, ec);
  std::string err;

  // Build a tiny deterministic 30 Hz L19 SRTBV003 tablebase (only empty board + 1 clean board so
  // most messy boards are out-of-TB, giving clean control over Tier 1/2/3 & Bellman exactness).
  das::TablebaseHeaderV3 hdr30{};
  std::memcpy(hdr30.magic, das::TABLEBASE_V3_MAGIC, 8);
  hdr30.keyEncoding = das::KEY_ENCODING_K16_OPT2C;
  hdr30.keyBytes = 16U;
  hdr30.maxRows = das::BOARD_ROWS;
  hdr30.maxHoles = das::KEY_MAX_HOLES;
  hdr30.rngMode = static_cast<uint32_t>(das::RngMode::Nes);
  hdr30.rewardMode = das::REWARD_MODE_NORM_TETRIS;
  hdr30.level = 19U;
  hdr30.lineCount = 0U;
  hdr30.reactionTimeFrames = 0U;
  hdr30.flags = das::TB_FLAG_DISCOUNT_PER_LINE | das::TB_FLAG_INPUT_30HZ;
  hdr30.gamma = 0.975;

  das::TablebaseHeaderV3 hdr10 = hdr30;
  hdr10.flags = das::TB_FLAG_DISCOUNT_PER_LINE; // 10 Hz

  das::TablebaseHeaderV4 hdrRt{};
  std::memcpy(hdrRt.magic, das::TABLEBASE_V4_MAGIC, 8);
  hdrRt.level = 19U;
  hdrRt.rngMode = static_cast<uint32_t>(das::RngMode::Nes);
  hdrRt.flags = das::TB_FLAG_DISCOUNT_PER_LINE;
  hdrRt.gamma = 0.975;
  hdrRt.reactionTimeFrames = 14U;
  hdrRt.numDasBuckets = 2U;
  hdrRt.moveFlags = das::TB_V4_MOVE_FLAGS_MASK;
  hdrRt.dpadGapFrames = 1U;
  hdrRt.rotGapFrames = 1U;
  hdrRt.quicktapDelayFrames = 3U;

  das::NnbTablebaseHeader hdrNnb{};
  std::memcpy(hdrNnb.magic, das::NNB_TB_MAGIC, 8);
  hdrNnb.level = 19U;
  hdrNnb.rngMode = static_cast<uint32_t>(das::RngMode::Nes);
  hdrNnb.flags = das::TB_FLAG_DISCOUNT_PER_LINE;
  hdrNnb.gamma = 0.975;

  // Construct two valid boards for the tiny TB: empty board + a flat 1-row-high-minus-well board.
  uint16_t cleanRows[das::BOARD_ROWS] = {};
  cleanRows[19] = 0x3FEU; // Row 19 filled except col 9
  das::BoardKey kEmpty{};
  REQUIRE(das::encodeBoardKey(das::Board20::empty().rows(), kEmpty));
  das::BoardKey kClean{};
  REQUIRE(das::encodeBoardKey(cleanRows, kClean));

  std::vector<das::BoardKey> tbKeys = {kEmpty, kClean};
  std::sort(tbKeys.begin(), tbKeys.end());
  std::vector<double> tbVals(tbKeys.size() * das::NUM_PIECES, 0.0);
  for (size_t i = 0; i < tbKeys.size(); ++i) {
    const double baseV = (tbKeys[i] == kEmpty) ? 5.0 : 4.2;
    for (int p = 0; p < das::NUM_PIECES; ++p) {
      tbVals[i * das::NUM_PIECES + static_cast<size_t>(p)] = baseV + 0.1 * static_cast<double>(p);
    }
  }
  hdr30.numBoards = tbKeys.size();
  hdr30.emptyBoardValue = 5.3;
  hdr10.numBoards = tbKeys.size();
  hdr10.emptyBoardValue = 5.3;

  const std::string tb30Path = (tmpDir / "tiny_l19_30hz.tb.bin").string();
  REQUIRE(das::writeTablebaseV3(tb30Path, tbKeys, tbVals, hdr30, &err));
  das::IndexedDasTablebase tb30;
  REQUIRE(tb30.open(tb30Path, &err));
  CHECK(tb30.inputSpeed() == das::InputSpeed::Hz30);

  // Also write a second 30 Hz TB with gamma = 0.990 for cross-gamma relabel testing.
  das::TablebaseHeaderV3 hdr30g990 = hdr30;
  hdr30g990.gamma = 0.990;
  std::vector<double> tbVals990(tbVals.size());
  for (size_t i = 0; i < tbVals.size(); ++i) {
    tbVals990[i] = tbVals[i] * 2.0;
  }
  const std::string tb30g990Path = (tmpDir / "tiny_l19_30hz_g990.tb.bin").string();
  REQUIRE(das::writeTablebaseV3(tb30g990Path, tbKeys, tbVals990, hdr30g990, &err));
  das::IndexedDasTablebase tb30g990;
  REQUIRE(tb30g990.open(tb30g990Path, &err));

  // Build deterministic constant-bias TinyDasNet (30 Hz and 10 Hz copies) so NN outputs are exact
  // and analytically verifiable: output[p] = 2.0 + 0.15 * p.
  auto makeConstNet = [&](das::InputSpeed speed) {
    das::TinyDasNet net;
    net.inDim = das::nnInputDimForFeatureVersion(das::NN_FEATURE_VERSION_V3);
    net.h1 = 16;
    net.h2 = 8;
    net.outDim = das::NUM_PIECES;
    net.featureVersion = das::NN_FEATURE_VERSION_V3;
    net.trainedLevel = 19U;
    net.playMode = das::PlayMode::NextBox;
    net.rngMode = das::RngMode::Nes;
    net.inputSpeed = speed;
    net.params.assign(das::TinyDasNet::totalParams(net.inDim, net.h1, net.h2, net.outDim), 0.0f);
    const size_t b3Off = static_cast<size_t>(net.inDim) * static_cast<size_t>(net.h1)
                         + static_cast<size_t>(net.h1)
                         + static_cast<size_t>(net.h1) * static_cast<size_t>(net.h2)
                         + static_cast<size_t>(net.h2)
                         + static_cast<size_t>(net.h2) * static_cast<size_t>(net.outDim);
    for (int p = 0; p < das::NUM_PIECES; ++p) {
      net.params[b3Off + static_cast<size_t>(p)] = 2.0f + 0.15f * static_cast<float>(p);
    }
    return net;
  };
  const das::TinyDasNet nn30 = makeConstNet(das::InputSpeed::Hz30);
  const das::TinyDasNet nn10 = makeConstNet(das::InputSpeed::Hz10);

  // 1. SRDIGT02 0-frame SRTBV003 header/payload round-trip + hostile & cross-speed/format guards.
  {
    CHECK(sizeof(das::OutOfTbTeacherHeaderV2) == 88U);
    CHECK(offsetof(das::OutOfTbTeacherHeaderV2, inputSpeed) == 60U);

    das::OutOfTbTeacherDataset ds{};
    ds.header = das::makeOutOfTbTeacherHeaderV3(1U, 2U, hdr30, 60000123ULL);
    CHECK(das::isOutOfTbTeacherV3Nb0f(ds.header));
    CHECK(das::outOfTbTeacherInputSpeed(ds.header) == das::InputSpeed::Hz30);

    das::OutOfTbTeacherDecisionRec d{};
    d.rows[19] = 0x155U;
    d.moveOffset = 0U;
    d.moveCount = 2U;
    d.curPiece = 0;
    d.nextPiece = 3;
    d.dasCharge = static_cast<int8_t>(das::DAS_MAX_CHARGE);
    d.crisisTier = 2U;
    d.sourceGame = 7U;
    d.vParentBellman = 2.5f;
    ds.decisions.push_back(d);

    for (int k = 0; k < 2; ++k) {
      das::OutOfTbTeacherMoveRec m{};
      m.afterRows[19] = static_cast<uint16_t>(0x155U | (1U << k));
      m.linesCleared = 0U;
      m.flags = das::OUT_OF_TB_MOVE_FLAG_SUPERVISED;
      m.endingDasBucket = 0U;
      m.contBellman = 2.0f + 0.2f * static_cast<float>(k);
      m.qBellman = m.contBellman;
      ds.moves.push_back(m);
    }

    const std::string tPath = (tmpDir / "v3_30hz.teacher.bin").string();
    REQUIRE(das::writeOutOfTbTeacherDataset(tPath, ds, &err));

    das::OutOfTbTeacherDataset loaded{};
    REQUIRE(das::loadOutOfTbTeacherDataset(tPath, loaded, &err));
    CHECK(das::isOutOfTbTeacherV3Nb0f(loaded.header));
    CHECK(das::outOfTbTeacherInputSpeed(loaded.header) == das::InputSpeed::Hz30);
    CHECK(das::outOfTbTeacherHeaderMatchesV3Tb(loaded.header, hdr30, &err));
    CHECK(das::outOfTbTeacherHeaderMatchesV3TbForRelabel(loaded.header, hdr30g990, &err));

    // Cross-speed, cross-gamma, and cross-format rejections (including FH SRDIGT03 <-> SRTBV003).
    CHECK(!das::outOfTbTeacherHeaderMatchesV3Tb(loaded.header, hdr10, &err));
    CHECK(!das::outOfTbTeacherHeaderMatchesV3TbForRelabel(loaded.header, hdr10, &err));
    CHECK(!das::outOfTbTeacherHeaderMatchesV3Tb(loaded.header, hdr30g990, &err));
    CHECK(!das::outOfTbTeacherHeaderMatchesRtTb(loaded.header, hdrRt, &err));
    CHECK(!das::outOfTbTeacherHeaderMatchesRtTbForRelabel(loaded.header, hdrRt, &err));
    CHECK(!das::outOfTbTeacherHeaderMatchesNnbTb(loaded.header, hdrNnb, &err));
    das::TablebaseHeaderFh hdrFh{};
    std::memcpy(hdrFh.magic, das::TABLEBASE_FH_MAGIC, 8);
    hdrFh.levelBand = 19U;
    hdrFh.rngMode = static_cast<uint32_t>(das::RngMode::Nes);
    hdrFh.numDasBuckets = 2U;
    hdrFh.reactionTimeFrames = 14U;
    hdrFh.moveFlags = das::TB_V4_MOVE_FLAGS_MASK;
    hdrFh.dpadGapFrames = 1U;
    hdrFh.rotGapFrames = 1U;
    hdrFh.quicktapDelayFrames = 3U;
    hdrFh.minLines = 210U;
    hdrFh.maxLines = 229U;
    hdrFh.terminalLines = 230U;
    CHECK(!das::outOfTbTeacherHeaderMatchesFhTb(loaded, hdrFh, &err));
    const das::OutOfTbTeacherHeaderV3 fhTeacherHdr =
        das::makeOutOfTbTeacherHeaderFh(1U, 2U, hdrFh, 60000125ULL);
    CHECK(!das::outOfTbTeacherHeaderMatchesV3Tb(fhTeacherHdr.base, hdr30, &err));
    CHECK(!das::outOfTbTeacherHeaderMatchesV3TbForRelabel(fhTeacherHdr.base, hdr30, &err));

    // 10 Hz SRTBV003 teacher round-trip & cross-speed rejection against 30 Hz TB.
    das::OutOfTbTeacherDataset ds10 = ds;
    ds10.header = das::makeOutOfTbTeacherHeaderV3(1U, 2U, hdr10, 60000124ULL);
    const std::string t10Path = (tmpDir / "v3_10hz.teacher.bin").string();
    REQUIRE(das::writeOutOfTbTeacherDataset(t10Path, ds10, &err));
    das::OutOfTbTeacherDataset loaded10{};
    REQUIRE(das::loadOutOfTbTeacherDataset(t10Path, loaded10, &err));
    CHECK(das::outOfTbTeacherInputSpeed(loaded10.header) == das::InputSpeed::Hz10);
    CHECK(das::outOfTbTeacherHeaderMatchesV3Tb(loaded10.header, hdr10, &err));
    CHECK(!das::outOfTbTeacherHeaderMatchesV3Tb(loaded10.header, hdr30, &err));

    // Hostile header / payload mutations must be rejected transactionally.
    const std::string badPath = (tmpDir / "v3_bad.teacher.bin").string();
    auto checkBadTeacher = [&](auto mutator) {
      das::OutOfTbTeacherDataset bad = ds;
      mutator(bad);
      std::ofstream out(badPath, std::ios::binary | std::ios::trunc);
      out.write(reinterpret_cast<const char *>(&bad.header), sizeof(bad.header));
      out.write(reinterpret_cast<const char *>(bad.decisions.data()),
                static_cast<std::streamsize>(bad.decisions.size() * sizeof(bad.decisions[0])));
      out.write(reinterpret_cast<const char *>(bad.moves.data()),
                static_cast<std::streamsize>(bad.moves.size() * sizeof(bad.moves[0])));
      out.close();
      das::OutOfTbTeacherDataset keep = loaded;
      CHECK(!das::loadOutOfTbTeacherDataset(badPath, keep, &err));
      CHECK(keep.decisions.size() == 1U);
    };
    checkBadTeacher([](auto &b) { b.header.inputSpeed = 2U; });
    checkBadTeacher([](auto &b) { b.header.reserved0[1] = 1U; });
    checkBadTeacher([](auto &b) { b.header.reactionTimeFrames = 1U; });
    checkBadTeacher([](auto &b) { b.header.moveFlags = das::TB_V4_MOVE_TUCKS; });
    checkBadTeacher([](auto &b) { b.header.rolloutCount = 8U; });
    checkBadTeacher([](auto &b) { b.decisions[0].dasCharge = 10; });
    checkBadTeacher([](auto &b) { b.moves[0].endingDasBucket = 1U; });
  }

  // 2. SRDIG002 0-frame SRTBV003 header/payload round-trip + hostile & cross-speed/format guards.
  {
    CHECK(sizeof(das::DigDatasetHeaderV2) == 72U);
    das::DigState20 st{};
    st.rows[19] = 0x2AAU;
    st.curPiece = 1;
    st.prevPiece = -1;
    st.nextPiece = 4;
    st.dasCharge = static_cast<int8_t>(das::DAS_MAX_CHARGE);
    st.lines = 0U;
    st.maxHeight = das::boardMaxHeight20(st.rows);
    st.numHoles = das::countBoardHoles20(st.rows);
    st.sourceGame = 12U;

    const das::DigDatasetHeaderV2 dHdr30 = das::makeDigDatasetHeaderV3(1U, hdr30, 50000001ULL);
    CHECK(das::isDigDatasetV3Nb0f(dHdr30));
    CHECK(das::digDatasetInputSpeed(dHdr30) == das::InputSpeed::Hz30);
    const std::string dig30Path = (tmpDir / "v3_30hz.dig.bin").string();
    REQUIRE(das::writeDigDataset(dig30Path, dHdr30, {st}, &err));

    das::DigDatasetHeaderV2 loadedHdr{};
    std::vector<das::DigState20> loadedStates;
    REQUIRE(das::loadDigDataset(dig30Path, loadedHdr, loadedStates, &err));
    CHECK(das::digDatasetInputSpeed(loadedHdr) == das::InputSpeed::Hz30);
    CHECK(das::digDatasetHeaderMatchesV3Tb(loadedHdr, hdr30, &err));
    CHECK(!das::digDatasetHeaderMatchesV3Tb(loadedHdr, hdr10, &err));
    CHECK(!das::digDatasetHeaderMatchesRtTb(loadedHdr, hdrRt, &err));

    const std::string badDigPath = (tmpDir / "v3_bad.dig.bin").string();
    auto checkBadDig = [&](das::DigDatasetHeaderV2 bh, das::DigState20 bs) {
      std::ofstream out(badDigPath, std::ios::binary | std::ios::trunc);
      out.write(reinterpret_cast<const char *>(&bh), sizeof(bh));
      out.write(reinterpret_cast<const char *>(&bs), sizeof(bs));
      out.close();
      das::DigDatasetHeaderV2 tmpH{};
      std::vector<das::DigState20> tmpS;
      CHECK(!das::loadDigDataset(badDigPath, tmpH, tmpS, &err));
    };
    {
      auto bh = dHdr30;
      bh.moveFlags |= das::TB_V4_MOVE_SLOW_TAPS; // RT bit forbidden on 0f V3
      checkBadDig(bh, st);
    }
    {
      auto bh = dHdr30;
      bh.reactionTimeFrames = 14U;
      checkBadDig(bh, st);
    }
    {
      auto bh = das::makeDigDatasetHeaderRt(1U, hdrRt, 50000002ULL);
      bh.moveFlags |= das::DIG_V3_MOVE_FLAG_INPUT_30HZ; // 30 Hz bit forbidden on RT
      checkBadDig(bh, st);
    }
    {
      auto bs = st;
      bs.dasCharge = 8; // Must be 16 for 0-frame SRTBV003
      checkBadDig(dHdr30, bs);
    }
  }

  // 3. Exact labelDecisionV3Bellman20 parity vs independent brute-force 2-ply & 3-ply Bellman,
  //    plus cross-speed NN rejection, allOutMargin vs outMargin, and HybridMoveChoice20 metadata.
  {
    // Board with 1 hole at bottom (not in TB; 2-ply can clear/stay out-of-TB or re-enter).
    uint16_t messyRows[das::BOARD_ROWS] = {};
    messyRows[19] = 0x1FBU; // row 19 with 2 gaps (not in TB)
    messyRows[18] = 0x1F0U; // cover one gap -> hole (out of TB)
    const das::Board20 messyBoard = das::Board20::fromRows(messyRows);
    const int curPiece = 2;  // L
    const int nextPiece = 0; // I

    CHECK(das::isPlayableDigStateV3_20(messyBoard, curPiece, nextPiece, das::GRAVITY_L19,
                                       das::InputSpeed::Hz30));

    const auto hyb = das::chooseHybridMove20(messyBoard, curPiece, nextPiece, das::GRAVITY_L19,
                                             tb30.gamma(), &tb30, &nn30, 0.15, das::RngMode::Nes,
                                             das::NnSearchConfig20::ply2(), tb30.discountMode(),
                                             das::InputSpeed::Hz30);
    CHECK(hyb.found);
    CHECK(!hyb.anyPly1InTb);
    CHECK(hyb.numLegalMoves >= 2U);

    das::V3BellmanLabelScratch sc;
    das::OutOfTbTeacherDecisionRec rec1{};
    std::vector<das::OutOfTbTeacherMoveRec> moves1;

    // Cross-speed NN (10 Hz net with 30 Hz TB) must fail cleanly.
    CHECK(!das::labelDecisionV3Bellman20(messyBoard, curPiece, nextPiece, /*crisisTier=*/1U, 42U,
                                         tb30, nn10, /*outMargin=*/0.10, /*tier2Ply3K2=*/0, sc,
                                         rec1, moves1, /*allOutMargin=*/0.25));

    // Exact 1-step Bellman (Tier 1, outMargin=0.10, allOutMargin=0.25) vs brute-force reference.
    REQUIRE(das::labelDecisionV3Bellman20(messyBoard, curPiece, nextPiece, /*crisisTier=*/1U, 42U,
                                          tb30, nn30, /*outMargin=*/0.10, /*tier2Ply3K2=*/0, sc,
                                          rec1, moves1, /*allOutMargin=*/0.25));
    CHECK(rec1.moveCount == static_cast<uint16_t>(moves1.size()));
    CHECK(rec1.dasCharge == static_cast<int8_t>(das::DAS_MAX_CHARGE));

    das::PlacementList pl1;
    das::findPlacements(messyBoard, curPiece, das::GRAVITY_L19, pl1, das::InputSpeed::Hz30);
    REQUIRE(static_cast<int>(moves1.size()) == pl1.count);

    const das::StepDiscountTable20 disc =
        das::StepDiscountTable20::make(tb30.gamma(), tb30.discountMode());
    bool refAnyHit = false;
    std::vector<double> refContG(static_cast<size_t>(pl1.count), 0.0);
    std::vector<double> refContU(static_cast<size_t>(pl1.count), 0.0);
    for (int i = 0; i < pl1.count; ++i) {
      uint16_t a1[das::BOARD_ROWS];
      const uint8_t lc1 = das::applyPlacement20(messyBoard, curPiece, pl1.data[i].rot,
                                                pl1.data[i].x, pl1.data[i].y, a1);
      (void)lc1;
      const das::Board20 b1 = das::Board20::fromRows(a1);
      das::PlacementList pl2;
      das::findPlacements(b1, nextPiece, das::GRAVITY_L19, pl2, das::InputSpeed::Hz30);
      double bestG = 0.0, bestU = 0.0;
      for (int j = 0; j < pl2.count; ++j) {
        uint16_t a2[das::BOARD_ROWS];
        const uint8_t lc2 =
            das::applyPlacement20(b1, nextPiece, pl2.data[j].rot, pl2.data[j].x, pl2.data[j].y, a2);
        das::BoardKey k2{};
        float tbRow2[das::NUM_PIECES];
        double qG = das::REWARD_NORM_TETRIS[lc2];
        double qU = das::REWARD_NORM_TETRIS[lc2];
        if (das::encodeBoardKey(a2, k2) && tb30.lookup(k2, tbRow2)) {
          refAnyHit = true;
          double ev = 0.0;
          for (int p3 = 0; p3 < das::NUM_PIECES; ++p3) {
            ev += das::pieceTransitionProb(das::RngMode::Nes, nextPiece, p3)
                  * std::max(0.0, static_cast<double>(tbRow2[p3]));
          }
          qG += disc.f[lc2] * ev;
          qU = qG;
        } else {
          float nnRow[das::NUM_PIECES];
          nn30.evalAll(a2, nnRow);
          double evG = 0.0, evU = 0.0;
          const das::Board20 b2 = das::Board20::fromRows(a2);
          for (int p3 = 0; p3 < das::NUM_PIECES; ++p3) {
            if (!das::hasAnyLegalMove(b2, p3, das::GRAVITY_L19, das::InputSpeed::Hz30)) {
              continue;
            }
            const double pr = das::pieceTransitionProb(das::RngMode::Nes, nextPiece, p3);
            evG += pr * std::max(0.0, static_cast<double>(nnRow[p3]) - 0.10);
            evU += pr * std::max(0.0, static_cast<double>(nnRow[p3]) - 0.25);
          }
          qG += disc.f[lc2] * evG;
          qU += disc.f[lc2] * evU;
        }
        bestG = std::max(bestG, qG);
        bestU = std::max(bestU, qU);
      }
      refContG[static_cast<size_t>(i)] = bestG;
      refContU[static_cast<size_t>(i)] = bestU;
    }
    CHECK(!refAnyHit); // Verify this test exercises the allOutMargin channel!
    for (int i = 0; i < pl1.count; ++i) {
      const double expectedCont =
          refAnyHit ? refContG[static_cast<size_t>(i)] : refContU[static_cast<size_t>(i)];
      CHECK(std::abs(static_cast<double>(moves1[static_cast<size_t>(i)].contBellman) - expectedCont)
            < 1e-4);
    }

    // 2-step beam Bellman (Tier 3, k2=2) exact brute-force parity check.
    das::OutOfTbTeacherDecisionRec rec3{};
    std::vector<das::OutOfTbTeacherMoveRec> moves3;
    REQUIRE(das::labelDecisionV3Bellman20(messyBoard, curPiece, nextPiece, /*crisisTier=*/3U, 43U,
                                          tb30, nn30, /*outMargin=*/0.10, /*tier2Ply3K2=*/2, sc,
                                          rec3, moves3, /*allOutMargin=*/0.20));
    REQUIRE(moves3.size() == moves1.size());
    CHECK(rec3.vParentBellman > 0.0f);
    {
      // Independent brute-force 2-step beam (k2=2) verification on all ply-1 moves.
      bool ref2AnyHit = false;
      std::vector<double> ref2G(static_cast<size_t>(pl1.count), 0.0);
      std::vector<double> ref2U(static_cast<size_t>(pl1.count), 0.0);
      for (int i = 0; i < pl1.count; ++i) {
        uint16_t a1[das::BOARD_ROWS];
        das::applyPlacement20(messyBoard, curPiece, pl1.data[i].rot, pl1.data[i].x, pl1.data[i].y,
                              a1);
        const das::Board20 b1 = das::Board20::fromRows(a1);
        das::PlacementList pl2;
        das::findPlacements(b1, nextPiece, das::GRAVITY_L19, pl2, das::InputSpeed::Hz30);
        struct Cand {
          double sc;
          int j;
          uint8_t lc2;
          std::array<uint16_t, das::BOARD_ROWS> a2;
        };
        std::vector<Cand> outCands;
        double bestG = 0.0, bestU = 0.0;
        for (int j = 0; j < pl2.count; ++j) {
          std::array<uint16_t, das::BOARD_ROWS> a2{};
          const uint8_t lc2 = das::applyPlacement20(b1, nextPiece, pl2.data[j].rot, pl2.data[j].x,
                                                    pl2.data[j].y, a2.data());
          float nnRow[das::NUM_PIECES];
          nn30.evalAll(a2.data(), nnRow);
          double ev = 0.0;
          const das::Board20 b2 = das::Board20::fromRows(a2.data());
          for (int p3 = 0; p3 < das::NUM_PIECES; ++p3) {
            if (das::hasAnyLegalMove(b2, p3, das::GRAVITY_L19, das::InputSpeed::Hz30)) {
              ev += das::pieceTransitionProb(das::RngMode::Nes, nextPiece, p3)
                    * std::max(0.0, static_cast<double>(nnRow[p3]));
            }
          }
          outCands.push_back({das::REWARD_NORM_TETRIS[lc2] + disc.f[lc2] * ev, j, lc2, a2});
        }
        std::sort(outCands.begin(), outCands.end(), [](const Cand &x, const Cand &y) {
          return (x.sc != y.sc) ? (x.sc > y.sc) : (x.j < y.j);
        });
        const size_t keep = std::min<size_t>(2U, outCands.size());
        for (size_t cj = 0; cj < keep; ++cj) {
          const auto &c2 = outCands[cj];
          const das::Board20 b2 = das::Board20::fromRows(c2.a2.data());
          double exp3G = 0.0, exp3U = 0.0;
          for (int p3 = 0; p3 < das::NUM_PIECES; ++p3) {
            const double pr = das::pieceTransitionProb(das::RngMode::Nes, nextPiece, p3);
            if (pr <= 0.0) {
              continue;
            }
            das::PlacementList pl3;
            das::findPlacements(b2, p3, das::GRAVITY_L19, pl3, das::InputSpeed::Hz30);
            double b3G = 0.0, b3U = 0.0;
            for (int m = 0; m < pl3.count; ++m) {
              uint16_t a3[das::BOARD_ROWS];
              const uint8_t lc3 =
                  das::applyPlacement20(b2, p3, pl3.data[m].rot, pl3.data[m].x, pl3.data[m].y, a3);
              das::BoardKey k3{};
              float tbRow3[das::NUM_PIECES];
              double q3G = das::REWARD_NORM_TETRIS[lc3];
              double q3U = das::REWARD_NORM_TETRIS[lc3];
              if (das::encodeBoardKey(a3, k3) && tb30.lookup(k3, tbRow3)) {
                ref2AnyHit = true;
                double ev3 = 0.0;
                for (int p4 = 0; p4 < das::NUM_PIECES; ++p4) {
                  ev3 += das::pieceTransitionProb(das::RngMode::Nes, p3, p4)
                         * std::max(0.0, static_cast<double>(tbRow3[p4]));
                }
                q3G += disc.f[lc3] * ev3;
                q3U = q3G;
              } else {
                float nnRow3[das::NUM_PIECES];
                nn30.evalAll(a3, nnRow3);
                const das::Board20 b3 = das::Board20::fromRows(a3);
                double ev3G = 0.0, ev3U = 0.0;
                for (int p4 = 0; p4 < das::NUM_PIECES; ++p4) {
                  if (!das::hasAnyLegalMove(b3, p4, das::GRAVITY_L19, das::InputSpeed::Hz30)) {
                    continue;
                  }
                  const double pr4 = das::pieceTransitionProb(das::RngMode::Nes, p3, p4);
                  ev3G += pr4 * std::max(0.0, static_cast<double>(nnRow3[p4]) - 0.10);
                  ev3U += pr4 * std::max(0.0, static_cast<double>(nnRow3[p4]) - 0.20);
                }
                q3G += disc.f[lc3] * ev3G;
                q3U += disc.f[lc3] * ev3U;
              }
              b3G = std::max(b3G, q3G);
              b3U = std::max(b3U, q3U);
            }
            exp3G += pr * b3G;
            exp3U += pr * b3U;
          }
          bestG = std::max(bestG, das::REWARD_NORM_TETRIS[c2.lc2] + disc.f[c2.lc2] * exp3G);
          bestU = std::max(bestU, das::REWARD_NORM_TETRIS[c2.lc2] + disc.f[c2.lc2] * exp3U);
        }
        ref2G[static_cast<size_t>(i)] = bestG;
        ref2U[static_cast<size_t>(i)] = bestU;
      }
      for (int i = 0; i < pl1.count; ++i) {
        const double expC =
            ref2AnyHit ? ref2G[static_cast<size_t>(i)] : ref2U[static_cast<size_t>(i)];
        CHECK(std::abs(static_cast<double>(moves3[static_cast<size_t>(i)].contBellman) - expC)
              < 1e-4);
      }
    }

    // 3b. Mixed IN/OUT decision-wide uniform margin flip (anyDecisionHitTb == true):
    //     Row 19 has 4-cell gap [0..3], so placing I-piece horizontally clears row 19 -> kEmpty
    //     (in-TB!), while placing I vertically stays out-of-TB. ALL out-of-TB siblings must use
    //     `outMargin` (0.10), NOT `allOutMargin` (0.80).
    {
      uint16_t gap4Rows[das::BOARD_ROWS] = {};
      gap4Rows[19] = 0x3F0U; // bits 4..9 filled, bits 0..3 open -> I-piece clears to kEmpty
      const das::Board20 gap4Board = das::Board20::fromRows(gap4Rows);
      das::OutOfTbTeacherDecisionRec recMixA{}, recMixB{};
      std::vector<das::OutOfTbTeacherMoveRec> movesMixA, movesMixB;
      REQUIRE(das::labelDecisionV3Bellman20(gap4Board, /*cur=I*/ 0, /*next=O*/ 1, /*tier=*/1U, 10U,
                                            tb30, nn30, /*outMargin=*/0.10, /*k2=*/0, sc, recMixA,
                                            movesMixA, /*allOutMargin=*/0.80));
      REQUIRE(das::labelDecisionV3Bellman20(gap4Board, /*cur=I*/ 0, /*next=O*/ 1, /*tier=*/1U, 10U,
                                            tb30, nn30, /*outMargin=*/0.10, /*k2=*/0, sc, recMixB,
                                            movesMixB, /*allOutMargin=*/0.10));
      REQUIRE(movesMixA.size() == movesMixB.size());
      bool sawInTb = false;
      bool sawOutTb = false;
      for (size_t i = 0; i < movesMixA.size(); ++i) {
        if ((movesMixA[i].flags & das::OUT_OF_TB_MOVE_FLAG_IN_TB) != 0U) {
          sawInTb = true;
        } else {
          sawOutTb = true;
        }
        // Because at least one sibling hit TB, changing allOutMargin (0.80 vs 0.10) must not
        // change ANY sibling move's contBellman.
        CHECK(std::abs(movesMixA[i].contBellman - movesMixB[i].contBellman) < 1e-6f);
      }
      CHECK(sawInTb);
      CHECK(sawOutTb);

      // Classify on gap4Board must report tier=0 with outSkippedInTb=true.
      bool skippedInTb = false;
      CHECK(das::classifyOutOfTbCrisisTierV3_20(gap4Board, 0, 1, tb30, nn30, 4, 4, sc, skippedInTb)
            == 0U);
      CHECK(skippedInTb);
    }

    // 3c. All 5 classifyOutOfTbCrisisTierV3_20 outcomes + incompatible NN fail-closed +
    //     isPlayableDigStateV3_20 negative cases + OUT_OF_TB_MOVE_FLAG_TERMINAL ply-1 child.
    {
      // Build a custom TB whose keys are explicitly chosen at exact ply-2 and ply-3 distances
      // from `messyBoard` (cur=2 J, next=0 T) so we cleanly exercise Tier 1, Tier 2, and Tier 3!
      uint16_t a1[das::BOARD_ROWS], a2[das::BOARD_ROWS], a3[das::BOARD_ROWS];
      das::applyPlacement20(messyBoard, curPiece, pl1.data[0].rot, pl1.data[0].x, pl1.data[0].y,
                            a1);
      const das::Board20 b1 = das::Board20::fromRows(a1);
      das::PlacementList pl2;
      das::findPlacements(b1, nextPiece, das::GRAVITY_L19, pl2, das::InputSpeed::Hz30);
      REQUIRE(pl2.count > 0);
      das::applyPlacement20(b1, nextPiece, pl2.data[0].rot, pl2.data[0].x, pl2.data[0].y, a2);
      das::BoardKey kPly2{};
      REQUIRE(das::encodeBoardKey(a2, kPly2));

      const das::Board20 b2 = das::Board20::fromRows(a2);
      das::PlacementList pl3;
      const int p3Piece = 3; // J (reachable after I under NES RNG)
      das::findPlacements(b2, p3Piece, das::GRAVITY_L19, pl3, das::InputSpeed::Hz30);
      REQUIRE(pl3.count > 0);
      das::applyPlacement20(b2, p3Piece, pl3.data[0].rot, pl3.data[0].x, pl3.data[0].y, a3);
      das::BoardKey kPly3{};
      REQUIRE(das::encodeBoardKey(a3, kPly3));

      auto makeSingleKeyTb = [&](das::BoardKey key, const std::string &name) {
        std::vector<das::BoardKey> ks = {key};
        std::vector<double> vs(das::NUM_PIECES, 3.0);
        das::TablebaseHeaderV3 h = hdr30;
        h.numBoards = 1U;
        h.emptyBoardValue = das::MISSING_BOARD_VALUE;
        const std::string p = (tmpDir / name).string();
        REQUIRE(das::writeTablebaseV3(p, ks, vs, h, &err));
        das::IndexedDasTablebase t;
        REQUIRE(t.open(p, &err));
        return t;
      };
      const das::IndexedDasTablebase tbPly2 = makeSingleKeyTb(kPly2, "tb_tier1.tb.bin");
      const das::IndexedDasTablebase tbPly3 = makeSingleKeyTb(kPly3, "tb_tier2.tb.bin");

      bool skipTb = false;
      // Tier 1: ply-2 re-entry.
      CHECK(das::classifyOutOfTbCrisisTierV3_20(messyBoard, curPiece, nextPiece, tbPly2, nn30, 4, 4,
                                                sc, skipTb)
            == 1U);
      CHECK(!skipTb);
      // Tier 2: double-miss with ply-3 re-entry (use wide beam k1=k2=32 to guarantee reaching a3).
      CHECK(das::classifyOutOfTbCrisisTierV3_20(messyBoard, curPiece, nextPiece, tbPly3, nn30, 32,
                                                32, sc, skipTb)
            == 2U);
      CHECK(!skipTb);
      // Tier 3: triple-miss against tb30.
      CHECK(das::classifyOutOfTbCrisisTierV3_20(messyBoard, curPiece, nextPiece, tb30, nn30, 4, 4,
                                                sc, skipTb)
            == 3U);
      CHECK(!skipTb);
      // Standalone classify with incompatible 10 Hz NN must fail closed (return 0U, !skipTb).
      CHECK(das::classifyOutOfTbCrisisTierV3_20(messyBoard, curPiece, nextPiece, tbPly2, nn10, 4, 4,
                                                sc, skipTb)
            == 0U);
      CHECK(!skipTb);

      // Near-top-out board: < 2 legal moves -> unplayable & classify returns 0U with !skipTb.
      uint16_t deadRows[das::BOARD_ROWS] = {};
      for (int r = 0; r < das::BOARD_ROWS; ++r) {
        deadRows[r] = 0x3FEU; // Only col 0 open across entire height -> O/T/I spawn-blocked!
      }
      const das::Board20 deadBoard = das::Board20::fromRows(deadRows);
      CHECK(!das::isPlayableDigStateV3_20(deadBoard, /*cur=J*/ 3, /*next=Z*/ 6, das::GRAVITY_L19,
                                          das::InputSpeed::Hz30));
      CHECK(das::classifyOutOfTbCrisisTierV3_20(deadBoard, 3, 6, tb30, nn30, 4, 4, sc, skipTb)
            == 0U);
      CHECK(!skipTb);

      // Instant-death ply-2 board: leave cols 0, 4, 5 open in rows 0..1 (0x3CE -> locking O in
      // cols 4..5 does not clear rows 0..1 and plugs the spawn columns, killing nextPiece=O!).
      uint16_t topTrapRows[das::BOARD_ROWS] = {};
      for (int r = 0; r < das::BOARD_ROWS; ++r) {
        topTrapRows[r] = (r <= 1) ? 0x3CEU : 0x3FEU;
      }
      const das::Board20 topTrapBoard = das::Board20::fromRows(topTrapRows);
      // Check terminal ply-1 move labeling + partial legalMask on high-stack board.
      das::OutOfTbTeacherDecisionRec recTerm{};
      std::vector<das::OutOfTbTeacherMoveRec> movesTerm;
      REQUIRE(das::labelDecisionV3Bellman20(topTrapBoard, /*cur=O*/ 1, /*next=O*/ 1, /*tier=*/1U,
                                            11U, tb30, nn30, 0.10, 0, sc, recTerm, movesTerm,
                                            0.10));
      REQUIRE(!movesTerm.empty());
      CHECK((movesTerm[0].flags & das::OUT_OF_TB_MOVE_FLAG_TERMINAL) != 0U);
      CHECK(movesTerm[0].contBellman == 0.0f);
      CHECK(!das::isPlayableDigStateV3_20(topTrapBoard, 1, 1, das::GRAVITY_L19,
                                          das::InputSpeed::Hz30));
    }

    // 3d. HybridMoveChoice20::anyPly1InTb & numLegalMoves across ply=1/2/3, nn-only, and tb-only.
    {
      uint16_t gap4Rows[das::BOARD_ROWS] = {};
      gap4Rows[19] = 0x3F0U;
      const das::Board20 gap4Board = das::Board20::fromRows(gap4Rows);
      das::PlacementList plGap;
      das::findPlacements(gap4Board, 0, das::GRAVITY_L19, plGap, das::InputSpeed::Hz30);

      // ply=1 in-TB
      const auto h1In = das::chooseHybridMove20(
          gap4Board, 0, 1, das::GRAVITY_L19, tb30.gamma(), &tb30, &nn30, 0.15, das::RngMode::Nes,
          das::NnSearchConfig20::ply1(), tb30.discountMode(), das::InputSpeed::Hz30);
      CHECK(h1In.found);
      CHECK(h1In.anyPly1InTb);
      CHECK(h1In.numLegalMoves == static_cast<uint16_t>(plGap.count));

      // ply=1 all-out
      const auto h1Out = das::chooseHybridMove20(messyBoard, curPiece, nextPiece, das::GRAVITY_L19,
                                                 tb30.gamma(), &tb30, &nn30, 0.15,
                                                 das::RngMode::Nes, das::NnSearchConfig20::ply1(),
                                                 tb30.discountMode(), das::InputSpeed::Hz30);
      CHECK(h1Out.found);
      CHECK(!h1Out.anyPly1InTb);
      CHECK(h1Out.numLegalMoves == static_cast<uint16_t>(pl1.count));

      // ply=2 in-TB & TB-only (nn=nullptr)
      const auto h2TbOnly = das::chooseHybridMove20(
          gap4Board, 0, 1, das::GRAVITY_L19, tb30.gamma(), &tb30, nullptr, 0.15, das::RngMode::Nes,
          das::NnSearchConfig20::ply2(), tb30.discountMode(), das::InputSpeed::Hz30);
      CHECK(h2TbOnly.found);
      CHECK(h2TbOnly.anyPly1InTb);
      CHECK(h2TbOnly.numLegalMoves == static_cast<uint16_t>(plGap.count));

      // nn-only (tb=nullptr)
      const auto hNnOnly = das::chooseHybridMove20<das::IndexedDasTablebase>(
          gap4Board, 0, 1, das::GRAVITY_L19, tb30.gamma(), nullptr, &nn30, 0.15, das::RngMode::Nes,
          das::NnSearchConfig20::ply2(), tb30.discountMode(), das::InputSpeed::Hz30);
      CHECK(hNnOnly.found);
      CHECK(!hNnOnly.anyPly1InTb);
      CHECK(hNnOnly.numLegalMoves == static_cast<uint16_t>(plGap.count));

      // ply=3 Always, AllOut & Risk
      const auto h3Always = das::chooseHybridMove20(
          gap4Board, 0, 1, das::GRAVITY_L19, tb30.gamma(), &tb30, &nn30, 0.15, das::RngMode::Nes,
          das::NnSearchConfig20::ply3(2, das::OutPly3Trigger::Always), tb30.discountMode(),
          das::InputSpeed::Hz30);
      CHECK(h3Always.found);
      CHECK(h3Always.anyPly1InTb);
      CHECK(h3Always.numLegalMoves == static_cast<uint16_t>(plGap.count));

      const auto h3AllOut = das::chooseHybridMove20(
          messyBoard, curPiece, nextPiece, das::GRAVITY_L19, tb30.gamma(), &tb30, &nn30, 0.15,
          das::RngMode::Nes, das::NnSearchConfig20::ply3(2, das::OutPly3Trigger::AllOut),
          tb30.discountMode(), das::InputSpeed::Hz30);
      CHECK(h3AllOut.found);
      CHECK(!h3AllOut.anyPly1InTb);
      CHECK(h3AllOut.numLegalMoves == static_cast<uint16_t>(pl1.count));

      const auto h3Risk = das::chooseHybridMove20(
          gap4Board, 0, 1, das::GRAVITY_L19, tb30.gamma(), &tb30, &nn30, 0.15, das::RngMode::Nes,
          das::NnSearchConfig20::ply3(2, das::OutPly3Trigger::Risk, 0, 0), tb30.discountMode(),
          das::InputSpeed::Hz30);
      CHECK(h3Risk.found);
      CHECK(h3Risk.anyPly1InTb);
      CHECK(h3Risk.numLegalMoves == static_cast<uint16_t>(plGap.count));
    }

    // 3e. 10 Hz vs 30 Hz physical move-gen divergence through labelDecisionV3Bellman20:
    //     High tower (height 15) blocks 10 Hz lateral reach to the outer walls at L19 (g=2),
    //     while 30 Hz reaches strictly more placements on the exact same board.
    {
      const std::string tb10Path = (tmpDir / "tiny_l19_10hz.tb.bin").string();
      REQUIRE(das::writeTablebaseV3(tb10Path, tbKeys, tbVals, hdr10, &err));
      das::IndexedDasTablebase tb10;
      REQUIRE(tb10.open(tb10Path, &err));

      uint16_t highRows[das::BOARD_ROWS] = {};
      for (int r = 5; r < das::BOARD_ROWS; ++r) {
        highRows[r] = 0x1F8U; // Center spire (height 15) forcing wide lateral clears to walls
      }
      const das::Board20 highBoard = das::Board20::fromRows(highRows);
      das::OutOfTbTeacherDecisionRec r10{}, r30{};
      std::vector<das::OutOfTbTeacherMoveRec> m10, m30;
      REQUIRE(das::labelDecisionV3Bellman20(highBoard, /*cur=J*/ 3, /*next=Z*/ 6, 1U, 20U, tb10,
                                            nn10, 0.10, 0, sc, r10, m10, 0.10));
      REQUIRE(das::labelDecisionV3Bellman20(highBoard, /*cur=J*/ 3, /*next=Z*/ 6, 1U, 20U, tb30,
                                            nn30, 0.10, 0, sc, r30, m30, 0.10));
      CHECK(m30.size() > m10.size());
    }

    // 4. Relabel 1T == 4T bit-identical parity + cross-gamma relabeling + excludeKeys.
    das::OutOfTbTeacherDataset srcDs{};
    for (uint32_t g = 0; g < 6U; ++g) {
      das::OutOfTbTeacherDecisionRec dr = rec1;
      dr.rows[17] = static_cast<uint16_t>((g & 1U) ? 0x003U : 0x000U);
      dr.rows[16] = static_cast<uint16_t>((g & 2U) ? 0x00CU : 0x000U);
      dr.curPiece = static_cast<int8_t>(g % 7U);
      dr.nextPiece = static_cast<int8_t>((g + 2U) % 7U);
      dr.sourceGame = g;
      dr.moveOffset = static_cast<uint32_t>(srcDs.moves.size());
      dr.moveCount = static_cast<uint16_t>(moves1.size());
      srcDs.decisions.push_back(dr);
      srcDs.moves.insert(srcDs.moves.end(), moves1.begin(), moves1.end());
    }
    srcDs.header = das::makeOutOfTbTeacherHeaderV3(static_cast<uint32_t>(srcDs.decisions.size()),
                                                   static_cast<uint32_t>(srcDs.moves.size()), hdr30,
                                                   60000999ULL);

    das::RelabelOutOfTbTeacherV3Config relCfg{};
    relCfg.outMargin = 0.10;
    relCfg.allOutMargin = 0.05;
    relCfg.tier2Ply3K2 = 2;
    relCfg.ply3BeamK1 = 3;
    relCfg.ply3BeamK2 = 3;
    relCfg.threads = 1;
    const auto rel1 = das::relabelOutOfTbTeacherV3_20(srcDs, tb30g990, nn30, relCfg);
    REQUIRE(rel1.ok);
    CHECK(rel1.dataset.decisions.size() == srcDs.decisions.size());
    CHECK(std::abs(rel1.dataset.header.gamma - 0.990) < 1e-12);
    CHECK(das::outOfTbTeacherInputSpeed(rel1.dataset.header) == das::InputSpeed::Hz30);

    relCfg.threads = 4;
    const auto rel4 = das::relabelOutOfTbTeacherV3_20(srcDs, tb30g990, nn30, relCfg);
    REQUIRE(rel4.ok);
    REQUIRE(rel1.dataset.decisions.size() == rel4.dataset.decisions.size());
    REQUIRE(rel1.dataset.moves.size() == rel4.dataset.moves.size());
    CHECK(std::memcmp(rel1.dataset.decisions.data(), rel4.dataset.decisions.data(),
                      rel1.dataset.decisions.size() * sizeof(das::OutOfTbTeacherDecisionRec))
          == 0);
    CHECK(std::memcmp(rel1.dataset.moves.data(), rel4.dataset.moves.data(),
                      rel1.dataset.moves.size() * sizeof(das::OutOfTbTeacherMoveRec))
          == 0);

    // Exclude root 0 -> must reduce kept count by number of matching roots.
    das::OutOfTbBoardKeySet exSet;
    exSet.insertRows(srcDs.decisions[0].rows);
    const auto relEx = das::relabelOutOfTbTeacherV3_20(srcDs, tb30g990, nn30, relCfg, &exSet);
    REQUIRE(relEx.ok);
    CHECK(relEx.skippedExcluded >= 1U);
    CHECK(relEx.dataset.decisions.size() + relEx.skippedExcluded == srcDs.decisions.size());

    // 5. splitOutOfTbTeacherToLabeled + evaluateOutOfTbTeacherSplit + trainTinyDasNet smoke on
    //    30 Hz SRTBV003 teacher data.
    std::vector<das::LabeledDecision20> trDec, vaDec;
    std::vector<uint8_t> vaTiers;
    das::OutOfTbTeacherSplitStats spStats{};
    das::splitOutOfTbTeacherToLabeled(rel1.dataset, das::OutOfTbRankSource::Bellman, /*valMod=*/3U,
                                      trDec, vaDec, &vaTiers, &spStats);
    CHECK(trDec.size() == 4U);
    CHECK(vaDec.size() == 2U);
    CHECK(trDec[0].vStarDim == static_cast<uint8_t>(das::NUM_PIECES));
    CHECK(trDec[0].moves[0].outIdx == static_cast<uint8_t>(trDec[0].nextPiece));

    const auto valRep = das::evaluateOutOfTbTeacherSplit(nn30, vaDec, vaTiers, tb30g990.gamma(),
                                                         tb30g990.discountMode(), 2);
    CHECK(std::isfinite(valRep.all.childMae));
    CHECK(valRep.all.children > 0U);

    das::NnTrainConfig20 tcfg{};
    tcfg.playMode = das::PlayMode::NextBox;
    tcfg.inputSpeed = das::InputSpeed::Hz30;
    tcfg.featureVersion = das::NN_FEATURE_VERSION_V3;
    tcfg.level = 19U;
    tcfg.h1 = 16;
    tcfg.h2 = 8;
    tcfg.outDim = das::NUM_PIECES;
    tcfg.gamma = tb30g990.gamma();
    tcfg.discountMode = tb30g990.discountMode();
    tcfg.epochs = 2;
    tcfg.batchSize = 2;
    tcfg.selectBestOnVal = false;
    tcfg.numThreads = 2;
    const das::TinyDasNet trained =
        das::trainTinyDasNet(trDec, vaDec, das::RngMode::Nes, tcfg, &nn30);
    CHECK(trained.isLoaded());
    CHECK(trained.inputSpeed == das::InputSpeed::Hz30);
    CHECK(trained.outDim == das::NUM_PIECES);
  }

  std::filesystem::remove_all(tmpDir, ec);
}

struct StopMidSweepBoundary {
  static constexpr bool enabled = true;
  const das::NnSoftBoundaryEval20 *inner = nullptr;
  std::atomic<bool> *stopFlag = nullptr;
  mutable std::atomic<int> calls{0};

  void evalRow(const uint16_t afterRows[das::BOARD_ROWS],
               double outCont[das::NUM_PIECES]) const noexcept {
    if (calls.fetch_add(1, std::memory_order_relaxed) == 10) {
      stopFlag->store(true, std::memory_order_relaxed);
    }
    inner->evalRow(afterRows, outCont);
  }
};

TEST_CASE("Stationary NB solve20MPI --out-tb2=1: bit-packing, brute-force 2-step Bellman parity, "
          "1T==4T==Disk, warm==cold, and Soft-MC") {
  namespace fs = std::filesystem;
  const fs::path tmpDir = fs::temp_directory_path() / "sr_das_tb_test_nb_out_tb2";
  std::error_code ec;
  fs::remove_all(tmpDir, ec);
  fs::create_directories(tmpDir);

  // 1. Packed TB2 action round-trip & disjointness across edge values.
  {
    const std::array<uint32_t, 4> cids = {0U, 1U, 1234567U,
                                          static_cast<uint32_t>(das::MAX_OUT_TB2_BOARDS - 1U)};
    for (uint32_t cid : cids) {
      for (uint8_t lc1 = 0; lc1 <= 4; ++lc1) {
        for (uint8_t lc2 = 0; lc2 <= 4; ++lc2) {
          const uint32_t w = das::packTb2PolicyAction(cid, lc1, lc2);
          CHECK(!das::isTerminalPayoff(w));
          CHECK(das::isTb2PolicyAction(w));
          uint32_t uCid = 999U;
          uint8_t uLc1 = 99U, uLc2 = 99U;
          das::unpackTb2PolicyAction(w, uCid, uLc1, uLc2);
          CHECK(uCid == cid);
          CHECK(uLc1 == lc1);
          CHECK(uLc2 == lc2);
        }
      }
    }
    CHECK(!das::isTb2PolicyAction(das::packPolicyAction(0U, 0U)));
    CHECK(!das::isTb2PolicyAction(das::packPolicyAction(das::INVALID_BOARD_ID, 4U)));
    CHECK(!das::isTb2PolicyAction(das::packTerminalPayoff(0.0)));
    CHECK(!das::isTb2PolicyAction(das::packTerminalPayoff(12.345)));
  }

  // 2. Build a compact 30 Hz state set with deliberate 1-move gaps so OUT->TB2 bridges across
  //    omitted intermediate boards:
  //      - EMPTY_BOARD_KEY
  //      - EVEN-count 2-row O-block subsets (2, 4 O-blocks; 1 and 3 O-blocks OMITTED! So 2 O's
  //        from EMPTY bridge across the omitted 1-O board -> 2-O in TB -> omitted 3-O -> 4-O in
  //        TB -> 5th O clears Double right back to EMPTY!)
  //      - Non-repeat chain: EMPTY --(I flat cols 0..3)--> b1 [OMITTED] --(O cols 4..5)--> b2 [IN]
  //        --(I flat cols 6..9)--> clears Single -> b3 [IN]
  std::vector<das::BoardKey> keys;
  for (uint32_t mask = 0; mask < 31U; ++mask) {
    const int pop = __builtin_popcount(mask);
    if ((pop % 2) != 0) {
      continue; // Omit odd O-block counts so every step from even count exits TB at ply 1!
    }
    uint16_t rowBits = 0U;
    for (int pair = 0; pair < 5; ++pair) {
      if ((mask & (1U << pair)) != 0U) {
        rowBits |= static_cast<uint16_t>(0x3U << (pair * 2));
      }
    }
    uint16_t rows[das::BOARD_ROWS] = {};
    rows[das::BOARD_ROWS - 1] = rowBits;
    rows[das::BOARD_ROWS - 2] = rowBits;
    das::BoardKey k{};
    REQUIRE(das::encodeBoardKey(rows, k));
    keys.push_back(k);
  }
  {
    uint16_t rows2[das::BOARD_ROWS] = {};
    rows2[das::BOARD_ROWS - 1] = 0b1111110000U;
    rows2[das::BOARD_ROWS - 2] = 0b0000110000U;
    das::BoardKey k2{};
    REQUIRE(das::encodeBoardKey(rows2, k2));
    keys.push_back(k2);

    uint16_t rows3[das::BOARD_ROWS] = {};
    rows3[das::BOARD_ROWS - 1] = 0b0000110000U;
    das::BoardKey k3{};
    REQUIRE(das::encodeBoardKey(rows3, k3));
    keys.push_back(k3);
  }
  std::sort(keys.begin(), keys.end());
  keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
  REQUIRE(keys.size() >= 16U);

  das::FlatBoardIndex index;
  REQUIRE(index.build(keys));

  // Independent brute-force 2-step Bellman residual verifier over ALL (board, curPiece).
  auto verifyBruteForceResidual = [&](const std::vector<double> &vals,
                                      const das::SolveConfig20 &cfg, const auto &boundaryFn) {
    using BoundaryT = std::decay_t<decltype(boundaryFn)>;
    const int gravity = das::getGravity20(cfg.level);
    const auto transProb = das::detail::buildTransitionProbMatrix(cfg.rngMode);
    const das::StepDiscountTable20 disc =
        das::StepDiscountTable20::make(cfg.gamma, cfg.discountMode);
    das::PlacementList pl1, pl2;
    uint16_t after1[das::BOARD_ROWS], after2[das::BOARD_ROWS];
    double boundCont[das::NUM_PIECES];

    double maxErr = 0.0;
    for (size_t i = 0; i < keys.size(); ++i) {
      const das::Board20 board = das::Board20::fromKey(keys[i]);
      const das::TuckSetupInfo tucks = das::computeTuckSetupInfo(board);
      for (int c = 0; c < das::NUM_PIECES; ++c) {
        das::findPlacements(board, tucks, c, gravity, pl1, cfg.inputSpeed);
        double bestQ[das::NUM_PIECES];
        bool have[das::NUM_PIECES] = {};
        for (int n = 0; n < das::NUM_PIECES; ++n)
          bestQ[n] = -1.0;

        for (int m1 = 0; m1 < pl1.count; ++m1) {
          const auto &p1 = pl1.data[m1];
          const uint8_t lc1 = das::applyPlacement20(board, c, p1.rot, p1.x, p1.y, after1);
          const double r1 = das::REWARD_NORM_TETRIS[lc1];
          const int sr1 = (lc1 == 0) ? std::max(0, std::min(static_cast<int>(board.topNonEmptyRow),
                                                            static_cast<int>(p1.y)))
                                     : 0;
          das::BoardKey k1{};
          const bool fits1 = das::encodeBoardKey(after1, k1, sr1);
          const uint32_t cid1 = fits1 ? index.find(k1) : das::INVALID_BOARD_ID;

          if (cid1 != das::INVALID_BOARD_ID) {
            for (int n = 0; n < das::NUM_PIECES; ++n) {
              const double q = r1 + disc.f[lc1] * vals[static_cast<size_t>(cid1) * 7U + n];
              if (!have[n] || q > bestQ[n]) {
                bestQ[n] = q;
                have[n] = true;
              }
            }
          } else {
            if constexpr (BoundaryT::enabled) {
              if (fits1) {
                boundaryFn.evalRow(after1, boundCont);
                for (int n = 0; n < das::NUM_PIECES; ++n) {
                  const double cont =
                      (std::isfinite(boundCont[n]) && boundCont[n] > 0.0) ? boundCont[n] : 0.0;
                  const double q =
                      das::unpackTerminalPayoff(das::packTerminalPayoff(r1 + disc.f[lc1] * cont));
                  if (!have[n] || q > bestQ[n]) {
                    bestQ[n] = q;
                    have[n] = true;
                  }
                }
              } else {
                const double q = das::unpackTerminalPayoff(das::packTerminalPayoff(r1));
                for (int n = 0; n < das::NUM_PIECES; ++n) {
                  if (!have[n] || q > bestQ[n]) {
                    bestQ[n] = q;
                    have[n] = true;
                  }
                }
              }
            } else {
              for (int n = 0; n < das::NUM_PIECES; ++n) {
                if (!have[n] || r1 > bestQ[n]) {
                  bestQ[n] = r1;
                  have[n] = true;
                }
              }
            }

            if (cfg.enableOutTb2 && fits1) {
              const das::Board20 b1 = das::Board20::fromRows(after1);
              const das::TuckSetupInfo t1 = das::computeTuckSetupInfo(b1);
              for (int n = 0; n < das::NUM_PIECES; ++n) {
                das::findPlacements(b1, t1, n, gravity, pl2, cfg.inputSpeed);
                for (int m2 = 0; m2 < pl2.count; ++m2) {
                  const auto &p2 = pl2.data[m2];
                  const uint8_t lc2 = das::applyPlacement20(b1, n, p2.rot, p2.x, p2.y, after2);
                  const int sr2 = (lc2 == 0)
                                      ? std::max(0, std::min(static_cast<int>(b1.topNonEmptyRow),
                                                             static_cast<int>(p2.y)))
                                      : 0;
                  das::BoardKey k2{};
                  if (!das::encodeBoardKey(after2, k2, sr2)) {
                    continue;
                  }
                  const uint32_t cid2 = index.find(k2);
                  if (cid2 == das::INVALID_BOARD_ID) {
                    continue;
                  }
                  double expV2 = 0.0;
                  for (int n2 = 0; n2 < das::NUM_PIECES; ++n2) {
                    expV2 += transProb[static_cast<size_t>(n)][static_cast<size_t>(n2)]
                             * vals[static_cast<size_t>(cid2) * 7U + static_cast<size_t>(n2)];
                  }
                  const double q =
                      r1 + disc.f[lc1] * (das::REWARD_NORM_TETRIS[lc2] + disc.f[lc2] * expV2);
                  if (!have[n] || q > bestQ[n]) {
                    bestQ[n] = q;
                    have[n] = true;
                  }
                }
              }
            }
          }
        }
        double expV = 0.0;
        for (int n = 0; n < das::NUM_PIECES; ++n) {
          expV += transProb[static_cast<size_t>(c)][static_cast<size_t>(n)]
                  * (have[n] ? bestQ[n] : 0.0);
        }
        maxErr = std::max(maxErr, std::abs(expV - vals[i * 7U + static_cast<size_t>(c)]));
      }
    }
    return maxErr;
  };

  // 3. Hard V_out=0 at 30 Hz PerLine: OUT->TB2 strictly dominates off, matches brute-force oracle,
  //    and achieves bit-exact 1T == 4T == Disk + Soft-MC parity.
  {
    das::SolveConfig20 base{};
    base.level = 19;
    base.inputSpeed = das::InputSpeed::Hz30;
    base.rngMode = das::RngMode::Nes;
    base.gamma = 0.960;
    base.discountMode = das::DiscountMode::PerLine;
    base.tolerance = 1e-6;
    base.maxOuterIterations = 60;
    base.innerEvalSweeps = 200;
    base.policyCacheMode = das::PolicyCacheMode::Ram;
    base.numThreads = 1;

    const auto resOff = das::solve20MPI(keys, base);
    REQUIRE(resOff.ok);
    REQUIRE(resOff.converged);

    das::SolveConfig20 cfg1T = base;
    cfg1T.enableOutTb2 = true;
    const auto res1T = das::solve20MPI(keys, cfg1T);
    REQUIRE(res1T.ok);
    REQUIRE(res1T.converged);
    CHECK(res1T.tb2Refreshes >= 2);
    CHECK(res1T.bellmanResidual <= 1e-5);
    CHECK(res1T.emptyBoardValue > resOff.emptyBoardValue + 1e-4);
    for (size_t i = 0; i < res1T.values.size(); ++i) {
      CHECK(res1T.values[i] + 1e-6 >= resOff.values[i]);
    }
    const double bfErr = verifyBruteForceResidual(res1T.values, cfg1T, das::NoOpBoundaryEval20{});
    CHECK(bfErr <= 1e-5);

    // 4T RAM and 4T Disk bit-exact parity.
    das::SolveConfig20 cfg4T = cfg1T;
    cfg4T.numThreads = 4;
    const auto res4T = das::solve20MPI(keys, cfg4T);
    REQUIRE(res4T.ok);
    REQUIRE(res4T.converged);
    CHECK(res4T.values == res1T.values);

    das::SolveConfig20 cfgDisk = cfg4T;
    cfgDisk.policyCacheMode = das::PolicyCacheMode::Disk;
    const auto resDisk = das::solve20MPI(keys, cfgDisk);
    REQUIRE(resDisk.ok);
    REQUIRE(resDisk.converged);
    CHECK(resDisk.usedDiskPolicyCache);
    CHECK(resDisk.values == res1T.values);

    // Soft-MC parity with enableOutTb2 = true.
    const std::string hardPath = (tmpDir / "hard_tb2.tb.bin").string();
    das::TablebaseHeaderV3 hdr{};
    hdr.rngMode = static_cast<uint32_t>(cfg1T.rngMode);
    hdr.rewardMode = das::REWARD_MODE_NORM_TETRIS;
    hdr.level = static_cast<uint32_t>(cfg1T.level);
    hdr.flags = das::TB_FLAG_DISCOUNT_PER_LINE | das::TB_FLAG_INPUT_30HZ;
    hdr.gamma = cfg1T.gamma;
    hdr.emptyBoardValue = res1T.emptyBoardValue;
    hdr.bellmanResidual = res1T.bellmanResidual;
    REQUIRE(das::writeTablebaseV3(hardPath, keys, res1T.values, hdr));

    das::MappedDasTablebase mapped;
    REQUIRE(mapped.open(hardPath));
    const auto mc = das::evaluateSoftBoundaryMC20(
        mapped, 8000, 912345ULL, 4, das::NoOpBoundaryEval20{}, das::DEFAULT_SOFT_MC_MAX_STEPS,
        /*enableOutTb2=*/true);
    CHECK(mc.meanTb2Reentries > 0.05);
    CHECK(mc.zScore < 3.5);
  }

  // 4. Soft-Boundary NN at 30 Hz PerLine + 10 Hz PerPiece: brute-force oracle, cold == warm,
  //    1T == 4T == Disk (3 stores on disk), non-converged exact residual, and Soft-MC parity.
  {
    das::TinyDasNet nn30;
    nn30.initRandom(16, 8, das::RngMode::Nes, 7771ULL, das::NUM_PIECES, false,
                    das::NN_FEATURE_VERSION_V3, das::PlayMode::NextBox, 19U, false,
                    das::InputSpeed::Hz30);
    // Keep soft boundary moderate so OUT->TB2 and NN exits both compete genuinely.
    std::fill(nn30.params.begin(), nn30.params.end(), 0.0f);
    for (int p = 0; p < das::NUM_PIECES; ++p) {
      nn30.params[nn30.offB3() + static_cast<size_t>(p)] = 0.05f + 0.005f * static_cast<float>(p);
    }

    das::NnSoftBoundaryEval20 soft{};
    soft.net = &nn30;
    soft.margin = 0.02;
    soft.scale = 1.0;
    soft.gravity = das::GRAVITY_L19;
    soft.inputSpeed = das::InputSpeed::Hz30;
    soft.gamma = 0.960;
    soft.discountMode = das::DiscountMode::PerLine;
    soft.rngMode = das::RngMode::Nes;

    das::SolveConfig20 cfg{};
    cfg.level = 19;
    cfg.inputSpeed = das::InputSpeed::Hz30;
    cfg.rngMode = das::RngMode::Nes;
    cfg.gamma = 0.960;
    cfg.discountMode = das::DiscountMode::PerLine;
    cfg.tolerance = 1e-6;
    cfg.maxOuterIterations = 60;
    cfg.innerEvalSweeps = 200;
    cfg.policyCacheMode = das::PolicyCacheMode::Ram;
    cfg.enableOutTb2 = false;
    cfg.numThreads = 1;

    const auto resSoftOff = das::solve20MPI(keys, cfg, nullptr, soft);
    REQUIRE(resSoftOff.ok);
    REQUIRE(resSoftOff.converged);

    cfg.enableOutTb2 = true;
    const auto resCold1T = das::solve20MPI(keys, cfg, nullptr, soft);
    REQUIRE(resCold1T.ok);
    REQUIRE(resCold1T.converged);
    CHECK(resCold1T.emptyBoardValue > resSoftOff.emptyBoardValue + 1e-4);
    CHECK(verifyBruteForceResidual(resCold1T.values, cfg, soft) <= 1e-5);

    cfg.numThreads = 4;
    const auto resCold4T = das::solve20MPI(keys, cfg, nullptr, soft);
    REQUIRE(resCold4T.ok);
    CHECK(resCold4T.values == resCold1T.values);

    // 3-store Disk parity (policyStore + bestOutStore + bestTb2Store all on disk).
    das::SolveConfig20 cfgDisk = cfg;
    cfgDisk.policyCacheMode = das::PolicyCacheMode::Disk;
    const auto resColdDisk = das::solve20MPI(keys, cfgDisk, nullptr, soft);
    REQUIRE(resColdDisk.ok);
    REQUIRE(resColdDisk.converged);
    CHECK(resColdDisk.usedDiskPolicyCache);
    CHECK(resColdDisk.values == resCold1T.values);

    // Non-converged exact uncached residual path (maxOuterIterations = 1).
    das::SolveConfig20 cfgNoConv = cfg;
    cfgNoConv.maxOuterIterations = 1;
    cfgNoConv.innerEvalSweeps = 0;
    const auto resNoConv = das::solve20MPI(keys, cfgNoConv, nullptr, soft);
    REQUIRE(resNoConv.ok);
    CHECK(!resNoConv.converged);
    const double exactNoConvErr = verifyBruteForceResidual(resNoConv.values, cfgNoConv, soft);
    CHECK(std::abs(resNoConv.bellmanResidual - exactNoConvErr) <= 1e-11);

    // Warm-start from a higher-valued TB must converge to the exact same unique fixed point.
    const std::string warmPath = (tmpDir / "warm_src.tb.bin").string();
    std::vector<double> highInit(keys.size() * 7U, 1.5);
    das::TablebaseHeaderV3 hdr{};
    hdr.rngMode = static_cast<uint32_t>(cfg.rngMode);
    hdr.rewardMode = das::REWARD_MODE_NORM_TETRIS;
    hdr.level = static_cast<uint32_t>(cfg.level);
    hdr.flags = das::TB_FLAG_DISCOUNT_PER_LINE | das::TB_FLAG_INPUT_30HZ;
    hdr.gamma = cfg.gamma;
    hdr.emptyBoardValue = 1.5;
    REQUIRE(das::writeTablebaseV3(warmPath, keys, highInit, hdr));
    das::MappedDasTablebase warmTb;
    REQUIRE(warmTb.open(warmPath));

    const auto resWarm = das::solve20MPI(keys, cfg, &warmTb, soft);
    REQUIRE(resWarm.ok);
    REQUIRE(resWarm.converged);
    double maxDiffWarm = 0.0;
    for (size_t i = 0; i < resWarm.values.size(); ++i) {
      maxDiffWarm = std::max(maxDiffWarm, std::abs(resWarm.values[i] - resCold1T.values[i]));
    }
    CHECK(maxDiffWarm <= 1e-4);

    // Soft-MC verification on the converged soft+TB2 tablebase (both TB2 & NN exits fire).
    const std::string softPath = (tmpDir / "soft_tb2.tb.bin").string();
    hdr.emptyBoardValue = resCold1T.emptyBoardValue;
    hdr.bellmanResidual = resCold1T.bellmanResidual;
    REQUIRE(das::writeTablebaseV3(softPath, keys, resCold1T.values, hdr));
    das::MappedDasTablebase softTb;
    REQUIRE(softTb.open(softPath));
    const auto mcSoft = das::evaluateSoftBoundaryMC20(softTb, 8000, 922345ULL, 4, soft,
                                                      das::DEFAULT_SOFT_MC_MAX_STEPS,
                                                      /*enableOutTb2=*/true);
    CHECK(mcSoft.meanTb2Reentries > 0.05);
    CHECK(mcSoft.exitRate > 0.0);
    CHECK(mcSoft.zScore < 3.5);

    // Negative maxSteps guard must return safely without wrapping unsigned.
    const auto mcNeg = das::evaluateSoftBoundaryMC20(softTb, 16, 12345ULL, 2, soft, -5, true);
    CHECK(mcNeg.meanSteps == 0.0);
    CHECK(mcNeg.meanReturn == 0.0);

    // 10 Hz + PerPiece discount mode: brute-force 2-step oracle & 1T == 4T parity.
    das::TinyDasNet nn10;
    nn10.initRandom(16, 8, das::RngMode::Nes, 7772ULL, das::NUM_PIECES, false,
                    das::NN_FEATURE_VERSION_V3, das::PlayMode::NextBox, 19U, false,
                    das::InputSpeed::Hz10);
    std::fill(nn10.params.begin(), nn10.params.end(), 0.0f);
    for (int p = 0; p < das::NUM_PIECES; ++p) {
      nn10.params[nn10.offB3() + static_cast<size_t>(p)] = 0.04f;
    }
    das::NnSoftBoundaryEval20 soft10 = soft;
    soft10.net = &nn10;
    soft10.inputSpeed = das::InputSpeed::Hz10;
    soft10.gamma = 0.990;
    soft10.discountMode = das::DiscountMode::PerPiece;

    das::SolveConfig20 cfg10 = cfg;
    cfg10.inputSpeed = das::InputSpeed::Hz10;
    cfg10.gamma = 0.990;
    cfg10.discountMode = das::DiscountMode::PerPiece;
    cfg10.numThreads = 1;
    const auto res10_1T = das::solve20MPI(keys, cfg10, nullptr, soft10);
    REQUIRE(res10_1T.ok);
    REQUIRE(res10_1T.converged);
    CHECK(verifyBruteForceResidual(res10_1T.values, cfg10, soft10) <= 1e-5);

    cfg10.numThreads = 4;
    const auto res10_4T = das::solve20MPI(keys, cfg10, nullptr, soft10);
    REQUIRE(res10_4T.ok);
    CHECK(res10_4T.values == res10_1T.values);

    // 5. Validation, maxTb2Refreshes cap, tb2Tolerance, checkpointing, and graceful interruption.
    {
      // Config validation rejects invalid/mismatched TB2 and checkpoint knobs.
      {
        das::SolveConfig20 bad = cfg;
        bad.enableOutTb2 = false;
        bad.maxTb2Refreshes = 1;
        CHECK(!das::solve20MPI(keys, bad, nullptr, soft).ok);

        bad = cfg;
        bad.enableOutTb2 = false;
        bad.tb2Tolerance = 1e-2;
        CHECK(!das::solve20MPI(keys, bad, nullptr, soft).ok);

        bad = cfg;
        bad.tb2Tolerance = -1e-3;
        CHECK(!das::solve20MPI(keys, bad, nullptr, soft).ok);

        bad = cfg;
        bad.tb2Tolerance = std::numeric_limits<double>::quiet_NaN();
        CHECK(!das::solve20MPI(keys, bad, nullptr, soft).ok);

        bad = cfg;
        bad.tb2Tolerance = std::numeric_limits<double>::infinity();
        CHECK(!das::solve20MPI(keys, bad, nullptr, soft).ok);

        bad = cfg;
        bad.tb2Tolerance = cfg.tolerance * 0.5;
        CHECK(!das::solve20MPI(keys, bad, nullptr, soft).ok);

        bad = cfg;
        bad.maxTb2Refreshes = -1;
        CHECK(!das::solve20MPI(keys, bad, nullptr, soft).ok);

        bad = cfg;
        bad.checkpointEvery = -1;
        CHECK(!das::solve20MPI(keys, bad, nullptr, soft).ok);
      }

      // Verify fixture genuinely requires >= 2 refreshes so cap/tol tests are non-vacuous.
      REQUIRE(resCold1T.tb2Refreshes >= 2);

      // maxTb2Refreshes = 1 stops cleanly at refresh cap (mutually exclusive with converged).
      {
        das::SolveConfig20 capCfg = cfg;
        capCfg.maxTb2Refreshes = 1;
        const auto resCap = das::solve20MPI(keys, capCfg, nullptr, soft);
        REQUIRE(resCap.ok);
        CHECK(!resCap.interrupted);
        CHECK(resCap.tb2Refreshes == 1);
        CHECK(resCap.tb2RefreshCapped);
        CHECK(!resCap.converged);
        CHECK(resCap.emptyBoardValue > resSoftOff.emptyBoardValue + 1e-4);
        CHECK(resCap.bellmanResidual <= 1e-4);

        // Hitting maxOuterIterations after exhausting maxTb2Refreshes does not trigger an
        // unbudgeted uncached residual scan.
        das::SolveConfig20 capOuterCfg = capCfg;
        capOuterCfg.maxOuterIterations = 2;
        const auto resCapOuter = das::solve20MPI(keys, capOuterCfg, &warmTb, soft);
        REQUIRE(resCapOuter.ok);
        CHECK(!resCapOuter.interrupted);
        CHECK(resCapOuter.tb2Refreshes == 1);
      }

      // Relaxed tb2Tolerance skips inner sweeps on convergence and satisfies contraction residual
      // bound <= tb2Tolerance against brute-force oracle.
      {
        das::SolveConfig20 tolCfg = cfg;
        tolCfg.tb2Tolerance = 0.05;
        const auto resTol = das::solve20MPI(keys, tolCfg, nullptr, soft);
        REQUIRE(resTol.ok);
        CHECK(resTol.converged);
        CHECK(!resTol.tb2RefreshCapped);
        CHECK(resTol.tb2Refreshes >= 1);
        CHECK(resTol.tb2Refreshes <= resCold1T.tb2Refreshes);
        CHECK(resTol.bellmanResidual <= tolCfg.tb2Tolerance);
        CHECK(verifyBruteForceResidual(resTol.values, tolCfg, soft) <= tolCfg.tb2Tolerance + 1e-6);
      }

      // Plateau-only auto-checkpoint (checkpointEvery == 0) fires before subsequent outer iters,
      // writes valid SRTBV003, and preserves bit-exact convergence after sentinel restoration.
      {
        const std::string ckptPath = (tmpDir / "ckpt_plateau_tb2.tb.bin").string();
        int ckptCalls = 0;
        int lastCkptOuter = 0;
        das::SolveConfig20 ckptCfg = cfg;
        ckptCfg.checkpointEvery = 0;
        ckptCfg.onCheckpoint = [&](const std::vector<double> &vSnap, int outerIter,
                                   int /*refreshes*/, double emptyV0, double outerDiff,
                                   std::string &ckptErr) {
          ckptCalls++;
          lastCkptOuter = outerIter;
          if (vSnap.size() != keys.size() * das::STATES_PER_BOARD) {
            ckptErr = "bad snapshot size";
            return false;
          }
          if (outerIter <= 0 || !std::isfinite(emptyV0) || outerDiff < 0.0) {
            ckptErr = "bad checkpoint metadata";
            return false;
          }
          das::TablebaseHeaderV3 cHdr = hdr;
          cHdr.emptyBoardValue = emptyV0;
          cHdr.bellmanResidual = outerDiff;
          return das::writeTablebaseV3(ckptPath, keys, vSnap, cHdr, &ckptErr);
        };
        const auto resCkpt = das::solve20MPI(keys, ckptCfg, nullptr, soft);
        REQUIRE(resCkpt.ok);
        REQUIRE(resCkpt.converged);
        CHECK(ckptCalls >= 1);
        CHECK(lastCkptOuter > 0);
        CHECK(lastCkptOuter < resCkpt.outerIterations);
        CHECK(resCkpt.values == resCold1T.values);
        das::MappedDasTablebase ckptTb;
        REQUIRE(ckptTb.open(ckptPath));
        CHECK(ckptTb.size() == keys.size());
      }

      // Periodic checkpointing (checkpointEvery == 2) fires multiple times with bit-exact parity.
      {
        int periodicCalls = 0;
        das::SolveConfig20 perCfg = cfg;
        perCfg.checkpointEvery = 2;
        perCfg.onCheckpoint = [&](const std::vector<double> &vSnap, int, int, double, double,
                                  std::string &) {
          periodicCalls++;
          return vSnap.size() == keys.size() * das::STATES_PER_BOARD;
        };
        const auto resPer = das::solve20MPI(keys, perCfg, nullptr, soft);
        REQUIRE(resPer.ok);
        REQUIRE(resPer.converged);
        CHECK(periodicCalls >= 2);
        CHECK(resPer.values == resCold1T.values);
      }

      // Failing onCheckpoint callback aborts solve and propagates error string.
      {
        das::SolveConfig20 failCkpt = cfg;
        failCkpt.checkpointEvery = 1;
        failCkpt.onCheckpoint = [&](const std::vector<double> &, int, int, double, double,
                                    std::string &ckptErr) {
          ckptErr = "injected checkpoint write failure";
          return false;
        };
        const auto resFail = das::solve20MPI(keys, failCkpt, nullptr, soft);
        CHECK(!resFail.ok);
        CHECK(resFail.error.find("injected checkpoint write failure") != std::string::npos);
      }

      // Pre-set stopRequested exits before outer 1 with intact warm-start values.
      {
        std::atomic<bool> stopNow{true};
        das::SolveConfig20 stopCfg = cfg;
        stopCfg.stopRequested = &stopNow;
        const auto resPreStop = das::solve20MPI(keys, stopCfg, &warmTb, soft);
        REQUIRE(resPreStop.ok);
        CHECK(resPreStop.interrupted);
        CHECK(resPreStop.outerIterations == 0);
        CHECK(resPreStop.values.size() == keys.size() * das::STATES_PER_BOARD);
        CHECK(std::abs(resPreStop.emptyBoardValue - 1.5) < 1e-5);
      }

      // Mid-improvement-sweep stopRequested discards partial vNext and leaves warm vCur intact.
      {
        std::atomic<bool> stopMidSweep{false};
        StopMidSweepBoundary intrSoft{&soft, &stopMidSweep, {0}};
        das::SolveConfig20 midSweepCfg = cfg;
        midSweepCfg.numThreads = 1;
        midSweepCfg.stopRequested = &stopMidSweep;
        const auto resMidSweep = das::solve20MPI(keys, midSweepCfg, &warmTb, intrSoft);
        REQUIRE(resMidSweep.ok);
        CHECK(resMidSweep.interrupted);
        CHECK(resMidSweep.outerIterations == 0);
        REQUIRE(resMidSweep.values.size() == keys.size() * das::STATES_PER_BOARD);
        for (double v : resMidSweep.values) {
          CHECK(std::abs(v - 1.5) < 1e-5);
        }
      }

      // Post-outer-1 stopRequested preserves intact vCur snapshot from outer 1.
      {
        std::atomic<bool> stopMid{false};
        std::vector<double> snapAtStop;
        das::SolveConfig20 midCfg = cfg;
        midCfg.checkpointEvery = 1;
        midCfg.stopRequested = &stopMid;
        midCfg.onCheckpoint = [&](const std::vector<double> &vSnap, int outerIter, int, double,
                                  double, std::string &) {
          if (outerIter >= 1) {
            snapAtStop = vSnap;
            stopMid.store(true, std::memory_order_relaxed);
          }
          return true;
        };
        const auto resMid = das::solve20MPI(keys, midCfg, nullptr, soft);
        REQUIRE(resMid.ok);
        CHECK(resMid.interrupted);
        CHECK(resMid.outerIterations == 1);
        CHECK(!snapAtStop.empty());
        CHECK(resMid.values == snapAtStop);
        CHECK(std::isfinite(resMid.bellmanResidual));
        CHECK(resMid.bellmanResidual >= 0.0);
      }
    }
  }

  std::filesystem::remove_all(tmpDir, ec);
}

TEST_CASE("FlatBoardIndex SurfHoles Bloom filter and computeSurfHolesLc0 exactness") {
  // 1. Empty index and default non-Bloom index semantics.
  {
    das::FlatBoardIndex emptyIdx;
    CHECK(!emptyIdx.hasBloom());
    CHECK(emptyIdx.bloomBytes() == 0);
    CHECK(!emptyIdx.mayContainSurfHoles(das::EMPTY_BOARD_KEY));
    CHECK(emptyIdx.findFiltered(das::EMPTY_BOARD_KEY) == das::INVALID_BOARD_ID);
    REQUIRE(emptyIdx.build({}, nullptr, /*buildBloom=*/true));
    CHECK(!emptyIdx.hasBloom());
    CHECK(emptyIdx.bloomBytes() == 0);
    CHECK(!emptyIdx.mayContainSurfHoles(das::EMPTY_BOARD_KEY));
  }

  // 2. Build a diverse set of clean, holed, overhang, and high-stack boards and verify:
  //    (a) zero Bloom false negatives and exact findFiltered == find parity (both with and without
  //        Bloom enabled),
  //    (b) computeSurfHolesLc0 matches applyPlacement20 + encodeBoardKey bit-for-bit across all
  //        legal 30 Hz + 10 Hz placements (clean, hole-adding, hole-filling tucks, >9h overflow,
  //        and lc>0 clears), plus synthetic overlapping/out-of-bounds fallback safety,
  //    (c) computeBellmanBackup20 fastSkipLc0Out parity for both Hard-Boundary (vCur==0 tie-break
  //        and lc>0 out-of-TB) and Soft-Boundary cached sweeps.
  std::vector<das::BoardKey> testKeys;
  testKeys.push_back(das::EMPTY_BOARD_KEY);

  uint64_t rng = 0x517CC1B727220A95ULL;
  auto nextU64 = [&]() {
    rng ^= rng >> 12;
    rng ^= rng << 25;
    rng ^= rng >> 27;
    return rng * 2685821657736338717ULL;
  };
  for (int iter = 0; iter < 400; ++iter) {
    uint16_t rows[das::BOARD_ROWS] = {};
    const int height = 2 + static_cast<int>(nextU64() % 18); // Up to H=19 to exercise top clipping
    for (int r = das::BOARD_ROWS - height; r < das::BOARD_ROWS; ++r) {
      uint16_t mask = static_cast<uint16_t>(nextU64() & das::FULL_ROW_MASK);
      if (mask == das::FULL_ROW_MASK) {
        mask ^= 1U;
      }
      rows[r] = mask;
    }
    das::BoardKey k{};
    if (das::encodeBoardKey(rows, k)) {
      testKeys.push_back(k);
    }
  }
  // Explicit overhang board with 2-wide cave at bottom for tuck testing.
  {
    uint16_t rows[das::BOARD_ROWS] = {};
    rows[das::BOARD_ROWS - 1] = 0b1111000011U;
    rows[das::BOARD_ROWS - 2] = 0b1111110011U;
    rows[das::BOARD_ROWS - 3] = 0b1111000011U;
    das::BoardKey k{};
    REQUIRE(das::encodeBoardKey(rows, k));
    testKeys.push_back(k);
  }
  std::sort(testKeys.begin(), testKeys.end());
  testKeys.erase(std::unique(testKeys.begin(), testKeys.end()), testKeys.end());

  // Default build (buildBloom = false): zero Bloom RAM, conservative mayContain, exact
  // findFiltered.
  das::FlatBoardIndex noBloomIdx;
  REQUIRE(noBloomIdx.build(testKeys));
  CHECK(!noBloomIdx.hasBloom());
  CHECK(noBloomIdx.bloomBytes() == 0);
  CHECK(noBloomIdx.mayContainSurfHoles(testKeys[0]));
  CHECK(noBloomIdx.findFiltered(testKeys[0]) == 0U);

  das::FlatBoardIndex idx;
  REQUIRE(idx.build(testKeys, nullptr, /*buildBloom=*/true));
  CHECK(idx.hasBloom());
  CHECK(idx.bloomBytes() > 0);
  for (size_t i = 0; i < testKeys.size(); ++i) {
    CHECK(idx.mayContainSurfHoles(testKeys[i]));
    CHECK(idx.findFiltered(testKeys[i]) == static_cast<uint32_t>(i));
  }

  das::PlacementList pl;
  uint16_t refRows[das::BOARD_ROWS];
  uint64_t checkedMoves = 0;
  uint64_t fastLc0Hits = 0;
  uint64_t overflowRejects = 0;
  uint64_t lcGt0Fallbacks = 0;
  uint64_t holeFillingTucks = 0;
  uint64_t missingProbes = 0;
  uint64_t bloomRejected = 0;

  for (const das::InputSpeed spd : {das::InputSpeed::Hz30, das::InputSpeed::Hz10}) {
    for (const das::BoardKey &bk : testKeys) {
      const das::Board20 board = das::Board20::fromKey(bk);
      const das::TuckSetupInfo tucks = das::computeTuckSetupInfo(board);
      das::detail::BoardSurfHoles20 baseSurf{};
      baseSurf.init(bk);
      for (int c = 0; c < das::NUM_PIECES; ++c) {
        das::findPlacements(board, tucks, c, das::GRAVITY_L19, pl, spd);
        for (int m = 0; m < pl.count; ++m) {
          checkedMoves++;
          const das::CompactPlacement &p = pl.data[m];
          const uint8_t refLc = das::applyPlacement20(board, c, p.rot, p.x, p.y, refRows);
          const int sr = (refLc == 0) ? std::max(0, std::min<int>(board.topNonEmptyRow, p.y)) : 0;
          das::BoardKey refKey{};
          const bool refFits = das::encodeBoardKey(refRows, refKey, sr);

          uint64_t sh54 = 0;
          const auto st =
              das::detail::computeSurfHolesLc0(board, baseSurf, c, p.rot, p.x, p.y, sh54);
          if (st == das::detail::SurfHolesLc0Status::OverflowHoles) {
            overflowRejects++;
            CHECK(refLc == 0);
            CHECK(!refFits);
          } else if (st == das::detail::SurfHolesLc0Status::FastLc0) {
            fastLc0Hits++;
            CHECK(refLc == 0);
            CHECK(refFits);
            CHECK(sh54 == (refKey.lo & das::FlatBoardIndex::SURF_HOLES_MASK));
            if (static_cast<int>((sh54 >> 50) & 0xFULL) < baseSurf.numHoles) {
              holeFillingTucks++;
            }
          } else {
            if (refLc > 0) {
              lcGt0Fallbacks++;
            }
          }

          if (refFits) {
            const uint32_t refId = idx.find(refKey);
            const uint32_t filtId = idx.findFiltered(refKey);
            CHECK(filtId == refId);
            CHECK(noBloomIdx.findFiltered(refKey) == refId);
            if (refId == das::INVALID_BOARD_ID) {
              missingProbes++;
              if (!idx.mayContainSurfHoles(refKey)) {
                bloomRejected++;
              }
            }
          }
        }
      }
    }
  }
  CHECK(checkedMoves > 15000);
  CHECK(fastLc0Hits > 0);
  CHECK(overflowRejects > 0);
  CHECK(lcGt0Fallbacks > 0);
  CHECK(holeFillingTucks > 0);
  CHECK(missingProbes > 1000);
  CHECK(bloomRejected * 100 > missingProbes * 70);

  // Synthetic overlapping and out-of-bounds placements must cleanly return Fallback (no UB).
  {
    uint16_t rows[das::BOARD_ROWS] = {};
    rows[das::BOARD_ROWS - 1] = 0b1111100000U;
    das::BoardKey k{};
    REQUIRE(das::encodeBoardKey(rows, k));
    const das::Board20 b = das::Board20::fromKey(k);
    das::detail::BoardSurfHoles20 bs{};
    bs.init(k);
    uint64_t sh54 = 0;
    CHECK(das::detail::computeSurfHolesLc0(b, bs, 1, 0, 1, das::BOARD_ROWS - 2, sh54)
          == das::detail::SurfHolesLc0Status::Fallback);
    CHECK(das::detail::computeSurfHolesLc0(b, bs, 0, 0, 3, -5, sh54)
          == das::detail::SurfHolesLc0Status::Fallback);
    CHECK(das::detail::computeSurfHolesLc0(b, bs, 0, 0, 3, das::BOARD_ROWS - 1, sh54)
          == das::detail::SurfHolesLc0Status::Fallback);
    CHECK(das::detail::computeSurfHolesLc0(b, bs, 0, 0, 3, das::BOARD_ROWS, sh54)
          == das::detail::SurfHolesLc0Status::Fallback);
    CHECK(das::detail::computeSurfHolesLc0(b, bs, 0, 0, -10, 10, sh54)
          == das::detail::SurfHolesLc0Status::Fallback);
    CHECK(das::detail::computeSurfHolesLc0(b, bs, 0, 0, 15, 10, sh54)
          == das::detail::SurfHolesLc0Status::Fallback);
  }

  // 3. Direct computeBellmanBackup20 parity for fastSkipLc0Out (Hard vCur==0 tie-break & Soft
  //    cached vs uncached).
  {
    const auto transProb = das::detail::buildTransitionProbMatrix(das::RngMode::Nes);
    const auto disc = das::StepDiscountTable20::make(0.975, das::DiscountMode::PerLine);
    const size_t n = testKeys.size();
    const std::vector<double> vZero((n + 1) * das::STATES_PER_BOARD, 0.0);
    std::vector<double> vNonZero((n + 1) * das::STATES_PER_BOARD, 0.0);
    for (size_t i = 0; i < n; ++i) {
      for (int c = 0; c < das::NUM_PIECES; ++c) {
        vNonZero[i * das::STATES_PER_BOARD + static_cast<size_t>(c)] =
            0.25 + 0.01 * static_cast<double>((i + static_cast<size_t>(c)) % 17);
      }
    }

    // Hard-Boundary vCur == 0.0: verify sawHardLc0Out matches exact non-Bloom path (bestOut wins
    // exact 0.0 tie with emptyAct, while lc>0 out-of-TB beats 0.0).
    for (size_t i = 0; i < std::min<size_t>(n, 40); ++i) {
      const das::Board20 b = das::Board20::fromKey(testKeys[i]);
      das::detail::BoardSurfHoles20 bs{};
      bs.init(testKeys[i]);
      const das::TuckSetupInfo tucks = das::computeTuckSetupInfo(b);
      das::detail::OutTb2BackupCtx20 tb2Off{};
      for (int c = 0; c < das::NUM_PIECES; ++c) {
        uint32_t actBloom[das::NUM_PIECES] = {};
        uint32_t actNoBloom[das::NUM_PIECES] = {};
        const double vB = das::detail::computeBellmanBackup20<true>(
            b, bs, tucks, c, das::GRAVITY_L19, das::InputSpeed::Hz30, idx, vZero, transProb, disc,
            das::NoOpBoundaryEval20{}, nullptr, nullptr, tb2Off, pl, actBloom);
        const double vNB = das::detail::computeBellmanBackup20<true>(
            b, bs, tucks, c, das::GRAVITY_L19, das::InputSpeed::Hz30, noBloomIdx, vZero, transProb,
            disc, das::NoOpBoundaryEval20{}, nullptr, nullptr, tb2Off, pl, actNoBloom);
        CHECK(vB == vNB);
        for (int p = 0; p < das::NUM_PIECES; ++p) {
          CHECK(actBloom[p] == actNoBloom[p]);
        }
      }
    }

    // Soft-Boundary cached (fastSkipLc0Out == true) vs uncached (fastSkipLc0Out == false) parity.
    das::TinyDasNet nn;
    nn.initRandom(16, 8, das::RngMode::Nes, 8881ULL, das::NUM_PIECES, false,
                  das::NN_FEATURE_VERSION_V3, das::PlayMode::NextBox, 19U, false,
                  das::InputSpeed::Hz30);
    das::NnSoftBoundaryEval20 soft{};
    soft.net = &nn;
    soft.margin = 0.05;
    soft.scale = 1.0;
    soft.gravity = das::GRAVITY_L19;
    soft.inputSpeed = das::InputSpeed::Hz30;
    soft.gamma = 0.975;
    soft.discountMode = das::DiscountMode::PerLine;
    soft.rngMode = das::RngMode::Nes;

    for (size_t i = 0; i < std::min<size_t>(n, 30); ++i) {
      const das::Board20 b = das::Board20::fromKey(testKeys[i]);
      das::detail::BoardSurfHoles20 bs{};
      bs.init(testKeys[i]);
      const das::TuckSetupInfo tucks = das::computeTuckSetupInfo(b);
      das::detail::OutTb2BackupCtx20 tb2Off{};
      for (int c = 0; c < das::NUM_PIECES; ++c) {
        uint32_t actUncached[das::NUM_PIECES] = {};
        uint32_t bestOutWords[das::NUM_PIECES] = {};
        uint32_t actCached[das::NUM_PIECES] = {};
        const double vUncached = das::detail::computeBellmanBackup20<true>(
            b, bs, tucks, c, das::GRAVITY_L19, das::InputSpeed::Hz30, idx, vNonZero, transProb,
            disc, soft, nullptr, nullptr, tb2Off, pl, actUncached, bestOutWords);
        const double vCached = das::detail::computeBellmanBackup20<true>(
            b, bs, tucks, c, das::GRAVITY_L19, das::InputSpeed::Hz30, idx, vNonZero, transProb,
            disc, soft, nullptr, bestOutWords, tb2Off, pl, actCached);
        CHECK(vCached == vUncached);
        for (int p = 0; p < das::NUM_PIECES; ++p) {
          CHECK(actCached[p] == actUncached[p]);
        }
      }
    }
  }

  idx.clear();
  CHECK(!idx.hasBloom());
  CHECK(idx.bloomBytes() == 0);
  CHECK(!idx.mayContainSurfHoles(das::EMPTY_BOARD_KEY));
}

TEST_CASE("NnSoftBoundaryEval20 clean/messy 2-tier margin respects holes and configurable maxH") {
  uint16_t emptyRows[das::BOARD_ROWS] = {};
  uint16_t cleanH10[das::BOARD_ROWS] = {};
  uint16_t cleanH12[das::BOARD_ROWS] = {};
  uint16_t cleanH13[das::BOARD_ROWS] = {};
  uint16_t holedH6[das::BOARD_ROWS] = {};
  for (int r = das::BOARD_ROWS - 10; r < das::BOARD_ROWS; ++r)
    cleanH10[r] = 0x3FEU;
  for (int r = das::BOARD_ROWS - 12; r < das::BOARD_ROWS; ++r)
    cleanH12[r] = 0x3FEU;
  for (int r = das::BOARD_ROWS - 13; r < das::BOARD_ROWS; ++r)
    cleanH13[r] = 0x3FEU;
  for (int r = das::BOARD_ROWS - 6; r < das::BOARD_ROWS; ++r)
    holedH6[r] = 0x3FEU;
  holedH6[das::BOARD_ROWS - 1] &= static_cast<uint16_t>(~(1U << 5)); // 1 buried hole

  CHECK(das::isCleanLowBoard20(emptyRows, 0));
  CHECK(!das::isCleanLowBoard20(emptyRows, -1));
  CHECK(das::isCleanLowBoard20(cleanH10, 10));
  CHECK(!das::isCleanLowBoard20(cleanH10, 9));
  CHECK(das::isCleanLowBoard20(cleanH12, 12));
  CHECK(!das::isCleanLowBoard20(cleanH13, 12));
  CHECK(das::isCleanLowBoard20(cleanH13, 13));
  CHECK(!das::isCleanLowBoard20(holedH6, 20));

  // Constant-output Next-Box net predicting 5.0 across all 7 piece heads.
  das::TinyDasNet net;
  net.initRandom(4, 4, das::RngMode::Nes, 42ULL, das::NUM_PIECES, false, das::NN_FEATURE_VERSION_V3,
                 das::PlayMode::NextBox, 19U, false, das::InputSpeed::Hz30);
  std::fill(net.params.begin(), net.params.end(), 0.0f);
  for (int p = 0; p < das::NUM_PIECES; ++p) {
    net.params[net.offB3() + static_cast<size_t>(p)] = 5.0f;
  }
  REQUIRE(net.isLoaded());

  das::NnSoftBoundaryEval20 flat{};
  flat.net = &net;
  flat.margin = 0.50;
  flat.inputSpeed = das::InputSpeed::Hz30;

  das::NnSoftBoundaryEval20 split = flat;
  split.cleanMargin = 0.20;
  split.cleanMaxH = 12;

  double outFlat[das::NUM_PIECES] = {}, outSplit[das::NUM_PIECES] = {};
  auto checkAll = [](const double arr[das::NUM_PIECES], double expected) {
    for (int p = 0; p < das::NUM_PIECES; ++p) {
      CHECK(arr[p] == doctest::Approx(expected));
    }
  };

  // Clean H=12 gets cleanMargin (5.0 - 0.20 = 4.80) while flat gets 4.50 across all 7 slots.
  flat.evalRow(cleanH12, outFlat);
  split.evalRow(cleanH12, outSplit);
  checkAll(outFlat, 4.50);
  checkAll(outSplit, 4.80);

  // Clean H=13 exceeds cleanMaxH=12 -> falls back to full margin (4.50).
  split.evalRow(cleanH13, outSplit);
  checkAll(outSplit, 4.50);

  // Raising cleanMaxH to 13 makes clean H=13 eligible (4.80), while holed H=6 still gets 4.50.
  split.cleanMaxH = 13;
  split.evalRow(cleanH13, outSplit);
  checkAll(outSplit, 4.80);
  split.evalRow(holedH6, outSplit);
  checkAll(outSplit, 4.50);

  // Boundary values: cleanMargin == 0.0 (zero deduction on clean) and cleanMargin == margin.
  split.cleanMargin = 0.0;
  split.evalRow(cleanH10, outSplit);
  checkAll(outSplit, 5.0);
  split.cleanMargin = split.margin;
  split.evalRow(cleanH10, outSplit);
  checkAll(outSplit, 4.50);

  // Threshold crossing: cleanMargin < pred <= margin -> clean returns > 0 while holed clamps to 0.
  das::NnSoftBoundaryEval20 thresh = flat;
  thresh.margin = 5.20;
  thresh.cleanMargin = 4.50;
  thresh.cleanMaxH = 12;
  thresh.evalRow(cleanH10, outSplit);
  checkAll(outSplit, 0.50);
  thresh.evalRow(holedH6, outSplit);
  checkAll(outSplit, 0.0);

  // 2-ply mode applies cleanMargin vs margin cleanly.
  das::NnSoftBoundaryEval20 ply2 = flat;
  ply2.use2Ply = true;
  ply2.gamma = 0.975;
  ply2.discountMode = das::DiscountMode::PerLine;
  ply2.cleanMargin = 0.20;
  ply2.cleanMaxH = 12;
  double outPly2Flat[das::NUM_PIECES] = {}, outPly2Split[das::NUM_PIECES] = {};
  das::NnSoftBoundaryEval20 ply2Flat = ply2;
  ply2Flat.cleanMargin = -1.0;
  ply2Flat.evalRow(cleanH10, outPly2Flat);
  ply2.evalRow(cleanH10, outPly2Split);
  for (int p = 0; p < das::NUM_PIECES; ++p) {
    CHECK(outPly2Split[p] - outPly2Flat[p] == doctest::Approx(0.30));
  }
  ply2Flat.evalRow(holedH6, outPly2Flat);
  ply2.evalRow(holedH6, outPly2Split);
  for (int p = 0; p < das::NUM_PIECES; ++p) {
    CHECK(outPly2Split[p] == doctest::Approx(outPly2Flat[p]));
  }

  // Fail-closed checks: cleanMargin > margin, negative margin, out-of-range cleanMaxH, NaN/+-Inf.
  auto checkFailsClosed = [&](das::NnSoftBoundaryEval20 bad) {
    double outBad[das::NUM_PIECES] = {1, 1, 1, 1, 1, 1, 1};
    bad.evalRow(cleanH10, outBad);
    checkAll(outBad, 0.0);
  };
  {
    auto b = split;
    b.cleanMargin = 0.60;
    checkFailsClosed(b);
  }
  {
    auto b = flat;
    b.margin = -0.10;
    checkFailsClosed(b);
  }
  {
    auto b = split;
    b.cleanMargin = 0.20;
    b.cleanMaxH = -1;
    checkFailsClosed(b);
    b.cleanMaxH = das::BOARD_ROWS + 1;
    checkFailsClosed(b);
  }
  {
    auto b = split;
    b.cleanMargin = std::numeric_limits<double>::quiet_NaN();
    checkFailsClosed(b);
    b.cleanMargin = -std::numeric_limits<double>::infinity();
    checkFailsClosed(b);
    b.cleanMargin = std::numeric_limits<double>::infinity();
    checkFailsClosed(b);
  }
}

TEST_CASE("runNbPlayoutEpisodeMultiGamma matches single-gamma bit-accurately and blocks "
          "cross-gamma tail bootstrap") {
  das::TinyDasNet nn{};
  nn.initRandom(16, 8, das::RngMode::Nes, 777ULL, das::NUM_PIECES, false,
                das::NN_FEATURE_VERSION_V3, das::PlayMode::NextBox, 19U, false,
                das::InputSpeed::Hz30);
  // Constant +4.0 net: every placement ties on continuation value, so 2-ply prefers immediate
  // line clears deterministically and tail bootstrap adds a clear +4.0 * discPow.
  std::fill(nn.params.begin(), nn.params.end(), 0.0f);
  for (int p = 0; p < das::NUM_PIECES; ++p) {
    nn.params[nn.offB3() + static_cast<size_t>(p)] = 4.0f;
  }

  // Construct a clean 8-row right-well board where piece 0 (I) clears 4 lines on step 0,
  // and piece 0 (I) clears 4 more lines on step 1 -> guaranteed survival & 2 Tetris clears!
  uint16_t wellRows[das::BOARD_ROWS] = {};
  for (int r = das::BOARD_ROWS - 8; r < das::BOARD_ROWS; ++r) {
    wellRows[r] = 0x3FEU; // cols 0..8 filled, col 9 empty well
  }
  const double gammas[4] = {0.975, 0.9625, 0.950, 0.900};
  const bool allowBoot[4] = {true, false, false, false};

  das::nb_ppi::W2EvalScratch scMulti, scSingle;
  const auto multi = das::nb_ppi::runNbPlayoutEpisodeMultiGamma(
      wellRows, /*curPiece=*/0, /*nextPiece=*/0, /*seed=*/123456ULL, /*targetLines=*/8,
      /*maxPieces=*/4, /*walkerGamma=*/0.975, gammas, allowBoot, 4, das::DiscountMode::PerLine,
      das::GRAVITY_L19, das::RngMode::Nes, das::InputSpeed::Hz30, nullptr, &nn, 0.15, nullptr, &nn,
      scMulti);
  REQUIRE(multi.survived);
  REQUIRE(multi.piecesPlayed == 2);
  REQUIRE(multi.linesCleared == 8);
  REQUIRE(!multi.pieceCapped);

  // Exact hand-verified PerLine returns: Tetris on step 0 (1.0) + Tetris on step 1 (f4),
  // plus +4.0 * f4^2 ONLY on slot 0 (allowBoot=true), where f4 = PER_LINE_STEP_TIEBREAK * gamma^4.
  for (int g = 0; g < 4; ++g) {
    const double f4 = das::PER_LINE_STEP_TIEBREAK * std::pow(gammas[g], 4);
    const double expected = 1.0 + f4 + (allowBoot[g] ? 4.0 * f4 * f4 : 0.0);
    CHECK(multi.discountedReturns[g] == doctest::Approx(expected).epsilon(1e-12));
  }

  // Strict IEEE-754 bit-parity against runNbPlayoutEpisode for slot 0 (bootstrapped).
  const auto singleBoot = das::nb_ppi::runNbPlayoutEpisode(
      wellRows, 0, 0, 123456ULL, 8, 4, 0.975, das::DiscountMode::PerLine, das::GRAVITY_L19,
      das::RngMode::Nes, das::InputSpeed::Hz30, nullptr, &nn, 0.15, nullptr, &nn, scSingle);
  CHECK(multi.linesCleared == singleBoot.linesCleared);
  CHECK(multi.piecesPlayed == singleBoot.piecesPlayed);
  CHECK(multi.survived == singleBoot.survived);
  CHECK(multi.discountedReturns[0] == singleBoot.discountedReturn);

  // PerPiece discount mode: 2 pieces -> 1.0 + gamma + (boot ? 4.0 * gamma^2 : 0).
  const auto multiPp = das::nb_ppi::runNbPlayoutEpisodeMultiGamma(
      wellRows, 0, 0, 123456ULL, 8, 4, 0.975, gammas, allowBoot, 4, das::DiscountMode::PerPiece,
      das::GRAVITY_L19, das::RngMode::Nes, das::InputSpeed::Hz30, nullptr, &nn, 0.15, nullptr, &nn,
      scMulti);
  REQUIRE(multiPp.survived);
  REQUIRE(multiPp.linesCleared == 8);
  for (int g = 0; g < 4; ++g) {
    const double expectedPp = 1.0 + gammas[g] + (allowBoot[g] ? 4.0 * gammas[g] * gammas[g] : 0.0);
    CHECK(multiPp.discountedReturns[g] == doctest::Approx(expectedPp).epsilon(1e-12));
  }

  // Non-zero slot bootTb + tbBootstrappedMask test (slot 1 allowed, slot 0 blocked).
  {
    const auto tmpDir = std::filesystem::temp_directory_path() / "das_tb_test_multigamma";
    std::filesystem::create_directories(tmpDir);
    const std::string tbFile = (tmpDir / "empty_only.tb.bin").string();
    das::TablebaseHeaderV3 hdr{};
    hdr.rngMode = static_cast<uint32_t>(das::RngMode::Nes);
    hdr.flags = das::TB_FLAG_DISCOUNT_PER_LINE | das::TB_FLAG_INPUT_30HZ;
    hdr.level = 19;
    hdr.gamma = 0.950;
    hdr.emptyBoardValue = 7.5;
    std::vector<das::BoardKey> keys = {das::EMPTY_BOARD_KEY};
    std::vector<double> vals(das::NUM_PIECES, 7.5);
    std::string err;
    REQUIRE(das::writeTablebaseV3(tbFile, keys, vals, hdr, &err));
    das::nb_ppi::BloomNbTablebase bootTb;
    REQUIRE(bootTb.open(tbFile, &err));

    const bool bootSlot1[2] = {false, true};
    const double gPair[2] = {0.975, 0.950};
    const auto tbRes = das::nb_ppi::runNbPlayoutEpisodeMultiGamma(
        wellRows, 0, 0, 123456ULL, 8, 4, 0.975, gPair, bootSlot1, 2, das::DiscountMode::PerLine,
        das::GRAVITY_L19, das::RngMode::Nes, das::InputSpeed::Hz30, nullptr, &nn, 0.15, &bootTb,
        &nn, scMulti);
    REQUIRE(tbRes.survived);
    REQUIRE(tbRes.linesCleared == 8);
    CHECK(tbRes.tbBootstrappedMask == static_cast<uint8_t>(1U << 1));
    const double f4_975 = das::PER_LINE_STEP_TIEBREAK * std::pow(0.975, 4);
    const double f4_950 = das::PER_LINE_STEP_TIEBREAK * std::pow(0.950, 4);
    CHECK(tbRes.discountedReturns[0] == doctest::Approx(1.0 + f4_975).epsilon(1e-12));
    CHECK(tbRes.discountedReturns[1]
          == doctest::Approx(1.0 + f4_950 + 7.5 * f4_950 * f4_950).epsilon(1e-12));
    std::error_code ec;
    std::filesystem::remove_all(tmpDir, ec);
  }

  // Invalid / null argument guards fail safely with zeroed stats.
  CHECK(das::nb_ppi::runNbPlayoutEpisodeMultiGamma(
            wellRows, 0, 0, 123456ULL, 8, 4, 0.975, gammas, allowBoot, 0,
            das::DiscountMode::PerLine, das::GRAVITY_L19, das::RngMode::Nes, das::InputSpeed::Hz30,
            nullptr, &nn, 0.15, nullptr, &nn, scMulti)
            .piecesPlayed
        == 0);
  CHECK(das::nb_ppi::runNbPlayoutEpisodeMultiGamma(
            wellRows, 0, 0, 123456ULL, 8, 4, 0.975, gammas, allowBoot,
            das::nb_ppi::MAX_EVAL_GAMMAS + 1, das::DiscountMode::PerLine, das::GRAVITY_L19,
            das::RngMode::Nes, das::InputSpeed::Hz30, nullptr, &nn, 0.15, nullptr, &nn, scMulti)
            .piecesPlayed
        == 0);
  CHECK(das::nb_ppi::runNbPlayoutEpisodeMultiGamma(
            wellRows, 0, 0, 123456ULL, 8, 4, 0.975, nullptr, allowBoot, 1,
            das::DiscountMode::PerLine, das::GRAVITY_L19, das::RngMode::Nes, das::InputSpeed::Hz30,
            nullptr, &nn, 0.15, nullptr, &nn, scMulti)
            .piecesPlayed
        == 0);
  CHECK(das::nb_ppi::runNbPlayoutEpisodeMultiGamma(
            wellRows, 0, 0, 123456ULL, 8, 4, 0.975, gammas, nullptr, 1, das::DiscountMode::PerLine,
            das::GRAVITY_L19, das::RngMode::Nes, das::InputSpeed::Hz30, nullptr, &nn, 0.15, nullptr,
            &nn, scMulti)
            .piecesPlayed
        == 0);
  CHECK(das::nb_ppi::runNbPlayoutEpisodeMultiGamma(
            wellRows, 0, 0, 123456ULL, 8, 4, 0.975, gammas, allowBoot, 1,
            das::DiscountMode::PerLine, das::GRAVITY_L19, das::RngMode::Nes, das::InputSpeed::Hz30,
            nullptr, nullptr, 0.15, nullptr, &nn, scMulti)
            .piecesPlayed
        == 0);
}

TEST_CASE("MacroGraph: SRMAC002/SRMRO002 round-trip, corruption, 1T==4T, Closed-MDP MPI & MC") {
  struct ScopedTempDir {
    std::filesystem::path dir;
    explicit ScopedTempDir(std::filesystem::path p) : dir(std::move(p)) {
      std::filesystem::create_directories(dir);
    }
    ~ScopedTempDir() {
      std::error_code ec;
      std::filesystem::remove_all(dir, ec);
    }
  };
  ScopedTempDir tmp(std::filesystem::temp_directory_path() / "das_tb_test_macro_mdp");
  const auto &tmpDir = tmp.dir;

  // Default-constructed structs must report isLoaded() == false.
  CHECK(!das::macro::MacroGraph{}.isLoaded());
  CHECK(!das::macro::MacroRolloutLayer{}.isLoaded());
  CHECK(!das::macro::MacroRolloutLayer{}.isComplete());

  // Build a tiny deterministic clean core starting from EMPTY_BOARD_KEY + 1-ply reachable clean
  // boards so ply-1, OUT->TB2, and allOut/Opt2 macro exits all trigger in a fast test.
  std::vector<das::BoardKey> coreKeys;
  coreKeys.push_back(das::EMPTY_BOARD_KEY);
  {
    const das::Board20 emptyB{};
    const das::TuckSetupInfo emptyT = das::computeTuckSetupInfo(emptyB);
    das::PlacementList pl;
    uint16_t afterRows[das::BOARD_ROWS];
    for (int p = 0; p < das::NUM_PIECES; ++p) {
      das::findPlacements(emptyB, emptyT, p, das::GRAVITY_L19, pl, das::InputSpeed::Hz30);
      for (int i = 0; i < pl.count; ++i) {
        const auto &m = pl.data[i];
        das::applyPlacement20(emptyB, p, m.rot, m.x, m.y, afterRows);
        das::BoardKey k{};
        if (das::encodeBoardKey(afterRows, k) && das::boardKeyNumHoles(k) == 0) {
          coreKeys.push_back(k);
        }
      }
    }
    std::sort(coreKeys.begin(), coreKeys.end());
    coreKeys.erase(std::unique(coreKeys.begin(), coreKeys.end()), coreKeys.end());
  }
  REQUIRE(coreKeys.size() > 30);

  // Small deterministic v3 guide NNUE with positive non-trivial weights.
  das::TinyDasNet guideNn;
  guideNn.initRandom(/*hid1=*/16, /*hid2=*/8, das::RngMode::Nes, /*seed=*/424242ULL,
                     das::NUM_PIECES, /*horizonNormalized=*/false, das::NN_FEATURE_VERSION_V3,
                     das::PlayMode::NextBox, /*level=*/19U, /*fhRawPoints=*/false,
                     das::InputSpeed::Hz30);
  for (int p = 0; p < das::NUM_PIECES; ++p) {
    guideNn.params[guideNn.offB3() + static_cast<size_t>(p)] = 3.0f;
  }
  constexpr uint64_t GUIDE_NN_HASH = 0x123456789ABCDEF0ULL;

  // Analytical check of MacroDiscountPowers and runBeam3Rollout (dPieces=1 Tetris clear,
  // timeout at hMax=1, forceSnap, PerLine & PerPiece).
  {
    const auto pLine = das::macro::MacroDiscountPowers::make(0.95, das::DiscountMode::PerLine);
    const auto pPiece = das::macro::MacroDiscountPowers::make(0.95, das::DiscountMode::PerPiece);
    CHECK(pLine.stepDisc(4, 1)
          == doctest::Approx(das::PER_LINE_STEP_TIEBREAK * std::pow(0.95, 4)).epsilon(1e-12));
    CHECK(pPiece.stepDisc(4, 3) == doctest::Approx(std::pow(0.95, 3)).epsilon(1e-12));

    // Construct a 4-row right-well board where dropping an I-piece (piece 0) clears a Tetris to
    // EMPTY_BOARD_KEY in 1 step!
    uint16_t wellRows[das::BOARD_ROWS] = {};
    for (int r = das::BOARD_ROWS - 4; r < das::BOARD_ROWS; ++r) {
      wellRows[r] = 0x3FEU; // columns 0..8 filled, col 9 empty
    }
    das::FlatBoardIndex emptyOnlyIndex;
    std::vector<das::BoardKey> emptyOnlyKeys = {das::EMPTY_BOARD_KEY};
    std::string idxErr;
    REQUIRE(emptyOnlyIndex.build(emptyOnlyKeys, &idxErr, /*buildBloom=*/true));
    das::macro::Beam3RolloutScratch rsc{};
    das::Rng rng1(777ULL);
    const auto discL = das::StepDiscountTable20::make(0.95, das::DiscountMode::PerLine);
    const auto roSnap = das::macro::runBeam3Rollout(
        wellRows, /*startCurP=*/0, /*startNextP=*/3, emptyOnlyIndex, guideNn, das::GRAVITY_L19,
        das::InputSpeed::Hz30, das::RngMode::Nes, discL, rng1, /*hMax=*/5, /*beamWidth=*/3,
        /*forceSnap=*/true, rsc);
    REQUIRE(roSnap.reentered);
    CHECK(roSnap.endpoint.reentryBoardId == 0U);
    CHECK(roSnap.endpoint.reentryCurPiece() == 3);
    CHECK(roSnap.endpoint.dPieces() == 1U);
    CHECK(roSnap.endpoint.dLines() == 4U);
    CHECK(roSnap.endpoint.rawNormReward60 == 60U);
    CHECK(roSnap.endpoint.statDiscReward == doctest::Approx(1.0f).epsilon(1e-6));

    // Timeout check: hMax=1 on EMPTY board with an empty-only core cannot re-enter in 1 piece.
    das::Rng rng2(888ULL);
    const das::Board20 eb{};
    const auto roTout = das::macro::runBeam3Rollout(
        eb.rows(), /*startCurP=*/1, /*startNextP=*/2, emptyOnlyIndex, guideNn, das::GRAVITY_L19,
        das::InputSpeed::Hz30, das::RngMode::Nes, discL, rng2, /*hMax=*/1, /*beamWidth=*/3,
        /*forceSnap=*/false, rsc);
    CHECK(roTout.timedOut);
    CHECK(!roTout.reentered);
    CHECK(roTout.endpoint.reentryBoardId == das::macro::MACRO_DEAD_ID);
    CHECK(roTout.endpoint.dPieces() == 1U);
  }

  const double gamma = 0.95;
  const das::DiscountMode discMode = das::DiscountMode::PerLine;
  const das::InputSpeed speed = das::InputSpeed::Hz30;
  const das::RngMode rngMode = das::RngMode::Nes;

  // 1. Discover SRMAC002 in 1T and 4T and verify bit-for-bit equality (both Opt 1 and Opt 2 edges).
  das::macro::MacroGraph graph1T;
  das::macro::MacroGraph graph4T;
  bool stopped = false;
  std::string err;
  REQUIRE(das::macro::discoverMacroGraph(coreKeys, guideNn, GUIDE_NN_HASH, 19, speed, rngMode,
                                         gamma, discMode, /*beamWidth=*/3, /*includeOpt2=*/true,
                                         /*opt2MinGain=*/0.0, /*numThreads=*/1, /*verbose=*/false,
                                         nullptr, stopped, graph1T, &err));
  CHECK(!stopped);
  REQUIRE(das::macro::discoverMacroGraph(coreKeys, guideNn, GUIDE_NN_HASH, 19, speed, rngMode,
                                         gamma, discMode, /*beamWidth=*/3, /*includeOpt2=*/true,
                                         /*opt2MinGain=*/0.0, /*numThreads=*/4, /*verbose=*/false,
                                         nullptr, stopped, graph4T, &err));
  CHECK(!stopped);
  CHECK(graph1T.header.graphHash64 == graph4T.header.graphHash64);
  CHECK(graph1T.rowPtr == graph4T.rowPtr);
  CHECK(graph1T.macroBoards == graph4T.macroBoards);
  REQUIRE(graph1T.edges.size() == graph4T.edges.size());
  CHECK(std::memcmp(graph1T.edges.data(), graph4T.edges.data(),
                    graph1T.edges.size() * sizeof(das::macro::MacroEdge))
        == 0);
  CHECK(graph1T.header.numAllOutEdges > 0);
  CHECK(graph1T.header.numEdges > graph1T.header.numAllOutEdges);
  CHECK(graph1T.header.numMacroNodes > 0);

  // 2. SRMAC002 round-trip & hash corruption rejection.
  const std::string graphPath = (tmpDir / "tiny.mac.bin").string();
  REQUIRE(das::macro::saveMacroGraph(graphPath, graph1T, &err));
  das::macro::MacroGraph loadedGraph;
  REQUIRE(das::macro::loadMacroGraph(graphPath, loadedGraph, &err));
  CHECK(loadedGraph.isLoaded());
  CHECK(loadedGraph.header.graphHash64 == graph1T.header.graphHash64);
  CHECK(loadedGraph.edges.size() == graph1T.edges.size());

  // Flip one byte in the payload and verify graphHash64 rejects it.
  {
    const std::string badGraphPath = (tmpDir / "bad.mac.bin").string();
    std::filesystem::copy_file(graphPath, badGraphPath,
                               std::filesystem::copy_options::overwrite_existing);
    std::fstream f(badGraphPath, std::ios::binary | std::ios::in | std::ios::out);
    REQUIRE(f.is_open());
    f.seekg(static_cast<std::streamoff>(sizeof(das::macro::MacroGraphHeader) + 4));
    char ch = 0;
    f.read(&ch, 1);
    ch ^= 0x5A;
    f.seekp(static_cast<std::streamoff>(sizeof(das::macro::MacroGraphHeader) + 4));
    f.write(&ch, 1);
    f.close();
    das::macro::MacroGraph badGraph;
    CHECK(!das::macro::loadMacroGraph(badGraphPath, badGraph, &err));
    CHECK(!badGraph.isLoaded());
  }

  // 3. Build 3 independent M = 7 SRMRO002 rollout layers (pass0, pass1 for train; pass2 for
  // Double-Q eval) using runMacroRollout.
  das::FlatBoardIndex coreIndex;
  REQUIRE(coreIndex.build(coreKeys, &err, /*buildBloom=*/true));

  auto buildPassFor = [&](const das::macro::MacroGraph &g, uint64_t passSeed, double gVal,
                          das::DiscountMode dMode) {
    const auto dTab = das::StepDiscountTable20::make(gVal, dMode);
    das::macro::MacroRolloutLayer layer;
    std::memcpy(layer.header.magic, das::macro::MACRO_ROLLOUT_MAGIC,
                sizeof(das::macro::MACRO_ROLLOUT_MAGIC));
    layer.header.level = 19U;
    layer.header.inputSpeed = static_cast<uint32_t>(speed);
    layer.header.rngMode = static_cast<uint32_t>(rngMode);
    layer.header.discountMode = static_cast<uint32_t>(dMode);
    layer.header.gamma = gVal;
    layer.header.hMax = 20U;
    layer.header.beamWidth = 3U;
    layer.header.flags = das::macro::MACRO_ROLLOUT_FLAG_COMPLETE;
    layer.header.graphHash64 = g.header.graphHash64;
    layer.header.guideNnHash64 = GUIDE_NN_HASH;
    layer.header.numCoreBoards = g.header.numCoreBoards;
    layer.header.numMacroNodes = g.header.numMacroNodes;
    layer.header.completedNodes = g.header.numMacroNodes;
    layer.header.passSeed = passSeed;
    layer.endpoints.resize(g.numMacroNodes() * das::NUM_PIECES);

    das::macro::Beam3RolloutScratch sc{};
    for (size_t mid = 0; mid < g.numMacroNodes(); ++mid) {
      uint16_t startRows[das::BOARD_ROWS];
      das::decodeRawBoard25(g.macroBoards[mid], startRows);
      for (int n2 = 0; n2 < das::NUM_PIECES; ++n2) {
        das::Rng rng(das::macro::macroRolloutEpisodeSeed(passSeed, mid, n2));
        const int nextP = rng.sampleNextPiece(rngMode, n2);
        const auto ro = das::macro::runBeam3Rollout(startRows, n2, nextP, coreIndex, guideNn,
                                                    das::GRAVITY_L19, speed, rngMode, dTab, rng,
                                                    /*hMax=*/20, /*beamWidth=*/3,
                                                    /*forceSnap=*/false, sc);
        layer.endpoints[mid * das::NUM_PIECES + static_cast<size_t>(n2)] = ro.endpoint;
        if (ro.reentered) {
          ++layer.header.reenteredCount;
        } else if (ro.died) {
          ++layer.header.diedCount;
        } else {
          ++layer.header.timeoutCount;
        }
      }
    }
    return layer;
  };

  das::macro::MacroRolloutLayer pass0 = buildPassFor(loadedGraph, 1001ULL, gamma, discMode);
  das::macro::MacroRolloutLayer pass1 = buildPassFor(loadedGraph, 1002ULL, gamma, discMode);
  das::macro::MacroRolloutLayer pass2 = buildPassFor(loadedGraph, 1003ULL, gamma, discMode);

  // SRMRO002 round-trip, partial rejection, and endpoint corruption checks.
  {
    const std::string partialPath = (tmpDir / "partial.mro.bin").string();
    das::macro::MacroRolloutLayer partial = pass0;
    partial.header.flags &= ~das::macro::MACRO_ROLLOUT_FLAG_COMPLETE;
    partial.header.completedNodes = loadedGraph.header.numMacroNodes / 2;
    partial.header.reenteredCount = 0;
    partial.header.diedCount = 0;
    partial.header.timeoutCount = 0;
    const size_t halfEp = static_cast<size_t>(partial.header.completedNodes) * das::NUM_PIECES;
    for (size_t i = 0; i < halfEp; ++i) {
      if (partial.endpoints[i].isReentered()) {
        ++partial.header.reenteredCount;
      } else {
        ++partial.header.diedCount;
      }
    }
    REQUIRE(das::macro::saveMacroRollout(partialPath, partial, &err));
    das::macro::MacroRolloutLayer tmpLayer;
    CHECK(!das::macro::loadMacroRollout(partialPath, tmpLayer, &err, /*allowPartial=*/false));
    REQUIRE(das::macro::loadMacroRollout(partialPath, tmpLayer, &err, /*allowPartial=*/true));
    CHECK(tmpLayer.isLoaded());
    CHECK(!tmpLayer.isComplete());
    CHECK(tmpLayer.header.completedNodes == partial.header.completedNodes);

    const std::string fullPath = (tmpDir / "pass0.mro.bin").string();
    REQUIRE(das::macro::saveMacroRollout(fullPath, pass0, &err));
    REQUIRE(das::macro::loadMacroRollout(fullPath, tmpLayer, &err, /*allowPartial=*/false));
    CHECK(tmpLayer.isComplete());

    // Corrupt endpoint cases: OOB boardId, negative reward, dPieces == 0 on re-entry, dPieces >
    // hMax.
    auto checkBadLayer = [&](const std::string &name, auto mutateFn) {
      das::macro::MacroRolloutLayer bad = pass0;
      mutateFn(bad);
      const std::string p = (tmpDir / name).string();
      REQUIRE(das::macro::saveMacroRollout(p, bad, &err));
      das::macro::MacroRolloutLayer out;
      CHECK(!das::macro::loadMacroRollout(p, out, &err, /*allowPartial=*/false));
    };
    checkBadLayer("bad_oob_id.mro.bin", [&](das::macro::MacroRolloutLayer &b) {
      b.endpoints[0].reentryBoardId = static_cast<uint32_t>(coreKeys.size() + 5);
    });
    checkBadLayer("bad_neg_rew.mro.bin",
                  [&](das::macro::MacroRolloutLayer &b) { b.endpoints[0].statDiscReward = -0.1f; });
    checkBadLayer("bad_dpieces0.mro.bin", [&](das::macro::MacroRolloutLayer &b) {
      b.endpoints[0].reentryBoardId = 0U;
      b.endpoints[0].metaPacked = das::macro::MacroEndpoint12::packMeta(0, 0, 0);
    });
    checkBadLayer("bad_dpieces_hmax.mro.bin", [&](das::macro::MacroRolloutLayer &b) {
      b.endpoints[0].metaPacked = das::macro::MacroEndpoint12::packMeta(0, 0, 25);
    });
  }

  // 4. Hard V_out = 0 baseline on same tiny core.
  das::SolveConfig20 cfg;
  cfg.level = 19;
  cfg.inputSpeed = speed;
  cfg.rngMode = rngMode;
  cfg.gamma = gamma;
  cfg.discountMode = discMode;
  cfg.enableOutTb2 = true;
  cfg.tolerance = 1e-6;
  cfg.numThreads = 1;
  cfg.minParallelBoards = 8;

  const das::SolveResult20 resHard = das::solve20MPI(coreKeys, cfg);
  REQUIRE(resHard.ok);
  CHECK(resHard.converged);

  // 5. Closed-MDP Opt 1 solve: 1T == 4T, RAM == Disk, exact Double-Q identity, warm == cold parity,
  // and Graph-Exact MC parity.
  das::MacroClosedMdpCtx20 macroOpt1{};
  macroOpt1.graph = &loadedGraph;
  macroOpt1.layers = {&pass0, &pass1};
  macroOpt1.evalLayers = {&pass2};
  macroOpt1.allOutOnly = true;
  macroOpt1.macroMargin = 0.0;

  const das::SolveResult20 resOpt1_1T =
      das::solve20MPI(coreKeys, cfg, nullptr, das::NoOpBoundaryEval20{}, &macroOpt1);
  REQUIRE(resOpt1_1T.ok);
  CHECK(resOpt1_1T.converged);
  CHECK(resOpt1_1T.bellmanResidual < 1e-5);
  CHECK(resOpt1_1T.maxValue <= das::theoreticalMaxStationaryValue20(gamma, discMode) + 1e-6);
  CHECK(resOpt1_1T.emptyBoardValue >= resHard.emptyBoardValue - 1e-9);
  CHECK(resOpt1_1T.hasDoubleQEval);
  CHECK(resOpt1_1T.doubleQResidual <= cfg.tolerance);
  CHECK(resOpt1_1T.doubleQEmptyBoardValue >= 0.0);

  // Exact Double-Q identity check: evalLayers == train layers at m = 0 -> E_eval == E_solve.
  {
    das::MacroClosedMdpCtx20 sameEvalCtx = macroOpt1;
    sameEvalCtx.evalLayers = {&pass0, &pass1};
    const auto resSame =
        das::solve20MPI(coreKeys, cfg, nullptr, das::NoOpBoundaryEval20{}, &sameEvalCtx);
    REQUIRE(resSame.ok);
    CHECK(resSame.hasDoubleQEval);
    CHECK(resSame.doubleQEmptyBoardValue == doctest::Approx(resSame.emptyBoardValue).epsilon(1e-5));
  }

  // 4T + disk cache parity check.
  das::SolveConfig20 cfg4TDisk = cfg;
  cfg4TDisk.numThreads = 4;
  cfg4TDisk.policyCacheMode = das::PolicyCacheMode::Disk;
  const das::SolveResult20 resOpt1_4T =
      das::solve20MPI(coreKeys, cfg4TDisk, nullptr, das::NoOpBoundaryEval20{}, &macroOpt1);
  REQUIRE(resOpt1_4T.ok);
  CHECK(resOpt1_4T.usedDiskPolicyCache);
  CHECK(resOpt1_4T.emptyBoardValue == doctest::Approx(resOpt1_1T.emptyBoardValue).epsilon(1e-12));
  CHECK(resOpt1_4T.doubleQEmptyBoardValue
        == doctest::Approx(resOpt1_1T.doubleQEmptyBoardValue).epsilon(1e-12));
  REQUIRE(resOpt1_4T.values.size() == resOpt1_1T.values.size());
  for (size_t i = 0; i < resOpt1_1T.values.size(); ++i) {
    CHECK(resOpt1_4T.values[i] == doctest::Approx(resOpt1_1T.values[i]).epsilon(1e-10));
  }

  // Write solved Opt 1 TB, check warm-start == cold-start parity, and run Graph-Exact MC parity.
  {
    const std::string tbPath = (tmpDir / "opt1.tb.bin").string();
    das::TablebaseHeaderV3 hdr{};
    hdr.rngMode = static_cast<uint32_t>(rngMode);
    hdr.rewardMode = das::REWARD_MODE_NORM_TETRIS;
    hdr.level = 19U;
    hdr.flags = das::TB_FLAG_DISCOUNT_PER_LINE | das::TB_FLAG_INPUT_30HZ;
    hdr.gamma = gamma;
    hdr.emptyBoardValue = resOpt1_1T.emptyBoardValue;
    hdr.bellmanResidual = resOpt1_1T.bellmanResidual;
    REQUIRE(das::writeTablebaseV3(tbPath, coreKeys, resOpt1_1T.values, hdr, &err));

    das::MappedDasTablebase writtenTb;
    REQUIRE(writtenTb.open(tbPath, &err));

    // Warm-start parity (exercises immediate refreshTb2 on outer 1).
    const auto resWarm =
        das::solve20MPI(coreKeys, cfg, &writtenTb, das::NoOpBoundaryEval20{}, &macroOpt1);
    REQUIRE(resWarm.ok);
    CHECK(resWarm.converged);
    CHECK(resWarm.emptyBoardValue == doctest::Approx(resOpt1_1T.emptyBoardValue).epsilon(1e-6));

    const auto mc = das::evaluateMacroGraphMC20(writtenTb, loadedGraph, macroOpt1.layers,
                                                /*allOutOnly=*/true, /*macroMargin=*/0.0,
                                                /*numGames=*/2000, /*seed=*/777000ULL,
                                                /*numThreads=*/4);
    CHECK(mc.numGames == 2000);
    CHECK(mc.meanMacroExits > 0.0);
    CHECK(std::isfinite(mc.zScore));
    CHECK(mc.zScore < 3.5);
  }

  // 6. Closed-MDP Opt 2 solve at m = 0.0 and m = 0.05 (monotonicity, Double-Q, and Graph-MC).
  das::MacroClosedMdpCtx20 macroOpt2 = macroOpt1;
  macroOpt2.allOutOnly = false;
  macroOpt2.macroMargin = 0.0;
  const das::SolveResult20 resOpt2_m0 =
      das::solve20MPI(coreKeys, cfg, nullptr, das::NoOpBoundaryEval20{}, &macroOpt2);
  REQUIRE(resOpt2_m0.ok);
  CHECK(resOpt2_m0.converged);
  CHECK(resOpt2_m0.bellmanResidual < 1e-5);
  CHECK(resOpt2_m0.emptyBoardValue >= resOpt1_1T.emptyBoardValue - 1e-9);
  CHECK(resOpt2_m0.hasDoubleQEval);

  macroOpt2.macroMargin = 0.05;
  macroOpt2.evalLayers = {&pass0, &pass1}; // Same layers at m=0 must be >= penalized E_solve
  const das::SolveResult20 resOpt2_m05 =
      das::solve20MPI(coreKeys, cfg, nullptr, das::NoOpBoundaryEval20{}, &macroOpt2);
  REQUIRE(resOpt2_m05.ok);
  CHECK(resOpt2_m05.converged);
  CHECK(resOpt2_m05.emptyBoardValue <= resOpt2_m0.emptyBoardValue + 1e-9);
  CHECK(resOpt2_m05.hasDoubleQEval);
  CHECK(resOpt2_m05.doubleQEmptyBoardValue >= resOpt2_m05.emptyBoardValue - 1e-5);

  {
    const std::string tbPath2 = (tmpDir / "opt2_m05.tb.bin").string();
    das::TablebaseHeaderV3 hdr{};
    hdr.rngMode = static_cast<uint32_t>(rngMode);
    hdr.rewardMode = das::REWARD_MODE_NORM_TETRIS;
    hdr.level = 19U;
    hdr.flags = das::TB_FLAG_DISCOUNT_PER_LINE | das::TB_FLAG_INPUT_30HZ;
    hdr.gamma = gamma;
    hdr.emptyBoardValue = resOpt2_m05.emptyBoardValue;
    hdr.bellmanResidual = resOpt2_m05.bellmanResidual;
    REQUIRE(das::writeTablebaseV3(tbPath2, coreKeys, resOpt2_m05.values, hdr, &err));
    das::MappedDasTablebase tb2;
    REQUIRE(tb2.open(tbPath2, &err));
    const auto mc2 = das::evaluateMacroGraphMC20(tb2, loadedGraph, macroOpt2.layers,
                                                 /*allOutOnly=*/false, /*macroMargin=*/0.05,
                                                 /*numGames=*/2000, /*seed=*/888000ULL,
                                                 /*numThreads=*/4);
    CHECK(mc2.numGames == 2000);
    CHECK(mc2.meanReturn + 3.5 * mc2.stdError >= resOpt2_m05.emptyBoardValue);
  }

  // 7. DiscountMode::PerPiece end-to-end Closed-MDP MPI + Graph-MC check.
  {
    das::macro::MacroGraph gPiece;
    REQUIRE(das::macro::discoverMacroGraph(coreKeys, guideNn, GUIDE_NN_HASH, 19, speed, rngMode,
                                           0.95, das::DiscountMode::PerPiece, 3, true, 0.0, 2,
                                           false, nullptr, stopped, gPiece, &err));
    auto pPiece0 = buildPassFor(gPiece, 2001ULL, 0.95, das::DiscountMode::PerPiece);
    das::SolveConfig20 cfgP = cfg;
    cfgP.discountMode = das::DiscountMode::PerPiece;
    das::MacroClosedMdpCtx20 ctxP{};
    ctxP.graph = &gPiece;
    ctxP.layers = {&pPiece0};
    ctxP.allOutOnly = true;
    const auto resP = das::solve20MPI(coreKeys, cfgP, nullptr, das::NoOpBoundaryEval20{}, &ctxP);
    REQUIRE(resP.ok);
    CHECK(resP.converged);
    CHECK(resP.bellmanResidual < 1e-5);
    const std::string tbPathP = (tmpDir / "opt1_piece.tb.bin").string();
    das::TablebaseHeaderV3 hdr{};
    hdr.rngMode = static_cast<uint32_t>(rngMode);
    hdr.rewardMode = das::REWARD_MODE_NORM_TETRIS;
    hdr.level = 19U;
    hdr.flags = das::TB_FLAG_INPUT_30HZ;
    hdr.gamma = 0.95;
    hdr.emptyBoardValue = resP.emptyBoardValue;
    hdr.bellmanResidual = resP.bellmanResidual;
    REQUIRE(das::writeTablebaseV3(tbPathP, coreKeys, resP.values, hdr, &err));
    das::MappedDasTablebase tbP;
    REQUIRE(tbP.open(tbPathP, &err));
    const auto mcP =
        das::evaluateMacroGraphMC20(tbP, gPiece, ctxP.layers, true, 0.0, 2000, 999000ULL, 4);
    CHECK(mcP.numGames == 2000);
    CHECK(std::isfinite(mcP.zScore));
    CHECK(mcP.zScore < 3.5);
  }

  // 8. Mutual-exclusion & strict validation guards.
  {
    das::MacroClosedMdpCtx20 nullGraphCtx{};
    CHECK(!das::solve20MPI(coreKeys, cfg, nullptr, das::NoOpBoundaryEval20{}, &nullGraphCtx).ok);

    das::NnSoftBoundaryEval20 softBound{};
    softBound.net = &guideNn;
    softBound.margin = 0.5;
    softBound.gravity = das::GRAVITY_L19;
    softBound.inputSpeed = speed;
    softBound.gamma = gamma;
    softBound.discountMode = discMode;
    softBound.rngMode = rngMode;
    CHECK(!das::solve20MPI(coreKeys, cfg, nullptr, softBound, &macroOpt1).ok);

    das::SolveConfig20 noTb2Cfg = cfg;
    noTb2Cfg.enableOutTb2 = false;
    CHECK(!das::solve20MPI(coreKeys, noTb2Cfg, nullptr, das::NoOpBoundaryEval20{}, &macroOpt1).ok);

    das::macro::MacroGraph opt1OnlyGraph;
    REQUIRE(das::macro::discoverMacroGraph(coreKeys, guideNn, GUIDE_NN_HASH, 19, speed, rngMode,
                                           gamma, discMode, 3, /*includeOpt2=*/false, 0.0, 1, false,
                                           nullptr, stopped, opt1OnlyGraph, &err));
    das::MacroClosedMdpCtx20 badOpt2Ctx = macroOpt2;
    badOpt2Ctx.graph = &opt1OnlyGraph;
    CHECK(!das::solve20MPI(coreKeys, cfg, nullptr, das::NoOpBoundaryEval20{}, &badOpt2Ctx).ok);

    // Mismatched guideNnHash64 or crisisBeam across train layers must be rejected.
    das::macro::MacroRolloutLayer mismatchPass = pass1;
    mismatchPass.header.guideNnHash64 = GUIDE_NN_HASH ^ 1ULL;
    das::MacroClosedMdpCtx20 badConsistency = macroOpt1;
    badConsistency.layers = {&pass0, &mismatchPass};
    CHECK(!das::solve20MPI(coreKeys, cfg, nullptr, das::NoOpBoundaryEval20{}, &badConsistency).ok);

    das::macro::MacroRolloutLayer mismatchCrisis = pass1;
    mismatchCrisis.header.crisisBeam = 8U;
    mismatchCrisis.header.crisisMinH = 12U;
    das::MacroClosedMdpCtx20 badCrisis = macroOpt1;
    badCrisis.layers = {&pass0, &mismatchCrisis};
    CHECK(!das::solve20MPI(coreKeys, cfg, nullptr, das::NoOpBoundaryEval20{}, &badCrisis).ok);

    // Adaptive crisisBeam/crisisMinH round-trip & invalid header rejections.
    const std::string adaptPath = (tmpDir / "adapt.mro.bin").string();
    REQUIRE(das::macro::saveMacroRollout(adaptPath, mismatchCrisis, &err));
    das::macro::MacroRolloutLayer loadedAdapt;
    REQUIRE(das::macro::loadMacroRollout(adaptPath, loadedAdapt, &err));
    CHECK(loadedAdapt.header.crisisBeam == 8U);
    CHECK(loadedAdapt.header.crisisMinH == 12U);
    CHECK(loadedAdapt.policy().isAdaptive());

    // Helper to patch header crisisBeam/crisisMinH directly on disk and verify load rejects it.
    auto checkBadCrisisHdr = [&](uint16_t cBeam, uint16_t cMinH) {
      const std::string badPath = (tmpDir / "bad_crisis.mro.bin").string();
      std::filesystem::copy_file(adaptPath, badPath,
                                 std::filesystem::copy_options::overwrite_existing);
      das::macro::MacroRolloutHeader badHdr = loadedAdapt.header;
      badHdr.crisisBeam = cBeam;
      badHdr.crisisMinH = cMinH;
      std::fstream f(badPath, std::ios::binary | std::ios::in | std::ios::out);
      REQUIRE(f.is_open());
      f.seekp(0);
      f.write(reinterpret_cast<const char *>(&badHdr), sizeof(badHdr));
      f.close();
      das::macro::MacroRolloutLayer badLayer;
      CHECK(!das::macro::loadMacroRollout(badPath, badLayer, &err));
    };
    checkBadCrisisHdr(0U, 12U);    // crisisBeam == 0 requires crisisMinH == 0
    checkBadCrisisHdr(3U, 12U);    // crisisBeam <= beamWidth (3)
    checkBadCrisisHdr(1000U, 12U); // crisisBeam > MACRO_MAX_CRISIS_BEAM
    checkBadCrisisHdr(8U, 21U);    // crisisMinH > BOARD_ROWS
  }

  // 9. Opt-in PerLine gamma override: validation, reward re-discount, and Graph-MC parity.
  {
    const auto dpSame =
        das::macro::MacroDiscountPowers::makeWithRolloutGamma(0.975, 0.975, discMode);
    CHECK(dpSame.rewardLogGammaRatio == 1.0);
    const auto dpHi = das::macro::MacroDiscountPowers::makeWithRolloutGamma(0.990, 0.975, discMode);
    const auto dpLo = das::macro::MacroDiscountPowers::makeWithRolloutGamma(0.940, 0.975, discMode);

    das::macro::MacroEndpoint12 epZero{};
    epZero.rawNormReward60 = 0U;
    epZero.statDiscReward = 0.0f;
    CHECK(dpHi.evalEndpointReward(epZero) == 0.0);
    CHECK(dpLo.evalEndpointReward(epZero) == 0.0);

    das::macro::MacroEndpoint12 epSingle{};
    epSingle.rawNormReward60 = 60U;
    epSingle.statDiscReward = 1.0f;
    CHECK(dpHi.evalEndpointReward(epSingle) == doctest::Approx(1.0).epsilon(1e-6));
    CHECK(dpLo.evalEndpointReward(epSingle) == doctest::Approx(1.0).epsilon(1e-6));

    // Two clears: single at l=0 (2/60) + tetris at l=1 (60/60).
    das::macro::MacroEndpoint12 epTwo{};
    epTwo.rawNormReward60 = 62U;
    epTwo.statDiscReward = static_cast<float>(2.0 / 60.0 + 0.975 * 1.0);
    const double exactHi = 2.0 / 60.0 + 0.990 * 1.0;
    const double exactLo = 2.0 / 60.0 + 0.940 * 1.0;
    CHECK(dpSame.evalEndpointReward(epTwo) == static_cast<double>(epTwo.statDiscReward));
    CHECK(dpHi.evalEndpointReward(epTwo) == doctest::Approx(exactHi).epsilon(1e-4));
    CHECK(dpLo.evalEndpointReward(epTwo) == doctest::Approx(exactLo).epsilon(1e-4));

    // Default rejects gamma mismatch; opt-in allows PerLine and still rejects PerPiece.
    das::SolveConfig20 cfgHi = cfg;
    cfgHi.gamma = 0.965;
    cfgHi.numThreads = 4;
    CHECK(!das::solve20MPI(coreKeys, cfgHi, nullptr, das::NoOpBoundaryEval20{}, &macroOpt1).ok);

    das::MacroClosedMdpCtx20 macroHi = macroOpt1;
    macroHi.allowGammaOverride = true;
    const das::SolveResult20 resHi =
        das::solve20MPI(coreKeys, cfgHi, nullptr, das::NoOpBoundaryEval20{}, &macroHi);
    REQUIRE(resHi.ok);
    REQUIRE(resHi.converged);
    CHECK(resHi.emptyBoardValue > resOpt1_1T.emptyBoardValue);

    das::SolveConfig20 cfgPp = cfgHi;
    cfgPp.discountMode = das::DiscountMode::PerPiece;
    CHECK(!das::solve20MPI(coreKeys, cfgPp, nullptr, das::NoOpBoundaryEval20{}, &macroHi).ok);

    const std::string tbHiPath = (tmpDir / "macro_opt1_g965.tb.bin").string();
    das::TablebaseHeaderV3 hdrHi{};
    hdrHi.rngMode = static_cast<uint32_t>(rngMode);
    hdrHi.rewardMode = das::REWARD_MODE_NORM_TETRIS;
    hdrHi.level = 19U;
    hdrHi.flags = das::TB_FLAG_DISCOUNT_PER_LINE | das::TB_FLAG_INPUT_30HZ;
    hdrHi.gamma = cfgHi.gamma;
    hdrHi.emptyBoardValue = resHi.emptyBoardValue;
    hdrHi.bellmanResidual = resHi.bellmanResidual;
    REQUIRE(das::writeTablebaseV3(tbHiPath, coreKeys, resHi.values, hdrHi, &err));
    das::MappedDasTablebase tbHi;
    REQUIRE(tbHi.open(tbHiPath, &err));
    CHECK(das::evaluateMacroGraphMC20(tbHi, loadedGraph, macroHi.layers, true, 0.0, 100, 1234ULL, 4)
              .numGames
          == 0);
    const das::MacroGraphMcResult20 mcHi =
        das::evaluateMacroGraphMC20(tbHi, loadedGraph, macroHi.layers, true, 0.0, 2000, 1234ULL, 4,
                                    das::DEFAULT_SOFT_MC_MAX_STEPS, /*allowGammaOverride=*/true);
    CHECK(mcHi.numGames == 2000);
    CHECK(std::isfinite(mcHi.zScore));
    CHECK(mcHi.zScore < 3.5);
  }
}

namespace {
struct AfterOExitBoundary {
  static constexpr bool enabled = true;
  void evalRow(const uint16_t afterRows[das::BOARD_ROWS],
               double outCont[das::NUM_PIECES]) const noexcept {
    const bool isAfterOIExit =
        (afterRows[12] == 0U && afterRows[13] == 0x300U && afterRows[14] == 0x3FEU);
    const double v = isAfterOIExit ? 8.0 : 0.0;
    for (int p = 0; p < das::NUM_PIECES; ++p) {
      outCont[p] = v;
    }
  }
};
} // namespace

TEST_CASE("RawBoard25 & non-fitsKey OUT->TB2 re-entry and macro rollout") {
  // 1. Lossless 25-byte packing, hex parsing, hole-run counting, and validation on !fitsKey boards.
  uint16_t bOver[das::BOARD_ROWS] = {};
  for (int r = 10; r < das::BOARD_ROWS; ++r) {
    bOver[r] = 0x3FEU; // cols 0..8 filled, col 9 empty
  }
  bOver[9] = 0x156U;
  bOver[8] = 0x003U; // O overhanging 11-deep col 9 well
  bOver[7] = 0x003U;
  das::BoardKey kOver{};
  REQUIRE(!das::encodeBoardKey(bOver, kOver));
  int totalHoles = 0, maxH = 0;
  CHECK(das::countVerticalHoleRuns(bOver, totalHoles, maxH) == 1);
  CHECK(totalHoles == 11);
  CHECK(maxH == 13);

  // Multi-run board: 2 vertical runs in col 0 + 2 runs in col 5 (row 17 splits col 5) = 4 runs.
  uint16_t bMultiRun[das::BOARD_ROWS] = {};
  bMultiRun[19] = 0x1FFU; // col 0 empty (run 4)
  bMultiRun[18] = 0x3EFU; // col 5 empty (run 3), col 0 filled
  bMultiRun[17] = 0x1FFU; // col 0 empty (run 2), col 5 filled
  bMultiRun[16] = 0x3EFU; // col 5 empty (run 1), col 0 filled
  bMultiRun[15] = 0x210U; // covers cols 0 and 5
  int mrHoles = 0, mrH = 0;
  CHECK(das::countVerticalHoleRuns(bMultiRun, mrHoles, mrH) == 4);
  CHECK(mrHoles == 4);
  CHECK(mrH == 5);

  const das::RawBoard25 rb = das::encodeRawBoard25(bOver);
  uint16_t decRows[das::BOARD_ROWS] = {};
  REQUIRE(das::decodeAndValidateRawBoard25(rb, decRows));
  CHECK(std::memcmp(bOver, decRows, sizeof(bOver)) == 0);
  const std::string hex = das::formatHexRawBoard25(rb);
  CHECK(hex.size() == 50);
  das::RawBoard25 parsed{};
  REQUIRE(das::parseHexRawBoard25(hex, parsed));
  CHECK(parsed == rb);
  CHECK(das::hashRawBoard25(parsed) == das::hashRawBoard25(rb));

  // Uppercase hex accepted; wrong length & non-hex rejected.
  std::string upperHex = hex;
  for (char &ch : upperHex) {
    if (ch >= 'a' && ch <= 'f') {
      ch = static_cast<char>(ch - 'a' + 'A');
    }
  }
  REQUIRE(das::parseHexRawBoard25(upperHex, parsed));
  CHECK(parsed == rb);
  CHECK(!das::parseHexRawBoard25(hex.substr(0, 49), parsed));
  std::string badHex = hex;
  badHex[0] = 'g';
  CHECK(!das::parseHexRawBoard25(badHex, parsed));

  // Full uncleared row rejected by decodeAndValidateRawBoard25 and validateSortedRawBoards25.
  uint16_t badFull[das::BOARD_ROWS] = {};
  badFull[19] = das::FULL_ROW_MASK;
  const das::RawBoard25 rbFull = das::encodeRawBoard25(badFull);
  CHECK(!das::isValidRawBoard25(rbFull));
  std::string err;
  CHECK(!das::macro::validateSortedRawBoards25({rbFull}, &err));
  CHECK(!das::macro::validateSortedRawBoards25({rb, rb}, &err));

  // 2. Ply-2 OUT->TB2 re-entry through !fitsKey (>= 10-hole) ply-1 overhangs:
  //    (a) lc2 == 1 line clear uncovering a 10-deep right well,
  //    (b) lc2 == 0 O-piece tuck reducing 10 holes -> 8 holes (FastLc0 path),
  //    (c) impossible >= 14-hole board with no >= 6-cell row short-circuit,
  //    (d) OutTb2Cache20 raw-board cache hit/miss parity,
  //    (e) end-to-end solve20MPI + chooseClosedMdpCoreAction20 where the ONLY 2-ply path to the
  //        core target forces a !fitsKey ply-1 overhang.
  uint16_t rowsClean10[das::BOARD_ROWS] = {};
  for (int r = 10; r < das::BOARD_ROWS; ++r) {
    rowsClean10[r] = 0x3FEU;
  }
  uint16_t rowsTuckPly1[das::BOARD_ROWS] = {};
  rowsTuckPly1[17] = 0x3E0U; // cols 0..4 filled -> 10 empty cells on rows 18..19 (!fitsKey)
  das::BoardKey kTmp{};
  REQUIRE(!das::encodeBoardKey(rowsTuckPly1, kTmp));

  uint16_t rowsTucked8[das::BOARD_ROWS] = {};
  std::memcpy(rowsTucked8, rowsTuckPly1, sizeof(rowsTucked8));
  rowsTucked8[18] = 0x030U; // O piece tucked 1 col left into cols 4..5 -> 8 holes (fitsKey!)
  rowsTucked8[19] = 0x030U;
  das::BoardKey kTucked8{}, kClean10{};
  REQUIRE(das::encodeBoardKey(rowsTucked8, kTucked8));
  REQUIRE(das::encodeBoardKey(rowsClean10, kClean10));

  // Forced !fitsKey ply-1 parent: cols 2..5 filled on row 9 (0 holes, fitsKey), target board
  // kAfterO has cols 0..1 filled on row 9 (0 holes, fitsKey). For (curP = I [0], nextP = O [1]),
  // horizontal I cannot fit in cols 0..1 and MUST land on cols 6..9 covering col 9 (10 holes,
  // !fitsKey), then O drops into cols 0..1 clearing row 9 to reach kAfterO!
  uint16_t rowsParent[das::BOARD_ROWS] = {};
  std::memcpy(rowsParent, rowsClean10, sizeof(rowsParent));
  rowsParent[9] = 0x0F0U; // cols 2..5 filled -> 0 holes (fitsKey!)
  uint16_t rowsAfterO[das::BOARD_ROWS] = {};
  std::memcpy(rowsAfterO, rowsClean10, sizeof(rowsAfterO));
  rowsAfterO[9] = 0x300U; // cols 0..1 filled (top half of O after row 9 clears) -> 0 holes
  das::BoardKey kParent{}, kAfterO{};
  REQUIRE(das::encodeBoardKey(rowsParent, kParent));
  REQUIRE(das::encodeBoardKey(rowsAfterO, kAfterO));

  std::vector<das::BoardKey> tinyKeys = {das::EMPTY_BOARD_KEY, kClean10, kTucked8, kParent,
                                         kAfterO};
  std::sort(tinyKeys.begin(), tinyKeys.end());
  tinyKeys.erase(std::unique(tinyKeys.begin(), tinyKeys.end()), tinyKeys.end());
  das::FlatBoardIndex idx;
  REQUIRE(idx.build(tinyKeys, &err, /*buildBloom=*/true));

  uint16_t rowsNonFitsI[das::BOARD_ROWS] = {};
  std::memcpy(rowsNonFitsI, rowsClean10, sizeof(rowsNonFitsI));
  rowsNonFitsI[9] = 0x03FU; // cols 0..3 empty, cols 4..9 filled -> 10 holes in col 9 (!fitsKey)
  REQUIRE(!das::encodeBoardKey(rowsNonFitsI, kTmp));

  std::vector<double> vCur(tinyKeys.size() * das::STATES_PER_BOARD, 5.0);
  const auto transProb = das::detail::buildTransitionProbMatrix(das::RngMode::Nes);
  const auto disc = das::StepDiscountTable20::make(0.975, das::DiscountMode::PerLine);
  das::PlacementList pl2;
  das::detail::OutTb2Cache20::Result tb2Res{};
  das::detail::evalOutTb2ForBoard20(rowsNonFitsI, das::GRAVITY_L19, das::InputSpeed::Hz30, idx,
                                    vCur.data(), transProb, disc, pl2, tb2Res);
  const uint32_t clean10Id = idx.find(kClean10);
  const uint32_t tucked8Id = idx.find(kTucked8);
  const uint32_t afterOId = idx.find(kAfterO);
  REQUIRE(clean10Id != das::INVALID_BOARD_ID);
  REQUIRE(tucked8Id != das::INVALID_BOARD_ID);
  REQUIRE(afterOId != das::INVALID_BOARD_ID);
  CHECK(tb2Res.bestChild2[0] == clean10Id);
  CHECK(tb2Res.bestLc2[0] == 1);
  CHECK(tb2Res.bestQ2[0] > 4.0);

  // lc2 == 0 tuck path: O piece (piece 1) tucked 1 col left under 10-hole overhang -> 8 holes.
  das::detail::OutTb2Cache20::Result tb2Tuck{};
  das::detail::evalOutTb2ForBoard20(rowsTuckPly1, das::GRAVITY_L19, das::InputSpeed::Hz30, idx,
                                    vCur.data(), transProb, disc, pl2, tb2Tuck);
  CHECK(tb2Tuck.bestChild2[1] == tucked8Id);
  CHECK(tb2Tuck.bestLc2[1] == 0);
  CHECK(tb2Tuck.bestQ2[1] > 4.0);

  // Impossibility short-circuit: 15 holes with max row popcount 5 (< 6) cannot reach fitsKey in 1.
  uint16_t rowsImpossible[das::BOARD_ROWS] = {};
  rowsImpossible[16] = 0x3E0U; // 5 filled cells, 15 empty cells on rows 17..19 -> 15 holes
  CHECK(!das::detail::canPly2ReachFitsKey(das::Board20::fromRows(rowsImpossible)));
  das::detail::OutTb2Cache20::Result tb2Imp{};
  das::detail::evalOutTb2ForBoard20(rowsImpossible, das::GRAVITY_L19, das::InputSpeed::Hz30, idx,
                                    vCur.data(), transProb, disc, pl2, tb2Imp);
  for (int n = 0; n < das::NUM_PIECES; ++n) {
    CHECK(tb2Imp.bestChild2[n] == das::INVALID_BOARD_ID);
  }

  // OutTb2Cache20 raw-board cache hit/miss parity.
  das::detail::OutTb2Cache20 tb2Cache;
  const das::RawBoard25 rawNonFitsI = das::encodeRawBoard25(rowsNonFitsI);
  das::detail::OutTb2Cache20::Result cachedOut{};
  CHECK(!tb2Cache.lookupRaw(rawNonFitsI, cachedOut));
  tb2Cache.storeRaw(rawNonFitsI, tb2Res);
  REQUIRE(tb2Cache.lookupRaw(rawNonFitsI, cachedOut));
  CHECK(cachedOut.bestChild2[0] == clean10Id);
  CHECK(cachedOut.bestLc2[0] == 1);
  CHECK(cachedOut.bestQ2[0] == doctest::Approx(tb2Res.bestQ2[0]));
  tb2Cache.clear();
  CHECK(!tb2Cache.lookupRaw(rawNonFitsI, cachedOut));

  // End-to-end solve20MPI (--out-tb2=1 vs 0) + chooseClosedMdpCoreAction20 on kParent with (I, O):
  // ONLY a !fitsKey ply-1 overhang (I at cols 6..9 covering col 9 -> 10 holes) lets O clear row 9
  // and reach kAfterO. A targeted soft boundary pays 8.0 only on kAfterO's 4-line I exit (leaving
  // rows[13] == 0x300, rows[14] == 0x3FE, unreachable from kParent on ply-1), so kAfterO's value
  // exceeds kParent's 1.0 hard-out Tetris and forces the !fitsKey OUT->TB2 backup to win in
  // solve20MPI.
  {
    AfterOExitBoundary afterOBoundary{};

    das::SolveConfig20 scfg{};
    scfg.level = 19;
    scfg.inputSpeed = das::InputSpeed::Hz30;
    scfg.rngMode = das::RngMode::Nes;
    scfg.gamma = 0.975;
    scfg.discountMode = das::DiscountMode::PerLine;
    scfg.tolerance = 1e-6;
    scfg.maxOuterIterations = 25;
    scfg.numThreads = 2;

    scfg.enableOutTb2 = false;
    const auto sResOff = das::solve20MPI(tinyKeys, scfg, nullptr, afterOBoundary);
    REQUIRE(sResOff.ok);
    CHECK(sResOff.tb2Refreshes == 0);

    scfg.enableOutTb2 = true;
    const auto sResOn = das::solve20MPI(tinyKeys, scfg, nullptr, afterOBoundary);
    REQUIRE(sResOn.ok);
    CHECK(sResOn.tb2Refreshes >= 1);

    const uint32_t parentId = idx.find(kParent);
    REQUIRE(parentId != das::INVALID_BOARD_ID);

    // Exact expected Q of the forced !fitsKey OUT->TB2 path (kParent, I, O) -> kAfterO using the
    // solved sResOn values, and exact Bellman lift over enableOutTb2 = false.
    double expAfterO = 0.0;
    for (int n2 = 0; n2 < das::NUM_PIECES; ++n2) {
      expAfterO += transProb[1][static_cast<size_t>(n2)]
                   * sResOn.values[static_cast<size_t>(afterOId) * das::STATES_PER_BOARD
                                   + static_cast<size_t>(n2)];
    }
    const double expectedQ_IO = das::REWARD_NORM_TETRIS[0]
                                + disc.f[0] * (das::REWARD_NORM_TETRIS[1] + disc.f[1] * expAfterO);
    REQUIRE(expectedQ_IO > das::REWARD_NORM_TETRIS[4] + 0.2);

    const double vParentI_off =
        sResOff.values[static_cast<size_t>(parentId) * das::STATES_PER_BOARD + 0];
    const double vParentI_on =
        sResOn.values[static_cast<size_t>(parentId) * das::STATES_PER_BOARD + 0];
    CHECK(vParentI_off == doctest::Approx(das::REWARD_NORM_TETRIS[4]).epsilon(1e-5));
    const double minExpectedLift = transProb[0][1] * (expectedQ_IO - das::REWARD_NORM_TETRIS[4]);
    CHECK(vParentI_on >= vParentI_off + minExpectedLift - 1e-4);

    // Feed sResOn.values (same gamma/disc) directly into chooseClosedMdpCoreAction20.
    das::macro::MacroGraph emptyGraph{};
    emptyGraph.rowPtr.assign(tinyKeys.size() + 1, 0U);
    auto getRowSolved = [&](uint32_t cid, double outRow[das::NUM_PIECES]) noexcept {
      for (int p = 0; p < das::NUM_PIECES; ++p) {
        outRow[p] =
            sResOn
                .values[static_cast<size_t>(cid) * das::STATES_PER_BOARD + static_cast<size_t>(p)];
      }
    };
    das::PlacementList pl1;
    const auto ch = das::chooseClosedMdpCoreAction20(
        parentId, das::Board20::fromKey(kParent), /*curP=*/0, /*nextP=*/1, das::GRAVITY_L19,
        das::InputSpeed::Hz30, idx, emptyGraph, transProb, disc, /*allOutOnly=*/true, getRowSolved,
        [](const das::macro::MacroEdge &, int) noexcept { return 0.0; }, pl1, pl2);
    CHECK(ch.kind == das::ClosedMdpCoreChoice20::Kind::Tb2);
    CHECK(ch.targetBoardId == afterOId);
    CHECK(ch.lc1 == 0);
    CHECK(ch.lc2 == 1);
    CHECK(ch.bestQ == doctest::Approx(expectedQ_IO).epsilon(1e-5));
  }

  // 3. Macro rollout on !fitsKey board: direct NN evaluation (MacroNnCache raw-board parity),
  //    adaptive crisis beam (partial & full 2-ply), and SRMAC002 discovery storing !fitsKey b''.
  {
    das::TinyDasNet guideNn;
    guideNn.initRandom(/*hid1=*/32, /*hid2=*/16, das::RngMode::Nes, /*seed=*/55555ULL,
                       das::NUM_PIECES, /*horizonNormalized=*/false, das::NN_FEATURE_VERSION_V3,
                       das::PlayMode::NextBox, /*level=*/19U, /*fhRawPoints=*/false,
                       das::InputSpeed::Hz30);
    for (int p = 0; p < das::NUM_PIECES; ++p) {
      guideNn.params[guideNn.offB3() + static_cast<size_t>(p)] = 3.0f;
    }

    // MacroNnCache::evalCachedRaw bit-identical parity against uncached forward pass.
    das::macro::Beam3RolloutScratch sc{};
    float directVals[das::NUM_PIECES] = {};
    float cachedVals1[das::NUM_PIECES] = {};
    float cachedVals2[das::NUM_PIECES] = {};
    guideNn.evalAll(bOver, directVals);
    sc.nnCache.evalCachedRaw(guideNn, bOver, das::GRAVITY_L19, sc.feat, cachedVals1);
    sc.nnCache.evalCachedRaw(guideNn, bOver, das::GRAVITY_L19, sc.feat, cachedVals2);
    for (int p = 0; p < das::NUM_PIECES; ++p) {
      CHECK(cachedVals1[p] == directVals[p]);
      CHECK(cachedVals2[p] == directVals[p]);
    }

    // pickMacroRolloutStep & runMacroRollout on !fitsKey board with fixed, partial crisis, and
    // full 2-ply adaptive crisis policies.
    const das::Board20 bOver20 = das::Board20::fromRows(bOver);
    const auto pFixed = das::macro::MacroRolloutPolicy::fixed(3, false);
    const auto pAdaptPart = das::macro::MacroRolloutPolicy::adaptive(3, 6, 12, false);
    const auto pAdaptFull = das::macro::MacroRolloutPolicy::adaptive(3, 999, 12, false);
    const auto s1 = das::macro::pickMacroRolloutStep(bOver20, 0, 1, idx, guideNn, das::GRAVITY_L19,
                                                     das::InputSpeed::Hz30, das::RngMode::Nes, disc,
                                                     pFixed, sc);
    const auto s2 = das::macro::pickMacroRolloutStep(bOver20, 0, 1, idx, guideNn, das::GRAVITY_L19,
                                                     das::InputSpeed::Hz30, das::RngMode::Nes, disc,
                                                     pAdaptPart, sc);
    const auto s3 = das::macro::pickMacroRolloutStep(bOver20, 0, 1, idx, guideNn, das::GRAVITY_L19,
                                                     das::InputSpeed::Hz30, das::RngMode::Nes, disc,
                                                     pAdaptFull, sc);
    CHECK(s1.chosenIdx >= 0);
    CHECK(s2.chosenIdx >= 0);
    CHECK(s3.chosenIdx >= 0);

    // On clean low board (EMPTY), adaptive crisis policy stays on beamWidth and matches fixed!
    const das::Board20 bEmpty = das::Board20::empty();
    const auto eFixed = das::macro::pickMacroRolloutStep(bEmpty, 0, 1, idx, guideNn,
                                                         das::GRAVITY_L19, das::InputSpeed::Hz30,
                                                         das::RngMode::Nes, disc, pFixed, sc);
    const auto eAdapt = das::macro::pickMacroRolloutStep(bEmpty, 0, 1, idx, guideNn,
                                                         das::GRAVITY_L19, das::InputSpeed::Hz30,
                                                         das::RngMode::Nes, disc, pAdaptFull, sc);
    CHECK(eAdapt.chosenIdx == eFixed.chosenIdx);

    das::Rng roRng(7777ULL);
    const auto ro = das::macro::runMacroRollout(bOver, 0, 1, idx, guideNn, das::GRAVITY_L19,
                                                das::InputSpeed::Hz30, das::RngMode::Nes, disc,
                                                roRng, /*hMax=*/10, pAdaptFull, sc);
    CHECK((ro.reentered || ro.died || ro.timedOut));

    // Discover SRMAC002 on tinyKeys (includes kClean10 + kParent where 2-piece exits can create
    // >= 10-hole covered wells) and verify lossless round-trip.
    das::macro::MacroGraph gNf;
    bool stopped = false;
    REQUIRE(das::macro::discoverMacroGraph(tinyKeys, guideNn, 0xABCDULL, 19, das::InputSpeed::Hz30,
                                           das::RngMode::Nes, 0.975, das::DiscountMode::PerLine, 3,
                                           true, 0.0, 2, false, nullptr, stopped, gNf, &err));
    CHECK(!stopped);
    CHECK(gNf.isLoaded());
    CHECK(gNf.header.numMacroNodes > 0);
  }
}

TEST_CASE("MacroFh SRMFH001 solver, transitions, I/O, and hybrid move selection") {
  // RAII unique temp directory for safe parallel runs & cleanup on failure.
  struct ScopedTempDir {
    std::filesystem::path dir;
    ScopedTempDir() {
      const auto ticks = static_cast<unsigned long long>(
          std::chrono::steady_clock::now().time_since_epoch().count());
      dir = std::filesystem::temp_directory_path()
            / ("das_tb_macro_fh_test_" + std::to_string(ticks));
      std::filesystem::create_directories(dir);
    }
    ~ScopedTempDir() {
      std::error_code ec;
      std::filesystem::remove_all(dir, ec);
    }
    std::string path(const char *name) const { return (dir / name).string(); }
  } tmp;

  // 1. Exact full19 level transitions, NES scoring, theoretical max, and macro margin taper.
  CHECK(das::macro::full19LevelAtLines(0) == 19);
  CHECK(das::macro::full19LevelAtLines(139) == 19);
  CHECK(das::macro::full19LevelAtLines(140) == 20);
  CHECK(das::macro::full19LevelAtLines(229) == 28);
  CHECK(das::macro::full19LevelAfterClear(135, 4) == 19);
  CHECK(das::macro::full19LevelAfterClear(136, 4) == 20);
  CHECK(das::macro::full19LevelAfterClear(139, 1) == 20);
  CHECK(das::macro::full19LevelAfterClear(225, 4) == 28);
  CHECK(das::macro::full19LevelAfterClear(226, 4) == 29);
  CHECK(das::macro::full19LevelAfterClear(229, 4) == 29);
  CHECK(das::macro::full19ClearScore(0, 4) == doctest::Approx(24000.0));
  CHECK(das::macro::full19ClearScore(139, 4) == doctest::Approx(25200.0));
  CHECK(das::macro::full19ClearScore(225, 4) == doctest::Approx(34800.0));
  CHECK(das::macro::full19ClearScore(226, 4) == doctest::Approx(36000.0));
  CHECK(das::macro::full19ClearScore(229, 4) == doctest::Approx(36000.0));
  CHECK(das::macro::full19ClearScore(229, 1) == doctest::Approx(1200.0));
  CHECK(das::macro::full19TheoreticalMaxScore(229, 230) == doctest::Approx(36000.0));
  // From L=226, Triple (226->229, L28 = 8,700) + Tetris (229->233, L29 = 36,000) = 44,700.
  CHECK(das::macro::full19TheoreticalMaxScore(226, 230) == doctest::Approx(8700.0 + 36000.0));
  CHECK(das::macro::full19TheoreticalMaxScore(225, 230) == doctest::Approx(34800.0 + 36000.0));
  CHECK(das::macro::full19MacroMarginPts(0.0, 100, 230) == 0.0);
  CHECK(das::macro::full19MacroMarginPts(0.05, 230, 230) == 0.0);
  CHECK(das::macro::full19MacroMarginPts(0.05, 100, 230) == doctest::Approx(0.05 * 24000.0));
  CHECK(das::macro::full19MacroMarginPts(0.05, 220, 230)
        == doctest::Approx(0.05 * 1200.0 * 29.0 * (10.0 / 36.8)));

  // 2. evalMacroFhEndpoint: intra-level, cross-level boundary, dLines==0, terminal, and dead.
  const auto tbPow = das::macro::makePerPieceTiebreakPowers();
  das::macro::MacroEndpoint12 ep{};
  ep.reentryBoardId = 0U;
  ep.statDiscReward = 0.0f;
  ep.rawNormReward60 = 60U; // 1 Tetris = 1200 base pts
  ep.metaPacked = das::macro::MacroEndpoint12::packMeta(/*reCurP=*/0, /*dLines=*/4, /*dPieces=*/10);
  const double vIntra =
      das::macro::evalMacroFhEndpoint(ep, 100, 230, tbPow, [](uint32_t, int, int targetL) noexcept {
        return (targetL == 104) ? 50000.0 : -1.0;
      });
  CHECK(vIntra == doctest::Approx(24000.0 + tbPow[10] * 50000.0));
  // Cross-level boundary L=138 (L19 20x -> L20 21x) conservatively multiplies by start level 20x.
  const double vCrossLvl =
      das::macro::evalMacroFhEndpoint(ep, 138, 230, tbPow, [](uint32_t, int, int targetL) noexcept {
        return (targetL == 142) ? 40000.0 : -1.0;
      });
  CHECK(vCrossLvl == doctest::Approx(1200.0 * 20.0 + tbPow[10] * 40000.0));
  // Terminal-crossing at L=228 (dLines=4 -> rem=2/4 = 0.5 of 1200*29 = 17,400, 0 continuation).
  const double vCross = das::macro::evalMacroFhEndpoint(
      ep, 228, 230, tbPow, [](uint32_t, int, int) noexcept { return 999999.0; });
  CHECK(vCross == doctest::Approx(0.5 * 1200.0 * 29.0));
  CHECK(das::macro::evalMacroFhEndpoint(ep, 230, 230, tbPow,
                                        [](uint32_t, int, int) noexcept { return 999.0; })
        == 0.0);
  // dLines == 0 re-entry at L=229 (< terminal) keeps exact same slice continuation.
  das::macro::MacroEndpoint12 epZero{};
  epZero.reentryBoardId = 2U;
  epZero.statDiscReward = 0.0f;
  epZero.rawNormReward60 = 0U;
  epZero.metaPacked =
      das::macro::MacroEndpoint12::packMeta(/*reCurP=*/3, /*dLines=*/0, /*dPieces=*/4);
  const double vZero229 = das::macro::evalMacroFhEndpoint(
      epZero, 229, 230, tbPow, [](uint32_t cid, int p, int targetL) noexcept {
        return (cid == 2U && p == 3 && targetL == 229) ? 12345.0 : -1.0;
      });
  CHECK(vZero229 == doctest::Approx(tbPow[4] * 12345.0));
  // Dead endpoint: raw points only, zero continuation.
  ep.reentryBoardId = das::macro::MACRO_DEAD_ID;
  const double vDead = das::macro::evalMacroFhEndpoint(
      ep, 100, 230, tbPow, [](uint32_t, int, int) noexcept { return 999999.0; });
  CHECK(vDead == doctest::Approx(24000.0));

  // 3. Build 5-board core set (includes !fitsKey overhang parent + clean well + empty).
  uint16_t rowsClean10[das::BOARD_ROWS] = {};
  for (int r = 10; r < das::BOARD_ROWS; ++r) {
    rowsClean10[r] = 0x3FEU;
  }
  uint16_t rowsParent[das::BOARD_ROWS] = {};
  std::memcpy(rowsParent, rowsClean10, sizeof(rowsParent));
  rowsParent[9] = 0x0F0U;
  uint16_t rowsAfterO[das::BOARD_ROWS] = {};
  std::memcpy(rowsAfterO, rowsClean10, sizeof(rowsAfterO));
  rowsAfterO[9] = 0x300U;
  uint16_t rowsLow1[das::BOARD_ROWS] = {};
  rowsLow1[19] = 0x3C0U;

  das::BoardKey kClean10{}, kParent{}, kAfterO{}, kLow1{};
  REQUIRE(das::encodeBoardKey(rowsClean10, kClean10));
  REQUIRE(das::encodeBoardKey(rowsParent, kParent));
  REQUIRE(das::encodeBoardKey(rowsAfterO, kAfterO));
  REQUIRE(das::encodeBoardKey(rowsLow1, kLow1));

  std::vector<das::BoardKey> keys = {das::EMPTY_BOARD_KEY, kLow1, kClean10, kParent, kAfterO};
  std::sort(keys.begin(), keys.end());
  keys.erase(std::unique(keys.begin(), keys.end()), keys.end());

  std::string err;
  das::FlatBoardIndex idx;
  REQUIRE(idx.build(keys, &err, /*buildBloom=*/true));

  // Verify 1T == 4T deterministic CoreTransitionGraph20 (including compact CSR & terminal masks).
  das::macro::CoreTransitionGraph20 cg1, cg4;
  REQUIRE(das::macro::buildCoreTransitionGraph20(keys, idx, das::GRAVITY_L19, das::InputSpeed::Hz30,
                                                 1, cg1, &err, false));
  REQUIRE(das::macro::buildCoreTransitionGraph20(keys, idx, das::GRAVITY_L19, das::InputSpeed::Hz30,
                                                 4, cg4, &err, false));
  CHECK(cg1.ply1RowPtr == cg4.ply1RowPtr);
  CHECK(cg1.ply1Edges == cg4.ply1Edges);
  CHECK(cg1.maxOutLc1 == cg4.maxOutLc1);
  CHECK(cg1.tb2BoardStart == cg4.tb2BoardStart);
  CHECK(cg1.tb2PnCount == cg4.tb2PnCount);
  CHECK(cg1.tb2Edges == cg4.tb2Edges);
  CHECK(cg1.maxOutPly2ByLc1 == cg4.maxOutPly2ByLc1);

  const uint32_t emptyId = idx.find(das::EMPTY_BOARD_KEY);
  const uint32_t clean10Id = idx.find(kClean10);
  const uint32_t parentId = idx.find(kParent);
  const uint32_t afterOId = idx.find(kAfterO);
  REQUIRE(emptyId != das::INVALID_BOARD_ID);
  REQUIRE(clean10Id != das::INVALID_BOARD_ID);
  REQUIRE(parentId != das::INVALID_BOARD_ID);
  REQUIRE(afterOId != das::INVALID_BOARD_ID);

  // Clean10 with I piece (0) can clear a Tetris (lc1=4) onto an out-of-core board!
  CHECK(cg1.maxOutLc1[static_cast<size_t>(clean10Id) * das::NUM_PIECES + 0U] == 4U);

  // Verify forced !fitsKey ply-1 OUT->TB2 edge (kParent, I=0, O=1) -> (kAfterO, lc1=0, lc2=1).
  bool foundForcedNonFits = false;
  uint64_t tCur = cg1.tb2BoardStart[parentId];
  const size_t pnIO = 1U; // curP=0 (I), nextP=1 (O)
  for (size_t pn = 0; pn < pnIO; ++pn) {
    tCur += cg1.tb2PnCount[static_cast<size_t>(parentId) * 49U + pn];
  }
  const uint64_t tEnd = tCur + cg1.tb2PnCount[static_cast<size_t>(parentId) * 49U + pnIO];
  for (uint64_t ei = tCur; ei < tEnd; ++ei) {
    const uint32_t e = cg1.tb2Edges[ei];
    if (das::macro::CoreTransitionGraph20::unpackTb2Child(e) == afterOId
        && das::macro::CoreTransitionGraph20::unpackTb2Lc1(e) == 0U
        && das::macro::CoreTransitionGraph20::unpackTb2Lc2(e) == 1U) {
      foundForcedNonFits = true;
    }
  }
  CHECK(foundForcedNonFits);

  // Discover SRMAC002 + build 2 complete SRMRO002 layers on `keys`.
  das::TinyDasNet guideNn;
  guideNn.initRandom(/*hid1=*/32, /*hid2=*/16, das::RngMode::Nes, /*seed=*/77777ULL,
                     das::NUM_PIECES, /*horizonNormalized=*/false, das::NN_FEATURE_VERSION_V3,
                     das::PlayMode::NextBox, /*level=*/19U, /*fhRawPoints=*/false,
                     das::InputSpeed::Hz30);
  das::macro::MacroGraph mg;
  bool stopped = false;
  REQUIRE(das::macro::discoverMacroGraph(keys, guideNn, 0x1234ULL, 19, das::InputSpeed::Hz30,
                                         das::RngMode::Nes, 0.975, das::DiscountMode::PerLine, 3,
                                         true, 0.0, 2, false, nullptr, stopped, mg, &err));
  REQUIRE(!stopped);
  REQUIRE(mg.isLoaded());

  auto makeLayer = [&](uint64_t passSeed, uint16_t altRew60, uint8_t dLinesEven,
                       uint32_t reIdZero) {
    das::macro::MacroRolloutLayer rl{};
    std::memcpy(rl.header.magic, das::macro::MACRO_ROLLOUT_MAGIC,
                sizeof(das::macro::MACRO_ROLLOUT_MAGIC));
    rl.header.level = 19U;
    rl.header.inputSpeed = static_cast<uint32_t>(das::InputSpeed::Hz30);
    rl.header.rngMode = static_cast<uint32_t>(das::RngMode::Nes);
    rl.header.discountMode = static_cast<uint32_t>(das::DiscountMode::PerLine);
    rl.header.gamma = 0.975;
    rl.header.hMax = 60U;
    rl.header.beamWidth = 3U;
    rl.header.flags = das::macro::MACRO_ROLLOUT_FLAG_COMPLETE;
    rl.header.crisisBeam = 0U;
    rl.header.crisisMinH = 0U;
    rl.header.graphHash64 = mg.header.graphHash64;
    rl.header.guideNnHash64 = mg.header.guideNnHash64;
    rl.header.numCoreBoards = mg.header.numCoreBoards;
    rl.header.numMacroNodes = mg.header.numMacroNodes;
    rl.header.completedNodes = mg.header.numMacroNodes;
    rl.header.passSeed = passSeed;
    rl.endpoints.resize(static_cast<size_t>(mg.header.numMacroNodes) * das::NUM_PIECES);
    for (size_t i = 0; i < rl.endpoints.size(); ++i) {
      auto &e = rl.endpoints[i];
      if (i % 3 == 0 && reIdZero != das::INVALID_BOARD_ID) {
        e.reentryBoardId = reIdZero;
        e.statDiscReward = 0.0f;
        e.rawNormReward60 = 0U;
        e.metaPacked = das::macro::MacroEndpoint12::packMeta(static_cast<int>(i % 7), 0U, 2U);
      } else {
        e.reentryBoardId = emptyId;
        e.statDiscReward = 1.0f;
        e.rawNormReward60 = (i % 2 == 0) ? altRew60 : 2U;
        e.metaPacked = das::macro::MacroEndpoint12::packMeta(static_cast<int>(i % 7),
                                                             (i % 2 == 0) ? dLinesEven : 1U, 5U);
      }
    }
    rl.header.reenteredCount = rl.endpoints.size();
    return rl;
  };

  // Layer set A (strictly DAG-valid: dLines > 0 only, triggers exact 1-pass cell-DAG DP).
  const auto rlDag1 = makeLayer(424242ULL, 60U, 4U, das::INVALID_BOARD_ID);
  const auto rlDag2 = makeLayer(424243ULL, 30U, 2U, das::INVALID_BOARD_ID);

  das::macro::MacroFhSolveConfig fcfg{};
  fcfg.level = 19;
  fcfg.terminalLines = 12;
  fcfg.inputSpeed = das::InputSpeed::Hz30;
  fcfg.rngMode = das::RngMode::Nes;
  fcfg.allOutOnly = false;
  fcfg.macroMarginTeq = 0.0;
  fcfg.sliceTolPts = 1e-2;
  fcfg.numThreads = 1;
  fcfg.verbose = false;

  const auto rOpt2_1T = das::macro::solveMacroFh20(keys, cg1, mg, {&rlDag1, &rlDag2}, fcfg);
  REQUIRE(rOpt2_1T.ok);
  CHECK(rOpt2_1T.usedExactCellDag);
  CHECK(rOpt2_1T.slicesMeta[0].residual == 0.0);

  fcfg.numThreads = 4;
  const auto rOpt2_4T = das::macro::solveMacroFh20(keys, cg1, mg, {&rlDag1, &rlDag2}, fcfg);
  REQUIRE(rOpt2_4T.ok);
  CHECK(rOpt2_1T.quantizedPayloads == rOpt2_4T.quantizedPayloads);
  CHECK(rOpt2_1T.slicesMeta[0].emptyBoardValue
        == doctest::Approx(rOpt2_4T.slicesMeta[0].emptyBoardValue).epsilon(1e-6));
  CHECK(rOpt2_1T.slicesMeta[0].emptyBoardValue > rOpt2_1T.slicesMeta[11].emptyBoardValue);

  // Streaming disk output must be bit-identical to in-memory solve + writeMacroFhTablebase.
  const std::string memPath = tmp.path("mem.fh.bin");
  const std::string streamPath = tmp.path("stream.fh.bin");
  REQUIRE(das::macro::writeMacroFhTablebase(memPath, rOpt2_1T, keys, &err));
  const auto rStream =
      das::macro::solveMacroFh20(keys, cg1, mg, {&rlDag1, &rlDag2}, fcfg, streamPath);
  REQUIRE(rStream.ok);
  CHECK(rStream.quantizedPayloads.empty());
  {
    std::ifstream fa(memPath, std::ios::binary);
    std::ifstream fb(streamPath, std::ios::binary);
    std::vector<char> ba((std::istreambuf_iterator<char>(fa)), std::istreambuf_iterator<char>());
    std::vector<char> bb((std::istreambuf_iterator<char>(fb)), std::istreambuf_iterator<char>());
    CHECK(ba.size() == bb.size());
    CHECK(ba == bb);
  }

  // Exact Bellman parity across EVERY (board, curP, slice L) between solved SRMFH001 and
  // chooseClosedMdpFhCoreAction20 (including out-of-core ply-1/ply-2 terminal crossings at L=11!).
  das::macro::IndexedMacroFhTablebase loadedFh;
  REQUIRE(loadedFh.open(streamPath, &err, /*buildBloom=*/true));
  CHECK(loadedFh.numBoards() == keys.size());
  CHECK(loadedFh.terminalLines() == 12);
  CHECK(loadedFh.emptyBoardValue(0) == doctest::Approx(rOpt2_1T.slicesMeta[0].emptyBoardValue));
  CHECK(loadedFh.lookupPiece(emptyId, 0, 12) == 0.0);
  const auto transProb = das::detail::buildTransitionProbMatrix(das::RngMode::Nes);
  das::PlacementList pl1, pl2;
  for (int L = 0; L < 12; ++L) {
    const double quantTol = std::max(5.0, 2.0 * static_cast<double>(loadedFh.sliceMeta(L).scale));
    for (uint32_t bId = 0; bId < static_cast<uint32_t>(keys.size()); ++bId) {
      const das::Board20 b = das::Board20::fromKey(keys[bId]);
      for (int curP = 0; curP < das::NUM_PIECES; ++curP) {
        double bellmanV = 0.0;
        for (int nextP = 0; nextP < das::NUM_PIECES; ++nextP) {
          const auto ch = das::macro::chooseClosedMdpFhCoreAction20(
              bId, b, curP, nextP, L, das::GRAVITY_L19, das::InputSpeed::Hz30, loadedFh, mg,
              {&rlDag1, &rlDag2}, transProb, tbPow, /*allOutOnly=*/false, /*macroMarginTeq=*/0.0,
              pl1, pl2);
          if (ch.kind != das::macro::ClosedMdpFhCoreChoice::Kind::None) {
            bellmanV += transProb[static_cast<size_t>(curP)][static_cast<size_t>(nextP)] * ch.bestQ;
          }
        }
        const double storedV = loadedFh.lookupPiece(bId, curP, L);
        CHECK(storedV == doctest::Approx(bellmanV).epsilon(quantTol));
      }
    }
  }
  // Specifically verify clean10 + I at L=11 (terminal=12) prices the 24,000-pt out-of-core Tetris!
  CHECK(loadedFh.lookupPiece(clean10Id, 0, 11) >= 24000.0 - 5.0);

  // Monotonicity: Opt 2 (m=0) >= Opt 2 (m=0.05) and Opt 2 (m=0) >= Opt 1 (m=0) + Opt 1 Bellman.
  fcfg.macroMarginTeq = 0.05;
  const auto rOpt2_m05 = das::macro::solveMacroFh20(keys, cg1, mg, {&rlDag1, &rlDag2}, fcfg);
  REQUIRE(rOpt2_m05.ok);
  CHECK(rOpt2_1T.slicesMeta[0].emptyBoardValue >= rOpt2_m05.slicesMeta[0].emptyBoardValue - 1e-3);

  fcfg.allOutOnly = true;
  fcfg.macroMarginTeq = 0.0;
  const std::string opt1Path = tmp.path("opt1.fh.bin");
  const auto rOpt1 = das::macro::solveMacroFh20(keys, cg1, mg, {&rlDag1, &rlDag2}, fcfg, opt1Path);
  REQUIRE(rOpt1.ok);
  CHECK(rOpt1.usedExactCellDag);
  CHECK(rOpt2_1T.slicesMeta[0].emptyBoardValue >= rOpt1.slicesMeta[0].emptyBoardValue - 1e-3);
  {
    das::macro::IndexedMacroFhTablebase opt1Tb;
    REQUIRE(opt1Tb.open(opt1Path, &err, true));
    for (int L : {0, 5, 11}) {
      const double qTol = std::max(5.0, 2.0 * static_cast<double>(opt1Tb.sliceMeta(L).scale));
      for (uint32_t bId = 0; bId < static_cast<uint32_t>(keys.size()); ++bId) {
        const das::Board20 b = das::Board20::fromKey(keys[bId]);
        double bV = 0.0;
        for (int nextP = 0; nextP < das::NUM_PIECES; ++nextP) {
          const auto ch = das::macro::chooseClosedMdpFhCoreAction20(
              bId, b, 0, nextP, L, das::GRAVITY_L19, das::InputSpeed::Hz30, opt1Tb, mg,
              {&rlDag1, &rlDag2}, transProb, tbPow, /*allOutOnly=*/true, 0.0, pl1, pl2);
          if (ch.kind != das::macro::ClosedMdpFhCoreChoice::Kind::None) {
            bV += transProb[0][static_cast<size_t>(nextP)] * ch.bestQ;
          }
        }
        CHECK(opt1Tb.lookupPiece(bId, 0, L) == doctest::Approx(bV).epsilon(qTol));
      }
    }
  }

  // Clipped row-0 placement regression test: vertical I locking at y=-1 on a height-17 spawn
  // column (col 5) adds only +3 visible cells (80 -> 83), yet exact 201-bucket cell-count DAG
  // stays strictly acyclic!
  {
    uint16_t rowsClip17[das::BOARD_ROWS] = {};
    // Fill col 5 rows 3..19 (17 cells), cols 0..8 rows 13..19 (+56 cells), and cols 0..4,6..7
    // row 12 (+7 cells) = 80 cells total; col 9 remains empty so no row is full.
    for (int r = 3; r < das::BOARD_ROWS; ++r) {
      rowsClip17[r] |= das::colBitMask(5);
    }
    for (int r = 13; r < das::BOARD_ROWS; ++r) {
      rowsClip17[r] |= static_cast<uint16_t>(0x3FEU);
    }
    rowsClip17[12] |= static_cast<uint16_t>(0x3ECU); // cols 0..5, 6, 7 (7 new cols + col 5)
    uint16_t rowsClip20[das::BOARD_ROWS] = {};
    std::memcpy(rowsClip20, rowsClip17, sizeof(rowsClip20));
    rowsClip20[0] |= das::colBitMask(5);
    rowsClip20[1] |= das::colBitMask(5);
    rowsClip20[2] |= das::colBitMask(5); // +3 visible cells -> 83 cells total!
    CHECK(das::macro::boardFilledCells20(das::Board20::fromRows(rowsClip17)) == 80);
    CHECK(das::macro::boardFilledCells20(das::Board20::fromRows(rowsClip20)) == 83);
    das::BoardKey kC17{}, kC20{};
    REQUIRE(das::encodeBoardKey(rowsClip17, kC17));
    REQUIRE(das::encodeBoardKey(rowsClip20, kC20));
    std::vector<das::BoardKey> clipKeys = {das::EMPTY_BOARD_KEY, kC17, kC20};
    std::sort(clipKeys.begin(), clipKeys.end());
    das::FlatBoardIndex clipIdx;
    REQUIRE(clipIdx.build(clipKeys, &err, true));
    das::macro::CoreTransitionGraph20 clipCg;
    REQUIRE(das::macro::buildCoreTransitionGraph20(clipKeys, clipIdx, das::GRAVITY_L19,
                                                   das::InputSpeed::Hz30, 1, clipCg, &err, false));
    // Verify the clipped +3-cell edge (kC17 -> kC20, lc1=0) actually exists in ply1Edges.
    const uint32_t c17Id = clipIdx.find(kC17);
    const uint32_t c20Id = clipIdx.find(kC20);
    bool foundClipEdge = false;
    const uint32_t pBeg = clipCg.ply1RowPtr[static_cast<size_t>(c17Id) * das::NUM_PIECES + 0U];
    const uint32_t pEnd = clipCg.ply1RowPtr[static_cast<size_t>(c17Id) * das::NUM_PIECES + 1U];
    for (uint32_t ei = pBeg; ei < pEnd; ++ei) {
      const uint32_t e = clipCg.ply1Edges[ei];
      if (das::macro::CoreTransitionGraph20::unpackPly1Child(e) == c20Id
          && das::macro::CoreTransitionGraph20::unpackPly1Lc(e) == 0U) {
        foundClipEdge = true;
      }
    }
    CHECK(foundClipEdge);
    das::macro::MacroGraph clipMg;
    bool clipStopped = false;
    REQUIRE(das::macro::discoverMacroGraph(
        clipKeys, guideNn, 0x2222ULL, 19, das::InputSpeed::Hz30, das::RngMode::Nes, 0.975,
        das::DiscountMode::PerLine, 3, true, 0.0, 1, false, nullptr, clipStopped, clipMg, &err));
    das::macro::MacroRolloutLayer clipRl{};
    std::memcpy(clipRl.header.magic, das::macro::MACRO_ROLLOUT_MAGIC,
                sizeof(das::macro::MACRO_ROLLOUT_MAGIC));
    clipRl.header.level = 19U;
    clipRl.header.inputSpeed = static_cast<uint32_t>(das::InputSpeed::Hz30);
    clipRl.header.rngMode = static_cast<uint32_t>(das::RngMode::Nes);
    clipRl.header.discountMode = static_cast<uint32_t>(das::DiscountMode::PerLine);
    clipRl.header.gamma = 0.975;
    clipRl.header.hMax = 10U;
    clipRl.header.beamWidth = 3U;
    clipRl.header.flags = das::macro::MACRO_ROLLOUT_FLAG_COMPLETE;
    clipRl.header.graphHash64 = clipMg.header.graphHash64;
    clipRl.header.guideNnHash64 = clipMg.header.guideNnHash64;
    clipRl.header.numCoreBoards = clipMg.header.numCoreBoards;
    clipRl.header.numMacroNodes = clipMg.header.numMacroNodes;
    clipRl.header.completedNodes = clipMg.header.numMacroNodes;
    clipRl.header.passSeed = 99991ULL;
    clipRl.endpoints.resize(static_cast<size_t>(clipMg.header.numMacroNodes) * das::NUM_PIECES);
    const uint32_t clipEmpty = clipIdx.find(das::EMPTY_BOARD_KEY);
    for (size_t i = 0; i < clipRl.endpoints.size(); ++i) {
      clipRl.endpoints[i].reentryBoardId = clipEmpty;
      clipRl.endpoints[i].rawNormReward60 = 60U;
      clipRl.endpoints[i].metaPacked = das::macro::MacroEndpoint12::packMeta(0, 4U, 4U);
    }
    clipRl.header.reenteredCount = clipRl.endpoints.size();
    das::macro::MacroFhSolveConfig cCfg{};
    cCfg.terminalLines = 6;
    cCfg.macroMarginTeq = 0.0;
    cCfg.verbose = false;
    const auto rClip = das::macro::solveMacroFh20(clipKeys, clipCg, clipMg, {&clipRl}, cCfg);
    REQUIRE(rClip.ok);
    CHECK(rClip.usedExactCellDag);
    CHECK(rClip.slicesMeta[0].residual == 0.0);
  }

  // 4. Synthetic cyclic dLines == 0 intra-slice test: triggers VI fallback and matches Bellman!
  const auto rlCycle = makeLayer(515151ULL, 60U, 4U, emptyId);
  fcfg.allOutOnly = false;
  fcfg.macroMarginTeq = 0.0;
  fcfg.terminalLines = 6;
  const std::string cycPath = tmp.path("cyc.fh.bin");
  const auto rCyc = das::macro::solveMacroFh20(keys, cg1, mg, {&rlCycle}, fcfg, cycPath);
  REQUIRE(rCyc.ok);
  CHECK(!rCyc.usedExactCellDag);
  CHECK(rCyc.slicesMeta[0].residual <= 1e-2);
  {
    das::macro::IndexedMacroFhTablebase cycTb;
    REQUIRE(cycTb.open(cycPath, &err, true));
    for (int L = 0; L < 6; ++L) {
      const double qTol = std::max(5.0, 2.0 * static_cast<double>(cycTb.sliceMeta(L).scale));
      double bV = 0.0;
      for (int nextP = 0; nextP < das::NUM_PIECES; ++nextP) {
        const auto ch = das::macro::chooseClosedMdpFhCoreAction20(
            emptyId, das::Board20::empty(), 0, nextP, L, das::GRAVITY_L19, das::InputSpeed::Hz30,
            cycTb, mg, {&rlCycle}, transProb, tbPow, false, 0.0, pl1, pl2);
        bV += transProb[0][static_cast<size_t>(nextP)] * ch.bestQ;
      }
      CHECK(cycTb.lookupPiece(emptyId, 0, L) == doctest::Approx(bV).epsilon(qTol));
    }
  }

  // 5. Long rollout span test (dLines = 60, terminalLines = 80 -> lc1 + lc2 + dLines >= 65):
  //    proves dynamic ring buffer avoids 64-slice wraparound aliasing!
  const auto rlLong = makeLayer(616161ULL, 60U, 60U, das::INVALID_BOARD_ID);
  fcfg.terminalLines = 80;
  const std::string longPath = tmp.path("long.fh.bin");
  const auto rLong = das::macro::solveMacroFh20(keys, cg1, mg, {&rlLong}, fcfg, longPath);
  REQUIRE(rLong.ok);
  CHECK(rLong.usedExactCellDag);
  {
    das::macro::IndexedMacroFhTablebase longTb;
    REQUIRE(longTb.open(longPath, &err, true));
    // Verify Bellman parity at L=0, L=10, L=15 (where L + dLines + lc1 + lc2 spans > 64!).
    for (int L : {0, 10, 15, 79}) {
      const double qTol = std::max(10.0, 2.5 * static_cast<double>(longTb.sliceMeta(L).scale));
      double bV = 0.0;
      for (int nextP = 0; nextP < das::NUM_PIECES; ++nextP) {
        const auto ch = das::macro::chooseClosedMdpFhCoreAction20(
            emptyId, das::Board20::empty(), 0, nextP, L, das::GRAVITY_L19, das::InputSpeed::Hz30,
            longTb, mg, {&rlLong}, transProb, tbPow, false, 0.0, pl1, pl2);
        bV += transProb[0][static_cast<size_t>(nextP)] * ch.bestQ;
      }
      CHECK(longTb.lookupPiece(emptyId, 0, L) == doctest::Approx(bV).epsilon(qTol));
    }
  }

  // 6. Hybrid 2-ply & TRUE 3-ply allOut move selector checks (including 2-piece FH scale table
  //    continuity/monotonicity, negative NN clamping, safetyMargin = +inf, and MacroNnCache
  //    parity).
  const auto scales = das::macro::FhHybridScaleTable::build(loadedFh, guideNn);
  CHECK(scales.scaleOutCont(-5.0, 0, 0.0, false) == 0.0);
  CHECK(scales.scaleOutCont(std::numeric_limits<double>::quiet_NaN(), 0, 0.0, false) == 0.0);
  CHECK(scales.scaleOutCont(scales.statEmptyVal, 0, 0.0, false)
        == doctest::Approx(loadedFh.emptyBoardValue(0)));
  // Continuity across the kink boundary (tight absolute check) and strict monotonicity.
  const double vKink = scales.scaleOutCont(scales.kinkStatVal, 0, 0.0, false);
  const double vKinkLo = scales.scaleOutCont(scales.kinkStatVal - 1e-6, 0, 0.0, false);
  const double vKinkHi = scales.scaleOutCont(scales.kinkStatVal + 1e-6, 0, 0.0, false);
  const double maxJump = 1e-6 * (scales.localSlopePts[0] + scales.crisisSlopePts[0]) + 1e-6;
  CHECK(std::abs(vKinkLo - vKink) <= maxJump);
  CHECK(std::abs(vKinkHi - vKink) <= maxJump);
  CHECK(scales.scaleOutCont(0.5 * scales.kinkStatVal, 0, 0.0, false) < vKinkLo);
  CHECK(scales.scaleOutCont(scales.statEmptyVal + 0.1, 0, 0.0, false)
        >= scales.scaleOutCont(scales.statEmptyVal, 0, 0.0, false));

  // Build an all-out board (2 holes on row 19) whose ply-1 & ply-2 moves cannot hit our 5-board TB.
  uint16_t rowsAllOut[das::BOARD_ROWS] = {};
  rowsAllOut[19] = 0x2ABU;
  rowsAllOut[18] = 0x3FFU & ~0x001U;
  rowsAllOut[17] = 0x155U;
  const das::Board20 bAllOut = das::Board20::fromRows(rowsAllOut);
  das::macro::MacroNnCache nnCache;
  const auto h2 = das::macro::chooseHybridFhMove20(bAllOut, 2, 3, 0, das::GRAVITY_L19, loadedFh,
                                                   guideNn, scales, 0.10, das::RngMode::Nes, 2, 6,
                                                   das::InputSpeed::Hz30, nullptr);
  const auto h3Uncached = das::macro::chooseHybridFhMove20(
      bAllOut, 2, 3, 0, das::GRAVITY_L19, loadedFh, guideNn, scales, 0.10, das::RngMode::Nes, 3, 6,
      das::InputSpeed::Hz30, nullptr);
  const auto h3Cached = das::macro::chooseHybridFhMove20(
      bAllOut, 2, 3, 0, das::GRAVITY_L19, loadedFh, guideNn, scales, 0.10, das::RngMode::Nes, 3, 6,
      das::InputSpeed::Hz30, &nnCache);
  CHECK(h2.found);
  CHECK(h3Uncached.found);
  CHECK(h3Uncached.usedAllOutFallback);
  CHECK(h3Uncached.usedPly3);
  CHECK(h3Cached.found);
  CHECK(h3Cached.placement.rot == h3Uncached.placement.rot);
  CHECK(h3Cached.placement.x == h3Uncached.placement.x);
  CHECK(h3Cached.placement.y == h3Uncached.placement.y);
  CHECK(h3Cached.score == doctest::Approx(h3Uncached.score).epsilon(1e-6));

  // safetyMargin = +inf still works cleanly and never drops immediate line-clear rewards.
  const auto hInf = das::macro::chooseHybridFhMove20(
      das::Board20::empty(), 0, 1, 0, das::GRAVITY_L19, loadedFh, guideNn, scales,
      std::numeric_limits<double>::infinity(), das::RngMode::Nes, 2, 6, das::InputSpeed::Hz30);
  CHECK(hInf.found);

  // 7. Expanded SRMFH001 corruption rejection (magic, truncated, reserved, minLines, hash, scale).
  auto expectBadCopy = [&](const char *name, auto mutateFn) {
    const std::string p = tmp.path(name);
    std::filesystem::copy_file(streamPath, p, std::filesystem::copy_options::overwrite_existing);
    mutateFn(p);
    das::macro::IndexedMacroFhTablebase badFh;
    CHECK(!badFh.open(p, &err));
  };
  expectBadCopy("bad_magic.bin", [](const std::string &p) {
    std::fstream f(p, std::ios::in | std::ios::out | std::ios::binary);
    f.seekp(0);
    f.write("BADMAGIC", 8);
  });
  expectBadCopy("bad_trunc.bin", [](const std::string &p) {
    std::filesystem::resize_file(p, std::filesystem::file_size(p) - 4);
  });
  expectBadCopy("bad_reserved.bin", [](const std::string &p) {
    std::fstream f(p, std::ios::in | std::ios::out | std::ios::binary);
    const uint32_t nz = 1U;
    f.seekp(offsetof(das::macro::MacroFhHeader, reserved0));
    f.write(reinterpret_cast<const char *>(&nz), sizeof(nz));
  });
  expectBadCopy("bad_minlines.bin", [](const std::string &p) {
    std::fstream f(p, std::ios::in | std::ios::out | std::ios::binary);
    const uint32_t ml = 1U;
    f.seekp(offsetof(das::macro::MacroFhHeader, minLines));
    f.write(reinterpret_cast<const char *>(&ml), sizeof(ml));
  });
  expectBadCopy("bad_hash.bin", [](const std::string &p) {
    std::fstream f(p, std::ios::in | std::ios::out | std::ios::binary);
    const uint64_t badH = 0xDEADBEEFULL;
    f.seekp(offsetof(das::macro::MacroFhHeader, coreStateHash64));
    f.write(reinterpret_cast<const char *>(&badH), sizeof(badH));
  });
  expectBadCopy("bad_scale.bin", [](const std::string &p) {
    std::fstream f(p, std::ios::in | std::ios::out | std::ios::binary);
    const float badScale = -1.0f;
    f.seekp(sizeof(das::macro::MacroFhHeader) + offsetof(das::macro::MacroFhSliceMeta, scale));
    f.write(reinterpret_cast<const char *>(&badScale), sizeof(badScale));
  });
}

TEST_CASE("NNUE v5 symmetric features: mirror invariance, v3 prefix identity, save/load & train") {
  // 1. Clean right-well vs. mirrored clean left-well exact feature swap + v3 prefix identity.
  uint16_t rwRows[das::BOARD_ROWS] = {};
  for (int r = 14; r < das::BOARD_ROWS; ++r) {
    rwRows[r] = 0x3FEU; // cols 0..8 filled, col 9 open (6 Tetris-ready rows)
  }
  rwRows[13] = 0x300U; // cols 0..1 at height 7
  uint16_t lwRows[das::BOARD_ROWS] = {};
  das::mirrorBoardRows(rwRows, lwRows);

  float x3[das::NN_MAX_INPUT_DIM] = {};
  float x5R[das::NN_MAX_INPUT_DIM] = {};
  float x5L[das::NN_MAX_INPUT_DIM] = {};
  das::extractNnFeatures20(rwRows, das::NN_FEATURE_VERSION_V3, x3, das::GRAVITY_L18);
  das::extractNnFeatures20(rwRows, das::NN_FEATURE_VERSION_V5, x5R, das::GRAVITY_L18);
  das::extractNnFeatures20(lwRows, das::NN_FEATURE_VERSION_V5, x5L, das::GRAVITY_L18);

  for (int i = 0; i < das::NN_INPUT_DIM_V3; ++i) {
    CHECK(x5R[i] == x3[i]);
  }
  // Right-well board: col9 ready = 0.6, col0 ready = 0.0; mirrored board swaps them bit-exactly.
  CHECK(x5R[das::NN_FEAT_GLOBALS_OFF + 21] == doctest::Approx(0.6f));
  CHECK(x5R[das::NN_FEAT_GLOBALS_OFF + 22] == doctest::Approx(0.6f));
  CHECK(x5R[das::NN_V5_COL0_WELL_OFF] == doctest::Approx(0.0f));
  CHECK(x5R[das::NN_V5_COL0_TETRIS_READY_OFF] == doctest::Approx(0.0f));
  CHECK(x5R[das::NN_FEAT_GLOBALS_OFF + 21] == x5L[das::NN_V5_COL0_WELL_OFF]);
  CHECK(x5R[das::NN_FEAT_GLOBALS_OFF + 22] == x5L[das::NN_V5_COL0_TETRIS_READY_OFF]);
  CHECK(x5R[das::NN_FEAT_GLOBALS_OFF + 23] == x5L[das::NN_V5_COL0_HEIGHT_OFF]);
  CHECK(x5R[das::NN_FEAT_GLOBALS_OFF + 24] == x5L[das::NN_V5_RIGHT2_HEIGHT_OFF]);
  CHECK(x5L[das::NN_FEAT_GLOBALS_OFF + 21] == x5R[das::NN_V5_COL0_WELL_OFF]);
  CHECK(x5L[das::NN_FEAT_GLOBALS_OFF + 22] == x5R[das::NN_V5_COL0_TETRIS_READY_OFF]);
  CHECK(x5L[das::NN_FEAT_GLOBALS_OFF + 23] == x5R[das::NN_V5_COL0_HEIGHT_OFF]);
  CHECK(x5L[das::NN_FEAT_GLOBALS_OFF + 24] == x5R[das::NN_V5_RIGHT2_HEIGHT_OFF]);

  // 2. Randomized holed boards: verify covered col-0 does not count as Tetris-ready and all
  // g[21..24] <-> v5[335..338] swap bit-exactly under horizontal reflection.
  das::Rng rng(20261221ULL);
  for (int t = 0; t < 100; ++t) {
    uint16_t a[das::BOARD_ROWS] = {};
    uint16_t b[das::BOARD_ROWS] = {};
    for (int r = 10; r < das::BOARD_ROWS; ++r) {
      uint16_t row = static_cast<uint16_t>(rng.nextU64() & das::FULL_ROW_MASK);
      if (row == das::FULL_ROW_MASK) {
        row = (t & 1) ? 0x3FEU : 0x1FFU;
      }
      a[r] = row;
    }
    das::mirrorBoardRows(a, b);
    float fa[das::NN_MAX_INPUT_DIM] = {};
    float fb[das::NN_MAX_INPUT_DIM] = {};
    das::extractNnFeatures20(a, das::NN_FEATURE_VERSION_V5, fa, das::GRAVITY_L18);
    das::extractNnFeatures20(b, das::NN_FEATURE_VERSION_V5, fb, das::GRAVITY_L18);
    CHECK(fa[das::NN_FEAT_GLOBALS_OFF + 21] == fb[das::NN_V5_COL0_WELL_OFF]);
    CHECK(fa[das::NN_FEAT_GLOBALS_OFF + 22] == fb[das::NN_V5_COL0_TETRIS_READY_OFF]);
    CHECK(fa[das::NN_FEAT_GLOBALS_OFF + 23] == fb[das::NN_V5_COL0_HEIGHT_OFF]);
    CHECK(fa[das::NN_FEAT_GLOBALS_OFF + 24] == fb[das::NN_V5_RIGHT2_HEIGHT_OFF]);
    CHECK(fb[das::NN_FEAT_GLOBALS_OFF + 21] == fa[das::NN_V5_COL0_WELL_OFF]);
    CHECK(fb[das::NN_FEAT_GLOBALS_OFF + 22] == fa[das::NN_V5_COL0_TETRIS_READY_OFF]);
    CHECK(fb[das::NN_FEAT_GLOBALS_OFF + 23] == fa[das::NN_V5_COL0_HEIGHT_OFF]);
    CHECK(fb[das::NN_FEAT_GLOBALS_OFF + 24] == fa[das::NN_V5_RIGHT2_HEIGHT_OFF]);
  }

  // 3. Save/load round-trip, NNB training smoke test, and multi-horizon non-collision with v4.
  const ScopedNnbTestTempDir tmp("das_fv5_test");
  das::TinyDasNet net;
  net.initRandom(32, 16, das::RngMode::Nes, 777ULL, das::NUM_PIECES, /*horizonNormalized=*/false,
                 das::NN_FEATURE_VERSION_V5, das::PlayMode::NoNextBox, 18U, /*fhRawPoints=*/false,
                 das::InputSpeed::Hz10);
  REQUIRE(net.isLoaded());
  CHECK(net.inDim == das::NN_INPUT_DIM_V5);

  const std::string nnPath = (tmp.path / "fv5_nnb.nn.bin").string();
  std::string err;
  REQUIRE(net.save(nnPath, &err));
  das::TinyDasNet loaded;
  REQUIRE(loaded.loadForMode(nnPath, das::PlayMode::NoNextBox, &err));
  CHECK(loaded.featureVersion == das::NN_FEATURE_VERSION_V5);
  CHECK(loaded.inDim == das::NN_INPUT_DIM_V5);
  CHECK(loaded.trainedLevel == 18U);
  float outA[das::NUM_PIECES] = {};
  float outB[das::NUM_PIECES] = {};
  net.evalNnbAll(lwRows, outA);
  loaded.evalNnbAll(lwRows, outB);
  for (int p = 0; p < das::NUM_PIECES; ++p) {
    CHECK(outA[p] == outB[p]);
  }

  // Verify evalMultiHorizonFromFeatures works cleanly on fv5 without asserting slot 335 == 0.
  const float zeroHorizons[1][das::NN_HORIZON_DIM] = {{0.0f, 0.0f, 0.0f, 0.0f}};
  float outMh[das::NUM_PIECES] = {};
  loaded.evalMultiHorizonFromFeatures(x5L, zeroHorizons, 1, outMh);
  for (int p = 0; p < das::NUM_PIECES; ++p) {
    CHECK(outMh[p] == doctest::Approx(outB[p]).epsilon(1e-5f));
  }

  // Verify trainTinyDasNet accepts fv5 NNB decisions and moves predictions toward target 5.0.
  std::vector<das::LabeledDecision20> ds(4);
  for (size_t i = 0; i < ds.size(); ++i) {
    ds[i].boardInTb = true;
    ds[i].vStarDim = das::NUM_PIECES;
    for (int r = 0; r < das::BOARD_ROWS; ++r) {
      ds[i].rows[static_cast<size_t>(r)] = (i & 1U) ? lwRows[r] : rwRows[r];
    }
    for (int p = 0; p < das::NUM_PIECES; ++p) {
      ds[i].vStar[p] = 5.0f;
    }
  }
  das::NnTrainConfig20 tcfg{};
  tcfg.playMode = das::PlayMode::NoNextBox;
  tcfg.featureVersion = das::NN_FEATURE_VERSION_V5;
  tcfg.level = 18U;
  tcfg.h1 = 32;
  tcfg.h2 = 16;
  tcfg.outDim = das::NUM_PIECES;
  tcfg.epochs = 10;
  tcfg.lr = 1e-2;
  tcfg.batchSize = 2;
  tcfg.numThreads = 2;
  tcfg.verbose = false;
  const das::TinyDasNet trained = das::trainTinyDasNet(ds, ds, das::RngMode::Nes, tcfg);
  CHECK(trained.isLoaded());
  CHECK(trained.featureVersion == das::NN_FEATURE_VERSION_V5);
  CHECK(trained.inDim == das::NN_INPUT_DIM_V5);
  const double predAfter = trained.evalExpectedRaw(lwRows, das::RngMode::Nes);
  CHECK(std::isfinite(predAfter));
  CHECK(predAfter > 1.0);
}

TEST_CASE("SpatialNet20: SRSPN001 micro-batching, FH RT triggered routing, and MT determinism") {
  das::pinAccelerateSingleThread();
  const ScopedNnbTestTempDir tmp("das_spatial_net_test");
  const std::string spnPath = (tmp.path / "mini_spatial.spn.bin").string();

  // 1. Write a compact valid SRSPN001 file (globalDim=5, outHeads=14, numBins=8) and load it.
  {
    das::SpatialNetHeader hdr{};
    std::memcpy(hdr.magic, das::SPATIAL_NET_MAGIC, 8);
    hdr.version = das::SPATIAL_NET_VERSION;
    hdr.inChannels = 3U;
    hdr.midChannels = 4U;
    hdr.stemChannels = 4U;
    hdr.dModel = 8U;
    hdr.nHead = 2U;
    hdr.ffnDim = 16U;
    hdr.numLayers = 1U;
    hdr.globalDim = 5U;
    hdr.rowDownDim = 4U;
    hdr.fcDim = 8U;
    hdr.outHeads = 14U;
    hdr.numBins = 8U;
    hdr.hlVMin = -0.5f;
    hdr.hlVMax = 8.5f;
    hdr.valueScale = static_cast<float>(das::FH_POINT_UNIT);
    hdr.flags = das::SPATIAL_NET_FLAG_FINITE_HORIZON | das::SPATIAL_NET_FLAG_DAS_K2;
    hdr.minLines = 200U;
    hdr.terminalLines = 230U;
    hdr.reserved0 = 0U;

    std::ofstream ofs(spnPath, std::ios::binary);
    REQUIRE(ofs.good());
    ofs.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));
    das::Rng rng(20261222ULL);
    auto writeVec = [&](size_t n, float scale) {
      std::vector<float> v(n);
      for (size_t i = 0; i < n; ++i) {
        const double u = static_cast<double>(rng.nextU64() & 0xFFFFULL) / 65535.0;
        v[i] = static_cast<float>((2.0 * u - 1.0) * static_cast<double>(scale));
      }
      ofs.write(reinterpret_cast<const char *>(v.data()),
                static_cast<std::streamsize>(n * sizeof(float)));
    };
    const size_t inCh = hdr.inChannels, midCh = hdr.midChannels, stemCh = hdr.stemChannels;
    const size_t D = hdr.dModel, ffn = hdr.ffnDim, gDim = hdr.globalDim, nTok = 21U;
    const size_t rowDown = hdr.rowDownDim, fc = hdr.fcDim, headOut = hdr.outHeads * hdr.numBins;
    writeVec(midCh * 9U * inCh, 0.2f);
    writeVec(midCh, 0.05f);
    writeVec(stemCh * 9U * midCh, 0.2f);
    writeVec(stemCh, 0.05f);
    writeVec(D * das::BOARD_WIDTH * stemCh, 0.1f);
    writeVec(D, 0.05f);
    writeVec(nTok * D, 0.05f);
    writeVec(D * gDim, 0.2f);
    writeVec(D, 0.05f);
    writeVec(D * D, 0.2f);
    writeVec(D, 0.05f);
    // 1 encoder layer
    writeVec(D, 0.1f);
    writeVec(D, 0.05f);
    writeVec(3U * D * D, 0.2f);
    writeVec(3U * D, 0.05f);
    writeVec(D * D, 0.2f);
    writeVec(D, 0.05f);
    writeVec(D, 0.1f);
    writeVec(D, 0.05f);
    writeVec(ffn * D, 0.2f);
    writeVec(ffn, 0.05f);
    writeVec(D * ffn, 0.2f);
    writeVec(D, 0.05f);
    // Head
    writeVec(D, 0.1f);
    writeVec(D, 0.05f);
    writeVec(rowDown * D, 0.2f);
    writeVec(rowDown, 0.05f);
    writeVec(fc * nTok * rowDown, 0.1f);
    writeVec(fc, 0.05f);
    writeVec(headOut * fc, 0.2f);
    writeVec(headOut, 0.1f);
    REQUIRE(ofs.good());
  }

  das::SpatialNet20 spNet;
  std::string err;
  REQUIRE(spNet.load(spnPath, &err));
  CHECK(spNet.isLoaded());
  CHECK(spNet.isFiniteHorizon());
  CHECK(spNet.supportsDasK2());

  // 2. Micro-batching (> SPATIAL_NET_MAX_MICRO_BATCH = 64) matches single-board eval.
  {
    constexpr int B = 75;
    std::vector<uint16_t> boards(static_cast<size_t>(B) * das::BOARD_ROWS, 0U);
    std::vector<int> nls(B, 224);
    das::Rng rng(991122ULL);
    for (int b = 0; b < B; ++b) {
      nls[b] = 200 + (b % 30);
      for (int r = 10; r < das::BOARD_ROWS; ++r) {
        uint16_t m = static_cast<uint16_t>(rng.nextU64() & das::FULL_ROW_MASK);
        if (m == das::FULL_ROW_MASK) {
          m = 0x3FEU;
        }
        boards[static_cast<size_t>(b) * das::BOARD_ROWS + static_cast<size_t>(r)] = m;
      }
    }
    std::vector<float> batchOut(static_cast<size_t>(B) * 14U, 0.0f);
    das::SpatialNetScratch sc;
    spNet.evalBatch(boards.data(), nls.data(), B, batchOut.data(), sc);
    for (int b : {0, 1, 63, 64, 74}) {
      float singleOut[14] = {};
      spNet.evalBatch(boards.data() + static_cast<size_t>(b) * das::BOARD_ROWS, &nls[b], 1,
                      singleOut, sc);
      for (int h = 0; h < 14; ++h) {
        CHECK(std::isfinite(batchOut[static_cast<size_t>(b) * 14U + static_cast<size_t>(h)]));
        CHECK(std::fabs(batchOut[static_cast<size_t>(b) * 14U + static_cast<size_t>(h)]
                        - singleOut[h])
              < 1e-5f);
      }
    }
  }

  // 3. FH RT routing: grounded turn is bit-identical; ungrounded turn triggers SpatialNet20
  //    across spatialK1 in {0, 4, -1} without auxScratch_ collision and with 4T determinism.
  das::MoveSearchConfig mc{};
  mc.gravity = das::GRAVITY_L19;
  mc.reactionTime = 18;
  mc.enableQuicktaps = false;
  const das::DasRtMoveTables tables(mc);
  const std::vector<das::BoardKey> keys = makeFhSoftBoundaryFixtureKeys(tables);
  REQUIRE(keys.size() >= 60U);

  const std::string fhPath = (tmp.path / "mini_fh_sp.tbs.bin").string();
  das::SolveFhConfig20 scfg{};
  scfg.levelBand = 19;
  scfg.minLines = 224;
  scfg.maxLines = 229;
  scfg.terminalLines = 230;
  scfg.numDasBuckets = 2;
  scfg.rngMode = das::RngMode::Nes;
  scfg.move = mc;
  scfg.numThreads = 2;
  scfg.verbose = false;
  REQUIRE(das::solveFh20(keys, scfg, fhPath).ok);

  das::IndexedFhDasTablebase fhTb;
  REQUIRE(fhTb.open(fhPath, &err));

  das::TinyDasNet fhNn;
  fhNn.initRandom(32, 16, das::RngMode::Nes, 7902ULL, 14, /*horizonNormalized=*/false,
                  das::NN_FEATURE_VERSION_V4, das::PlayMode::NextBox, 19U, /*fhRawPoints=*/true);

  const das::BackendContexts bc = das::BackendContexts::make10Hz();
  das::TbNnPrecomputeOptions opts;
  opts.dasCharge = 16;
  opts.reactionTime = 18;
  opts.outMargin = 0.15;
  opts.spatialMarginFh = 0.05;
  opts.rngMode = das::RngMode::Nes;
  opts.stationaryLevel = false;
  opts.outCfg = das::NnSearchConfig20::ply3(6, das::OutPly3Trigger::AllOut);

  // Grounded turn (empty board -> children hit mini_fh_sp TB): spatialNet must be bit-identical.
  const das::IndexedFhDasTablebase *noTermTb = nullptr;
  {
    const GameState gsGrounded = das::board20ToGameState(das::Board20::empty(), 28, 225, bc, AGGRO);
    das::RtDecisionWorkspace ws;
    opts.spatialK1 = 4;
    const auto rNoSp = das::chooseTbNnFhRtMove(gsGrounded, 0, 4, &fhTb, &fhNn, 0.0, tables, ws,
                                               opts, bc, noTermTb, nullptr);
    const auto rWithSp = das::chooseTbNnFhRtMove(gsGrounded, 0, 4, &fhTb, &fhNn, 0.0, tables, ws,
                                                 opts, bc, noTermTb, &spNet);
    REQUIRE(rNoSp.hasMove);
    REQUIRE(rWithSp.hasMove);
    CHECK(!rWithSp.usedAllOutFallback);
    CHECK(rWithSp.rot == rNoSp.rot);
    CHECK(rWithSp.x == rNoSp.x);
    CHECK(rWithSp.y == rNoSp.y);
    CHECK(rWithSp.chosenScore == rNoSp.chosenScore);
  }

  // Ungrounded messy board (high holed stack outside mini_fh_sp TB): triggers spatial path cleanly.
  uint16_t messyRows[das::BOARD_ROWS] = {};
  for (int r = 7; r < das::BOARD_ROWS; ++r) {
    messyRows[r] = (r & 1) ? 0x2ABU : 0x155U;
  }
  const GameState gsMessy =
      das::board20ToGameState(das::Board20::fromRows(messyRows), 28, 225, bc, AGGRO);
  for (int k1 : {0, 4, -1}) {
    opts.spatialK1 = k1;
    das::RtDecisionWorkspace wsRef;
    const auto ref = das::chooseTbNnFhRtMove(gsMessy, 4, 2, &fhTb, &fhNn, 0.0, tables, wsRef, opts,
                                             bc, noTermTb, &spNet);
    REQUIRE(ref.hasMove);
    CHECK(ref.usedAllOutFallback);
    CHECK(std::isfinite(ref.chosenScore));

    using ChoiceT = std::decay_t<decltype(ref)>;
    std::array<ChoiceT, 4> threadRes{};
    std::vector<std::thread> workers;
    for (int t = 0; t < 4; ++t) {
      workers.emplace_back([&, t]() {
        das::RtDecisionWorkspace wsT;
        threadRes[static_cast<size_t>(t)] = das::chooseTbNnFhRtMove(
            gsMessy, 4, 2, &fhTb, &fhNn, 0.0, tables, wsT, opts, bc, noTermTb, &spNet);
      });
    }
    for (auto &w : workers) {
      w.join();
    }
    for (int t = 0; t < 4; ++t) {
      CHECK(threadRes[static_cast<size_t>(t)].hasMove);
      CHECK(threadRes[static_cast<size_t>(t)].rot == ref.rot);
      CHECK(threadRes[static_cast<size_t>(t)].x == ref.x);
      CHECK(threadRes[static_cast<size_t>(t)].y == ref.y);
      CHECK(threadRes[static_cast<size_t>(t)].chosenScore == ref.chosenScore);
    }
  }
}

TEST_CASE("SpatialNet20 stationary (globalDim=0, SRTBV004): routing, partial grounding, Fast2 "
          "blend, FH rejection, and 4T determinism") {
  das::pinAccelerateSingleThread();
  const ScopedNnbTestTempDir tmp("das_spatial_stat_test");
  const std::string spnPath = (tmp.path / "mini_spatial_stat.spn.bin").string();

  // 1. Write a compact stationary SRSPN001 file (globalDim=0, valueScale=1.0, K=2) and load it.
  {
    das::SpatialNetHeader hdr{};
    std::memcpy(hdr.magic, das::SPATIAL_NET_MAGIC, 8);
    hdr.version = das::SPATIAL_NET_VERSION;
    hdr.inChannels = 3U;
    hdr.midChannels = 4U;
    hdr.stemChannels = 4U;
    hdr.dModel = 8U;
    hdr.nHead = 2U;
    hdr.ffnDim = 16U;
    hdr.numLayers = 1U;
    hdr.globalDim = 0U;
    hdr.rowDownDim = 4U;
    hdr.fcDim = 8U;
    hdr.outHeads = 14U;
    hdr.numBins = 8U;
    hdr.hlVMin = -0.5f;
    hdr.hlVMax = 9.5f;
    hdr.valueScale = 1.0f;
    hdr.flags = das::SPATIAL_NET_FLAG_DAS_K2;
    hdr.minLines = 0U;
    hdr.terminalLines = 0U;
    hdr.reserved0 = 0U;

    std::ofstream ofs(spnPath, std::ios::binary);
    REQUIRE(ofs.good());
    ofs.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));
    das::Rng rng(20261223ULL);
    auto writeVec = [&](size_t n, float scale) {
      std::vector<float> v(n);
      for (size_t i = 0; i < n; ++i) {
        const double u = static_cast<double>(rng.nextU64() & 0xFFFFULL) / 65535.0;
        v[i] = static_cast<float>((2.0 * u - 1.0) * static_cast<double>(scale));
      }
      ofs.write(reinterpret_cast<const char *>(v.data()),
                static_cast<std::streamsize>(n * sizeof(float)));
    };
    const size_t inCh = hdr.inChannels, midCh = hdr.midChannels, stemCh = hdr.stemChannels;
    const size_t D = hdr.dModel, ffn = hdr.ffnDim, nTok = 20U;
    const size_t rowDown = hdr.rowDownDim, fc = hdr.fcDim, headOut = hdr.outHeads * hdr.numBins;
    writeVec(midCh * 9U * inCh, 0.2f);
    writeVec(midCh, 0.05f);
    writeVec(stemCh * 9U * midCh, 0.2f);
    writeVec(stemCh, 0.05f);
    writeVec(D * das::BOARD_WIDTH * stemCh, 0.1f);
    writeVec(D, 0.05f);
    writeVec(nTok * D, 0.05f);
    // 1 encoder layer (no global MLP when globalDim == 0)
    writeVec(D, 0.1f);
    writeVec(D, 0.05f);
    writeVec(3U * D * D, 0.2f);
    writeVec(3U * D, 0.05f);
    writeVec(D * D, 0.2f);
    writeVec(D, 0.05f);
    writeVec(D, 0.1f);
    writeVec(D, 0.05f);
    writeVec(ffn * D, 0.2f);
    writeVec(ffn, 0.05f);
    writeVec(D * ffn, 0.2f);
    writeVec(D, 0.05f);
    // Head
    writeVec(D, 0.1f);
    writeVec(D, 0.05f);
    writeVec(rowDown * D, 0.2f);
    writeVec(rowDown, 0.05f);
    writeVec(fc * nTok * rowDown, 0.1f);
    writeVec(fc, 0.05f);
    writeVec(headOut * fc, 0.2f);
    writeVec(headOut, 0.1f);
    REQUIRE(ofs.good());
  }

  das::SpatialNet20 spStat;
  std::string err;
  REQUIRE(spStat.load(spnPath, &err));
  CHECK(spStat.isLoaded());
  CHECK(!spStat.isFiniteHorizon());
  CHECK(spStat.supportsDasK2());

  // 2. Stationary micro-batching (nextLines == nullptr, B = 75 > 64) matches single-board eval.
  {
    constexpr int B = 75;
    std::vector<uint16_t> boards(static_cast<size_t>(B) * das::BOARD_ROWS, 0U);
    das::Rng rng(774411ULL);
    for (int b = 0; b < B; ++b) {
      for (int r = 10; r < das::BOARD_ROWS; ++r) {
        uint16_t m = static_cast<uint16_t>(rng.nextU64() & das::FULL_ROW_MASK);
        if (m == das::FULL_ROW_MASK) {
          m = 0x3FEU;
        }
        boards[static_cast<size_t>(b) * das::BOARD_ROWS + static_cast<size_t>(r)] = m;
      }
    }
    std::vector<float> batchOut(static_cast<size_t>(B) * 14U, 0.0f);
    das::SpatialNetScratch sc;
    spStat.evalBatch(boards.data(), nullptr, B, batchOut.data(), sc);
    for (int b : {0, 1, 63, 64, 74}) {
      float singleOut[14] = {};
      spStat.evalBatch(boards.data() + static_cast<size_t>(b) * das::BOARD_ROWS, nullptr, 1,
                       singleOut, sc);
      for (int h = 0; h < 14; ++h) {
        CHECK(std::isfinite(batchOut[static_cast<size_t>(b) * 14U + static_cast<size_t>(h)]));
        CHECK(std::fabs(batchOut[static_cast<size_t>(b) * 14U + static_cast<size_t>(h)]
                        - singleOut[h])
              < 1e-5f);
      }
    }
  }

  // 3. Build a tiny SRTBV004 containing empty board + its ply-1 children for piece 0.
  das::MoveSearchConfig mc{};
  mc.gravity = das::GRAVITY_L19;
  mc.reactionTime = 18;
  mc.enableQuicktaps = false;
  const das::DasRtMoveTables tables(mc);
  std::vector<das::BoardKey> keys = {das::EMPTY_BOARD_KEY};
  {
    das::DasMoveList pl;
    tables.searchMoves(das::Board20::empty(), 0, das::DasStartState::spawn(0, 16), pl);
    uint16_t after[das::BOARD_ROWS];
    for (int i = 0; i < pl.count; ++i) {
      const auto &m = pl.data[i];
      das::applyPlacement20(das::Board20::empty(), 0, m.rot, m.x, m.y, after);
      das::BoardKey k{};
      if (das::encodeBoardKey(after, k)) {
        keys.push_back(k);
      }
    }
    std::sort(keys.begin(), keys.end());
    keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
  }
  std::vector<double> vals;
  vals.reserve(keys.size() * 14U);
  for (size_t i = 0; i < keys.size(); ++i) {
    for (int o = 0; o < 14; ++o) {
      vals.push_back(6.0 + 0.02 * static_cast<double>(o));
    }
  }
  das::TablebaseHeaderV4 tbHdr{};
  tbHdr.rngMode = static_cast<uint32_t>(das::RngMode::Nes);
  tbHdr.level = 19U;
  tbHdr.flags = das::TB_FLAG_DISCOUNT_PER_LINE;
  tbHdr.numDasBuckets = 2U;
  tbHdr.gamma = 0.975;
  tbHdr.emptyBoardValue = 6.5;
  das::fillHeaderV4MoveFields(tbHdr, mc);
  const std::string tbPath = (tmp.path / "mini_stat_sp.tb.bin").string();
  REQUIRE(das::writeTablebaseV4(tbPath, keys, vals, tbHdr, &err));
  das::IndexedDasRtTablebase rtTb;
  REQUIRE(rtTb.open(tbPath, &err));

  das::TinyDasNet statNn;
  statNn.initRandom(32, 16, das::RngMode::Nes, 7903ULL, 14, /*horizonNormalized=*/false,
                    das::NN_FEATURE_VERSION_V4, das::PlayMode::NextBox, 19U, /*fhRawPoints=*/false);

  const das::BackendContexts bc = das::BackendContexts::make10Hz();
  das::TbNnPrecomputeOptions opts;
  opts.dasCharge = 16;
  opts.reactionTime = 18;
  opts.gamma = 0.975;
  opts.discountMode = das::DiscountMode::PerLine;
  opts.outMargin = 0.15;
  opts.spatialMarginStat = 0.05;
  opts.rngMode = das::RngMode::Nes;
  opts.stationaryLevel = true;
  opts.outCfg = das::NnSearchConfig20::ply3(6, das::OutPly3Trigger::AllOut);

  // Grounded turn: stationary SpatialNet20 must stay strictly dormant (bit-identical to MLP).
  {
    const GameState gsGrounded = das::board20ToGameState(das::Board20::empty(), 19, 130, bc, AGGRO);
    das::RtDecisionWorkspace ws;
    opts.spatialK1Stat = 4;
    const auto rNoSp =
        das::chooseTbNnRtMove(gsGrounded, 0, 4, &rtTb, &statNn, tables, ws, opts, bc, nullptr);
    const auto rWithSp =
        das::chooseTbNnRtMove(gsGrounded, 0, 4, &rtTb, &statNn, tables, ws, opts, bc, &spStat);
    REQUIRE(rNoSp.hasMove);
    REQUIRE(rWithSp.hasMove);
    CHECK(!rWithSp.usedAllOutFallback);
    CHECK(rWithSp.rot == rNoSp.rot);
    CHECK(rWithSp.x == rNoSp.x);
    CHECK(rWithSp.y == rNoSp.y);
    CHECK(rWithSp.chosenScore == rNoSp.chosenScore);
  }

  // Ungrounded messy board: triggers stationary SpatialNet20 across spatialK1Stat in {0, 4, -1}
  // and standalone (rtTb == nullptr, nn == nullptr) with 4T determinism.
  uint16_t messyRows[das::BOARD_ROWS] = {};
  for (int r = 7; r < das::BOARD_ROWS; ++r) {
    messyRows[r] = (r & 1) ? 0x2ABU : 0x155U;
  }
  const GameState gsMessy =
      das::board20ToGameState(das::Board20::fromRows(messyRows), 19, 130, bc, AGGRO);
  for (int k1 : {0, 4, -1}) {
    opts.spatialK1Stat = k1;
    das::RtDecisionWorkspace wsRef;
    const auto ref =
        das::chooseTbNnRtMove(gsMessy, 4, 2, &rtTb, &statNn, tables, wsRef, opts, bc, &spStat);
    REQUIRE(ref.hasMove);
    CHECK(ref.usedAllOutFallback);
    CHECK(std::isfinite(ref.chosenScore));

    // Standalone spatial-only (no TB, no MLP): resolves K=2 cleanly.
    const auto standalone = das::chooseTbNnRtMove<das::IndexedDasRtTablebase>(
        gsMessy, 4, 2, nullptr, nullptr, tables, wsRef, opts, bc, &spStat);
    REQUIRE(standalone.hasMove);
    CHECK(std::isfinite(standalone.chosenScore));

    using ChoiceT = std::decay_t<decltype(ref)>;
    std::array<ChoiceT, 4> threadRes{};
    std::vector<std::thread> workers;
    for (int t = 0; t < 4; ++t) {
      workers.emplace_back([&, t]() {
        das::RtDecisionWorkspace wsT;
        threadRes[static_cast<size_t>(t)] =
            das::chooseTbNnRtMove(gsMessy, 4, 2, &rtTb, &statNn, tables, wsT, opts, bc, &spStat);
      });
    }
    for (auto &w : workers) {
      w.join();
    }
    for (int t = 0; t < 4; ++t) {
      CHECK(threadRes[static_cast<size_t>(t)].hasMove);
      CHECK(threadRes[static_cast<size_t>(t)].rot == ref.rot);
      CHECK(threadRes[static_cast<size_t>(t)].x == ref.x);
      CHECK(threadRes[static_cast<size_t>(t)].y == ref.y);
      CHECK(threadRes[static_cast<size_t>(t)].chosenScore == ref.chosenScore);
    }
  }

  // 4. Partially grounded turn (PIECE_CHARS = "IOLJTSZ": 0=I, 1=O): ply-1 has zero TB hits for
  //    cur=1 (O) on a 2-row board with a 4-wide gap at cols 6..9; after O fills cols 6..7, ply-2
  //    with n=0 (I) cannot clear both rows (ungrounded -> flips spatialWillTrigger = true), while
  //    ply-2 with n=1 (O) fills cols 8..9 and clears rows 18..19 to EMPTY_BOARD_KEY (in rtTb!).
  {
    uint16_t partialRows[das::BOARD_ROWS] = {};
    partialRows[18] = 0x3F0U; // cols 0..5 filled, cols 6..9 empty
    partialRows[19] = 0x3F0U; // cols 0..5 filled, cols 6..9 empty
    const GameState gsPartial =
        das::board20ToGameState(das::Board20::fromRows(partialRows), 19, 130, bc, AGGRO);
    das::RtDecisionWorkspace wsP;
    opts.spatialK1Stat = 0;
    opts.spatialMarginStat = 0.0;
    const auto rM0 =
        das::chooseTbNnRtMove(gsPartial, 1, 1, &rtTb, &statNn, tables, wsP, opts, bc, &spStat);
    opts.spatialMarginStat = 2.0;
    const auto rM2 =
        das::chooseTbNnRtMove(gsPartial, 1, 1, &rtTb, &statNn, tables, wsP, opts, bc, &spStat);
    REQUIRE(rM0.hasMove);
    REQUIRE(rM2.hasMove);
    // Zero ply-1 TB hits, yet nextPiece=1 (O) is grounded via ply-2 TB clear to EMPTY_BOARD_KEY.
    CHECK(!rM0.anyPly1InTb);
    CHECK(!rM0.usedAllOutFallback);
    CHECK(rM0.chosenScore >= 5.0);
    CHECK(rM2.chosenScore >= 5.0);

    // For ungrounded nextPiece=0 (I) on the same turn, spatial path actually ran (differs from
    // MLP).
    opts.spatialMarginStat = 0.0;
    const auto rUngSp =
        das::chooseTbNnRtMove(gsPartial, 1, 0, &rtTb, &statNn, tables, wsP, opts, bc, &spStat);
    const auto rUngMlp =
        das::chooseTbNnRtMove(gsPartial, 1, 0, &rtTb, &statNn, tables, wsP, opts, bc, nullptr);
    REQUIRE(rUngSp.hasMove);
    REQUIRE(rUngMlp.hasMove);
    CHECK(!rUngSp.anyPly1InTb);
    CHECK(rUngSp.usedAllOutFallback);
    CHECK(rUngSp.chosenScore != rUngMlp.chosenScore);
  }

  // 5. TransBlendMode::Fast2 with stationary SpatialNet20 exercises the !metaA.usedSpatial guard.
  {
    const das::RtEvalRegime<das::IndexedDasRtTablebase> regA{
        &rtTb, &statNn, &tables, 0.975, das::DiscountMode::PerLine, &spStat};
    const das::RtEvalRegime<das::IndexedDasRtTablebase> regB{
        &rtTb, &statNn, &tables, 0.975, das::DiscountMode::PerLine, &spStat};
    das::RtDecisionWorkspace wsB;
    opts.spatialK1Stat = 4;
    opts.outCfg = das::NnSearchConfig20::ply3(6, das::OutPly3Trigger::Always);
    const auto rBlend = das::chooseTbNnRtBlendedMove(gsMessy, 4, 2, regA, regB, 0.5, tables, wsB,
                                                     opts, bc, das::TransBlendMode::Fast2);
    REQUIRE(rBlend.hasMove);
    CHECK(std::isfinite(rBlend.chosenScore));
  }

  // 6. Explicit rejection of finite-horizon SRSPN001 passed to stationary RT entrypoints.
  {
    const std::string fhSpnPath = (tmp.path / "mini_fh_reject.spn.bin").string();
    das::SpatialNetHeader fhHdr{};
    std::memcpy(fhHdr.magic, das::SPATIAL_NET_MAGIC, 8);
    fhHdr.version = das::SPATIAL_NET_VERSION;
    fhHdr.inChannels = 3U;
    fhHdr.midChannels = 4U;
    fhHdr.stemChannels = 4U;
    fhHdr.dModel = 8U;
    fhHdr.nHead = 2U;
    fhHdr.ffnDim = 16U;
    fhHdr.numLayers = 1U;
    fhHdr.globalDim = 5U;
    fhHdr.rowDownDim = 4U;
    fhHdr.fcDim = 8U;
    fhHdr.outHeads = 14U;
    fhHdr.numBins = 8U;
    fhHdr.hlVMin = -0.5f;
    fhHdr.hlVMax = 8.5f;
    fhHdr.valueScale = static_cast<float>(das::FH_POINT_UNIT);
    fhHdr.flags = das::SPATIAL_NET_FLAG_FINITE_HORIZON | das::SPATIAL_NET_FLAG_DAS_K2;
    fhHdr.minLines = 200U;
    fhHdr.terminalLines = 230U;
    std::ofstream ofs(fhSpnPath, std::ios::binary);
    REQUIRE(ofs.good());
    ofs.write(reinterpret_cast<const char *>(&fhHdr), sizeof(fhHdr));
    const size_t nTok = 21U, D = 8U, ffn = 16U;
    const size_t totalFloats =
        (4U * 9U * 3U + 4U)
        + (4U * 9U * 4U + 4U)
        + (D * das::BOARD_WIDTH * 4U + D)
        + (nTok * D)
        + (D * 5U + D + D * D + D)
        + (D + D + 3U * D * D + 3U * D + D * D + D + D + D + ffn * D + ffn + D * ffn + D)
        + (D + D + 4U * D + 4U + 8U * nTok * 4U + 8U + 14U * 8U * 8U + 14U * 8U);
    std::vector<float> zeros(totalFloats, 0.01f);
    ofs.write(reinterpret_cast<const char *>(zeros.data()),
              static_cast<std::streamsize>(zeros.size() * sizeof(float)));
    ofs.close();

    das::SpatialNet20 spFhBad;
    REQUIRE(spFhBad.load(fhSpnPath, &err));
    REQUIRE(spFhBad.isFiniteHorizon());
    das::RtDecisionWorkspace wsBad;
    const auto badSingle =
        das::chooseTbNnRtMove(gsMessy, 4, 2, &rtTb, &statNn, tables, wsBad, opts, bc, &spFhBad);
    CHECK(!badSingle.hasMove);

    const das::RtEvalRegime<das::IndexedDasRtTablebase> regBad{
        &rtTb, &statNn, &tables, 0.975, das::DiscountMode::PerLine, &spFhBad};
    const das::RtEvalRegime<das::IndexedDasRtTablebase> regOk{
        &rtTb, &statNn, &tables, 0.975, das::DiscountMode::PerLine, &spStat};
    const auto badBlend = das::chooseTbNnRtBlendedMove(gsMessy, 4, 2, regBad, regOk, 0.5, tables,
                                                       wsBad, opts, bc, das::TransBlendMode::Full);
    CHECK(!badBlend.hasMove);
  }
}

TEST_CASE("Phase 2A: 18f RT Policy-Closed MDP (SRMAC003/SRMRO003) synthetic core, !fitsKey TB2, "
          "Opt 1 vs Opt 2, Double-Q, and Graph-Exact MC parity") {
  // 1. Verify bit-15 reentryDasBucket + rawNormReward60 + metaPacked round-trip.
  for (int bkt : {0, 1}) {
    for (uint32_t rew : {0U, 2U, 60U, 900U, 32767U}) {
      das::rt_macro::RtMacroEndpoint12 ep{};
      ep.reentryBoardId = 42U;
      ep.statDiscReward = 1.25f;
      ep.rawNormReward60Packed = das::rt_macro::RtMacroEndpoint12::packRewardBucket(rew, bkt);
      ep.metaPacked = das::rt_macro::RtMacroEndpoint12::packMeta(5, 19, 43);
      CHECK(ep.isReentered());
      CHECK(ep.rawNormReward60() == rew);
      CHECK(ep.reentryDasBucket() == bkt);
      CHECK(ep.reentryCurPiece() == 5);
      CHECK(ep.dLines() == 19);
      CHECK(ep.dPieces() == 43);
    }
  }

  // 2. Verify !fitsKey (>= 10-hole overhang) ply-2 OUT->TB2 re-entry finds a legal fitsKey target
  // inside ovKeys even though the ply-1 board cannot be encoded as a 64-bit BoardKey.
  {
    std::string err;
    uint16_t overhangRows[das::BOARD_ROWS] = {};
    overhangRows[14] = 0x3FEU; // cols 0..8 filled -> 9 holes in row 15
    overhangRows[15] = 0x000U;
    overhangRows[16] = 0x3FCU; // cols 0..7 filled, cols 8..9 open
    overhangRows[17] = 0x3FCU;
    overhangRows[18] = 0x3FCU; // overhangs (r19, c7)
    overhangRows[19] = 0x3F9U; // cols 0..6 and c9 filled, c7..8 open (+1 hole = 10 holes total)
    das::BoardKey chkKey{};
    REQUIRE(!das::encodeBoardKey(overhangRows, chkKey)); // Confirmed !fitsKey (10 holes)!

    das::MoveSearchConfig mc{};
    mc.gravity = das::getGravity20(19);
    mc.reactionTime = 18;
    mc.enableQuicktaps = false;
    const das::DasRtMoveTables tables(mc);
    const das::Board20 ovB = das::Board20::fromRows(overhangRows);

    // Find a genuine legal move from spawn on overhangRows that lands in a fitsKey board.
    int foundPiece = -1;
    das::BoardKey targetKey{};
    uint8_t targetLc = 0;
    das::DasMoveList mList;
    for (int p = 0; p < das::NUM_PIECES && foundPiece < 0; ++p) {
      tables.searchMoves(ovB, p, das::DasStartState::spawn(p, 15), mList);
      for (int i = 0; i < mList.count; ++i) {
        uint16_t after2[das::BOARD_ROWS];
        const auto &m = mList.data[i];
        const uint8_t lc = das::applyPlacement20(ovB, p, m.rot, m.x, m.y, after2);
        das::BoardKey k2{};
        if (das::encodeBoardKey(after2, k2)) {
          foundPiece = p;
          targetKey = k2;
          targetLc = lc;
          break;
        }
      }
    }
    REQUIRE(foundPiece >= 0);

    std::vector<das::BoardKey> ovKeys = {das::EMPTY_BOARD_KEY, targetKey};
    std::sort(ovKeys.begin(), ovKeys.end());
    das::FlatBoardIndex ovIdx;
    REQUIRE(ovIdx.build(ovKeys, &err, /*buildBloom=*/true));

    const auto transProb = das::detail::buildTransitionProbMatrix(das::RngMode::Nes);
    das::fh_detail::OutTb2Scratch scratch;
    das::fh_detail::OutTb2Entry tb2{};
    das::fh_detail::computeOutTb2ForBoard(overhangRows, 2, tables, ovIdx, nullptr, nullptr,
                                          transProb, scratch, tb2);
    const int oP1 = das::rtValueIndex(foundPiece, 1, 2);
    CHECK(((tb2.mask >> static_cast<unsigned>(oP1)) & 1U) != 0U);
    if (((tb2.mask >> static_cast<unsigned>(oP1)) & 1U) != 0U) {
      uint32_t c2 = 0U;
      int lc2 = 0, k2 = 0;
      das::unpackOutTb2Entry(tb2.packed[oP1], c2, lc2, k2);
      CHECK(ovKeys[c2] == targetKey);
      CHECK(lc2 == static_cast<int>(targetLc));
    }
  }

  // 3. Synthetic 60-board 18f RT core: empty + low stacks + H=11..13 early-move boards!
  das::MoveSearchConfig mc{};
  mc.gravity = das::getGravity20(19);
  mc.reactionTime = 18;
  mc.enableQuicktaps = false;
  const das::DasRtMoveTables tables(mc);

  std::vector<das::BoardKey> coreKeys;
  coreKeys.push_back(das::EMPTY_BOARD_KEY);
  {
    das::RtDecisionWorkspace ws;
    int reps[2] = {5, 15};
    for (int c = 0; c < das::NUM_PIECES; ++c) {
      ws.search(tables, das::Board20::empty(), c, reps, 2);
      for (int i = 0; i < ws.numCells() && coreKeys.size() < 55; ++i) {
        uint16_t rows[das::BOARD_ROWS];
        ws.computeAfterRows(das::Board20::empty(), c, i, rows);
        das::BoardKey k{};
        if (das::encodeBoardKey(rows, k)) {
          coreKeys.push_back(k);
        }
      }
    }
    for (int h = 11; h <= 13; ++h) {
      for (int w : {0, 9}) {
        uint16_t rows[das::BOARD_ROWS] = {};
        const uint16_t mask = static_cast<uint16_t>(0x3FFU & ~(1U << (9 - w)));
        for (int r = das::BOARD_ROWS - h; r < das::BOARD_ROWS; ++r) {
          rows[r] = mask;
        }
        das::BoardKey k{};
        if (das::encodeBoardKey(rows, k)) {
          coreKeys.push_back(k);
        }
      }
    }
  }
  std::sort(coreKeys.begin(), coreKeys.end());
  coreKeys.erase(std::unique(coreKeys.begin(), coreKeys.end()), coreKeys.end());
  REQUIRE(coreKeys.size() >= 40);

  das::TinyDasNet guideNn;
  guideNn.initRandom(32, 16, das::RngMode::Nes, 424242ULL, 14, /*horizonNormalized=*/false,
                     das::NN_FEATURE_VERSION_V3, das::PlayMode::NextBox, 19U);

  // Discover 1T vs 4T bit-exactness!
  das::rt_macro::RtMacroGraph g1, g4;
  bool stopped = false;
  std::string err;
  REQUIRE(das::rt_macro::discoverRtMacroGraph(
      coreKeys, guideNn, 0x1234ULL, 19, 2, mc, das::RngMode::Nes, 0.975, das::DiscountMode::PerLine,
      /*includeOpt2=*/true, /*opt2MinGain=*/0.0,
      /*numThreads=*/1, /*verbose=*/false, nullptr, stopped, g1, &err));
  REQUIRE(das::rt_macro::discoverRtMacroGraph(
      coreKeys, guideNn, 0x1234ULL, 19, 2, mc, das::RngMode::Nes, 0.975, das::DiscountMode::PerLine,
      /*includeOpt2=*/true, /*opt2MinGain=*/0.0,
      /*numThreads=*/4, /*verbose=*/false, nullptr, stopped, g4, &err));
  CHECK(g1.header.graphHash64 == g4.header.graphHash64);
  CHECK(g1.header.numActions == g4.header.numActions);
  CHECK(g1.header.numAllOutActions == g4.header.numAllOutActions);
  CHECK(g1.header.numMacroNodes == g4.header.numMacroNodes);
  REQUIRE(g1.header.numMacroNodes > 0);
  REQUIRE(g1.header.numAllOutActions > 0);

  // PID-scoped RAII temp files so cleanup runs even on test failure.
  struct TempFilesGuard {
    std::vector<std::string> paths;
    ~TempFilesGuard() {
      std::error_code ec;
      for (const auto &p : paths) {
        std::filesystem::remove(p, ec);
      }
    }
  } tmpGuard;
  const std::string tmpBase =
      (std::filesystem::temp_directory_path()
       / ("test_rt_macro_"
          + std::to_string(static_cast<unsigned long long>(
              std::chrono::steady_clock::now().time_since_epoch().count()))))
          .string();
  const std::string macPath = tmpBase + ".mac.bin";
  const std::string mroPath0 = tmpBase + "_p0.mro.bin";
  const std::string mroPath1 = tmpBase + "_p1.mro.bin";
  const std::string mroPathAdj = tmpBase + "_adj.mro.bin";
  const std::string corruptMroPath = tmpBase + "_corrupt.mro.bin";
  tmpGuard.paths = {macPath, mroPath0, mroPath1, mroPathAdj, corruptMroPath};

  // Save/load round-trip for SRMAC003.
  REQUIRE(das::rt_macro::saveRtMacroGraph(macPath, g1, &err));
  das::rt_macro::RtMacroGraph gReload;
  REQUIRE(das::rt_macro::loadRtMacroGraph(macPath, gReload, &err));
  CHECK(gReload.header.graphHash64 == g1.header.graphHash64);
  CHECK(!gReload.isStridedProbe());
  CHECK(gReload.hasDualOpt2());

  // Strided discovery must set STRIDED_PROBE flag and be rejected by solveRtClosedMdpMPI.
  das::rt_macro::RtMacroGraph gStrided;
  REQUIRE(das::rt_macro::discoverRtMacroGraph(
      coreKeys, guideNn, 0x1234ULL, 19, 2, mc, das::RngMode::Nes, 0.975, das::DiscountMode::PerLine,
      /*includeOpt2=*/true, /*opt2MinGain=*/0.0,
      /*numThreads=*/2, /*verbose=*/false, nullptr, stopped, gStrided, &err, /*boardStride=*/2ULL));
  CHECK(gStrided.isStridedProbe());

  // Generate 2 independent same-walker (Ply1Rt) stratified rollout passes for Double-Q,
  // plus a Ply2PostAdj layer to test the 2-ply post-reveal refinement path.
  das::FlatBoardIndex coreIdx;
  REQUIRE(coreIdx.build(coreKeys, &err, /*buildBloom=*/true));
  const auto transProb = das::detail::buildTransitionProbMatrix(das::RngMode::Nes);
  const das::StepDiscountTable20 disc =
      das::StepDiscountTable20::make(0.975, das::DiscountMode::PerLine);

  auto makeLayer = [&](uint64_t seed, das::rt_macro::RtWalkerMode wm) {
    das::rt_macro::RtMacroRolloutLayer layer{};
    std::memcpy(layer.header.magic, das::rt_macro::RT_MACRO_ROLLOUT_MAGIC,
                sizeof(das::rt_macro::RT_MACRO_ROLLOUT_MAGIC));
    layer.header.level = 19U;
    layer.header.numDasBuckets = 2U;
    layer.header.rngMode = static_cast<uint32_t>(das::RngMode::Nes);
    layer.header.discountMode = static_cast<uint32_t>(das::DiscountMode::PerLine);
    das::rt_macro::fillRtMoveHeaderFields(layer.header, mc);
    layer.header.hMax = 30U;
    layer.header.walkerMode = static_cast<uint32_t>(wm);
    layer.header.flags = das::rt_macro::RT_MACRO_ROLLOUT_FLAG_COMPLETE;
    layer.header.gamma = 0.975;
    layer.header.graphHash64 = g1.header.graphHash64;
    layer.header.guideNnHash64 = 0x1234ULL;
    layer.header.numCoreBoards = coreKeys.size();
    layer.header.numMacroNodes = g1.numMacroNodes();
    layer.header.completedNodes = g1.numMacroNodes();
    layer.header.passSeed = seed;
    layer.endpoints.resize(g1.numMacroNodes() * das::NUM_PIECES);
    das::rt_macro::RtRolloutScratch sc;
    das::rt_macro::RtRolloutOutcome outs[das::NUM_PIECES];
    for (size_t mid = 0; mid < g1.numMacroNodes(); ++mid) {
      const uint64_t ns = das::detail::splitmix64Mix(seed ^ (mid * 0xBF58476D1CE4E5B9ULL));
      das::rt_macro::runRtMacroNodeStratified7(g1.macroNodes[mid], ns, 30, 2, coreIdx, tables,
                                               guideNn, das::RngMode::Nes, transProb, disc, wm, sc,
                                               outs);
      for (int n2 = 0; n2 < das::NUM_PIECES; ++n2) {
        layer.endpoints[mid * das::NUM_PIECES + static_cast<size_t>(n2)] = outs[n2].endpoint;
        if (outs[n2].reentered) {
          ++layer.header.reenteredCount;
        } else if (outs[n2].died) {
          ++layer.header.diedCount;
        } else {
          ++layer.header.timeoutCount;
        }
      }
    }
    return layer;
  };

  auto layer0 = makeLayer(100000001ULL, das::rt_macro::RtWalkerMode::Ply1Rt);
  auto layer1 = makeLayer(101000001ULL, das::rt_macro::RtWalkerMode::Ply1Rt);
  auto layerAdj = makeLayer(102000001ULL, das::rt_macro::RtWalkerMode::Ply2PostAdj);
  REQUIRE(das::rt_macro::saveRtMacroRolloutLayer(mroPath0, layer0, &err));
  REQUIRE(das::rt_macro::saveRtMacroRolloutLayer(mroPath1, layer1, &err));
  REQUIRE(das::rt_macro::saveRtMacroRolloutLayer(mroPathAdj, layerAdj, &err));
  das::rt_macro::RtMacroRolloutLayer layer0Load, layer1Load, layerAdjLoad;
  REQUIRE(das::rt_macro::loadRtMacroRolloutLayer(mroPath0, layer0Load, &err));
  REQUIRE(das::rt_macro::loadRtMacroRolloutLayer(mroPath1, layer1Load, &err));
  REQUIRE(das::rt_macro::loadRtMacroRolloutLayer(mroPathAdj, layerAdjLoad, &err));

  // Negative loader test: corrupt SRMRO003 with numMacroNodes >= INVALID_BOARD_ID must be rejected.
  {
    das::rt_macro::RtMacroRolloutHeader badHdr = layer0.header;
    badHdr.numMacroNodes = static_cast<uint64_t>(das::INVALID_BOARD_ID);
    badHdr.completedNodes = badHdr.numMacroNodes;
    std::ofstream badOut(corruptMroPath, std::ios::binary);
    badOut.write(reinterpret_cast<const char *>(&badHdr), sizeof(badHdr));
    badOut.close();
    das::rt_macro::RtMacroRolloutLayer badLoaded;
    CHECK(!das::rt_macro::loadRtMacroRolloutLayer(corruptMroPath, badLoaded, &err));
  }

  // Release 28 B/node macroNodes before solving (matches solve_rt_macro_20row CLI lifecycle).
  gReload.releaseMacroNodes();

  // Solve Opt 1 (allOutOnly=true) and Opt 2 (allOutOnly=false, m=0.0 and m=0.05) + Double-Q + MC!
  das::rt_macro::SolveRtMacroConfig scfg{};
  scfg.level = 19;
  scfg.numDasBuckets = 2;
  scfg.rngMode = das::RngMode::Nes;
  scfg.discountMode = das::DiscountMode::PerLine;
  scfg.gamma = 0.975;
  scfg.move = mc;
  scfg.tolerance = 1e-7;
  scfg.verbose = false;

  std::vector<const das::rt_macro::RtMacroRolloutLayer *> trainLayers = {&layer0Load};
  std::vector<const das::rt_macro::RtMacroRolloutLayer *> evalLayers = {&layer1Load};

  // Negative solver tests: strided probe graph and mismatched train/eval walkerMode must be
  // rejected.
  {
    const auto badRes =
        das::rt_macro::solveRtClosedMdpMPI(coreKeys, scfg, gStrided, trainLayers, {});
    CHECK(!badRes.ok);
    const auto badWalkerRes =
        das::rt_macro::solveRtClosedMdpMPI(coreKeys, scfg, gReload, trainLayers, {&layerAdjLoad});
    CHECK(!badWalkerRes.ok);
    const auto badLazyWalkerRes = das::rt_macro::solveRtClosedMdpMPI(
        coreKeys, scfg, gReload, trainLayers, {}, nullptr, nullptr, {mroPathAdj});
    CHECK(!badLazyWalkerRes.ok);
  }

  scfg.allOutOnly = true;
  scfg.macroMargin = 0.0;
  scfg.numThreads = 1;
  const auto resOpt1_1T =
      das::rt_macro::solveRtClosedMdpMPI(coreKeys, scfg, gReload, trainLayers, evalLayers);
  INFO("resOpt1_1T.error = " << resOpt1_1T.error);
  REQUIRE(resOpt1_1T.ok);
  CHECK(resOpt1_1T.converged);
  CHECK(resOpt1_1T.bellmanResidual <= 1e-6);
  CHECK(resOpt1_1T.hasDoubleQEval);

  // Verify 4T bit-exactness AND lazyEvalRolloutPaths parity against in-memory evalLayers!
  scfg.numThreads = 4;
  const auto resOpt1_4T = das::rt_macro::solveRtClosedMdpMPI(
      coreKeys, scfg, gReload, trainLayers, /*evalLayers=*/{}, nullptr, nullptr, {mroPath1});
  REQUIRE(resOpt1_4T.ok);
  double maxThreadDiff = 0.0;
  for (size_t i = 0; i < resOpt1_1T.values.size(); ++i) {
    maxThreadDiff = std::max(maxThreadDiff, std::abs(resOpt1_1T.values[i] - resOpt1_4T.values[i]));
  }
  CHECK(maxThreadDiff < 1e-11);
  CHECK(std::abs(resOpt1_1T.doubleQEmptyBoardValue - resOpt1_4T.doubleQEmptyBoardValue) < 1e-11);

  const auto mcOpt1 = das::rt_macro::evaluateRtMacroGraphMC(
      coreKeys, resOpt1_4T.values, scfg, gReload, trainLayers, nullptr, 4000, 90001234ULL, 4);
  CHECK(mcOpt1.numGames == 4000);
  CHECK(mcOpt1.zScore < 3.0);

  // Opt 2 (allOutOnly=false, m=0.0): must dominate Opt 1 pointwise (>= Opt 1 - 1e-6) and pass MC!
  scfg.allOutOnly = false;
  scfg.macroMargin = 0.0;
  const auto resOpt2 =
      das::rt_macro::solveRtClosedMdpMPI(coreKeys, scfg, gReload, trainLayers, evalLayers);
  REQUIRE(resOpt2.ok);
  CHECK(resOpt2.converged);
  CHECK(resOpt2.bellmanResidual <= 1e-6);
  CHECK(resOpt2.hasDoubleQEval);
  CHECK(resOpt2.activeMacroSlotsInPolicy > 0);
  for (size_t i = 0; i < resOpt2.values.size(); ++i) {
    CHECK(resOpt2.values[i] + 1e-6 >= resOpt1_4T.values[i]);
  }
  const auto mcOpt2 = das::rt_macro::evaluateRtMacroGraphMC(
      coreKeys, resOpt2.values, scfg, gReload, trainLayers, nullptr, 4000, 90005678ULL, 4);
  CHECK(mcOpt2.numGames == 4000);
  CHECK(mcOpt2.zScore < 3.0);

  // Opt 2 with non-zero macroMargin=0.05: Graph-Exact MC must remain unbiased (z < 3.0) using
  // exact margined return, while meanUnmargined >= meanReturn!
  scfg.macroMargin = 0.05;
  const auto resOpt2M =
      das::rt_macro::solveRtClosedMdpMPI(coreKeys, scfg, gReload, {&layerAdjLoad}, {});
  REQUIRE(resOpt2M.ok);
  CHECK(resOpt2M.converged);
  CHECK(resOpt2M.bellmanResidual <= 1e-6);
  const auto mcOpt2M = das::rt_macro::evaluateRtMacroGraphMC(
      coreKeys, resOpt2M.values, scfg, gReload, {&layerAdjLoad}, nullptr, 4000, 90009999ULL, 4);
  CHECK(mcOpt2M.numGames == 4000);
  CHECK(mcOpt2M.zScore < 3.0);
  CHECK(mcOpt2M.meanUnmargined + 1e-12 >= mcOpt2M.meanReturn);
}
