// Verification & micro-benchmark driver for das_bfs_move_gen.hpp:
//   1. Lossless dominance check on both searchMoves and searchRt (Exact):
//      domCdActive=true vs domCdActive=false (0 mismatches).
//   2. Colliding-start / stale-lockTable check & out-of-range reconstruct* check.
//   3. Superset audit vs. das_rt_move_gen.hpp (enableQuicktaps=true, enableSlowTaps=true,
//      enablePoleVaults=true, enableTucks=true), plus exact input-sequence reconstruction
//      verified by das::ref::validateNesInputSequence (spawn, earlyMoves, RT prefix+adj).
//   4. Recall audit of lossy PhantomDomMode (MaxDasPerCd / MaxDasPerHeld) vs. Exact.
//   5. Single-thread & pre-spawned 8-thread throughput comparing DasRtMoveTables
//      (searchMoves & searchRt) against BFS (spawn-only, Exact, MaxDasPerCd, MaxDasPerHeld).

#include "das_bfs_move_gen.hpp"
#include "das_rt_move_gen.hpp"
#include "das_rt_move_gen_ref.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <memory>
#include <set>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <vector>

using namespace das;

namespace {

Board20 makeDiverseBoard(Rng &rng, int idx) {
  uint16_t rows[BOARD_ROWS] = {};
  const int kind = idx % 5;
  int surf[BOARD_WIDTH];

  if (kind == 0) {
    const int base = rng.nextInt(7);
    for (int c = 0; c < BOARD_WIDTH; ++c) {
      surf[c] = (c == 9 && rng.nextInt(3) != 0) ? 0 : std::clamp(base + rng.nextInt(5) - 1, 0, 10);
    }
  } else if (kind == 1) {
    const int base = 2 + rng.nextInt(8);
    for (int c = 0; c < BOARD_WIDTH; ++c) {
      surf[c] = std::clamp(base + rng.nextInt(5) - 2, 0, 13);
    }
  } else if (kind == 2) {
    for (int c = 0; c < BOARD_WIDTH; ++c) {
      const bool peak = (c == 2 || c == 3 || c == 6 || c == 7) && (rng.nextInt(2) == 0);
      surf[c] = peak ? (10 + rng.nextInt(7)) : (4 + rng.nextInt(7));
    }
  } else if (kind == 3) {
    for (int c = 0; c < BOARD_WIDTH; ++c) {
      surf[c] = (c >= 3 && c <= 6) ? (8 + rng.nextInt(10)) : (6 + rng.nextInt(15));
    }
  } else {
    for (int c = 0; c < BOARD_WIDTH; ++c) {
      surf[c] = rng.nextInt(16);
    }
  }

  for (int c = 0; c < BOARD_WIDTH; ++c) {
    for (int r = BOARD_ROWS - surf[c]; r < BOARD_ROWS; ++r) {
      rows[r] |= colBitMask(c);
    }
  }

  if (kind != 0) {
    const int nHoles = (kind == 1) ? (1 + rng.nextInt(5)) : rng.nextInt(8);
    for (int h = 0; h < nHoles; ++h) {
      const int c = rng.nextInt(BOARD_WIDTH);
      if (surf[c] >= 2) {
        const int r = (BOARD_ROWS - surf[c] + 1) + rng.nextInt(surf[c] - 1);
        rows[r] &= static_cast<uint16_t>(~colBitMask(c));
      }
    }
  }

  for (int r = 0; r < BOARD_ROWS; ++r) {
    if (rows[r] == FULL_ROW_MASK) {
      rows[r] &= static_cast<uint16_t>(~colBitMask(rng.nextInt(BOARD_WIDTH)));
    }
  }

  return Board20::fromRows(rows);
}

using MoveKey = std::tuple<int, int, int, int>; // rot, x, y, das

std::vector<MoveKey> toSortedKeys(const DasMoveList &ml) {
  std::vector<MoveKey> v;
  v.reserve(static_cast<size_t>(ml.count));
  for (int i = 0; i < ml.count; ++i) {
    const DasLockMove &m = ml.data[i];
    v.emplace_back(m.rot, m.x, m.y, m.dasChargeAfter);
  }
  std::sort(v.begin(), v.end());
  return v;
}

MoveSearchConfig makeRefCfg(int grav, int rt) {
  MoveSearchConfig cfg;
  cfg.gravity = grav;
  cfg.reactionTime = rt;
  cfg.dpadGapFrames = 7;
  cfg.rotGapFrames = 7;
  cfg.quicktapDelayFrames = 2;
  cfg.enableSlowTaps = true;
  cfg.enablePoleVaults = true;
  cfg.enableQuicktaps = true;
  cfg.enableTucks = true;
  return cfg;
}

bfs::DasBfsConfig makeBfsCfg(int grav, int rt, bfs::PhantomDomMode mode, bool domCd) {
  bfs::DasBfsConfig cfg;
  cfg.gravity = grav;
  cfg.reactionTime = rt;
  cfg.dpadGapFrames = 7;
  cfg.rotGapFrames = 7;
  cfg.phantomDom = mode;
  cfg.domCdActive = domCd;
  return cfg;
}

int testEdgeCases() {
  int errs = 0;
  bfs::DasBfsMoveGen gen(makeBfsCfg(GRAVITY_L19, 18, bfs::PhantomDomMode::Exact, true));
  auto sc = std::make_unique<bfs::DasBfsScratch>();
  DasMoveList ml;
  std::string seq;

  // 1. Stale lockTable check: valid search followed by colliding (top-out) board.
  gen.searchMoves(Board20::empty(), 4, DasStartState::spawn(4, 15), ml, *sc);
  if (ml.count == 0) {
    std::printf("[EDGE-FAIL] empty board produced 0 moves\n");
    errs++;
  }
  uint16_t topOutRows[BOARD_ROWS] = {};
  topOutRows[0] = FULL_ROW_MASK & uint16_t(~colBitMask(9));
  gen.searchMoves(Board20::fromRows(topOutRows), 4, DasStartState::spawn(4, 15), ml, *sc);
  if (ml.count != 0) {
    std::printf("[EDGE-FAIL] colliding start emitted %d stale moves\n", ml.count);
    errs++;
  }

  // 2. Out-of-range targets in reconstruct* must return false cleanly (no UB/crash).
  if (gen.reconstructSequence(Board20::empty(), 4, DasStartState::spawn(4, 15), 99, 3, 18, 15, seq,
                              *sc)
      || gen.reconstructSequence(Board20::empty(), 4, DasStartState::spawn(4, 15), 0, -99, 18, 15,
                                 seq, *sc)) {
    std::printf("[EDGE-FAIL] out-of-range reconstructSequence returned true\n");
    errs++;
  }

  // 3. TargetAdj must enforce targetAdj.y (mismatched y must return false).
  bfs::DasBfsRtResult rtRes;
  gen.searchRt(Board20::empty(), 4, 15, rtRes, *sc);
  if (!rtRes.adjStates.empty()) {
    DasStartState badY = rtRes.adjStates[0];
    badY.y = static_cast<int8_t>(badY.y + 1);
    if (gen.reconstructAdjPrefix(Board20::empty(), 4, DasStartState::spawn(4, 15), badY, seq,
                                 *sc)) {
      std::printf("[EDGE-FAIL] reconstructAdjPrefix matched wrong targetAdj.y\n");
      errs++;
    }
  }

  std::printf("[EDGE-CHECK] errors=%d\n", errs);
  return errs;
}

int testDomEquivalence(int numBoards, int grav, int rt) {
  bfs::DasBfsMoveGen genDom(makeBfsCfg(grav, rt, bfs::PhantomDomMode::Exact, true));
  bfs::DasBfsMoveGen genRaw(makeBfsCfg(grav, rt, bfs::PhantomDomMode::Exact, false));
  auto sc = std::make_unique<bfs::DasBfsScratch>();
  DasMoveList mlDom, mlRaw;
  bfs::DasBfsRtResult rtDom, rtRaw;

  Rng rng(1001 + grav * 13 + rt);
  constexpr int DAS_VALS[8] = {0, 4, 5, 6, 10, 14, 15, 16};
  int mismatches = 0;

  for (int i = 0; i < numBoards; ++i) {
    const Board20 b = makeDiverseBoard(rng, i);
    const int p = rng.nextInt(NUM_PIECES);
    const int d = DAS_VALS[rng.nextInt(8)];
    const DasStartState sp = DasStartState::spawn(p, d);

    genDom.searchMoves(b, p, sp, mlDom, *sc);
    genRaw.searchMoves(b, p, sp, mlRaw, *sc);
    if (toSortedKeys(mlDom) != toSortedKeys(mlRaw)) {
      mismatches++;
      if (mismatches <= 5) {
        std::printf("[DOM-MISMATCH move g=%d] b=%d p=%c d=%d dom=%d raw=%d\n", grav, i,
                    PIECE_CHARS[p], d, mlDom.count, mlRaw.count);
      }
    }

    if (rt > 0 && i < 40) {
      genDom.searchRt(b, p, d, rtDom, *sc);
      genRaw.searchRt(b, p, d, rtRaw, *sc);
      auto collectMaxDas = [](const bfs::DasBfsRtResult &r) {
        std::unordered_map<int, int> m;
        auto add = [&](uint8_t cIdx, uint8_t das) {
          const CompactPlacement &c = r.uniqueCells[cIdx];
          const int k = (c.rot * 16 + (c.x + 4)) * 32 + (c.y + 4);
          auto it = m.find(k);
          if (it == m.end() || das > it->second) {
            m[k] = das;
          }
        };
        for (const auto &e : r.earlyMoves) {
          add(e.cellIdx, e.dasAfter);
        }
        for (const auto &e : r.adjEdges) {
          add(e.cellIdx, e.dasAfter);
        }
        return m;
      };
      const auto mDom = collectMaxDas(rtDom);
      const auto mRaw = collectMaxDas(rtRaw);
      if (mDom != mRaw || rtDom.overflowed || rtRaw.overflowed) {
        mismatches++;
        if (mismatches <= 5) {
          std::printf("[DOM-MISMATCH rt g=%d] b=%d p=%c d=%d domCells=%zu rawCells=%zu ov=%d/%d\n",
                      grav, i, PIECE_CHARS[p], d, mDom.size(), mRaw.size(), rtDom.overflowed,
                      rtRaw.overflowed);
        }
      }
    }
  }
  std::printf("[DOM-CHECK g=%d rt=%d] boards=%d mismatches=%d\n", grav, rt, numBoards, mismatches);
  return mismatches;
}

int testSupersetAndSeqValidation(int numBoards, int grav, int rt) {
  const MoveSearchConfig refCfg = makeRefCfg(grav, rt);
  DasRtMoveTables rtTables(refCfg);
  bfs::DasBfsMoveGen bfsExact(makeBfsCfg(grav, rt, bfs::PhantomDomMode::Exact, true));
  bfs::DasBfsMoveGen bfsHeld(makeBfsCfg(grav, rt, bfs::PhantomDomMode::MaxDasPerHeld, true));

  auto sc = std::make_unique<bfs::DasBfsScratch>();
  DasMoveList rtMl, bfsMl;
  bfs::DasBfsRtResult bfsRt;

  Rng rng(2025 + grav * 17 + rt);
  constexpr int DAS_VALS[8] = {0, 4, 5, 6, 10, 14, 15, 16};

  int rtOnly = 0;
  int rtHigherDas = 0;
  int bfsOnly = 0;
  int bfsHigherDas = 0;
  int totalRtMoves = 0;
  int totalBfsMoves = 0;
  int seqFail = 0;
  int spawnSeqsChecked = 0;
  int earlySeqsChecked = 0;
  int rtSeqsChecked = 0;
  int overflowCount = 0;
  std::string seq, prefix, adjSeq;

  auto packCell = [](int rot, int x, int y) { return (rot * 16 + (x + 4)) * 32 + (y + 4); };

  for (int i = 0; i < numBoards; ++i) {
    const Board20 b = makeDiverseBoard(rng, i);
    const int p = rng.nextInt(NUM_PIECES);
    const int d = DAS_VALS[rng.nextInt(8)];
    const DasStartState sp = DasStartState::spawn(p, d);

    rtTables.searchMoves(b, p, sp, rtMl);
    bfsExact.searchMoves(b, p, sp, bfsMl, *sc);

    std::unordered_map<int, int> rtMap, bfsMap;
    for (int k = 0; k < rtMl.count; ++k) {
      rtMap[packCell(rtMl.data[k].rot, rtMl.data[k].x, rtMl.data[k].y)] =
          rtMl.data[k].dasChargeAfter;
    }
    for (int k = 0; k < bfsMl.count; ++k) {
      bfsMap[packCell(bfsMl.data[k].rot, bfsMl.data[k].x, bfsMl.data[k].y)] =
          bfsMl.data[k].dasChargeAfter;
    }
    totalRtMoves += rtMl.count;
    totalBfsMoves += bfsMl.count;

    for (const auto &kv : rtMap) {
      auto it = bfsMap.find(kv.first);
      if (it == bfsMap.end()) {
        rtOnly++;
      } else if (kv.second > it->second) {
        rtHigherDas++;
      }
    }
    for (const auto &kv : bfsMap) {
      auto it = rtMap.find(kv.first);
      if (it == rtMap.end()) {
        bfsOnly++;
      } else if (kv.second > it->second) {
        bfsHigherDas++;
      }
    }

    // Validate EVERY spawn sequence on the first 40 boards.
    if (i < 40) {
      for (int k = 0; k < bfsMl.count; ++k) {
        const DasLockMove &m = bfsMl.data[k];
        const bool ok =
            bfsExact.reconstructSequence(b, p, sp, m.rot, m.x, m.y, m.dasChargeAfter, seq, *sc);
        spawnSeqsChecked++;
        if (!ok) {
          seqFail++;
          continue;
        }
        const auto vr = ref::validateNesInputSequence(b, p, sp, seq, refCfg);
        if (!vr.ok
            || vr.finalRot != m.rot
            || vr.finalX != m.x
            || vr.finalY != m.y
            || vr.finalDas != m.dasChargeAfter) {
          seqFail++;
        }
      }
    }

    // Validate RT earlyMoves + prefix + adjustment sequences on the first 25 boards (both Exact
    // and MaxDasPerHeld).
    if (rt > 0 && i < 25) {
      for (int mode = 0; mode < 2; ++mode) {
        const bfs::DasBfsMoveGen &g = (mode == 0) ? bfsExact : bfsHeld;
        g.searchRt(b, p, d, bfsRt, *sc);
        if (bfsRt.overflowed) {
          overflowCount++;
        }
        for (const auto &em : bfsRt.earlyMoves) {
          const CompactPlacement &c = bfsRt.uniqueCells[em.cellIdx];
          if (!g.reconstructSequence(b, p, sp, c.rot, c.x, c.y, em.dasAfter, seq, *sc)) {
            seqFail++;
            continue;
          }
          const auto vr = ref::validateNesInputSequence(b, p, sp, seq, refCfg);
          earlySeqsChecked++;
          if (!vr.ok
              || vr.finalRot != c.rot
              || vr.finalX != c.x
              || vr.finalY != c.y
              || vr.finalDas != em.dasAfter) {
            seqFail++;
          }
        }
        if (!bfsRt.adjStates.empty()) {
          const int stride = std::max(1, static_cast<int>(bfsRt.adjStates.size()) / 4);
          for (size_t ai = 0; ai < bfsRt.adjStates.size(); ai += static_cast<size_t>(stride)) {
            const DasStartState &phi = bfsRt.adjStates[ai];
            if (!g.reconstructAdjPrefix(b, p, sp, phi, prefix, *sc)) {
              seqFail++;
              continue;
            }
            const uint32_t lo = bfsRt.adjMoveOffset[ai];
            const uint32_t hi = bfsRt.adjMoveOffset[ai + 1];
            for (uint32_t ei = lo; ei < hi; ei += std::max<uint32_t>(1, (hi - lo) / 4)) {
              const CompactPlacement &c = bfsRt.uniqueCells[bfsRt.adjEdges[ei].cellIdx];
              const int wantDas = bfsRt.adjEdges[ei].dasAfter;
              if (!g.reconstructSequence(b, p, phi, c.rot, c.x, c.y, wantDas, adjSeq, *sc)) {
                seqFail++;
                continue;
              }
              const auto vr = ref::validateNesInputSequence(b, p, sp, prefix + adjSeq, refCfg);
              rtSeqsChecked++;
              if (!vr.ok
                  || vr.finalRot != c.rot
                  || vr.finalX != c.x
                  || vr.finalY != c.y
                  || vr.finalDas != wantDas) {
                seqFail++;
              }
            }
          }
        }
      }
    }
  }

  std::printf("[AUDIT g=%d rt=%d] rtMoves=%d bfsMoves=%d rtOnly=%d rtHigherDas=%d "
              "bfsOnly=%d (+%.2f%%) bfsHigherDas=%d | seqs=%d+%d+%d fails=%d ov=%d\n",
              grav, rt, totalRtMoves, totalBfsMoves, rtOnly, rtHigherDas, bfsOnly,
              totalRtMoves ? (100.0 * bfsOnly / totalRtMoves) : 0.0, bfsHigherDas, spawnSeqsChecked,
              earlySeqsChecked, rtSeqsChecked, seqFail, overflowCount);
  return rtOnly + rtHigherDas + seqFail + overflowCount;
}

void auditPhantomRecall(int numBoards, int grav, int rt) {
  bfs::DasBfsMoveGen gEx(makeBfsCfg(grav, rt, bfs::PhantomDomMode::Exact, true));
  bfs::DasBfsMoveGen gCd(makeBfsCfg(grav, rt, bfs::PhantomDomMode::MaxDasPerCd, true));
  bfs::DasBfsMoveGen gHd(makeBfsCfg(grav, rt, bfs::PhantomDomMode::MaxDasPerHeld, true));
  auto sc = std::make_unique<bfs::DasBfsScratch>();
  bfs::DasBfsRtResult rEx, rCd, rHd;
  Rng rng(555 + grav * 19);
  constexpr int DAS_VALS[5] = {5, 6, 10, 14, 16};

  long long exCells = 0, missCd = 0, missHd = 0;
  for (int i = 0; i < numBoards; ++i) {
    const Board20 b = makeDiverseBoard(rng, i);
    const int p = rng.nextInt(NUM_PIECES);
    const int d = DAS_VALS[rng.nextInt(5)];
    gEx.searchRt(b, p, d, rEx, *sc);
    gCd.searchRt(b, p, d, rCd, *sc);
    gHd.searchRt(b, p, d, rHd, *sc);

    auto collectSet = [](const bfs::DasBfsRtResult &r) {
      std::set<std::tuple<int, int, int>> s;
      for (const auto &c : r.uniqueCells) {
        s.emplace(c.rot, c.x, c.y);
      }
      return s;
    };
    const auto sEx = collectSet(rEx);
    const auto sCd = collectSet(rCd);
    const auto sHd = collectSet(rHd);
    exCells += static_cast<long long>(sEx.size());
    for (const auto &cell : sEx) {
      if (sCd.find(cell) == sCd.end()) {
        missCd++;
      }
      if (sHd.find(cell) == sHd.end()) {
        missHd++;
      }
    }
  }
  std::printf("[RECALL g=%d rt=%d] exactCells=%lld | maxD/cd miss=%lld (%.2f%%) | "
              "maxD/held miss=%lld (%.2f%%)\n",
              grav, rt, exCells, missCd, exCells ? (100.0 * missCd / exCells) : 0.0, missHd,
              exCells ? (100.0 * missHd / exCells) : 0.0);
}

void runBenchmark(int numBoards, int grav, int rt) {
  std::vector<Board20> boards;
  std::vector<int> pieces, dasVals;
  Rng rng(777 + grav * 31 + rt);
  constexpr int DAS_POOL[5] = {5, 6, 10, 14, 16};
  for (int i = 0; i < numBoards; ++i) {
    boards.push_back(makeDiverseBoard(rng, i));
    pieces.push_back(rng.nextInt(NUM_PIECES));
    dasVals.push_back(DAS_POOL[i % 5]);
  }

  const MoveSearchConfig refCfg = makeRefCfg(grav, rt);
  DasRtMoveTables rtTables(refCfg);
  RtSearchScratch rtSc;
  DasRtSearchResult rtRes;
  DasMoveList ml;

  bfs::DasBfsMoveGen bfsExact(makeBfsCfg(grav, rt, bfs::PhantomDomMode::Exact, true));
  bfs::DasBfsMoveGen bfsCd(makeBfsCfg(grav, rt, bfs::PhantomDomMode::MaxDasPerCd, true));
  bfs::DasBfsMoveGen bfsHeld(makeBfsCfg(grav, rt, bfs::PhantomDomMode::MaxDasPerHeld, true));
  auto bfsSc = std::make_unique<bfs::DasBfsScratch>();
  bfs::DasBfsRtResult bfsRes;

  // Warmup across 20 diverse boards so vectors reach steady-state capacity.
  for (int i = 0; i < std::min(20, numBoards); ++i) {
    rtTables.searchMoves(boards[i], pieces[i], DasStartState::spawn(pieces[i], dasVals[i]), ml);
    rtTables.searchRt(boards[i], pieces[i], dasVals[i], rtRes, &rtSc);
    bfsHeld.searchMoves(boards[i], pieces[i], DasStartState::spawn(pieces[i], dasVals[i]), ml,
                        *bfsSc);
    bfsExact.searchRt(boards[i], pieces[i], dasVals[i], bfsRes, *bfsSc);
    bfsCd.searchRt(boards[i], pieces[i], dasVals[i], bfsRes, *bfsSc);
    bfsHeld.searchRt(boards[i], pieces[i], dasVals[i], bfsRes, *bfsSc);
  }

  auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < numBoards; ++i) {
    rtTables.searchMoves(boards[i], pieces[i], DasStartState::spawn(pieces[i], dasVals[i]), ml);
  }
  auto t1 = std::chrono::steady_clock::now();
  const double rtMoveUs = std::chrono::duration<double, std::micro>(t1 - t0).count() / numBoards;

  auto t2 = std::chrono::steady_clock::now();
  long long rtPhis = 0, rtUniq = 0;
  for (int i = 0; i < numBoards; ++i) {
    rtTables.searchRt(boards[i], pieces[i], dasVals[i], rtRes, &rtSc);
    rtPhis += rtRes.numAdjStates;
    rtUniq += rtRes.numUniqueCells;
  }
  auto t3 = std::chrono::steady_clock::now();
  const double rtUs = std::chrono::duration<double, std::micro>(t3 - t2).count() / numBoards;

  auto t4 = std::chrono::steady_clock::now();
  long long spMoves = 0;
  for (int i = 0; i < numBoards; ++i) {
    bfsHeld.searchMoves(boards[i], pieces[i], DasStartState::spawn(pieces[i], dasVals[i]), ml,
                        *bfsSc);
    spMoves += ml.count;
  }
  auto t5 = std::chrono::steady_clock::now();
  const double bfsSpawnUs = std::chrono::duration<double, std::micro>(t5 - t4).count() / numBoards;

  auto benchBfsRt = [&](const bfs::DasBfsMoveGen &g, long long &sumPhi, size_t &maxPhi,
                        long long &sumUniq, int &ov) -> double {
    sumPhi = 0;
    maxPhi = 0;
    sumUniq = 0;
    ov = 0;
    auto a = std::chrono::steady_clock::now();
    for (int i = 0; i < numBoards; ++i) {
      g.searchRt(boards[i], pieces[i], dasVals[i], bfsRes, *bfsSc);
      sumPhi += static_cast<long long>(bfsRes.adjStates.size());
      maxPhi = std::max(maxPhi, bfsRes.adjStates.size());
      sumUniq += static_cast<long long>(bfsRes.uniqueCells.size());
      if (bfsRes.overflowed) {
        ov++;
      }
    }
    auto b = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::micro>(b - a).count() / numBoards;
  };

  long long exPhi, cdPhi, hdPhi, exUniq, cdUniq, hdUniq;
  size_t exMax, cdMax, hdMax;
  int exOv, cdOv, hdOv;
  const double bfsExUs = benchBfsRt(bfsExact, exPhi, exMax, exUniq, exOv);
  const double bfsCdUs = benchBfsRt(bfsCd, cdPhi, cdMax, cdUniq, cdOv);
  const double bfsHdUs = benchBfsRt(bfsHeld, hdPhi, hdMax, hdUniq, hdOv);

  std::printf(
      "[BENCH g=%d rt=%d n=%d]\n"
      "  DasRt searchMoves : %7.1f us/call\n"
      "  BFS   searchMoves : %7.1f us/call | avgMoves=%5.1f\n"
      "  DasRt searchRt    : %7.1f us/call | avgPhi=%5.1f avgUniq=%5.1f\n"
      "  BFS RT (Exact)    : %7.1f us/call | avgPhi=%5.1f maxPhi=%4zu avgUniq=%5.1f ov=%d\n"
      "  BFS RT (maxD/cd)  : %7.1f us/call | avgPhi=%5.1f maxPhi=%4zu avgUniq=%5.1f ov=%d\n"
      "  BFS RT (maxD/held): %7.1f us/call | avgPhi=%5.1f maxPhi=%4zu avgUniq=%5.1f ov=%d\n",
      grav, rt, numBoards, rtMoveUs, bfsSpawnUs, static_cast<double>(spMoves) / numBoards, rtUs,
      static_cast<double>(rtPhis) / numBoards, static_cast<double>(rtUniq) / numBoards, bfsExUs,
      static_cast<double>(exPhi) / numBoards, exMax, static_cast<double>(exUniq) / numBoards, exOv,
      bfsCdUs, static_cast<double>(cdPhi) / numBoards, cdMax,
      static_cast<double>(cdUniq) / numBoards, cdOv, bfsHdUs,
      static_cast<double>(hdPhi) / numBoards, hdMax, static_cast<double>(hdUniq) / numBoards, hdOv);
  std::fflush(stdout);
}

} // namespace

int main() {
  int errs = 0;
  errs += testEdgeCases();
  errs += testDomEquivalence(100, GRAVITY_L18, 18);
  errs += testDomEquivalence(100, GRAVITY_L19, 18);
  errs += testDomEquivalence(100, GRAVITY_L29, 18);

  errs += testSupersetAndSeqValidation(200, GRAVITY_L18, 18);
  errs += testSupersetAndSeqValidation(200, GRAVITY_L19, 18);
  errs += testSupersetAndSeqValidation(200, GRAVITY_L29, 18);

  auditPhantomRecall(100, GRAVITY_L18, 18);
  auditPhantomRecall(100, GRAVITY_L19, 18);
  auditPhantomRecall(100, GRAVITY_L29, 18);

  runBenchmark(100, GRAVITY_L18, 18);
  runBenchmark(100, GRAVITY_L19, 18);
  runBenchmark(100, GRAVITY_L29, 18);
  return errs == 0 ? 0 : 1;
}
