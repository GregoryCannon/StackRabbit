// Lockstep batched NNB Level 18 gameplay & dig-suite evaluator driven by an external
// PyTorch/MPS inference server over binary stdin/stdout RPC.
// Reproduces chooseHybridNnbMove20 (1-ply AND optional 2-ply allOut) and benchmark_20row NNB
// scoring bit-for-bit, with per-batch unique-board deduplication for fast MPS inference.

#include "experimental/das_tablebase/core_20row.hpp"
#include "experimental/das_tablebase/dig_benchmark_dataset_20row.hpp"
#include "experimental/das_tablebase/nnb_search_20row.hpp"
#include "experimental/das_tablebase/nnue_20row.hpp"
#include "experimental/das_tablebase/tablebase_io_20row.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace {

struct Config {
  std::string tbPath;
  std::string mixedNnPath; // Optional: C++ NNUE for mixed IN/OUT turns (external net = allOut only)
  std::string digSuitePath;
  int games = 2000;
  int waveSize = 256;
  int maxLines = 130;
  int maxPieces = 2000;
  int digHorizon = 40;
  int digTrialsPerState = 4;
  int allOutPly2TopK = 0; // 0 = 1-ply; >0 = 2-ply allOut top-K (256 = ALL)
  double digThreshold = 2.0;
  double outMargin = 0.05;
  double gamma = 0.975;
  bool gammaExplicit = false;
  das::DiscountMode discountMode = das::DiscountMode::PerLine;
  int gravity = das::GRAVITY_L18;
  uint64_t seed = 30000000ULL;
  uint64_t digSeed = 50000000ULL;
  bool standalone = false;
};

struct DedupKey {
  std::array<uint16_t, das::BOARD_ROWS> rows;
  uint8_t piece;
  bool operator==(const DedupKey &o) const noexcept { return piece == o.piece && rows == o.rows; }
};

struct DedupKeyHash {
  size_t operator()(const DedupKey &k) const noexcept {
    uint64_t h = 0xCBF29CE484222325ULL ^ static_cast<uint64_t>(k.piece);
    for (int r = 0; r < das::BOARD_ROWS; r += 2) {
      const uint64_t w = (static_cast<uint64_t>(k.rows[static_cast<size_t>(r)]) << 16U)
                         | static_cast<uint64_t>(k.rows[static_cast<size_t>(r + 1)]);
      h ^= w;
      h *= 0x100000001B3ULL;
    }
    h ^= h >> 33;
    h *= 0xFF51AFD7ED558CCDULL;
    h ^= h >> 33;
    return static_cast<size_t>(h);
  }
};

struct BatchRequest {
  std::vector<uint16_t> rowsFlat;
  std::vector<uint8_t> pieces;
  std::unordered_map<DedupKey, int, DedupKeyHash> dedup;

  void clear(size_t reserveCap) {
    rowsFlat.clear();
    pieces.clear();
    dedup.clear();
    rowsFlat.reserve(reserveCap * das::BOARD_ROWS);
    pieces.reserve(reserveCap);
    dedup.reserve(reserveCap);
  }

  int add(const uint16_t rows[das::BOARD_ROWS], uint8_t piece) {
    DedupKey k{};
    for (int r = 0; r < das::BOARD_ROWS; ++r) {
      k.rows[static_cast<size_t>(r)] = static_cast<uint16_t>(rows[r] & das::FULL_ROW_MASK);
    }
    k.piece = piece;
    auto it = dedup.find(k);
    if (it != dedup.end()) {
      return it->second;
    }
    const int idx = static_cast<int>(pieces.size());
    dedup.emplace(k, idx);
    rowsFlat.insert(rowsFlat.end(), k.rows.begin(), k.rows.end());
    pieces.push_back(piece);
    return idx;
  }
};

bool writeExact(FILE *f, const void *buf, size_t n) {
  return n == 0 || std::fwrite(buf, 1, n, f) == n;
}

bool readExact(FILE *f, void *buf, size_t n) { return n == 0 || std::fread(buf, 1, n, f) == n; }

bool queryExternalBatch(const BatchRequest &req, std::vector<float> &outVals) {
  const uint32_t k = static_cast<uint32_t>(req.pieces.size());
  outVals.resize(k);
  if (k == 0U) {
    return true;
  }
  if (!writeExact(stdout, &k, sizeof(k))
      || !writeExact(stdout, req.rowsFlat.data(), req.rowsFlat.size() * sizeof(uint16_t))
      || !writeExact(stdout, req.pieces.data(), req.pieces.size() * sizeof(uint8_t))) {
    return false;
  }
  std::fflush(stdout);
  return readExact(stdin, outVals.data(), static_cast<size_t>(k) * sizeof(float));
}

void sendShutdown() {
  const uint32_t zero = 0U;
  (void)writeExact(stdout, &zero, sizeof(zero));
  std::fflush(stdout);
}

struct CandMove {
  uint16_t afterRows[das::BOARD_ROWS];
  uint8_t lc = 0;
  bool hitTb = false;
  bool deadSpawn = false;
  double tbCont = 0.0;
  double mixedRaw = 0.0;
  double mixedNonNeg = 0.0;
  int extIdx = -1;
};

struct Ply2Move {
  uint8_t lc = 0;
  bool hitTb = false;
  bool deadSpawn = false;
  double tbCont = 0.0;
  int extIdx = -1;
};

struct Ply2Branch {
  int cand1Idx = 0;
  uint16_t rank = 0;
  bool noLegal[das::NUM_PIECES] = {};
  uint32_t pieceOffset[das::NUM_PIECES + 1] = {};
};

struct ActiveGame {
  int gameIdx = 0;
  das::Rng rng{1};
  das::Board20 board = das::Board20::empty();
  int curPiece = 0;
  int lines = 0;
  int pieces = 0;
  int tetrisLines = 0;
  int64_t score = 0;
  uint64_t tbHits = 0;
  uint64_t allOutMoves = 0;
  uint64_t sumMaxH = 0;
  double empReturn = 0.0;
  double discPow = 1.0;
  bool done = false;
  bool toppedOut = false;

  std::vector<CandMove> cands;
  bool anyInTb = false;
  std::vector<Ply2Branch> ply2Branches;
  std::vector<Ply2Move> ply2Moves;
};

int boardMaxHeight(const das::Board20 &b) noexcept {
  for (int r = 0; r < das::BOARD_ROWS; ++r) {
    if ((b.rows()[r] & das::FULL_ROW_MASK) != 0U) {
      return das::BOARD_ROWS - r;
    }
  }
  return 0;
}

bool evalWaveStep(std::vector<ActiveGame> &wave, const das::IndexedNnbTablebase *tb,
                  const das::TinyDasNet *mixedNn, int gravity, const das::StepDiscountTable20 &disc,
                  double safetyMargin, bool useTb, int allOutPly2TopK) {
  BatchRequest req1;
  req1.clear(wave.size() * 24U);

  das::PlacementList pl;
  const bool hasTb = useTb && (tb != nullptr && tb->isLoaded());
  const bool hasMixedNn = (mixedNn != nullptr && mixedNn->isLoaded());

  // 1. Expand ply-1 moves for every active game in the wave
  for (auto &g : wave) {
    if (g.done) {
      continue;
    }
    g.cands.clear();
    g.anyInTb = false;
    const das::TuckSetupInfo tucks = das::computeTuckSetupInfo(g.board);
    das::findPlacements10Hz(g.board, tucks, g.curPiece, gravity, pl);
    if (pl.count == 0) {
      g.done = true;
      g.toppedOut = true;
      continue;
    }
    g.cands.resize(static_cast<size_t>(pl.count));
    for (int i = 0; i < pl.count; ++i) {
      const das::CompactPlacement &p = pl.data[i];
      CandMove &cm = g.cands[static_cast<size_t>(i)];
      cm.lc = das::applyPlacement20(g.board, g.curPiece, p.rot, p.x, p.y, cm.afterRows);
      const int sr = (cm.lc == 0) ? std::max(0, std::min(static_cast<int>(g.board.topNonEmptyRow),
                                                         static_cast<int>(p.y)))
                                  : 0;
      das::BoardKey ak{};
      const bool fits = hasTb ? das::encodeBoardKey(cm.afterRows, ak, sr) : false;
      cm.hitTb = hasTb && fits && tb->lookupContinuation(ak, g.curPiece, cm.tbCont);
      if (cm.hitTb) {
        g.anyInTb = true;
      } else {
        const bool topBusy =
            ((cm.afterRows[0] | cm.afterRows[1] | cm.afterRows[2]) & das::FULL_ROW_MASK) != 0U;
        cm.deadSpawn = topBusy && !das::anyPieceHasLegalMove10Hz(cm.afterRows, gravity);
      }
    }

    const bool useLocalMixed = g.anyInTb && hasMixedNn;
    // Skip Pass-1 NN scoring for allOut games if 2-ply will expand ALL ply-1 moves anyway
    const bool skipPass1ForPly2 =
        (!g.anyInTb && allOutPly2TopK > 0 && allOutPly2TopK >= static_cast<int>(g.cands.size()));
    if (skipPass1ForPly2) {
      continue;
    }

    for (auto &cm : g.cands) {
      if (cm.hitTb) {
        continue;
      }
      if (useLocalMixed) {
        mixedNn->evalContinuationPair(cm.afterRows, g.curPiece, cm.mixedRaw, cm.mixedNonNeg,
                                      gravity);
      } else {
        cm.extIdx = req1.add(cm.afterRows, static_cast<uint8_t>(g.curPiece));
      }
    }
  }

  std::vector<float> extVals1;
  if (!queryExternalBatch(req1, extVals1)) {
    return false;
  }

  // 2. Compute ply-1 winners (and prepare ply-2 expansion for any allOut games when enabled)
  const double clampedMargin = std::max(0.0, safetyMargin);
  std::vector<int> chosenIdx(wave.size(), -1);
  std::vector<bool> chosenInTb(wave.size(), false);
  bool anyPly2Games = false;

  BatchRequest req2;
  if (allOutPly2TopK > 0) {
    req2.clear(wave.size() * 256U);
  }
  das::PlacementList plNext;
  uint16_t afterNextRows[das::BOARD_ROWS];

  for (size_t wi = 0; wi < wave.size(); ++wi) {
    auto &g = wave[wi];
    if (g.done || g.cands.empty()) {
      continue;
    }

    if (g.anyInTb || allOutPly2TopK <= 0) {
      const bool useLocalMixed = g.anyInTb && hasMixedNn;
      int bestGIdx = 0;
      double bestG = -std::numeric_limits<double>::infinity();
      bool bestGInTb = false;
      int bestAIdx = 0;
      double bestA = -std::numeric_limits<double>::infinity();

      for (size_t i = 0; i < g.cands.size(); ++i) {
        const CandMove &cm = g.cands[i];
        const double rew = das::REWARD_NORM_TETRIS[cm.lc];
        const double dFac = disc.f[cm.lc];
        double qG = rew;
        double qA = rew;
        if (cm.hitTb) {
          qG = rew + dFac * cm.tbCont;
          qA = qG;
        } else {
          double raw = 0.0, nonNeg = 0.0;
          if (useLocalMixed) {
            raw = cm.mixedRaw;
            nonNeg = cm.mixedNonNeg;
          } else {
            const double v = static_cast<double>(extVals1[static_cast<size_t>(cm.extIdx)]);
            const double fv = std::isfinite(v) ? v : 0.0;
            raw = cm.deadSpawn ? std::min(0.0, fv) : fv;
            nonNeg = cm.deadSpawn ? 0.0 : ((fv > 0.0) ? fv : 0.0);
          }
          qA = rew + dFac * raw;
          qG = rew + dFac * std::max(0.0, nonNeg - clampedMargin);
        }
        if (i == 0 || qG > bestG + das::detail::HYBRID_TIE_EPS) {
          bestG = qG;
          bestGInTb = cm.hitTb;
          bestGIdx = static_cast<int>(i);
        } else if (std::abs(qG - bestG) <= das::detail::HYBRID_TIE_EPS && cm.hitTb && !bestGInTb) {
          bestG = qG;
          bestGInTb = true;
          bestGIdx = static_cast<int>(i);
        }
        if (!g.anyInTb && (i == 0 || qA > bestA)) {
          bestA = qA;
          bestAIdx = static_cast<int>(i);
        }
      }
      chosenIdx[wi] = g.anyInTb ? bestGIdx : bestAIdx;
      chosenInTb[wi] = g.anyInTb && bestGInTb;
      continue;
    }

    // allOut + 2-ply enabled: pick top-K ply-1 candidates and expand ply-2!
    anyPly2Games = true;
    const int nCands = static_cast<int>(g.cands.size());
    const int evalCount = std::min(nCands, allOutPly2TopK);
    std::vector<int> order(static_cast<size_t>(nCands));
    for (int i = 0; i < nCands; ++i) {
      order[static_cast<size_t>(i)] = i;
    }
    if (evalCount < nCands) {
      std::vector<double> q1(static_cast<size_t>(nCands));
      for (int i = 0; i < nCands; ++i) {
        const CandMove &cm = g.cands[static_cast<size_t>(i)];
        const double v = static_cast<double>(extVals1[static_cast<size_t>(cm.extIdx)]);
        const double fv = std::isfinite(v) ? v : 0.0;
        const double raw = cm.deadSpawn ? std::min(0.0, fv) : fv;
        q1[static_cast<size_t>(i)] = das::REWARD_NORM_TETRIS[cm.lc] + disc.f[cm.lc] * raw;
      }
      std::partial_sort(order.begin(), order.begin() + evalCount, order.end(),
                        [&](int a, int b) { return (q1[a] != q1[b]) ? (q1[a] > q1[b]) : (a < b); });
    }

    g.ply2Branches.clear();
    g.ply2Moves.clear();
    g.ply2Branches.resize(static_cast<size_t>(evalCount));
    for (int ci = 0; ci < evalCount; ++ci) {
      const int idx1 = order[static_cast<size_t>(ci)];
      const CandMove &c1 = g.cands[static_cast<size_t>(idx1)];
      const das::Board20 b1 = das::Board20::fromRows(c1.afterRows);
      const das::TuckSetupInfo tucks1 = das::computeTuckSetupInfo(b1);

      Ply2Branch &br = g.ply2Branches[static_cast<size_t>(ci)];
      br.cand1Idx = idx1;
      br.rank = static_cast<uint16_t>(ci);
      for (int n = 0; n < das::NUM_PIECES; ++n) {
        br.pieceOffset[n] = static_cast<uint32_t>(g.ply2Moves.size());
        das::findPlacements10Hz(b1, tucks1, n, gravity, plNext);
        if (plNext.count == 0) {
          br.noLegal[n] = true;
          continue;
        }
        br.noLegal[n] = false;
        for (int j = 0; j < plNext.count; ++j) {
          const das::CompactPlacement &pNext = plNext.data[j];
          Ply2Move pm{};
          pm.lc = das::applyPlacement20(b1, n, pNext.rot, pNext.x, pNext.y, afterNextRows);
          const int sr2 = (pm.lc == 0) ? std::max(0, std::min(static_cast<int>(b1.topNonEmptyRow),
                                                              static_cast<int>(pNext.y)))
                                       : 0;
          das::BoardKey key2{};
          const bool skipKey =
              (pm.lc == 0 && b1.numHoles > das::KEY_MAX_HOLES && pNext.tuckInput == '.');
          const bool fits2 =
              (!skipKey && hasTb) ? das::encodeBoardKey(afterNextRows, key2, sr2) : false;
          pm.hitTb = hasTb && fits2 && tb->lookupContinuation(key2, n, pm.tbCont);
          if (!pm.hitTb) {
            const bool topBusy =
                ((afterNextRows[0] | afterNextRows[1] | afterNextRows[2]) & das::FULL_ROW_MASK)
                != 0U;
            pm.deadSpawn = topBusy && !das::anyPieceHasLegalMove10Hz(afterNextRows, gravity);
            pm.extIdx = req2.add(afterNextRows, static_cast<uint8_t>(n));
          }
          g.ply2Moves.push_back(pm);
        }
      }
      br.pieceOffset[das::NUM_PIECES] = static_cast<uint32_t>(g.ply2Moves.size());
    }
  }

  // 3. Batch-evaluate all deduplicated ply-2 OUT boards in one MPS RPC call and fold expectimax!
  if (anyPly2Games) {
    std::vector<float> extVals2;
    if (!queryExternalBatch(req2, extVals2)) {
      return false;
    }
    for (size_t wi = 0; wi < wave.size(); ++wi) {
      auto &g = wave[wi];
      if (g.done || g.cands.empty() || chosenIdx[wi] >= 0) {
        continue;
      }
      bool anyCandHitTb2 = false;
      das::detail::PlyCandWinner20 bestG = das::detail::PlyCandWinner20::worst();
      das::detail::PlyCandWinner20 bestNN = das::detail::PlyCandWinner20::worst();

      for (size_t ci = 0; ci < g.ply2Branches.size(); ++ci) {
        const Ply2Branch &br = g.ply2Branches[ci];
        const CandMove &c1 = g.cands[static_cast<size_t>(br.cand1Idx)];
        const double rew1 = das::REWARD_NORM_TETRIS[c1.lc];
        const double dFac1 = disc.f[c1.lc];

        double expG = 0.0, expNN = 0.0, expR = 0.0;
        bool anyBestTb = false;
        for (int n = 0; n < das::NUM_PIECES; ++n) {
          const double wn = das::pieceTransitionProb(das::RngMode::Nes, g.curPiece, n);
          if (br.noLegal[n]) {
            expR += wn * das::detail::SPAWN_DEATH_RAW_PENALTY;
            continue;
          }
          double bG = -std::numeric_limits<double>::infinity();
          double bNN = -std::numeric_limits<double>::infinity();
          double bR = -std::numeric_limits<double>::infinity();
          bool bGTb = false;
          const uint32_t s = br.pieceOffset[n];
          const uint32_t e = br.pieceOffset[n + 1];
          for (uint32_t j = s; j < e; ++j) {
            const Ply2Move &pm = g.ply2Moves[j];
            const double rew2 = das::REWARD_NORM_TETRIS[pm.lc];
            const double dFac2 = disc.f[pm.lc];
            double qG = rew2, qNN = rew2, qR = rew2;
            if (pm.hitTb) {
              qG = rew2 + dFac2 * pm.tbCont;
              qNN = qG;
              qR = qG;
            } else {
              const double v = static_cast<double>(extVals2[static_cast<size_t>(pm.extIdx)]);
              const double fv = std::isfinite(v) ? v : 0.0;
              const double raw = pm.deadSpawn ? std::min(0.0, fv) : fv;
              const double nonNeg = pm.deadSpawn ? 0.0 : ((fv > 0.0) ? fv : 0.0);
              qR = rew2 + dFac2 * raw;
              qNN = rew2 + dFac2 * nonNeg;
              qG = rew2 + dFac2 * std::max(0.0, nonNeg - clampedMargin);
            }
            if (j == s
                || qG > bG + das::detail::HYBRID_TIE_EPS
                || (std::abs(qG - bG) <= das::detail::HYBRID_TIE_EPS && pm.hitTb && !bGTb)) {
              bG = qG;
              bGTb = pm.hitTb;
            }
            if (j == s || qNN > bNN) {
              bNN = qNN;
            }
            if (j == s || qR > bR) {
              bR = qR;
            }
          }
          if (bGTb) {
            anyBestTb = true;
          }
          expG += wn * bG;
          expNN += wn * bNN;
          expR += wn * bR;
        }

        const das::detail::PlyCandWinner20 cand{rew1 + dFac1 * expG,
                                                rew1 + dFac1 * expNN,
                                                rew1 + dFac1 * expR,
                                                br.cand1Idx,
                                                br.rank,
                                                anyBestTb};
        if (anyBestTb) {
          anyCandHitTb2 = true;
        }
        if (ci == 0 || das::detail::betterPlyGrounded20(cand, bestG)) {
          bestG = cand;
        }
        if (ci == 0 || das::detail::betterPlyNonNeg20(cand, bestNN)) {
          bestNN = cand;
        }
      }
      const auto &win = anyCandHitTb2 ? bestG : bestNN;
      chosenIdx[wi] = win.idx;
      chosenInTb[wi] = false;
    }
  }

  // 4. Commit chosen moves and advance game states
  for (size_t wi = 0; wi < wave.size(); ++wi) {
    auto &g = wave[wi];
    if (g.done || g.cands.empty()) {
      continue;
    }
    const CandMove &win = g.cands[static_cast<size_t>(chosenIdx[wi])];
    if (chosenInTb[wi]) {
      ++g.tbHits;
    }
    if (!g.anyInTb) {
      ++g.allOutMoves;
    }
    g.board = das::Board20::fromRows(win.afterRows);
    static constexpr int64_t LINE_CLEAR_BASE[5] = {0, 40, 100, 300, 1200};
    g.score += LINE_CLEAR_BASE[win.lc] * 19LL;
    g.empReturn += g.discPow * das::REWARD_NORM_TETRIS[win.lc];
    g.discPow *= disc.f[win.lc];
    g.lines += win.lc;
    if (win.lc == 4) {
      g.tetrisLines += 4;
    }
    ++g.pieces;
    g.sumMaxH += static_cast<uint64_t>(boardMaxHeight(g.board));
    g.curPiece = g.rng.sampleNextPiece(das::RngMode::Nes, g.curPiece);
  }
  return true;
}

int runFullGames(const Config &cfg, const das::IndexedNnbTablebase *tb,
                 const das::TinyDasNet *mixedNn) {
  const das::StepDiscountTable20 disc = das::StepDiscountTable20::make(cfg.gamma, cfg.discountMode);
  const int gravity = cfg.gravity;
  const bool useTb = !cfg.standalone && (tb != nullptr && tb->isLoaded());

  std::vector<ActiveGame> results(static_cast<size_t>(cfg.games));
  int nextToStart = 0;

  while (nextToStart < cfg.games) {
    const int cnt = std::min(cfg.waveSize, cfg.games - nextToStart);
    std::vector<ActiveGame> wave(static_cast<size_t>(cnt));
    for (int i = 0; i < cnt; ++i) {
      const int gIdx = nextToStart + i;
      wave[static_cast<size_t>(i)].gameIdx = gIdx;
      wave[static_cast<size_t>(i)].rng = das::Rng(cfg.seed + static_cast<uint64_t>(gIdx) * 1009ULL);
      wave[static_cast<size_t>(i)].curPiece =
          wave[static_cast<size_t>(i)].rng.sampleOpeningPiece(das::RngMode::Nes);
    }

    while (true) {
      int alive = 0;
      for (auto &g : wave) {
        if (!g.done) {
          if ((cfg.maxLines > 0 && g.lines >= cfg.maxLines) || g.pieces >= cfg.maxPieces) {
            g.done = true;
          } else {
            ++alive;
          }
        }
      }
      if (alive == 0) {
        break;
      }
      if (!evalWaveStep(wave, tb, mixedNn, gravity, disc, cfg.outMargin, useTb,
                        cfg.allOutPly2TopK)) {
        std::fprintf(stderr, "RPC failure during wave\n");
        return 1;
      }
    }

    for (int i = 0; i < cnt; ++i) {
      results[static_cast<size_t>(nextToStart + i)] = std::move(wave[static_cast<size_t>(i)]);
    }
    nextToStart += cnt;
  }

  double sumScore = 0.0, sumScoreSq = 0.0, sumEmp = 0.0;
  uint64_t totalPieces = 0, totalLines = 0, totalTetrisLines = 0, totalTbHits = 0, totalAllOut = 0,
           totalMaxH = 0;
  int goalCount = 0;
  std::vector<int64_t> scores;
  scores.reserve(results.size());
  for (const auto &g : results) {
    const double s = static_cast<double>(g.score);
    sumScore += s;
    sumScoreSq += s * s;
    sumEmp += g.empReturn;
    scores.push_back(g.score);
    totalPieces += static_cast<uint64_t>(g.pieces);
    totalLines += static_cast<uint64_t>(g.lines);
    totalTetrisLines += static_cast<uint64_t>(g.tetrisLines);
    totalTbHits += g.tbHits;
    totalAllOut += g.allOutMoves;
    totalMaxH += g.sumMaxH;
    if (g.lines >= 130) {
      ++goalCount;
    }
  }
  std::sort(scores.begin(), scores.end());
  const double n = static_cast<double>(results.size());
  const double meanScore = sumScore / n;
  const double varScore = std::max(0.0, sumScoreSq / n - meanScore * meanScore);
  const double seScore = std::sqrt(varScore / n);
  const double goalRate = 100.0 * static_cast<double>(goalCount) / n;
  const double trt =
      totalLines > 0
          ? 100.0 * static_cast<double>(totalTetrisLines) / static_cast<double>(totalLines)
          : 0.0;
  const double tbHitPct =
      totalPieces > 0 ? 100.0 * static_cast<double>(totalTbHits) / static_cast<double>(totalPieces)
                      : 0.0;
  const double allOutPct =
      totalPieces > 0 ? 100.0 * static_cast<double>(totalAllOut) / static_cast<double>(totalPieces)
                      : 0.0;
  const double avgH =
      totalPieces > 0 ? static_cast<double>(totalMaxH) / static_cast<double>(totalPieces) : 0.0;
  const double adj = meanScore + 450000.0 * (static_cast<double>(goalCount) / n);

  std::fprintf(stderr,
               "NNB_BENCH games=%d mode=%s ply2k=%d margin=%.3f gamma=%.4f | Score=%.1f +/- %.1f "
               "(med=%lld) | Goal=%.2f%% | TRT=%.2f%% | Hit=%.2f%% | allOut=%.2f%% | "
               "avgMaxH=%.2f | empG=%.4f | Adj=%.1f\n",
               cfg.games,
               cfg.standalone ? "standalone"
                              : (mixedNn && mixedNn->isLoaded() ? "two-tier" : "full-hybrid"),
               cfg.allOutPly2TopK, cfg.outMargin, cfg.gamma, meanScore, seScore,
               static_cast<long long>(scores[scores.size() / 2]), goalRate, trt, tbHitPct,
               allOutPct, avgH, sumEmp / n, adj);
  return 0;
}

int runDigSuite(const Config &cfg, const das::IndexedNnbTablebase *tb,
                const das::TinyDasNet *mixedNn) {
  das::DigDatasetHeaderV2 digHdr{};
  std::vector<das::DigState20> digStates;
  std::string err;
  if (!das::loadDigDataset(cfg.digSuitePath, digHdr, digStates, &err)) {
    std::fprintf(stderr, "Error loading dig suite: %s\n", err.c_str());
    return 1;
  }
  const das::StepDiscountTable20 disc = das::StepDiscountTable20::make(cfg.gamma, cfg.discountMode);
  const int gravity = cfg.gravity;
  const bool useTb = !cfg.standalone && (tb != nullptr && tb->isLoaded());
  const int totalEpisodes = static_cast<int>(digStates.size()) * cfg.digTrialsPerState;

  std::vector<ActiveGame> wave(static_cast<size_t>(totalEpisodes));
  for (size_t si = 0; si < digStates.size(); ++si) {
    const auto &st = digStates[si];
    for (int t = 0; t < cfg.digTrialsPerState; ++t) {
      const size_t idx = si * static_cast<size_t>(cfg.digTrialsPerState) + static_cast<size_t>(t);
      ActiveGame &g = wave[idx];
      g.gameIdx = static_cast<int>(idx);
      g.board = das::Board20::fromRows(st.rows);
      g.curPiece = st.curPiece;
      g.rng = das::Rng(cfg.digSeed
                       + static_cast<uint64_t>(si) * 1009ULL
                       + static_cast<uint64_t>(t) * 1000003ULL);
    }
  }

  for (int step = 0; step < cfg.digHorizon; ++step) {
    int alive = 0;
    for (const auto &g : wave) {
      if (!g.done) {
        ++alive;
      }
    }
    if (alive == 0) {
      break;
    }
    if (!evalWaveStep(wave, tb, mixedNn, gravity, disc, cfg.outMargin, useTb, cfg.allOutPly2TopK)) {
      std::fprintf(stderr, "RPC failure during dig suite\n");
      return 1;
    }
  }

  double sumRecVal = 0.0;
  int recovered = 0;
  int survived = 0;
  for (const auto &g : wave) {
    double termVal = 0.0;
    if (!g.toppedOut) {
      ++survived;
      if (tb != nullptr && tb->isLoaded()) {
        das::BoardKey bk{};
        if (das::encodeBoardKey(g.board.rows(), bk, 0)) {
          double ev = 0.0;
          bool ok = true;
          for (int p = 0; p < das::NUM_PIECES; ++p) {
            double vp = 0.0;
            if (!tb->lookupContinuation(bk, p, vp)) {
              ok = false;
              break;
            }
            ev += das::openingPieceProb(das::RngMode::Nes, p) * vp;
          }
          if (ok) {
            termVal = ev;
          }
        }
      }
    }
    const double recVal = g.empReturn + g.discPow * termVal;
    sumRecVal += recVal;
    if (recVal >= cfg.digThreshold) {
      ++recovered;
    }
  }
  const double n = static_cast<double>(totalEpisodes);
  std::fprintf(stderr,
               "DIG_SUITE states=%zu trials=%d horizon=%d mode=%s | RecVal=%.4f | "
               "Recovered(>=%.1f)=%.2f%% | Survived=%.2f%%\n",
               digStates.size(), cfg.digTrialsPerState, cfg.digHorizon,
               cfg.standalone ? "nn-only"
                              : (mixedNn && mixedNn->isLoaded() ? "two-tier" : "hybrid"),
               sumRecVal / n, cfg.digThreshold, 100.0 * static_cast<double>(recovered) / n,
               100.0 * static_cast<double>(survived) / n);
  return 0;
}

} // namespace

int main(int argc, char **argv) {
  Config cfg;
  for (int i = 1; i < argc; ++i) {
    std::string_view arg(argv[i]);
    auto getVal = [&](std::string_view pfx) -> std::string_view { return arg.substr(pfx.size()); };
    if (arg.rfind("--tb=", 0) == 0) {
      cfg.tbPath = std::string(getVal("--tb="));
    } else if (arg.rfind("--mixed-nn=", 0) == 0) {
      cfg.mixedNnPath = std::string(getVal("--mixed-nn="));
    } else if (arg.rfind("--dig-suite=", 0) == 0) {
      cfg.digSuitePath = std::string(getVal("--dig-suite="));
    } else if (arg.rfind("--games=", 0) == 0) {
      cfg.games = std::atoi(std::string(getVal("--games=")).c_str());
    } else if (arg.rfind("--wave=", 0) == 0) {
      cfg.waveSize = std::atoi(std::string(getVal("--wave=")).c_str());
    } else if (arg.rfind("--allout-ply2-topk=", 0) == 0) {
      cfg.allOutPly2TopK = std::atoi(std::string(getVal("--allout-ply2-topk=")).c_str());
    } else if (arg.rfind("--out-margin=", 0) == 0) {
      cfg.outMargin = std::atof(std::string(getVal("--out-margin=")).c_str());
    } else if (arg.rfind("--gamma=", 0) == 0) {
      const std::string s(getVal("--gamma="));
      char *endPtr = nullptr;
      const double g = std::strtod(s.c_str(), &endPtr);
      if (s.empty()
          || endPtr == nullptr
          || *endPtr != '\0'
          || !std::isfinite(g)
          || g <= 0.0
          || g > 1.0) {
        std::fprintf(stderr, "Invalid --gamma (must be in (0, 1]): %s\n", argv[i]);
        sendShutdown();
        return 1;
      }
      cfg.gamma = g;
      cfg.gammaExplicit = true;
    } else if (arg.rfind("--seed=", 0) == 0) {
      cfg.seed = std::strtoull(std::string(getVal("--seed=")).c_str(), nullptr, 10);
    } else if (arg == "--standalone") {
      cfg.standalone = true;
    } else {
      std::fprintf(stderr, "Unknown arg: %s\n", argv[i]);
      sendShutdown();
      return 1;
    }
  }
  if (cfg.games <= 0 || cfg.waveSize <= 0) {
    std::fprintf(stderr, "Invalid --games=%d or --wave=%d (must be > 0)\n", cfg.games,
                 cfg.waveSize);
    sendShutdown();
    return 1;
  }
  if (!cfg.standalone && cfg.tbPath.empty()) {
    std::fprintf(stderr, "Error: must specify --tb=PATH or --standalone\n");
    sendShutdown();
    return 1;
  }

  das::IndexedNnbTablebase tb;
  if (!cfg.tbPath.empty()) {
    das::MappedNnbTablebase mtb;
    std::string err;
    if (!mtb.open(cfg.tbPath, &err, false) || !tb.buildFromMapped(mtb, &err)) {
      std::fprintf(stderr, "Failed to load TB: %s\n", err.c_str());
      sendShutdown();
      return 1;
    }
    if (cfg.gammaExplicit && std::abs(cfg.gamma - mtb.gamma()) > 1e-9) {
      std::fprintf(stderr, "Explicit --gamma=%.5f conflicts with TB gamma=%.5f\n", cfg.gamma,
                   mtb.gamma());
      mtb.close();
      sendShutdown();
      return 1;
    }
    if (mtb.rngMode() != das::RngMode::Nes) {
      std::fprintf(stderr, "Unsupported TB rngMode=%u (only NES RNG supported)\n",
                   static_cast<unsigned>(mtb.rngMode()));
      mtb.close();
      sendShutdown();
      return 1;
    }
    cfg.gamma = mtb.gamma();
    cfg.discountMode = mtb.discountMode();
    cfg.gravity = mtb.gravity();
    mtb.close();
  }

  das::TinyDasNet mixedNn;
  if (!cfg.mixedNnPath.empty()) {
    std::string err;
    if (!mixedNn.loadForMode(cfg.mixedNnPath, das::PlayMode::NoNextBox, &err)) {
      std::fprintf(stderr, "Failed to load mixed NN: %s\n", err.c_str());
      sendShutdown();
      return 1;
    }
  }

  int rc = 0;
  if (!cfg.digSuitePath.empty()) {
    rc = runDigSuite(cfg, tb.isLoaded() ? &tb : nullptr, mixedNn.isLoaded() ? &mixedNn : nullptr);
  } else {
    rc = runFullGames(cfg, tb.isLoaded() ? &tb : nullptr, mixedNn.isLoaded() ? &mixedNn : nullptr);
  }
  sendShutdown();
  return rc;
}
