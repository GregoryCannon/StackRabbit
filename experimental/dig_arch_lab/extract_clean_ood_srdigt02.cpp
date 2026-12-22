// Extracts regime-matched clean in-TB, high-eps danger/topout, and diverse synthetic tall-slab
// OOD calibration decisions anchored on a NNB Level 18 tablebase (SRTBN002), writing standard
// stationary SRDIGT02 train + strictly board-disjoint (rows-only) validation files.
//
// Move labeling:
//   - in-TB child:      exact tb.lookupContinuation(afterKey, curPiece) [IN_TB | SUPERVISED]
//   - dead-spawn child: 0.0                                             [TERMINAL | SUPERVISED]
//   - alive out-of-TB:  ply-1 stratified M-stream H-step CRN (tb, nn)   [SUPERVISED]

#include "experimental/das_tablebase/core_20row.hpp"
#include "experimental/das_tablebase/nnb_search_20row.hpp"
#include "experimental/das_tablebase/nnue_20row.hpp"
#include "experimental/das_tablebase/out_of_tb_teacher_20row.hpp"
#include "experimental/das_tablebase/tablebase_io_20row.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <vector>

namespace {

struct Config {
  std::string tbPath;
  std::string nnPath;
  std::string outTrainPath;
  std::string outValPath;
  std::string excludePaths; // Comma-separated SRDIGT02 files whose 20-row boards are excluded
  int trainClean = 10000;
  int trainDanger = 2500;
  int trainTallOod = 1500;
  int valClean = 2000;
  int valDanger = 500;
  int crnStreams = 16;
  int crnHorizon = 36;
  double outMargin = 0.05;
  int threads = 10;
  uint64_t seed = 77000000ULL;
};

struct RowsOnlyKey {
  std::array<uint16_t, das::BOARD_ROWS> rows;
  bool operator==(const RowsOnlyKey &o) const noexcept { return rows == o.rows; }
};

struct RowsOnlyKeyHash {
  size_t operator()(const RowsOnlyKey &k) const noexcept {
    uint64_t h = 0xCBF29CE484222325ULL;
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

struct CandidateDec {
  std::array<uint16_t, das::BOARD_ROWS> rows;
  int8_t curPiece = 0;
  uint32_t sourceGame = 0;
};

int boardMaxHeight(const uint16_t rows[das::BOARD_ROWS]) noexcept {
  for (int r = 0; r < das::BOARD_ROWS; ++r) {
    if ((rows[r] & das::FULL_ROW_MASK) != 0U) {
      return das::BOARD_ROWS - r;
    }
  }
  return 0;
}

// Canonical OOD probe shapes matching nnue_20row.hpp::printOodProbes and audit_spatial_net.py
// exactly (col c -> bit 9 - c, so col 9 right well = 0x3FE).
std::unordered_set<RowsOnlyKey, RowsOnlyKeyHash> buildCanonicalOodProbeSet() {
  std::unordered_set<RowsOnlyKey, RowsOnlyKeyHash> s;
  auto addCleanWell = [&](int h, int wellCol) {
    RowsOnlyKey k{};
    k.rows.fill(0U);
    const uint16_t mask = static_cast<uint16_t>(das::FULL_ROW_MASK & ~(1U << (9 - wellCol)));
    for (int r = das::BOARD_ROWS - h; r < das::BOARD_ROWS; ++r) {
      k.rows[static_cast<size_t>(r)] = mask;
    }
    s.insert(k);
  };
  for (int h : {0, 4, 8, 10, 12, 14, 16, 18}) {
    addCleanWell(h, 9);
    addCleanWell(h, 0);
  }
  // Exact nnue_20row.hpp::printOodProbes makeHoled(h, 3)
  for (int h : {10, 12, 14, 16}) {
    RowsOnlyKey k{};
    k.rows.fill(0U);
    const uint16_t mask9 = 0x3FEU;
    for (int r = das::BOARD_ROWS - h; r < das::BOARD_ROWS; ++r) {
      k.rows[static_cast<size_t>(r)] = mask9;
    }
    for (int j = 0; j < 3 && j < h - 1; ++j) {
      const int r = das::BOARD_ROWS - 1 - j;
      const int c = (j * 3) % 8;
      k.rows[static_cast<size_t>(r)] &= static_cast<uint16_t>(~(1U << (9 - c)));
    }
    s.insert(k);
  }
  // Exact nnue_20row.hpp::printOodProbes makeSpire() (rows 2..19 = 0x070)
  {
    RowsOnlyKey k{};
    k.rows.fill(0U);
    for (int r = 2; r < das::BOARD_ROWS; ++r) {
      k.rows[static_cast<size_t>(r)] = 0x070U;
    }
    s.insert(k);
  }
  return s;
}

bool loadExcludeBoardKeys(const std::string &csvPaths,
                          std::unordered_set<RowsOnlyKey, RowsOnlyKeyHash> &seenBoards) {
  size_t pos = 0;
  while (pos < csvPaths.size()) {
    size_t comma = csvPaths.find(',', pos);
    std::string p =
        (comma == std::string::npos) ? csvPaths.substr(pos) : csvPaths.substr(pos, comma - pos);
    pos = (comma == std::string::npos) ? csvPaths.size() : comma + 1;
    if (p.empty()) {
      continue;
    }
    std::ifstream ifs(p, std::ios::binary);
    if (!ifs) {
      std::fprintf(stderr, "Cannot open exclude file: %s\n", p.c_str());
      return false;
    }
    das::OutOfTbTeacherHeaderV2 hdr{};
    ifs.read(reinterpret_cast<char *>(&hdr), sizeof(hdr));
    if (!ifs || std::memcmp(hdr.magic, "SRDIGT02", 8) != 0) {
      std::fprintf(stderr, "Invalid SRDIGT02 exclude file: %s\n", p.c_str());
      return false;
    }
    std::vector<das::OutOfTbTeacherDecisionRec> decs(hdr.numDecisions);
    ifs.read(reinterpret_cast<char *>(decs.data()),
             static_cast<std::streamsize>(decs.size() * sizeof(das::OutOfTbTeacherDecisionRec)));
    std::vector<das::OutOfTbTeacherMoveRec> moves(hdr.totalMoves);
    ifs.read(reinterpret_cast<char *>(moves.data()),
             static_cast<std::streamsize>(moves.size() * sizeof(das::OutOfTbTeacherMoveRec)));
    if (!ifs) {
      std::fprintf(stderr, "Short read on exclude file: %s\n", p.c_str());
      return false;
    }
    for (const auto &d : decs) {
      RowsOnlyKey k{};
      for (int r = 0; r < das::BOARD_ROWS; ++r) {
        k.rows[static_cast<size_t>(r)] = static_cast<uint16_t>(d.rows[r] & das::FULL_ROW_MASK);
      }
      seenBoards.insert(k);
    }
    for (const auto &m : moves) {
      RowsOnlyKey k{};
      for (int r = 0; r < das::BOARD_ROWS; ++r) {
        k.rows[static_cast<size_t>(r)] = static_cast<uint16_t>(m.afterRows[r] & das::FULL_ROW_MASK);
      }
      seenBoards.insert(k);
    }
  }
  return true;
}

double runCrnShort(const das::Board20 &startBoard, int startPrev, const int8_t *pieceSeq,
                   int horizon, int gravity, double gamma, das::DiscountMode discMode,
                   const das::StepDiscountTable20 &disc, const das::IndexedNnbTablebase &tb,
                   const das::TinyDasNet &nn, double outMargin, das::PlacementList &pl,
                   uint8_t &endReasonOut) noexcept {
  const uint16_t *sr = startBoard.rows();
  if ((((sr[0] | sr[1] | sr[2]) & das::FULL_ROW_MASK) != 0U)
      && !das::anyPieceHasLegalMove10Hz(sr, gravity)) {
    endReasonOut = 1; // topout
    return 0.0;
  }
  das::Board20 b = startBoard;
  int prev = startPrev;
  double accRew = 0.0;
  double discPow = 1.0;
  for (int t = 0; t < horizon; ++t) {
    const int curP = static_cast<int>(pieceSeq[t]);
    const das::HybridNnbChoice20 ch =
        das::chooseHybridNnbMove20(b, curP, gravity, gamma, discMode, &tb, &nn, outMargin, pl);
    if (!ch.hasMove) {
      endReasonOut = 1; // topout
      return accRew;
    }
    accRew += discPow * das::REWARD_NORM_TETRIS[ch.linesCleared];
    discPow *= disc.f[ch.linesCleared];
    if (ch.chosenInTb) {
      double tbCont = 0.0;
      if (tb.lookupContinuation(ch.afterKey, curP, tbCont)) {
        endReasonOut = 0; // TB re-entry
        return accRew + discPow * tbCont;
      }
    }
    b = ch.afterBoard;
    prev = curP;
  }
  double raw = 0.0, nonNeg = 0.0;
  nn.evalContinuationPair(b.rows(), prev, raw, nonNeg, gravity);
  endReasonOut = 2; // horizon cap
  return accRew + discPow * nonNeg;
}

bool collectCleanAndDanger(const das::IndexedNnbTablebase &tb, const das::TinyDasNet &nn,
                           int targetClean, int targetDanger, uint64_t seed, double outMargin,
                           double gamma, das::DiscountMode discMode, int gravity,
                           std::unordered_set<RowsOnlyKey, RowsOnlyKeyHash> &seenBoards,
                           const std::unordered_set<RowsOnlyKey, RowsOnlyKeyHash> &canonicalProbes,
                           std::vector<CandidateDec> &outDecs) {
  const das::StepDiscountTable20 disc = das::StepDiscountTable20::make(gamma, discMode);
  const double clampedMargin = std::max(0.0, outMargin);
  das::PlacementList pl;

  // 1. Clean stratified across 4 height buckets: H=0..3, 4..6, 7..9, 10+
  // Reuses single findPlacements10Hz pass per step (no duplicate placement search).
  int cleanCap[4] = {
      targetClean / 4,
      targetClean / 4,
      targetClean / 4,
      targetClean - 3 * (targetClean / 4),
  };
  int cleanGot[4] = {0, 0, 0, 0};
  int totalCleanGot = 0;

  uint32_t gameId = 0;
  uint16_t afterBuf[das::MAX_PLACEMENTS][das::BOARD_ROWS];
  uint8_t lcBuf[das::MAX_PLACEMENTS];
  bool hitTbBuf[das::MAX_PLACEMENTS];
  double tbContBuf[das::MAX_PLACEMENTS];

  while (totalCleanGot < targetClean && gameId < 120000U) {
    ++gameId;
    das::Rng rng(seed + static_cast<uint64_t>(gameId) * 1009ULL);
    das::Board20 board = das::Board20::empty();
    int curPiece = rng.sampleOpeningPiece(das::RngMode::Nes);
    // Once low/mid buckets (0..2) fill, boost exploration to reach H>=10 clean frontier rapidly
    const bool onlyHighBucketLeft =
        (cleanGot[0] >= cleanCap[0] && cleanGot[1] >= cleanCap[1] && cleanGot[2] >= cleanCap[2]);
    const double eps = onlyHighBucketLeft ? 0.12 : ((gameId % 5U == 0U) ? 0.04 : 0.0);
    int lines = 0;
    int capThisGame = 0;

    for (int step = 0; step < 360 && lines < 130 && totalCleanGot < targetClean; ++step) {
      const das::TuckSetupInfo tucks = das::computeTuckSetupInfo(board);
      das::findPlacements10Hz(board, tucks, curPiece, gravity, pl);
      if (pl.count == 0) {
        break;
      }

      bool anyInTb = false;
      for (int i = 0; i < pl.count; ++i) {
        const auto &p = pl.data[i];
        lcBuf[i] = das::applyPlacement20(board, curPiece, p.rot, p.x, p.y, afterBuf[i]);
        const int sr = (lcBuf[i] == 0)
                           ? std::max(0, std::min(static_cast<int>(board.topNonEmptyRow),
                                                  static_cast<int>(p.y)))
                           : 0;
        das::BoardKey bk{};
        tbContBuf[i] = 0.0;
        hitTbBuf[i] = das::encodeBoardKey(afterBuf[i], bk, sr)
                      && tb.lookupContinuation(bk, curPiece, tbContBuf[i]);
        if (hitTbBuf[i]) {
          anyInTb = true;
        }
      }

      const int h = boardMaxHeight(board.rows());
      const int bucket = (h <= 3) ? 0 : ((h <= 6) ? 1 : ((h <= 9) ? 2 : 3));
      if (anyInTb && cleanGot[bucket] < cleanCap[bucket] && capThisGame < 10) {
        RowsOnlyKey rk{};
        for (int r = 0; r < das::BOARD_ROWS; ++r) {
          rk.rows[static_cast<size_t>(r)] =
              static_cast<uint16_t>(board.rows()[r] & das::FULL_ROW_MASK);
        }
        bool touchesProbe = (canonicalProbes.find(rk) != canonicalProbes.end());
        for (int i = 0; !touchesProbe && i < pl.count; ++i) {
          RowsOnlyKey ark{};
          for (int r = 0; r < das::BOARD_ROWS; ++r) {
            ark.rows[static_cast<size_t>(r)] =
                static_cast<uint16_t>(afterBuf[i][r] & das::FULL_ROW_MASK);
          }
          if (canonicalProbes.find(ark) != canonicalProbes.end()) {
            touchesProbe = true;
          }
        }
        if (!touchesProbe && seenBoards.insert(rk).second) {
          CandidateDec cd{};
          cd.rows = rk.rows;
          cd.curPiece = static_cast<int8_t>(curPiece);
          cd.sourceGame = gameId;
          outDecs.push_back(cd);
          ++cleanGot[bucket];
          ++totalCleanGot;
          ++capThisGame;
        }
      }

      // Advance game reusing already-computed placements & TB hits
      int pick = 0;
      if (eps > 0.0 && (rng.nextU64() % 1000ULL) < static_cast<uint64_t>(eps * 1000.0)) {
        pick = static_cast<int>(rng.nextU64() % static_cast<uint64_t>(pl.count));
      } else {
        double bestQ = -std::numeric_limits<double>::infinity();
        bool bestInTb = false;
        for (int i = 0; i < pl.count; ++i) {
          const double rew = das::REWARD_NORM_TETRIS[lcBuf[i]];
          const double dFac = disc.f[lcBuf[i]];
          double q = rew;
          if (hitTbBuf[i]) {
            q = rew + dFac * tbContBuf[i];
          } else {
            double raw = 0.0, nonNeg = 0.0;
            nn.evalContinuationPair(afterBuf[i], curPiece, raw, nonNeg, gravity);
            q = anyInTb ? (rew + dFac * std::max(0.0, nonNeg - clampedMargin)) : (rew + dFac * raw);
          }
          if (i == 0
              || q > bestQ + das::detail::HYBRID_TIE_EPS
              || (std::abs(q - bestQ) <= das::detail::HYBRID_TIE_EPS && hitTbBuf[i] && !bestInTb)) {
            bestQ = q;
            bestInTb = hitTbBuf[i];
            pick = i;
          }
        }
      }
      lines += lcBuf[pick];
      board = das::Board20::fromRows(afterBuf[pick]);
      curPiece = rng.sampleNextPiece(das::RngMode::Nes, curPiece);
    }

    if (gameId % 2000U == 0U && totalCleanGot < targetClean) {
      std::fprintf(
          stderr, "[extract] clean progress: %d/%d (H0-3=%d H4-6=%d H7-9=%d H10+=%d) @ %u games\n",
          totalCleanGot, targetClean, cleanGot[0], cleanGot[1], cleanGot[2], cleanGot[3], gameId);
      std::fflush(stderr);
    }
  }
  std::fprintf(
      stderr, "[extract] Clean collected=%d/%d (H0-3=%d H4-6=%d H7-9=%d H10+=%d) in %u games\n",
      totalCleanGot, targetClean, cleanGot[0], cleanGot[1], cleanGot[2], cleanGot[3], gameId);

  // 2. High-eps danger & near-topout decisions (H >= 11)
  int dangerGot = 0;
  uint32_t dGame = 0;
  while (dangerGot < targetDanger && dGame < 120000U) {
    ++dGame;
    das::Rng rng(seed + 500000000ULL + static_cast<uint64_t>(dGame) * 1009ULL);
    das::Board20 board = das::Board20::empty();
    int curPiece = rng.sampleOpeningPiece(das::RngMode::Nes);
    int capThisGame = 0;

    for (int step = 0; step < 260 && dangerGot < targetDanger; ++step) {
      const das::TuckSetupInfo tucks = das::computeTuckSetupInfo(board);
      das::findPlacements10Hz(board, tucks, curPiece, gravity, pl);
      if (pl.count == 0) {
        break;
      }
      const int h = boardMaxHeight(board.rows());
      if (h >= 11 && capThisGame < 6) {
        RowsOnlyKey rk{};
        for (int r = 0; r < das::BOARD_ROWS; ++r) {
          rk.rows[static_cast<size_t>(r)] =
              static_cast<uint16_t>(board.rows()[r] & das::FULL_ROW_MASK);
        }
        bool touchesProbe = (canonicalProbes.find(rk) != canonicalProbes.end());
        uint16_t probeTmp[das::BOARD_ROWS];
        for (int i = 0; !touchesProbe && i < pl.count; ++i) {
          const auto &p = pl.data[i];
          (void)das::applyPlacement20(board, curPiece, p.rot, p.x, p.y, probeTmp);
          RowsOnlyKey ark{};
          for (int r = 0; r < das::BOARD_ROWS; ++r) {
            ark.rows[static_cast<size_t>(r)] =
                static_cast<uint16_t>(probeTmp[r] & das::FULL_ROW_MASK);
          }
          if (canonicalProbes.find(ark) != canonicalProbes.end()) {
            touchesProbe = true;
          }
        }
        if (!touchesProbe && seenBoards.insert(rk).second) {
          CandidateDec cd{};
          cd.rows = rk.rows;
          cd.curPiece = static_cast<int8_t>(curPiece);
          cd.sourceGame = 1000000U + dGame;
          outDecs.push_back(cd);
          ++dangerGot;
          ++capThisGame;
        }
      }
      if ((rng.nextU64() % 100ULL) < 48ULL) {
        uint16_t tmpRows[das::BOARD_ROWS];
        const int pick = static_cast<int>(rng.nextU64() % static_cast<uint64_t>(pl.count));
        const auto &p = pl.data[pick];
        (void)das::applyPlacement20(board, curPiece, p.rot, p.x, p.y, tmpRows);
        board = das::Board20::fromRows(tmpRows);
      } else {
        const auto ch = das::chooseHybridNnbMove20(board, curPiece, gravity, gamma, discMode, &tb,
                                                   &nn, outMargin, pl);
        if (!ch.hasMove) {
          break;
        }
        board = ch.afterBoard;
      }
      curPiece = rng.sampleNextPiece(das::RngMode::Nes, curPiece);
    }
  }
  std::fprintf(stderr, "[extract] Danger collected=%d/%d in %u games\n", dangerGot, targetDanger,
               dGame);
  if (totalCleanGot < (targetClean * 9) / 10 || dangerGot < (targetDanger * 9) / 10) {
    std::fprintf(stderr, "[extract] ERROR: severe quota underfill!\n");
    return false;
  }
  return true;
}

void collectSyntheticTallOod(
    int targetTall, uint64_t seed, int gravity,
    std::unordered_set<RowsOnlyKey, RowsOnlyKeyHash> &seenBoards,
    const std::unordered_set<RowsOnlyKey, RowsOnlyKeyHash> &canonicalProbes,
    std::vector<CandidateDec> &outDecs) {
  das::Rng rng(seed + 900000000ULL);
  das::PlacementList pl;
  int got = 0;
  int tries = 0;
  int tallAfterH15Plus = 0;
  uint16_t tmpRows[das::BOARD_ROWS];

  while (got < targetTall && tries < targetTall * 60) {
    ++tries;
    // Diverse tall slabs/wells H = 12..18 (spawn-playable flat slabs, sloped wells, 1..5 holes)
    const int baseH = 12 + static_cast<int>(rng.nextU64() % 7ULL); // 12..18
    const int wellCol = static_cast<int>(rng.nextU64() % 10ULL);
    const bool hasWell = (rng.nextU64() % 5ULL) != 0ULL;
    // 0=truly flat slab/well, 1=mild ±1 flat, 2=sloped clean, 3=1-2 holes, 4=3-5 holes
    const int style = static_cast<int>(rng.nextU64() % 5ULL);

    std::array<int, 10> colH{};
    for (int c = 0; c < 10; ++c) {
      if (hasWell && c == wellCol) {
        colH[static_cast<size_t>(c)] =
            std::max(0, baseH - 4 - static_cast<int>(rng.nextU64() % 8ULL));
      } else if (style == 0) {
        // Truly flat clean tall slab (leaving spawn cols 3..6 slightly lower when baseH >= 17 if
        // needed)
        colH[static_cast<size_t>(c)] = baseH;
      } else if (style == 1) {
        int jitter = static_cast<int>(rng.nextU64() % 3ULL) - 1; // -1, 0, +1
        colH[static_cast<size_t>(c)] = std::clamp(baseH + jitter, 9, 19);
      } else {
        int jitter = static_cast<int>(rng.nextU64() % 5ULL) - 2;
        colH[static_cast<size_t>(c)] = std::clamp(baseH + jitter, 8, 19);
      }
    }
    colH[static_cast<size_t>((wellCol + 5) % 10)] = baseH;

    std::array<uint16_t, das::BOARD_ROWS> rows{};
    rows.fill(0U);
    for (int c = 0; c < 10; ++c) {
      const int ch = colH[static_cast<size_t>(c)];
      const uint16_t bit = static_cast<uint16_t>(1U << (9 - c));
      for (int r = das::BOARD_ROWS - ch; r < das::BOARD_ROWS; ++r) {
        rows[static_cast<size_t>(r)] |= bit;
      }
    }
    // Never leave a completely full row
    const uint16_t wellBit = static_cast<uint16_t>(1U << (9 - wellCol));
    for (int r = 0; r < das::BOARD_ROWS; ++r) {
      if (rows[static_cast<size_t>(r)] == das::FULL_ROW_MASK) {
        rows[static_cast<size_t>(r)] &= static_cast<uint16_t>(~wellBit);
      }
    }
    // Punch buried holes for styles 3 and 4
    const int nHoles = (style <= 2) ? 0
                                    : (style == 3 ? (1 + static_cast<int>(rng.nextU64() % 2ULL))
                                                  : (3 + static_cast<int>(rng.nextU64() % 4ULL)));
    for (int hi = 0; hi < nHoles; ++hi) {
      const int c = static_cast<int>(rng.nextU64() % 10ULL);
      const int ch = colH[static_cast<size_t>(c)];
      if (ch >= 3) {
        const int depth = 1 + static_cast<int>(rng.nextU64() % static_cast<uint64_t>(ch - 1));
        const int r = das::BOARD_ROWS - ch + depth;
        rows[static_cast<size_t>(r)] &= static_cast<uint16_t>(~(1U << (9 - c)));
      }
    }

    RowsOnlyKey rk{rows};
    if (canonicalProbes.find(rk) != canonicalProbes.end()) {
      continue;
    }
    const das::Board20 b = das::Board20::fromRows(rows.data());
    const int curPiece = rng.sampleOpeningPiece(das::RngMode::Nes);
    const das::TuckSetupInfo tucks = das::computeTuckSetupInfo(b);
    das::findPlacements10Hz(b, tucks, curPiece, gravity, pl);
    if (pl.count == 0) {
      continue;
    }

    // Reject if ANY afterRows hits a canonical tall OOD probe (strict afterRows probe disjointness)
    bool touchesProbe = false;
    bool hasTallAfter = false;
    for (int i = 0; i < pl.count; ++i) {
      const auto &p = pl.data[i];
      (void)das::applyPlacement20(b, curPiece, p.rot, p.x, p.y, tmpRows);
      RowsOnlyKey ark{};
      for (int r = 0; r < das::BOARD_ROWS; ++r) {
        ark.rows[static_cast<size_t>(r)] = static_cast<uint16_t>(tmpRows[r] & das::FULL_ROW_MASK);
      }
      if (canonicalProbes.find(ark) != canonicalProbes.end()) {
        touchesProbe = true;
        break;
      }
      if (boardMaxHeight(tmpRows) >= 15) {
        hasTallAfter = true;
      }
    }
    if (touchesProbe || !seenBoards.insert(rk).second) {
      continue;
    }
    if (hasTallAfter) {
      ++tallAfterH15Plus;
    }
    CandidateDec cd{};
    cd.rows = rows;
    cd.curPiece = static_cast<int8_t>(curPiece);
    cd.sourceGame = 2000000U + static_cast<uint32_t>(got);
    outDecs.push_back(cd);
    ++got;
  }
  std::fprintf(
      stderr,
      "[extract] Synthetic tall-slab OOD collected=%d (H>=15 afterRows decs=%d, tries=%d)\n", got,
      tallAfterH15Plus, tries);
}

bool labelAndWrite(const std::vector<CandidateDec> &cands, const das::IndexedNnbTablebase &tb,
                   const das::TinyDasNet &nn, const Config &cfg, uint64_t labelSeed, double gamma,
                   das::DiscountMode discMode, int level, int gravity, das::RngMode rngMode,
                   das::InputSpeed inputSpeed, const std::string &outPath) {
  const das::StepDiscountTable20 disc = das::StepDiscountTable20::make(gamma, discMode);
  const size_t N = cands.size();

  struct Labeled {
    das::OutOfTbTeacherDecisionRec rec{};
    std::vector<das::OutOfTbTeacherMoveRec> moves;
  };
  std::vector<Labeled> labeled(N);

  std::atomic<size_t> nextIdx{0};
  std::atomic<size_t> doneIdx{0};
  std::atomic<uint64_t> nInTb{0}, nTerm{0}, nCrn{0};
  std::atomic<uint64_t> crnTb{0}, crnTop{0}, crnCap{0};
  const auto t0 = std::chrono::steady_clock::now();

  const int nThreads = std::max(1, std::min(cfg.threads, static_cast<int>(N)));
  auto worker = [&]() {
    das::PlacementList pl;
    das::PlacementList plRoll;
    std::vector<int8_t> seqBuf(static_cast<size_t>(cfg.crnStreams)
                               * static_cast<size_t>(cfg.crnHorizon));

    while (true) {
      const size_t di = nextIdx.fetch_add(1, std::memory_order_relaxed);
      if (di >= N) {
        break;
      }
      const CandidateDec &cd = cands[di];
      const das::Board20 b = das::Board20::fromRows(cd.rows.data());
      const das::TuckSetupInfo tucks = das::computeTuckSetupInfo(b);
      das::findPlacements10Hz(b, tucks, cd.curPiece, gravity, pl);

      Labeled &slot = labeled[di];
      std::memcpy(slot.rec.rows, cd.rows.data(), sizeof(slot.rec.rows));
      slot.rec.moveOffset = 0U;
      slot.rec.moveCount = static_cast<uint16_t>(pl.count);
      slot.rec.curPiece = cd.curPiece;
      slot.rec.nextPiece = -1;
      slot.rec.dasCharge = static_cast<int8_t>(das::DAS_MAX_CHARGE);
      slot.rec.crisisTier = 1U; // Valid stationary SRDIGT02 tier (1..3)
      slot.rec.hasRolloutQ = 1U;
      slot.rec.reserved0 = 0U;
      slot.rec.lines = 0U; // Stationary SRDIGT02 requires lines == 0
      slot.rec.reserved1 = 0U;
      slot.rec.sourceGame = cd.sourceGame;

      slot.moves.resize(static_cast<size_t>(pl.count));
      bool builtSeq = false;
      das::Rng rng(labelSeed + static_cast<uint64_t>(di) * 1000003ULL + 31ULL);

      float bestQ = 0.0f;
      uint64_t lInTb = 0, lTerm = 0, lCrn = 0;
      uint64_t lCrnTb = 0, lCrnTop = 0, lCrnCap = 0;

      for (int m = 0; m < pl.count; ++m) {
        const auto &p = pl.data[m];
        auto &mr = slot.moves[static_cast<size_t>(m)];
        std::memset(&mr, 0, sizeof(mr));
        mr.linesCleared = das::applyPlacement20(b, cd.curPiece, p.rot, p.x, p.y, mr.afterRows);
        const double rew = das::REWARD_NORM_TETRIS[mr.linesCleared];
        const double dFac = disc.f[mr.linesCleared];

        const int sr =
            (mr.linesCleared == 0)
                ? std::max(0, std::min(static_cast<int>(b.topNonEmptyRow), static_cast<int>(p.y)))
                : 0;
        das::BoardKey ak{};
        double tbCont = 0.0;
        if (das::encodeBoardKey(mr.afterRows, ak, sr)
            && tb.lookupContinuation(ak, cd.curPiece, tbCont)) {
          mr.flags = das::OUT_OF_TB_MOVE_FLAG_IN_TB | das::OUT_OF_TB_MOVE_FLAG_SUPERVISED;
          mr.contBellman = static_cast<float>(std::max(0.0, tbCont));
          ++lInTb;
        } else {
          const bool topBusy =
              ((mr.afterRows[0] | mr.afterRows[1] | mr.afterRows[2]) & das::FULL_ROW_MASK) != 0U;
          const bool deadSpawn = topBusy && !das::anyPieceHasLegalMove10Hz(mr.afterRows, gravity);
          if (deadSpawn) {
            mr.flags = das::OUT_OF_TB_MOVE_FLAG_TERMINAL | das::OUT_OF_TB_MOVE_FLAG_SUPERVISED;
            mr.contBellman = 0.0f;
            ++lTerm;
          } else {
            if (!builtSeq) {
              // Ply-1 NES-stratified streams when crnStreams divides 64, else balanced 7-piece
              // stratified
              int sIdx = 0;
              if (cfg.crnStreams % das::NES_TRANSITION_DENOM == 0) {
                const int reps = cfg.crnStreams / das::NES_TRANSITION_DENOM;
                for (int n = 0; n < das::NUM_PIECES; ++n) {
                  const int cnt = das::NES_TRANSITION_NUM[cd.curPiece][n] * reps;
                  for (int c = 0; c < cnt; ++c) {
                    int8_t *row =
                        &seqBuf[static_cast<size_t>(sIdx) * static_cast<size_t>(cfg.crnHorizon)];
                    int pCur = n;
                    row[0] = static_cast<int8_t>(pCur);
                    for (int t = 1; t < cfg.crnHorizon; ++t) {
                      pCur = rng.sampleNextPiece(das::RngMode::Nes, pCur);
                      row[t] = static_cast<int8_t>(pCur);
                    }
                    ++sIdx;
                  }
                }
              } else {
                // Rounded proportional NES ply-1 counts summing exactly to cfg.crnStreams
                double cumExact = 0.0;
                int cumAssigned = 0;
                for (int n = 0; n < das::NUM_PIECES; ++n) {
                  cumExact += das::pieceTransitionProb(das::RngMode::Nes, cd.curPiece, n)
                              * static_cast<double>(cfg.crnStreams);
                  const int targetCum = (n == das::NUM_PIECES - 1)
                                            ? cfg.crnStreams
                                            : static_cast<int>(std::llround(cumExact));
                  const int cnt = std::max(0, targetCum - cumAssigned);
                  cumAssigned += cnt;
                  for (int c = 0; c < cnt; ++c) {
                    int8_t *row =
                        &seqBuf[static_cast<size_t>(sIdx) * static_cast<size_t>(cfg.crnHorizon)];
                    int pCur = n;
                    row[0] = static_cast<int8_t>(pCur);
                    for (int t = 1; t < cfg.crnHorizon; ++t) {
                      pCur = rng.sampleNextPiece(das::RngMode::Nes, pCur);
                      row[t] = static_cast<int8_t>(pCur);
                    }
                    ++sIdx;
                  }
                }
              }
              builtSeq = true;
            }
            const das::Board20 b1 = das::Board20::fromRows(mr.afterRows);
            double sumC = 0.0;
            for (int sIdx = 0; sIdx < cfg.crnStreams; ++sIdx) {
              const int8_t *seqPtr =
                  &seqBuf[static_cast<size_t>(sIdx) * static_cast<size_t>(cfg.crnHorizon)];
              uint8_t reason = 0;
              sumC += runCrnShort(b1, cd.curPiece, seqPtr, cfg.crnHorizon, gravity, gamma, discMode,
                                  disc, tb, nn, cfg.outMargin, plRoll, reason);
              if (reason == 0) {
                ++lCrnTb;
              } else if (reason == 1) {
                ++lCrnTop;
              } else {
                ++lCrnCap;
              }
            }
            mr.flags = das::OUT_OF_TB_MOVE_FLAG_SUPERVISED;
            mr.contBellman =
                static_cast<float>(std::max(0.0, sumC / static_cast<double>(cfg.crnStreams)));
            ++lCrn;
          }
        }
        mr.qBellman =
            static_cast<float>(std::max(0.0, rew + dFac * static_cast<double>(mr.contBellman)));
        mr.qRollout = mr.qBellman;
        if (m == 0 || mr.qBellman > bestQ) {
          bestQ = mr.qBellman;
        }
      }
      slot.rec.vParentBellman = bestQ;
      nInTb.fetch_add(lInTb, std::memory_order_relaxed);
      nTerm.fetch_add(lTerm, std::memory_order_relaxed);
      nCrn.fetch_add(lCrn, std::memory_order_relaxed);
      crnTb.fetch_add(lCrnTb, std::memory_order_relaxed);
      crnTop.fetch_add(lCrnTop, std::memory_order_relaxed);
      crnCap.fetch_add(lCrnCap, std::memory_order_relaxed);

      const size_t done = doneIdx.fetch_add(1, std::memory_order_relaxed) + 1;
      if (done == N || done % 2000 == 0) {
        const double el =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const uint64_t rTot = std::max<uint64_t>(1, crnTb + crnTop + crnCap);
        std::fprintf(stderr,
                     "[extract] labeled %zu/%zu dec (%.1fs) | inTB=%llu term=%llu crn=%llu "
                     "(TB=%.1f%% top=%.1f%% cap=%.1f%%)\n",
                     done, N, el, static_cast<unsigned long long>(nInTb.load()),
                     static_cast<unsigned long long>(nTerm.load()),
                     static_cast<unsigned long long>(nCrn.load()),
                     100.0 * static_cast<double>(crnTb.load()) / static_cast<double>(rTot),
                     100.0 * static_cast<double>(crnTop.load()) / static_cast<double>(rTot),
                     100.0 * static_cast<double>(crnCap.load()) / static_cast<double>(rTot));
        std::fflush(stderr);
      }
    }
  };

  std::vector<std::thread> ths;
  for (int t = 0; t < nThreads; ++t) {
    ths.emplace_back(worker);
  }
  for (auto &th : ths) {
    th.join();
  }

  das::OutOfTbTeacherDataset ds;
  std::memset(&ds.header, 0, sizeof(ds.header));
  std::memcpy(ds.header.magic, "SRDIGT02", 8);
  ds.header.version = 2U;
  ds.header.playMode = static_cast<uint32_t>(das::PlayMode::NoNextBox);
  ds.header.level = static_cast<uint32_t>(level);
  ds.header.rngMode = static_cast<uint32_t>(rngMode);
  ds.header.discountMode = static_cast<uint32_t>(discMode);
  ds.header.inputSpeed = static_cast<uint8_t>(inputSpeed);
  ds.header.gamma = gamma;
  ds.header.harvestSeed = labelSeed;
  ds.header.rolloutHorizon = static_cast<uint32_t>(cfg.crnHorizon);
  ds.header.rolloutCount = static_cast<uint32_t>(cfg.crnStreams);

  double sumCont = 0.0;
  float maxCont = 0.0f;
  for (auto &slot : labeled) {
    if (slot.moves.empty()) {
      continue;
    }
    slot.rec.moveOffset = static_cast<uint32_t>(ds.moves.size());
    ds.decisions.push_back(slot.rec);
    for (const auto &mv : slot.moves) {
      sumCont += static_cast<double>(mv.contBellman);
      if (mv.contBellman > maxCont) {
        maxCont = mv.contBellman;
      }
      ds.moves.push_back(mv);
    }
  }
  ds.header.numDecisions = static_cast<uint32_t>(ds.decisions.size());
  ds.header.totalMoves = static_cast<uint32_t>(ds.moves.size());

  const std::string tmpPath = outPath + ".tmp";
  {
    std::ofstream ofs(tmpPath, std::ios::binary | std::ios::trunc);
    if (!ofs) {
      std::fprintf(stderr, "Failed to open %s for writing\n", tmpPath.c_str());
      return false;
    }
    ofs.write(reinterpret_cast<const char *>(&ds.header), sizeof(ds.header));
    ofs.write(
        reinterpret_cast<const char *>(ds.decisions.data()),
        static_cast<std::streamsize>(ds.decisions.size() * sizeof(das::OutOfTbTeacherDecisionRec)));
    ofs.write(reinterpret_cast<const char *>(ds.moves.data()),
              static_cast<std::streamsize>(ds.moves.size() * sizeof(das::OutOfTbTeacherMoveRec)));
    if (!ofs.good()) {
      std::fprintf(stderr, "Write failed on %s\n", tmpPath.c_str());
      return false;
    }
  }
  if (std::rename(tmpPath.c_str(), outPath.c_str()) != 0) {
    std::fprintf(stderr, "Rename failed %s -> %s\n", tmpPath.c_str(), outPath.c_str());
    return false;
  }
  const double meanCont = ds.moves.empty() ? 0.0 : sumCont / static_cast<double>(ds.moves.size());
  std::fprintf(stderr, "[extract] Wrote %u dec (%u moves) -> %s | meanCont=%.4f maxCont=%.4f\n",
               ds.header.numDecisions, ds.header.totalMoves, outPath.c_str(), meanCont, maxCont);
  return true;
}

} // namespace

int main(int argc, char **argv) {
  Config cfg;
  for (int i = 1; i < argc; ++i) {
    std::string_view arg(argv[i]);
    auto getVal = [&](std::string_view pfx) -> std::string_view { return arg.substr(pfx.size()); };
    if (arg.rfind("--tb=", 0) == 0) {
      cfg.tbPath = std::string(getVal("--tb="));
    } else if (arg.rfind("--nn=", 0) == 0) {
      cfg.nnPath = std::string(getVal("--nn="));
    } else if (arg.rfind("--out-train=", 0) == 0) {
      cfg.outTrainPath = std::string(getVal("--out-train="));
    } else if (arg.rfind("--out-val=", 0) == 0) {
      cfg.outValPath = std::string(getVal("--out-val="));
    } else if (arg.rfind("--exclude-keys-from=", 0) == 0) {
      cfg.excludePaths = std::string(getVal("--exclude-keys-from="));
    } else if (arg.rfind("--train-clean=", 0) == 0) {
      cfg.trainClean = std::atoi(std::string(getVal("--train-clean=")).c_str());
    } else if (arg.rfind("--train-danger=", 0) == 0) {
      cfg.trainDanger = std::atoi(std::string(getVal("--train-danger=")).c_str());
    } else if (arg.rfind("--train-tall-ood=", 0) == 0) {
      cfg.trainTallOod = std::atoi(std::string(getVal("--train-tall-ood=")).c_str());
    } else if (arg.rfind("--val-clean=", 0) == 0) {
      cfg.valClean = std::atoi(std::string(getVal("--val-clean=")).c_str());
    } else if (arg.rfind("--val-danger=", 0) == 0) {
      cfg.valDanger = std::atoi(std::string(getVal("--val-danger=")).c_str());
    } else if (arg.rfind("--streams=", 0) == 0) {
      cfg.crnStreams = std::atoi(std::string(getVal("--streams=")).c_str());
    } else if (arg.rfind("--horizon=", 0) == 0) {
      cfg.crnHorizon = std::atoi(std::string(getVal("--horizon=")).c_str());
    } else if (arg.rfind("--threads=", 0) == 0) {
      cfg.threads = std::atoi(std::string(getVal("--threads=")).c_str());
    } else if (arg.rfind("--seed=", 0) == 0) {
      cfg.seed = std::strtoull(std::string(getVal("--seed=")).c_str(), nullptr, 10);
    } else {
      std::fprintf(stderr, "Unknown arg: %s\n", argv[i]);
      return 1;
    }
  }
  if (cfg.tbPath.empty()
      || cfg.nnPath.empty()
      || cfg.outTrainPath.empty()
      || cfg.crnStreams <= 0
      || cfg.crnHorizon <= 0
      || cfg.trainClean < 0
      || cfg.trainDanger < 0
      || cfg.trainTallOod < 0
      || cfg.valClean < 0
      || cfg.valDanger < 0) {
    std::fprintf(
        stderr,
        "Invalid/missing args. Required: --tb --nn --out-train (positive streams/horizon)\n");
    return 1;
  }

  das::IndexedNnbTablebase tb;
  double tbGamma = 0.975;
  das::DiscountMode tbDiscMode = das::DiscountMode::PerLine;
  int tbLevel = 18;
  int tbGravity = das::GRAVITY_L18;
  das::RngMode tbRng = das::RngMode::Nes;
  das::InputSpeed tbInputSpeed = das::InputSpeed::Hz10;
  {
    das::MappedNnbTablebase mtb;
    std::string err;
    if (!mtb.open(cfg.tbPath, &err, false) || !tb.buildFromMapped(mtb, &err)) {
      std::fprintf(stderr, "Failed loading TB: %s\n", err.c_str());
      return 1;
    }
    tbGamma = mtb.gamma();
    tbDiscMode = mtb.discountMode();
    tbLevel = mtb.level();
    tbGravity = mtb.gravity();
    tbRng = mtb.rngMode();
    tbInputSpeed = mtb.inputSpeed();
    mtb.close();
  }
  if (tbRng != das::RngMode::Nes || tbInputSpeed != das::InputSpeed::Hz10) {
    std::fprintf(stderr, "Unsupported TB rngMode=%u inputSpeed=%u (requires NES 10Hz)\n",
                 static_cast<unsigned>(tbRng), static_cast<unsigned>(tbInputSpeed));
    return 1;
  }
  std::fprintf(stderr, "[extract] TB metadata: level=%d gamma=%.5f discMode=%u\n", tbLevel, tbGamma,
               static_cast<unsigned>(tbDiscMode));
  das::TinyDasNet nn;
  {
    std::string err;
    if (!nn.loadForMode(cfg.nnPath, das::PlayMode::NoNextBox, &err)) {
      std::fprintf(stderr, "Failed loading NN: %s\n", err.c_str());
      return 1;
    }
    if (nn.isFiniteHorizon()
        || nn.rngMode != tbRng
        || nn.inputSpeed != tbInputSpeed
        || (nn.trainedLevel != 0U && static_cast<int>(nn.trainedLevel) != tbLevel)) {
      std::fprintf(stderr, "Walker NN metadata mismatch with TB\n");
      return 1;
    }
  }

  const auto canonicalProbes = buildCanonicalOodProbeSet();
  std::unordered_set<RowsOnlyKey, RowsOnlyKeyHash> seenBoards;
  const size_t estBoards = static_cast<size_t>(
      cfg.trainClean + cfg.trainDanger + cfg.trainTallOod + cfg.valClean + cfg.valDanger);
  seenBoards.reserve(estBoards * 2U + 16384U);
  if (!cfg.excludePaths.empty() && !loadExcludeBoardKeys(cfg.excludePaths, seenBoards)) {
    return 1;
  }
  std::fprintf(stderr, "[extract] Loaded %zu excluded 20-row boards | canonical OOD probes=%zu\n",
               seenBoards.size(), canonicalProbes.size());

  std::vector<CandidateDec> trainCands;
  if (!collectCleanAndDanger(tb, nn, cfg.trainClean, cfg.trainDanger, cfg.seed, cfg.outMargin,
                             tbGamma, tbDiscMode, tbGravity, seenBoards, canonicalProbes,
                             trainCands)) {
    return 1;
  }
  collectSyntheticTallOod(cfg.trainTallOod, cfg.seed, tbGravity, seenBoards, canonicalProbes,
                          trainCands);
  if (!labelAndWrite(trainCands, tb, nn, cfg, cfg.seed + 100ULL, tbGamma, tbDiscMode, tbLevel,
                     tbGravity, tbRng, tbInputSpeed, cfg.outTrainPath)) {
    return 1;
  }

  if (!cfg.outValPath.empty() && (cfg.valClean > 0 || cfg.valDanger > 0)) {
    std::vector<CandidateDec> valCands;
    if (!collectCleanAndDanger(tb, nn, cfg.valClean, cfg.valDanger, cfg.seed + 300000000ULL,
                               cfg.outMargin, tbGamma, tbDiscMode, tbGravity, seenBoards,
                               canonicalProbes, valCands)) {
      return 1;
    }
    if (!labelAndWrite(valCands, tb, nn, cfg, cfg.seed + 200ULL, tbGamma, tbDiscMode, tbLevel,
                       tbGravity, tbRng, tbInputSpeed, cfg.outValPath)) {
      return 1;
    }
  }
  return 0;
}
