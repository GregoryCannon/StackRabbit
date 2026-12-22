// Batched Round-2 exact 2-ply spatial teacher harvester for NNB Level 18.
// Driven by eval_server.py over the exact same binary stdin/stdout RPC protocol as
// nnb_batched_bench.cpp.
//
// Modes:
//   1. Live on-policy harvest (default): plays waves under (tb + external spatial net) with mild
//      in-TB exploration (--in-tb-eps) and 100% greedy out-of-TB play, collects strictly
//      board-disjoint (rows-only) crisis decisions, and labels every move via exact 2-ply
//      expectimax with cross-decision MPS board deduplication.
//   2. Relabel diagnostic mode (--relabel-in=PATH): relabels the first --target-decisions of an
//      existing SRDIGT02 (e.g., val_crn1k) to measure exact ply2OutMargin bias vs CRN truth.
//
// Writes valid stationary SRDIGT02 (lines=0, hasRolloutQ=0, crisisTier in 1..3), ignores SIGPIPE,
// checkpoints atomically every --checkpoint-every decisions, and saves on SIGINT/SIGTERM.

#include "experimental/das_tablebase/core_20row.hpp"
#include "experimental/das_tablebase/nnb_search_20row.hpp"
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
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifndef _WIN32
#include <signal.h>
#endif

namespace {

std::atomic<bool> gStopRequested{false};

#ifndef _WIN32
extern "C" void r2HarvestStopHandler(int /*signum*/) {
  gStopRequested.store(true, std::memory_order_relaxed);
}
#endif

struct Config {
  std::string tbPath;
  std::string outPath;
  std::string excludePaths;  // Comma-separated SRDIGT02 files whose 20-row boards are excluded
  std::string relabelInPath; // Optional: relabel existing SRDIGT02 decisions instead of live play
  int relabelOffset = 0;     // Starting decision index for --relabel-in
  int targetDecisions = 30000;
  int waveSize = 256;
  int labelBatchSize = 32;
  int maxCapturesPerGame = 5;
  int checkpointEvery = 5000;
  double maxT1Frac = 0.45; // Cap Tier-1 share so T2/T3 deep digs stay richly represented
  double inTbEps = 0.06;
  double playOutMargin = 0.05;
  double ply2OutMargin = 0.05;
  uint64_t seed = 88000000ULL;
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
    if (rowsFlat.capacity() < reserveCap * das::BOARD_ROWS) {
      rowsFlat.reserve(reserveCap * das::BOARD_ROWS);
      pieces.reserve(reserveCap);
      dedup.reserve(reserveCap);
    }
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
  if (gStopRequested.load(std::memory_order_relaxed)) {
    return false;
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

int boardMaxHeight(const uint16_t rows[das::BOARD_ROWS]) noexcept {
  for (int r = 0; r < das::BOARD_ROWS; ++r) {
    if ((rows[r] & das::FULL_ROW_MASK) != 0U) {
      return das::BOARD_ROWS - r;
    }
  }
  return 0;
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

bool writeSrDigT02Atomic(const std::string &path, das::OutOfTbTeacherDataset &ds) {
  ds.header.numDecisions = static_cast<uint32_t>(ds.decisions.size());
  ds.header.totalMoves = static_cast<uint32_t>(ds.moves.size());
  const std::string tmpPath = path + ".tmp";
  {
    std::ofstream ofs(tmpPath, std::ios::binary | std::ios::trunc);
    if (!ofs) {
      return false;
    }
    ofs.write(reinterpret_cast<const char *>(&ds.header), sizeof(ds.header));
    if (!ds.decisions.empty()) {
      ofs.write(reinterpret_cast<const char *>(ds.decisions.data()),
                static_cast<std::streamsize>(ds.decisions.size()
                                             * sizeof(das::OutOfTbTeacherDecisionRec)));
    }
    if (!ds.moves.empty()) {
      ofs.write(reinterpret_cast<const char *>(ds.moves.data()),
                static_cast<std::streamsize>(ds.moves.size() * sizeof(das::OutOfTbTeacherMoveRec)));
    }
    if (!ofs.good()) {
      return false;
    }
  }
  return std::rename(tmpPath.c_str(), path.c_str()) == 0;
}

struct CandMove {
  uint16_t afterRows[das::BOARD_ROWS];
  uint8_t lc = 0;
  bool hitTb = false;
  bool deadSpawn = false;
  double tbCont = 0.0;
  int extIdx = -1;
};

struct PlaySlot {
  uint32_t gameId = 0;
  das::Rng rng{1};
  das::Board20 board = das::Board20::empty();
  int curPiece = 0;
  int lines = 0;
  int pieces = 0;
  int capturesThisGame = 0;
  std::vector<CandMove> cands;
  bool anyInTb = false;

  void reset(uint32_t id, uint64_t baseSeed) {
    gameId = id;
    rng = das::Rng(baseSeed + static_cast<uint64_t>(id) * 1009ULL);
    board = das::Board20::empty();
    curPiece = rng.sampleOpeningPiece(das::RngMode::Nes);
    lines = 0;
    pieces = 0;
    capturesThisGame = 0;
    cands.clear();
    anyInTb = false;
  }
};

struct PendingDec {
  std::array<uint16_t, das::BOARD_ROWS> rows;
  int8_t curPiece = 0;
  uint32_t sourceGame = 0;
  uint8_t numHoles = 0;
  uint8_t maxH = 0;
  std::vector<CandMove> ply1;
  // Optional reference contBellman (used only in --relabel-in diagnostic mode)
  std::vector<float> refCont;
};

struct Ply2Move {
  uint8_t lc = 0;
  bool hitTb = false;
  bool deadSpawn = false;
  double tbCont = 0.0;
  int extIdx = -1;
};

struct Ply1Branch {
  int cand1Idx = 0;
  bool noLegal[das::NUM_PIECES] = {};
  uint32_t pieceOffset[das::NUM_PIECES + 1] = {};
};

struct PendingExpand {
  std::vector<Ply1Branch> branches;
  std::vector<Ply2Move> ply2Moves;
};

bool labelPendingBatch2Ply(const std::vector<PendingDec> &batch, const das::IndexedNnbTablebase &tb,
                           int gravity, const das::StepDiscountTable20 &disc, double ply2OutMargin,
                           uint64_t maxT1Count, int targetDecisions, BatchRequest &req2,
                           das::OutOfTbTeacherDataset &outDs, uint64_t &uniquePly2OutBoards,
                           uint64_t &ply2TbHits, uint64_t &ply2TotalMoves, uint64_t tierCounts[4],
                           uint64_t &droppedT1Cap, double &sumContOut, float &maxContOut,
                           uint64_t &cntContOut, double &sumRefDiff, double &sumRefAbsDiff,
                           uint64_t &cntRef) {
  req2.clear(batch.size() * 3500U);

  std::vector<PendingExpand> expanded(batch.size());
  das::PlacementList plNext;
  uint16_t afterNextRows[das::BOARD_ROWS];

  for (size_t bi = 0; bi < batch.size(); ++bi) {
    const PendingDec &pd = batch[bi];
    PendingExpand &ex = expanded[bi];
    ex.branches.reserve(pd.ply1.size());
    ex.ply2Moves.reserve(pd.ply1.size() * 140U);

    for (size_t ci = 0; ci < pd.ply1.size(); ++ci) {
      const CandMove &c1 = pd.ply1[ci];
      if (c1.hitTb || c1.deadSpawn) {
        continue;
      }
      const das::Board20 b1 = das::Board20::fromRows(c1.afterRows);
      const das::TuckSetupInfo tucks1 = das::computeTuckSetupInfo(b1);

      Ply1Branch br{};
      br.cand1Idx = static_cast<int>(ci);
      for (int n = 0; n < das::NUM_PIECES; ++n) {
        br.pieceOffset[n] = static_cast<uint32_t>(ex.ply2Moves.size());
        das::findPlacements10Hz(b1, tucks1, n, gravity, plNext);
        if (plNext.count == 0) {
          br.noLegal[n] = true;
          continue;
        }
        br.noLegal[n] = false;
        for (int j = 0; j < plNext.count; ++j) {
          const auto &pNext = plNext.data[j];
          Ply2Move pm{};
          pm.lc = das::applyPlacement20(b1, n, pNext.rot, pNext.x, pNext.y, afterNextRows);
          const int sr2 = (pm.lc == 0) ? std::max(0, std::min(static_cast<int>(b1.topNonEmptyRow),
                                                              static_cast<int>(pNext.y)))
                                       : 0;
          das::BoardKey key2{};
          const bool skipKey =
              (pm.lc == 0 && b1.numHoles > das::KEY_MAX_HOLES && pNext.tuckInput == '.');
          const bool fits2 = (!skipKey) ? das::encodeBoardKey(afterNextRows, key2, sr2) : false;
          pm.hitTb = fits2 && tb.lookupContinuation(key2, n, pm.tbCont);
          ++ply2TotalMoves;
          if (pm.hitTb) {
            ++ply2TbHits;
          } else {
            const bool topBusy =
                ((afterNextRows[0] | afterNextRows[1] | afterNextRows[2]) & das::FULL_ROW_MASK)
                != 0U;
            pm.deadSpawn = topBusy && !das::anyPieceHasLegalMove10Hz(afterNextRows, gravity);
            if (!pm.deadSpawn) {
              pm.extIdx = req2.add(afterNextRows, static_cast<uint8_t>(n));
            }
          }
          ex.ply2Moves.push_back(pm);
        }
      }
      br.pieceOffset[das::NUM_PIECES] = static_cast<uint32_t>(ex.ply2Moves.size());
      ex.branches.push_back(br);
    }
  }

  uniquePly2OutBoards += req2.pieces.size();
  std::vector<float> extVals2;
  if (!queryExternalBatch(req2, extVals2)) {
    return false;
  }

  const double m2 = std::max(0.0, ply2OutMargin);
  std::vector<das::OutOfTbTeacherMoveRec> decMoves;
  for (size_t bi = 0; bi < batch.size(); ++bi) {
    if (static_cast<int>(outDs.decisions.size()) >= targetDecisions) {
      break;
    }
    const PendingDec &pd = batch[bi];
    const PendingExpand &ex = expanded[bi];

    std::vector<int> brOfCand(pd.ply1.size(), -1);
    for (size_t bIdx = 0; bIdx < ex.branches.size(); ++bIdx) {
      brOfCand[static_cast<size_t>(ex.branches[bIdx].cand1Idx)] = static_cast<int>(bIdx);
    }

    decMoves.clear();
    decMoves.reserve(pd.ply1.size());
    bool anyBranchHitTb2 = false;
    float bestQ = 0.0f;

    for (size_t ci = 0; ci < pd.ply1.size(); ++ci) {
      const CandMove &c1 = pd.ply1[ci];
      das::OutOfTbTeacherMoveRec mr{};
      std::memset(&mr, 0, sizeof(mr));
      std::memcpy(mr.afterRows, c1.afterRows, sizeof(mr.afterRows));
      mr.linesCleared = c1.lc;
      const double rew1 = das::REWARD_NORM_TETRIS[c1.lc];
      const double dFac1 = disc.f[c1.lc];

      if (c1.hitTb) {
        mr.flags = das::OUT_OF_TB_MOVE_FLAG_IN_TB | das::OUT_OF_TB_MOVE_FLAG_SUPERVISED;
        mr.contBellman = static_cast<float>(std::max(0.0, c1.tbCont));
        anyBranchHitTb2 = true;
      } else if (c1.deadSpawn) {
        mr.flags = das::OUT_OF_TB_MOVE_FLAG_TERMINAL | das::OUT_OF_TB_MOVE_FLAG_SUPERVISED;
        mr.contBellman = 0.0f;
      } else {
        const Ply1Branch &br = ex.branches[static_cast<size_t>(brOfCand[ci])];
        double expCont = 0.0;
        for (int n = 0; n < das::NUM_PIECES; ++n) {
          const double wn = das::pieceTransitionProb(das::RngMode::Nes, pd.curPiece, n);
          if (br.noLegal[n]) {
            continue;
          }
          double bestQ2 = 0.0;
          bool bestIsTb = false;
          const uint32_t s = br.pieceOffset[n];
          const uint32_t e = br.pieceOffset[n + 1];
          for (uint32_t j = s; j < e; ++j) {
            const Ply2Move &pm = ex.ply2Moves[j];
            const double rew2 = das::REWARD_NORM_TETRIS[pm.lc];
            const double dFac2 = disc.f[pm.lc];
            double vLeaf = 0.0;
            if (pm.hitTb) {
              vLeaf = std::max(0.0, pm.tbCont);
            } else if (!pm.deadSpawn) {
              const double raw = static_cast<double>(extVals2[static_cast<size_t>(pm.extIdx)]);
              const double fv = std::isfinite(raw) ? raw : 0.0;
              vLeaf = std::max(0.0, fv - m2);
            }
            const double q2 = rew2 + dFac2 * vLeaf;
            if (j == s
                || q2 > bestQ2 + das::detail::HYBRID_TIE_EPS
                || (std::abs(q2 - bestQ2) <= das::detail::HYBRID_TIE_EPS
                    && pm.hitTb
                    && !bestIsTb)) {
              bestQ2 = q2;
              bestIsTb = pm.hitTb;
            }
          }
          if (bestIsTb) {
            anyBranchHitTb2 = true;
          }
          expCont += wn * bestQ2;
        }
        mr.flags = das::OUT_OF_TB_MOVE_FLAG_SUPERVISED;
        mr.contBellman = static_cast<float>(std::max(0.0, expCont));
      }

      mr.qBellman =
          static_cast<float>(std::max(0.0, rew1 + dFac1 * static_cast<double>(mr.contBellman)));
      mr.qRollout = mr.qBellman;
      if (ci == 0 || mr.qBellman > bestQ) {
        bestQ = mr.qBellman;
      }
      decMoves.push_back(mr);
    }

    uint8_t tier = 1U;
    if (!anyBranchHitTb2) {
      tier = (pd.numHoles <= 2U && pd.maxH <= 11U) ? 2U : 3U;
    }
    if (tier == 1U && maxT1Count > 0U && tierCounts[1] >= maxT1Count) {
      ++droppedT1Cap;
      continue;
    }

    das::OutOfTbTeacherDecisionRec dRec{};
    std::memset(&dRec, 0, sizeof(dRec));
    std::memcpy(dRec.rows, pd.rows.data(), sizeof(dRec.rows));
    dRec.moveOffset = static_cast<uint32_t>(outDs.moves.size());
    dRec.moveCount = static_cast<uint16_t>(decMoves.size());
    dRec.curPiece = pd.curPiece;
    dRec.nextPiece = -1;
    dRec.dasCharge = static_cast<int8_t>(das::DAS_MAX_CHARGE);
    dRec.crisisTier = tier;
    dRec.hasRolloutQ = 0U; // Exact Bellman 2-ply (rolloutCount == 0)
    dRec.reserved0 = 0U;
    dRec.lines = 0U; // Stationary SRDIGT02 invariant
    dRec.reserved1 = 0U;
    dRec.sourceGame = pd.sourceGame;
    dRec.vParentBellman = bestQ;

    for (size_t ci = 0; ci < decMoves.size(); ++ci) {
      const float cv = decMoves[ci].contBellman;
      sumContOut += static_cast<double>(cv);
      if (cv > maxContOut) {
        maxContOut = cv;
      }
      ++cntContOut;
      if (ci < pd.refCont.size()) {
        const double d = static_cast<double>(cv) - static_cast<double>(pd.refCont[ci]);
        sumRefDiff += d;
        sumRefAbsDiff += std::abs(d);
        ++cntRef;
      }
      outDs.moves.push_back(decMoves[ci]);
    }
    ++tierCounts[tier];
    outDs.decisions.push_back(dRec);
  }
  return true;
}

} // namespace

int main(int argc, char **argv) {
#ifndef _WIN32
  signal(SIGPIPE, SIG_IGN);
  signal(SIGINT, r2HarvestStopHandler);
  signal(SIGTERM, r2HarvestStopHandler);
#endif

  Config cfg;
  for (int i = 1; i < argc; ++i) {
    std::string_view arg(argv[i]);
    auto getVal = [&](std::string_view pfx) -> std::string_view { return arg.substr(pfx.size()); };
    if (arg.rfind("--tb=", 0) == 0) {
      cfg.tbPath = std::string(getVal("--tb="));
    } else if (arg.rfind("--out=", 0) == 0) {
      cfg.outPath = std::string(getVal("--out="));
    } else if (arg.rfind("--exclude-keys-from=", 0) == 0) {
      cfg.excludePaths = std::string(getVal("--exclude-keys-from="));
    } else if (arg.rfind("--relabel-in=", 0) == 0) {
      cfg.relabelInPath = std::string(getVal("--relabel-in="));
    } else if (arg.rfind("--relabel-offset=", 0) == 0) {
      cfg.relabelOffset = std::atoi(std::string(getVal("--relabel-offset=")).c_str());
    } else if (arg.rfind("--target-decisions=", 0) == 0) {
      cfg.targetDecisions = std::atoi(std::string(getVal("--target-decisions=")).c_str());
    } else if (arg.rfind("--wave=", 0) == 0) {
      cfg.waveSize = std::atoi(std::string(getVal("--wave=")).c_str());
    } else if (arg.rfind("--label-batch=", 0) == 0) {
      cfg.labelBatchSize = std::atoi(std::string(getVal("--label-batch=")).c_str());
    } else if (arg.rfind("--max-captures-per-game=", 0) == 0) {
      cfg.maxCapturesPerGame = std::atoi(std::string(getVal("--max-captures-per-game=")).c_str());
    } else if (arg.rfind("--checkpoint-every=", 0) == 0) {
      cfg.checkpointEvery = std::atoi(std::string(getVal("--checkpoint-every=")).c_str());
    } else if (arg.rfind("--max-t1-frac=", 0) == 0) {
      cfg.maxT1Frac = std::atof(std::string(getVal("--max-t1-frac=")).c_str());
    } else if (arg.rfind("--in-tb-eps=", 0) == 0) {
      cfg.inTbEps = std::atof(std::string(getVal("--in-tb-eps=")).c_str());
    } else if (arg.rfind("--play-out-margin=", 0) == 0) {
      cfg.playOutMargin = std::atof(std::string(getVal("--play-out-margin=")).c_str());
    } else if (arg.rfind("--ply2-out-margin=", 0) == 0) {
      cfg.ply2OutMargin = std::atof(std::string(getVal("--ply2-out-margin=")).c_str());
    } else if (arg.rfind("--seed=", 0) == 0) {
      cfg.seed = std::strtoull(std::string(getVal("--seed=")).c_str(), nullptr, 10);
    } else {
      std::fprintf(stderr, "Unknown arg: %s\n", argv[i]);
      sendShutdown();
      return 1;
    }
  }
  if (cfg.tbPath.empty()
      || (cfg.outPath.empty() && cfg.relabelInPath.empty())
      || cfg.targetDecisions <= 0
      || cfg.labelBatchSize <= 0) {
    std::fprintf(stderr, "Required: --tb --out (or --relabel-in)\n");
    sendShutdown();
    return 1;
  }
  if (!cfg.relabelInPath.empty() && !cfg.excludePaths.empty()) {
    std::fprintf(stderr, "Error: --relabel-in and --exclude-keys-from are mutually exclusive\n");
    sendShutdown();
    return 1;
  }

  das::IndexedNnbTablebase tb;
  double tbGamma = 0.975;
  das::DiscountMode tbDiscMode = das::DiscountMode::PerLine;
  int tbLevel = 18;
  int gravity = das::GRAVITY_L18;
  das::RngMode tbRng = das::RngMode::Nes;
  das::InputSpeed tbInputSpeed = das::InputSpeed::Hz10;
  {
    das::MappedNnbTablebase mtb;
    std::string err;
    if (!mtb.open(cfg.tbPath, &err, false) || !tb.buildFromMapped(mtb, &err)) {
      std::fprintf(stderr, "Failed loading TB: %s\n", err.c_str());
      sendShutdown();
      return 1;
    }
    tbGamma = mtb.gamma();
    tbDiscMode = mtb.discountMode();
    tbLevel = mtb.level();
    gravity = mtb.gravity();
    tbRng = mtb.rngMode();
    tbInputSpeed = mtb.inputSpeed();
    mtb.close();
  }
  if (tbRng != das::RngMode::Nes || tbInputSpeed != das::InputSpeed::Hz10) {
    std::fprintf(stderr, "Unsupported TB rngMode=%u inputSpeed=%u (requires NES 10Hz)\n",
                 static_cast<unsigned>(tbRng), static_cast<unsigned>(tbInputSpeed));
    sendShutdown();
    return 1;
  }

  const das::StepDiscountTable20 disc = das::StepDiscountTable20::make(tbGamma, tbDiscMode);

  das::OutOfTbTeacherDataset outDs;
  std::memset(&outDs.header, 0, sizeof(outDs.header));
  std::memcpy(outDs.header.magic, "SRDIGT02", 8);
  outDs.header.version = 2U;
  outDs.header.playMode = static_cast<uint32_t>(das::PlayMode::NoNextBox);
  outDs.header.level = static_cast<uint32_t>(tbLevel);
  outDs.header.rngMode = static_cast<uint32_t>(tbRng);
  outDs.header.discountMode = static_cast<uint32_t>(tbDiscMode);
  outDs.header.inputSpeed = static_cast<uint8_t>(tbInputSpeed);
  outDs.header.gamma = tbGamma;
  outDs.header.harvestSeed = cfg.seed;
  outDs.header.rolloutHorizon = 0U;
  outDs.header.rolloutCount = 0U;
  std::fprintf(stderr, "[r2_2ply_harvester] TB metadata: level=%d gamma=%.5f discMode=%u\n",
               tbLevel, tbGamma, static_cast<unsigned>(tbDiscMode));
  outDs.decisions.reserve(static_cast<size_t>(cfg.targetDecisions));
  outDs.moves.reserve(static_cast<size_t>(cfg.targetDecisions) * 24U);

  BatchRequest req2;
  uint64_t uniquePly2OutBoards = 0;
  uint64_t ply2TbHits = 0;
  uint64_t ply2TotalMoves = 0;
  uint64_t tierCounts[4] = {};
  uint64_t droppedT1Cap = 0;
  double sumCont = 0.0;
  float maxCont = 0.0f;
  uint64_t cntCont = 0;
  double sumRefDiff = 0.0;
  double sumRefAbsDiff = 0.0;
  uint64_t cntRef = 0;
  const auto tStart = std::chrono::steady_clock::now();

  if (!cfg.relabelInPath.empty()) {
    // Diagnostic relabel mode: relabel decisions from an existing SRDIGT02 (e.g. val_crn1k)
    das::OutOfTbTeacherDataset src;
    std::ifstream ifs(cfg.relabelInPath, std::ios::binary);
    if (!ifs) {
      std::fprintf(stderr, "Cannot open --relabel-in: %s\n", cfg.relabelInPath.c_str());
      sendShutdown();
      return 1;
    }
    ifs.read(reinterpret_cast<char *>(&src.header), sizeof(src.header));
    if (!ifs || std::memcmp(src.header.magic, "SRDIGT02", 8) != 0 || src.header.version != 2U) {
      std::fprintf(stderr, "Invalid SRDIGT02 --relabel-in: %s\n", cfg.relabelInPath.c_str());
      sendShutdown();
      return 1;
    }
    src.decisions.resize(src.header.numDecisions);
    src.moves.resize(src.header.totalMoves);
    ifs.read(reinterpret_cast<char *>(src.decisions.data()),
             static_cast<std::streamsize>(src.decisions.size()
                                          * sizeof(das::OutOfTbTeacherDecisionRec)));
    ifs.read(reinterpret_cast<char *>(src.moves.data()),
             static_cast<std::streamsize>(src.moves.size() * sizeof(das::OutOfTbTeacherMoveRec)));
    if (!ifs) {
      std::fprintf(stderr, "Short read on --relabel-in: %s\n", cfg.relabelInPath.c_str());
      sendShutdown();
      return 1;
    }
    const int startIdx =
        std::max(0, std::min<int>(cfg.relabelOffset, static_cast<int>(src.decisions.size())));
    const int nRel =
        std::min<int>(cfg.targetDecisions, static_cast<int>(src.decisions.size()) - startIdx);
    if (nRel <= 0) {
      std::fprintf(stderr, "No decisions available at --relabel-offset=%d (src=%zu)\n",
                   cfg.relabelOffset, src.decisions.size());
      sendShutdown();
      return 1;
    }
    std::vector<PendingDec> pending;
    pending.reserve(static_cast<size_t>(cfg.labelBatchSize));
    bool relabelFailed = false;
    for (int i = 0; i < nRel && !gStopRequested.load(); ++i) {
      const auto &d = src.decisions[static_cast<size_t>(startIdx + i)];
      PendingDec pd{};
      for (int r = 0; r < das::BOARD_ROWS; ++r) {
        pd.rows[static_cast<size_t>(r)] = static_cast<uint16_t>(d.rows[r] & das::FULL_ROW_MASK);
      }
      pd.curPiece = d.curPiece;
      pd.sourceGame = d.sourceGame;
      const das::Board20 b = das::Board20::fromRows(pd.rows.data());
      pd.numHoles = static_cast<uint8_t>(std::min<int>(255, b.numHoles));
      pd.maxH = static_cast<uint8_t>(boardMaxHeight(pd.rows.data()));
      pd.ply1.resize(d.moveCount);
      pd.refCont.resize(d.moveCount);
      for (uint16_t m = 0; m < d.moveCount; ++m) {
        const auto &sm = src.moves[static_cast<size_t>(d.moveOffset + m)];
        CandMove &cm = pd.ply1[m];
        std::memcpy(cm.afterRows, sm.afterRows, sizeof(cm.afterRows));
        cm.lc = sm.linesCleared;
        das::BoardKey ak{};
        cm.hitTb = das::encodeBoardKey(cm.afterRows, ak, 0)
                   && tb.lookupContinuation(ak, pd.curPiece, cm.tbCont);
        const bool topBusy =
            ((cm.afterRows[0] | cm.afterRows[1] | cm.afterRows[2]) & das::FULL_ROW_MASK) != 0U;
        cm.deadSpawn =
            !cm.hitTb && topBusy && !das::anyPieceHasLegalMove10Hz(cm.afterRows, gravity);
        pd.refCont[m] = sm.contBellman;
      }
      pending.push_back(std::move(pd));
      if (static_cast<int>(pending.size()) >= cfg.labelBatchSize || i + 1 == nRel) {
        if (!labelPendingBatch2Ply(pending, tb, gravity, disc, cfg.ply2OutMargin, 0U, nRel, req2,
                                   outDs, uniquePly2OutBoards, ply2TbHits, ply2TotalMoves,
                                   tierCounts, droppedT1Cap, sumCont, maxCont, cntCont, sumRefDiff,
                                   sumRefAbsDiff, cntRef)) {
          relabelFailed = true;
          break;
        }
        pending.clear();
      }
    }
    const double el =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count();
    std::fprintf(stderr,
                 "[r2_relabel] n=%zu/%d margin=%.3f (%.1fs, %.2f dec/s) | uniqPly2/dec=%.0f | "
                 "ply2TB=%.1f%% | meanCont=%.4f maxCont=%.4f | bias_vs_ref=%+.4f mae_vs_ref=%.4f | "
                 "T1=%llu T2=%llu T3=%llu\n",
                 outDs.decisions.size(), nRel, cfg.ply2OutMargin, el,
                 static_cast<double>(outDs.decisions.size()) / std::max(el, 1e-6),
                 static_cast<double>(uniquePly2OutBoards)
                     / std::max(1.0, static_cast<double>(outDs.decisions.size())),
                 100.0
                     * static_cast<double>(ply2TbHits)
                     / std::max(1.0, static_cast<double>(ply2TotalMoves)),
                 cntCont > 0 ? sumCont / static_cast<double>(cntCont) : 0.0, maxCont,
                 cntRef > 0 ? sumRefDiff / static_cast<double>(cntRef) : 0.0,
                 cntRef > 0 ? sumRefAbsDiff / static_cast<double>(cntRef) : 0.0,
                 static_cast<unsigned long long>(tierCounts[1]),
                 static_cast<unsigned long long>(tierCounts[2]),
                 static_cast<unsigned long long>(tierCounts[3]));
    bool writeOk = true;
    if (!cfg.outPath.empty() && !outDs.decisions.empty()) {
      writeOk = writeSrDigT02Atomic(cfg.outPath, outDs);
      if (!writeOk) {
        std::fprintf(stderr, "Failed writing %s\n", cfg.outPath.c_str());
      }
    }
    sendShutdown();
    if (gStopRequested.load()) {
      return 130;
    }
    if (!writeOk || relabelFailed || static_cast<int>(outDs.decisions.size()) < nRel) {
      std::fprintf(stderr, "Relabel incomplete/failed (got %zu/%d, rpcFailed=%d)\n",
                   outDs.decisions.size(), nRel, relabelFailed ? 1 : 0);
      return 1;
    }
    return 0;
  }

  std::unordered_set<RowsOnlyKey, RowsOnlyKeyHash> seenBoards;
  seenBoards.reserve(static_cast<size_t>(cfg.targetDecisions) * 2U + 65536U);
  if (!cfg.excludePaths.empty() && !loadExcludeBoardKeys(cfg.excludePaths, seenBoards)) {
    sendShutdown();
    return 1;
  }
  const uint64_t maxT1Count = (cfg.maxT1Frac > 0.0 && cfg.maxT1Frac < 1.0)
                                  ? static_cast<uint64_t>(std::ceil(
                                        cfg.maxT1Frac * static_cast<double>(cfg.targetDecisions)))
                                  : 0ULL;

  std::fprintf(stderr,
               "[r2_2ply_harvester] target=%d (maxT1=%llu) | excludedBoards=%zu | inTbEps=%.3f | "
               "ply2OutMargin=%.3f | wave=%d labelBatch=%d\n",
               cfg.targetDecisions, static_cast<unsigned long long>(maxT1Count), seenBoards.size(),
               cfg.inTbEps, cfg.ply2OutMargin, cfg.waveSize, cfg.labelBatchSize);
  std::fflush(stderr);

  const double clampedPlayMargin = std::max(0.0, cfg.playOutMargin);
  uint32_t nextGameId = 1U;
  std::vector<PlaySlot> wave(static_cast<size_t>(cfg.waveSize));
  for (auto &slot : wave) {
    slot.reset(nextGameId++, cfg.seed);
  }

  BatchRequest reqPlay;
  std::vector<PendingDec> pending;
  pending.reserve(static_cast<size_t>(cfg.labelBatchSize) + 32U);
  das::PlacementList pl;
  int nextCheckpoint = cfg.checkpointEvery;
  bool rpcFailed = false;

  while (!gStopRequested.load(std::memory_order_relaxed)
         && static_cast<int>(outDs.decisions.size()) < cfg.targetDecisions) {
    reqPlay.clear(wave.size() * 24U);

    for (auto &g : wave) {
      if (g.lines >= 130 || g.pieces >= 500) {
        g.reset(nextGameId++, cfg.seed);
      }
      g.cands.clear();
      g.anyInTb = false;
      const das::TuckSetupInfo tucks = das::computeTuckSetupInfo(g.board);
      das::findPlacements10Hz(g.board, tucks, g.curPiece, gravity, pl);
      if (pl.count == 0) {
        g.reset(nextGameId++, cfg.seed);
        const das::TuckSetupInfo tucks0 = das::computeTuckSetupInfo(g.board);
        das::findPlacements10Hz(g.board, tucks0, g.curPiece, gravity, pl);
      }
      g.cands.resize(static_cast<size_t>(pl.count));
      for (int i = 0; i < pl.count; ++i) {
        const auto &p = pl.data[i];
        CandMove &cm = g.cands[static_cast<size_t>(i)];
        cm.lc = das::applyPlacement20(g.board, g.curPiece, p.rot, p.x, p.y, cm.afterRows);
        const int sr = (cm.lc == 0) ? std::max(0, std::min(static_cast<int>(g.board.topNonEmptyRow),
                                                           static_cast<int>(p.y)))
                                    : 0;
        das::BoardKey ak{};
        const bool fits = das::encodeBoardKey(cm.afterRows, ak, sr);
        cm.hitTb = fits && tb.lookupContinuation(ak, g.curPiece, cm.tbCont);
        if (cm.hitTb) {
          g.anyInTb = true;
        } else {
          const bool topBusy =
              ((cm.afterRows[0] | cm.afterRows[1] | cm.afterRows[2]) & das::FULL_ROW_MASK) != 0U;
          cm.deadSpawn = topBusy && !das::anyPieceHasLegalMove10Hz(cm.afterRows, gravity);
          if (!cm.deadSpawn) {
            cm.extIdx = reqPlay.add(cm.afterRows, static_cast<uint8_t>(g.curPiece));
          }
        }
      }

      // Capture strictly board-disjoint (rows-only) allOut crisis decision
      if (!g.anyInTb
          && g.capturesThisGame < cfg.maxCapturesPerGame
          && static_cast<int>(pending.size()) < cfg.labelBatchSize) {
        RowsOnlyKey rk{};
        for (int r = 0; r < das::BOARD_ROWS; ++r) {
          rk.rows[static_cast<size_t>(r)] =
              static_cast<uint16_t>(g.board.rows()[r] & das::FULL_ROW_MASK);
        }
        if (seenBoards.insert(rk).second) {
          PendingDec pd{};
          pd.rows = rk.rows;
          pd.curPiece = static_cast<int8_t>(g.curPiece);
          pd.sourceGame = g.gameId;
          pd.numHoles = static_cast<uint8_t>(std::min<int>(255, g.board.numHoles));
          pd.maxH = static_cast<uint8_t>(boardMaxHeight(rk.rows.data()));
          pd.ply1 = g.cands;
          pending.push_back(std::move(pd));
          ++g.capturesThisGame;
        }
      }
    }

    std::vector<float> playVals;
    if (!queryExternalBatch(reqPlay, playVals)) {
      if (!gStopRequested.load()) {
        std::fprintf(stderr, "RPC failure during play step\n");
      }
      rpcFailed = true;
      break;
    }

    for (auto &g : wave) {
      if (g.cands.empty()) {
        continue;
      }
      int pickIdx = 0;
      if (g.anyInTb
          && cfg.inTbEps > 0.0
          && (g.rng.nextU64() % 10000ULL) < static_cast<uint64_t>(cfg.inTbEps * 10000.0)) {
        pickIdx = static_cast<int>(g.rng.nextU64() % static_cast<uint64_t>(g.cands.size()));
      } else {
        double bestQ = -std::numeric_limits<double>::infinity();
        bool bestInTb = false;
        for (size_t i = 0; i < g.cands.size(); ++i) {
          const CandMove &cm = g.cands[i];
          const double rew = das::REWARD_NORM_TETRIS[cm.lc];
          const double dFac = disc.f[cm.lc];
          double q = rew;
          if (cm.hitTb) {
            q = rew + dFac * cm.tbCont;
          } else if (cm.deadSpawn) {
            // Never prefer instant spawn-death over an alive move with negative raw NN output
            q = g.anyInTb ? rew : (rew + dFac * das::detail::SPAWN_DEATH_RAW_PENALTY);
          } else {
            const double raw = static_cast<double>(playVals[static_cast<size_t>(cm.extIdx)]);
            const double fv = std::isfinite(raw) ? raw : 0.0;
            q = g.anyInTb ? (rew + dFac * std::max(0.0, std::max(0.0, fv) - clampedPlayMargin))
                          : (rew + dFac * fv);
          }
          if (i == 0
              || q > bestQ + das::detail::HYBRID_TIE_EPS
              || (std::abs(q - bestQ) <= das::detail::HYBRID_TIE_EPS && cm.hitTb && !bestInTb)) {
            bestQ = q;
            bestInTb = cm.hitTb;
            pickIdx = static_cast<int>(i);
          }
        }
      }
      const CandMove &win = g.cands[static_cast<size_t>(pickIdx)];
      g.board = das::Board20::fromRows(win.afterRows);
      g.lines += win.lc;
      ++g.pieces;
      g.curPiece = g.rng.sampleNextPiece(das::RngMode::Nes, g.curPiece);
    }

    const int rem = cfg.targetDecisions - static_cast<int>(outDs.decisions.size());
    if (static_cast<int>(pending.size()) >= std::min(cfg.labelBatchSize, rem)) {
      if (!labelPendingBatch2Ply(pending, tb, gravity, disc, cfg.ply2OutMargin, maxT1Count,
                                 cfg.targetDecisions, req2, outDs, uniquePly2OutBoards, ply2TbHits,
                                 ply2TotalMoves, tierCounts, droppedT1Cap, sumCont, maxCont,
                                 cntCont, sumRefDiff, sumRefAbsDiff, cntRef)) {
        if (!gStopRequested.load()) {
          std::fprintf(stderr, "RPC failure during 2-ply label step\n");
        }
        rpcFailed = true;
        break;
      }
      pending.clear();

      const int done = static_cast<int>(outDs.decisions.size());
      const double el =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count();
      const double rate = static_cast<double>(done) / std::max(el, 1e-6);
      const double eta = static_cast<double>(cfg.targetDecisions - done) / std::max(rate, 1e-6);
      if (done == cfg.targetDecisions || (done % 512) < cfg.labelBatchSize) {
        std::fprintf(stderr,
                     "[r2_progress] %d/%d dec (%.2f dec/s) | elapsed %.1fs ETA %.1fs | "
                     "uniqPly2/dec=%.0f | ply2TB=%.1f%% | T1=%llu T2=%llu T3=%llu (dropT1=%llu) | "
                     "meanCont=%.4f maxCont=%.4f\n",
                     done, cfg.targetDecisions, rate, el, eta,
                     static_cast<double>(uniquePly2OutBoards)
                         / std::max(1.0, static_cast<double>(done)),
                     100.0
                         * static_cast<double>(ply2TbHits)
                         / std::max(1.0, static_cast<double>(ply2TotalMoves)),
                     static_cast<unsigned long long>(tierCounts[1]),
                     static_cast<unsigned long long>(tierCounts[2]),
                     static_cast<unsigned long long>(tierCounts[3]),
                     static_cast<unsigned long long>(droppedT1Cap),
                     cntCont > 0 ? sumCont / static_cast<double>(cntCont) : 0.0, maxCont);
        std::fflush(stderr);
      }

      if (cfg.checkpointEvery > 0 && done >= nextCheckpoint && done < cfg.targetDecisions) {
        if (writeSrDigT02Atomic(cfg.outPath, outDs)) {
          std::fprintf(stderr, "[r2_checkpoint] Saved %d dec -> %s\n", done, cfg.outPath.c_str());
          std::fflush(stderr);
        }
        nextCheckpoint += cfg.checkpointEvery;
      }
    }
  }

  if (!outDs.decisions.empty()) {
    if (!writeSrDigT02Atomic(cfg.outPath, outDs)) {
      std::fprintf(stderr, "Failed writing %s\n", cfg.outPath.c_str());
      sendShutdown();
      return 1;
    }
    const double el =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count();
    std::fprintf(stderr,
                 "[r2_2ply_harvester] Wrote %zu dec (%zu moves) -> %s in %.1fs "
                 "(uniqPly2/dec=%.0f, T1=%llu T2=%llu T3=%llu, meanCont=%.4f, maxCont=%.4f)\n",
                 outDs.decisions.size(), outDs.moves.size(), cfg.outPath.c_str(), el,
                 static_cast<double>(uniquePly2OutBoards)
                     / std::max(1.0, static_cast<double>(outDs.decisions.size())),
                 static_cast<unsigned long long>(tierCounts[1]),
                 static_cast<unsigned long long>(tierCounts[2]),
                 static_cast<unsigned long long>(tierCounts[3]),
                 cntCont > 0 ? sumCont / static_cast<double>(cntCont) : 0.0, maxCont);
  }
  sendShutdown();
  if (gStopRequested.load()) {
    return 130;
  }
  if (rpcFailed || static_cast<int>(outDs.decisions.size()) < cfg.targetDecisions) {
    std::fprintf(stderr, "Harvest incomplete/failed (got %zu/%d, rpcFailed=%d)\n",
                 outDs.decisions.size(), cfg.targetDecisions, rpcFailed ? 1 : 0);
    return 1;
  }
  return 0;
}
