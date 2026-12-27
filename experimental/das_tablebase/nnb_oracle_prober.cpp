// nnb_oracle_prober.cpp — clean-board value stick: TB vs nets vs realized oracle play.
//
// For each canonical board (makeClean(h) for h=0..20 with a col-9 well — or col-0 when
// --well-side=left — plus the trainer's 3hole_H12 and spire_H18 probes), reports:
//   - V_TB per-prev row + π-mean (the frozen TB's claim)
//   - each supplied net's π-mean read (gen-0, gen-4, ...)
//   - ORACLE: M full episodes with an oracle policy (default: production hybrid
//     TB+NN, 1-ply, margin 0.05; --oracle-nn-only: standalone oracle NN), discounted
//     realized return, SE — the value that player actually achieves from there (no
//     truncation, no bootstrap; episodes end at death or when γ^lines < 1e-4)
//
// The oracle is a policy value, not V*: if the TB's claim sits BELOW the oracle on
// tall boards, the TB under-values them (even a suboptimal player beats its "optimum"
// — the smoking gun). Nets are scored against the oracle, not the TB.
//
// Build (repo root):
//   clang++ -O3 -march=native -std=c++17 -pthread -Wall -Wextra -Werror -I. -Isrc \
//     experimental/das_tablebase/nnb_oracle_prober.cpp -o build/nnb_oracle_prober
//
// Example:
//   ./build/nnb_oracle_prober --tb=...nnb.tb.bin --oracle-nn=... \
//     --nn=gen0:PATH --nn=gen4:PATH --plays=2000 --threads=9

#include "board_key.hpp"
#include "core_20row.hpp"
#include "nnb_search_20row.hpp"
#include "nnue_20row.hpp"
#include "tablebase_io_20row.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

using das::Board20;

// Canonical clean stack: cols 0..7 flat at height h, col 8 stepped down, col 9 the well.
// (cols 0..8 uniformly filled is degenerate: at H>=10 the well becomes unreachable at
// fast gravity and every policy dies on approach — col 8 must step down, as in real play.)
// col8 height g = min(h-3, 6), adjusted by -1 when needed for checkerboard parity
// (reachable boards need even cell count and equal black/white; the uniform-slab trainer
// probes use even heights for the same reason). All heights 0..20 come out parity-valid.
std::array<uint16_t, das::BOARD_ROWS> makeClean(int h) {
  std::array<uint16_t, das::BOARD_ROWS> rows{};
  const uint16_t cols0to7 = 0x3FCU; // bits 2..9 (bit 9-c = col c)
  const uint16_t col8 = 0x002U;     // bit 1
  int g = std::max(0, std::min(h - 3, 6));
  auto parityOk = [&](int gg) {
    long cells = 0, black = 0;
    for (int r = 0; r < das::BOARD_ROWS; ++r) {
      for (int c = 0; c < 10; ++c) {
        const bool filled =
            (r >= das::BOARD_ROWS - h && c < 8) || (r >= das::BOARD_ROWS - gg && c == 8);
        if (filled) {
          ++cells;
          if (((r + c) & 1) == 0)
            ++black;
        }
      }
    }
    return cells % 2 == 0 && black * 2 == cells;
  };
  while (!parityOk(g) && g > 0)
    --g;
  for (int r = das::BOARD_ROWS - h; r < das::BOARD_ROWS; ++r) {
    uint16_t row = cols0to7;
    if (r >= das::BOARD_ROWS - g)
      row |= col8;
    rows[static_cast<size_t>(r)] = row;
  }
  return rows;
}
std::array<uint16_t, das::BOARD_ROWS> makeHoled(int h, int holeCount) {
  std::array<uint16_t, das::BOARD_ROWS> rows = makeClean(h);
  for (int k = 0; k < holeCount && k < h - 1; ++k) {
    const int r = das::BOARD_ROWS - 1 - k;
    const int c = (k * 3) % 8;
    rows[static_cast<size_t>(r)] &= static_cast<uint16_t>(~(1U << (9 - c)));
  }
  return rows;
}
std::array<uint16_t, das::BOARD_ROWS> makeSpire() {
  std::array<uint16_t, das::BOARD_ROWS> rows{};
  for (int r = 2; r < das::BOARD_ROWS; ++r)
    rows[static_cast<size_t>(r)] = 0x070U;
  return rows;
}

} // namespace

int main(int argc, char **argv) {
  std::string tbPath, oracleNnPath;
  bool oracleNnOnly = false;
  bool mirrorLeftWell = false;
  bool hasWellSide = false;
  std::vector<std::pair<std::string, std::string>> nets;
  long plays = 2000;
  int threads = 9;
  uint64_t seed = 777;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto val = [&](const char *flag) -> std::string {
      const std::string pfx = std::string("--") + flag + "=";
      return (a.rfind(pfx, 0) == 0) ? a.substr(pfx.size()) : std::string();
    };
    std::string v;
    if ((v = val("tb")).size() > 0)
      tbPath = v;
    else if ((v = val("oracle-nn")).size() > 0)
      oracleNnPath = v;
    else if ((v = val("nn")).size() > 0) {
      const std::size_t c = v.find(':');
      if (c == std::string::npos) {
        fprintf(stderr, "Error: --nn expects NAME:PATH (got %s)\n", v.c_str());
        return 1;
      }
      nets.push_back({v.substr(0, c), v.substr(c + 1)});
    } else if (a == "--oracle-nn-only") {
      if (oracleNnOnly) {
        fprintf(stderr, "Error: duplicate flag --oracle-nn-only\n");
        return 1;
      }
      oracleNnOnly = true;
    } else if ((v = val("plays")).size() > 0)
      plays = std::atol(v.c_str());
    else if ((v = val("threads")).size() > 0)
      threads = std::atoi(v.c_str());
    else if (a.rfind("--well-side=", 0) == 0) {
      if (hasWellSide) {
        fprintf(stderr, "Error: duplicate flag --well-side\n");
        return 1;
      }
      hasWellSide = true;
      const std::string ws = a.substr(12);
      if (ws == "left") {
        mirrorLeftWell = true;
      } else if (ws == "right") {
        mirrorLeftWell = false;
      } else {
        fprintf(stderr, "Error: --well-side expects right or left (got '%s')\n", ws.c_str());
        return 1;
      }
    } else if ((v = val("seed")).size() > 0)
      seed = std::strtoull(v.c_str(), nullptr, 10);
    else {
      fprintf(stderr,
              "Unknown arg: %s\nUsage: --tb=TB --oracle-nn=NN [--oracle-nn-only] "
              "[--well-side=right|left] [--nn=NAME:PATH]... [--plays=M] "
              "[--threads=N] [--seed=N]\n",
              a.c_str());
      return 1;
    }
  }
  if (tbPath.empty() || oracleNnPath.empty()) {
    fprintf(stderr, "Error: --tb and --oracle-nn are required\n");
    return 1;
  }
  if (plays < 1) {
    fprintf(stderr, "Error: --plays must be >= 1\n");
    return 1;
  }

  std::string err;
  das::IndexedNnbTablebase tb;
  if (!tb.open(tbPath, &err)) {
    fprintf(stderr, "Error loading --tb: %s\n", err.c_str());
    return 1;
  }
  if (tb.level() != 18 && tb.level() != 19) {
    fprintf(stderr, "Error: --tb must be a stationary L18 or L19 tablebase\n");
    return 1;
  }
  das::TinyDasNet oracleNn;
  if (!oracleNn.loadForMode(oracleNnPath, das::PlayMode::NoNextBox, &err)) {
    fprintf(stderr, "Error loading --oracle-nn: %s\n", err.c_str());
    return 1;
  }
  std::vector<das::TinyDasNet> scored(nets.size());
  for (size_t i = 0; i < nets.size(); ++i) {
    if (!scored[i].loadForMode(nets[i].second, das::PlayMode::NoNextBox, &err)) {
      fprintf(stderr, "Error loading --nn %s: %s\n", nets[i].first.c_str(), err.c_str());
      return 1;
    }
    if (!das::nnLevelMatches(scored[i], tb.level())) {
      fprintf(stderr, "Error: --nn %s (level=%u) is incompatible with TB level (%d)\n",
              nets[i].first.c_str(), static_cast<unsigned>(scored[i].trainedLevel), tb.level());
      return 1;
    }
  }
  if (!das::nnLevelMatches(oracleNn, tb.level())) {
    fprintf(stderr, "Error: --oracle-nn (level=%u) is incompatible with TB level (%d)\n",
            static_cast<unsigned>(oracleNn.trainedLevel), tb.level());
    return 1;
  }
  const das::RngMode rngMode = tb.rngMode();
  const double gamma = tb.gamma();
  const int gravity = tb.gravity();
  const auto discMode = tb.discountMode();
  const das::StepDiscountTable20 disc = das::StepDiscountTable20::make(gamma, discMode);

  struct ProbeRow {
    std::string name;
    std::array<uint16_t, das::BOARD_ROWS> rows;
    double tbPi;
    double tbMin, tbMax;
  };
  std::vector<ProbeRow> probes;
  for (int hNum = 0; hNum <= 20; ++hNum) {
    ProbeRow pr;
    pr.name = "clean_H" + std::to_string(hNum);
    pr.rows = makeClean(hNum);
    probes.push_back(pr);
  }
  {
    ProbeRow pr;
    pr.name = "3hole_H12";
    pr.rows = makeHoled(12, 3);
    probes.push_back(pr);
  }
  {
    ProbeRow pr;
    pr.name = "spire_H18";
    pr.rows = makeSpire();
    probes.push_back(pr);
  }
  // F7 canonical boards (endgame investigation), identical shapes to oracle_stick.dig.bin.
  auto fromProfile = [](const int prof[10]) {
    std::array<uint16_t, das::BOARD_ROWS> rows{};
    for (int c = 0; c < 10; ++c)
      for (int k = 0; k < prof[c]; ++k)
        rows[static_cast<size_t>(das::BOARD_ROWS - 1 - k)] |= static_cast<uint16_t>(1U << (9 - c));
    return rows;
  };
  {
    ProbeRow pr;
    pr.name = "f7_4well_H5";
    const int p_[10] = {5, 5, 4, 4, 4, 4, 4, 4, 4, 0};
    pr.rows = fromProfile(p_);
    probes.push_back(pr);
  }
  {
    ProbeRow pr;
    pr.name = "f7_8well_H9";
    const int p_[10] = {9, 9, 8, 8, 8, 8, 8, 8, 8, 0};
    pr.rows = fromProfile(p_);
    probes.push_back(pr);
  }
  {
    ProbeRow pr;
    pr.name = "f7_10well_H11";
    const int p_[10] = {11, 11, 10, 10, 10, 10, 10, 10, 10, 0};
    pr.rows = fromProfile(p_);
    probes.push_back(pr);
  }
  {
    ProbeRow pr;
    pr.name = "f7_low1hole_H5";
    pr.rows = makeClean(5);
    pr.rows[17] &= static_cast<uint16_t>(~(1U << (9 - 8)));
    probes.push_back(pr);
  }

  for (auto &pr : probes) {
    if (mirrorLeftWell) {
      das::mirrorBoardRows(pr.rows.data(), pr.rows.data());
    }
    das::BoardKey k;
    double v0 = 0;
    pr.tbPi = pr.tbMin = pr.tbMax = std::numeric_limits<double>::quiet_NaN();
    if (das::encodeBoardKey(pr.rows.data(), k)) {
      float row[das::NUM_PIECES];
      if (tb.lookupPiece(k, row)) {
        double piSum = 0;
        pr.tbMin = pr.tbMax = static_cast<double>(row[0]);
        for (int p = 0; p < das::NUM_PIECES; ++p) {
          piSum += das::openingPieceProb(rngMode, p) * static_cast<double>(row[p]);
          pr.tbMin = std::min(pr.tbMin, static_cast<double>(row[p]));
          pr.tbMax = std::max(pr.tbMax, static_cast<double>(row[p]));
        }
        (void)v0;
        pr.tbPi = piSum;
      }
    }
  }

  struct OracleRes {
    double mean = 0, se = 0, meanAlt = 0;
    long pieces = 0;
  };
  std::vector<OracleRes> oracle(probes.size());
  {
    std::atomic<size_t> nextBoard{0};
    const int poolThreads = std::max(1, std::min(threads, static_cast<int>(probes.size())));
    das::detail::PersistentWorkerPool pool(poolThreads);
    pool.run([&](int) {
      das::PlacementList pl;
      das::HybridNnbOptions20 opts;
      opts.gateNonKeyToZero = true;
      opts.allOutPly2TopK = 0;
      for (;;) {
        const size_t bi = nextBoard.fetch_add(1, std::memory_order_relaxed);
        if (bi >= probes.size())
          break;
        const Board20 root = Board20::fromRows(probes[bi].rows.data());
        double sum = 0, sumSq = 0, sumAlt = 0;
        long totPieces = 0;
        for (long ep = 0; ep < plays; ++ep) {
          das::Rng rng(
              seed + static_cast<uint64_t>(bi) * 1000003ULL + static_cast<uint64_t>(ep) * 7919ULL);
          Board20 work = root;
          int placed = static_cast<int>(rng.sampleOpeningPiece(rngMode));
          double ret = 0, discount = 1.0;
          double retPiece = 0, discPiece = 1.0; // PerPiece accounting (same trajectories)
          for (int step = 0; step < 20000; ++step) {
            const auto ch =
                das::chooseHybridNnbMove20(work, placed, gravity, gamma, discMode,
                                           oracleNnOnly ? nullptr : &tb, &oracleNn, 0.05, pl, opts);
            if (!ch.hasMove)
              break;
            ret += discount * das::REWARD_NORM_TETRIS[ch.linesCleared];
            discount *= disc.f[ch.linesCleared];
            retPiece += discPiece * das::REWARD_NORM_TETRIS[ch.linesCleared];
            discPiece *= gamma; // PerPiece: gamma per move, whatever the clear size
            if (discount < 1e-6)
              break; // remaining value < ~1e-5 — negligible
            work = ch.afterBoard;
            placed = static_cast<int>(rng.sampleNextPiece(rngMode, placed));
            ++totPieces;
          }
          sum += ret;
          sumSq += ret * ret;
          sumAlt += retPiece;
        }
        const double n = static_cast<double>(plays);
        OracleRes &o = oracle[bi];
        o.mean = sum / n;
        o.se = std::sqrt(std::max(0.0, sumSq / n - o.mean * o.mean) / n);
        o.pieces = totPieces / plays;
        o.meanAlt = sumAlt / n;
      }
    });
  }

  printf("## Clean-board value stick (TB vs nets vs %s oracle, well=%s, M=%ld episodes/board)\n\n",
         oracleNnOnly ? "nn-only" : "hybrid-play", mirrorLeftWell ? "left" : "right", plays);
  printf("  %-12s %9s %9s %10s %9s %9s %8s\n", "board", "TB(pi)", "TBrange", "", "", "oracle",
         "pieces");
  for (size_t i = 0; i < nets.size(); ++i) {
    printf("%s", nets[i].first.c_str());
  }
  printf("\n");
  auto fmt = [](double v, const char *f) {
    char buf[32];
    if (std::isnan(v))
      snprintf(buf, sizeof(buf), "  (miss)");
    else
      snprintf(buf, sizeof(buf), f, v);
    return std::string(buf);
  };
  char nameBuf[64];
  for (size_t bi = 0; bi < probes.size(); ++bi) {
    const auto &pr = probes[bi];
    const auto &o = oracle[bi];
    std::string line = "  " + pr.name;
    line += " tb=" + fmt(pr.tbPi, "%7.3f");
    for (size_t ni = 0; ni < nets.size(); ++ni) {
      float preds[das::NN_MAX_OUT_DIM];
      scored[ni].evalAllOutputs(pr.rows.data(), preds, nullptr);
      const double read = das::expectedValueFromRow(preds, scored[ni].rngMode);
      line += " " + nets[ni].first + "=" + fmt(read, "%6.3f");
    }
    line += " oracle=" + fmt(o.mean, "%7.3f") + "±" + fmt(o.se, "%.3f");
    line += " oraclePP=" + fmt(o.meanAlt, "%7.3f");
    line += " (~" + std::to_string(o.pieces) + " pcs)";
    printf("%s\n", line.c_str());
    (void)nameBuf;
  }
  printf("\n  oracle = realized discounted return of the oracle policy"
         " (%s, 1-ply), full episodes to death or γ^lines < 1e-4.\n"
         "  TB pi-mean over prev pieces; nets report the same π-mean read.\n"
         "  If oracle > TB-pi on tall boards, even the suboptimal oracle exceeds\n"
         "  the TB's claimed optimum there — the undervaluation is measurable.\n",
         oracleNnOnly ? "standalone oracle-NN" : "TB+oracle-NN hybrid");
  return 0;
}
