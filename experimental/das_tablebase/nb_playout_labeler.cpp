// nb_playout_labeler.cpp — Next-Box stationary (SRTBV003 + SRNNV001) PPI labeler.
//
// Collects 5 stratified board pools (A: in-TB, B_tb2: 1-out with ply-2 TB re-entry,
// B_dm: ply-2 double-miss leaves + 1-out double-miss exits, C: fresh crisis boards,
// D: height-stratified danger stacks H=12..14 / 15..16 / 17..18 / 19..20) strictly disjoint
// from an optional held-out Dig Suite and from a disjoint 7-piece validation pool (with
// independent game seeds for C validation). Labels (board, curPiece) returns via long-horizon
// Bloom-accelerated TB2-exact Hybrid playouts (W2), supports SIGINT/SIGTERM partial save, and
// emits scale-consistent walker imitation rank groups.
//
// Build (repo root):
//   clang++ -O3 -march=native -std=c++17 -pthread -Wall -Wextra -Werror -I. -Isrc \
//     experimental/das_tablebase/nb_playout_labeler.cpp -o build/nb_playout_labeler

#include "cli_utils_20row.hpp"
#include "dig_benchmark_dataset_20row.hpp"
#include "nb_ppi_common.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace {

volatile std::sig_atomic_t gStopRequested = 0;

void handleStopSignal(int) noexcept { gStopRequested = 1; }

struct ScopedStopHandler {
  struct sigaction prevInt{};
  struct sigaction prevTerm{};
  bool installed = false;

  ScopedStopHandler() {
    gStopRequested = 0;
    struct sigaction sa{};
    sa.sa_handler = handleStopSignal;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = SA_RESTART;
    if (sigaction(SIGINT, &sa, &prevInt) == 0 && sigaction(SIGTERM, &sa, &prevTerm) == 0) {
      installed = true;
    }
  }
  ~ScopedStopHandler() {
    if (installed) {
      sigaction(SIGINT, &prevInt, nullptr);
      sigaction(SIGTERM, &prevTerm, nullptr);
    }
  }
};

enum Stratum { ST_A = 0, ST_BTB2 = 1, ST_BDM = 2, ST_C = 3, ST_D = 4, ST_COUNT = 5 };

const char *stratumName(int s) noexcept {
  static const char *kNames[ST_COUNT] = {"A_intb", "B_tb2", "B_dm", "C_crisis", "D_danger"};
  return (s >= 0 && s < ST_COUNT) ? kNames[s] : "unknown";
}

constexpr int NUM_DANGER_BANDS = 4; // H12-14, H15-16, H17-18, H19-20

int dangerBandOfHeight(int h) noexcept {
  if (h >= 12 && h <= 14)
    return 0;
  if (h >= 15 && h <= 16)
    return 1;
  if (h >= 17 && h <= 18)
    return 2;
  if (h >= 19 && h <= 20)
    return 3;
  return -1;
}

struct Config {
  std::string tbPath;
  std::string nnPath;
  std::string excludeDigPath;
  std::string outPath;
  std::string valOutPath;
  std::string rankOutPath;
  int nA = 10000;
  int nBtb2 = 10000;
  int nBdm = 25000;
  int nC = 15000;
  int nD = 10000;
  int valPerStratum = 200; // across A, B_tb2, B_dm, C -> 800 val boards x 7 pieces
  int mMain = 6;
  int mDanger = 10;
  int mVal = 12;
  int targetLines = 100;
  int maxPieces = 550;
  int rankGroups = 40000;
  int rankTopK = 8;
  double margin = 0.15;
  bool checkPly1Nn = false;
  uint64_t seed = 81000000ULL;
  int threads = 10;
  bool hasValFlag = false;
  bool hasRankFlag = false;
};

struct BoardKeyHash {
  size_t operator()(const das::BoardKey &k) const noexcept {
    uint64_t h = k.lo ^ (k.hi * 0x9e3779b97f4a7c15ULL);
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27;
    h *= 0x94d049bb133111ebULL;
    return static_cast<size_t>(h ^ (h >> 31));
  }
};

struct RawBoardPick {
  das::BoardKey key{};
  int curPiece = 0;
};

struct TrainSample {
  das::BoardKey key{};
  int stratum = ST_A;
  int curPiece = 0;
  int plays = 6;
};

struct TrainResult {
  double meanRet = 0.0;
  double se = 0.0;
  double survPct = 0.0;
  double tbBootPct = 0.0;
};

struct ValSample {
  das::BoardKey key{};
  int stratum = ST_A;
};

struct ValResult {
  double meanRet[das::NUM_PIECES] = {};
  double se[das::NUM_PIECES] = {};
  double survPct = 0.0;
};

struct RankGroupOut {
  das::BoardKey rootKey{};
  int curPiece = 0;
  int nextPiece = 0;
  struct Cand {
    das::BoardKey childKey{};
    uint8_t lc = 0;
    double trueQ = 0.0;
  };
  std::vector<Cand> cands;
};

void printUsage(FILE *f, const char *prog) {
  fprintf(f,
          "Usage: %s --tb=TB --nn=NN --out=TRAIN.tsv [options]\n"
          "  --tb=PATH              SRTBV003 tablebase\n"
          "  --nn=PATH              SRNNV001 NNUE\n"
          "  --exclude-dig=PATH     Optional SRDIG002 held-out Dig Suite to exclude\n"
          "  --out=PATH             Train labels TSV (board_key, stratum, curPiece, meanRet, ...)\n"
          "  --val-out=PATH         Optional disjoint 7-piece val labels TSV\n"
          "  --rank-out=PATH        Optional walker imitation rank groups TSV\n"
          "  --n-a=N --n-btb2=N --n-bdm=N --n-c=N --n-d=N  Train counts (10k/10k/25k/15k/10k)\n"
          "  --val-per-stratum=N    Disjoint 7-piece val boards per stratum A/B_tb2/B_dm/C (200)\n"
          "  --m-main=N             Playouts per (board,piece) for A/B/C (default 6)\n"
          "  --m-danger=N           Playouts per (board,piece) for D danger (default 10)\n"
          "  --m-val=N              Playouts per piece for 7-piece val boards (default 12)\n"
          "  --target-lines=N       Lines per episode before tail bootstrap (default 100)\n"
          "  --max-pieces=N         Piece cap per episode (default 550)\n"
          "  --rank-groups=N        Number of walker imitation rank groups (default 40000)\n"
          "  --rank-topk=N          Top-K candidates (+1 random) per rank group (default 8)\n"
          "  --margin=F             Hybrid walker margin (default 0.15)\n"
          "  --check-ply1-nn=0|1    Also check ply-1 NN when TB-grounded (default 0)\n"
          "  --seed=U64             Base RNG seed (default 81000000)\n"
          "  --threads=N            Worker threads (default 10)\n",
          prog);
}

// Collects crisis (C) and height-stratified danger (D) boards from rollouts using independent
// per-thread seeds, per-game sample caps/strides, intra-thread dedup, and early bailout on >=11
// holes (which cannot encode into K16).
void collectCrisisAndDanger(const das::nb_ppi::BloomNbTablebase &tb, const das::TinyDasNet &nn,
                            const Config &cfg, uint64_t seedSalt, int wantC, int wantD,
                            das::detail::PersistentWorkerPool &pool,
                            std::vector<RawBoardPick> &outC, std::vector<RawBoardPick> &outD) {
  if (wantC <= 0 && wantD <= 0) {
    return;
  }
  const int nT = cfg.threads;
  std::vector<std::vector<RawBoardPick>> localC(static_cast<size_t>(nT));
  std::vector<std::vector<RawBoardPick>> localDBands[NUM_DANGER_BANDS];
  for (int b = 0; b < NUM_DANGER_BANDS; ++b) {
    localDBands[b].resize(static_cast<size_t>(nT));
  }

  const int perThreadC = (wantC > 0) ? ((wantC * 3 / 2 + nT - 1) / nT) : 0;
  const int wantPerBand = (wantD + NUM_DANGER_BANDS - 1) / NUM_DANGER_BANDS;
  const int perThreadBand = (wantD > 0) ? ((wantPerBand * 3 / 2 + nT - 1) / nT) : 0;

  pool.run([&](int tid) {
    std::mt19937_64 rng(cfg.seed ^ seedSalt ^ (static_cast<uint64_t>(tid) * 1000003ULL));
    das::Rng pieceRng(cfg.seed ^ (seedSalt * 3ULL) ^ (static_cast<uint64_t>(tid) * 999983ULL));
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::unordered_set<das::BoardKey, BoardKeyHash> seenLocal;
    seenLocal.reserve(static_cast<size_t>(perThreadC + perThreadBand * NUM_DANGER_BANDS + 1024));

    auto &myC = localC[static_cast<size_t>(tid)];
    das::PlacementList pl;
    das::nb_ppi::W2EvalScratch sc;
    uint16_t tmpRows[das::BOARD_ROWS];

    auto bandsDone = [&]() {
      if (perThreadBand == 0)
        return true;
      for (int b = 0; b < NUM_DANGER_BANDS; ++b) {
        if (static_cast<int>(localDBands[b][static_cast<size_t>(tid)].size()) < perThreadBand) {
          return false;
        }
      }
      return true;
    };

    const int maxGames = 80000;
    for (int game = 0; game < maxGames; ++game) {
      if (static_cast<int>(myC.size()) >= perThreadC && bandsDone()) {
        break;
      }
      const bool needC = (static_cast<int>(myC.size()) < perThreadC);
      const bool needD = !bandsDone();
      const bool dangerMode = needD && (!needC || (game % 2 == 0));
      // For danger mode, mix clean-tower building (pick highest/no-hole move) and moderate eps
      // so all 4 height bands H=12..14, 15..16, 17..18, 19..20 (clean & holed) fill rapidly.
      const bool highStackBuilder = dangerMode && ((game % 3) != 0);
      const double eps = dangerMode ? (0.20 + 0.16 * u01(rng)) : (0.10 + 0.12 * u01(rng));

      das::Board20 b{};
      int c = pieceRng.sampleOpeningPiece(tb.rngMode());
      int n = pieceRng.sampleNextPiece(tb.rngMode(), c);
      int lines = 0;
      int pickedCGame = 0;
      int pickedDGame = 0;
      int lastPickStepC = -10;
      int lastPickStepD = -10;

      for (int step = 0; step < 260 && lines < 120; ++step) {
        if (b.numHoles >= 11) {
          break; // cannot encode into K16; abort before burning allOut 2-ply NN compute
        }
        das::BoardKey k{};
        if (step >= 6 && das::encodeBoardKey(b.rows(), k)) {
          const int h = das::nb_ppi::boardHeight(b);
          const bool inTb = (tb.findId(k) != das::INVALID_BOARD_ID);
          if (!dangerMode
              && needC
              && pickedCGame < 3
              && (step - lastPickStepC) >= 5
              && !inTb
              && (b.numHoles >= 1 || h >= 10)) {
            if (seenLocal.insert(k).second) {
              myC.push_back({k, c});
              ++pickedCGame;
              lastPickStepC = step;
            }
          }
          const int db = dangerBandOfHeight(h);
          if (db >= 0
              && needD
              && pickedDGame < 3
              && (step - lastPickStepD) >= 3
              && static_cast<int>(localDBands[db][static_cast<size_t>(tid)].size())
                     < perThreadBand) {
            if (seenLocal.insert(k).second) {
              localDBands[db][static_cast<size_t>(tid)].push_back({k, c});
              ++pickedDGame;
              lastPickStepD = step;
            }
          }
        }

        if (highStackBuilder && u01(rng) < 0.45) {
          // Deliberately build tall low-hole stacks to populate H=15..20 cleanly.
          das::findPlacements(b, c, tb.gravity(), pl, tb.inputSpeed());
          if (pl.count == 0)
            break;
          int bestM = -1;
          int bestScore = -100000;
          const int startM = static_cast<int>(rng() % static_cast<uint64_t>(pl.count));
          const int tries = std::min<int>(pl.count, 8);
          for (int t = 0; t < tries; ++t) {
            const int m = (startM + t) % pl.count;
            const auto &p = pl.data[m];
            const uint8_t lc = das::applyPlacement20(b, c, p.rot, p.x, p.y, tmpRows);
            const das::Board20 nxt = das::Board20::fromRows(tmpRows);
            const int scVal = das::nb_ppi::boardHeight(nxt) * 4 - nxt.numHoles * 3 - lc * 8;
            if (bestM < 0 || scVal > bestScore) {
              bestScore = scVal;
              bestM = m;
            }
          }
          const auto &p = pl.data[bestM];
          lines += das::applyPlacement20(b, c, p.rot, p.x, p.y, tmpRows);
          b = das::Board20::fromRows(tmpRows);
        } else if (u01(rng) < eps) {
          das::findPlacements(b, c, tb.gravity(), pl, tb.inputSpeed());
          if (pl.count == 0)
            break;
          const auto &p = pl.data[rng() % static_cast<uint64_t>(pl.count)];
          lines += das::applyPlacement20(b, c, p.rot, p.x, p.y, tmpRows);
          b = das::Board20::fromRows(tmpRows);
        } else {
          const auto ch =
              das::nb_ppi::chooseW2HybridMove(b, c, n, tb, nn, cfg.margin, sc, cfg.checkPly1Nn);
          if (!ch.found)
            break;
          lines += ch.linesCleared;
          b = das::Board20::fromRows(ch.afterRows);
        }
        c = n;
        n = pieceRng.sampleNextPiece(tb.rngMode(), c);
      }
    }
  });

  // Round-robin drain across all threads so every worker contributes evenly.
  auto drainRoundRobin = [&](std::vector<std::vector<RawBoardPick>> &src,
                             std::vector<RawBoardPick> &dst, size_t maxAdd) {
    size_t added = 0;
    size_t idx = 0;
    bool any = true;
    while (any && added < maxAdd) {
      any = false;
      for (int tid = 0; tid < nT && added < maxAdd; ++tid) {
        auto &v = src[static_cast<size_t>(tid)];
        if (idx < v.size()) {
          dst.push_back(v[idx]);
          ++added;
          any = true;
        }
      }
      ++idx;
    }
  };

  if (wantC > 0) {
    drainRoundRobin(localC, outC, static_cast<size_t>(wantC * 2));
  }
  if (wantD > 0) {
    for (int band = 0; band < NUM_DANGER_BANDS; ++band) {
      drainRoundRobin(localDBands[band], outD, static_cast<size_t>(wantPerBand * 2));
    }
  }
}

} // namespace

int main(int argc, char **argv) {
  using namespace das::cli;
  using namespace das::nb_ppi;
  Config cfg;
  std::unordered_set<std::string> seen;

  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    if (arg == "-h" || arg == "--help") {
      printUsage(stdout, argv[0]);
      return 0;
    }
    std::string_view val;
    int iv = 0;
    if (tryPrefix(arg, "--tb=", val)) {
      if (!markUniqueFlag(seen, "--tb") || !parseNonEmptyPath(val, "--tb", cfg.tbPath))
        return 1;
    } else if (tryPrefix(arg, "--nn=", val)) {
      if (!markUniqueFlag(seen, "--nn") || !parseNonEmptyPath(val, "--nn", cfg.nnPath))
        return 1;
    } else if (tryPrefix(arg, "--exclude-dig=", val)) {
      if (!markUniqueFlag(seen, "--exclude-dig")
          || !parseNonEmptyPath(val, "--exclude-dig", cfg.excludeDigPath))
        return 1;
    } else if (tryPrefix(arg, "--out=", val)) {
      if (!markUniqueFlag(seen, "--out") || !parseNonEmptyPath(val, "--out", cfg.outPath))
        return 1;
    } else if (tryPrefix(arg, "--val-out=", val)) {
      if (!markUniqueFlag(seen, "--val-out")
          || !parseNonEmptyPath(val, "--val-out", cfg.valOutPath))
        return 1;
    } else if (tryPrefix(arg, "--rank-out=", val)) {
      if (!markUniqueFlag(seen, "--rank-out")
          || !parseNonEmptyPath(val, "--rank-out", cfg.rankOutPath))
        return 1;
    } else if (tryPrefix(arg, "--n-a=", val)) {
      if (!markUniqueFlag(seen, "--n-a") || !parseFlagInt(val, "--n-a", 0, 10000000, cfg.nA))
        return 1;
    } else if (tryPrefix(arg, "--n-btb2=", val)) {
      if (!markUniqueFlag(seen, "--n-btb2")
          || !parseFlagInt(val, "--n-btb2", 0, 10000000, cfg.nBtb2))
        return 1;
    } else if (tryPrefix(arg, "--n-bdm=", val)) {
      if (!markUniqueFlag(seen, "--n-bdm") || !parseFlagInt(val, "--n-bdm", 0, 10000000, cfg.nBdm))
        return 1;
    } else if (tryPrefix(arg, "--n-c=", val)) {
      if (!markUniqueFlag(seen, "--n-c") || !parseFlagInt(val, "--n-c", 0, 10000000, cfg.nC))
        return 1;
    } else if (tryPrefix(arg, "--n-d=", val)) {
      if (!markUniqueFlag(seen, "--n-d") || !parseFlagInt(val, "--n-d", 0, 10000000, cfg.nD))
        return 1;
    } else if (tryPrefix(arg, "--val-per-stratum=", val)) {
      if (!markUniqueFlag(seen, "--val-per-stratum")
          || !parseFlagInt(val, "--val-per-stratum", 0, 1000000, cfg.valPerStratum))
        return 1;
      cfg.hasValFlag = true;
    } else if (tryPrefix(arg, "--m-main=", val)) {
      if (!markUniqueFlag(seen, "--m-main") || !parseFlagInt(val, "--m-main", 1, 10000, cfg.mMain))
        return 1;
    } else if (tryPrefix(arg, "--m-danger=", val)) {
      if (!markUniqueFlag(seen, "--m-danger")
          || !parseFlagInt(val, "--m-danger", 1, 10000, cfg.mDanger))
        return 1;
    } else if (tryPrefix(arg, "--m-val=", val)) {
      if (!markUniqueFlag(seen, "--m-val") || !parseFlagInt(val, "--m-val", 1, 10000, cfg.mVal))
        return 1;
      cfg.hasValFlag = true;
    } else if (tryPrefix(arg, "--target-lines=", val)) {
      if (!markUniqueFlag(seen, "--target-lines")
          || !parseFlagInt(val, "--target-lines", 1, 10000, cfg.targetLines))
        return 1;
    } else if (tryPrefix(arg, "--max-pieces=", val)) {
      if (!markUniqueFlag(seen, "--max-pieces")
          || !parseFlagInt(val, "--max-pieces", 1, 100000, cfg.maxPieces))
        return 1;
    } else if (tryPrefix(arg, "--rank-groups=", val)) {
      if (!markUniqueFlag(seen, "--rank-groups")
          || !parseFlagInt(val, "--rank-groups", 0, 10000000, cfg.rankGroups))
        return 1;
      cfg.hasRankFlag = true;
    } else if (tryPrefix(arg, "--rank-topk=", val)) {
      if (!markUniqueFlag(seen, "--rank-topk")
          || !parseFlagInt(val, "--rank-topk", 2, 64, cfg.rankTopK))
        return 1;
      cfg.hasRankFlag = true;
    } else if (tryPrefix(arg, "--margin=", val)) {
      if (!markUniqueFlag(seen, "--margin")
          || !parseFlagDouble(val, "--margin", 0.0, 100.0, false, cfg.margin))
        return 1;
    } else if (tryPrefix(arg, "--check-ply1-nn=", val)) {
      if (!markUniqueFlag(seen, "--check-ply1-nn")
          || !parseFlagInt(val, "--check-ply1-nn", 0, 1, iv))
        return 1;
      cfg.checkPly1Nn = (iv != 0);
    } else if (tryPrefix(arg, "--seed=", val)) {
      if (!markUniqueFlag(seen, "--seed")
          || !parseFlagInt<uint64_t>(val, "--seed", 0ULL, std::numeric_limits<uint64_t>::max(),
                                     cfg.seed))
        return 1;
    } else if (tryPrefix(arg, "--threads=", val)) {
      if (!markUniqueFlag(seen, "--threads")
          || !parseFlagInt(val, "--threads", 1, 256, cfg.threads))
        return 1;
    } else {
      fprintf(stderr, "Error: unknown arg '%.*s'\n", static_cast<int>(arg.size()), arg.data());
      return 1;
    }
  }

  if (cfg.tbPath.empty() || cfg.nnPath.empty() || cfg.outPath.empty()) {
    fprintf(stderr, "Error: --tb, --nn, and --out are required\n");
    return 1;
  }
  if (cfg.nA + cfg.nBtb2 + cfg.nBdm + cfg.nC + cfg.nD == 0) {
    fprintf(stderr, "Error: at least one train stratum count (--n-a..--n-d) must be > 0\n");
    return 1;
  }
  if (cfg.hasValFlag && cfg.valOutPath.empty()) {
    fprintf(stderr, "Error: --val-per-stratum / --m-val require --val-out\n");
    return 1;
  }
  if (!cfg.valOutPath.empty() && cfg.valPerStratum <= 0) {
    fprintf(stderr, "Error: --val-out requires --val-per-stratum > 0\n");
    return 1;
  }
  if (cfg.hasRankFlag && cfg.rankOutPath.empty()) {
    fprintf(stderr, "Error: --rank-groups / --rank-topk require --rank-out\n");
    return 1;
  }
  if (!cfg.rankOutPath.empty() && cfg.rankGroups <= 0) {
    fprintf(stderr, "Error: --rank-out requires --rank-groups > 0\n");
    return 1;
  }
  if ((!cfg.valOutPath.empty() && cfg.valOutPath == cfg.outPath)
      || (!cfg.rankOutPath.empty() && cfg.rankOutPath == cfg.outPath)
      || (!cfg.valOutPath.empty()
          && !cfg.rankOutPath.empty()
          && cfg.valOutPath == cfg.rankOutPath)) {
    fprintf(stderr, "Error: --out, --val-out, and --rank-out must be distinct paths\n");
    return 1;
  }

  // Verify output paths are writable up front before any compute runs.
  std::string err;
  if (!ensureParentDirAndWritable(cfg.outPath, &err)
      || (!cfg.valOutPath.empty() && !ensureParentDirAndWritable(cfg.valOutPath, &err))
      || (!cfg.rankOutPath.empty() && !ensureParentDirAndWritable(cfg.rankOutPath, &err))) {
    fprintf(stderr, "Error: %s\n", err.c_str());
    return 1;
  }

  ScopedStopHandler stopGuard;
  const auto tStart = Clock::now();

  BloomNbTablebase tb;
  if (!tb.open(cfg.tbPath, &err)) {
    fprintf(stderr, "Error loading --tb: %s\n", err.c_str());
    return 1;
  }
  das::TinyDasNet nn;
  if (!nn.loadForMode(cfg.nnPath, das::PlayMode::NextBox, &err)) {
    fprintf(stderr, "Error loading --nn: %s\n", err.c_str());
    return 1;
  }
  if (nn.isFiniteHorizon() || nn.outDim != das::NUM_PIECES) {
    fprintf(stderr, "Error: --nn must be a stationary 7-output NextBox SRNNV001 net\n");
    return 1;
  }
  if (!das::nnLevelMatches(nn, tb.level())
      || nn.rngMode != tb.rngMode()
      || nn.inputSpeed != tb.inputSpeed()) {
    fprintf(stderr, "Error: --nn metadata mismatches --tb\n");
    return 1;
  }

  std::unordered_set<das::BoardKey, BoardKeyHash> excludedKeys;
  if (!cfg.excludeDigPath.empty()) {
    das::DigDatasetHeaderV2 digHdr{};
    std::vector<das::DigState20> digStates;
    if (!das::loadDigDataset(cfg.excludeDigPath, digHdr, digStates, &err)) {
      fprintf(stderr, "Error loading --exclude-dig: %s\n", err.c_str());
      return 1;
    }
    if (!validateDigHeaderMatchesTb(digHdr, tb, err)) {
      fprintf(stderr, "Error: --exclude-dig header mismatch: %s\n", err.c_str());
      return 1;
    }
    for (const auto &ds : digStates) {
      das::BoardKey dk{};
      if (das::encodeBoardKey(ds.rows, dk)) {
        excludedKeys.insert(dk);
      }
    }
    fprintf(stderr, "Loaded %zu excluded Dig Suite keys from %s\n", excludedKeys.size(),
            cfg.excludeDigPath.c_str());
  }

  fprintf(stderr, "Loaded TB (%zu boards, L%d, %s, gamma=%.5f [%s], E[V(0)]=%.5f) + NN in %.2fs\n",
          tb.size(), tb.level(), tb.inputSpeed() == das::InputSpeed::Hz30 ? "30hz" : "10hz",
          tb.gamma(), tb.discountMode() == das::DiscountMode::PerLine ? "line" : "piece",
          tb.emptyExpectedValue(), secSince(tStart));

  das::detail::PersistentWorkerPool pool(cfg.threads);

  // ---------- Stage 1: Stratified board collection ----------
  const auto tCollect = Clock::now();
  const int needVal = cfg.valOutPath.empty() ? 0 : cfg.valPerStratum;
  std::vector<RawBoardPick> picks[ST_COUNT];
  std::vector<ValSample> valSamples;
  std::unordered_set<das::BoardKey, BoardKeyHash> usedKeys = excludedKeys;
  usedKeys.reserve(
      static_cast<size_t>(cfg.nA + cfg.nBtb2 + cfg.nBdm + cfg.nC + cfg.nD + needVal * 4 + 16384));

  auto tryAdd = [&](int stratum, das::BoardKey k, int curPiece) -> bool {
    if (!usedKeys.insert(k).second)
      return false;
    picks[stratum].push_back({k, curPiece});
    return true;
  };

  // 1a. Collect A, B_tb2, B_dm (independent uniform TB parents).
  {
    const int wantA = cfg.nA + needVal;
    const int wantBtb2 = cfg.nBtb2 + needVal;
    const int wantBdm = cfg.nBdm + needVal;
    std::mt19937_64 rng(cfg.seed ^ 0x1111111111111111ULL);
    das::Rng pieceRng(cfg.seed ^ 0x2222222222222222ULL);
    std::uniform_int_distribution<size_t> tbDist(0, tb.size() - 1);
    das::PlacementList pl1, pl2;
    uint16_t rows0[das::BOARD_ROWS], rows1[das::BOARD_ROWS], rows2[das::BOARD_ROWS],
        scratch2[das::BOARD_ROWS];

    int attempts = 0;
    const int maxAttemptsA = std::max(100000, wantA * 20);
    while (static_cast<int>(picks[ST_A].size()) < wantA && attempts < maxAttemptsA) {
      ++attempts;
      tryAdd(ST_A, tb.keys()[tbDist(rng)], pieceRng.sampleOpeningPiece(tb.rngMode()));
    }

    int attemptsB = 0;
    const int maxAttemptsB = std::max(500000, (wantBtb2 + wantBdm) * 40);
    while ((static_cast<int>(picks[ST_BTB2].size()) < wantBtb2
            || static_cast<int>(picks[ST_BDM].size()) < wantBdm)
           && attemptsB < maxAttemptsB) {
      ++attemptsB;
      const das::BoardKey k0 = tb.keys()[tbDist(rng)];
      if (!das::decodeAndValidateBoardKey(k0, rows0))
        continue;
      const das::Board20 b0 = das::Board20::fromRows(rows0);
      const int c0 = pieceRng.sampleOpeningPiece(tb.rngMode());
      const int n0 = pieceRng.sampleNextPiece(tb.rngMode(), c0);
      das::findPlacements(b0, c0, tb.gravity(), pl1, tb.inputSpeed());
      if (pl1.count == 0)
        continue;
      int addedFromParent = 0;
      const int startM = static_cast<int>(rng() % static_cast<uint64_t>(pl1.count));
      for (int off = 0; off < pl1.count && addedFromParent < 3; ++off) {
        const das::CompactPlacement &p1 = pl1.data[(startM + off) % pl1.count];
        const uint8_t lc1 = das::applyPlacement20(b0, c0, p1.rot, p1.x, p1.y, rows1);
        const int sr1 = (lc1 == 0) ? std::max(0, std::min<int>(b0.topNonEmptyRow, p1.y)) : 0;
        das::BoardKey k1{};
        if (!das::encodeBoardKey(rows1, k1, sr1) || tb.findId(k1) != das::INVALID_BOARD_ID)
          continue;
        const das::Board20 b1 = das::Board20::fromRows(rows1);
        const bool hasTb2 = hasAnyPly2TbHit(b1, k1, n0, tb, pl2, scratch2);
        if (hasTb2) {
          if (static_cast<int>(picks[ST_BTB2].size()) < wantBtb2 && tryAdd(ST_BTB2, k1, n0)) {
            ++addedFromParent;
          }
          if (static_cast<int>(picks[ST_BDM].size()) < wantBdm && pl2.count > 0) {
            const int m2 = static_cast<int>(rng() % static_cast<uint64_t>(pl2.count));
            const das::CompactPlacement &p2 = pl2.data[m2];
            const uint8_t lc2 = das::applyPlacement20(b1, n0, p2.rot, p2.x, p2.y, rows2);
            const int sr2 = (lc2 == 0) ? std::max(0, std::min<int>(b1.topNonEmptyRow, p2.y)) : 0;
            das::BoardKey k2{};
            if (das::encodeBoardKey(rows2, k2, sr2) && tb.findId(k2) == das::INVALID_BOARD_ID) {
              const int n2 = pieceRng.sampleNextPiece(tb.rngMode(), n0);
              if (tryAdd(ST_BDM, k2, n2))
                ++addedFromParent;
            }
          }
        } else if (static_cast<int>(picks[ST_BDM].size()) < wantBdm && tryAdd(ST_BDM, k1, n0)) {
          ++addedFromParent;
        }
      }
    }
  }
  fprintf(stderr, "Collected A=%zu B_tb2=%zu B_dm=%zu in %.2fs\n", picks[ST_A].size(),
          picks[ST_BTB2].size(), picks[ST_BDM].size(), secSince(tCollect));

  // 1b. Collect C validation from strictly disjoint rollout seeds FIRST (zero game-trajectory
  // overlap with C train), then collect C train + height-stratified D train.
  if (needVal > 0) {
    std::vector<RawBoardPick> valCRaw, unusedD;
    collectCrisisAndDanger(tb, nn, cfg, /*seedSalt=*/0x9E3779B97F4A7C15ULL, needVal, 0, pool,
                           valCRaw, unusedD);
    int addedValC = 0;
    for (const auto &p : valCRaw) {
      if (addedValC >= needVal)
        break;
      if (usedKeys.insert(p.key).second) {
        valSamples.push_back({p.key, ST_C});
        ++addedValC;
      }
    }
  }
  if (cfg.nC > 0 || cfg.nD > 0) {
    const auto tCD = Clock::now();
    std::vector<RawBoardPick> rawC, rawD;
    collectCrisisAndDanger(tb, nn, cfg, /*seedSalt=*/0x3333333333333333ULL, cfg.nC, cfg.nD, pool,
                           rawC, rawD);
    for (const auto &p : rawC) {
      if (static_cast<int>(picks[ST_C].size()) >= cfg.nC)
        break;
      tryAdd(ST_C, p.key, p.curPiece);
    }
    int bandCounts[NUM_DANGER_BANDS] = {};
    const int bandCap = (cfg.nD + NUM_DANGER_BANDS - 1) / NUM_DANGER_BANDS;
    uint16_t dRows[das::BOARD_ROWS];
    std::vector<RawBoardPick> overflowD;
    // Pass 1: enforce balanced 25% quota per height band (H12-14, H15-16, H17-18, H19-20).
    for (const auto &p : rawD) {
      if (static_cast<int>(picks[ST_D].size()) >= cfg.nD)
        break;
      if (!das::decodeAndValidateBoardKey(p.key, dRows))
        continue;
      const int db = dangerBandOfHeight(boardHeight(das::Board20::fromRows(dRows)));
      if (db < 0)
        continue;
      if (bandCounts[db] >= bandCap) {
        overflowD.push_back(p);
        continue;
      }
      if (tryAdd(ST_D, p.key, p.curPiece)) {
        ++bandCounts[db];
      }
    }
    // Pass 2: backfill any remaining slots if a band underfilled.
    for (const auto &p : overflowD) {
      if (static_cast<int>(picks[ST_D].size()) >= cfg.nD)
        break;
      if (tryAdd(ST_D, p.key, p.curPiece) && das::decodeAndValidateBoardKey(p.key, dRows)) {
        const int db = dangerBandOfHeight(boardHeight(das::Board20::fromRows(dRows)));
        if (db >= 0)
          ++bandCounts[db];
      }
    }
    fprintf(stderr,
            "Collected C=%zu/%d D=%zu/%d (H12-14:%d H15-16:%d H17-18:%d H19-20:%d) in %.2fs\n",
            picks[ST_C].size(), cfg.nC, picks[ST_D].size(), cfg.nD, bandCounts[0], bandCounts[1],
            bandCounts[2], bandCounts[3], secSince(tCD));
  }

  // Split A, B_tb2, B_dm into val + train (C val already came from disjoint seeds above).
  std::vector<TrainSample> trainSamples;
  const int trainTargets[ST_COUNT] = {cfg.nA, cfg.nBtb2, cfg.nBdm, cfg.nC, cfg.nD};
  for (int s = 0; s < ST_COUNT; ++s) {
    const int vCount = (s < ST_C) ? std::min(needVal, static_cast<int>(picks[s].size())) : 0;
    for (int i = 0; i < vCount; ++i) {
      valSamples.push_back({picks[s][static_cast<size_t>(i)].key, s});
    }
    const int tEnd = std::min(static_cast<int>(picks[s].size()), vCount + trainTargets[s]);
    const int mForS = (s == ST_D) ? cfg.mDanger : cfg.mMain;
    for (int i = vCount; i < tEnd; ++i) {
      trainSamples.push_back({picks[s][static_cast<size_t>(i)].key, s,
                              picks[s][static_cast<size_t>(i)].curPiece, mForS});
    }
  }
  {
    std::mt19937_64 shufRng(cfg.seed ^ 0x5555555555555555ULL);
    std::shuffle(trainSamples.begin(), trainSamples.end(), shufRng);
    std::shuffle(valSamples.begin(), valSamples.end(), shufRng);
  }
  fprintf(stderr,
          "Final pools: train=%zu single-piece samples, val=%zu 7-piece boards (%zu pairs)\n",
          trainSamples.size(), valSamples.size(), valSamples.size() * das::NUM_PIECES);

  // ---------- Stage 2: Multithreaded train playout labeling (interrupt-safe) ----------
  std::vector<TrainResult> trainRes(trainSamples.size());
  std::vector<uint8_t> trainDone(trainSamples.size(), 0);
  bool interrupted = false;
  {
    const auto tLab = Clock::now();
    std::atomic<size_t> nextIdx{0};
    std::atomic<size_t> doneCount{0};
    std::atomic<size_t> pieceCapEps{0};
    const size_t total = trainSamples.size();
    const size_t reportStep = std::max<size_t>(1, total / 20);

    pool.run([&](int) {
      uint16_t rows[das::BOARD_ROWS];
      W2EvalScratch sc;
      while (!gStopRequested) {
        const size_t idx = nextIdx.fetch_add(1, std::memory_order_relaxed);
        if (idx >= total)
          break;
        const TrainSample &ts = trainSamples[idx];
        if (!das::decodeAndValidateBoardKey(ts.key, rows))
          continue;

        double sum = 0.0, sumSq = 0.0;
        int surv = 0, tbBoot = 0, capped = 0;
        for (int e = 0; e < ts.plays; ++e) {
          const uint64_t epSeed =
              cfg.seed + idx * 1315423911ULL + static_cast<uint64_t>(e) * 2654435761ULL;
          das::Rng r0(epSeed ^ 0xA5A5A5A5ULL);
          const int nextPiece = r0.sampleNextPiece(tb.rngMode(), ts.curPiece);
          const auto st = runNbPlayoutEpisode(rows, ts.curPiece, nextPiece, epSeed, cfg.targetLines,
                                              cfg.maxPieces, tb.gamma(), tb.discountMode(),
                                              tb.gravity(), tb.rngMode(), tb.inputSpeed(), &tb, &nn,
                                              cfg.margin, &tb, &nn, sc, cfg.checkPly1Nn);
          sum += st.discountedReturn;
          sumSq += st.discountedReturn * st.discountedReturn;
          if (st.survived)
            ++surv;
          if (st.tbBootstrapped)
            ++tbBoot;
          if (st.pieceCapped)
            ++capped;
        }
        const double mean = sum / static_cast<double>(ts.plays);
        const double var = (ts.plays > 1)
                               ? std::max(0.0, (sumSq - static_cast<double>(ts.plays) * mean * mean)
                                                   / static_cast<double>(ts.plays - 1))
                               : 0.0;
        trainRes[idx].meanRet = mean;
        trainRes[idx].se = std::sqrt(var / static_cast<double>(ts.plays));
        trainRes[idx].survPct = 100.0 * static_cast<double>(surv) / static_cast<double>(ts.plays);
        trainRes[idx].tbBootPct =
            100.0 * static_cast<double>(tbBoot) / static_cast<double>(ts.plays);
        trainDone[idx] = 1;
        if (capped > 0)
          pieceCapEps.fetch_add(static_cast<size_t>(capped), std::memory_order_relaxed);

        const size_t done = doneCount.fetch_add(1, std::memory_order_relaxed) + 1;
        if (done % reportStep == 0 || done == total) {
          const double el = secSince(tLab);
          const double eta =
              (done > 0) ? (el * static_cast<double>(total - done) / static_cast<double>(done))
                         : 0.0;
          fprintf(stderr, "[train-label] %zu/%zu (%.1f%%) — elapsed %.1fs, ETA %.1fs\n", done,
                  total, 100.0 * static_cast<double>(done) / static_cast<double>(total), el, eta);
        }
      }
    });
    interrupted = (gStopRequested != 0);

    double sumRet[ST_COUNT] = {}, sumSe[ST_COUNT] = {}, sumSurv[ST_COUNT] = {},
           sumBoot[ST_COUNT] = {};
    int cnt[ST_COUNT] = {};
    for (size_t i = 0; i < total; ++i) {
      if (!trainDone[i])
        continue;
      const int s = trainSamples[i].stratum;
      sumRet[s] += trainRes[i].meanRet;
      sumSe[s] += trainRes[i].se;
      sumSurv[s] += trainRes[i].survPct;
      sumBoot[s] += trainRes[i].tbBootPct;
      ++cnt[s];
    }
    fprintf(stderr, "Train labeling %s in %.1fs (pieceCappedEps=%zu):\n",
            interrupted ? "INTERRUPTED (saving completed rows)" : "done", secSince(tLab),
            pieceCapEps.load());
    for (int s = 0; s < ST_COUNT; ++s) {
      if (cnt[s] == 0)
        continue;
      fprintf(stderr, "  %-10s n=%6d meanRet=%.4f avgSE=%.4f surv=%.1f%% tbBoot=%.1f%%\n",
              stratumName(s), cnt[s], sumRet[s] / cnt[s], sumSe[s] / cnt[s], sumSurv[s] / cnt[s],
              sumBoot[s] / cnt[s]);
    }
  }

  // Persist train labels atomically (including partial results on SIGINT/SIGTERM).
  size_t savedTrainRows = 0;
  {
    const bool ok = atomicWriteFile(cfg.outPath, [&](std::ofstream &out) {
      out << "stratum\tkey_hex\tcur_piece\tmean_return_teq\tse\tsurv_pct\ttb_boot_pct\tplays\n";
      if (!writeProvenanceLine(out, "nb_ppi_train", tb.level(), tb.inputSpeed(), tb.rngMode(),
                               tb.gamma(), tb.discountMode(), cfg.targetLines, cfg.margin, cfg.seed,
                               cfg.tbPath, cfg.nnPath)) {
        return false;
      }
      char line[256];
      for (size_t i = 0; i < trainSamples.size(); ++i) {
        if (!trainDone[i])
          continue;
        const auto &ts = trainSamples[i];
        const auto &tr = trainRes[i];
        std::snprintf(line, sizeof(line), "%s\t%s\t%d\t%.6f\t%.6f\t%.2f\t%.2f\t%d\n",
                      stratumName(ts.stratum), formatHexBoardKey(ts.key).c_str(), ts.curPiece,
                      tr.meanRet, tr.se, tr.survPct, tr.tbBootPct, ts.plays);
        out << line;
        ++savedTrainRows;
      }
      return out.good();
    });
    if (!ok) {
      fprintf(stderr, "Error writing train labels to %s\n", cfg.outPath.c_str());
      return 1;
    }
    fprintf(stderr, "Saved train labels -> %s (%zu rows)\n", cfg.outPath.c_str(), savedTrainRows);
  }
  if (interrupted) {
    return 130;
  }

  // ---------- Stage 3: Disjoint 7-piece validation labeling ----------
  if (!cfg.valOutPath.empty() && !valSamples.empty()) {
    const auto tVal = Clock::now();
    std::vector<ValResult> valRes(valSamples.size());
    std::vector<uint8_t> valDone(valSamples.size(), 0);
    std::atomic<size_t> nextIdx{0};
    std::atomic<size_t> doneCount{0};
    const size_t total = valSamples.size();
    const size_t reportStep = std::max<size_t>(1, total / 10);

    pool.run([&](int) {
      uint16_t rows[das::BOARD_ROWS];
      W2EvalScratch sc;
      while (!gStopRequested) {
        const size_t idx = nextIdx.fetch_add(1, std::memory_order_relaxed);
        if (idx >= total)
          break;
        const ValSample &vs = valSamples[idx];
        if (!das::decodeAndValidateBoardKey(vs.key, rows))
          continue;
        int survAll = 0;
        for (int c = 0; c < das::NUM_PIECES; ++c) {
          double sum = 0.0, sumSq = 0.0;
          for (int e = 0; e < cfg.mVal; ++e) {
            const uint64_t epSeed = (cfg.seed ^ 0x6666666666666666ULL)
                                    + idx * 1000003ULL
                                    + static_cast<uint64_t>(c) * 10007ULL
                                    + static_cast<uint64_t>(e) * 2654435761ULL;
            das::Rng r0(epSeed ^ 0xA5A5A5A5ULL);
            const int nextPiece = r0.sampleNextPiece(tb.rngMode(), c);
            const auto st = runNbPlayoutEpisode(rows, c, nextPiece, epSeed, cfg.targetLines,
                                                cfg.maxPieces, tb.gamma(), tb.discountMode(),
                                                tb.gravity(), tb.rngMode(), tb.inputSpeed(), &tb,
                                                &nn, cfg.margin, &tb, &nn, sc, cfg.checkPly1Nn);
            sum += st.discountedReturn;
            sumSq += st.discountedReturn * st.discountedReturn;
            if (st.survived)
              ++survAll;
          }
          const double mean = sum / static_cast<double>(cfg.mVal);
          const double var =
              (cfg.mVal > 1) ? std::max(0.0, (sumSq - static_cast<double>(cfg.mVal) * mean * mean)
                                                 / static_cast<double>(cfg.mVal - 1))
                             : 0.0;
          valRes[idx].meanRet[c] = mean;
          valRes[idx].se[c] = std::sqrt(var / static_cast<double>(cfg.mVal));
        }
        valRes[idx].survPct =
            100.0 * static_cast<double>(survAll) / static_cast<double>(das::NUM_PIECES * cfg.mVal);
        valDone[idx] = 1;
        const size_t done = doneCount.fetch_add(1, std::memory_order_relaxed) + 1;
        if (done % reportStep == 0 || done == total) {
          const double el = secSince(tVal);
          const double eta =
              (done > 0) ? (el * static_cast<double>(total - done) / static_cast<double>(done))
                         : 0.0;
          fprintf(stderr, "[val-label] %zu/%zu (%.1f%%) — elapsed %.1fs, ETA %.1fs\n", done, total,
                  100.0 * static_cast<double>(done) / static_cast<double>(total), el, eta);
        }
      }
    });

    size_t savedVal = 0;
    const bool ok = atomicWriteFile(cfg.valOutPath, [&](std::ofstream &out) {
      out << "stratum\tkey_hex\tv0\tv1\tv2\tv3\tv4\tv5\tv6\tsurv_pct\tplays_per_piece\n";
      if (!writeProvenanceLine(out, "nb_ppi_val7", tb.level(), tb.inputSpeed(), tb.rngMode(),
                               tb.gamma(), tb.discountMode(), cfg.targetLines, cfg.margin, cfg.seed,
                               cfg.tbPath, cfg.nnPath)) {
        return false;
      }
      char line[384];
      for (size_t i = 0; i < valSamples.size(); ++i) {
        if (!valDone[i])
          continue;
        const auto &vs = valSamples[i];
        const auto &vr = valRes[i];
        std::snprintf(line, sizeof(line),
                      "%s\t%s\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\t%.6f\t%.2f\t%d\n",
                      stratumName(vs.stratum), formatHexBoardKey(vs.key).c_str(), vr.meanRet[0],
                      vr.meanRet[1], vr.meanRet[2], vr.meanRet[3], vr.meanRet[4], vr.meanRet[5],
                      vr.meanRet[6], vr.survPct, cfg.mVal);
        out << line;
        ++savedVal;
      }
      return out.good();
    });
    if (!ok) {
      fprintf(stderr, "Error writing val labels to %s\n", cfg.valOutPath.c_str());
      return 1;
    }
    fprintf(stderr, "Saved 7-piece val labels -> %s (%zu boards in %.1fs)\n",
            cfg.valOutPath.c_str(), savedVal, secSince(tVal));
    if (gStopRequested)
      return 130;
  }

  // ---------- Stage 4: Scale-consistent walker imitation rank groups ----------
  // Preserves sibling move ordering without mixing TB-grounded and ungrounded NN scales in the
  // same Boltzmann group: when TB/TB2-grounded moves exist, rank strictly among grounded siblings;
  // when allOut, rank strictly among 2-ply NN siblings. Excludes held-out Dig Suite children.
  if (!cfg.rankOutPath.empty() && cfg.rankGroups > 0 && !trainSamples.empty()) {
    const auto tRank = Clock::now();
    const size_t nScan =
        std::min<size_t>(trainSamples.size(), static_cast<size_t>(cfg.rankGroups) * 2);
    std::vector<RankGroupOut> groups(nScan);
    std::atomic<size_t> nextG{0};
    std::atomic<size_t> validGroups{0};
    std::atomic<size_t> groundedGroups{0}, allOutGroups{0};

    pool.run([&](int) {
      uint16_t rows[das::BOARD_ROWS];
      W2EvalScratch sc;
      std::vector<int> order;
      order.reserve(das::MAX_PLACEMENTS);

      while (!gStopRequested) {
        if (validGroups.load(std::memory_order_relaxed) >= static_cast<size_t>(cfg.rankGroups))
          break;
        const size_t idx = nextG.fetch_add(1, std::memory_order_relaxed);
        if (idx >= nScan)
          break;
        const TrainSample &ts = trainSamples[idx];
        if (!das::decodeAndValidateBoardKey(ts.key, rows))
          continue;

        const uint64_t rSeed = (cfg.seed ^ 0x7777777777777777ULL) + idx * 1000003ULL;
        das::Rng pieceRng(rSeed);
        const int curP = ts.curPiece;
        const int nextP = pieceRng.sampleNextPiece(tb.rngMode(), curP);

        const das::Board20 b = das::Board20::fromRows(rows);
        evaluateW2Candidates(b, curP, nextP, tb, nn, cfg.margin,
                             /*scoreUngroundedPly1Nn=*/cfg.checkPly1Nn,
                             /*scoreAllForRank=*/false, sc);
        const W2MoveEvalResult &ev = sc.res;
        if (!ev.found || ev.count < 2)
          continue;

        order.clear();
        for (int m = 0; m < ev.count; ++m) {
          const auto &c = ev.cands[m];
          if (!c.fitsKey || !std::isfinite(c.qVal))
            continue;
          if (!excludedKeys.empty() && excludedKeys.count(c.key) != 0)
            continue;
          if (ev.anyGrounded && !(c.inTb || c.hasTb2))
            continue;
          order.push_back(m);
        }
        if (order.size() < 2)
          continue;
        std::sort(order.begin(), order.end(),
                  [&](int a, int bIdx) { return ev.cands[a].qVal > ev.cands[bIdx].qVal; });

        const int keepK = std::min<int>(cfg.rankTopK, static_cast<int>(order.size()));
        RankGroupOut &g = groups[idx];
        g.rootKey = ts.key;
        g.curPiece = curP;
        g.nextPiece = nextP;
        g.cands.reserve(static_cast<size_t>(keepK + 1));
        for (int k = 0; k < keepK; ++k) {
          const auto &c = ev.cands[order[static_cast<size_t>(k)]];
          g.cands.push_back({c.key, c.lc, c.qVal});
        }
        if (static_cast<int>(order.size()) > keepK) {
          const size_t tailIdx =
              static_cast<size_t>(keepK)
              + (rSeed % static_cast<size_t>(order.size() - static_cast<size_t>(keepK)));
          const auto &c = ev.cands[order[tailIdx]];
          g.cands.push_back({c.key, c.lc, c.qVal});
        }
        validGroups.fetch_add(1, std::memory_order_relaxed);
        if (ev.anyGrounded)
          groundedGroups.fetch_add(1, std::memory_order_relaxed);
        else
          allOutGroups.fetch_add(1, std::memory_order_relaxed);
      }
    });

    size_t writtenGroups = 0;
    const bool ok = atomicWriteFile(cfg.rankOutPath, [&](std::ofstream &out) {
      out << "root_key\tcur_piece\tnext_piece\tcand_idx\tchild_key\tlc\ttrue_q\n";
      if (!writeProvenanceLine(out, "nb_ppi_rank", tb.level(), tb.inputSpeed(), tb.rngMode(),
                               tb.gamma(), tb.discountMode(), cfg.targetLines, cfg.margin, cfg.seed,
                               cfg.tbPath, cfg.nnPath)) {
        return false;
      }
      char line[256];
      for (const auto &g : groups) {
        if (g.cands.size() < 2)
          continue;
        if (writtenGroups >= static_cast<size_t>(cfg.rankGroups))
          break;
        const std::string rHex = formatHexBoardKey(g.rootKey);
        for (size_t k = 0; k < g.cands.size(); ++k) {
          std::snprintf(line, sizeof(line), "%s\t%d\t%d\t%zu\t%s\t%u\t%.6f\n", rHex.c_str(),
                        g.curPiece, g.nextPiece, k, formatHexBoardKey(g.cands[k].childKey).c_str(),
                        static_cast<unsigned>(g.cands[k].lc), g.cands[k].trueQ);
          out << line;
        }
        ++writtenGroups;
      }
      return out.good();
    });
    if (!ok) {
      fprintf(stderr, "Error writing rank groups to %s\n", cfg.rankOutPath.c_str());
      return 1;
    }
    fprintf(stderr, "Saved %zu imitation rank groups (grounded=%zu allOut=%zu) -> %s in %.2fs\n",
            writtenGroups, groundedGroups.load(), allOutGroups.load(), cfg.rankOutPath.c_str(),
            secSince(tRank));
    if (gStopRequested)
      return 130;
  }

  fprintf(stderr, "DONE nb_playout_labeler total=%.1fs\n", secSince(tStart));
  return 0;
}
