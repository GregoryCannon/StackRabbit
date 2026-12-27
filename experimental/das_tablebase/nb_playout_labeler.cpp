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
#include <sstream>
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

enum Stratum {
  ST_A = 0,
  ST_BTB2 = 1,
  ST_BDM = 2,
  ST_C = 3,
  ST_D = 4,
  ST_NONFITS = 5,
  ST_COUNT = 6,
};

const char *stratumName(int s) noexcept {
  static const char *kNames[ST_COUNT] = {"A_intb",   "B_tb2",    "B_dm",
                                         "C_crisis", "D_danger", "E_nonfits"};
  return (s >= 0 && s < ST_COUNT) ? kNames[s] : "unknown";
}

bool parseStratumName(std::string_view name, int &outStratum) noexcept {
  for (int s = 0; s < ST_COUNT; ++s) {
    if (name == stratumName(s)) {
      outStratum = s;
      return true;
    }
  }
  return false;
}

std::string formatGammaTag(double g) {
  // Format gamma in (0, 1] as 5-digit fixed integer (e.g. 0.950 -> "09500", 0.9625 -> "09625").
  const long long scaled = std::llround(g * 10000.0);
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%05lld", scaled);
  return std::string(buf);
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
  std::string outDir;
  std::string relabelTrainPath;
  std::string relabelValPath;
  std::vector<double> evalGammas;
  int nA = 10000;
  int nBtb2 = 10000;
  int nBdm = 25000;
  int nC = 15000;
  int nD = 10000;
  int nNonFits = 0;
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
  bool hasValPerStratumFlag = false;
  bool hasMMainFlag = false;
  bool hasMDangerFlag = false;
  bool hasMValFlag = false;
  bool hasRankFlag = false;
  bool hasSampleCountFlag = false;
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

struct RawBoard25Hash {
  size_t operator()(const das::RawBoard25 &rb) const noexcept {
    return static_cast<size_t>(das::hashRawBoard25(rb));
  }
};

struct RawBoardPick {
  das::BoardKey key{};
  int curPiece = 0;
};

struct RawNonFitsPick {
  das::RawBoard25 board{};
  int curPiece = 0;
  int bucket = 0;
};

struct TrainSample {
  das::BoardKey key{};
  das::RawBoard25 rawBoard{};
  bool useRawKey = false;
  int stratum = ST_A;
  int curPiece = 0;
  int plays = 6;
};

inline bool decodeTrainSampleRows(const TrainSample &ts,
                                  uint16_t outRows[das::BOARD_ROWS]) noexcept {
  if (ts.useRawKey) {
    return das::decodeAndValidateRawBoard25(ts.rawBoard, outRows);
  }
  return das::decodeAndValidateBoardKey(ts.key, outRows);
}

inline std::string formatTrainSampleHex(const TrainSample &ts) {
  if (ts.useRawKey) {
    return das::formatHexRawBoard25(ts.rawBoard);
  }
  return das::nb_ppi::formatHexBoardKey(ts.key);
}

inline bool parseTrainSampleHex(const std::string &hex, das::BoardKey &outKey,
                                das::RawBoard25 &outRaw, bool &outUseRaw) noexcept {
  outKey = das::EMPTY_KEY;
  outRaw = das::RawBoard25{};
  if (hex.size() == 32) {
    outUseRaw = false;
    return das::nb_ppi::parseHexBoardKey(hex, outKey) && das::isValidBoardKey(outKey);
  }
  if (hex.size() == 50) {
    outUseRaw = true;
    return das::parseHexRawBoard25(hex, outRaw) && das::isValidRawBoard25(outRaw);
  }
  return false;
}

struct TrainResult {
  double meanRet[das::nb_ppi::MAX_EVAL_GAMMAS] = {};
  double se[das::nb_ppi::MAX_EVAL_GAMMAS] = {};
  double survPct = 0.0;
  double tbBootPct[das::nb_ppi::MAX_EVAL_GAMMAS] = {};
};

struct ValSample {
  das::BoardKey key{};
  int stratum = ST_A;
};

struct ValResult {
  double meanRet[das::nb_ppi::MAX_EVAL_GAMMAS][das::NUM_PIECES] = {};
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
  fprintf(
      f,
      "Usage: %s --tb=TB --nn=NN (--out=TRAIN.tsv | --eval-gammas=G1,.. --out-dir=DIR) [options]\n"
      "  --tb=PATH              SRTBV003 tablebase\n"
      "  --nn=PATH              SRNNV001 NNUE\n"
      "  --exclude-dig=PATH     Optional SRDIG002 held-out Dig Suite to exclude\n"
      "  --out=PATH             Train labels TSV (single-gamma mode)\n"
      "  --val-out=PATH         Optional disjoint 7-piece val labels TSV (single-gamma mode)\n"
      "  --rank-out=PATH        Optional walker imitation rank groups TSV (single-gamma mode)\n"
      "  --eval-gammas=G1,G2..  Multi-gamma list in (0,1] (max 8); requires --out-dir, mutually\n"
      "                         exclusive with --out/--val-out/--rank-out; cross-gamma slots\n"
      "                         automatically run strictly unbootstrapped; in fresh mode emits\n"
      "                         val_g*.tsv whenever --val-per-stratum > 0 (default 200)\n"
      "  --out-dir=DIR          Output directory for multi-gamma train_g*.tsv / val_g*.tsv\n"
      "  --relabel-train=PATH   Relabel curated (stratum,key,curPiece,plays) from prior train TSV\n"
      "                         (preserves per-row plays; rejects --m-main/--m-danger/--rank-out)\n"
      "  --relabel-val=PATH     Relabel curated 7-piece val boards from prior val7 TSV (uses "
      "--m-val)\n"
      "  --n-a=N --n-btb2=N --n-bdm=N --n-c=N --n-d=N  Train counts (10k/10k/25k/15k/10k)\n"
      "  --n-nonfits=N          Optional !fitsKey (>=10-hole) train supplement count (default 0;\n"
      "                         emits 50-char RawBoard25 hex, labeled with --m-danger plays)\n"
      "  --val-per-stratum=N    Disjoint 7-piece val boards per stratum A/B_tb2/B_dm/C (200)\n"
      "  --m-main=N             Playouts per (board,piece) for A/B/C (default 6)\n"
      "  --m-danger=N           Playouts per (board,piece) for D danger & E_nonfits (default 10)\n"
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

// Collects realistic !fitsKey (>= 10-hole) boards balanced across 5 sub-buckets:
//   B0: 1 vertical hole run, 10..15 holes, maxH <= 13 (playable covered wells)
//   B1: 1 vertical hole run, 10..15 holes, maxH in 14..20 (tall/dangerous covered wells)
//   B2: 2..3 vertical hole runs, 10..15 holes
//   B3: 4..8 vertical hole runs, 10..16 holes (messy multi-run digouts)
//   B4: remaining !fitsKey boards (9+ vertical hole runs, 16+ holes w/ 1-3 runs, or 17+ holes)
constexpr int NUM_NONFITS_BUCKETS = 5;

int classifyNonFitsBucket(int totalHoles, int holeRuns, int maxH) noexcept {
  if (totalHoles <= das::KEY_MAX_HOLES || maxH < 4 || maxH > 20) {
    return -1;
  }
  if (holeRuns == 1 && totalHoles <= 15) {
    return (maxH <= 13) ? 0 : 1;
  }
  if (holeRuns >= 2 && holeRuns <= 3 && totalHoles <= 15) {
    return 2;
  }
  if (holeRuns >= 4 && holeRuns <= 8 && totalHoles <= 16) {
    return 3;
  }
  return 4;
}

void collectNonFitsBoards(const das::nb_ppi::BloomNbTablebase &tb, const das::TinyDasNet &nn,
                          const Config &cfg, uint64_t seedSalt, int wantTotal,
                          const std::unordered_set<das::RawBoard25, RawBoard25Hash> &excludedRaw,
                          das::detail::PersistentWorkerPool &pool,
                          std::vector<RawNonFitsPick> &outPicks,
                          int outBucketCounts[NUM_NONFITS_BUCKETS]) {
  for (int b = 0; b < NUM_NONFITS_BUCKETS; ++b) {
    outBucketCounts[b] = 0;
  }
  if (wantTotal <= 0) {
    return;
  }
  // Target mix: 20% B0 (playable covered wells), 20% B1 (tall covered wells),
  // 20% B2 (2-3 runs), 25% B3 (4-8 runs), 15% B4 (severe garbage).
  const int bucketTarget[NUM_NONFITS_BUCKETS] = {
      (wantTotal * 20) / 100,
      (wantTotal * 20) / 100,
      (wantTotal * 20) / 100,
      (wantTotal * 25) / 100,
      wantTotal - ((wantTotal * 20) / 100) * 3 - (wantTotal * 25) / 100,
  };
  const int nT = cfg.threads;
  std::vector<std::vector<RawNonFitsPick>> localBuckets[NUM_NONFITS_BUCKETS];
  int perThreadCap[NUM_NONFITS_BUCKETS];
  int perThreadTotalCap = 0;
  for (int b = 0; b < NUM_NONFITS_BUCKETS; ++b) {
    localBuckets[b].resize(static_cast<size_t>(nT));
    perThreadCap[b] = std::max(8, (bucketTarget[b] * 3 / 2 + nT - 1) / nT);
    perThreadTotalCap += perThreadCap[b];
  }

  std::atomic<int> gamesDoneAtomic{0};
  const int maxGamesPerThread = std::max(800, wantTotal / std::max(1, nT) * 4);
  const int totalGameBudget = maxGamesPerThread * std::max(1, nT);
  const int logStep = std::max(100, totalGameBudget / 10);

  pool.run([&](int tid) {
    std::mt19937_64 rng(
        cfg.seed ^ seedSalt ^ (static_cast<uint64_t>(tid + 1) * 0x517CC1B727220A95ULL));
    das::Rng pieceRng(
        cfg.seed ^ (seedSalt * 3ULL) ^ (static_cast<uint64_t>(tid + 1) * 0x9E3779B97F4A7C15ULL));
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::unordered_set<das::RawBoard25, RawBoard25Hash> seenLocal;
    seenLocal.reserve(static_cast<size_t>(perThreadTotalCap) * 2U + 256U);
    das::PlacementList pl1;
    uint16_t afterRows[das::MAX_PLACEMENTS][das::BOARD_ROWS];
    uint8_t lc1[das::MAX_PLACEMENTS];
    const auto disc = das::StepDiscountTable20::make(tb.gamma(), tb.discountMode());

    auto threadFull = [&]() {
      for (int b = 0; b < NUM_NONFITS_BUCKETS; ++b) {
        if (static_cast<int>(localBuckets[b][static_cast<size_t>(tid)].size()) < perThreadCap[b]) {
          return false;
        }
      }
      return true;
    };

    for (int game = 0; game < maxGamesPerThread && !gStopRequested && !threadFull(); ++game) {
      // Mix clean-stack games (harvesting 1-run covered-well children!) with med/high-eps games.
      const int mode = game % 4; // 0: low-eps clean, 1: med-eps, 2: high-eps, 3: tall-stack builder
      const double eps = (mode == 0) ? 0.06 : (mode == 1 ? 0.22 : (mode == 2 ? 0.45 : 0.28));
      const bool highStackBuilder = (mode == 3);

      das::Board20 b = das::Board20::empty();
      int c = pieceRng.sampleOpeningPiece(tb.rngMode());
      int n = pieceRng.sampleNextPiece(tb.rngMode(), c);
      int lines = 0;
      int pickedInGame = 0;
      int lastPickStep = -10;

      for (int step = 0; step < 240 && lines < 120; ++step) {
        das::findPlacements(b, das::computeTuckSetupInfo(b), c, tb.gravity(), pl1, tb.inputSpeed());
        if (pl1.count == 0) {
          break;
        }
        // Scan all legal child placements to catch both naturally-played messy boards and
        // 1-piece covered-well overhangs (B0/B1) that rarely get picked greedily.
        for (int m = 0; m < pl1.count; ++m) {
          const auto &p = pl1.data[m];
          lc1[m] = das::applyPlacement20(b, c, p.rot, p.x, p.y, afterRows[m]);
          if (step >= 16 && pickedInGame < 6 && (step - lastPickStep) >= 3) {
            int totalHoles = 0, maxH = 0;
            const int runs = das::countVerticalHoleRuns(afterRows[m], totalHoles, maxH);
            const int bIdx = classifyNonFitsBucket(totalHoles, runs, maxH);
            if (bIdx >= 0
                && static_cast<int>(localBuckets[bIdx][static_cast<size_t>(tid)].size())
                       < perThreadCap[bIdx]) {
              const das::RawBoard25 rb = das::encodeRawBoard25(afterRows[m]);
              assert(das::isValidRawBoard25(rb));
              if (excludedRaw.count(rb) == 0 && seenLocal.insert(rb).second) {
                localBuckets[bIdx][static_cast<size_t>(tid)].push_back({rb, n, bIdx});
                ++pickedInGame;
                lastPickStep = step;
              }
            }
          }
        }

        int chosen = 0;
        if (highStackBuilder && u01(rng) < 0.72) {
          int bestSc = -1000000;
          for (int m = 0; m < pl1.count; ++m) {
            const das::Board20 nxt = das::Board20::fromRows(afterRows[m]);
            const int scVal = das::nb_ppi::boardHeight(nxt) * 4 - nxt.numHoles * 2 - lc1[m] * 8;
            if (scVal > bestSc) {
              bestSc = scVal;
              chosen = m;
            }
          }
        } else if (u01(rng) < eps) {
          chosen = static_cast<int>(rng() % static_cast<uint64_t>(pl1.count));
        } else {
          // Fast 1-ply NN step during harvest (exact W2 playout walker labels later).
          double bestQ = -1e30;
          for (int m = 0; m < pl1.count; ++m) {
            const double v = std::max(0.0, static_cast<double>(nn.evalPiece(afterRows[m], n)));
            const double q = das::REWARD_NORM_TETRIS[lc1[m]] + disc.f[lc1[m]] * v;
            if (q > bestQ) {
              bestQ = q;
              chosen = m;
            }
          }
        }
        lines += lc1[chosen];
        b = das::Board20::fromRows(afterRows[chosen]);
        c = n;
        n = pieceRng.sampleNextPiece(tb.rngMode(), c);
      }

      const int gd = gamesDoneAtomic.fetch_add(1, std::memory_order_relaxed) + 1;
      if (gd % logStep == 0) {
        fprintf(stderr, "  [nonfits-harvest] %d/%d games...\n", gd, totalGameBudget);
      }
    }
  });

  std::unordered_set<das::RawBoard25, RawBoard25Hash> seenGlobal;
  seenGlobal.reserve(static_cast<size_t>(wantTotal) * 2U + 1024U);
  std::vector<RawNonFitsPick> overflow;
  for (int bIdx = 0; bIdx < NUM_NONFITS_BUCKETS; ++bIdx) {
    for (int tid = 0; tid < nT; ++tid) {
      for (const auto &p : localBuckets[bIdx][static_cast<size_t>(tid)]) {
        if (!seenGlobal.insert(p.board).second) {
          continue;
        }
        if (outBucketCounts[bIdx] < bucketTarget[bIdx]) {
          outPicks.push_back(p);
          ++outBucketCounts[bIdx];
        } else {
          overflow.push_back(p);
        }
      }
    }
  }
  for (const auto &p : overflow) {
    if (static_cast<int>(outPicks.size()) >= wantTotal) {
      break;
    }
    outPicks.push_back(p);
    ++outBucketCounts[p.bucket];
  }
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
    } else if (tryPrefix(arg, "--out-dir=", val)) {
      if (!markUniqueFlag(seen, "--out-dir") || !parseNonEmptyPath(val, "--out-dir", cfg.outDir))
        return 1;
    } else if (tryPrefix(arg, "--relabel-train=", val)) {
      if (!markUniqueFlag(seen, "--relabel-train")
          || !parseNonEmptyPath(val, "--relabel-train", cfg.relabelTrainPath))
        return 1;
    } else if (tryPrefix(arg, "--relabel-val=", val)) {
      if (!markUniqueFlag(seen, "--relabel-val")
          || !parseNonEmptyPath(val, "--relabel-val", cfg.relabelValPath))
        return 1;
    } else if (tryPrefix(arg, "--eval-gammas=", val)) {
      if (!markUniqueFlag(seen, "--eval-gammas"))
        return 1;
      if (val.empty()) {
        fprintf(stderr, "Error: invalid --eval-gammas (empty)\n");
        return 1;
      }
      size_t pos = 0;
      while (pos <= val.size()) {
        const size_t comma = val.find(',', pos);
        const std::string_view tok =
            (comma == std::string_view::npos) ? val.substr(pos) : val.substr(pos, comma - pos);
        double gv = 0.0;
        if (!parseFlagDouble(tok, "--eval-gammas", 0.0, 1.0, /*strictMin=*/true, gv))
          return 1;
        for (double prev : cfg.evalGammas) {
          if (std::abs(prev - gv) <= 1e-9) {
            fprintf(stderr, "Error: duplicate gamma %.6f in --eval-gammas\n", gv);
            return 1;
          }
        }
        if (static_cast<int>(cfg.evalGammas.size()) >= das::nb_ppi::MAX_EVAL_GAMMAS) {
          fprintf(stderr, "Error: at most %d gammas allowed in --eval-gammas\n",
                  das::nb_ppi::MAX_EVAL_GAMMAS);
          return 1;
        }
        cfg.evalGammas.push_back(gv);
        if (comma == std::string_view::npos)
          break;
        pos = comma + 1;
      }
    } else if (tryPrefix(arg, "--n-a=", val)) {
      if (!markUniqueFlag(seen, "--n-a") || !parseFlagInt(val, "--n-a", 0, 10000000, cfg.nA))
        return 1;
      cfg.hasSampleCountFlag = true;
    } else if (tryPrefix(arg, "--n-btb2=", val)) {
      if (!markUniqueFlag(seen, "--n-btb2")
          || !parseFlagInt(val, "--n-btb2", 0, 10000000, cfg.nBtb2))
        return 1;
      cfg.hasSampleCountFlag = true;
    } else if (tryPrefix(arg, "--n-bdm=", val)) {
      if (!markUniqueFlag(seen, "--n-bdm") || !parseFlagInt(val, "--n-bdm", 0, 10000000, cfg.nBdm))
        return 1;
      cfg.hasSampleCountFlag = true;
    } else if (tryPrefix(arg, "--n-c=", val)) {
      if (!markUniqueFlag(seen, "--n-c") || !parseFlagInt(val, "--n-c", 0, 10000000, cfg.nC))
        return 1;
      cfg.hasSampleCountFlag = true;
    } else if (tryPrefix(arg, "--n-d=", val)) {
      if (!markUniqueFlag(seen, "--n-d") || !parseFlagInt(val, "--n-d", 0, 10000000, cfg.nD))
        return 1;
      cfg.hasSampleCountFlag = true;
    } else if (tryPrefix(arg, "--n-nonfits=", val)) {
      if (!markUniqueFlag(seen, "--n-nonfits")
          || !parseFlagInt(val, "--n-nonfits", 0, 10000000, cfg.nNonFits))
        return 1;
      cfg.hasSampleCountFlag = true;
    } else if (tryPrefix(arg, "--val-per-stratum=", val)) {
      if (!markUniqueFlag(seen, "--val-per-stratum")
          || !parseFlagInt(val, "--val-per-stratum", 0, 1000000, cfg.valPerStratum))
        return 1;
      cfg.hasValFlag = true;
      cfg.hasValPerStratumFlag = true;
    } else if (tryPrefix(arg, "--m-main=", val)) {
      if (!markUniqueFlag(seen, "--m-main") || !parseFlagInt(val, "--m-main", 1, 10000, cfg.mMain))
        return 1;
      cfg.hasMMainFlag = true;
    } else if (tryPrefix(arg, "--m-danger=", val)) {
      if (!markUniqueFlag(seen, "--m-danger")
          || !parseFlagInt(val, "--m-danger", 1, 10000, cfg.mDanger))
        return 1;
      cfg.hasMDangerFlag = true;
    } else if (tryPrefix(arg, "--m-val=", val)) {
      if (!markUniqueFlag(seen, "--m-val") || !parseFlagInt(val, "--m-val", 1, 10000, cfg.mVal))
        return 1;
      cfg.hasValFlag = true;
      cfg.hasMValFlag = true;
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

  const bool multiGammaMode = !cfg.evalGammas.empty() || !cfg.outDir.empty();
  const bool relabelMode = !cfg.relabelTrainPath.empty() || !cfg.relabelValPath.empty();

  if (cfg.tbPath.empty() || cfg.nnPath.empty()) {
    fprintf(stderr, "Error: --tb and --nn are required\n");
    return 1;
  }
  if (multiGammaMode) {
    if (cfg.evalGammas.empty() || cfg.outDir.empty()) {
      fprintf(stderr, "Error: --eval-gammas and --out-dir must be provided together\n");
      return 1;
    }
    if (!cfg.outPath.empty()
        || !cfg.valOutPath.empty()
        || !cfg.rankOutPath.empty()
        || cfg.hasRankFlag) {
      fprintf(stderr, "Error: --eval-gammas/--out-dir cannot be combined with "
                      "--out/--val-out/--rank-out/--rank-*\n");
      return 1;
    }
  } else {
    if (cfg.outPath.empty()) {
      fprintf(stderr, "Error: --out is required (or pass --eval-gammas and --out-dir)\n");
      return 1;
    }
  }
  if (relabelMode) {
    if (cfg.relabelTrainPath.empty()) {
      fprintf(stderr, "Error: --relabel-val requires --relabel-train\n");
      return 1;
    }
    if (cfg.hasSampleCountFlag
        || cfg.hasValPerStratumFlag
        || cfg.hasMMainFlag
        || cfg.hasMDangerFlag
        || !cfg.excludeDigPath.empty()
        || !cfg.rankOutPath.empty()
        || cfg.hasRankFlag) {
      fprintf(stderr, "Error: --relabel-train cannot be combined with --n-*, --val-per-stratum, "
                      "--m-main, --m-danger, --exclude-dig, or --rank-*\n");
      return 1;
    }
    if (!multiGammaMode && !cfg.relabelValPath.empty() && cfg.valOutPath.empty()) {
      fprintf(stderr, "Error: --relabel-val in single-gamma mode requires --val-out\n");
      return 1;
    }
    if (!multiGammaMode && cfg.relabelValPath.empty() && !cfg.valOutPath.empty()) {
      fprintf(stderr, "Error: --val-out with --relabel-train requires --relabel-val\n");
      return 1;
    }
  } else {
    if (cfg.nA + cfg.nBtb2 + cfg.nBdm + cfg.nC + cfg.nD + cfg.nNonFits == 0) {
      fprintf(stderr,
              "Error: at least one train stratum count (--n-a..--n-d, --n-nonfits) must be > 0\n");
      return 1;
    }
    if (!multiGammaMode) {
      if (cfg.hasValFlag && cfg.valOutPath.empty()) {
        fprintf(stderr, "Error: --val-per-stratum / --m-val require --val-out\n");
        return 1;
      }
      if (!cfg.valOutPath.empty() && cfg.valPerStratum <= 0) {
        fprintf(stderr, "Error: --val-out requires --val-per-stratum > 0\n");
        return 1;
      }
    }
  }
  if (cfg.hasRankFlag && cfg.rankOutPath.empty()) {
    fprintf(stderr, "Error: --rank-groups / --rank-topk require --rank-out\n");
    return 1;
  }
  if (!cfg.rankOutPath.empty() && cfg.rankGroups <= 0) {
    fprintf(stderr, "Error: --rank-out requires --rank-groups > 0\n");
    return 1;
  }

  // Resolve per-gamma output paths and verify uniqueness + writability up front.
  std::vector<std::string> trainOutPaths;
  std::vector<std::string> valOutPaths;
  const bool wantValOut =
      multiGammaMode ? (!cfg.relabelValPath.empty() || (!relabelMode && cfg.valPerStratum > 0))
                     : !cfg.valOutPath.empty();
  if (cfg.hasMValFlag && !wantValOut) {
    fprintf(stderr, "Error: --m-val was passed but no validation output is active\n");
    return 1;
  }
  auto sameCanonicalPath = [](const std::string &a, const std::string &b) {
    if (a.empty() || b.empty())
      return false;
    std::error_code ec1, ec2;
    const auto pa = std::filesystem::weakly_canonical(a, ec1);
    const auto pb = std::filesystem::weakly_canonical(b, ec2);
    return (!ec1 && !ec2) ? (pa == pb) : (a == b);
  };
  auto checkNoRelabelOverwrite = [&](const std::string &outP) -> bool {
    if (sameCanonicalPath(outP, cfg.relabelTrainPath)
        || sameCanonicalPath(outP, cfg.relabelValPath)) {
      fprintf(stderr, "Error: output path '%s' collides with --relabel-train/--relabel-val input\n",
              outP.c_str());
      return false;
    }
    return true;
  };
  std::string err;
  if (multiGammaMode) {
    std::unordered_set<std::string> usedTags;
    for (double gv : cfg.evalGammas) {
      const std::string tag = formatGammaTag(gv);
      if (!usedTags.insert(tag).second) {
        fprintf(stderr, "Error: --eval-gammas tag collision '%s' for gamma=%.6f\n", tag.c_str(),
                gv);
        return 1;
      }
      const std::string tPath = cfg.outDir + "/train_g" + tag + ".tsv";
      if (!checkNoRelabelOverwrite(tPath) || !ensureParentDirAndWritable(tPath, &err)) {
        if (!err.empty())
          fprintf(stderr, "Error: %s\n", err.c_str());
        return 1;
      }
      trainOutPaths.push_back(tPath);
      if (wantValOut) {
        const std::string vPath = cfg.outDir + "/val_g" + tag + ".tsv";
        if (!checkNoRelabelOverwrite(vPath) || !ensureParentDirAndWritable(vPath, &err)) {
          if (!err.empty())
            fprintf(stderr, "Error: %s\n", err.c_str());
          return 1;
        }
        valOutPaths.push_back(vPath);
      }
    }
  } else {
    if ((!cfg.valOutPath.empty() && sameCanonicalPath(cfg.valOutPath, cfg.outPath))
        || (!cfg.rankOutPath.empty() && sameCanonicalPath(cfg.rankOutPath, cfg.outPath))
        || (!cfg.valOutPath.empty()
            && !cfg.rankOutPath.empty()
            && sameCanonicalPath(cfg.valOutPath, cfg.rankOutPath))) {
      fprintf(stderr, "Error: --out, --val-out, and --rank-out must be distinct paths\n");
      return 1;
    }
    if (!checkNoRelabelOverwrite(cfg.outPath)
        || (!cfg.valOutPath.empty() && !checkNoRelabelOverwrite(cfg.valOutPath))
        || (!cfg.rankOutPath.empty() && !checkNoRelabelOverwrite(cfg.rankOutPath))) {
      return 1;
    }
    if (!ensureParentDirAndWritable(cfg.outPath, &err)
        || (!cfg.valOutPath.empty() && !ensureParentDirAndWritable(cfg.valOutPath, &err))
        || (!cfg.rankOutPath.empty() && !ensureParentDirAndWritable(cfg.rankOutPath, &err))) {
      fprintf(stderr, "Error: %s\n", err.c_str());
      return 1;
    }
    trainOutPaths.push_back(cfg.outPath);
    if (!cfg.valOutPath.empty()) {
      valOutPaths.push_back(cfg.valOutPath);
    }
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
  std::unordered_set<das::RawBoard25, RawBoard25Hash> excludedRawBoards;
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
      excludedRawBoards.insert(das::encodeRawBoard25(ds.rows));
      das::BoardKey dk{};
      if (das::encodeBoardKey(ds.rows, dk)) {
        excludedKeys.insert(dk);
      }
    }
    fprintf(stderr, "Loaded %zu excluded Dig Suite boards (%zu K16 keys) from %s\n",
            excludedRawBoards.size(), excludedKeys.size(), cfg.excludeDigPath.c_str());
  }

  fprintf(stderr, "Loaded TB (%zu boards, L%d, %s, gamma=%.5f [%s], E[V(0)]=%.5f) + NN in %.2fs\n",
          tb.size(), tb.level(), tb.inputSpeed() == das::InputSpeed::Hz30 ? "30hz" : "10hz",
          tb.gamma(), tb.discountMode() == das::DiscountMode::PerLine ? "line" : "piece",
          tb.emptyExpectedValue(), secSince(tStart));

  das::detail::PersistentWorkerPool pool(cfg.threads);

  // Resolve active eval gamma list & per-gamma bootstrap gates (strictly unbootstrapped whenever
  // evalGamma != tb.gamma() so walker TB/NN values from another gamma never contaminate labels).
  double activeGammas[MAX_EVAL_GAMMAS] = {};
  bool allowBoot[MAX_EVAL_GAMMAS] = {};
  int numGammas = 0;
  if (multiGammaMode) {
    numGammas = static_cast<int>(cfg.evalGammas.size());
    for (int g = 0; g < numGammas; ++g) {
      activeGammas[g] = cfg.evalGammas[static_cast<size_t>(g)];
      allowBoot[g] = (std::abs(activeGammas[g] - tb.gamma()) <= 1e-12);
    }
  } else {
    numGammas = 1;
    activeGammas[0] = tb.gamma();
    allowBoot[0] = true;
  }
  fprintf(stderr, "Eval gammas (%d):", numGammas);
  for (int g = 0; g < numGammas; ++g) {
    fprintf(stderr, " %.5f[%s]", activeGammas[g], allowBoot[g] ? "boot" : "unboot");
  }
  fprintf(stderr, " (targetLines=%d, maxPieces=%d)\n", cfg.targetLines, cfg.maxPieces);

  // ---------- Stage 1: Stratified board collection (or curated TSV relabel load) ----------
  const auto tCollect = Clock::now();
  std::vector<TrainSample> trainSamples;
  std::vector<ValSample> valSamples;

  if (relabelMode) {
    // Load curated train pool from prior nb_ppi_train TSV, validating regime metadata.
    std::ifstream tin(cfg.relabelTrainPath);
    if (!tin.is_open()) {
      fprintf(stderr, "Error: cannot open --relabel-train %s\n", cfg.relabelTrainPath.c_str());
      return 1;
    }
    std::string line;
    if (!std::getline(tin, line)) {
      fprintf(stderr, "Error: empty --relabel-train %s\n", cfg.relabelTrainPath.c_str());
      return 1;
    }
    stripTrailingCR(line);
    if (line.find("key_hex") == std::string::npos || line.find("cur_piece") == std::string::npos) {
      fprintf(stderr, "Error: %s does not look like an nb_ppi_train TSV\n",
              cfg.relabelTrainPath.c_str());
      return 1;
    }
    Provenance tprov{};
    while (tin.peek() == '#') {
      std::getline(tin, line);
      parseProvenanceLine(line, "nb_ppi_train", tprov);
    }
    if (!tprov.valid
        || tprov.level != tb.level()
        || tprov.speed != tb.inputSpeed()
        || tprov.rng != tb.rngMode()
        || tprov.disc != tb.discountMode()) {
      fprintf(stderr, "Error: --relabel-train provenance mismatch vs --tb\n");
      return 1;
    }
    long lineNum = 0;
    while (std::getline(tin, line)) {
      ++lineNum;
      stripTrailingCR(line);
      if (line.empty())
        continue;
      std::istringstream ss(line);
      std::string tokStratum, tokHex, tokPiece, tokRet, tokSe, tokSurv, tokBoot, tokPlays;
      if (!std::getline(ss, tokStratum, '\t')
          || !std::getline(ss, tokHex, '\t')
          || !std::getline(ss, tokPiece, '\t')
          || !std::getline(ss, tokRet, '\t')
          || !std::getline(ss, tokSe, '\t')
          || !std::getline(ss, tokSurv, '\t')
          || !std::getline(ss, tokBoot, '\t')
          || !std::getline(ss, tokPlays, '\t')) {
        fprintf(stderr, "Error: malformed row %ld in %s\n", lineNum, cfg.relabelTrainPath.c_str());
        return 1;
      }
      int stIdx = -1, curP = -1, plays = 0;
      das::BoardKey bk{};
      das::RawBoard25 rb{};
      bool useRaw = false;
      if (!parseStratumName(tokStratum, stIdx)
          || !parseTrainSampleHex(tokHex, bk, rb, useRaw)
          || !parseStrictInt(tokPiece, curP)
          || curP < 0
          || curP >= das::NUM_PIECES
          || !parseStrictInt(tokPlays, plays)
          || plays < 1
          || plays > 10000) {
        fprintf(stderr, "Error: invalid field at row %ld in %s\n", lineNum,
                cfg.relabelTrainPath.c_str());
        return 1;
      }
      trainSamples.push_back({bk, rb, useRaw, stIdx, curP, plays});
    }
    if (trainSamples.empty()) {
      fprintf(stderr, "Error: zero rows loaded from --relabel-train %s\n",
              cfg.relabelTrainPath.c_str());
      return 1;
    }

    if (!cfg.relabelValPath.empty()) {
      std::ifstream vin(cfg.relabelValPath);
      if (!vin.is_open()) {
        fprintf(stderr, "Error: cannot open --relabel-val %s\n", cfg.relabelValPath.c_str());
        return 1;
      }
      if (!std::getline(vin, line)) {
        fprintf(stderr, "Error: empty --relabel-val %s\n", cfg.relabelValPath.c_str());
        return 1;
      }
      stripTrailingCR(line);
      if (line.find("key_hex") == std::string::npos || line.find("v0") == std::string::npos) {
        fprintf(stderr, "Error: %s does not look like an nb_ppi_val7 TSV\n",
                cfg.relabelValPath.c_str());
        return 1;
      }
      Provenance vprov{};
      while (vin.peek() == '#') {
        std::getline(vin, line);
        parseProvenanceLine(line, "nb_ppi_val7", vprov);
      }
      if (!vprov.valid
          || vprov.level != tb.level()
          || vprov.speed != tb.inputSpeed()
          || vprov.rng != tb.rngMode()
          || vprov.disc != tb.discountMode()) {
        fprintf(stderr, "Error: --relabel-val provenance mismatch vs --tb\n");
        return 1;
      }
      long vLineNum = 0;
      while (std::getline(vin, line)) {
        ++vLineNum;
        stripTrailingCR(line);
        if (line.empty())
          continue;
        std::istringstream ss(line);
        std::string tokStratum, tokHex;
        if (!std::getline(ss, tokStratum, '\t') || !std::getline(ss, tokHex, '\t')) {
          fprintf(stderr, "Error: malformed row %ld in %s\n", vLineNum, cfg.relabelValPath.c_str());
          return 1;
        }
        int stIdx = -1;
        das::BoardKey bk{};
        if (!parseStratumName(tokStratum, stIdx)
            || !parseHexBoardKey(tokHex, bk)
            || !das::isValidBoardKey(bk)) {
          fprintf(stderr, "Error: invalid field at row %ld in %s\n", vLineNum,
                  cfg.relabelValPath.c_str());
          return 1;
        }
        valSamples.push_back({bk, stIdx});
      }
      if (valSamples.empty()) {
        fprintf(stderr, "Error: zero rows loaded from --relabel-val %s\n",
                cfg.relabelValPath.c_str());
        return 1;
      }
    }
    fprintf(stderr, "Loaded curated relabel pools in %.2fs: train=%zu, val=%zu boards\n",
            secSince(tCollect), trainSamples.size(), valSamples.size());
  } else {
    const int needVal = wantValOut ? cfg.valPerStratum : 0;
    std::vector<RawBoardPick> picks[ST_COUNT];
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

    // 1c. Collect optional !fitsKey (>= 10-hole) train supplement using lossless RawBoard25.
    std::vector<RawNonFitsPick> nonFitsPicks;
    if (cfg.nNonFits > 0) {
      const auto tNf = Clock::now();
      int nfBuckets[NUM_NONFITS_BUCKETS] = {};
      collectNonFitsBoards(tb, nn, cfg, 0x7777777777777777ULL, cfg.nNonFits, excludedRawBoards,
                           pool, nonFitsPicks, nfBuckets);
      fprintf(stderr,
              "Collected E_nonfits=%zu/%d (1run_low:%d 1run_tall:%d 2-3run:%d 4-8run:%d "
              "garbage:%d) in %.2fs\n",
              nonFitsPicks.size(), cfg.nNonFits, nfBuckets[0], nfBuckets[1], nfBuckets[2],
              nfBuckets[3], nfBuckets[4], secSince(tNf));
    }

    // Split A, B_tb2, B_dm into val + train (C val already came from disjoint seeds above).
    const int trainTargets[ST_COUNT] = {cfg.nA, cfg.nBtb2, cfg.nBdm, cfg.nC, cfg.nD, 0};
    for (int s = 0; s < ST_NONFITS; ++s) {
      const int vCount = (s < ST_C) ? std::min(needVal, static_cast<int>(picks[s].size())) : 0;
      for (int i = 0; i < vCount; ++i) {
        valSamples.push_back({picks[s][static_cast<size_t>(i)].key, s});
      }
      const int tEnd = std::min(static_cast<int>(picks[s].size()), vCount + trainTargets[s]);
      const int mForS = (s == ST_D) ? cfg.mDanger : cfg.mMain;
      for (int i = vCount; i < tEnd; ++i) {
        trainSamples.push_back({picks[s][static_cast<size_t>(i)].key, das::RawBoard25{}, false, s,
                                picks[s][static_cast<size_t>(i)].curPiece, mForS});
      }
    }
    for (const auto &p : nonFitsPicks) {
      trainSamples.push_back({das::EMPTY_KEY, p.board, true, ST_NONFITS, p.curPiece, cfg.mDanger});
    }
    {
      std::mt19937_64 shufRng(cfg.seed ^ 0x5555555555555555ULL);
      std::shuffle(trainSamples.begin(), trainSamples.end(), shufRng);
      std::shuffle(valSamples.begin(), valSamples.end(), shufRng);
    }
  } // end !relabelMode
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
        if (!decodeTrainSampleRows(ts, rows))
          continue;

        double sum[MAX_EVAL_GAMMAS] = {};
        double sumSq[MAX_EVAL_GAMMAS] = {};
        int tbBoot[MAX_EVAL_GAMMAS] = {};
        int surv = 0, capped = 0;
        for (int e = 0; e < ts.plays; ++e) {
          const uint64_t epSeed =
              cfg.seed + idx * 1315423911ULL + static_cast<uint64_t>(e) * 2654435761ULL;
          das::Rng r0(epSeed ^ 0xA5A5A5A5ULL);
          const int nextPiece = r0.sampleNextPiece(tb.rngMode(), ts.curPiece);
          const auto st = runNbPlayoutEpisodeMultiGamma(
              rows, ts.curPiece, nextPiece, epSeed, cfg.targetLines, cfg.maxPieces, tb.gamma(),
              activeGammas, allowBoot, numGammas, tb.discountMode(), tb.gravity(), tb.rngMode(),
              tb.inputSpeed(), &tb, &nn, cfg.margin, &tb, &nn, sc, cfg.checkPly1Nn);
          for (int g = 0; g < numGammas; ++g) {
            const double r = st.discountedReturns[g];
            sum[g] += r;
            sumSq[g] += r * r;
            if ((st.tbBootstrappedMask & static_cast<uint8_t>(1U << g)) != 0U)
              ++tbBoot[g];
          }
          if (st.survived)
            ++surv;
          if (st.pieceCapped)
            ++capped;
        }
        const double playsD = static_cast<double>(ts.plays);
        for (int g = 0; g < numGammas; ++g) {
          const double mean = sum[g] / playsD;
          const double var = (ts.plays > 1) ? std::max(0.0, (sumSq[g] - playsD * mean * mean)
                                                                / static_cast<double>(ts.plays - 1))
                                            : 0.0;
          trainRes[idx].meanRet[g] = mean;
          trainRes[idx].se[g] = std::sqrt(var / playsD);
          trainRes[idx].tbBootPct[g] = 100.0 * static_cast<double>(tbBoot[g]) / playsD;
        }
        trainRes[idx].survPct = 100.0 * static_cast<double>(surv) / playsD;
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

    fprintf(stderr, "Train labeling %s in %.1fs (pieceCappedEps=%zu):\n",
            interrupted ? "INTERRUPTED (saving completed rows)" : "done", secSince(tLab),
            pieceCapEps.load());
    for (int g = 0; g < numGammas; ++g) {
      double sumRet[ST_COUNT] = {}, sumSe[ST_COUNT] = {}, sumSurv[ST_COUNT] = {},
             sumBoot[ST_COUNT] = {};
      int cnt[ST_COUNT] = {};
      for (size_t i = 0; i < total; ++i) {
        if (!trainDone[i])
          continue;
        const int s = trainSamples[i].stratum;
        sumRet[s] += trainRes[i].meanRet[g];
        sumSe[s] += trainRes[i].se[g];
        sumSurv[s] += trainRes[i].survPct;
        sumBoot[s] += trainRes[i].tbBootPct[g];
        ++cnt[s];
      }
      fprintf(stderr, "  [gamma=%.5f %s]\n", activeGammas[g], allowBoot[g] ? "boot" : "unboot");
      for (int s = 0; s < ST_COUNT; ++s) {
        if (cnt[s] == 0)
          continue;
        fprintf(stderr, "    %-10s n=%6d meanRet=%.4f avgSE=%.4f surv=%.1f%% tbBoot=%.1f%%\n",
                stratumName(s), cnt[s], sumRet[s] / cnt[s], sumSe[s] / cnt[s], sumSurv[s] / cnt[s],
                sumBoot[s] / cnt[s]);
      }
    }
  }

  // Persist train labels atomically for every gamma (including partial results on SIGINT/SIGTERM).
  for (int g = 0; g < numGammas; ++g) {
    size_t savedTrainRows = 0;
    const std::string &outPathG = trainOutPaths[static_cast<size_t>(g)];
    const bool ok = atomicWriteFile(outPathG, [&](std::ofstream &out) {
      out << "stratum\tkey_hex\tcur_piece\tmean_return_teq\tse\tsurv_pct\ttb_boot_pct\tplays\n";
      if (!writeProvenanceLine(out, "nb_ppi_train", tb.level(), tb.inputSpeed(), tb.rngMode(),
                               activeGammas[g], tb.discountMode(), cfg.targetLines, cfg.margin,
                               cfg.seed, cfg.tbPath, cfg.nnPath)) {
        return false;
      }
      char line[256];
      for (size_t i = 0; i < trainSamples.size(); ++i) {
        if (!trainDone[i])
          continue;
        const auto &ts = trainSamples[i];
        const auto &tr = trainRes[i];
        std::snprintf(line, sizeof(line), "%s\t%s\t%d\t%.6f\t%.6f\t%.2f\t%.2f\t%d\n",
                      stratumName(ts.stratum), formatTrainSampleHex(ts).c_str(), ts.curPiece,
                      tr.meanRet[g], tr.se[g], tr.survPct, tr.tbBootPct[g], ts.plays);
        out << line;
        ++savedTrainRows;
      }
      return out.good();
    });
    if (!ok) {
      fprintf(stderr, "Error writing train labels to %s\n", outPathG.c_str());
      return 1;
    }
    fprintf(stderr, "Saved train labels (gamma=%.5f) -> %s (%zu rows)\n", activeGammas[g],
            outPathG.c_str(), savedTrainRows);
  }
  if (interrupted) {
    return 130;
  }
  trainRes.clear();
  trainRes.shrink_to_fit();
  trainDone.clear();
  trainDone.shrink_to_fit();

  // ---------- Stage 3: Disjoint 7-piece validation labeling ----------
  if (!valOutPaths.empty() && !valSamples.empty()) {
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
          double sum[MAX_EVAL_GAMMAS] = {};
          for (int e = 0; e < cfg.mVal; ++e) {
            const uint64_t epSeed = (cfg.seed ^ 0x6666666666666666ULL)
                                    + idx * 1000003ULL
                                    + static_cast<uint64_t>(c) * 10007ULL
                                    + static_cast<uint64_t>(e) * 2654435761ULL;
            das::Rng r0(epSeed ^ 0xA5A5A5A5ULL);
            const int nextPiece = r0.sampleNextPiece(tb.rngMode(), c);
            const auto st = runNbPlayoutEpisodeMultiGamma(
                rows, c, nextPiece, epSeed, cfg.targetLines, cfg.maxPieces, tb.gamma(),
                activeGammas, allowBoot, numGammas, tb.discountMode(), tb.gravity(), tb.rngMode(),
                tb.inputSpeed(), &tb, &nn, cfg.margin, &tb, &nn, sc, cfg.checkPly1Nn);
            for (int g = 0; g < numGammas; ++g) {
              sum[g] += st.discountedReturns[g];
            }
            if (st.survived)
              ++survAll;
          }
          const double mValD = static_cast<double>(cfg.mVal);
          for (int g = 0; g < numGammas; ++g) {
            valRes[idx].meanRet[g][c] = sum[g] / mValD;
          }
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

    for (int g = 0; g < numGammas; ++g) {
      size_t savedVal = 0;
      const std::string &vOutG = valOutPaths[static_cast<size_t>(g)];
      const bool ok = atomicWriteFile(vOutG, [&](std::ofstream &out) {
        out << "stratum\tkey_hex\tv0\tv1\tv2\tv3\tv4\tv5\tv6\tsurv_pct\tplays_per_piece\n";
        if (!writeProvenanceLine(out, "nb_ppi_val7", tb.level(), tb.inputSpeed(), tb.rngMode(),
                                 activeGammas[g], tb.discountMode(), cfg.targetLines, cfg.margin,
                                 cfg.seed, cfg.tbPath, cfg.nnPath)) {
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
                        stratumName(vs.stratum), formatHexBoardKey(vs.key).c_str(),
                        vr.meanRet[g][0], vr.meanRet[g][1], vr.meanRet[g][2], vr.meanRet[g][3],
                        vr.meanRet[g][4], vr.meanRet[g][5], vr.meanRet[g][6], vr.survPct, cfg.mVal);
          out << line;
          ++savedVal;
        }
        return out.good();
      });
      if (!ok) {
        fprintf(stderr, "Error writing val labels to %s\n", vOutG.c_str());
        return 1;
      }
      fprintf(stderr, "Saved 7-piece val labels (gamma=%.5f) -> %s (%zu boards in %.1fs)\n",
              activeGammas[g], vOutG.c_str(), savedVal, secSince(tVal));
    }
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
        if (ts.useRawKey || !das::decodeAndValidateBoardKey(ts.key, rows))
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
