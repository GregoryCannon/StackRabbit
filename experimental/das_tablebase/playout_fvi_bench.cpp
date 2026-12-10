// playout_fvi_bench.cpp — Performance micro-benchmarks for the P-FVI investigation
// (docs/playout_fvi_pilot_plan.md §6, BM-1..BM-7). Timing only: no value labels are
// produced and no accuracy claims are made here.
//
// Subcommands:
//   movegen  (BM-1)  RT move-gen cost per stratum x tier: 10 Hz geometric (0-frame core),
//                    RT spawn-start searchMoves at dasCharge in {16, 8, 0}.
//   nneval   (BM-2)  TinyDasNet eval cost: single evalAllOutputs and batched
//                    evalBatchMultiHorizonFromFeatures at batch {22, 256, 1024}.
//   move     (BM-3)  Composed per-move cost via chooseTbNnRtMove: ply1-aligned (DAS charge
//                    threaded), ply1-agnostic (charge reset each move — the C++ SR playout
//                    semantics), ply2-aligned (prices the adjustment-tree machinery).
//   traj     (BM-4)  h-move truncated trajectories: ms/trajectory, deaths, avg moves.
//   nodes    (BM-5)  Distinct vs total (board, piece, dasCharge) nodes across
//                    R roots x M sequences x h moves (memoization divisor).
//   mini     (BM-7)  End-to-end mini-run: boards x sequences x h moves, threaded, wall time.
//
// Measurement-hygiene notes:
//   - Timed loops consume their outputs as a DCE guard: printed checksums in
//     BM-1/2/3; printed counters/stats in BM-4/5/7.
//   - Warmup runs outside every timed region (incl. trajectory benches).
//   - Roots for BM-5/BM-7 are round-robin across strata so hole/wreck classes are measured.
//   - Playout roots are mid-game states, so every walker move uses the full RT window
//     (rtFrames) — unlike the harvest's step-0-from-empty convention. Deliberate.
//
// Build (repo root):
//   clang++ -O3 -march=native -std=c++17 -pthread -Wall -Wextra -Werror -I. -Isrc \
//     experimental/das_tablebase/playout_fvi_bench.cpp -o build/playout_fvi_bench
//
// Example:
//   ./build/playout_fvi_bench --sub=traj --tb=data/l19/rt2_15m.tb.bin \
//     --nn=data/l19/l19_dig_r3_v3_256_d05.nn.bin --per-stratum=60 --h=8 --m=200

#include "board_key.hpp"
#include "core_20row.hpp"
#include "nnue_20row.hpp"
#include "solver_rt_20row.hpp"
#include "tablebase_io_20row.hpp"
#include "tbnn_precompute_adapter.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

using das::Board20;
using das::BoardKey;

// ---------------- config ----------------

struct BenchConfig {
  std::string tbPath;
  std::string nnPath;
  std::string statesPath; // empty = sample keys from the TB itself
  std::string sub = "movegen";
  int threads = 1;
  long perStratum = 60;     // boards per stratum (micro-benchmarks)
  long iters = 2000;        // timed iterations per micro-benchmark cell
  int h = 8;                // trajectory horizon in moves
  long m = 200;             // sequences per root
  long roots = 32;          // BM-5 roots
  long miniBoards = 100;    // BM-7 boards
  int rtFrames = 18;
  double outMargin = 0.10;
  uint64_t seed = 12345;
};

// ---------------- strata ----------------

enum Stratum {
  S_CLEAN_LOW = 0, // 0 holes, H <= 8
  S_CLEAN_MID,     // 0 holes, H 9..11
  S_CLEAN_TALL,    // 0 holes, H >= 12
  S_ONE_HOLE,      // holes == 1
  S_MULTI_HOLE,    // holes 2..3
  S_WRECK,         // holes >= 4
  S_COUNT
};

const char *stratumName(int s) {
  static const char *kNames[S_COUNT] = {
      "clean_low(0h,H<=8)", "clean_mid(0h,H9-11)", "clean_tall(0h,H>=12)",
      "one_hole", "multi_hole(2-3)", "wreck(4+)"};
  return kNames[s];
}

int stratumOf(const Board20 &b) {
  const int holes = b.numHoles;
  const int height =
      (b.topNonEmptyRow < das::BOARD_ROWS) ? (das::BOARD_ROWS - b.topNonEmptyRow) : 0;
  if (holes == 0) {
    if (height <= 8) {
      return S_CLEAN_LOW;
    }
    if (height <= 11) {
      return S_CLEAN_MID;
    }
    return S_CLEAN_TALL;
  }
  if (holes == 1) {
    return S_ONE_HOLE;
  }
  if (holes <= 3) {
    return S_MULTI_HOLE;
  }
  return S_WRECK;
}

inline double nowSec() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

// Matches production `stationaryEvalStartLines` (harvest_out_of_tb_teacher_20row.cpp).
inline int stationaryEvalStartLines(int level) noexcept {
  if (level == 19) {
    return 130;
  }
  if (level == 29) {
    return 230;
  }
  return 0;
}

// ---------------- board loading & stratified sampling ----------------

struct BoardSample {
  Board20 board;
  BoardKey key;
  int stratum;
  das::TuckSetupInfo tucks; // computed once at load (production computes per board)
};

// Loads boards from --states (SRSTV002/SRTBV003/SRTBV004/SRTBN002) or the TB itself,
// decodes + classifies them, and fills per-stratum vectors up to perStratum each.
static bool loadStratifiedBoards(const BenchConfig &cfg,
                                 std::vector<BoardSample> boards[S_COUNT],
                                 std::string &err) {
  std::vector<BoardKey> keys;
  const std::string &source = cfg.statesPath.empty() ? cfg.tbPath : cfg.statesPath;
  if (!das::loadInputBoardKeysAnyFormat(source, keys, &err)) {
    return false;
  }
  std::mt19937_64 shuffler(cfg.seed);
  std::shuffle(keys.begin(), keys.end(), shuffler);

  long got[S_COUNT] = {0, 0, 0, 0, 0, 0};
  for (const BoardKey &k : keys) {
    bool done = true;
    for (int s = 0; s < S_COUNT; ++s) {
      done = done && (got[s] >= cfg.perStratum);
    }
    if (done) {
      break;
    }
    uint16_t rows[das::BOARD_ROWS];
    if (!das::decodeAndValidateBoardKey(k, rows)) {
      continue;
    }
    Board20 b = Board20::fromRows(rows);
    const int s = stratumOf(b);
    if (got[s] >= cfg.perStratum) {
      continue;
    }
    BoardSample bs;
    bs.board = b;
    bs.key = k;
    bs.stratum = s;
    bs.tucks = das::computeTuckSetupInfo(b);
    boards[s].push_back(bs);
    ++got[s];
  }
  long total = 0;
  for (int s = 0; s < S_COUNT; ++s) {
    total += static_cast<long>(boards[s].size());
    printf("  stratum %-22s : %ld boards (wanted %ld)\n", stratumName(s),
           static_cast<long>(boards[s].size()), cfg.perStratum);
  }
  if (total == 0) {
    err = "No boards decoded from: " + source;
    return false;
  }
  return true;
}

// Round-robin root selection across strata: one board per stratum per pass, so hole/wreck
// classes are represented in BM-5/BM-7 even with small root counts.
static std::vector<const BoardSample *> pickRootsRoundRobin(
    const std::vector<BoardSample> boards[S_COUNT], long count) {
  std::vector<const BoardSample *> roots;
  size_t idx[S_COUNT] = {};
  while (static_cast<long>(roots.size()) < count) {
    bool added = false;
    for (int s = 0; s < S_COUNT; ++s) {
      if (static_cast<long>(roots.size()) >= count) {
        break;
      }
      if (idx[s] < boards[s].size()) {
        roots.push_back(&boards[s][idx[s]]);
        ++idx[s];
        added = true;
      }
    }
    if (!added) {
      break;
    }
  }
  return roots;
}

// ---------------- BM-1: move-gen decomposition ----------------

static int benchMovegen(const BenchConfig &cfg, const das::IndexedDasRtTablebase &tb,
                        const std::vector<BoardSample> boards[S_COUNT]) {
  const das::MoveSearchConfig moveCfg = das::moveConfigFromHeaderV4(tb.header());
  das::DasRtMoveTables tables(moveCfg);
  const int gravity = moveCfg.gravity;
  das::DasMoveList moveList;
  das::PlacementList placeList;
  const int iters = static_cast<int>(std::min<long>(cfg.iters, 20000));

  printf("## BM-1 move-gen ns/call (iters=%d, gravity=%d)\n", iters, gravity);
  printf("  %-22s %10s %10s %10s %10s %12s\n", stratumName(0), "10hz_geom", "rt_c16", "rt_c8",
         "rt_c0", "moves/call(10hz)");
  uint64_t sink = 0; // consumes results (DCE guard)
  for (int s = 0; s < S_COUNT; ++s) {
    if (boards[s].empty()) {
      printf("  %-22s %10s %10s %10s %10s %12s\n", stratumName(s), "-", "-", "-", "-", "-");
      continue;
    }
    double ns[4] = {0, 0, 0, 0};
    double avgMoves10hz = 0;
    const int tierCount = 4;
    for (int tier = 0; tier < tierCount; ++tier) {
      const int itersTier = std::max(1, (tier == 0) ? iters / 4 : iters); // 10 Hz pays tuck+placement work
      // Warmup.
      for (int i = 0; i < 16; ++i) {
        const BoardSample &bs = boards[s][i % static_cast<int>(boards[s].size())];
        const int piece = i % das::NUM_PIECES;
        if (tier == 0) {
          das::findPlacements10Hz(bs.board, bs.tucks, piece, gravity, placeList);
        } else {
          const int charge = (tier == 1) ? das::DAS_MAX_CHARGE : (tier == 2 ? 8 : 0);
          tables.searchMoves(bs.board, piece, das::DasStartState::spawn(piece, charge),
                             moveList);
        }
      }
      long movesAccum = 0;
      const double t0 = nowSec();
      for (int i = 0; i < itersTier; ++i) {
        const BoardSample &bs = boards[s][i % static_cast<int>(boards[s].size())];
        const int piece = i % das::NUM_PIECES;
        if (tier == 0) {
          das::findPlacements10Hz(bs.board, bs.tucks, piece, gravity, placeList);
          movesAccum += placeList.count;
          sink += placeList.count;
        } else {
          const int charge = (tier == 1) ? das::DAS_MAX_CHARGE : (tier == 2 ? 8 : 0);
          tables.searchMoves(bs.board, piece, das::DasStartState::spawn(piece, charge),
                             moveList);
          movesAccum += moveList.count;
          sink += moveList.count;
        }
      }
      ns[tier] = (nowSec() - t0) * 1e9 / static_cast<double>(itersTier);
      if (tier == 0 && itersTier > 0) {
        avgMoves10hz = static_cast<double>(movesAccum) / static_cast<double>(itersTier);
      }
    }
    printf("  %-22s %10.0f %10.0f %10.0f %10.0f %12.1f\n", stratumName(s), ns[0], ns[1], ns[2],
           ns[3], avgMoves10hz);
  }
  printf("  checksum=%llu\n", static_cast<unsigned long long>(sink));
  printf("  (rt_* = DasRtMoveTables::searchMoves from DasStartState::spawn at dasCharge;\n"
         "   10hz_geom = findPlacements10Hz 0-frame core, the geometric floor; tuck setup\n"
         "   precomputed per board as production does)\n");
  return 0;
}

// ---------------- BM-2: NN eval cost ----------------

static int benchNnEval(const BenchConfig &cfg, const das::TinyDasNet &nn,
                       const std::vector<BoardSample> boards[S_COUNT]) {
  std::vector<BoardSample> all;
  for (int s = 0; s < S_COUNT; ++s) {
    all.insert(all.end(), boards[s].begin(), boards[s].end());
  }
  if (all.empty()) {
    fprintf(stderr, "No boards loaded\n");
    return 1;
  }
  const int inDim = nn.inDim;
  const int outDim = nn.outDim;
  const int iters = static_cast<int>(std::min<long>(cfg.iters, 50000));

  printf("## BM-2 NN eval (inDim=%d outDim=%d fv=%u, iters=%d)\n", inDim, outDim,
         nn.featureVersion, iters);
  uint64_t sink = 0; // consumes results (DCE guard)

  // Single evalAllOutputs (includes feature extraction — the production per-eval cost).
  float out[das::NN_MAX_OUT_DIM];
  for (int i = 0; i < 32; ++i) {
    nn.evalAllOutputs(all[i % static_cast<int>(all.size())].board.rows(), out, nullptr);
  }
  const double t0 = nowSec();
  for (int i = 0; i < iters; ++i) {
    nn.evalAllOutputs(all[i % static_cast<int>(all.size())].board.rows(), out, nullptr);
    sink += static_cast<uint64_t>(static_cast<int64_t>(out[0] * 1024.0f));
  }
  printf("  single evalAllOutputs : %8.0f ns/eval\n",
         (nowSec() - t0) * 1e9 / static_cast<double>(iters));

  // Batched evalBatchMultiHorizonFromFeatures at several batch sizes.
  for (int batch : {22, 256, 1024}) {
    const int B = static_cast<int>(std::min<long>(batch, static_cast<long>(all.size()) * 64L));
    std::vector<float> xBatch(static_cast<size_t>(B) * static_cast<size_t>(inDim), 0.0f);
    std::vector<float> horizons(static_cast<size_t>(B) * das::NN_HORIZON_DIM, 0.0f);
    std::vector<float> outBatch(static_cast<size_t>(B) * static_cast<size_t>(outDim), 0.0f);
    for (int i = 0; i < B; ++i) {
      nn.extractInputFeatures(all[i % static_cast<int>(all.size())].board.rows(),
                              xBatch.data() + static_cast<size_t>(i) * inDim, nullptr);
    }
    // Warmup INSIDE outBatch so the correctness spot-check below compares real outputs.
    for (int i = 0; i < 2; ++i) {
      nn.evalBatchMultiHorizonFromFeatures(
          xBatch.data(), B, inDim,
          reinterpret_cast<const float (*)[das::NN_HORIZON_DIM]>(horizons.data()), 1,
          outBatch.data());
    }
    // Correctness spot-check: batched row 0 must match a single eval of the same board.
    {
      std::vector<float> singleOut(static_cast<size_t>(das::NN_MAX_OUT_DIM), 0.0f);
      nn.evalAllOutputs(all[0].board.rows(), singleOut.data(), nullptr);
      for (int o = 0; o < outDim; ++o) {
        if (std::fabs(static_cast<double>(outBatch[static_cast<size_t>(o)]) -
                      static_cast<double>(singleOut[static_cast<size_t>(o)])) > 1e-3) {
          printf("  WARNING: batched vs single mismatch at out[%d] (%f vs %f) — treat "
                 "batched numbers as suspect\n",
                 o, static_cast<double>(outBatch[static_cast<size_t>(o)]),
                 static_cast<double>(singleOut[static_cast<size_t>(o)]));
          break;
        }
      }
    }
    const int reps = std::max(16, (iters + B - 1) / B);
    const double t1 = nowSec();
    for (int i = 0; i < reps; ++i) {
      nn.evalBatchMultiHorizonFromFeatures(
          xBatch.data(), B, inDim,
          reinterpret_cast<const float (*)[das::NN_HORIZON_DIM]>(horizons.data()), 1,
          outBatch.data());
      sink += static_cast<uint64_t>(static_cast<int64_t>(outBatch[0] * 1024.0f));
    }
    const double sec = (nowSec() - t1) / static_cast<double>(reps);
    printf("  batched B=%-5d        : %8.0f ns/eval (%7.1f us/batch)\n", B, sec * 1e9 / B,
           sec * 1e6);
  }
  printf("  checksum=%llu\n", static_cast<unsigned long long>(sink));
  printf("  (single includes feature extraction; batched amortizes extraction separately —\n"
         "   compare single vs batched+extraction when modeling)\n");
  return 0;
}

// ---------------- shared playout-walk helpers (BM-3/4/5/7) ----------------

struct WalkStats {
  long moves = 0;
  long deaths = 0;
  long trajs = 0;
};

// One greedy ply-1 move via the production chooser. Returns false when the trajectory ends
// (death or no legal move). aligned=true threads res.dasChargeAfter into the next move;
// aligned=false resets to full charge each move (the C++ SR playout semantics).
// NOTE: playout roots are mid-game states, so every move uses the full RT window
// (rtFrames) — unlike the harvest's step-0-from-empty convention. Deliberate.
static bool playoutStep(const GameState &state, int curPiece, int nextPiece, int dasCharge,
                        bool aligned, const das::IndexedDasRtTablebase &tb,
                        const das::TinyDasNet &nn, const das::DasRtMoveTables &tables,
                        das::RtDecisionWorkspace &ws, int ply, double outMargin, int rtFrames,
                        const das::BackendContexts &bc, das::TbNnPrecomputeResult &res) {
  das::TbNnPrecomputeOptions opts;
  opts.gamma = tb.gamma();
  opts.discountMode = tb.discountMode();
  opts.outMargin = outMargin;
  opts.outCfg = (ply >= 2) ? das::NnSearchConfig20::ply2() : das::NnSearchConfig20::ply1();
  opts.rngMode = tb.rngMode();
  opts.stationaryLevel = true;
  opts.reactionTime = rtFrames;
  opts.dasCharge = aligned ? dasCharge : DAS_CHARGE_MAX;
  res = das::chooseTbNnRtMove(state, curPiece, nextPiece, &tb, &nn, tables, ws, opts, bc);
  return res.hasMove;
}

// ---------------- BM-3: composed per-move cost ----------------

static int benchMove(const BenchConfig &cfg, const das::IndexedDasRtTablebase &tb,
                     const das::TinyDasNet &nn, const das::DasRtMoveTables &tables,
                     const das::BackendContexts &bc,
                     const std::vector<BoardSample> boards[S_COUNT]) {
  const int evalStartLines = stationaryEvalStartLines(tb.level());
  das::RtDecisionWorkspace ws;

  struct Variant {
    const char *name;
    int ply;
    bool aligned;
  };
  const Variant variants[] = {
      {"ply1_aligned", 1, true},
      {"ply1_agnostic", 1, false},
      {"ply2_aligned", 2, true},
  };

  const int iters = static_cast<int>(std::min<long>(cfg.iters, 20000));
  printf("## BM-3 composed per-move cost via chooseTbNnRtMove (iters=%d, rt=%d)\n", iters,
         cfg.rtFrames);
  printf("  %-22s %12s %12s %12s %10s\n", stratumName(0), "ply1_align", "ply1_agn",
         "ply2_align", "deaths%");
  // Per-iteration: 1 root move (full charge) + 3 charge-threaded moves. The denominator is
  // ATTEMPTED chooser calls (deaths dilute nothing); deaths are reported separately.
  const int movesPerIter = 4;
  uint64_t sink = 0; // consumes results (DCE guard)
  for (int s = 0; s < S_COUNT; ++s) {
    if (boards[s].empty()) {
      printf("  %-22s %12s %12s %12s %10s\n", stratumName(s), "-", "-", "-", "-");
      continue;
    }
    double us[3] = {0, 0, 0};
    double deathsPct[3] = {0, 0, 0};
    for (int v = 0; v < 3; ++v) {
      das::TbNnPrecomputeResult res;
      // Warmup uses a SEPARATE RNG stream so its (variant-dependent) death pattern cannot
      // shift the timed piece streams; the timed RNG starts fresh, making all variants of
      // a stratum see identical piece streams (paired A/B) until their first timed death.
      das::Rng warmRng(cfg.seed + 9000ULL + static_cast<uint64_t>(v));
      long warmAttempts = 0;
      for (int i = 0; i < 8; ++i) { // warmup
        const BoardSample &bs = boards[s][i % static_cast<int>(boards[s].size())];
        GameState state =
            das::board20ToGameState(bs.board, tb.level(), evalStartLines, bc, AGGRO);
        int cur = static_cast<int>(warmRng.sampleOpeningPiece(tb.rngMode()));
        int charge = DAS_CHARGE_MAX;
        for (int t = 0; t < movesPerIter; ++t) {
          const int next = static_cast<int>(warmRng.sampleNextPiece(tb.rngMode(), cur));
          ++warmAttempts;
          if (!playoutStep(state, cur, next, charge, variants[v].aligned, tb, nn, tables, ws,
                           variants[v].ply, cfg.outMargin, cfg.rtFrames, bc, res)) {
            break;
          }
          state = res.afterState;
          charge = res.dasChargeAfter;
          cur = next;
        }
      }
      if (warmAttempts == 0) {
        printf("    WARNING: warmup made no attempts in %s %s — timings unreliable\n",
               stratumName(s), variants[v].name);
      }
      // Timed RNG: fresh stream, IDENTICAL across variants (same seed) so the aligned vs
      // agnostic comparison is paired until the first timed death desyncs loop position.
      das::Rng rng(cfg.seed * 31);
      long attempts = 0;
      long deaths = 0;
      const double t0 = nowSec();
      for (int i = 0; i < iters; ++i) {
        const BoardSample &bs = boards[s][i % static_cast<int>(boards[s].size())];
        GameState state =
            das::board20ToGameState(bs.board, tb.level(), evalStartLines, bc, AGGRO);
        int cur = static_cast<int>(rng.sampleOpeningPiece(tb.rngMode()));
        int charge = DAS_CHARGE_MAX; // root move starts at full charge
        for (int t = 0; t < movesPerIter; ++t) {
          const int next = static_cast<int>(rng.sampleNextPiece(tb.rngMode(), cur));
          ++attempts;
          if (!playoutStep(state, cur, next, charge, variants[v].aligned, tb, nn, tables, ws,
                           variants[v].ply, cfg.outMargin, cfg.rtFrames, bc, res)) {
            ++deaths;
            break; // trajectory died; restart on the next iteration
          }
          ++sink;
          state = res.afterState;
          charge = res.dasChargeAfter;
          cur = next;
        }
      }
      const double sec = nowSec() - t0;
      us[v] = attempts > 0 ? sec * 1e6 / static_cast<double>(attempts) : 0.0;
      deathsPct[v] = attempts > 0
                         ? 100.0 * static_cast<double>(deaths) / static_cast<double>(attempts)
                         : 0.0;
      if (sink == 0) {
        printf("    WARNING: no successful moves in %s %s — stratum unplayable\n",
               stratumName(s), variants[v].name);
      }
    }
    printf("  %-22s %12.1f %12.1f %12.1f %10.1f\n", stratumName(s), us[0], us[1], us[2],
           deathsPct[0]);
  }
  printf("  checksum=%llu\n", static_cast<unsigned long long>(sink));
  printf("  (us/move over ATTEMPTED chooser calls; 1 root + 3 charge-threaded moves per\n"
         "   iteration; per-variant piece streams identical (paired A/B); deaths%% from\n"
         "   ply1_aligned; ply2_aligned prices the adjustment-tree machinery)\n");
  return 0;
}

// ---------------- BM-4: truncated trajectories ----------------

static int benchTraj(const BenchConfig &cfg, const das::IndexedDasRtTablebase &tb,
                     const das::TinyDasNet &nn, const das::DasRtMoveTables &tables,
                     const das::BackendContexts &bc,
                     const std::vector<BoardSample> boards[S_COUNT]) {
  const int evalStartLines = stationaryEvalStartLines(tb.level());
  das::RtDecisionWorkspace ws;

  printf("## BM-4 truncated trajectories (h=%d, rt=%d)\n", cfg.h, cfg.rtFrames);
  printf("  %-22s %12s %12s %10s %10s\n", stratumName(0), "ms/traj_al", "ms/traj_agn",
         "deaths%", "avg_moves");
  for (int s = 0; s < S_COUNT; ++s) {
    if (boards[s].empty()) {
      printf("  %-22s %12s %12s %10s %10s\n", stratumName(s), "-", "-", "-", "-");
      continue;
    }
    double msAl = 0, msAg = 0;
    double deathsPctAl = 0, avgMovesAl = 0;
    for (int variant = 0; variant < 2; ++variant) {
      const bool aligned = (variant == 0);
      // Per-variant throwaway warmup trajectory (cold caches bias the first measurement).
      {
        const BoardSample &wb = boards[s][0];
        GameState state = das::board20ToGameState(wb.board, tb.level(), evalStartLines, bc, AGGRO);
        das::Rng wrng(cfg.seed + 777ULL);
        int cur = static_cast<int>(wrng.sampleOpeningPiece(tb.rngMode()));
        int next = static_cast<int>(wrng.sampleNextPiece(tb.rngMode(), cur));
        int charge = DAS_CHARGE_MAX;
        das::TbNnPrecomputeResult res;
        for (int t = 0; t < cfg.h; ++t) {
          if (!playoutStep(state, cur, next, charge, aligned, tb, nn, tables, ws, 1,
                           cfg.outMargin, cfg.rtFrames, bc, res)) {
            break;
          }
          state = res.afterState;
          charge = res.dasChargeAfter;
          cur = next;
          next = static_cast<int>(wrng.sampleNextPiece(tb.rngMode(), cur));
        }
      }
      WalkStats st;
      st.moves = 0;
      const double t0 = nowSec();
      for (size_t i = 0; i < boards[s].size(); ++i) {
        const BoardSample &bs = boards[s][i];
        GameState state =
            das::board20ToGameState(bs.board, tb.level(), evalStartLines, bc, AGGRO);
        das::Rng rng(cfg.seed + static_cast<uint64_t>(i) * 7919ULL +
                     static_cast<uint64_t>(variant) * 31ULL);
        int cur = static_cast<int>(rng.sampleOpeningPiece(tb.rngMode()));
        int next = static_cast<int>(rng.sampleNextPiece(tb.rngMode(), cur));
        int charge = DAS_CHARGE_MAX;
        int moves = 0;
        das::TbNnPrecomputeResult res;
        ++st.trajs;
        for (int t = 0; t < cfg.h; ++t) {
          if (!playoutStep(state, cur, next, charge, aligned, tb, nn, tables, ws, 1,
                           cfg.outMargin, cfg.rtFrames, bc, res)) {
            ++st.deaths;
            break;
          }
          ++moves;
          state = res.afterState;
          charge = res.dasChargeAfter;
          cur = next;
          next = static_cast<int>(rng.sampleNextPiece(tb.rngMode(), cur));
        }
        st.moves += moves;
      }
      const double ms = (nowSec() - t0) * 1e3 / static_cast<double>(st.trajs);
      const double deaths =
          100.0 * static_cast<double>(st.deaths) / static_cast<double>(st.trajs);
      const double avg = static_cast<double>(st.moves) / static_cast<double>(st.trajs);
      if (aligned) {
        msAl = ms;
        deathsPctAl = deaths;
        avgMovesAl = avg;
      } else {
        msAg = ms;
      }
    }
    printf("  %-22s %12.2f %12.2f %10.1f %10.1f\n", stratumName(s), msAl, msAg, deathsPctAl,
           avgMovesAl);
  }
  printf("  (deaths%% and avg_moves from the ALIGNED variant; _al = charge threaded,\n"
         "   _agn = reset; per-variant warmup trajectories excluded from timing)\n");
  return 0;
}

// ---------------- BM-5: node sharing / memoization factor ----------------

struct NodeKey {
  BoardKey k;
  uint8_t piece;
  uint8_t charge;
  bool operator==(const NodeKey &o) const noexcept {
    return k == o.k && piece == o.piece && charge == o.charge;
  }
};

struct NodeKeyHash {
  std::size_t operator()(const NodeKey &n) const noexcept {
    return static_cast<std::size_t>(
        das::hashBoardKeyShard(n.k) ^
        (0x9E3779B97F4A7C15ULL * (static_cast<uint64_t>(n.piece) + 1ULL)) ^
        (0xBF58476D1CE4E5BULL * (static_cast<uint64_t>(n.charge) + 1ULL)));
  }
};

static int benchNodes(const BenchConfig &cfg, const das::IndexedDasRtTablebase &tb,
                      const das::TinyDasNet &nn, const das::DasRtMoveTables &tables,
                      const das::BackendContexts &bc,
                      const std::vector<BoardSample> boards[S_COUNT]) {
  const int evalStartLines = stationaryEvalStartLines(tb.level());
  const std::vector<const BoardSample *> roots = pickRootsRoundRobin(boards, cfg.roots);
  das::RtDecisionWorkspace ws;
  std::unordered_set<NodeKey, NodeKeyHash> distinct;
  long total = 0;
  long unkeyable = 0;
  long perLevel[64] = {0};
  long distinctPerLevel[64] = {0};

  printf("## BM-5 node sharing (roots=%ld round-robin across strata, seqs/root=%ld, h=%d,\n"
         "   greedy ply1, aligned)\n",
         static_cast<long>(roots.size()), cfg.m, cfg.h);
  long rootIdx = 0;
  for (const BoardSample *bs : roots) {
    GameState state = das::board20ToGameState(bs->board, tb.level(), evalStartLines, bc, AGGRO);
    das::TbNnPrecomputeResult res;
    const uint64_t rootSeed = cfg.seed + static_cast<uint64_t>(rootIdx) * 104729ULL;
    for (long seq = 0; seq < cfg.m; ++seq) {
      das::Rng rng(rootSeed + static_cast<uint64_t>(seq) * 7919ULL);
      GameState st = state;
      int cur = static_cast<int>(rng.sampleOpeningPiece(tb.rngMode()));
      int next = static_cast<int>(rng.sampleNextPiece(tb.rngMode(), cur));
      int charge = DAS_CHARGE_MAX;
      for (int t = 0; t < cfg.h; ++t) {
        // BoardKey encodes <= 9-hole boards only; >= 10-hole states are still walked
        // (production memoization would too — they are just not cacheable), counted
        // separately, and never break the trajectory.
        NodeKey nk{};
        const bool keyable = das::encodeBoardKey(st.board, nk.k);
        if (keyable) {
          nk.piece = static_cast<uint8_t>(cur);
          nk.charge = static_cast<uint8_t>(charge);
          ++total;
          ++perLevel[t];
          if (distinct.insert(nk).second) {
            ++distinctPerLevel[t];
          }
        } else {
          ++unkeyable;
        }
        if (!playoutStep(st, cur, next, charge, true, tb, nn, tables, ws, 1, cfg.outMargin,
                         cfg.rtFrames, bc, res)) {
          break;
        }
        st = res.afterState;
        charge = res.dasChargeAfter;
        cur = next;
        next = static_cast<int>(rng.sampleNextPiece(tb.rngMode(), cur));
      }
    }
    ++rootIdx;
  }
  printf("  total keyable nodes=%ld distinct=%ld sharing factor=%.2fx | unkeyable(>=10-hole)\n"
         "  visits=%ld (%.2f%% of all steps, unmemoizable under axis C2)\n",
         total, static_cast<long>(distinct.size()),
         total > 0 ? static_cast<double>(total) / static_cast<double>(distinct.size()) : 0.0,
         unkeyable,
         (total + unkeyable) > 0
             ? 100.0 * static_cast<double>(unkeyable) / static_cast<double>(total + unkeyable)
             : 0.0);
  printf("  per-move-level distinct/total:\n");
  for (int t = 0; t < cfg.h; ++t) {
    if (perLevel[t] > 0) {
      printf("    move %d : %ld / %ld (%.1f%% new)\n", t, distinctPerLevel[t], perLevel[t],
             100.0 * static_cast<double>(distinctPerLevel[t]) / static_cast<double>(perLevel[t]));
    }
  }
  printf("  (sharing factor = memoization upper bound for D2/D3; per-level new%% shows where\n"
         "   the tree fans out)\n");
  return 0;
}

// ---------------- BM-7: end-to-end mini-run ----------------

static int benchMini(const BenchConfig &cfg, const das::IndexedDasRtTablebase &tb,
                     const das::TinyDasNet &nn, const das::DasRtMoveTables &tables,
                     const das::BackendContexts &bc,
                     const std::vector<BoardSample> boards[S_COUNT]) {
  const int evalStartLines = stationaryEvalStartLines(tb.level());
  const std::vector<const BoardSample *> roots = pickRootsRoundRobin(boards, cfg.miniBoards);
  if (roots.empty()) {
    fprintf(stderr, "No boards loaded\n");
    return 1;
  }

  const int poolThreads = std::max(1, std::min(cfg.threads, static_cast<int>(roots.size())));
  das::detail::PersistentWorkerPool pool(poolThreads);
  std::atomic<long> trajCount{0};
  std::atomic<long> moveCount{0};
  std::atomic<long> deathCount{0};
  const long seqsPerBoard = cfg.m;

  printf("## BM-7 mini-run (boards=%ld round-robin across strata, seqs/board=%ld, h=%d,\n"
         "   threads=%d, greedy ply1 aligned)\n",
         static_cast<long>(roots.size()), seqsPerBoard, cfg.h, poolThreads);
  fflush(stdout);

  auto walkRoots = [&](size_t begin, size_t end, long maxSeqs) {
    das::RtDecisionWorkspace ws;
    das::TbNnPrecomputeResult res;
    for (size_t ri = begin; ri < end; ++ri) {
      const BoardSample *bs = roots[ri];
      for (long seq = 0; seq < seqsPerBoard && seq < maxSeqs; ++seq) {
        GameState state =
            das::board20ToGameState(bs->board, tb.level(), evalStartLines, bc, AGGRO);
        das::Rng rng(cfg.seed + static_cast<uint64_t>(ri) * 104729ULL +
                     static_cast<uint64_t>(seq) * 7919ULL);
        int cur = static_cast<int>(rng.sampleOpeningPiece(tb.rngMode()));
        int next = static_cast<int>(rng.sampleNextPiece(tb.rngMode(), cur));
        int charge = DAS_CHARGE_MAX;
        ++trajCount;
        for (int t = 0; t < cfg.h; ++t) {
          if (!playoutStep(state, cur, next, charge, true, tb, nn, tables, ws, 1, cfg.outMargin,
                           cfg.rtFrames, bc, res)) {
            ++deathCount;
            break;
          }
          ++moveCount;
          state = res.afterState;
          charge = res.dasChargeAfter;
          cur = next;
          next = static_cast<int>(rng.sampleNextPiece(tb.rngMode(), cur));
        }
      }
    }
  };

  // Warmup OUTSIDE the timed region: first poolThreads roots x 2 sequences (hot workspaces,
  // caches, pool workers) so the measured wall excludes cold-start effects. (Counters are
  // reset after this pass — warmup work never enters the reported numbers.)
  {
    const size_t warmEnd = std::min(roots.size(), static_cast<size_t>(poolThreads));
    pool.run([&](int tid) {
      const size_t span = warmEnd > 0 ? (warmEnd + static_cast<size_t>(poolThreads) - 1) /
                                            static_cast<size_t>(poolThreads)
                                      : 0;
      const size_t begin = std::min(warmEnd, static_cast<size_t>(tid) * span);
      const size_t end = std::min(warmEnd, begin + span);
      walkRoots(begin, end, 2);
    });
    // Reset counters: the warmup work must not inflate the timed run's trajectories/moves.
    trajCount.store(0);
    moveCount.store(0);
    deathCount.store(0);
  }

  const double t0 = nowSec();
  {
    // Static contiguous split (balanced: every root has identical work).
    const size_t per = (roots.size() + static_cast<size_t>(poolThreads) - 1) /
                       static_cast<size_t>(poolThreads);
    pool.run([&](int tid) {
      const size_t begin = std::min(roots.size(), static_cast<size_t>(tid) * per);
      const size_t end = std::min(roots.size(), begin + per);
      walkRoots(begin, end, seqsPerBoard);
    });
  }
  const double wall = nowSec() - t0;

  const long trajs = trajCount.load();
  const long moves = moveCount.load();
  const double avgMoves =
      trajs > 0 ? static_cast<double>(moves) / static_cast<double>(trajs) : 0.0;
  printf("  wall=%.2fs | trajectories=%ld | moves=%ld | %.0f moves/s wall | %.0f moves/s·core\n",
         wall, trajs, moves, static_cast<double>(moves) / std::max(0.001, wall),
         static_cast<double>(moves) / std::max(0.001, wall * static_cast<double>(poolThreads)));
  printf("  deaths=%ld (%.1f%% of trajectories) | avg moves/traj=%.1f (h=%d cap)\n",
         deathCount.load(),
         trajs > 0 ? 100.0 * static_cast<double>(deathCount.load()) / static_cast<double>(trajs)
                   : 0.0,
         avgMoves, cfg.h);
  printf("  model feed: per-move = %.2f ms·core; per-traj at measured avg (%.1f moves) = "
         "%.2f ms·core\n",
         moves > 0 ? wall * static_cast<double>(poolThreads) * 1e3 / static_cast<double>(moves)
                   : 0.0,
         avgMoves,
         moves > 0 ? wall * static_cast<double>(poolThreads) * 1e3 * avgMoves /
                         static_cast<double>(moves)
                   : 0.0);
  return 0;
}

// ---------------- main ----------------

} // namespace

int main(int argc, char **argv) {
  BenchConfig cfg;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto val = [&](const char *flag) -> std::string {
      const std::string p = std::string("--") + flag + "=";
      if (a.rfind(p, 0) == 0) {
        return a.substr(p.size());
      }
      return std::string();
    };
    if (a.rfind("--tb=", 0) == 0) {
      cfg.tbPath = val("tb");
    } else if (a.rfind("--nn=", 0) == 0) {
      cfg.nnPath = val("nn");
    } else if (a.rfind("--states=", 0) == 0) {
      cfg.statesPath = val("states");
    } else if (a.rfind("--sub=", 0) == 0) {
      cfg.sub = val("sub");
    } else if (a.rfind("--threads=", 0) == 0) {
      cfg.threads = std::atoi(a.c_str() + 10);
    } else if (a.rfind("--per-stratum=", 0) == 0) {
      cfg.perStratum = std::atol(a.c_str() + 14);
    } else if (a.rfind("--iters=", 0) == 0) {
      cfg.iters = std::atol(a.c_str() + 8);
    } else if (a.rfind("--h=", 0) == 0) {
      cfg.h = std::atoi(a.c_str() + 4);
    } else if (a.rfind("--m=", 0) == 0) {
      cfg.m = std::atol(a.c_str() + 4);
    } else if (a.rfind("--roots=", 0) == 0) {
      cfg.roots = std::atol(a.c_str() + 8);
    } else if (a.rfind("--boards=", 0) == 0) {
      cfg.miniBoards = std::atol(a.c_str() + 9);
    } else if (a.rfind("--rt=", 0) == 0) {
      cfg.rtFrames = std::atoi(a.c_str() + 5);
    } else if (a.rfind("--out-margin=", 0) == 0) {
      cfg.outMargin = std::atof(a.c_str() + 13);
    } else if (a.rfind("--seed=", 0) == 0) {
      cfg.seed = std::strtoull(a.c_str() + 7, nullptr, 10);
    } else {
      fprintf(stderr,
              "Unknown arg: %s\n"
              "Usage: playout_fvi_bench --sub=movegen|nneval|move|traj|nodes|mini\n"
              "  --tb=PATH        stationary SRTBV004 tablebase (e.g. data/l19/rt2_15m.tb.bin)\n"
              "  --nn=PATH        stationary SRNNV001 net (e.g. data/l19/l19_dig_r3_v3_256_d05.nn.bin)\n"
              "  --states=PATH    optional SRSTV002 state set (default: sample keys from the TB)\n"
              "  --per-stratum=N  boards per stratum (default 60)\n"
              "  --iters=N        timed iterations per micro cell (default 2000)\n"
              "  --h=N            trajectory horizon in moves (default 8)\n"
              "  --m=N            sequences per root (default 200)\n"
              "  --roots=N        BM-5 roots (default 32)\n"
              "  --boards=N       BM-7 boards (default 100)\n"
              "  --threads=N      BM-7 worker threads (default 1)\n"
              "  --rt=N           reaction-time frames (default 18)\n"
              "  --out-margin=F   chooser out-margin (default 0.10)\n"
              "  --seed=N         base RNG seed (default 12345)\n",
              a.c_str());
      return 1;
    }
  }
  if (cfg.tbPath.empty() || cfg.nnPath.empty()) {
    fprintf(stderr, "Error: --tb and --nn are required\n");
    return 1;
  }
  if (cfg.h <= 0 || cfg.h > 60) {
    fprintf(stderr, "Error: --h must be in [1, 60]\n");
    return 1;
  }
  if (cfg.iters < 1 || cfg.perStratum < 1 || cfg.m < 1 || cfg.roots < 1 || cfg.miniBoards < 1 ||
      cfg.threads < 1) {
    fprintf(stderr, "Error: --iters/--per-stratum/--m/--roots/--boards/--threads must be >= 1\n");
    return 1;
  }

  std::string err;
  das::IndexedDasRtTablebase tb;
  if (!tb.open(cfg.tbPath, &err)) {
    fprintf(stderr, "Error loading --tb: %s\n", err.c_str());
    return 1;
  }
  das::TinyDasNet nn;
  if (!nn.loadForMode(cfg.nnPath, das::PlayMode::NextBox, &err)) {
    fprintf(stderr, "Error loading --nn: %s\n", err.c_str());
    return 1;
  }
  if (nn.isFiniteHorizon()) {
    fprintf(stderr, "Error: --nn must be a stationary SRNNV001 net (got %s)\n",
            nn.formatMagicTag());
    return 1;
  }

  das::MoveSearchConfig moveCfg = das::moveConfigFromHeaderV4(tb.header());
  das::DasRtMoveTables tables(moveCfg);
  const das::BackendContexts bc = das::BackendContexts::make10Hz();

  std::vector<BoardSample> boards[S_COUNT];
  if (!loadStratifiedBoards(cfg, boards, err)) {
    fprintf(stderr, "Error sampling boards: %s\n", err.c_str());
    return 1;
  }

  if (cfg.sub == "movegen") {
    return benchMovegen(cfg, tb, boards);
  }
  if (cfg.sub == "nneval") {
    return benchNnEval(cfg, nn, boards);
  }
  if (cfg.sub == "move") {
    return benchMove(cfg, tb, nn, tables, bc, boards);
  }
  if (cfg.sub == "traj") {
    return benchTraj(cfg, tb, nn, tables, bc, boards);
  }
  if (cfg.sub == "nodes") {
    return benchNodes(cfg, tb, nn, tables, bc, boards);
  }
  if (cfg.sub == "mini") {
    return benchMini(cfg, tb, nn, tables, bc, boards);
  }
  fprintf(stderr, "Error: unknown --sub=%s (expected movegen|nneval|move|traj|nodes|mini)\n",
          cfg.sub.c_str());
  return 1;
}
