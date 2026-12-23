// Stationary Level 19 (SRTBV004 -> SRDIGT02) Stop-at-Core CRN Harvester for 18-frame RT Spatial
// Digger.
//
// Modes:
//   --mode=relabel (default):
//     Relabels root decisions from a stationary SRDIGT02 dataset (from
//     `harvest_out_of_tb_teacher_20row --roots-only`) anchored on an un-warped stationary SRTBV004
//     core tablebase:
//       - In-TB candidate moves get exact `V_TB(afterKey, nextP, endingDasBucket)` (0 rollouts).
//       - Spawn-blocked candidate moves get exact `0.0` (flag TERMINAL | SUPERVISED).
//       - Out-of-TB playable moves run M shared-CRN 18f RT rollouts (stratified on exact
//         `NES_TRANSITION_NUM[nextP][n2] / 64`, with Step 0/1/2 bit-identically hoisted)
//         playing `ply1-rt` (or `ply2-adj`) outside the core and stopping immediately upon
//         re-entering `--tb` with exact `R_earned + disc * V_TB(b_re, curP, kb)` (up to `--h-max`
//         pieces; `0.0` continuation on top-out or timeout, matching the Closed-MDP fixed point).
//     Supports `--shard=IDX/TOTAL`, `--max-decisions=N` (evenly strided subset), and exact
//     decision+child `RowsOnlyKey` exclusion (`--exclude-keys-from`), with 1T == MT determinism.
//
//   --mode=clean-anchors:
//     Emits:
//       - `--clean-count` 0-hole boards (`H = 0..11`) evenly strided across height strata from
//         `--tb`, supervised across all 14 `(nextP, dasBucket)` heads with exact `V_TB` targets
//         (1-move-per-decision SRDIGT02 records -> automatically value-only during training).
//       - `--dead-count` probe-disjoint tall slabs and spires (`H = 14..19`, 0..5 holes, strictly
//         excluding canonical OOD probe boards and `--exclude-keys-from` via exact `RowsOnlyKey`),
//         labeled via the exact same M-stream CRN stop-at-core walker.

#include "experimental/das_tablebase/cli_utils_20row.hpp"
#include "experimental/das_tablebase/dig_benchmark_dataset_20row.hpp"
#include "experimental/das_tablebase/out_of_tb_teacher_20row.hpp"
#include "experimental/das_tablebase/rt_macro_rollout.hpp"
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
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <vector>

namespace {

constexpr int MAX_HMAX = 120;

struct HarvesterConfig {
  std::string mode = "relabel"; // "relabel" or "clean-anchors"
  std::string inPath;
  std::string tbPath;
  std::string guideNnPath;
  std::string outPath;
  std::vector<std::string> excludePaths;
  das::rt_macro::RtWalkerMode walkerMode = das::rt_macro::RtWalkerMode::Ply1Rt;
  int numStreams = 64; // Positive multiple of 64 for exact NES stratification
  int hMax = 80;
  int maxDecisions = 0; // 0 = all (evenly strided when > 0)
  int shardIdx = 0;
  int shardTotal = 1;
  bool hasShard = false;
  bool hasMaxDecisions = false;
  bool hasCleanCount = false;
  bool hasDeadCount = false;
  int cleanCount = 3000;
  int deadCount = 1000;
  uint64_t seed = 64000000ULL;
  int threads = 10;
};

struct StatWalkerContext {
  const das::IndexedDasRtTablebase *tb = nullptr;
  const das::TinyDasNet *guideNn = nullptr;
  const das::DasRtMoveTables *tables = nullptr;
  das::StepDiscountTable20 disc{};
  das::detail::TransitionProbMatrix transProb{};
  das::RngMode rngMode = das::RngMode::Nes;
  das::rt_macro::RtWalkerMode walkerMode = das::rt_macro::RtWalkerMode::Ply1Rt;
  int K = 2;
  int hMax = 80;
};

struct alignas(128) StatWalkerScratch {
  das::rt_macro::RtRolloutScratch rtSc;
  std::vector<int8_t> streams; // (numStreams, hMax)
  uint16_t bOff[das::NUM_PIECES * das::NUM_PIECES + 1] = {};
  std::vector<int> bOrder;
};

// Continues a stop-at-core stationary 18f RT rollout from (startBoard, startCurP, startBucket)
// along deterministic piece stream `pieceSeq[0..remSteps-1]` (pieceSeq[0] is nextP for step 0).
double runStopAtCoreFromStep(const StatWalkerContext &ctx, const das::Board20 &startBoard,
                             int startCurP, int startBucket, const int8_t *pieceSeq, int remSteps,
                             StatWalkerScratch &sc, uint64_t &stepsOut,
                             bool &reenteredOut) noexcept {
  reenteredOut = false;
  das::Board20 board = startBoard;
  int curP = startCurP;
  int bucket = startBucket;
  double accRew = 0.0;
  double accDisc = 1.0;

  for (int step = 0; step < remSteps; ++step) {
    const int nextP = static_cast<int>(pieceSeq[step]);
    const auto dec = das::rt_macro::selectRtPreReactionAction(
        board, curP, bucket, ctx.K, *ctx.tables, *ctx.guideNn, ctx.transProb, ctx.disc, sc.rtSc);
    if (!dec.any) {
      return accRew;
    }
    int cl = dec.cellForNext[nextP];
    int kb = dec.bucketForNext[nextP];
    if (ctx.walkerMode == das::rt_macro::RtWalkerMode::Ply2PostAdj) {
      das::rt_macro::refinePostRevealEdgeAdj2Ply(dec, nextP, ctx.K, *ctx.tables, *ctx.guideNn,
                                                 ctx.transProb, ctx.disc, sc.rtSc, cl, kb);
    }
    const uint8_t lc = sc.rtSc.cellLc[cl];
    accRew += accDisc * das::REWARD_NORM_TETRIS[lc];
    accDisc *= ctx.disc.f[lc];
    ++stepsOut;

    if (sc.rtSc.cellFits[cl] != 0U) {
      const float *tbRow = ctx.tb->findRow(sc.rtSc.cellKeys[cl]);
      if (tbRow != nullptr) {
        reenteredOut = true;
        const int o = das::rtValueIndex(nextP, kb, ctx.K);
        return accRew + accDisc * static_cast<double>(tbRow[o]);
      }
    }
    board = das::Board20::fromRows(sc.rtSc.cellRows[cl]);
    curP = nextP;
    bucket = kb;
  }
  return accRew;
}

struct HoistedStep {
  das::Board20 board = das::Board20::empty();
  int bucket = 0;
  double accRew = 0.0;
  double accDisc = 1.0;
  uint64_t stepsTaken = 0;
  bool alive = false;
  bool reentered = false;
};

// Evaluates all M shared-CRN stop-at-core rollouts for one out-of-TB candidate move
// `(startBoard, startCurP = nextP, startBucket = endingDasBucket)`, hoisting Step 0 (1x) and
// Step 1 (<=7x) bit-identically across all M streams.
double evalOutMoveCrnHoisted(const StatWalkerContext &ctx, const das::Board20 &startBoard,
                             int startCurP, int startBucket, int numStreams, StatWalkerScratch &sc,
                             uint64_t &totStepsOut, uint64_t &totReenterOut) noexcept {
  // Step 0: evaluated ONCE across all 7 next pieces n2.
  HoistedStep step1[das::NUM_PIECES];
  {
    const auto dec0 = das::rt_macro::selectRtPreReactionAction(startBoard, startCurP, startBucket,
                                                               ctx.K, *ctx.tables, *ctx.guideNn,
                                                               ctx.transProb, ctx.disc, sc.rtSc);
    if (!dec0.any) {
      return 0.0;
    }
    int clByN2[das::NUM_PIECES];
    int kbByN2[das::NUM_PIECES];
    for (int n2 = 0; n2 < das::NUM_PIECES; ++n2) {
      clByN2[n2] = dec0.cellForNext[n2];
      kbByN2[n2] = dec0.bucketForNext[n2];
    }
    if (ctx.walkerMode == das::rt_macro::RtWalkerMode::Ply2PostAdj) {
      das::rt_macro::refinePostRevealEdgeAdj2PlyAll7(
          dec0, ctx.K, *ctx.tables, *ctx.guideNn, ctx.transProb, ctx.disc, sc.rtSc, clByN2, kbByN2);
    }
    for (int n2 = 0; n2 < das::NUM_PIECES; ++n2) {
      const int cl = clByN2[n2];
      const int kb = kbByN2[n2];
      const uint8_t lc = sc.rtSc.cellLc[cl];
      HoistedStep &s1 = step1[n2];
      s1.accRew = das::REWARD_NORM_TETRIS[lc];
      s1.accDisc = ctx.disc.f[lc];
      s1.stepsTaken = 1;
      if (sc.rtSc.cellFits[cl] != 0U) {
        const float *tbRow = ctx.tb->findRow(sc.rtSc.cellKeys[cl]);
        if (tbRow != nullptr) {
          s1.accRew += s1.accDisc * static_cast<double>(tbRow[das::rtValueIndex(n2, kb, ctx.K)]);
          s1.reentered = true;
          s1.alive = false;
          continue;
        }
      }
      if (ctx.hMax <= 1) {
        s1.alive = false;
        continue;
      }
      s1.board = das::Board20::fromRows(sc.rtSc.cellRows[cl]);
      s1.bucket = kb;
      s1.alive = true;
    }
  }

  // Step 1: evaluated at most 7 times (once per surviving non-reentered n2).
  HoistedStep step2[das::NUM_PIECES][das::NUM_PIECES];
  for (int n2 = 0; n2 < das::NUM_PIECES; ++n2) {
    const HoistedStep &s1 = step1[n2];
    if (!s1.alive) {
      for (int n3 = 0; n3 < das::NUM_PIECES; ++n3) {
        step2[n2][n3] = s1;
      }
      continue;
    }
    const auto dec1 =
        das::rt_macro::selectRtPreReactionAction(s1.board, n2, s1.bucket, ctx.K, *ctx.tables,
                                                 *ctx.guideNn, ctx.transProb, ctx.disc, sc.rtSc);
    if (!dec1.any) {
      for (int n3 = 0; n3 < das::NUM_PIECES; ++n3) {
        HoistedStep dead = s1;
        dead.alive = false;
        step2[n2][n3] = dead;
      }
      continue;
    }
    int clByN3[das::NUM_PIECES];
    int kbByN3[das::NUM_PIECES];
    for (int n3 = 0; n3 < das::NUM_PIECES; ++n3) {
      clByN3[n3] = dec1.cellForNext[n3];
      kbByN3[n3] = dec1.bucketForNext[n3];
    }
    if (ctx.walkerMode == das::rt_macro::RtWalkerMode::Ply2PostAdj) {
      das::rt_macro::refinePostRevealEdgeAdj2PlyAll7(
          dec1, ctx.K, *ctx.tables, *ctx.guideNn, ctx.transProb, ctx.disc, sc.rtSc, clByN3, kbByN3);
    }
    for (int n3 = 0; n3 < das::NUM_PIECES; ++n3) {
      const int cl = clByN3[n3];
      const int kb = kbByN3[n3];
      const uint8_t lc = sc.rtSc.cellLc[cl];
      HoistedStep &s2 = step2[n2][n3];
      s2.accRew = s1.accRew + s1.accDisc * das::REWARD_NORM_TETRIS[lc];
      s2.accDisc = s1.accDisc * ctx.disc.f[lc];
      s2.stepsTaken = s1.stepsTaken + 1;
      if (sc.rtSc.cellFits[cl] != 0U) {
        const float *tbRow = ctx.tb->findRow(sc.rtSc.cellKeys[cl]);
        if (tbRow != nullptr) {
          s2.accRew += s2.accDisc * static_cast<double>(tbRow[das::rtValueIndex(n3, kb, ctx.K)]);
          s2.reentered = true;
          s2.alive = false;
          continue;
        }
      }
      if (ctx.hMax <= 2) {
        s2.alive = false;
        continue;
      }
      s2.board = das::Board20::fromRows(sc.rtSc.cellRows[cl]);
      s2.bucket = kb;
      s2.alive = true;
    }
  }

  // Step 2+: bucket streams by (seq[0], seq[1]) so shared (n2, n3) prefixes hoist Step 2 once.
  double sumVal = 0.0;
  if (ctx.hMax <= 2) {
    for (int r = 0; r < numStreams; ++r) {
      const int8_t *seq =
          sc.streams.data() + static_cast<size_t>(r) * static_cast<size_t>(ctx.hMax);
      const int n2 = static_cast<int>(seq[0]);
      const int n3 = (ctx.hMax >= 2) ? static_cast<int>(seq[1]) : 0;
      const HoistedStep &s2 = (ctx.hMax >= 2) ? step2[n2][n3] : step1[n2];
      totStepsOut += s2.stepsTaken;
      sumVal += s2.accRew;
      if (s2.reentered) {
        ++totReenterOut;
      }
    }
    return sumVal / static_cast<double>(numStreams);
  }

  const uint16_t *bOff = sc.bOff;
  const std::vector<int> &bOrder = sc.bOrder;

  for (int n2 = 0; n2 < das::NUM_PIECES; ++n2) {
    for (int n3 = 0; n3 < das::NUM_PIECES; ++n3) {
      const int pIdx = n2 * das::NUM_PIECES + n3;
      const uint16_t beg = bOff[pIdx];
      const uint16_t end = bOff[pIdx + 1];
      const uint16_t cnt = static_cast<uint16_t>(end - beg);
      if (cnt == 0U) {
        continue;
      }
      const HoistedStep &s2 = step2[n2][n3];
      if (!s2.alive) {
        totStepsOut += static_cast<uint64_t>(cnt) * s2.stepsTaken;
        if (s2.reentered) {
          totReenterOut += static_cast<uint64_t>(cnt);
        }
        sumVal += static_cast<double>(cnt) * s2.accRew;
        continue;
      }
      if (cnt == 1U || ctx.hMax <= 3) {
        for (uint16_t bi = beg; bi < end; ++bi) {
          const int r = bOrder[bi];
          const int8_t *seq =
              sc.streams.data() + static_cast<size_t>(r) * static_cast<size_t>(ctx.hMax);
          totStepsOut += s2.stepsTaken;
          uint64_t remSteps = 0;
          bool remReentered = false;
          const double remVal = runStopAtCoreFromStep(ctx, s2.board, n3, s2.bucket, seq + 2,
                                                      ctx.hMax - 2, sc, remSteps, remReentered);
          totStepsOut += remSteps;
          if (remReentered) {
            ++totReenterOut;
          }
          sumVal += s2.accRew + s2.accDisc * remVal;
        }
        continue;
      }

      // Hoist Step 2 once for this shared (n2, n3) bucket (cnt >= 2 streams).
      const auto dec2 =
          das::rt_macro::selectRtPreReactionAction(s2.board, n3, s2.bucket, ctx.K, *ctx.tables,
                                                   *ctx.guideNn, ctx.transProb, ctx.disc, sc.rtSc);
      if (!dec2.any) {
        totStepsOut += static_cast<uint64_t>(cnt) * s2.stepsTaken;
        sumVal += static_cast<double>(cnt) * s2.accRew;
        continue;
      }
      int clByN4[das::NUM_PIECES];
      int kbByN4[das::NUM_PIECES];
      for (int n4 = 0; n4 < das::NUM_PIECES; ++n4) {
        clByN4[n4] = dec2.cellForNext[n4];
        kbByN4[n4] = dec2.bucketForNext[n4];
      }
      if (ctx.walkerMode == das::rt_macro::RtWalkerMode::Ply2PostAdj) {
        das::rt_macro::refinePostRevealEdgeAdj2PlyAll7(dec2, ctx.K, *ctx.tables, *ctx.guideNn,
                                                       ctx.transProb, ctx.disc, sc.rtSc, clByN4,
                                                       kbByN4);
      }
      HoistedStep step3[das::NUM_PIECES];
      for (int n4 = 0; n4 < das::NUM_PIECES; ++n4) {
        const int cl = clByN4[n4];
        const int kb = kbByN4[n4];
        const uint8_t lc = sc.rtSc.cellLc[cl];
        HoistedStep &s3 = step3[n4];
        s3.accRew = s2.accRew + s2.accDisc * das::REWARD_NORM_TETRIS[lc];
        s3.accDisc = s2.accDisc * ctx.disc.f[lc];
        s3.stepsTaken = s2.stepsTaken + 1;
        if (sc.rtSc.cellFits[cl] != 0U) {
          const float *tbRow = ctx.tb->findRow(sc.rtSc.cellKeys[cl]);
          if (tbRow != nullptr) {
            s3.accRew += s3.accDisc * static_cast<double>(tbRow[das::rtValueIndex(n4, kb, ctx.K)]);
            s3.reentered = true;
            s3.alive = false;
            continue;
          }
        }
        s3.board = das::Board20::fromRows(sc.rtSc.cellRows[cl]);
        s3.bucket = kb;
        s3.alive = true;
      }
      for (uint16_t bi = beg; bi < end; ++bi) {
        const int r = bOrder[bi];
        const int8_t *seq =
            sc.streams.data() + static_cast<size_t>(r) * static_cast<size_t>(ctx.hMax);
        const int n4 = static_cast<int>(seq[2]);
        const HoistedStep &s3 = step3[n4];
        totStepsOut += s3.stepsTaken;
        if (!s3.alive) {
          sumVal += s3.accRew;
          if (s3.reentered) {
            ++totReenterOut;
          }
          continue;
        }
        uint64_t remSteps = 0;
        bool remReentered = false;
        const double remVal = runStopAtCoreFromStep(ctx, s3.board, n4, s3.bucket, seq + 3,
                                                    ctx.hMax - 3, sc, remSteps, remReentered);
        totStepsOut += remSteps;
        if (remReentered) {
          ++totReenterOut;
        }
        sumVal += s3.accRew + s3.accDisc * remVal;
      }
    }
  }
  return sumVal / static_cast<double>(numStreams);
}

void buildStratifiedStreams(int startCurP, int numStreams, int hMax, uint64_t baseSeed,
                            das::RngMode rngMode, StatWalkerScratch &sc) {
  auto &streamsOut = sc.streams;
  streamsOut.resize(static_cast<size_t>(numStreams) * static_cast<size_t>(hMax));
  const int reps = numStreams / das::NES_TRANSITION_DENOM;
  int r = 0;
  for (int n2 = 0; n2 < das::NUM_PIECES; ++n2) {
    const int cnt = (rngMode == das::RngMode::Nes) ? (das::NES_TRANSITION_NUM[startCurP][n2] * reps)
                                                   : (numStreams / das::NUM_PIECES);
    for (int j = 0; j < cnt; ++j, ++r) {
      int8_t *seq = streamsOut.data() + static_cast<size_t>(r) * static_cast<size_t>(hMax);
      seq[0] = static_cast<int8_t>(n2);
      das::Rng rng(das::detail::splitmix64Mix(
          baseSeed ^ (static_cast<uint64_t>(r) * 0x9E3779B97F4A7C15ULL)));
      int prev = n2;
      for (int s = 1; s < hMax; ++s) {
        prev = rng.sampleNextPiece(rngMode, prev);
        seq[s] = static_cast<int8_t>(prev);
      }
    }
  }
  while (r < numStreams) {
    int8_t *seq = streamsOut.data() + static_cast<size_t>(r) * static_cast<size_t>(hMax);
    das::Rng rng(
        das::detail::splitmix64Mix(baseSeed ^ (static_cast<uint64_t>(r) * 0x9E3779B97F4A7C15ULL)));
    int prev = startCurP;
    for (int s = 0; s < hMax; ++s) {
      prev = rng.sampleNextPiece(rngMode, prev);
      seq[s] = static_cast<int8_t>(prev);
    }
    ++r;
  }
  // Precompute (seq[0], seq[1]) stream prefix buckets once per decision (reused across all moves).
  constexpr int NUM_PAIRS = das::NUM_PIECES * das::NUM_PIECES;
  if (hMax >= 2) {
    uint16_t bCnt[NUM_PAIRS] = {};
    for (int ri = 0; ri < numStreams; ++ri) {
      const int8_t *seq = streamsOut.data() + static_cast<size_t>(ri) * static_cast<size_t>(hMax);
      ++bCnt[static_cast<int>(seq[0]) * das::NUM_PIECES + static_cast<int>(seq[1])];
    }
    sc.bOff[0] = 0U;
    for (int p = 0; p < NUM_PAIRS; ++p) {
      sc.bOff[p + 1] = static_cast<uint16_t>(sc.bOff[p] + bCnt[p]);
    }
    sc.bOrder.resize(static_cast<size_t>(numStreams));
    uint16_t bCur[NUM_PAIRS];
    std::memcpy(bCur, sc.bOff, sizeof(bCur));
    for (int ri = 0; ri < numStreams; ++ri) {
      const int8_t *seq = streamsOut.data() + static_cast<size_t>(ri) * static_cast<size_t>(hMax);
      const int pIdx = static_cast<int>(seq[0]) * das::NUM_PIECES + static_cast<int>(seq[1]);
      sc.bOrder[bCur[pIdx]++] = ri;
    }
  }
}

void insertCanonicalOodProbes(das::OutOfTbBoardKeySet &excl) {
  auto makeClean = [](int h, uint16_t out[das::BOARD_ROWS]) {
    std::memset(out, 0, sizeof(uint16_t) * das::BOARD_ROWS);
    for (int r = das::BOARD_ROWS - h; r < das::BOARD_ROWS; ++r) {
      out[r] = 0x3FEU;
    }
  };
  uint16_t rows[das::BOARD_ROWS];
  for (int h : {8, 10, 12, 14, 16, 18}) {
    makeClean(h, rows);
    excl.insertRows(rows);
  }
  // 3hole_H12
  makeClean(12, rows);
  for (int k = 0; k < 3; ++k) {
    const int r = 19 - k;
    const int c = (k * 3) % 8;
    rows[r] &= static_cast<uint16_t>(~(1U << (9 - c)) & 0x3FFU);
  }
  excl.insertRows(rows);
  // H16_5h
  makeClean(16, rows);
  constexpr int H16_5H_COORDS[5][2] = {{19, 2}, {18, 5}, {17, 7}, {16, 1}, {15, 4}};
  for (const auto &rc : H16_5H_COORDS) {
    rows[rc[0]] &= static_cast<uint16_t>(~(1U << (9 - rc[1])) & 0x3FFU);
  }
  excl.insertRows(rows);
  // spire_H18 (both canonical 3-wide 0x070 and 4-wide 0x078)
  for (uint16_t sm : {static_cast<uint16_t>(0x070U), static_cast<uint16_t>(0x078U)}) {
    std::memset(rows, 0, sizeof(rows));
    for (int r = 2; r < das::BOARD_ROWS; ++r) {
      rows[r] = sm;
    }
    excl.insertRows(rows);
  }
}

bool parseShardSpec(std::string_view s, int &idxOut, int &totOut) {
  const size_t slash = s.find('/');
  if (slash == std::string_view::npos || slash == 0 || slash + 1 >= s.size()) {
    return false;
  }
  int idx = -1, tot = -1;
  if (!das::cli::parseStrictInt(s.substr(0, slash), idx)
      || !das::cli::parseStrictInt(s.substr(slash + 1), tot)
      || tot <= 0
      || idx < 0
      || idx >= tot) {
    return false;
  }
  idxOut = idx;
  totOut = tot;
  return true;
}

bool loadExclusionPaths(const std::vector<std::string> &paths, das::OutOfTbBoardKeySet &exclOut,
                        std::string *errOut) {
  for (const std::string &p : paths) {
    const std::string magic = das::peekFileMagic(p);
    if (magic.size() == 8
        && (std::memcmp(magic.data(), das::DIG_DATASET_V2_MAGIC, 8) == 0
            || std::memcmp(magic.data(), das::DIG_DATASET_V1_MAGIC, 8) == 0)) {
      das::DigDatasetHeaderV2 dh{};
      std::vector<das::DigState20> ds;
      if (!das::loadDigDataset(p, dh, ds, errOut)) {
        return false;
      }
      for (const auto &st : ds) {
        exclOut.insertRows(st.rows);
      }
    } else {
      das::OutOfTbTeacherDataset td;
      if (!das::loadOutOfTbTeacherDataset(p, td, errOut)) {
        return false;
      }
      exclOut.insertAllDecisionAndMoveBoards(td);
    }
  }
  return true;
}

void printUsage(FILE *stream, const char *prog) {
  fprintf(
      stream,
      "Usage: %s --mode=relabel|clean-anchors --tb=SRTBV004 --guide-nn=SRNNV001 --out=OUT [opts]\n"
      "  --in=PATH                Input SRDIGT02 root decisions (required for --mode=relabel)\n"
      "  --exclude-keys-from=P,.. Exact RowsOnlyKey exclusion (SRDIG002/SRDIGT02)\n"
      "  --walker=ply1-rt|ply2-adj Rollout walker outside core (default ply1-rt)\n"
      "  --streams=N              Stratified CRN streams (multiple of 64, default 64)\n"
      "  --h-max=N                Max stop-at-core rollout pieces (default 80, max %d)\n"
      "  --shard=IDX/TOTAL        Deterministic shard slice (--mode=relabel only)\n"
      "  --max-decisions=N        Evenly strided timing subset (--mode=relabel only)\n"
      "  --clean-count=N          0-hole TB boards x 14 heads (--mode=clean-anchors, default "
      "3000)\n"
      "  --dead-count=N           Probe-disjoint H=14..19 slabs (--mode=clean-anchors, default "
      "1000)\n"
      "  --seed=U64               Base RNG seed (default 64000000)\n"
      "  --threads=N              Worker threads (default 10)\n",
      prog, MAX_HMAX);
}

int runRelabel(const HarvesterConfig &cfg, const StatWalkerContext &ctx,
               das::OutOfTbBoardKeySet excl) {
  insertCanonicalOodProbes(excl);
  std::string err;
  das::OutOfTbTeacherDataset inDs;
  if (!das::loadOutOfTbTeacherDataset(cfg.inPath, inDs, &err)) {
    fprintf(stderr, "Error loading --in: %s\n", err.c_str());
    return 1;
  }
  if (inDs.isFiniteHorizon()
      || !das::outOfTbTeacherHeaderMatchesRtTbForRelabel(inDs.header, ctx.tb->header(), &err,
                                                         "--in")) {
    fprintf(stderr, "Error: %s\n", err.empty() ? "--in SRDIGT02 mismatches --tb" : err.c_str());
    return 1;
  }

  // Select decisions (exact decision+child RowsOnlyKey exclusion + shard or strided subset).
  std::vector<size_t> selected;
  selected.reserve(inDs.decisions.size());
  size_t skippedExcl = 0;
  for (size_t di = 0; di < inDs.decisions.size(); ++di) {
    bool excluded = false;
    if (!excl.empty()) {
      const auto &d = inDs.decisions[di];
      if (excl.containsRows(d.rows)) {
        excluded = true;
      } else {
        const size_t mvOff = static_cast<size_t>(d.moveOffset);
        const size_t mvCnt = static_cast<size_t>(d.moveCount);
        for (size_t mi = 0; mi < mvCnt; ++mi) {
          if (excl.containsRows(inDs.moves[mvOff + mi].afterRows)) {
            excluded = true;
            break;
          }
        }
      }
    }
    if (excluded) {
      ++skippedExcl;
      continue;
    }
    if (cfg.hasShard) {
      if (static_cast<int>(di % static_cast<size_t>(cfg.shardTotal)) != cfg.shardIdx) {
        continue;
      }
    }
    selected.push_back(di);
  }
  if (cfg.maxDecisions > 0 && static_cast<size_t>(cfg.maxDecisions) < selected.size()) {
    std::vector<size_t> strided;
    strided.reserve(static_cast<size_t>(cfg.maxDecisions));
    const size_t total = selected.size();
    for (int k = 0; k < cfg.maxDecisions; ++k) {
      const size_t idx = (static_cast<size_t>(k) * total) / static_cast<size_t>(cfg.maxDecisions);
      strided.push_back(selected[idx]);
    }
    selected.swap(strided);
  }
  if (selected.empty()) {
    fprintf(stderr, "Error: 0 decisions selected for relabeling\n");
    return 1;
  }

  printf("=== Stationary L19 CRN Relabeler (SRTBV004 -> SRDIGT02) ===\n");
  printf("Input: %zu/%zu dec (excl=%zu) | TB: %zu boards (E=%.5f) | walker=%s M=%d hMax=%d | "
         "threads=%d\n",
         selected.size(), inDs.decisions.size(), skippedExcl, static_cast<size_t>(ctx.tb->size()),
         ctx.tb->emptyBoardValue(), das::rt_macro::rtWalkerModeName(ctx.walkerMode), cfg.numStreams,
         cfg.hMax, cfg.threads);
  fflush(stdout);

  struct LabeledDec {
    das::OutOfTbTeacherDecisionRec rec{};
    std::vector<das::OutOfTbTeacherMoveRec> moves;
  };
  std::vector<LabeledDec> outDecs(selected.size());
  std::atomic<size_t> nextIdx{0};
  std::atomic<size_t> doneDec{0};
  std::atomic<uint64_t> totOutMoves{0}, totInTbMoves{0}, totTermMoves{0}, totRollouts{0},
      totSteps{0}, totReenter{0};

  das::detail::PersistentWorkerPool pool(cfg.threads);
  const auto t0 = std::chrono::steady_clock::now();
  const size_t nSel = selected.size();

  pool.run([&](int /*tid*/) {
    auto sc = std::make_unique<StatWalkerScratch>();
    while (true) {
      const size_t si = nextIdx.fetch_add(1, std::memory_order_relaxed);
      if (si >= nSel) {
        break;
      }
      const size_t origDi = selected[si];
      const auto &srcDec = inDs.decisions[origDi];
      const int nextP = static_cast<int>(srcDec.nextPiece);
      const uint64_t decSeed = das::detail::splitmix64Mix(
          cfg.seed ^ (static_cast<uint64_t>(origDi) * 0xBF58476D1CE4E5B9ULL));
      buildStratifiedStreams(nextP, cfg.numStreams, ctx.hMax, decSeed, ctx.rngMode, *sc);

      LabeledDec &dst = outDecs[si];
      dst.rec = srcDec;
      dst.rec.hasRolloutQ = 1U;
      dst.rec.lines = 0U;
      dst.rec.reserved0 = 0U;
      dst.rec.reserved1 = 0U;

      const size_t mvOff = static_cast<size_t>(srcDec.moveOffset);
      const size_t mvCnt = static_cast<size_t>(srcDec.moveCount);
      dst.moves.resize(mvCnt);

      double bestQ = -1.0;
      uint64_t lOut = 0, lIn = 0, lTerm = 0, lRo = 0, lSteps = 0, lRe = 0;

      for (size_t mi = 0; mi < mvCnt; ++mi) {
        das::OutOfTbTeacherMoveRec mr = inDs.moves[mvOff + mi];
        const uint8_t lc = mr.linesCleared;
        const int kb = static_cast<int>(mr.endingDasBucket);
        const double rew = das::REWARD_NORM_TETRIS[lc];
        const double dFac = ctx.disc.f[lc];
        const das::Board20 bAfter = das::Board20::fromRows(mr.afterRows);
        const bool canSpawn =
            !das::collides20(bAfter, nextP, das::SPAWN_COL, das::PIECES_20[nextP].initialY, 0);

        das::BoardKey kAfter{};
        const bool fits =
            das::encodeBoardKey(mr.afterRows, kAfter, static_cast<int>(bAfter.topNonEmptyRow));
        const float *tbRow = fits ? ctx.tb->findRow(kAfter) : nullptr;

        double contVal = 0.0;
        uint8_t flags = das::OUT_OF_TB_MOVE_FLAG_SUPERVISED;
        if (!canSpawn) {
          contVal = 0.0;
          flags |= das::OUT_OF_TB_MOVE_FLAG_TERMINAL;
          ++lTerm;
        } else if (tbRow != nullptr) {
          contVal = std::max(0.0, static_cast<double>(tbRow[das::rtValueIndex(nextP, kb, ctx.K)]));
          flags |= das::OUT_OF_TB_MOVE_FLAG_IN_TB;
          ++lIn;
        } else {
          contVal = evalOutMoveCrnHoisted(ctx, bAfter, nextP, kb, cfg.numStreams, *sc, lSteps, lRe);
          ++lOut;
          lRo += static_cast<uint64_t>(cfg.numStreams);
        }

        const double qVal = rew + dFac * contVal;
        mr.flags = flags;
        mr.contBellman = static_cast<float>(contVal);
        mr.qBellman = static_cast<float>(qVal);
        mr.qRollout = static_cast<float>(qVal);
        dst.moves[mi] = mr;
        if (qVal > bestQ) {
          bestQ = qVal;
        }
      }
      dst.rec.vParentBellman = static_cast<float>(std::max(0.0, bestQ));

      totOutMoves.fetch_add(lOut, std::memory_order_relaxed);
      totInTbMoves.fetch_add(lIn, std::memory_order_relaxed);
      totTermMoves.fetch_add(lTerm, std::memory_order_relaxed);
      totRollouts.fetch_add(lRo, std::memory_order_relaxed);
      totSteps.fetch_add(lSteps, std::memory_order_relaxed);
      totReenter.fetch_add(lRe, std::memory_order_relaxed);

      const size_t done = doneDec.fetch_add(1, std::memory_order_relaxed) + 1;
      if (done % 200 == 0 || done == nSel) {
        const double el =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const double rate = static_cast<double>(done) / std::max(1e-6, el);
        const double etaMin = static_cast<double>(nSel - done) / std::max(1e-6, rate) / 60.0;
        const uint64_t ro = totRollouts.load(std::memory_order_relaxed);
        const uint64_t re = totReenter.load(std::memory_order_relaxed);
        const uint64_t st = totSteps.load(std::memory_order_relaxed);
        fprintf(stderr,
                "  [rt-l19-crn] %zu/%zu (%.1f%%) | %.2f dec/s | %.0f ro/s | re=%.1f%% "
                "meanPcs=%.2f | %.1fs elapsed, ETA %.1fm\n",
                done, nSel, 100.0 * static_cast<double>(done) / static_cast<double>(nSel), rate,
                static_cast<double>(ro) / std::max(1e-6, el),
                100.0 * static_cast<double>(re) / std::max(1.0, static_cast<double>(ro)),
                static_cast<double>(st) / std::max(1.0, static_cast<double>(ro)), el, etaMin);
        fflush(stderr);
      }
    }
  });

  das::OutOfTbTeacherDataset outDs{};
  outDs.decisions.reserve(nSel);
  size_t totOutMovesPacked = 0;
  for (size_t si = 0; si < nSel; ++si) {
    totOutMovesPacked += outDecs[si].moves.size();
  }
  outDs.moves.reserve(totOutMovesPacked);
  for (size_t si = 0; si < nSel; ++si) {
    auto &ld = outDecs[si];
    if (ld.moves.empty()) {
      continue;
    }
    ld.rec.moveOffset = static_cast<uint32_t>(outDs.moves.size());
    ld.rec.moveCount = static_cast<uint16_t>(ld.moves.size());
    outDs.decisions.push_back(ld.rec);
    outDs.moves.insert(outDs.moves.end(), ld.moves.begin(), ld.moves.end());
  }
  outDs.header = das::makeOutOfTbTeacherHeaderRt(static_cast<uint32_t>(outDs.decisions.size()),
                                                 static_cast<uint32_t>(outDs.moves.size()),
                                                 ctx.tb->header(), cfg.seed);
  outDs.header.rolloutHorizon = static_cast<uint32_t>(cfg.hMax);
  outDs.header.rolloutCount = static_cast<uint32_t>(cfg.numStreams);

  if (!das::writeOutOfTbTeacherDataset(cfg.outPath, outDs, &err)) {
    fprintf(stderr, "Error writing SRDIGT02: %s\n", err.c_str());
    return 1;
  }
  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  printf("Saved %zu decisions (%zu moves: inTb=%llu out=%llu term=%llu) -> %s in %.1fs "
         "(%.2f dec/s, %.0f ro/s, re=%.2f%%)\n",
         outDs.decisions.size(), outDs.moves.size(),
         static_cast<unsigned long long>(totInTbMoves.load()),
         static_cast<unsigned long long>(totOutMoves.load()),
         static_cast<unsigned long long>(totTermMoves.load()), cfg.outPath.c_str(), sec,
         static_cast<double>(outDs.decisions.size()) / std::max(1e-6, sec),
         static_cast<double>(totRollouts.load()) / std::max(1e-6, sec),
         100.0
             * static_cast<double>(totReenter.load())
             / std::max(1.0, static_cast<double>(totRollouts.load())));
  return 0;
}

int runCleanAnchors(const HarvesterConfig &cfg, const StatWalkerContext &ctx,
                    das::OutOfTbBoardKeySet excl) {
  insertCanonicalOodProbes(excl);

  struct CleanAnchorRec {
    uint16_t rows[das::BOARD_ROWS];
    float vals[das::MAX_RT_VALUES_PER_BOARD];
  };
  std::vector<CleanAnchorRec> cleanAnchors;
  if (cfg.cleanCount > 0) {
    std::string mapErr;
    das::MappedDasRtTablebase tbMap;
    if (!tbMap.open(cfg.tbPath, &mapErr)) {
      fprintf(stderr, "Error mmap-opening --tb for clean anchors: %s\n", mapErr.c_str());
      return 1;
    }
    tbMap.adviseSequential();

    // 1. Sample clean 0-hole boards (H = 0..11) from TB stratified across height buckets.
    std::array<std::vector<uint32_t>, 12> byHeight;
    const uint64_t nTb = tbMap.size();
    for (uint64_t bi = 0; bi < nTb; ++bi) {
      const das::BoardKey bk = tbMap.keyAt(bi);
      if (das::boardKeyNumHoles(bk) != 0) {
        continue;
      }
      const das::Board20 b = das::Board20::fromKey(bk);
      const int h = (b.topNonEmptyRow < das::BOARD_ROWS) ? (das::BOARD_ROWS - b.topNonEmptyRow) : 0;
      if (h >= 0 && h <= 11 && !excl.containsRows(b.rows())) {
        byHeight[static_cast<size_t>(h)].push_back(static_cast<uint32_t>(bi));
      }
    }

    std::vector<uint32_t> cleanBids;
    const int perH = std::max(1, cfg.cleanCount / 12);
    for (int h = 0; h <= 11; ++h) {
      const auto &vec = byHeight[static_cast<size_t>(h)];
      if (vec.empty()) {
        continue;
      }
      const size_t take = std::min(vec.size(), static_cast<size_t>(perH));
      for (size_t k = 0; k < take; ++k) {
        const size_t idx = (k * vec.size()) / take;
        cleanBids.push_back(vec[idx]);
      }
    }
    if (!byHeight[0].empty()
        && std::find(cleanBids.begin(), cleanBids.end(), byHeight[0][0]) == cleanBids.end()) {
      cleanBids.push_back(byHeight[0][0]);
    }
    cleanAnchors.reserve(cleanBids.size());
    for (uint32_t bid : cleanBids) {
      CleanAnchorRec rec{};
      const das::Board20 b = das::Board20::fromKey(tbMap.keyAt(static_cast<uint64_t>(bid)));
      std::memcpy(rec.rows, b.rows(), sizeof(rec.rows));
      tbMap.copyValuesAt(static_cast<uint64_t>(bid), rec.vals);
      cleanAnchors.push_back(rec);
    }
    tbMap.adviseDontNeed();
    tbMap.close();
  }

  // 2. Generate diverse probe-disjoint tall/dead boards (H = 14..19, 0..5 holes + spires).
  struct DeadAnchor {
    uint16_t rows[das::BOARD_ROWS];
    int nextP;
    int kb;
  };
  std::vector<DeadAnchor> deadBoards;
  deadBoards.reserve(static_cast<size_t>(cfg.deadCount));
  das::Rng genRng(das::detail::splitmix64Mix(cfg.seed ^ 0xD3AD51ABULL));
  int attempts = 0;
  while (static_cast<int>(deadBoards.size()) < cfg.deadCount && attempts < cfg.deadCount * 20) {
    ++attempts;
    DeadAnchor da{};
    std::memset(da.rows, 0, sizeof(da.rows));
    const int kind = static_cast<int>(genRng.nextU64() % 3ULL);
    if (kind == 0) {
      // Flat tall slab with 1-wide well at random col, H in [14..19]
      const int h = 14 + static_cast<int>(genRng.nextU64() % 6ULL);
      const int well = static_cast<int>(genRng.nextU64() % 10ULL);
      const uint16_t mask = static_cast<uint16_t>(0x3FFU & ~(1U << (9 - well)));
      for (int r = das::BOARD_ROWS - h; r < das::BOARD_ROWS; ++r) {
        da.rows[r] = mask;
      }
      const int nHoles = static_cast<int>(genRng.nextU64() % 4ULL);
      for (int k = 0; k < nHoles; ++k) {
        const int r = (das::BOARD_ROWS - 1)
                      - static_cast<int>(genRng.nextU64() % static_cast<uint64_t>(h - 1));
        const int c = static_cast<int>(genRng.nextU64() % 10ULL);
        da.rows[r] &= static_cast<uint16_t>(~(1U << (9 - c)) & 0x3FFU);
      }
    } else if (kind == 1) {
      // Jagged high stack H in [14..19] with 1..5 holes and guaranteed no uncleared 0x3FF rows.
      const int baseH = 13 + static_cast<int>(genRng.nextU64() % 5ULL);
      for (int c = 0; c < das::BOARD_WIDTH; ++c) {
        const int ch = std::clamp(baseH + static_cast<int>(genRng.nextU64() % 5ULL) - 2, 10, 19);
        for (int r = das::BOARD_ROWS - ch; r < das::BOARD_ROWS; ++r) {
          da.rows[r] |= static_cast<uint16_t>(1U << (9 - c));
        }
      }
      // Guarantee every filled row has at least one empty cell (no illegal uncleared 0x3FF rows).
      for (int r = 0; r < das::BOARD_ROWS; ++r) {
        if (da.rows[r] == das::FULL_ROW_MASK) {
          const int gapCol = static_cast<int>(genRng.nextU64() % 10ULL);
          da.rows[r] &= static_cast<uint16_t>(~(1U << (9 - gapCol)) & 0x3FFU);
        }
      }
      const int nHoles = 1 + static_cast<int>(genRng.nextU64() % 5ULL);
      for (int k = 0; k < nHoles; ++k) {
        const int r = 10 + static_cast<int>(genRng.nextU64() % 10ULL);
        const int c = static_cast<int>(genRng.nextU64() % 10ULL);
        da.rows[r] &= static_cast<uint16_t>(~(1U << (9 - c)) & 0x3FFU);
      }
    } else {
      // Center / off-center spire H in [15..19] (width 2..5) with optional base skirt & 0..2 holes
      // so spire diversity does not saturate at ~120 flat rectangles.
      const int h = 15 + static_cast<int>(genRng.nextU64() % 5ULL);
      const int w = 2 + static_cast<int>(genRng.nextU64() % 4ULL);
      const int c0 = static_cast<int>(genRng.nextU64() % static_cast<uint64_t>(11 - w));
      for (int c = c0; c < c0 + w; ++c) {
        const int ch = std::clamp(h + static_cast<int>(genRng.nextU64() % 3ULL) - 1, 14, 19);
        for (int r = das::BOARD_ROWS - ch; r < das::BOARD_ROWS; ++r) {
          da.rows[r] |= static_cast<uint16_t>(1U << (9 - c));
        }
      }
      const int skirtH = static_cast<int>(genRng.nextU64() % 6ULL);
      for (int c = 0; c < das::BOARD_WIDTH; ++c) {
        if (c >= c0 && c < c0 + w) {
          continue;
        }
        const int sh = (skirtH > 0)
                           ? static_cast<int>(genRng.nextU64() % static_cast<uint64_t>(skirtH + 1))
                           : 0;
        for (int r = das::BOARD_ROWS - sh; r < das::BOARD_ROWS; ++r) {
          da.rows[r] |= static_cast<uint16_t>(1U << (9 - c));
        }
      }
      for (int r = 0; r < das::BOARD_ROWS; ++r) {
        if (da.rows[r] == das::FULL_ROW_MASK) {
          const int gapCol = static_cast<int>(genRng.nextU64() % 10ULL);
          da.rows[r] &= static_cast<uint16_t>(~(1U << (9 - gapCol)) & 0x3FFU);
        }
      }
      const int nHoles = static_cast<int>(genRng.nextU64() % 3ULL);
      for (int k = 0; k < nHoles; ++k) {
        const int r = (das::BOARD_ROWS - 1)
                      - static_cast<int>(genRng.nextU64() % static_cast<uint64_t>(h - 1));
        const int c = c0 + static_cast<int>(genRng.nextU64() % static_cast<uint64_t>(w));
        da.rows[r] &= static_cast<uint16_t>(~(1U << (9 - c)) & 0x3FFU);
      }
    }
    bool hasFullRow = false;
    for (int r = 0; r < das::BOARD_ROWS; ++r) {
      if ((da.rows[r] & das::FULL_ROW_MASK) == das::FULL_ROW_MASK) {
        hasFullRow = true;
        break;
      }
    }
    if (hasFullRow || excl.containsRows(da.rows)) {
      continue;
    }
    excl.insertRows(da.rows);
    da.nextP = static_cast<int>(genRng.nextU64() % static_cast<uint64_t>(das::NUM_PIECES));
    da.kb = static_cast<int>(genRng.nextU64() % static_cast<uint64_t>(ctx.K));
    deadBoards.push_back(da);
  }

  printf("=== Stationary L19 Clean + Dead Anchors (SRDIGT02) ===\n");
  printf("Clean boards: %zu (x14 heads = %zu exact TB anchors) | Dead slabs: %zu (x%d buckets = "
         "%zu, M=%d CRN)\n",
         cleanAnchors.size(), cleanAnchors.size() * 14U, deadBoards.size(), ctx.K,
         deadBoards.size() * static_cast<size_t>(ctx.K), cfg.numStreams);
  fflush(stdout);

  // Label dead slabs across ALL K DAS buckets in parallel via exact stop-at-core CRN rollouts.
  std::vector<std::array<float, das::MAX_DAS_BUCKETS>> deadVals(deadBoards.size());
  std::vector<uint8_t> deadTerm(deadBoards.size(), 0U);
  std::atomic<size_t> nextDead{0};
  das::detail::PersistentWorkerPool pool(cfg.threads);
  const auto t0 = std::chrono::steady_clock::now();

  pool.run([&](int /*tid*/) {
    auto sc = std::make_unique<StatWalkerScratch>();
    uint64_t dummySteps = 0, dummyRe = 0;
    while (true) {
      const size_t di = nextDead.fetch_add(1, std::memory_order_relaxed);
      if (di >= deadBoards.size()) {
        break;
      }
      const auto &da = deadBoards[di];
      const das::Board20 b = das::Board20::fromRows(da.rows);
      if (das::collides20(b, da.nextP, das::SPAWN_COL, das::PIECES_20[da.nextP].initialY, 0)) {
        deadVals[di].fill(0.0f);
        deadTerm[di] = 1U;
        continue;
      }
      const uint64_t dSeed =
          das::detail::splitmix64Mix(cfg.seed ^ 0xA11C0DEULL ^ (di * 0xBF58476D1CE4E5B9ULL));
      buildStratifiedStreams(da.nextP, cfg.numStreams, ctx.hMax, dSeed, ctx.rngMode, *sc);
      for (int kb = 0; kb < ctx.K; ++kb) {
        deadVals[di][static_cast<size_t>(kb)] = static_cast<float>(
            evalOutMoveCrnHoisted(ctx, b, da.nextP, kb, cfg.numStreams, *sc, dummySteps, dummyRe));
      }
    }
  });

  // Pack all anchors as 1-move-per-decision SRDIGT02 records (automatically value-only).
  das::OutOfTbTeacherDataset outDs{};
  const size_t totalAnchors =
      cleanAnchors.size() * 14U + deadBoards.size() * static_cast<size_t>(ctx.K);
  outDs.decisions.reserve(totalAnchors);
  outDs.moves.reserve(totalAnchors);
  uint32_t srcGame = 0U;

  for (const auto &ca : cleanAnchors) {
    const float *tbRow = ca.vals;
    for (int n = 0; n < das::NUM_PIECES; ++n) {
      for (int kb = 0; kb < ctx.K; ++kb) {
        const float v = std::max(0.0f, tbRow[das::rtValueIndex(n, kb, ctx.K)]);
        das::OutOfTbTeacherDecisionRec d{};
        std::memcpy(d.rows, ca.rows, sizeof(d.rows));
        d.moveOffset = static_cast<uint32_t>(outDs.moves.size());
        d.moveCount = 1U;
        d.curPiece = static_cast<int8_t>(n);
        d.nextPiece = static_cast<int8_t>(n);
        d.dasCharge = static_cast<int8_t>(das::dasBucketRepresentativeCharge(kb, ctx.K));
        d.crisisTier = 1U;
        d.hasRolloutQ = 1U;
        d.sourceGame = srcGame++;
        d.vParentBellman = v;

        das::OutOfTbTeacherMoveRec m{};
        std::memcpy(m.afterRows, ca.rows, sizeof(m.afterRows));
        m.linesCleared = 0U;
        m.flags = das::OUT_OF_TB_MOVE_FLAG_IN_TB | das::OUT_OF_TB_MOVE_FLAG_SUPERVISED;
        m.endingDasBucket = static_cast<uint8_t>(kb);
        m.contBellman = v;
        m.qBellman = v;
        m.qRollout = v;

        outDs.decisions.push_back(d);
        outDs.moves.push_back(m);
      }
    }
  }

  for (size_t di = 0; di < deadBoards.size(); ++di) {
    const auto &da = deadBoards[di];
    for (int kb = 0; kb < ctx.K; ++kb) {
      const float v = deadVals[di][static_cast<size_t>(kb)];
      das::OutOfTbTeacherDecisionRec d{};
      std::memcpy(d.rows, da.rows, sizeof(d.rows));
      d.moveOffset = static_cast<uint32_t>(outDs.moves.size());
      d.moveCount = 1U;
      d.curPiece = static_cast<int8_t>(da.nextP);
      d.nextPiece = static_cast<int8_t>(da.nextP);
      d.dasCharge = static_cast<int8_t>(das::dasBucketRepresentativeCharge(kb, ctx.K));
      d.crisisTier = 3U;
      d.hasRolloutQ = 1U;
      d.sourceGame = srcGame++;
      d.vParentBellman = v;

      das::OutOfTbTeacherMoveRec m{};
      std::memcpy(m.afterRows, da.rows, sizeof(m.afterRows));
      m.linesCleared = 0U;
      m.flags = das::OUT_OF_TB_MOVE_FLAG_SUPERVISED
                | (deadTerm[di] ? das::OUT_OF_TB_MOVE_FLAG_TERMINAL : 0U);
      m.endingDasBucket = static_cast<uint8_t>(kb);
      m.contBellman = v;
      m.qBellman = v;
      m.qRollout = v;

      outDs.decisions.push_back(d);
      outDs.moves.push_back(m);
    }
  }

  outDs.header = das::makeOutOfTbTeacherHeaderRt(static_cast<uint32_t>(outDs.decisions.size()),
                                                 static_cast<uint32_t>(outDs.moves.size()),
                                                 ctx.tb->header(), cfg.seed);
  outDs.header.rolloutHorizon = static_cast<uint32_t>(cfg.hMax);
  outDs.header.rolloutCount = static_cast<uint32_t>(cfg.numStreams);
  std::string err;
  if (!das::writeOutOfTbTeacherDataset(cfg.outPath, outDs, &err)) {
    fprintf(stderr, "Error writing anchor SRDIGT02: %s\n", err.c_str());
    return 1;
  }
  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  printf("Saved %zu value-only anchors -> %s in %.1fs\n", outDs.decisions.size(),
         cfg.outPath.c_str(), sec);
  return 0;
}

} // namespace

int main(int argc, char **argv) {
  using namespace das::cli;
  HarvesterConfig cfg{};
  std::unordered_set<std::string> seen;

  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    if (arg == "-h" || arg == "--help") {
      printUsage(stdout, argv[0]);
      return 0;
    }
    std::string_view val;
    bool ok = true;
    if (tryPrefix(arg, "--mode=", val)) {
      if (!markUniqueFlag(seen, "--mode"))
        return 1;
      cfg.mode = std::string(val);
      ok = (cfg.mode == "relabel" || cfg.mode == "clean-anchors");
    } else if (tryPrefix(arg, "--in=", val)) {
      if (!markUniqueFlag(seen, "--in"))
        return 1;
      ok = parseNonEmptyPath(val, "--in", cfg.inPath);
    } else if (tryPrefix(arg, "--tb=", val)) {
      if (!markUniqueFlag(seen, "--tb"))
        return 1;
      ok = parseNonEmptyPath(val, "--tb", cfg.tbPath);
    } else if (tryPrefix(arg, "--guide-nn=", val)) {
      if (!markUniqueFlag(seen, "--guide-nn"))
        return 1;
      ok = parseNonEmptyPath(val, "--guide-nn", cfg.guideNnPath);
    } else if (tryPrefix(arg, "--out=", val)) {
      if (!markUniqueFlag(seen, "--out"))
        return 1;
      ok = parseNonEmptyPath(val, "--out", cfg.outPath);
    } else if (tryPrefix(arg, "--exclude-keys-from=", val)) {
      if (!markUniqueFlag(seen, "--exclude-keys-from"))
        return 1;
      ok = parseCommaPathList(val, "--exclude-keys-from", 16, cfg.excludePaths);
    } else if (tryPrefix(arg, "--walker=", val)) {
      if (!markUniqueFlag(seen, "--walker"))
        return 1;
      if (val == "ply1-rt") {
        cfg.walkerMode = das::rt_macro::RtWalkerMode::Ply1Rt;
      } else if (val == "ply2-adj") {
        cfg.walkerMode = das::rt_macro::RtWalkerMode::Ply2PostAdj;
      } else {
        ok = false;
      }
    } else if (tryPrefix(arg, "--streams=", val)) {
      if (!markUniqueFlag(seen, "--streams"))
        return 1;
      ok = parseStrictInt(val, cfg.numStreams)
           && cfg.numStreams > 0
           && cfg.numStreams <= 16384
           && (cfg.numStreams % das::NES_TRANSITION_DENOM) == 0;
    } else if (tryPrefix(arg, "--h-max=", val)) {
      if (!markUniqueFlag(seen, "--h-max"))
        return 1;
      ok = parseStrictInt(val, cfg.hMax) && cfg.hMax >= 1 && cfg.hMax <= MAX_HMAX;
    } else if (tryPrefix(arg, "--shard=", val)) {
      if (!markUniqueFlag(seen, "--shard"))
        return 1;
      ok = parseShardSpec(val, cfg.shardIdx, cfg.shardTotal);
      cfg.hasShard = true;
    } else if (tryPrefix(arg, "--max-decisions=", val)) {
      if (!markUniqueFlag(seen, "--max-decisions"))
        return 1;
      ok = parseStrictInt(val, cfg.maxDecisions) && cfg.maxDecisions >= 0;
      cfg.hasMaxDecisions = true;
    } else if (tryPrefix(arg, "--clean-count=", val)) {
      if (!markUniqueFlag(seen, "--clean-count"))
        return 1;
      ok = parseStrictInt(val, cfg.cleanCount) && cfg.cleanCount >= 0;
      cfg.hasCleanCount = true;
    } else if (tryPrefix(arg, "--dead-count=", val)) {
      if (!markUniqueFlag(seen, "--dead-count"))
        return 1;
      ok = parseStrictInt(val, cfg.deadCount) && cfg.deadCount >= 0;
      cfg.hasDeadCount = true;
    } else if (tryPrefix(arg, "--seed=", val)) {
      if (!markUniqueFlag(seen, "--seed"))
        return 1;
      ok = parseStrictInt(val, cfg.seed);
    } else if (tryPrefix(arg, "--threads=", val)) {
      if (!markUniqueFlag(seen, "--threads"))
        return 1;
      ok = parseStrictInt(val, cfg.threads) && cfg.threads >= 1;
    } else {
      fprintf(stderr, "Error: unknown arg '%.*s'\n", static_cast<int>(arg.size()), arg.data());
      return 1;
    }
    if (!ok) {
      fprintf(stderr, "Error: invalid value in '%.*s'\n", static_cast<int>(arg.size()), arg.data());
      return 1;
    }
  }

  if (cfg.tbPath.empty() || cfg.guideNnPath.empty() || cfg.outPath.empty()) {
    fprintf(stderr, "Error: --tb, --guide-nn, and --out are required\n");
    return 1;
  }
  if (cfg.mode == "relabel") {
    if (cfg.inPath.empty()) {
      fprintf(stderr, "Error: --in is required for --mode=relabel\n");
      return 1;
    }
    if (cfg.hasCleanCount || cfg.hasDeadCount) {
      fprintf(stderr, "Error: --clean-count/--dead-count are valid only in --mode=clean-anchors\n");
      return 1;
    }
    if (cfg.hasShard && cfg.hasMaxDecisions) {
      fprintf(stderr, "Error: --shard and --max-decisions are mutually exclusive\n");
      return 1;
    }
  } else {
    if (!cfg.inPath.empty() || cfg.hasShard || cfg.hasMaxDecisions) {
      fprintf(stderr, "Error: --in/--shard/--max-decisions are valid only in --mode=relabel\n");
      return 1;
    }
    if (cfg.cleanCount == 0 && cfg.deadCount == 0) {
      fprintf(stderr, "Error: --clean-count and --dead-count cannot both be 0\n");
      return 1;
    }
  }
  bool aliasErr = das::detail::isSameFilePath(cfg.outPath, cfg.inPath)
                  || das::detail::isSameFilePath(cfg.outPath, cfg.tbPath)
                  || das::detail::isSameFilePath(cfg.outPath, cfg.guideNnPath);
  for (const auto &ep : cfg.excludePaths) {
    aliasErr = aliasErr || das::detail::isSameFilePath(cfg.outPath, ep);
  }
  if (aliasErr) {
    fprintf(stderr, "Error: --out aliases an input or exclusion path\n");
    return 1;
  }
  {
    const std::filesystem::path outParent = std::filesystem::path(cfg.outPath).parent_path();
    std::error_code ec;
    if (!outParent.empty() && !std::filesystem::is_directory(outParent, ec)) {
      fprintf(stderr, "Error: output directory '%s' does not exist\n", outParent.c_str());
      return 1;
    }
  }

  std::string err;
  das::IndexedDasRtTablebase tb;
  if (!tb.open(cfg.tbPath, &err)) {
    fprintf(stderr, "Error loading --tb: %s\n", err.c_str());
    return 1;
  }
  if (tb.numDasBuckets() != 2) {
    fprintf(stderr, "Error: --tb must be a K=2 SRTBV004 tablebase\n");
    return 1;
  }

  das::TinyDasNet guideNn;
  if (!guideNn.loadForMode(cfg.guideNnPath, das::PlayMode::NextBox, &err)
      || !das::rt_macro::validateRtGuideNn(guideNn, tb.level(), tb.numDasBuckets(), tb.rngMode(),
                                           &err)) {
    fprintf(stderr, "Error loading/validating --guide-nn: %s\n", err.c_str());
    return 1;
  }

  das::OutOfTbBoardKeySet excl;
  if (!loadExclusionPaths(cfg.excludePaths, excl, &err)) {
    fprintf(stderr, "Error loading --exclude-keys-from: %s\n", err.c_str());
    return 1;
  }

  const das::MoveSearchConfig moveCfg = das::moveConfigFromHeaderV4(tb.header());
  const das::DasRtMoveTables tables(moveCfg);
  StatWalkerContext ctx{};
  ctx.tb = &tb;
  ctx.guideNn = &guideNn;
  ctx.tables = &tables;
  ctx.disc = das::StepDiscountTable20::make(tb.gamma(), tb.discountMode());
  ctx.transProb = das::detail::buildTransitionProbMatrix(tb.rngMode());
  ctx.rngMode = tb.rngMode();
  ctx.walkerMode = cfg.walkerMode;
  ctx.K = tb.numDasBuckets();
  ctx.hMax = cfg.hMax;

  if (cfg.mode == "relabel") {
    return runRelabel(cfg, ctx, std::move(excl));
  }
  return runCleanAnchors(cfg, ctx, std::move(excl));
}
