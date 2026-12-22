// Warp-free, 16 GB RAM-safe 1-ply RT Play-to-230 CRN harvester for 18-frame Real-Time Endgame
// (lines 200..229 -> terminal 230).
//
// Modes:
//   --mode=relabel (default):
//     Relabels root decisions from an SRDIGT03 dataset (from `harvest_out_of_tb_teacher_20row
//     --roots-only`) by playing M shared-CRN 1-ply RT rollouts (stratifying stream[r][0] on exact
//     NES_TRANSITION_NUM[d.nextPiece][n2] / 64) all the way to line 230 or top-out:
//       - Lines 200..219: stationary rt2_15m_v3.tb.bin (~1.38 GB) + stationary NNUE (zero Cause-1
//         warp from dec5_final)
//       - Lines 220..229: ONLY slices 220..229 (~4.74 GB) of dec5_final.tbs.bin + FH NNUE
//     Total resident memory ~6.2 GB on a 16 GB Mac (slices 200..219 are never faulted in).
//     Hoists Step 0 (1 eval per move instead of M) and Step 1 (<=7 evals per move instead of M)
//     bit-identically, and supports `--shard=IDX/TOTAL` for resumable incremental persistence.
//
//   --mode=clean-anchors:
//     Generates board-level clean anchors (0-hole boards H=0..10 across L=200..229) plus
//     probe-disjoint dead tall slabs (H=14..19), labeled with the exact same 1-ply RT play-to-230
//     walker and emitted as valid 1-move-per-decision SRDIGT03 (automatically value-only).

#include "experimental/das_tablebase/cli_utils_20row.hpp"
#include "experimental/das_tablebase/dig_benchmark_dataset_20row.hpp"
#include "experimental/das_tablebase/out_of_tb_teacher_20row.hpp"
#include "experimental/das_tablebase/rt_nn_boundary_20row.hpp"
#include "experimental/das_tablebase/tablebase_fh_20row.hpp"
#include "experimental/das_tablebase/tbnn_precompute_adapter.hpp"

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

constexpr int MAX_ROLLOUT_STEPS = 200;

inline bool pathsAliasSameFile(const std::string &a, const std::string &b) {
  if (a.empty() || b.empty()) {
    return false;
  }
  if (a == b) {
    return true;
  }
  std::error_code ecEq;
  if (std::filesystem::equivalent(a, b, ecEq) && !ecEq) {
    return true;
  }
  std::error_code ecA, ecB;
  const std::filesystem::path ca = std::filesystem::weakly_canonical(a, ecA);
  const std::filesystem::path cb = std::filesystem::weakly_canonical(b, ecB);
  if (!ecA && !ecB) {
    return ca == cb;
  }
  return false;
}

struct HarvesterConfig {
  std::string mode = "relabel"; // "relabel" or "clean-anchors"
  std::string inPath;
  std::string statTbPath;
  std::string statNnPath;
  std::string fhTbPath;
  std::string fhNnPath;
  std::string outPath;
  std::vector<std::string> excludePaths;
  int fhSwitchLine = 220;
  double statMargin = 0.10;
  double fhMargin = 0.150;
  int numStreams = 64; // Must be positive multiple of 64 for exact NES stratification
  int maxDecisions = 0; // 0 = all (when >0 in relabel mode, evenly strided across shard/input)
  int shardIdx = 0;
  int shardTotal = 1;
  bool hasShard = false;
  bool hasMaxDecisions = false;
  bool hasCleanCount = false;
  bool hasDeadCount = false;
  int cleanCount = 1500;
  int deadCount = 500;
  uint64_t seed = 62000000ULL;
  int threads = 10;
};

struct WalkerContext {
  const das::IndexedDasRtTablebase *statTb = nullptr;
  const das::TinyDasNet *statNn = nullptr;
  const das::IndexedFhDasTablebase *fhTb = nullptr;
  const das::TinyDasNet *fhNn = nullptr;
  const das::DasRtMoveTables *tables = nullptr;
  das::StepDiscountTable20 statDisc{};
  das::detail::TransitionProbMatrix transProb{};
  std::vector<das::detail::FhRuntimeNnScaler<das::IndexedFhDasTablebase>> fhScalers;
  das::RngMode rngMode = das::RngMode::Nes;
  int K = 2;
  int fhSwitchLine = 220;
  int terminalLines = 230;
  double statMargin = 0.10;
  double fhMargin = 0.150;
  double statEmptyVal = 0.0;
};

struct alignas(128) WalkerScratch {
  std::unique_ptr<das::RtDecisionWorkspace> ws;
  das::detail::RtCellGeom cells[das::DAS_MAX_LOCK_MOVES];
  float tbRows[das::DAS_MAX_LOCK_MOVES][das::MAX_RT_VALUES_PER_BOARD];
  bool inTb[das::DAS_MAX_LOCK_MOVES];
  bool exactTerm[das::DAS_MAX_LOCK_MOVES];
  std::vector<int8_t> streams; // (numStreams, MAX_ROLLOUT_STEPS)

  WalkerScratch() : ws(std::make_unique<das::RtDecisionWorkspace>()) {}
};

// Evaluates one 18f RT 1-ply decision at (board, curP, dasCharge, lines) and returns the optimal
// pre-RT choice table (`ch.cellForNext[0..6]`, `ch.dasAfterForNext[0..6]`), independent of nextP.
bool evalOneRtStep(const WalkerContext &ctx, const das::Board20 &board, int curP, int dasCharge,
                   int lines, WalkerScratch &sc, das::RtDecisionWorkspace::Choice &chOut,
                   int &nCellsOut) noexcept {
  const int K = ctx.K;
  const int vpb = das::NUM_PIECES * K;
  const int clampedDas = std::clamp(dasCharge, 0, das::DAS_MAX_CHARGE);
  das::RtDecisionWorkspace &ws = *sc.ws;

  ws.search(*ctx.tables, board, curP, &clampedDas, 1, /*forceZeroRt=*/false);
  const int nCells = ws.numCells();
  nCellsOut = nCells;
  if (nCells <= 0 || nCells > das::DAS_MAX_LOCK_MOVES) {
    chOut = {};
    return false;
  }
  das::detail::buildRtCellGeom(board, curP, K, /*zeroRt=*/false, ws, sc.cells);
  float nnRow[das::MAX_RT_VALUES_PER_BOARD];

  if (lines < ctx.fhSwitchLine) {
    bool anyInTb = false;
    for (int i = 0; i < nCells; ++i) {
      const auto &u = sc.cells[i];
      if (u.fitsKey && ctx.statTb->lookup(u.afterKey, sc.tbRows[i])) {
        sc.inTb[i] = true;
        anyInTb = true;
      } else {
        sc.inTb[i] = false;
      }
    }
    const double effMargin = anyInTb ? ctx.statMargin : 0.0;
    for (int i = 0; i < nCells; ++i) {
      const auto &u = sc.cells[i];
      const double rew = das::REWARD_NORM_TETRIS[u.lc];
      const double dFac = ctx.statDisc.f[u.lc];
      double *qc = ws.q(i);
      if (sc.inTb[i]) {
        for (int o = 0; o < vpb; ++o) {
          qc[o] = rew + dFac * static_cast<double>(sc.tbRows[i][o]);
        }
        continue;
      }
      das::evalNnRtRow(*ctx.statNn, u.afterRows, K, nnRow);
      const bool topClear =
          ((u.afterRows[0] | u.afterRows[1] | u.afterRows[2]) & das::FULL_ROW_MASK) == 0U;
      const das::Board20 bAfter =
          topClear ? das::Board20::empty() : das::Board20::fromRows(u.afterRows);
      for (int n = 0; n < das::NUM_PIECES; ++n) {
        const bool canSpawn =
            topClear
            || !das::collides20(bAfter, n, das::SPAWN_COL, das::PIECES_20[n].initialY, 0);
        for (int kb = 0; kb < K; ++kb) {
          const int o = das::rtValueIndex(n, kb, K);
          if (!canSpawn || ((u.bucketMask >> kb) & 1U) == 0U) {
            qc[o] = rew;
          } else {
            const double v = std::isfinite(nnRow[o])
                                 ? std::max(0.0, static_cast<double>(nnRow[o]) - effMargin)
                                 : 0.0;
            qc[o] = rew + dFac * v;
          }
        }
      }
    }
  } else {
    const auto &scaler = ctx.fhScalers[static_cast<size_t>(lines - ctx.fhSwitchLine)];
    bool anyInTb = false;
    for (int i = 0; i < nCells; ++i) {
      const auto &u = sc.cells[i];
      const int nl = lines + static_cast<int>(u.lc);
      bool exTerm = false;
      if (scaler.lookupExact(nl, u.fitsKey, u.afterKey, sc.tbRows[i], exTerm)) {
        sc.inTb[i] = true;
        sc.exactTerm[i] = exTerm;
        anyInTb = true;
      } else {
        sc.inTb[i] = false;
        sc.exactTerm[i] = false;
      }
    }
    for (int i = 0; i < nCells; ++i) {
      const auto &u = sc.cells[i];
      const double rew = das::fhRewardAtLines18Start(lines, u.lc);
      const int nl = lines + static_cast<int>(u.lc);
      double *qc = ws.q(i);
      if (sc.inTb[i]) {
        if (sc.exactTerm[i]) {
          for (int o = 0; o < vpb; ++o) {
            qc[o] = rew;
          }
        } else {
          for (int o = 0; o < vpb; ++o) {
            qc[o] = rew + static_cast<double>(sc.tbRows[i][o]);
          }
        }
        continue;
      }
      das::evalNnRtRow(*ctx.fhNn, u.afterRows, K, nnRow, scaler.horizonAt(nl));
      const bool topClear =
          ((u.afterRows[0] | u.afterRows[1] | u.afterRows[2]) & das::FULL_ROW_MASK) == 0U;
      const das::Board20 bAfter =
          topClear ? das::Board20::empty() : das::Board20::fromRows(u.afterRows);
      for (int n = 0; n < das::NUM_PIECES; ++n) {
        const bool canSpawn =
            topClear
            || !das::collides20(bAfter, n, das::SPAWN_COL, das::PIECES_20[n].initialY, 0);
        for (int kb = 0; kb < K; ++kb) {
          const int o = das::rtValueIndex(n, kb, K);
          if (!canSpawn || ((u.bucketMask >> kb) & 1U) == 0U) {
            qc[o] = rew;
          } else {
            const double evNn = static_cast<double>(nnRow[o]);
            const double cont =
                anyInTb ? scaler.toPtsGrounded(nl, evNn) : scaler.toPtsAllOut(nl, evNn);
            qc[o] = rew + cont;
          }
        }
      }
    }
  }

  chOut = ws.chooseActionRuntime(0, K, ctx.transProb[static_cast<size_t>(curP)]);
  return chOut.any;
}

// Continues a 1-ply RT play-to-230 rollout from an arbitrary starting step.
double runPlayTo230FromStep(const WalkerContext &ctx, const das::Board20 &startBoard, int startCurP,
                            int startDas, int startLines, const int8_t *pieceSeq, int maxSteps,
                            WalkerScratch &sc, uint64_t &stepsOut, bool &reachedTermOut) noexcept {
  reachedTermOut = false;
  if (startLines >= ctx.terminalLines) {
    reachedTermOut = true;
    return 0.0;
  }
  das::Board20 board = startBoard;
  int curP = startCurP;
  int nextP = static_cast<int>(pieceSeq[0]);
  int dasCharge = std::clamp(startDas, 0, das::DAS_MAX_CHARGE);
  int lines = startLines;
  double accPts = 0.0;

  for (int step = 0; step < maxSteps && lines < ctx.terminalLines; ++step) {
    das::RtDecisionWorkspace::Choice ch{};
    int nCells = 0;
    if (!evalOneRtStep(ctx, board, curP, dasCharge, lines, sc, ch, nCells)) {
      return accPts;
    }
    const int chosenCell = ch.cellForNext[nextP];
    const int chosenDas = ch.dasAfterForNext[nextP];
    if (chosenCell < 0 || chosenCell >= nCells) {
      return accPts;
    }
    const auto &cu = sc.cells[chosenCell];
    ++stepsOut;
    accPts += das::fhRewardAtLines18Start(lines, cu.lc);
    lines += static_cast<int>(cu.lc);
    if (lines >= ctx.terminalLines) {
      reachedTermOut = true;
      return accPts;
    }
    board = das::Board20::fromRows(cu.afterRows);
    dasCharge = chosenDas;
    curP = nextP;
    if (step + 1 < maxSteps) {
      nextP = static_cast<int>(pieceSeq[step + 1]);
    }
  }
  return accPts;
}

struct HoistedState {
  das::Board20 board = das::Board20::empty();
  int dasCharge = 0;
  int lines = 0;
  double accPts = 0.0;
  uint64_t stepsTaken = 0;
  bool alive = false;
  bool reachedTerm = false;
};

// Evaluates all M shared-CRN rollouts for one candidate move, hoisting Step 0 (1x) and Step 1
// (<=7x) bit-identically across all M streams before continuing from Step 2.
double evalMoveAllCrnHoisted(const WalkerContext &ctx, const das::Board20 &startBoard,
                             int startCurP, int startDas, int startLines, int numStreams,
                             WalkerScratch &sc, uint64_t &totStepsOut,
                             uint64_t &totSurvOut) noexcept {
  // Step 0: evaluated ONCE for all M streams (returns successor for every n2 in 0..6).
  HoistedState step1[das::NUM_PIECES];
  {
    das::RtDecisionWorkspace::Choice ch0{};
    int nCells0 = 0;
    if (!evalOneRtStep(ctx, startBoard, startCurP, startDas, startLines, sc, ch0, nCells0)) {
      return 0.0;
    }
    for (int n2 = 0; n2 < das::NUM_PIECES; ++n2) {
      const int c0 = ch0.cellForNext[n2];
      if (c0 < 0 || c0 >= nCells0) {
        continue;
      }
      const auto &u0 = sc.cells[c0];
      HoistedState &s1 = step1[n2];
      s1.accPts = das::fhRewardAtLines18Start(startLines, u0.lc);
      s1.lines = startLines + static_cast<int>(u0.lc);
      s1.stepsTaken = 1;
      if (s1.lines >= ctx.terminalLines) {
        s1.reachedTerm = true;
      } else {
        s1.board = das::Board20::fromRows(u0.afterRows);
        s1.dasCharge = ch0.dasAfterForNext[n2];
        s1.alive = true;
      }
    }
  }

  // Step 1: evaluated at most 7 times (once per surviving non-terminal n2).
  HoistedState step2[das::NUM_PIECES][das::NUM_PIECES];
  for (int n2 = 0; n2 < das::NUM_PIECES; ++n2) {
    const HoistedState &s1 = step1[n2];
    if (!s1.alive) {
      for (int n3 = 0; n3 < das::NUM_PIECES; ++n3) {
        step2[n2][n3] = s1;
      }
      continue;
    }
    das::RtDecisionWorkspace::Choice ch1{};
    int nCells1 = 0;
    if (!evalOneRtStep(ctx, s1.board, n2, s1.dasCharge, s1.lines, sc, ch1, nCells1)) {
      for (int n3 = 0; n3 < das::NUM_PIECES; ++n3) {
        HoistedState dead = s1;
        dead.alive = false;
        step2[n2][n3] = dead;
      }
      continue;
    }
    for (int n3 = 0; n3 < das::NUM_PIECES; ++n3) {
      const int c1 = ch1.cellForNext[n3];
      HoistedState &s2 = step2[n2][n3];
      s2.accPts = s1.accPts;
      s2.lines = s1.lines;
      s2.stepsTaken = s1.stepsTaken;
      if (c1 < 0 || c1 >= nCells1) {
        continue;
      }
      const auto &u1 = sc.cells[c1];
      s2.accPts += das::fhRewardAtLines18Start(s1.lines, u1.lc);
      s2.lines = s1.lines + static_cast<int>(u1.lc);
      s2.stepsTaken = s1.stepsTaken + 1;
      if (s2.lines >= ctx.terminalLines) {
        s2.reachedTerm = true;
      } else {
        s2.board = das::Board20::fromRows(u1.afterRows);
        s2.dasCharge = ch1.dasAfterForNext[n3];
        s2.alive = true;
      }
    }
  }

  // Step 2+: play each stream r from hoisted state step2[seq[0]][seq[1]].
  double sumPts = 0.0;
  for (int r = 0; r < numStreams; ++r) {
    const int8_t *seq = sc.streams.data() + static_cast<size_t>(r) * MAX_ROLLOUT_STEPS;
    const int n2 = static_cast<int>(seq[0]);
    const int n3 = static_cast<int>(seq[1]);
    const HoistedState &s2 = step2[n2][n3];
    totStepsOut += s2.stepsTaken;
    if (!s2.alive) {
      sumPts += s2.accPts;
      if (s2.reachedTerm) {
        ++totSurvOut;
      }
      continue;
    }
    uint64_t remSteps = 0;
    bool remSurv = false;
    const double remPts = runPlayTo230FromStep(ctx, s2.board, n3, s2.dasCharge, s2.lines, seq + 2,
                                               MAX_ROLLOUT_STEPS - 2, sc, remSteps, remSurv);
    totStepsOut += remSteps;
    if (remSurv) {
      ++totSurvOut;
    }
    sumPts += s2.accPts + remPts;
  }
  return sumPts / static_cast<double>(numStreams);
}

void buildStratifiedStreams(int startCurP, int numStreams, uint64_t baseSeed,
                            std::vector<int8_t> &streamsOut) {
  streamsOut.resize(static_cast<size_t>(numStreams) * MAX_ROLLOUT_STEPS);
  const int reps = numStreams / das::NES_TRANSITION_DENOM;
  int r = 0;
  for (int n2 = 0; n2 < das::NUM_PIECES; ++n2) {
    const int cnt = das::NES_TRANSITION_NUM[startCurP][n2] * reps;
    for (int j = 0; j < cnt; ++j, ++r) {
      int8_t *seq = streamsOut.data() + static_cast<size_t>(r) * MAX_ROLLOUT_STEPS;
      seq[0] = static_cast<int8_t>(n2);
      das::Rng rng(das::detail::splitmix64Mix(
          baseSeed ^ (static_cast<uint64_t>(r) * 0x9E3779B97F4A7C15ULL)));
      int prev = n2;
      for (int t = 1; t < MAX_ROLLOUT_STEPS; ++t) {
        prev = rng.sampleNextPiece(das::RngMode::Nes, prev);
        seq[t] = static_cast<int8_t>(prev);
      }
    }
  }
}

void insertCanonicalOodProbes(das::OutOfTbBoardKeySet &excl) {
  uint16_t emptyRows[das::BOARD_ROWS] = {};
  excl.insertRows(emptyRows);
  for (int h : {8, 12, 14, 16, 18}) {
    uint16_t rows[das::BOARD_ROWS] = {};
    for (int r = das::BOARD_ROWS - h; r < das::BOARD_ROWS; ++r) {
      rows[r] = 0x3FEU;
    }
    excl.insertRows(rows);
  }
  {
    uint16_t rows[das::BOARD_ROWS] = {};
    for (int r = das::BOARD_ROWS - 12; r < das::BOARD_ROWS; ++r) {
      rows[r] = 0x3FEU;
    }
    for (int k = 0; k < 3; ++k) {
      const int r = das::BOARD_ROWS - 1 - k;
      const int c = (k * 3) % 8;
      rows[r] &= static_cast<uint16_t>(~(1U << (9 - c)));
    }
    excl.insertRows(rows);
  }
  {
    uint16_t rows[das::BOARD_ROWS] = {};
    for (int r = 2; r < das::BOARD_ROWS; ++r) {
      rows[r] = 0x070U;
    }
    excl.insertRows(rows);
  }
}

int boardMaxHeightRows(const uint16_t rows[das::BOARD_ROWS]) noexcept {
  for (int r = 0; r < das::BOARD_ROWS; ++r) {
    if ((rows[r] & das::FULL_ROW_MASK) != 0U) {
      return das::BOARD_ROWS - r;
    }
  }
  return 0;
}

int boardHolesRows(const uint16_t rows[das::BOARD_ROWS]) noexcept {
  uint32_t covered = 0U;
  int holes = 0;
  for (int r = 0; r < das::BOARD_ROWS; ++r) {
    const uint32_t row = static_cast<uint32_t>(rows[r] & das::FULL_ROW_MASK);
    holes += __builtin_popcount((~row) & covered);
    covered |= row;
  }
  return holes;
}

bool parseShardSpec(std::string_view s, int &idxOut, int &totOut) noexcept {
  const size_t slash = s.find('/');
  if (slash == std::string_view::npos || slash == 0 || slash + 1 >= s.size()) {
    return false;
  }
  int idx = 0, tot = 0;
  if (!das::cli::parseStrictInt(s.substr(0, slash), idx)
      || !das::cli::parseStrictInt(s.substr(slash + 1), tot)) {
    return false;
  }
  if (tot <= 0 || idx < 0 || idx >= tot) {
    return false;
  }
  idxOut = idx;
  totOut = tot;
  return true;
}

void printUsage(const char *prog) {
  fprintf(stderr,
          "Usage:\n"
          "  %s --stat-tb=SRTBV004 --stat-nn=SRNNV001 --fh-tb=SRTBS001 --fh-nn=SRNNF001 "
          "--out=OUT.srdigt03.bin [options]\n"
          "  --mode=relabel|clean-anchors  Default: relabel\n"
          "  --in=ROOTS.srdigt03.bin       Required in relabel mode\n"
          "  --fh-switch-line=N            Switch from statTb to fhTb at line N (default 220)\n"
          "  --stat-margin=F               Stationary 1-ply margin (default 0.10)\n"
          "  --fh-margin=F                 FH 1-ply margin (default 0.150)\n"
          "  --streams=M                   CRN streams (multiple of 64, default 64)\n"
          "  --shard=IDX/TOTAL             Deterministic disjoint shard in relabel mode (0<=IDX<TOTAL)\n"
          "  --max-decisions=N             Evenly strided subset in relabel mode (0=all)\n"
          "  --clean-count=N               Clean 0-hole anchors in clean-anchors mode (default 1500)\n"
          "  --dead-count=N                Probe-disjoint tall slabs in clean-anchors mode (default 500)\n"
          "  --exclude-keys-from=PATHS     Comma-separated SRDIGT*/SRDIG* paths to exclude\n"
          "  --seed=U64                    Explicit RNG seed (default 62000000)\n"
          "  --threads=N                   Worker threads (default 10)\n",
          prog);
}

} // namespace

int main(int argc, char **argv) {
  using namespace das::cli;
  HarvesterConfig cfg;
  std::unordered_set<std::string> seen;

  for (int i = 1; i < argc; ++i) {
    std::string_view arg(argv[i]);
    if (arg == "-h" || arg == "--help") {
      printUsage(argv[0]);
      return 0;
    }
    std::string_view val;
    if (tryPrefix(arg, "--mode=", val)) {
      if (!markUniqueFlag(seen, "--mode"))
        return 1;
      cfg.mode = std::string(val);
      continue;
    }
    if (tryPrefix(arg, "--in=", val)) {
      if (!markUniqueFlag(seen, "--in") || !parseNonEmptyPath(val, "--in", cfg.inPath))
        return 1;
      continue;
    }
    if (tryPrefix(arg, "--stat-tb=", val)) {
      if (!markUniqueFlag(seen, "--stat-tb") || !parseNonEmptyPath(val, "--stat-tb", cfg.statTbPath))
        return 1;
      continue;
    }
    if (tryPrefix(arg, "--stat-nn=", val)) {
      if (!markUniqueFlag(seen, "--stat-nn") || !parseNonEmptyPath(val, "--stat-nn", cfg.statNnPath))
        return 1;
      continue;
    }
    if (tryPrefix(arg, "--fh-tb=", val)) {
      if (!markUniqueFlag(seen, "--fh-tb") || !parseNonEmptyPath(val, "--fh-tb", cfg.fhTbPath))
        return 1;
      continue;
    }
    if (tryPrefix(arg, "--fh-nn=", val)) {
      if (!markUniqueFlag(seen, "--fh-nn") || !parseNonEmptyPath(val, "--fh-nn", cfg.fhNnPath))
        return 1;
      continue;
    }
    if (tryPrefix(arg, "--out=", val)) {
      if (!markUniqueFlag(seen, "--out") || !parseNonEmptyPath(val, "--out", cfg.outPath))
        return 1;
      continue;
    }
    if (tryPrefix(arg, "--exclude-keys-from=", val)) {
      if (!markUniqueFlag(seen, "--exclude-keys-from")
          || !parseCommaPathList(val, "--exclude-keys-from", 8U, cfg.excludePaths))
        return 1;
      continue;
    }
    if (tryPrefix(arg, "--fh-switch-line=", val)) {
      if (!markUniqueFlag(seen, "--fh-switch-line"))
        return 1;
      if (!parseStrictInt(val, cfg.fhSwitchLine)) {
        fprintf(stderr, "Error: invalid --fh-switch-line '%.*s'\n", static_cast<int>(val.size()),
                val.data());
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--stat-margin=", val)) {
      if (!markUniqueFlag(seen, "--stat-margin"))
        return 1;
      if (!parseStrictDouble(val, cfg.statMargin) || cfg.statMargin < 0.0) {
        fprintf(stderr, "Error: invalid --stat-margin (expected finite >= 0)\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--fh-margin=", val)) {
      if (!markUniqueFlag(seen, "--fh-margin"))
        return 1;
      if (!parseStrictDouble(val, cfg.fhMargin) || cfg.fhMargin < 0.0) {
        fprintf(stderr, "Error: invalid --fh-margin (expected finite >= 0)\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--streams=", val)) {
      if (!markUniqueFlag(seen, "--streams"))
        return 1;
      if (!parseStrictInt(val, cfg.numStreams) || cfg.numStreams <= 0
          || (cfg.numStreams % das::NES_TRANSITION_DENOM) != 0) {
        fprintf(stderr, "Error: --streams must be a positive multiple of %d\n",
                das::NES_TRANSITION_DENOM);
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--shard=", val)) {
      if (!markUniqueFlag(seen, "--shard"))
        return 1;
      if (!parseShardSpec(val, cfg.shardIdx, cfg.shardTotal)) {
        fprintf(stderr, "Error: invalid --shard '%.*s' (expected IDX/TOTAL with 0<=IDX<TOTAL)\n",
                static_cast<int>(val.size()), val.data());
        return 1;
      }
      cfg.hasShard = true;
      continue;
    }
    if (tryPrefix(arg, "--max-decisions=", val)) {
      if (!markUniqueFlag(seen, "--max-decisions"))
        return 1;
      if (!parseStrictInt(val, cfg.maxDecisions) || cfg.maxDecisions < 0) {
        fprintf(stderr, "Error: invalid --max-decisions (expected integer >= 0)\n");
        return 1;
      }
      cfg.hasMaxDecisions = true;
      continue;
    }
    if (tryPrefix(arg, "--clean-count=", val)) {
      if (!markUniqueFlag(seen, "--clean-count"))
        return 1;
      if (!parseStrictInt(val, cfg.cleanCount) || cfg.cleanCount < 0) {
        fprintf(stderr, "Error: invalid --clean-count (expected integer >= 0)\n");
        return 1;
      }
      cfg.hasCleanCount = true;
      continue;
    }
    if (tryPrefix(arg, "--dead-count=", val)) {
      if (!markUniqueFlag(seen, "--dead-count"))
        return 1;
      if (!parseStrictInt(val, cfg.deadCount) || cfg.deadCount < 0) {
        fprintf(stderr, "Error: invalid --dead-count (expected integer >= 0)\n");
        return 1;
      }
      cfg.hasDeadCount = true;
      continue;
    }
    if (tryPrefix(arg, "--seed=", val)) {
      if (!markUniqueFlag(seen, "--seed"))
        return 1;
      if (!parseStrictInt(val, cfg.seed)) {
        fprintf(stderr, "Error: invalid --seed (expected uint64)\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--threads=", val)) {
      if (!markUniqueFlag(seen, "--threads"))
        return 1;
      if (!parseStrictInt(val, cfg.threads) || cfg.threads <= 0) {
        fprintf(stderr, "Error: invalid --threads (expected integer >= 1)\n");
        return 1;
      }
      continue;
    }
    fprintf(stderr, "Error: unknown arg '%.*s'\n", static_cast<int>(arg.size()), arg.data());
    return 1;
  }

  if (cfg.mode != "relabel" && cfg.mode != "clean-anchors") {
    fprintf(stderr, "Error: --mode must be 'relabel' or 'clean-anchors'\n");
    return 1;
  }
  if (cfg.statTbPath.empty() || cfg.statNnPath.empty() || cfg.fhTbPath.empty()
      || cfg.fhNnPath.empty() || cfg.outPath.empty()) {
    fprintf(stderr, "Error: --stat-tb, --stat-nn, --fh-tb, --fh-nn, and --out are required\n");
    return 1;
  }
  if (cfg.mode == "relabel") {
    if (cfg.inPath.empty()) {
      fprintf(stderr, "Error: --in is required in --mode=relabel\n");
      return 1;
    }
    if (cfg.hasCleanCount || cfg.hasDeadCount) {
      fprintf(stderr, "Error: --clean-count/--dead-count are only valid in --mode=clean-anchors\n");
      return 1;
    }
    if (cfg.hasShard && cfg.hasMaxDecisions) {
      fprintf(stderr, "Error: --shard and --max-decisions are mutually exclusive\n");
      return 1;
    }
  } else {
    if (!cfg.inPath.empty() || cfg.hasMaxDecisions || cfg.hasShard) {
      fprintf(stderr, "Error: --in/--max-decisions/--shard are only valid in --mode=relabel\n");
      return 1;
    }
    if (cfg.cleanCount == 0 && cfg.deadCount == 0) {
      fprintf(stderr, "Error: --clean-count and --dead-count cannot both be 0\n");
      return 1;
    }
  }
  {
    std::error_code ecDir;
    if (std::filesystem::is_directory(cfg.outPath, ecDir) && !ecDir) {
      fprintf(stderr, "Error: --out '%s' is a directory\n", cfg.outPath.c_str());
      return 1;
    }
  }
  bool outAliasesInput = pathsAliasSameFile(cfg.outPath, cfg.inPath)
                         || pathsAliasSameFile(cfg.outPath, cfg.statTbPath)
                         || pathsAliasSameFile(cfg.outPath, cfg.statNnPath)
                         || pathsAliasSameFile(cfg.outPath, cfg.fhTbPath)
                         || pathsAliasSameFile(cfg.outPath, cfg.fhNnPath);
  for (const std::string &exPath : cfg.excludePaths) {
    if (pathsAliasSameFile(cfg.outPath, exPath)) {
      outAliasesInput = true;
    }
  }
  if (outAliasesInput) {
    fprintf(stderr, "Error: --out must not alias any input or exclusion file\n");
    return 1;
  }

  std::string err;
  das::MappedDasRtTablebase statMap;
  das::IndexedDasRtTablebase statTb;
  if (!statMap.open(cfg.statTbPath, &err, false)
      || !das::detail::indexAndReleaseMappedPrefixTb(statMap, statTb, &err)) {
    fprintf(stderr, "Error loading --stat-tb: %s\n", err.c_str());
    return 1;
  }
  das::TinyDasNet statNn;
  if (!statNn.loadForMode(cfg.statNnPath, das::PlayMode::NextBox, &err)) {
    fprintf(stderr, "Error loading --stat-nn: %s\n", err.c_str());
    return 1;
  }
  das::IndexedFhDasTablebase fhTb;
  if (!fhTb.open(cfg.fhTbPath, &err)) {
    fprintf(stderr, "Error loading --fh-tb: %s\n", err.c_str());
    return 1;
  }
  das::TinyDasNet fhNn;
  if (!fhNn.loadForMode(cfg.fhNnPath, das::PlayMode::NextBox, &err)) {
    fprintf(stderr, "Error loading --fh-nn: %s\n", err.c_str());
    return 1;
  }

  if (statTb.level() != 19 || statTb.numDasBuckets() != 2 || statTb.rngMode() != das::RngMode::Nes
      || fhTb.levelBand() != 19 || fhTb.numDasBuckets() != 2 || fhTb.rngMode() != das::RngMode::Nes
      || statNn.isFiniteHorizon() || statNn.rngMode != das::RngMode::Nes
      || statNn.inputSpeed != das::InputSpeed::Hz10 || !das::nnLevelMatches(statNn, 19)
      || !fhNn.isFiniteHorizon() || fhNn.rngMode != das::RngMode::Nes
      || fhNn.inputSpeed != das::InputSpeed::Hz10 || !das::nnLevelMatches(fhNn, 19)
      || !das::nnSupportsDasBuckets(statNn, 2) || !das::nnSupportsDasBuckets(fhNn, 2)) {
    fprintf(stderr, "Error: incompatible L19 K=2 NES models/tablebases\n");
    return 1;
  }
  if (fhTb.maxLines() + 1 != fhTb.terminalLines()) {
    fprintf(stderr, "Error: --fh-tb maxLines (%d) + 1 != terminalLines (%d)\n", fhTb.maxLines(),
            fhTb.terminalLines());
    return 1;
  }
  if (cfg.fhSwitchLine < fhTb.minLines() || cfg.fhSwitchLine > fhTb.maxLines()) {
    fprintf(stderr, "Error: --fh-switch-line=%d outside FH TB range [%d..%d]\n", cfg.fhSwitchLine,
            fhTb.minLines(), fhTb.maxLines());
    return 1;
  }
  const das::MoveSearchConfig moveCfg = das::moveConfigFromHeaderV4(statTb.header());
  if (das::moveConfigFromHeaderFh(fhTb.header()) != moveCfg) {
    fprintf(stderr, "Error: statTb and fhTb MoveSearchConfig mismatch\n");
    return 1;
  }

  // Build and validate output dataset BEFORE faulting in 4.74 GB of FH slices.
  das::OutOfTbTeacherDataset outDs;
  das::setOutOfTbTeacherHeaderFh(outDs, fhTb.header(), cfg.seed);
  // Keep rolloutHorizon=0, rolloutCount=0, hasRolloutQ=0, reserved0=0 so SRDIGT03 validation passes.
  outDs.header.rolloutHorizon = 0U;
  outDs.header.rolloutCount = 0U;

  // Helper to load optional RowsOnlyKey exclusions (supports SRDIG002/01 and SRDIGT03).
  auto loadExclusions = [&](das::OutOfTbBoardKeySet &excl) -> bool {
    for (const std::string &exPath : cfg.excludePaths) {
      const std::string exMagic = das::peekFileMagic(exPath);
      if (exMagic == std::string(das::DIG_DATASET_V2_MAGIC, 8)
          || exMagic == std::string(das::DIG_DATASET_V1_MAGIC, 8)) {
        das::DigDatasetHeaderV2 dh{};
        std::vector<das::DigState20> ds;
        if (!das::loadDigDataset(exPath, dh, ds, &err)) {
          fprintf(stderr, "Error loading --exclude-keys-from '%s': %s\n", exPath.c_str(),
                  err.c_str());
          return false;
        }
        for (const auto &r : ds) {
          excl.insertRows(r.rows);
        }
      } else {
        das::OutOfTbTeacherDataset ed;
        if (!das::loadOutOfTbTeacherDataset(exPath, ed, &err)) {
          fprintf(stderr, "Error loading --exclude-keys-from '%s': %s\n", exPath.c_str(),
                  err.c_str());
          return false;
        }
        excl.insertAllDecisionAndMoveBoards(ed);
      }
    }
    return true;
  };

  // Global source index per emitted decision so CRN streams are 100% shard-boundary invariant.
  std::vector<size_t> origIndices;

  if (cfg.mode == "relabel") {
    das::OutOfTbTeacherDataset src;
    if (!das::loadOutOfTbTeacherDataset(cfg.inPath, src, &err)) {
      fprintf(stderr, "Error loading --in SRDIGT03: %s\n", err.c_str());
      return 1;
    }
    if (!das::outOfTbTeacherHeaderMatchesFhTb(src, fhTb.header(), &err)) {
      fprintf(stderr, "Error: --in SRDIGT03 incompatible with --fh-tb: %s\n", err.c_str());
      return 1;
    }
    das::OutOfTbBoardKeySet excl;
    if (!cfg.excludePaths.empty() && !loadExclusions(excl)) {
      return 1;
    }
    std::vector<size_t> eligible;
    eligible.reserve(src.decisions.size());
    size_t excludedCount = 0;
    for (size_t i = 0; i < src.decisions.size(); ++i) {
      if (!cfg.excludePaths.empty()) {
        const auto &dRec = src.decisions[i];
        bool hit = excl.containsRows(dRec.rows);
        if (!hit) {
          for (uint16_t m = 0; m < dRec.moveCount; ++m) {
            if (excl.containsRows(src.moves[static_cast<size_t>(dRec.moveOffset + m)].afterRows)) {
              hit = true;
              break;
            }
          }
        }
        if (hit) {
          ++excludedCount;
          continue;
        }
      }
      eligible.push_back(i);
    }
    if (!cfg.excludePaths.empty()) {
      fprintf(stderr, "[relabel] filtered %zu/%zu decisions matching --exclude-keys-from\n",
              excludedCount, src.decisions.size());
    }
    const size_t totalElig = eligible.size();
    std::vector<size_t> selected;
    if (cfg.hasShard) {
      // Interleaved strided shard so every shard has balanced bands and tiers.
      selected.reserve((totalElig + static_cast<size_t>(cfg.shardTotal) - 1U)
                       / static_cast<size_t>(cfg.shardTotal));
      for (size_t k = static_cast<size_t>(cfg.shardIdx); k < totalElig;
           k += static_cast<size_t>(cfg.shardTotal)) {
        selected.push_back(eligible[k]);
      }
    } else {
      const size_t nSel =
          (cfg.maxDecisions > 0)
              ? std::min<size_t>(static_cast<size_t>(cfg.maxDecisions), totalElig)
              : totalElig;
      selected.reserve(nSel);
      for (size_t k = 0; k < nSel; ++k) {
        selected.push_back(eligible[(k * totalElig) / nSel]);
      }
    }
    outDs.decisions.reserve(selected.size());
    origIndices.reserve(selected.size());
    for (size_t srcIdx : selected) {
      auto rec = src.decisions[srcIdx];
      const uint32_t srcOff = rec.moveOffset;
      rec.moveOffset = static_cast<uint32_t>(outDs.moves.size());
      rec.hasRolloutQ = 0U;
      rec.reserved0 = 0U;
      outDs.decisions.push_back(rec);
      origIndices.push_back(srcIdx);
      for (uint16_t m = 0; m < rec.moveCount; ++m) {
        outDs.moves.push_back(src.moves[static_cast<size_t>(srcOff + m)]);
      }
    }
  } else {
    // --mode=clean-anchors: emit 1-move-per-(board, kb) valid SRDIGT03 decisions (moveCount == 1
    // automatically skips ranking loss and decision top-1 metrics while passing all validators).
    das::OutOfTbBoardKeySet excl;
    insertCanonicalOodProbes(excl);
    if (!loadExclusions(excl)) {
      return 1;
    }
    das::Rng rng(cfg.seed ^ 0x434C45414E414E43ULL);
    const int minL = fhTb.minLines();
    const int spanL = fhTb.maxLines() - minL + 1;

    auto pushAnchorBoard = [&](const uint16_t rows[das::BOARD_ROWS], int nl, int nextP,
                               uint8_t tier, uint32_t srcGame, bool inTbFlag) {
      for (uint8_t kb = 0; kb < 2U; ++kb) {
        das::OutOfTbTeacherDecisionRec rec{};
        std::memcpy(rec.rows, rows, sizeof(rec.rows));
        rec.moveOffset = static_cast<uint32_t>(outDs.moves.size());
        rec.moveCount = 1U;
        rec.curPiece = static_cast<int8_t>(nextP);
        rec.nextPiece = static_cast<int8_t>(nextP);
        rec.dasCharge = static_cast<int8_t>(das::DAS_MAX_CHARGE);
        rec.crisisTier = tier;
        rec.hasRolloutQ = 0U;
        rec.reserved0 = 0U;
        rec.lines = static_cast<uint16_t>(nl);
        rec.sourceGame = srcGame;
        outDs.decisions.push_back(rec);
        origIndices.push_back(outDs.decisions.size() - 1U);

        das::OutOfTbTeacherMoveRec mr{};
        std::memcpy(mr.afterRows, rows, sizeof(mr.afterRows));
        mr.linesCleared = 0U;
        mr.endingDasBucket = kb;
        mr.flags = static_cast<uint8_t>(das::OUT_OF_TB_MOVE_FLAG_SUPERVISED
                                        | (inTbFlag ? das::OUT_OF_TB_MOVE_FLAG_IN_TB : 0U));
        outDs.moves.push_back(mr);
      }
    };

    // 1. Clean 0-hole boards (H=0..10) sampled from fhTb keys (keys-only, zero slice reads).
    int gotClean = 0;
    for (int trial = 0; trial < cfg.cleanCount * 50 && gotClean < cfg.cleanCount; ++trial) {
      const uint64_t idx = rng.nextU64() % fhTb.size();
      uint16_t rows[das::BOARD_ROWS];
      das::decodeBoardKey(fhTb.keyAt(idx), rows);
      const int h = boardMaxHeightRows(rows);
      if (h > 10 || boardHolesRows(rows) != 0 || excl.containsRows(rows)) {
        continue;
      }
      const int nl = minL + static_cast<int>(rng.nextU64() % static_cast<uint64_t>(spanL));
      const int nextP = rng.sampleOpeningPiece(das::RngMode::Nes);
      pushAnchorBoard(rows, nl, nextP, 4U, static_cast<uint32_t>(gotClean), true);
      ++gotClean;
    }
    fhTb.adviseDontNeedKeys();

    // 2. Probe-disjoint tall slabs & messy high boards (H=14..19, 0..3 holes) across L=200..229.
    int gotDead = 0;
    for (int trial = 0; trial < cfg.deadCount * 20 && gotDead < cfg.deadCount; ++trial) {
      uint16_t rows[das::BOARD_ROWS] = {};
      const int h = 14 + static_cast<int>(rng.nextU64() % 6ULL);
      const int wellCol = static_cast<int>(rng.nextU64() % 10ULL);
      const int style = static_cast<int>(rng.nextU64() % 3ULL);
      for (int r = das::BOARD_ROWS - h; r < das::BOARD_ROWS; ++r) {
        if (style == 0) {
          uint16_t m = static_cast<uint16_t>(das::FULL_ROW_MASK & ~(1U << (9 - wellCol)));
          if (r == das::BOARD_ROWS - h) {
            const int jitterCol = static_cast<int>(rng.nextU64() % 10ULL);
            m &= static_cast<uint16_t>(~(1U << (9 - jitterCol)));
          }
          rows[r] = m;
        } else if (style == 1) {
          rows[r] = static_cast<uint16_t>(das::FULL_ROW_MASK & ~(1U << (9 - wellCol)));
        } else {
          const int c0 = 2 + static_cast<int>(rng.nextU64() % 4ULL);
          const int w = 3 + static_cast<int>(rng.nextU64() % 3ULL);
          uint16_t m = 0U;
          for (int c = c0; c < std::min(10, c0 + w); ++c) {
            m |= static_cast<uint16_t>(1U << (9 - c));
          }
          rows[r] = m;
        }
      }
      if (style == 1) {
        const int nh = 1 + static_cast<int>(rng.nextU64() % 3ULL);
        for (int k = 0; k < nh; ++k) {
          const int rr = das::BOARD_ROWS - 1
                         - static_cast<int>(rng.nextU64() % static_cast<uint64_t>(h - 1));
          const int cc = static_cast<int>(rng.nextU64() % 10ULL);
          rows[rr] &= static_cast<uint16_t>(~(1U << (9 - cc)));
        }
      }
      if (excl.containsRows(rows) || boardMaxHeightRows(rows) < 14) {
        continue;
      }
      const int nl = minL + static_cast<int>(rng.nextU64() % static_cast<uint64_t>(spanL));
      const int nextP = rng.sampleOpeningPiece(das::RngMode::Nes);
      pushAnchorBoard(rows, nl, nextP, 3U, static_cast<uint32_t>(1000000 + gotDead), false);
      ++gotDead;
    }
    fprintf(stderr, "[clean-anchors] prepared %d clean + %d tall-slab anchor boards (%zu 1-move dec)\n",
            gotClean, gotDead, outDs.decisions.size());
    fflush(stderr);
  }

  outDs.header.numDecisions = static_cast<uint32_t>(outDs.decisions.size());
  outDs.header.totalMoves = static_cast<uint32_t>(outDs.moves.size());
  const size_t nDec = outDs.decisions.size();
  if (nDec == 0) {
    fprintf(stderr, "Error: 0 decisions to label\n");
    return 1;
  }

  // Strictly keep ONLY slices [fhSwitchLine .. fhTb.maxLines()] resident (~4.74 GB for 220..229).
  if (cfg.fhSwitchLine > fhTb.minLines()) {
    fhTb.adviseLineRangeDontNeed(fhTb.minLines(), cfg.fhSwitchLine - 1);
  }
  fhTb.adviseLineRangeWillNeed(cfg.fhSwitchLine, fhTb.maxLines());

  const das::DasRtMoveTables tables(moveCfg);
  WalkerContext ctx;
  ctx.statTb = &statTb;
  ctx.statNn = &statNn;
  ctx.fhTb = &fhTb;
  ctx.fhNn = &fhNn;
  ctx.tables = &tables;
  ctx.statDisc = das::StepDiscountTable20::make(statTb.gamma(), statTb.discountMode());
  ctx.transProb = das::detail::buildTransitionProbMatrix(das::RngMode::Nes);
  ctx.rngMode = das::RngMode::Nes;
  ctx.K = 2;
  ctx.fhSwitchLine = cfg.fhSwitchLine;
  ctx.terminalLines = fhTb.terminalLines();
  ctx.statMargin = cfg.statMargin;
  ctx.fhMargin = cfg.fhMargin;
  ctx.statEmptyVal = statTb.emptyBoardValue();
  const int nFhSlices = fhTb.maxLines() - cfg.fhSwitchLine + 1;
  ctx.fhScalers.resize(static_cast<size_t>(nFhSlices));
  for (int l = cfg.fhSwitchLine; l <= fhTb.maxLines(); ++l) {
    ctx.fhScalers[static_cast<size_t>(l - cfg.fhSwitchLine)].init(
        ctx.fhTb, static_cast<const das::IndexedFhDasTablebase *>(nullptr), ctx.fhNn, 2,
        ctx.rngMode, ctx.statEmptyVal, ctx.fhMargin, l);
  }

  fprintf(stderr,
          "[rt_crn_dig_harvester] mode=%s shard=%d/%d decisions=%zu moves=%zu streams=%d "
          "switchLine=%d threads=%d seed=%llu\n",
          cfg.mode.c_str(), cfg.shardIdx, cfg.shardTotal, nDec, outDs.moves.size(), cfg.numStreams,
          cfg.fhSwitchLine, cfg.threads, static_cast<unsigned long long>(cfg.seed));
  fflush(stderr);

  const auto t0 = std::chrono::steady_clock::now();
  std::atomic<size_t> nextDec{0};
  std::atomic<size_t> doneDec{0};
  std::atomic<uint64_t> totRollouts{0};
  std::atomic<uint64_t> totSteps{0};
  std::atomic<uint64_t> totSurv230{0};
  std::atomic<int64_t> lastLogMs{0};

  const int poolThreads = std::max(1, std::min(cfg.threads, static_cast<int>(nDec)));
  std::vector<std::thread> workers;
  workers.reserve(static_cast<size_t>(poolThreads));

  for (int t = 0; t < poolThreads; ++t) {
    workers.emplace_back([&]() {
      WalkerScratch sc;
      for (;;) {
        const size_t di = nextDec.fetch_add(1, std::memory_order_relaxed);
        if (di >= nDec) {
          break;
        }
        auto &d = outDs.decisions[di];
        const uint64_t dSeed = das::detail::splitmix64Mix(
            cfg.seed ^ (static_cast<uint64_t>(d.sourceGame) * 0x9E3779B97F4A7C15ULL)
            ^ (static_cast<uint64_t>(origIndices[di]) * 0xBF58476D1CE4E5B9ULL));
        buildStratifiedStreams(static_cast<int>(d.nextPiece), cfg.numStreams, dSeed, sc.streams);

        double bestQ = -1e30;
        uint64_t lRoll = 0, lSteps = 0, lSurv = 0;
        for (uint16_t mi = 0; mi < d.moveCount; ++mi) {
          auto &mr = outDs.moves[static_cast<size_t>(d.moveOffset + mi)];
          const int nl = static_cast<int>(d.lines) + static_cast<int>(mr.linesCleared);
          const double rew1 =
              das::fhRewardAtLines18Start(static_cast<int>(d.lines), mr.linesCleared);
          if (nl >= ctx.terminalLines) {
            mr.contBellman = 0.0f;
            mr.qBellman = static_cast<float>(rew1);
            mr.qRollout = 0.0f;
            mr.flags = static_cast<uint8_t>((mr.flags | das::OUT_OF_TB_MOVE_FLAG_TERMINAL)
                                            & ~das::OUT_OF_TB_MOVE_FLAG_SUPERVISED);
            if (rew1 > bestQ) {
              bestQ = rew1;
            }
            continue;
          }

          const das::Board20 bAfter = das::Board20::fromRows(mr.afterRows);
          const int repDas =
              das::dasBucketRepresentativeCharge(static_cast<int>(mr.endingDasBucket), 2);
          uint64_t mvSteps = 0, mvSurv = 0;
          const double meanCont =
              evalMoveAllCrnHoisted(ctx, bAfter, static_cast<int>(d.nextPiece), repDas, nl,
                                    cfg.numStreams, sc, mvSteps, mvSurv);
          lRoll += static_cast<uint64_t>(cfg.numStreams);
          lSteps += mvSteps;
          lSurv += mvSurv;

          const double qVal = rew1 + meanCont;
          mr.contBellman = static_cast<float>(meanCont);
          mr.qBellman = static_cast<float>(qVal);
          mr.qRollout = 0.0f;
          mr.flags = static_cast<uint8_t>((mr.flags | das::OUT_OF_TB_MOVE_FLAG_SUPERVISED)
                                          & ~das::OUT_OF_TB_MOVE_FLAG_TERMINAL);
          if (qVal > bestQ) {
            bestQ = qVal;
          }
        }
        d.vParentBellman = static_cast<float>(std::max(0.0, bestQ));
        totRollouts.fetch_add(lRoll, std::memory_order_relaxed);
        totSteps.fetch_add(lSteps, std::memory_order_relaxed);
        totSurv230.fetch_add(lSurv, std::memory_order_relaxed);

        const size_t done = doneDec.fetch_add(1, std::memory_order_relaxed) + 1;
        const auto nowMs = std::chrono::duration_cast<std::chrono::milliseconds>(
                               std::chrono::steady_clock::now() - t0)
                               .count();
        int64_t prevMs = lastLogMs.load(std::memory_order_relaxed);
        if (done == nDec
            || (nowMs - prevMs >= 15000 && lastLogMs.compare_exchange_strong(prevMs, nowMs))) {
          const double sec = std::max(1e-3, static_cast<double>(nowMs) / 1000.0);
          const double rate = static_cast<double>(done) / sec;
          const double etaMin =
              (rate > 0.0 && done < nDec) ? (static_cast<double>(nDec - done) / rate / 60.0) : 0.0;
          const uint64_t rCnt =
              std::max<uint64_t>(1ULL, totRollouts.load(std::memory_order_relaxed));
          const double survPct =
              100.0 * static_cast<double>(totSurv230.load(std::memory_order_relaxed))
              / static_cast<double>(rCnt);
          const double avgStp = static_cast<double>(totSteps.load(std::memory_order_relaxed))
                                / static_cast<double>(rCnt);
          fprintf(stderr,
                  "[progress] %zu/%zu (%.2f dec/s) — elapsed %.1fm, ETA %.1fm | "
                  "surv230=%.1f%% avgSteps=%.1f\n",
                  done, nDec, rate, sec / 60.0, etaMin, survPct, avgStp);
          fflush(stderr);
        }
      }
    });
  }
  for (auto &w : workers) {
    w.join();
  }

  fhTb.adviseLineRangeDontNeed(fhTb.minLines(), fhTb.maxLines());

  if (!das::writeOutOfTbTeacherDataset(cfg.outPath, outDs, &err)) {
    fprintf(stderr, "Error writing SRDIGT03 '%s': %s\n", cfg.outPath.c_str(), err.c_str());
    return 1;
  }

  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  const uint64_t rCnt = std::max<uint64_t>(1ULL, totRollouts.load());
  printf("DONE rt_crn_dig_harvester -> %s (%zu dec, %zu moves, %llu rollouts in %.1fs [%.2f dec/s], "
         "surv230=%.1f%%, avgSteps=%.2f)\n",
         cfg.outPath.c_str(), nDec, outDs.moves.size(), static_cast<unsigned long long>(rCnt), sec,
         static_cast<double>(nDec) / std::max(1e-6, sec),
         100.0 * static_cast<double>(totSurv230.load()) / static_cast<double>(rCnt),
         static_cast<double>(totSteps.load()) / static_cast<double>(rCnt));
  return 0;
}
