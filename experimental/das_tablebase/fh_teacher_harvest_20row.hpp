#ifndef DAS_TABLEBASE_FH_TEACHER_HARVEST_20ROW_HPP
#define DAS_TABLEBASE_FH_TEACHER_HARVEST_20ROW_HPP

// 2D-stratified (10-line band x tier) finite-horizon out-of-TB teacher harvester (SRTBS001 ->
// SRDIGT03) supporting:
//   - Tier 4 (OUT_OF_TB_TIER_FRONTIER = 4) mixed IN/OUT direct frontier exit capture
//   - Balanced 10-line band x tier quotas (35% T4 including off-policy, 25% T1, 20% T2, 20% T3)
//   - Non-terminating per-band capture caps (`maxPerBand = 2`) so games traverse all bands
//   - Staggered top-4 near-policy exploration perturbations (`exploreEps = 0.08`)
//   - Direct off-policy 1-step frontier exits sampled uniformly from `fhTb` board keys
//   - 1..4 member finite-horizon ensemble pointwise-minimum Bellman leaf labeling
//   - Strict zero-overlap root-board exclusion (`OutOfTbBoardKeySet`)
// Guarantees 1T == MT bit-identical SRDIGT03 outputs across all RAM modes and thread counts.

#include "out_of_tb_teacher_20row.hpp"
#include "tbnn_precompute_adapter.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#if defined(__APPLE__)
#include <sys/sysctl.h>
#elif defined(__linux__) || defined(__unix__)
#include <unistd.h>
#endif

namespace das {

inline constexpr int FH_HARVEST_BAND_LINES = 10;
inline constexpr int FH_MAX_HARVEST_BANDS = 64;
inline constexpr int FH_HARVEST_BATCH_GAMES = 4096;
inline constexpr int FH_OFF_POLICY_BATCH_TRIALS = 2048;
inline constexpr int FH_EXPLORE_TOPK = 4;

inline constexpr double FH_TIER1_QUOTA_FRAC = 0.25;
inline constexpr double FH_TIER2_QUOTA_FRAC = 0.20;
inline constexpr double FH_TIER3_QUOTA_FRAC = 0.20;
inline constexpr double FH_TIER4_QUOTA_FRAC = 0.35;
inline constexpr double FH_DEFAULT_OFF_POLICY_FRAC = 0.15;
inline constexpr double FH_DEFAULT_EXPLORE_EPS = 0.08;
inline constexpr int FH_DEFAULT_MAX_PER_BAND = 2;
inline constexpr double FH_FRONTIER_COMPETITIVE_GAP_PTS = 15000.0;

struct FhHarvestBandSpec {
  int loLine = 0;
  int hiLine = 0;
  int totalQuota = 0;
  int offPolicyQuota = 0;
  std::array<int, OUT_OF_TB_MAX_TIER + 1> gameplayQuota{}; // 1..4
};

struct FhHarvestQuotaPlan {
  int minLines = 0;
  int maxLines = 0;
  int totalDecisions = 0;
  std::vector<FhHarvestBandSpec> bands;

  int bandFor(int lineCount) const noexcept {
    if (bands.empty()) {
      return 0;
    }
    const int idx = (lineCount - minLines) / FH_HARVEST_BAND_LINES;
    return std::clamp(idx, 0, static_cast<int>(bands.size()) - 1);
  }
};

// Partitions `[minLines .. maxLines]` into 10-line bands with slice-proportional totals (exact
// 1/3 per decade for 200..229), splitting each band into off-policy Tier 4 exits plus gameplay
// Tiers 1..4 (default 35% T4 [15% off-policy + 20% gameplay], 25% T1, 20% T2, 20% T3).
inline FhHarvestQuotaPlan buildFhHarvestQuotaPlan(int minLines, int maxLines, int numDecisions,
                                                  double offPolicyFrac) {
  FhHarvestQuotaPlan plan{};
  plan.minLines = minLines;
  plan.maxLines = maxLines;
  plan.totalDecisions = std::max(0, numDecisions);
  if (minLines > maxLines || numDecisions <= 0) {
    return plan;
  }

  const int totalSlices = maxLines - minLines + 1;
  const int numBands = std::min(FH_MAX_HARVEST_BANDS,
                                (totalSlices + FH_HARVEST_BAND_LINES - 1) / FH_HARVEST_BAND_LINES);
  plan.bands.resize(static_cast<size_t>(numBands));

  // Largest-remainder allocation of totalDecisions across bands proportional to slice count.
  std::vector<double> bandRem(static_cast<size_t>(numBands), 0.0);
  int assignedBand = 0;
  for (int b = 0; b < numBands; ++b) {
    auto &bs = plan.bands[static_cast<size_t>(b)];
    bs.loLine = minLines + b * FH_HARVEST_BAND_LINES;
    bs.hiLine =
        (b + 1 == numBands) ? maxLines : std::min(maxLines, bs.loLine + FH_HARVEST_BAND_LINES - 1);
    const int slices = bs.hiLine - bs.loLine + 1;
    const double exact = static_cast<double>(numDecisions)
                         * static_cast<double>(slices)
                         / static_cast<double>(totalSlices);
    bs.totalQuota = static_cast<int>(std::floor(exact));
    bandRem[static_cast<size_t>(b)] = exact - static_cast<double>(bs.totalQuota);
    assignedBand += bs.totalQuota;
  }
  while (assignedBand < numDecisions) {
    int bestB = 0;
    for (int b = 1; b < numBands; ++b) {
      if (bandRem[static_cast<size_t>(b)] > bandRem[static_cast<size_t>(bestB)] + 1e-12) {
        bestB = b;
      }
    }
    ++plan.bands[static_cast<size_t>(bestB)].totalQuota;
    bandRem[static_cast<size_t>(bestB)] = -1.0;
    ++assignedBand;
  }

  const double opFrac = std::isfinite(offPolicyFrac) ? std::clamp(offPolicyFrac, 0.0, 1.0) : 0.0;
  for (auto &bs : plan.bands) {
    const int B = bs.totalQuota;
    if (B <= 0) {
      continue;
    }
    const int offQ = std::clamp(static_cast<int>(std::llround(B * opFrac)), 0, B);
    bs.offPolicyQuota = offQ;
    const int gpTotal = B - offQ;
    if (gpTotal <= 0) {
      continue;
    }

    // Target gameplay weights for Tiers 1..4 inside this band.
    std::array<double, OUT_OF_TB_MAX_TIER + 1> w{};
    if (opFrac <= FH_TIER4_QUOTA_FRAC) {
      w[1] = FH_TIER1_QUOTA_FRAC;
      w[2] = FH_TIER2_QUOTA_FRAC;
      w[3] = FH_TIER3_QUOTA_FRAC;
      w[4] = std::max(0.0, FH_TIER4_QUOTA_FRAC - opFrac);
    } else {
      w[1] = FH_TIER1_QUOTA_FRAC;
      w[2] = FH_TIER2_QUOTA_FRAC;
      w[3] = FH_TIER3_QUOTA_FRAC;
      w[4] = 0.0;
    }
    const double wSum = w[1] + w[2] + w[3] + w[4];
    std::array<double, OUT_OF_TB_MAX_TIER + 1> rem{};
    int assigned = 0;
    for (int t = 1; t <= static_cast<int>(OUT_OF_TB_MAX_TIER); ++t) {
      const double exact = (wSum > 0.0) ? (static_cast<double>(gpTotal) * w[t] / wSum) : 0.0;
      bs.gameplayQuota[t] = static_cast<int>(std::floor(exact));
      rem[t] = exact - static_cast<double>(bs.gameplayQuota[t]);
      assigned += bs.gameplayQuota[t];
    }
    while (assigned < gpTotal) {
      int bestT = 1;
      for (int t = 2; t <= static_cast<int>(OUT_OF_TB_MAX_TIER); ++t) {
        if (rem[t] > rem[bestT] + 1e-12) {
          bestT = t;
        }
      }
      ++bs.gameplayQuota[bestT];
      rem[bestT] = -1.0;
      ++assigned;
    }
  }
  return plan;
}

struct FhHarvestRunConfig {
  double outMargin = 0.05;
  double allOutMargin = 0.0;
  int numDecisions = 40000;
  int maxGames = 100000;
  int maxPerBand = FH_DEFAULT_MAX_PER_BAND;
  int maxPerGame = 8;
  bool hasExplicitMaxPerGame = false;
  int minPieceSpacing = 2;
  double exploreFrac = 0.20;
  double exploreEps = FH_DEFAULT_EXPLORE_EPS;
  double offPolicyFrac = FH_DEFAULT_OFF_POLICY_FRAC;
  int tier2Ply3K2 = 3;
  int ply3BeamK1 = 4;
  int ply3BeamK2 = 4;
  bool tier4Ply3 = false;
  bool rootsOnly = false;
  uint64_t seed = 60000000ULL;
  int threads = 1;
  bool verbose = true;
  FhPrefixWarmupConfig20 prefix{};
};

struct FhHarvestRunResult {
  bool ok = false;
  bool hitMoveCap = false;
  std::string error;
  int64_t gamesRun = 0;
  int64_t offPolicyTrials = 0;
  size_t offPolicyCaptured = 0;
  std::array<int, OUT_OF_TB_MAX_TIER + 1> tierGot{}; // 1..4
  std::vector<std::array<int, OUT_OF_TB_MAX_TIER + 1>> bandTierGot;
  std::vector<int> bandOffPolicyGot;
  FhHarvestQuotaPlan quotaPlan;
  OutOfTbTeacherDataset dataset;
};

namespace fh_harvest_detail {

inline uint64_t detectHostRamBytes() noexcept {
#if defined(__APPLE__)
  uint64_t memBytes = 0ULL;
  size_t len = sizeof(memBytes);
  int mib[2] = {CTL_HW, HW_MEMSIZE};
  if (::sysctl(mib, 2, &memBytes, &len, nullptr, 0) == 0) {
    return memBytes;
  }
  return 0ULL;
#elif defined(__linux__) || defined(__unix__)
  const long pages = ::sysconf(_SC_PHYS_PAGES);
  const long pageSize = ::sysconf(_SC_PAGE_SIZE);
  if (pages > 0 && pageSize > 0) {
    return static_cast<uint64_t>(pages) * static_cast<uint64_t>(pageSize);
  }
  return 0ULL;
#else
  return 0ULL;
#endif
}

inline int countBoardHoles20(const uint16_t rows[BOARD_ROWS]) noexcept {
  uint32_t covered = 0U;
  int holes = 0;
  for (int r = 0; r < BOARD_ROWS; ++r) {
    const uint32_t row = static_cast<uint32_t>(rows[r] & FULL_ROW_MASK);
    holes += __builtin_popcount((~row) & covered);
    covered |= row;
  }
  return holes;
}

struct FhPendingCapture {
  Board20 board = Board20::empty();
  int8_t curPiece = 0;
  int8_t nextPiece = 0;
  int8_t dasCharge = static_cast<int8_t>(DAS_MAX_CHARGE);
  uint8_t crisisTier = 1U;
  uint16_t lines = 0U;
  uint32_t sourceGame = 0U;
  bool isOffPolicy = false;
};

struct alignas(128) FhLabeledCapture {
  OutOfTbTeacherDecisionRec rec{};
  std::vector<OutOfTbTeacherMoveRec> moves;
  bool isOffPolicy = false;
};

template <typename FhTbType>
inline void
labelFhCapturesBatch(const std::vector<FhPendingCapture> &acceptedBatch, const FhTbType &fhTb,
                     const FhBoundaryEnsemble &ensemble, const DasRtMoveTables &tables,
                     const FhHarvestRunConfig &cfg, bool fullRamResident, int poolThreads,
                     detail::PersistentWorkerPool &pool,
                     std::vector<RtBellmanLabelScratch> &workerScratches,
                     std::vector<size_t> &capOrder, std::vector<FhLabeledCapture> &labeledBatch) {
  const size_t nAccepted = acceptedBatch.size();
  if (nAccepted == 0) {
    return;
  }
  if (labeledBatch.size() < nAccepted) {
    labeledBatch.resize(nAccepted);
  }
  if (cfg.rootsOnly) {
    const int K = fhTb.numDasBuckets();
    const int termL = fhTb.terminalLines();
    const int activeThreads = std::min(poolThreads, static_cast<int>(nAccepted));
    std::atomic<size_t> nextCi{0};
    pool.run([&](int tid) {
      if (tid >= activeThreads) {
        return;
      }
      RtDecisionWorkspace &ws = *workerScratches[static_cast<size_t>(tid)].ws1;
      detail::RtCellGeom cells[DAS_MAX_LOCK_MOVES];
      for (;;) {
        const size_t ci = nextCi.fetch_add(1, std::memory_order_relaxed);
        if (ci >= nAccepted) {
          break;
        }
        const auto &pc = acceptedBatch[ci];
        auto &lc = labeledBatch[ci];
        lc.isOffPolicy = pc.isOffPolicy;
        lc.rec = {};
        lc.moves.clear();
        const int startDas = std::clamp(static_cast<int>(pc.dasCharge), 0, DAS_CHARGE_MAX);
        ws.search(tables, pc.board, static_cast<int>(pc.curPiece), &startDas, 1,
                  /*forceZeroRt=*/false);
        const int nCells = ws.numCells();
        if (nCells <= 0 || nCells > DAS_MAX_LOCK_MOVES) {
          continue;
        }
        detail::buildRtCellGeom(pc.board, static_cast<int>(pc.curPiece), K, /*zeroRt=*/false, ws,
                                cells);
        std::memcpy(lc.rec.rows, pc.board.rows(), sizeof(lc.rec.rows));
        lc.rec.moveCount = static_cast<uint16_t>(nCells);
        lc.rec.curPiece = pc.curPiece;
        lc.rec.nextPiece = pc.nextPiece;
        lc.rec.dasCharge = pc.dasCharge;
        lc.rec.crisisTier = pc.crisisTier;
        lc.rec.hasRolloutQ = 0U;
        lc.rec.reserved0 = 0U;
        lc.rec.lines = pc.lines;
        lc.rec.reserved1 = 0U;
        lc.rec.sourceGame = pc.sourceGame;
        lc.rec.vParentBellman = 0.0f;
        lc.moves.resize(static_cast<size_t>(nCells));
        for (int i = 0; i < nCells; ++i) {
          const detail::RtCellGeom &u = cells[i];
          OutOfTbTeacherMoveRec &mr = lc.moves[static_cast<size_t>(i)];
          mr = {};
          std::memcpy(mr.afterRows, u.afterRows, sizeof(mr.afterRows));
          mr.linesCleared = u.lc;
          mr.endingDasBucket =
              static_cast<uint8_t>(dasChargeToBucket(static_cast<int>(u.bestOverallDas), K));
          const int nl = static_cast<int>(pc.lines) + static_cast<int>(u.lc);
          uint8_t fl = 0U;
          if (nl >= termL) {
            fl |= OUT_OF_TB_MOVE_FLAG_TERMINAL | OUT_OF_TB_MOVE_FLAG_IN_TB;
          } else {
            fl |= OUT_OF_TB_MOVE_FLAG_SUPERVISED;
            if (u.fitsKey && fhTb.contains(u.afterKey)) {
              fl |= OUT_OF_TB_MOVE_FLAG_IN_TB;
            }
          }
          mr.flags = fl;
        }
      }
    });
    return;
  }
  capOrder.resize(nAccepted);
  for (size_t ci = 0; ci < nAccepted; ++ci) {
    capOrder[ci] = ci;
  }
  auto tierWorkPriority = [&](uint8_t t) noexcept -> int {
    if (t == 3U)
      return 4;
    if (t == 2U)
      return 3;
    if (t == OUT_OF_TB_TIER_FRONTIER)
      return cfg.tier4Ply3 ? 2 : 1;
    return 1;
  };
  auto is2StepTier = [&](uint8_t t) noexcept -> bool {
    return (cfg.tier2Ply3K2 > 0)
           && (t == 2U || t == 3U || (t == OUT_OF_TB_TIER_FRONTIER && cfg.tier4Ply3));
  };

  if (fullRamResident) {
    std::sort(capOrder.begin(), capOrder.end(), [&](size_t a, size_t b) noexcept {
      const int pa = tierWorkPriority(acceptedBatch[a].crisisTier);
      const int pb = tierWorkPriority(acceptedBatch[b].crisisTier);
      if (pa != pb) {
        return pa > pb;
      }
      if (acceptedBatch[a].lines != acceptedBatch[b].lines) {
        return acceptedBatch[a].lines < acceptedBatch[b].lines;
      }
      return a < b;
    });

    const int activeThreads = std::min(poolThreads, static_cast<int>(nAccepted));
    std::atomic<size_t> nextOffset{0};
    pool.run([&](int tid) {
      if (tid >= activeThreads) {
        return;
      }
      RtBellmanLabelScratch &sc = workerScratches[static_cast<size_t>(tid)];
      for (;;) {
        const size_t off = nextOffset.fetch_add(1, std::memory_order_relaxed);
        if (off >= nAccepted) {
          break;
        }
        const size_t ci = capOrder[off];
        const auto &pc = acceptedBatch[ci];
        auto &lc = labeledBatch[ci];
        lc.isOffPolicy = pc.isOffPolicy;
        labelDecisionFhRtBellman20(pc.board, static_cast<int>(pc.curPiece),
                                   static_cast<int>(pc.nextPiece), static_cast<int>(pc.dasCharge),
                                   static_cast<int>(pc.lines), pc.crisisTier, pc.sourceGame, fhTb,
                                   ensemble, tables, cfg.outMargin, cfg.allOutMargin,
                                   cfg.tier2Ply3K2, sc, lc.rec, lc.moves, cfg.tier4Ply3);
      }
    });
    return;
  }

  constexpr int LABEL_BAND_WIDTH = 1;
  constexpr size_t STREAM_WILLNEED_MIN_GROUP = 16U;
  const int minLines = fhTb.minLines();
  const int maxLines = fhTb.maxLines();
  auto bandOf = [&](size_t idx) noexcept -> int {
    return (static_cast<int>(acceptedBatch[idx].lines) - minLines) / LABEL_BAND_WIDTH;
  };
  std::sort(capOrder.begin(), capOrder.end(), [&](size_t a, size_t b) noexcept {
    const int ba = bandOf(a);
    const int bb = bandOf(b);
    if (ba != bb) {
      return ba < bb;
    }
    const int pa = tierWorkPriority(acceptedBatch[a].crisisTier);
    const int pb = tierWorkPriority(acceptedBatch[b].crisisTier);
    if (pa != pb) {
      return pa > pb;
    }
    return a < b;
  });

  int prevLabelLine = minLines + bandOf(capOrder[0]) * LABEL_BAND_WIDTH;
  int labelPrefetchedHi = minLines - 1;
  size_t pos = 0;
  while (pos < nAccepted) {
    const int curBand = bandOf(capOrder[pos]);
    const int bandLoLine = minLines + curBand * LABEL_BAND_WIDTH;
    int bandMaxLine = static_cast<int>(acceptedBatch[capOrder[pos]].lines);
    bool bandNeeds3Ply = is2StepTier(acceptedBatch[capOrder[pos]].crisisTier);
    size_t grpEnd = pos + 1;
    while (grpEnd < nAccepted && bandOf(capOrder[grpEnd]) == curBand) {
      const auto &pc = acceptedBatch[capOrder[grpEnd]];
      bandMaxLine = std::max(bandMaxLine, static_cast<int>(pc.lines));
      if (is2StepTier(pc.crisisTier)) {
        bandNeeds3Ply = true;
      }
      ++grpEnd;
    }

    if (bandLoLine > prevLabelLine) {
      fhTb.adviseSlicesDontNeedBefore(prevLabelLine, bandLoLine);
      prevLabelLine = bandLoLine;
    }
    const size_t grpCount = grpEnd - pos;
    if (grpCount >= STREAM_WILLNEED_MIN_GROUP) {
      const int lookahead = bandNeeds3Ply ? 12 : 8;
      const int wantHi = std::min(maxLines, bandMaxLine + lookahead);
      const int prefLo = std::max(bandLoLine, labelPrefetchedHi + 1);
      if (prefLo <= wantHi) {
        fhTb.adviseLineRangeWillNeed(prefLo, wantHi);
        labelPrefetchedHi = wantHi;
      }
    }
    const int activeThreads = std::min(poolThreads, static_cast<int>(grpCount));
    std::atomic<size_t> nextOffset{0};
    pool.run([&](int tid) {
      if (tid >= activeThreads) {
        return;
      }
      RtBellmanLabelScratch &sc = workerScratches[static_cast<size_t>(tid)];
      for (;;) {
        const size_t off = nextOffset.fetch_add(1, std::memory_order_relaxed);
        if (off >= grpCount) {
          break;
        }
        const size_t ci = capOrder[pos + off];
        const auto &pc = acceptedBatch[ci];
        auto &lc = labeledBatch[ci];
        lc.isOffPolicy = pc.isOffPolicy;
        labelDecisionFhRtBellman20(pc.board, static_cast<int>(pc.curPiece),
                                   static_cast<int>(pc.nextPiece), static_cast<int>(pc.dasCharge),
                                   static_cast<int>(pc.lines), pc.crisisTier, pc.sourceGame, fhTb,
                                   ensemble, tables, cfg.outMargin, cfg.allOutMargin,
                                   cfg.tier2Ply3K2, sc, lc.rec, lc.moves, cfg.tier4Ply3);
      }
    });
    pos = grpEnd;
  }
  fhTb.adviseSlicesDontNeedBefore(prevLabelLine, maxLines + 1);
}

inline void appendFhLabeledBatch(const std::vector<FhLabeledCapture> &labeledBatch,
                                 size_t nAccepted, const FhHarvestQuotaPlan &quotaPlan,
                                 FhHarvestRunResult &res) {
  for (size_t ci = 0; ci < nAccepted; ++ci) {
    const auto &lc = labeledBatch[ci];
    if (lc.moves.empty()) {
      continue;
    }
    if (static_cast<uint64_t>(res.dataset.moves.size()) + lc.moves.size()
        > OUT_OF_TB_TEACHER_MAX_MOVES) {
      res.hitMoveCap = true;
      break;
    }
    OutOfTbTeacherDecisionRec rec = lc.rec;
    rec.moveOffset = static_cast<uint32_t>(res.dataset.moves.size());
    res.dataset.decisions.push_back(rec);
    res.dataset.moves.insert(res.dataset.moves.end(), lc.moves.begin(), lc.moves.end());
    const int b = quotaPlan.bandFor(static_cast<int>(rec.lines));
    ++res.tierGot[rec.crisisTier];
    ++res.bandTierGot[static_cast<size_t>(b)][rec.crisisTier];
    if (lc.isOffPolicy) {
      ++res.offPolicyCaptured;
      ++res.bandOffPolicyGot[static_cast<size_t>(b)];
    }
  }
}

} // namespace fh_harvest_detail

// Runs deterministic 2D-stratified FH NB RT out-of-TB teacher harvesting (SRTBS001 -> SRDIGT03).
// Phase 0 draws uniform off-policy 1-step frontier exits directly from `fhTb` board keys across
// each 10-line band; Phase A/B/C runs lockstep gameplay rollouts with non-terminating per-band
// capture caps and staggered top-4 exploration, labeling all accepted captures with the exact
// 1..4 member ensemble pointwise-minimum RT Bellman operator.
inline FhHarvestRunResult runHarvestFhRt20(const IndexedFhDasTablebase &fhTb,
                                           const FhBoundaryEnsemble &ensemble,
                                           const FhHarvestRunConfig &cfg,
                                           const IndexedDasRtTablebase *prefixTb = nullptr,
                                           const TinyDasNet *prefixNn = nullptr,
                                           const OutOfTbBoardKeySet *excludeKeys = nullptr) {
  FhHarvestRunResult res{};
  const auto t0 = std::chrono::steady_clock::now();

  if (!fhTb.isLoaded() || fhTb.size() == 0ULL) {
    res.error = "FH tablebase is not loaded or empty";
    return res;
  }
  if (!std::isfinite(cfg.outMargin)
      || cfg.outMargin < 0.0
      || cfg.outMargin > 1.0
      || !std::isfinite(cfg.allOutMargin)
      || cfg.allOutMargin < 0.0
      || cfg.allOutMargin >= 1.0
      || cfg.maxPerBand <= 0
      || cfg.maxPerBand > 64
      || cfg.numDecisions <= 0
      || cfg.maxGames <= 0) {
    res.error = "Invalid FH harvest configuration (margins/maxPerBand/numDecisions/maxGames)";
    return res;
  }
  if (cfg.tier4Ply3 && cfg.tier2Ply3K2 <= 0) {
    res.error = "tier4Ply3=true requires tier2Ply3K2 > 0";
    return res;
  }
  const int K = fhTb.numDasBuckets();
  const int minLines = fhTb.minLines();
  const int maxLines = fhTb.maxLines();
  const int terminalLines = fhTb.terminalLines();
  const RngMode rngMode = fhTb.rngMode();
  FhBoundaryEnsemble validatedEns{};
  if (ensemble.empty()
      || !validateFhBoundaryEnsemble(ensemble.nets.data(), ensemble.count, fhTb.levelBand(), K,
                                     rngMode, validatedEns, &res.error)
      || !validatedEns.isFiniteHorizon()) {
    if (res.error.empty()) {
      res.error = "Finite-horizon boundary NNUE ensemble is required";
    }
    return res;
  }
  const TinyDasNet &playNn = *validatedEns.primary();

  const int rtFrames = static_cast<int>(fhTb.header().reactionTimeFrames);
  const MoveSearchConfig moveCfg = moveConfigFromHeaderFh(fhTb.header());
  const DasRtMoveTables tables(moveCfg);
  const BackendContexts bc = BackendContexts::make10Hz();
  const auto transProb = detail::buildTransitionProbMatrix(rngMode);

  const bool hasPrefix = (prefixTb != nullptr && prefixTb->isLoaded());
  const StepDiscountTable20 prefixDisc =
      hasPrefix ? StepDiscountTable20::make(prefixTb->gamma(), prefixTb->discountMode())
                : StepDiscountTable20::make(0.975, DiscountMode::PerLine);

  const uint64_t fhApproxBytes = fhTb.size()
                                 * (static_cast<uint64_t>(fhTb.numSlices())
                                        * static_cast<uint64_t>(fhTb.valuesPerBoard())
                                        * sizeof(uint16_t)
                                    + 48ULL);
  const uint64_t prefixApproxBytes =
      hasPrefix ? (prefixTb->size()
                   * (static_cast<uint64_t>(prefixTb->valuesPerBoard()) * sizeof(float) + 48ULL))
                : 0ULL;
  const uint64_t hostRamBytes = fh_harvest_detail::detectHostRamBytes();
  const uint64_t workingBytes = fhApproxBytes + prefixApproxBytes;
  const bool fullRamResident =
      (hostRamBytes > 0ULL) && (workingBytes <= (hostRamBytes * 2ULL) / 5ULL);
  if (cfg.verbose) {
    printf("FH harvest RAM mode: %s (working~%.2f GB, hostRAM=%.2f GB, ensemble M=%d)\n",
           fullRamResident ? "resident" : "streaming",
           static_cast<double>(workingBytes) / (1024.0 * 1024.0 * 1024.0),
           static_cast<double>(hostRamBytes) / (1024.0 * 1024.0 * 1024.0), validatedEns.count);
    fflush(stdout);
  }

  res.quotaPlan = buildFhHarvestQuotaPlan(minLines, maxLines, cfg.numDecisions, cfg.offPolicyFrac);
  const int numBands = static_cast<int>(res.quotaPlan.bands.size());
  res.bandTierGot.assign(static_cast<size_t>(numBands), {});
  res.bandOffPolicyGot.assign(static_cast<size_t>(numBands), 0);

  res.dataset.decisions.reserve(static_cast<size_t>(cfg.numDecisions));
  res.dataset.moves.reserve(static_cast<size_t>(cfg.numDecisions) * 32U);

  const int poolThreads = std::max(1, cfg.threads);
  detail::PersistentWorkerPool pool(poolThreads);
  std::vector<RtBellmanLabelScratch> workerScratches(static_cast<size_t>(poolThreads));
  std::vector<size_t> capOrder;
  std::vector<fh_harvest_detail::FhLabeledCapture> labeledBatch;

  bool advisedAllResident = false;
  if (fullRamResident) {
    fhTb.adviseLineRangeWillNeed(minLines, maxLines);
    advisedAllResident = true;
  }

  // ---------------- Phase 0: Off-Policy 1-Step Frontier Exits from fhTb Keys ----------------
  // Draws uniform random in-TB boards across each 10-line band that have BOTH at least one in-TB
  // or terminal ply-1 move AND at least one legal `fitsKey` out-of-TB placement (true mixed IN/OUT
  // Tier 4 frontier exits), strictly excluding any root board in `excludeKeys`.
  // Fixed trial batch size (FH_OFF_POLICY_BATCH_TRIALS) + ascending trial acceptance guarantees
  // 1T == MT bit-identical outputs.
  {
    bool anyOffPolicyQuota = false;
    for (int b = 0; b < numBands; ++b) {
      if (res.quotaPlan.bands[static_cast<size_t>(b)].offPolicyQuota > 0) {
        anyOffPolicyQuota = true;
        break;
      }
    }
    if (anyOffPolicyQuota) {
      fhTb.adviseWillNeedKeys();
    }

    std::vector<fh_harvest_detail::FhPendingCapture> offAccepted;
    std::vector<fh_harvest_detail::FhPendingCapture> trialOut(FH_OFF_POLICY_BATCH_TRIALS);
    std::vector<uint8_t> trialValid(FH_OFF_POLICY_BATCH_TRIALS, 0U);
    uint32_t nextOffSourceGame = 0x80000000U;
    constexpr int OFF_POLICY_CHUNK = 32;

    for (int b = 0; b < numBands; ++b) {
      const auto &bs = res.quotaPlan.bands[static_cast<size_t>(b)];
      const int targetOff = bs.offPolicyQuota;
      if (targetOff <= 0) {
        continue;
      }
      const int bandSlices = bs.hiLine - bs.loLine + 1;
      const int64_t maxTrials =
          std::max<int64_t>(200000LL, static_cast<int64_t>(targetOff) * 250LL);
      int gotBandOff = 0;

      for (int64_t trialStart = 0; trialStart < maxTrials && gotBandOff < targetOff;) {
        const int batchTrials = static_cast<int>(std::min<int64_t>(
            static_cast<int64_t>(FH_OFF_POLICY_BATCH_TRIALS), maxTrials - trialStart));
        std::fill(trialValid.begin(), trialValid.begin() + batchTrials, 0U);
        std::atomic<int> nextTi{0};
        const int activeThreads = std::min(poolThreads, batchTrials);

        pool.run([&](int tid) {
          if (tid >= activeThreads) {
            return;
          }
          RtDecisionWorkspace &ws = *workerScratches[static_cast<size_t>(tid)].ws1;
          uint16_t afterRows[BOARD_ROWS];
          for (;;) {
            const int tiLo = nextTi.fetch_add(OFF_POLICY_CHUNK, std::memory_order_relaxed);
            if (tiLo >= batchTrials) {
              break;
            }
            const int tiHi = std::min(batchTrials, tiLo + OFF_POLICY_CHUNK);
            for (int ti = tiLo; ti < tiHi; ++ti) {
              const int64_t trialIdx = trialStart + static_cast<int64_t>(ti);
              const uint64_t tSeed =
                  detail::splitmix64Mix(cfg.seed
                                        ^ 0x4F4646504F4C4943ULL
                                        ^ (static_cast<uint64_t>(b) << 40U)
                                        ^ static_cast<uint64_t>(trialIdx) * 0x9E3779B97F4A7C15ULL);
              Rng trng(tSeed);
              const uint64_t bIdx = trng.nextU64() % fhTb.size();
              const int lineCount =
                  bs.loLine + static_cast<int>(trng.nextU64() % static_cast<uint64_t>(bandSlices));
              const int curP = trng.sampleOpeningPiece(rngMode);
              const int nextP = trng.sampleNextPiece(rngMode, curP);
              const int kb = static_cast<int>(trng.nextU64() % static_cast<uint64_t>(K));
              const int dasCh = dasBucketRepresentativeCharge(kb, K);

              const BoardKey rk = fhTb.keyAt(bIdx);
              const Board20 board = Board20::fromKey(rk);
              if (excludeKeys != nullptr && excludeKeys->containsRows(board.rows())) {
                continue;
              }
              ws.search(tables, board, curP, &dasCh, 1, /*forceZeroRt=*/false);
              const int nCells = ws.numCells();
              if (nCells < 2) {
                continue;
              }
              bool hasInTb = false;
              bool hasFitsOut = false;
              for (int i = 0; i < nCells; ++i) {
                const uint8_t lc = ws.computeAfterRows(board, curP, i, afterRows);
                const int nl = lineCount + static_cast<int>(lc);
                if (nl >= terminalLines) {
                  hasInTb = true;
                } else {
                  const int sr = (lc == 0)
                                     ? std::max(0, std::min(static_cast<int>(board.topNonEmptyRow),
                                                            static_cast<int>(ws.cell(i).y)))
                                     : 0;
                  BoardKey ak{};
                  if (encodeBoardKey(afterRows, ak, sr)) {
                    if (fhTb.contains(ak)) {
                      hasInTb = true;
                    } else {
                      hasFitsOut = true;
                    }
                  }
                }
                if (hasInTb && hasFitsOut) {
                  break;
                }
              }
              if (!hasInTb || !hasFitsOut) {
                continue;
              }
              fh_harvest_detail::FhPendingCapture pc{};
              pc.board = board;
              pc.curPiece = static_cast<int8_t>(curP);
              pc.nextPiece = static_cast<int8_t>(nextP);
              pc.dasCharge = static_cast<int8_t>(dasCh);
              pc.crisisTier = OUT_OF_TB_TIER_FRONTIER;
              pc.lines = static_cast<uint16_t>(lineCount);
              pc.isOffPolicy = true;
              trialOut[static_cast<size_t>(ti)] = pc;
              trialValid[static_cast<size_t>(ti)] = 1U;
            }
          }
        });

        for (int ti = 0; ti < batchTrials && gotBandOff < targetOff; ++ti) {
          ++res.offPolicyTrials;
          if (trialValid[static_cast<size_t>(ti)] != 0U) {
            auto pc = trialOut[static_cast<size_t>(ti)];
            pc.sourceGame = nextOffSourceGame++;
            offAccepted.push_back(pc);
            ++gotBandOff;
          }
        }
        trialStart += static_cast<int64_t>(batchTrials);
      }

      // Any unfilled off-policy quota (e.g., on degenerate closed test state sets) rolls cleanly
      // into this band's gameplay Tier 4 quota so total band volume stays intact.
      if (gotBandOff < targetOff) {
        res.quotaPlan.bands[static_cast<size_t>(b)].gameplayQuota[OUT_OF_TB_TIER_FRONTIER] +=
            (targetOff - gotBandOff);
        res.quotaPlan.bands[static_cast<size_t>(b)].offPolicyQuota = gotBandOff;
      }
    }

    if (anyOffPolicyQuota) {
      fhTb.adviseDontNeedKeys();
    }

    if (!offAccepted.empty()) {
      fh_harvest_detail::labelFhCapturesBatch(offAccepted, fhTb, validatedEns, tables, cfg,
                                              fullRamResident, poolThreads, pool, workerScratches,
                                              capOrder, labeledBatch);
      fh_harvest_detail::appendFhLabeledBatch(labeledBatch, offAccepted.size(), res.quotaPlan, res);
      if (cfg.verbose) {
        const double el =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr,
                "[out-of-tb-teacher-fh] off-policy phase: %zu decisions (%lld trials) in %.1fs\n",
                res.offPolicyCaptured, static_cast<long long>(res.offPolicyTrials), el);
        fflush(stderr);
      }
    }
  }

  // ---------------- Phase A / B / C: 2D-Stratified Lockstep Gameplay Harvest ----------------
  struct FhGameSlot {
    Board20 board = Board20::empty();
    Rng rng{0ULL};
    int curPiece = 0;
    int nextPiece = 0;
    int dasCharge = DAS_MAX_CHARGE;
    int lines = 0;
    int step = 0;
    int capturedInGame = 0;
    int lastCapStep = 0;
    int exploreStartLine = 0;
    uint32_t gameId = 0U;
    std::array<uint8_t, FH_MAX_HARVEST_BANDS> capturedInBand{};
    bool isExploreGame = false;
    bool wantPrefix = false;
    bool usedPrefix = false;
    bool alive = false;
  };

  struct alignas(128) PrefixScratchBufs {
    std::vector<std::array<uint16_t, BOARD_ROWS>> cellRows;
    std::vector<int> bestBucket;
    std::vector<uint8_t> cellGuided;
  };
  std::vector<PrefixScratchBufs> prefixBufs(hasPrefix ? static_cast<size_t>(poolThreads) : 0U);
  for (auto &pb : prefixBufs) {
    pb.cellRows.resize(RtDecisionWorkspace::MAX_CELLS);
    pb.bestBucket.resize(RtDecisionWorkspace::MAX_CELLS, 0);
    pb.cellGuided.resize(RtDecisionWorkspace::MAX_CELLS, 0);
  }

  std::vector<FhGameSlot> games;
  std::vector<std::vector<fh_harvest_detail::FhPendingCapture>> batchPending;
  std::vector<fh_harvest_detail::FhPendingCapture> acceptedBatch;

  const int exploreBuckets =
      std::clamp(static_cast<int>(std::llround(cfg.exploreFrac * 100.0)), 0, 100);
  const int maxExploreStart = std::max(minLines, maxLines - 4);
  const int exploreStartSpan = maxExploreStart - minLines + 1;
  constexpr int BAND_WIDTH = 2;
  int64_t nextLogGames = 1024;
  double lastLogSec = -10.0;

  // Per-band gameplay counts (excludes Phase 0 off-policy captures).
  std::vector<std::array<int, OUT_OF_TB_MAX_TIER + 1>> bandGpGot(static_cast<size_t>(numBands));

  for (int64_t batchStart = 0; batchStart < static_cast<int64_t>(cfg.maxGames)
                               && static_cast<int>(res.dataset.decisions.size()) < cfg.numDecisions
                               && !res.hitMoveCap;) {
    const int remNeeded = cfg.numDecisions - static_cast<int>(res.dataset.decisions.size());
    // Keep full batch width on streaming hosts to amortize sequential slice sweeps; keep >= 256
    // on resident hosts so all worker cores stay balanced across lockstep band barriers.
    const int desiredBatch = fullRamResident
                                 ? std::clamp(remNeeded * 4, 256, FH_HARVEST_BATCH_GAMES)
                                 : FH_HARVEST_BATCH_GAMES;
    const int batchCount = static_cast<int>(std::min<int64_t>(
        static_cast<int64_t>(desiredBatch), static_cast<int64_t>(cfg.maxGames) - batchStart));
    const int chunkSize = std::clamp(batchCount / (poolThreads * 8), 1, 16);

    // Snapshot remaining (band x tier) gameplay need and highest line that still needs captures.
    std::vector<std::array<bool, OUT_OF_TB_MAX_TIER + 1>> needBandTier(
        static_cast<size_t>(numBands));
    int highestNeededBand = -1;
    for (int b = 0; b < numBands; ++b) {
      bool anyInBand = false;
      for (int t = 1; t <= static_cast<int>(OUT_OF_TB_MAX_TIER); ++t) {
        const bool need = (bandGpGot[static_cast<size_t>(b)][t]
                           < res.quotaPlan.bands[static_cast<size_t>(b)].gameplayQuota[t]);
        needBandTier[static_cast<size_t>(b)][t] = need;
        anyInBand = anyInBand || need;
      }
      if (anyInBand) {
        highestNeededBand = b;
      }
    }
    if (highestNeededBand < 0) {
      break;
    }
    const int highestNeededLine =
        res.quotaPlan.bands[static_cast<size_t>(highestNeededBand)].hiLine;

    games.resize(static_cast<size_t>(batchCount));
    batchPending.resize(static_cast<size_t>(batchCount));
    for (int bi = 0; bi < batchCount; ++bi) {
      const int64_t g = batchStart + static_cast<int64_t>(bi);
      FhGameSlot &gs = games[static_cast<size_t>(bi)];
      gs.board = Board20::empty();
      gs.rng = Rng(cfg.seed + static_cast<uint64_t>(g) * 1009ULL);
      gs.curPiece = gs.rng.sampleOpeningPiece(rngMode);
      gs.nextPiece = gs.rng.sampleNextPiece(rngMode, gs.curPiece);
      gs.dasCharge = DAS_MAX_CHARGE;
      gs.lines = minLines;
      gs.step = 0;
      gs.capturedInGame = 0;
      gs.lastCapStep = -cfg.minPieceSpacing;
      gs.capturedInBand.fill(0U);
      gs.gameId = static_cast<uint32_t>(g);
      gs.isExploreGame =
          (static_cast<int>((static_cast<uint64_t>(g) * 37ULL) % 100ULL) < exploreBuckets);
      gs.exploreStartLine =
          gs.isExploreGame
              ? (minLines
                 + static_cast<int>(gs.rng.nextU64() % static_cast<uint64_t>(exploreStartSpan)))
              : (maxLines + 1);
      gs.wantPrefix =
          hasPrefix
          && !detail::shouldSkipPrefixWarmup(static_cast<int>(g), cfg.prefix.emptyStartFrac);
      gs.usedPrefix = false;
      gs.alive = true;
      batchPending[static_cast<size_t>(bi)].clear();
    }

    // Phase A0: Optional stationary prefix warm-up before touching FH slices.
    if (hasPrefix) {
      std::atomic<int> nextWarm{0};
      pool.run([&](int tid) {
        RtDecisionWorkspace *ws = workerScratches[static_cast<size_t>(tid)].ws1.get();
        PrefixScratchBufs &pb = prefixBufs[static_cast<size_t>(tid)];
        detail::RtPrefixWarmupScratch scratch{ws, &pb.cellRows, &pb.bestBucket, &pb.cellGuided};
        for (;;) {
          const int chunkStart = nextWarm.fetch_add(chunkSize, std::memory_order_relaxed);
          if (chunkStart >= batchCount) {
            break;
          }
          const int chunkEnd = std::min(batchCount, chunkStart + chunkSize);
          for (int bi = chunkStart; bi < chunkEnd; ++bi) {
            FhGameSlot &gs = games[static_cast<size_t>(bi)];
            if (!gs.alive || !gs.wantPrefix) {
              continue;
            }
            int bucket = K - 1;
            int overshoot = 0;
            const bool survived = detail::runStationaryPrefixWarmupRt20(
                gs.board, gs.curPiece, gs.nextPiece, bucket, gs.rng, *prefixTb, prefixNn, tables,
                prefixDisc, transProb, cfg.prefix, scratch, overshoot);
            if (!survived) {
              gs.alive = false;
              continue;
            }
            gs.dasCharge = dasBucketRepresentativeCharge(bucket, K);
            gs.lines = minLines + overshoot;
            gs.usedPrefix = true;
            if (gs.lines > highestNeededLine
                || gs.lines >= terminalLines
                || !fhTb.hasLineCount(gs.lines)) {
              gs.alive = false;
            }
          }
        }
      });
    }

    // Phase A1: Lockstep BAND_WIDTH = 2 FH game simulation. Uses `playNn` (primary ensemble seed)
    // for fast rollout navigation while Phase C labels every accepted capture using the full
    // ensemble pointwise minimum.
    int prefetchedHi = minLines - 1;
    if (fullRamResident) {
      if (!advisedAllResident) {
        fhTb.adviseLineRangeWillNeed(minLines, maxLines);
        advisedAllResident = true;
      }
    } else {
      const int initHi = std::min(maxLines, minLines + BAND_WIDTH + 7);
      fhTb.adviseLineRangeWillNeed(minLines, initHi);
      prefetchedHi = initHi;
    }
    int prevEvictStart = minLines;
    for (int bandStart = minLines; bandStart <= highestNeededLine; bandStart += BAND_WIDTH) {
      const int bandEnd = std::min(highestNeededLine + 1, bandStart + BAND_WIDTH);
      if (!fullRamResident) {
        const int wantHi = std::min(maxLines, bandEnd + BAND_WIDTH + 7);
        if (wantHi > prefetchedHi) {
          fhTb.adviseLineRangeWillNeed(prefetchedHi + 1, wantHi);
          prefetchedHi = wantHi;
        }
      }

      std::atomic<int> nextBi{0};
      std::atomic<bool> anyAliveAfterBand{false};
      pool.run([&](int tid) {
        RtDecisionWorkspace &ws = *workerScratches[static_cast<size_t>(tid)].ws1;
        RtDecisionWorkspace &wsCheck = *workerScratches[static_cast<size_t>(tid)].ws2;
        TbNnPrecomputeOptions playOpts{};
        playOpts.outMargin = cfg.outMargin;
        playOpts.outCfg = NnSearchConfig20::ply2();
        playOpts.rngMode = rngMode;
        playOpts.stationaryLevel = false;
        bool localAnyAlive = false;

        for (;;) {
          const int chunkStart = nextBi.fetch_add(chunkSize, std::memory_order_relaxed);
          if (chunkStart >= batchCount) {
            break;
          }
          const int chunkEnd = std::min(batchCount, chunkStart + chunkSize);
          for (int bi = chunkStart; bi < chunkEnd; ++bi) {
            FhGameSlot &gs = games[static_cast<size_t>(bi)];
            if (!gs.alive) {
              continue;
            }
            if (gs.lines >= bandEnd) {
              localAnyAlive = true;
              continue;
            }
            auto &localPending = batchPending[static_cast<size_t>(bi)];
            GameState state =
                board20ToGameState(gs.board, fhLevelAtLines18Start(gs.lines), gs.lines, bc, AGGRO);

            while (gs.alive && gs.lines < bandEnd && gs.step < 2000) {
              if (gs.lines < minLines
                  || gs.lines > highestNeededLine
                  || gs.lines >= terminalLines
                  || !fhTb.hasLineCount(gs.lines)) {
                gs.alive = false;
                break;
              }
              playOpts.dasCharge = gs.dasCharge;
              playOpts.reactionTime = (gs.step == 0 && !gs.usedPrefix) ? 0 : rtFrames;
              const auto ch = chooseTbNnFhRtMove(state, gs.curPiece, gs.nextPiece, &fhTb, &playNn,
                                                 /*statEmptyVal=*/0.0, tables, ws, playOpts, bc);
              if (!ch.hasMove) {
                gs.alive = false;
                break;
              }
              const int nCells = ws.numCells();
              const int decBand = res.quotaPlan.bandFor(gs.lines);
              const bool capSlotAvail =
                  (gs.step >= 1 || gs.usedPrefix)
                  && nCells >= 2
                  && static_cast<int>(gs.capturedInBand[static_cast<size_t>(decBand)])
                         < cfg.maxPerBand
                  && (!cfg.hasExplicitMaxPerGame || gs.capturedInGame < cfg.maxPerGame)
                  && (gs.step - gs.lastCapStep) >= cfg.minPieceSpacing;

              if (capSlotAvail
                  && (excludeKeys == nullptr || !excludeKeys->containsRows(gs.board.rows()))) {
                const auto &needB = needBandTier[static_cast<size_t>(decBand)];
                uint8_t tier = 0U;
                if (!ch.anyPly1InTb) {
                  if (!ch.usedAllOutFallback) {
                    if (needB[1]) {
                      tier = 1U;
                    }
                  } else if (needB[2] || needB[3]) {
                    const bool ply3Tb = hasPly3TbReentryFhRt20(
                        gs.board, gs.curPiece, gs.nextPiece, gs.dasCharge, gs.lines, fhTb,
                        validatedEns, tables, rngMode, cfg.ply3BeamK1, cfg.ply3BeamK2, wsCheck);
                    tier = ply3Tb ? 2U : 3U;
                    if (!needB[tier]) {
                      tier = 0U;
                    }
                  }
                } else if (ch.anyPly1Out && needB[OUT_OF_TB_TIER_FRONTIER]) {
                  // Tier 4 direct frontier exit: prioritize chosen move exiting TB, root outside
                  // TB, or a clean/competitive fitsKey out-of-TB placement alongside an in-TB move.
                  BoardKey rk{};
                  bool highSignalFrontier =
                      !ch.chosenInTb || !encodeBoardKey(gs.board.rows(), rk) || !fhTb.contains(rk);
                  if (!highSignalFrontier) {
                    const auto &cells = ws.getOrCreateAuxScratch<detail::RtEvalScratch>().cells;
                    for (int i = 0; i < nCells; ++i) {
                      const auto &u = cells[i];
                      if (!u.fitsKey) {
                        continue;
                      }
                      const int nl = gs.lines + static_cast<int>(u.lc);
                      if (nl >= terminalLines) {
                        continue;
                      }
                      const int kb = dasChargeToBucket(static_cast<int>(u.bestOverallDas), K);
                      const double qOut = ws.q(i)[rtValueIndex(gs.nextPiece, kb, K)];
                      if (qOut < ch.chosenScore - FH_FRONTIER_COMPETITIVE_GAP_PTS
                          && fh_harvest_detail::countBoardHoles20(u.afterRows) > 1) {
                        continue;
                      }
                      if (!fhTb.contains(u.afterKey)) {
                        highSignalFrontier = true;
                        break;
                      }
                    }
                  }
                  if (highSignalFrontier) {
                    tier = OUT_OF_TB_TIER_FRONTIER;
                  }
                }

                if (tier != 0U) {
                  fh_harvest_detail::FhPendingCapture pc{};
                  pc.board = gs.board;
                  pc.curPiece = static_cast<int8_t>(gs.curPiece);
                  pc.nextPiece = static_cast<int8_t>(gs.nextPiece);
                  pc.dasCharge = static_cast<int8_t>(gs.dasCharge);
                  pc.crisisTier = tier;
                  pc.lines = static_cast<uint16_t>(gs.lines);
                  pc.sourceGame = gs.gameId;
                  pc.isOffPolicy = false;
                  localPending.push_back(pc);
                  ++gs.capturedInBand[static_cast<size_t>(decBand)];
                  ++gs.capturedInGame;
                  gs.lastCapStep = gs.step;
                  if (cfg.hasExplicitMaxPerGame && gs.capturedInGame >= cfg.maxPerGame) {
                    gs.alive = false;
                    break;
                  }
                  // Keep game alive through remaining bands; only stop early if already in the
                  // final needed band and its per-band cap is exhausted.
                  if (decBand >= highestNeededBand
                      && static_cast<int>(gs.capturedInBand[static_cast<size_t>(decBand)])
                             >= cfg.maxPerBand) {
                    gs.alive = false;
                    break;
                  }
                }
              }

              // Staggered top-4 near-policy perturbation on explore games past exploreStartLine.
              if (gs.isExploreGame
                  && gs.lines >= gs.exploreStartLine
                  && cfg.exploreEps > 0.0
                  && gs.rng.nextUniform01() < cfg.exploreEps) {
                const auto &cells = ws.getOrCreateAuxScratch<detail::RtEvalScratch>().cells;
                struct TopCand {
                  double q;
                  int idx;
                };
                TopCand top[DAS_MAX_LOCK_MOVES];
                for (int i = 0; i < nCells; ++i) {
                  const int kb = dasChargeToBucket(static_cast<int>(cells[i].bestOverallDas), K);
                  top[i] = {ws.q(i)[rtValueIndex(gs.nextPiece, kb, K)], i};
                }
                const int keep = std::min(nCells, FH_EXPLORE_TOPK);
                auto cmpTop = [](const TopCand &a, const TopCand &b) noexcept {
                  return (a.q != b.q) ? (a.q > b.q) : (a.idx < b.idx);
                };
                if (keep < nCells) {
                  std::partial_sort(top, top + keep, top + nCells, cmpTop);
                } else {
                  std::sort(top, top + nCells, cmpTop);
                }
                const int ridx =
                    top[static_cast<size_t>(gs.rng.nextU64() % static_cast<uint64_t>(keep))].idx;
                const auto &rc = cells[ridx];
                gs.lines += static_cast<int>(rc.lc);
                gs.board = Board20::fromRows(rc.afterRows);
                gs.dasCharge = static_cast<int>(rc.bestOverallDas);
                state = board20ToGameState(gs.board, fhLevelAtLines18Start(gs.lines), gs.lines, bc,
                                           AGGRO);
              } else {
                gs.lines += ch.linesCleared;
                gs.board = ch.afterBoard;
                gs.dasCharge = ch.dasChargeAfter;
                state = ch.afterState;
              }
              gs.curPiece = gs.nextPiece;
              gs.nextPiece = gs.rng.sampleNextPiece(rngMode, gs.curPiece);
              ++gs.step;
              if (gs.lines > highestNeededLine
                  || gs.lines >= terminalLines
                  || !fhTb.hasLineCount(gs.lines)) {
                gs.alive = false;
                break;
              }
            }
            if (gs.step >= 2000) {
              gs.alive = false;
            }
            if (gs.alive && gs.lines >= bandEnd) {
              localAnyAlive = true;
            }
          }
        }
        if (localAnyAlive) {
          anyAliveAfterBand.store(true, std::memory_order_relaxed);
        }
      });

      if (!fullRamResident) {
        fhTb.adviseSlicesDontNeedBefore(prevEvictStart, bandEnd);
        prevEvictStart = bandEnd;
      }
      if (!anyAliveAfterBand.load(std::memory_order_relaxed)) {
        break;
      }
    }
    if (!fullRamResident) {
      fhTb.adviseSlicesDontNeedBefore(prevEvictStart, maxLines + 1);
    }

    // Phase B: Single-threaded exact game-order 2D (band x tier) quota acceptance.
    acceptedBatch.clear();
    auto plannedBandGot = bandGpGot;
    int plannedTotal = static_cast<int>(res.dataset.decisions.size());
    for (int bi = 0; bi < batchCount && plannedTotal < cfg.numDecisions; ++bi) {
      ++res.gamesRun;
      for (const auto &pc : batchPending[static_cast<size_t>(bi)]) {
        const int b = res.quotaPlan.bandFor(static_cast<int>(pc.lines));
        if (plannedBandGot[static_cast<size_t>(b)][pc.crisisTier]
            >= res.quotaPlan.bands[static_cast<size_t>(b)].gameplayQuota[pc.crisisTier]) {
          continue;
        }
        acceptedBatch.push_back(pc);
        ++plannedBandGot[static_cast<size_t>(b)][pc.crisisTier];
        ++plannedTotal;
        if (plannedTotal >= cfg.numDecisions) {
          break;
        }
      }
    }

    // Phase C: Parallel ensemble Bellman labeling.
    if (!acceptedBatch.empty()) {
      const size_t beforeDec = res.dataset.decisions.size();
      fh_harvest_detail::labelFhCapturesBatch(acceptedBatch, fhTb, validatedEns, tables, cfg,
                                              fullRamResident, poolThreads, pool, workerScratches,
                                              capOrder, labeledBatch);
      fh_harvest_detail::appendFhLabeledBatch(labeledBatch, acceptedBatch.size(), res.quotaPlan,
                                              res);
      for (size_t di = beforeDec; di < res.dataset.decisions.size(); ++di) {
        const auto &rec = res.dataset.decisions[di];
        const int b = res.quotaPlan.bandFor(static_cast<int>(rec.lines));
        ++bandGpGot[static_cast<size_t>(b)][rec.crisisTier];
      }
    }

    batchStart += static_cast<int64_t>(batchCount);

    if (cfg.verbose) {
      const double el =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      const bool doneLoop = (batchStart >= static_cast<int64_t>(cfg.maxGames)
                             || static_cast<int>(res.dataset.decisions.size()) >= cfg.numDecisions
                             || res.hitMoveCap);
      if (doneLoop || res.gamesRun >= nextLogGames || (el - lastLogSec) >= 5.0) {
        fprintf(stderr,
                "[out-of-tb-teacher-fh] games=%lld dec=%zu/%d (T1=%d T2=%d T3=%d T4=%d [off=%zu]) "
                "moves=%zu (%.1fs)\n",
                static_cast<long long>(res.gamesRun), res.dataset.decisions.size(),
                cfg.numDecisions, res.tierGot[1], res.tierGot[2], res.tierGot[3], res.tierGot[4],
                res.offPolicyCaptured, res.dataset.moves.size(), el);
        fflush(stderr);
        lastLogSec = el;
        while (nextLogGames <= res.gamesRun) {
          nextLogGames += 1024;
        }
      }
    }
  }

  if (res.dataset.decisions.empty()) {
    res.error = "Harvested 0 FH NB RT out-of-TB teacher decisions";
    return res;
  }

  setOutOfTbTeacherHeaderFh(res.dataset, fhTb.header(), cfg.seed);
  res.ok = true;
  return res;
}

} // namespace das

#endif // DAS_TABLEBASE_FH_TEACHER_HARVEST_20ROW_HPP
