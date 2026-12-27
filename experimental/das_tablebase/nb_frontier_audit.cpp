// nb_frontier_audit.cpp — Stratified Frontier Alignment Audit for stationary Next-Box
// (SRTBV003 + SRNNV001).
//
// Evaluates:
//   1. Truly unbootstrapped V(0) from EMPTY (default 400g Hybrid W2 + 100g NN-only 2-ply, 200L).
//   2. Stratified alignment across 4 deduplicated, disjoint strata:
//        - A_intb:   clean in-TB boards (Fidelity NN-TB + Anchor Depression Or-TB)
//        - B_tb2:    1-step-out boards with ply-2 TB re-entry
//        - B_dm:     ply-2 double-miss leaves + 1-out double-miss exits (actual solver boundary)
//        - C_crisis: held-out Dig Suite crisis boards
//      under BOTH Hybrid (W2, TB-bootstrapped tail) and TB-independent Own-Policy (2-ply NN-only,
//      NN-bootstrapped tail; defaults to B_dm gate stratum only unless --nnonly-all-strata=1)
//      oracles using exact 7-piece stratified opening-piece sampling.
//   3. Canonical right-well OOD high-stack monotonicity probes (matching printOodProbes).
//   4. Machine-readable gate summary (RECOMMENDED_SOLVER_MARGIN, RECOMMENDED_CLEAN_MARGIN,
//      AUDIT_PASS) with optional --fail-on-gate=1 (exit code 2 when AUDIT_PASS=0) and
//      --eval-gamma / --walker-nn for cross-gamma unbootstrapped auditing.
//
// Build (repo root):
//   clang++ -O3 -march=native -std=c++17 -pthread -Wall -Wextra -Werror -I. -Isrc \
//     experimental/das_tablebase/nb_frontier_audit.cpp -o build/nb_frontier_audit

#include "cli_utils_20row.hpp"
#include "dig_benchmark_dataset_20row.hpp"
#include "nb_ppi_common.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace {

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

struct AuditBoard {
  uint16_t rows[das::BOARD_ROWS] = {};
  das::BoardKey key{};
  bool inTb = false;
};

struct StratumSummary {
  int n = 0;
  double meanTb = 0.0;
  double meanNn = 0.0;
  double meanOracle = 0.0;
  double fidelity = 0.0;
  double anchorDepr = 0.0; // Oracle - TB (positive = TB depressed)
  double bias = 0.0;       // NN - Oracle
  double mae = 0.0;
  double p95pos = 0.0;
  int cleanN = 0;
  double cleanBias = 0.0;
  double cleanMae = 0.0;
  double cleanP95pos = 0.0;
  double survPct = 0.0;
  double tbTermPct = 0.0;
};

struct Config {
  std::string tbPath;
  std::string nnPath;
  std::string walkerNnPath;
  std::string digSuitePath;
  double margin = 0.15;
  double evalGamma = -1.0; // <=0 means use tb.gamma()
  double maxBdmBias = 0.60;
  int cleanMaxH = 12;
  int perStratum = 200;
  int playsHybrid = 28;
  int playsNnOnly = 28;
  int emptyGamesHybrid = 400;
  int emptyGamesNnOnly = 100;
  int targetLines = 100;
  int maxPieces = 550;
  bool hasTargetLinesFlag = false;
  bool hasMaxPiecesFlag = false;
  bool skipNnOnly = false;
  bool nnOnlyAllStrata = false;
  bool failOnGate = false;
  bool hasNnOnlyFlags = false;
  uint64_t seed = 95000000ULL;
  int threads = 10;
};

void printUsage(FILE *f, const char *prog) {
  fprintf(
      f,
      "Usage: %s --tb=TB --nn=NN [--dig-suite=DIG] [options]\n"
      "  --tb=PATH                SRTBV003 tablebase\n"
      "  --nn=PATH                SRNNV001 candidate boundary NNUE\n"
      "  --walker-nn=PATH         Optional walker NNUE for Hybrid W2 when --eval-gamma differs "
      "from --tb (default: --nn)\n"
      "  --eval-gamma=F           Optional target gamma in (0,1] (default: tb.gamma(); cross-gamma "
      "runs Hybrid unbootstrapped with deeper 160L/700p default horizon)\n"
      "  --clean-max-h=N          Max stack height for clean B_dm margin split (0..20, default "
      "12)\n"
      "  --dig-suite=PATH         Optional SRDIG002 held-out Dig Suite (for Stratum C)\n"
      "  --margin=F               Hybrid walker margin (default 0.15)\n"
      "  --max-bdm-bias=F         Max |bias| on B_dm for AUDIT_PASS (default 0.60)\n"
      "  --per-stratum=N          Boards per stratum (default 200)\n"
      "  --plays-hybrid=N         Hybrid W2 plays/board, rounded up to 7-piece multiple (default "
      "28 = 4x7)\n"
      "  --plays-nnonly=N         2-ply NN-only plays/board, rounded up to 7-piece multiple "
      "(default 28 = 4x7)\n"
      "  --empty-hybrid=N         Unbootstrapped EMPTY games for Hybrid (>=1, default 400)\n"
      "  --empty-nnonly=N         Unbootstrapped EMPTY games for NN-only (default 100)\n"
      "  --target-lines=N         Lines per stratum episode before tail bootstrap (default 100)\n"
      "  --max-pieces=N           Piece cap per stratum episode (default 550)\n"
      "  --skip-nnonly=0|1        Skip 2-ply NN-only oracle (default 0)\n"
      "  --nnonly-all-strata=0|1  Also run NN-only on B_tb2 and C_crisis (default 0: B_dm gate "
      "stratum only)\n"
      "  --fail-on-gate=0|1       Exit with code 2 if AUDIT_PASS=0 (default 0)\n"
      "  --seed=U64               Audit seed (default 95000000)\n"
      "  --threads=N              Worker threads (default 10)\n",
      prog);
}

inline int playsPerPiece(int totalPlays) noexcept {
  return std::max(1, (totalPlays + das::NUM_PIECES - 1) / das::NUM_PIECES);
}

StratumSummary auditStratum(const std::vector<AuditBoard> &boards,
                            const das::nb_ppi::BloomNbTablebase *playTb,
                            const das::TinyDasNet &evalNn, const das::TinyDasNet &playNn,
                            double margin, const das::nb_ppi::BloomNbTablebase &refTb,
                            double evalGamma, bool allowHybBoot, int cleanMaxH, int plays,
                            int targetLines, int maxPieces, uint64_t baseSeed,
                            das::detail::PersistentWorkerPool &pool) {
  const size_t nb = boards.size();
  StratumSummary s{};
  if (nb == 0 || plays <= 0)
    return s;

  // Exact 7-piece stratified opening-piece sampling weighted by expectedStationaryRow, matching
  // evalNnExpected with zero opening-piece sampling variance.
  const int perPiece = playsPerPiece(plays);

  std::vector<double> nnReads(nb, 0.0), tbReads(nb, 0.0), oracles(nb, 0.0);
  std::atomic<uint64_t> tbBoots{0}, survCnt{0}, totEps{0};
  std::atomic<size_t> nextB{0};

  // Own-policy oracle (playTb == nullptr) is strictly TB-independent (bootTb = nullptr, bootNn =
  // &evalNn at evalGamma). Hybrid oracle only bootstraps when allowHybBoot == true (same gamma).
  const das::nb_ppi::BloomNbTablebase *bootTb =
      (playTb != nullptr && allowHybBoot) ? &refTb : nullptr;
  const das::TinyDasNet *bootNn =
      (playTb == nullptr) ? &evalNn : (allowHybBoot ? &playNn : nullptr);

  pool.run([&](int) {
    das::nb_ppi::W2EvalScratch sc;
    while (true) {
      const size_t i = nextB.fetch_add(1, std::memory_order_relaxed);
      if (i >= nb)
        break;
      const AuditBoard &ab = boards[i];
      nnReads[i] = das::nb_ppi::evalNnExpected(evalNn, ab.rows, refTb.gravity(), refTb.rngMode());
      if (ab.inTb) {
        double e = 0.0;
        if (refTb.lookupExpected(ab.key, e))
          tbReads[i] = e;
      }
      double pieceMeans[das::NUM_PIECES] = {};
      uint64_t localBoot = 0, localSurv = 0;
      for (int c0 = 0; c0 < das::NUM_PIECES; ++c0) {
        double sumP = 0.0;
        for (int e = 0; e < perPiece; ++e) {
          const uint64_t epSeed = baseSeed
                                  + static_cast<uint64_t>(i) * 1009ULL
                                  + static_cast<uint64_t>(c0) * 65537ULL
                                  + static_cast<uint64_t>(e) * 9176ULL;
          das::Rng r0(epSeed ^ 0xA5A5A5A5ULL);
          const int n0 = r0.sampleNextPiece(refTb.rngMode(), c0);
          const auto st = das::nb_ppi::runNbPlayoutEpisode(
              ab.rows, c0, n0, epSeed, targetLines, maxPieces, evalGamma, refTb.discountMode(),
              refTb.gravity(), refTb.rngMode(), refTb.inputSpeed(), playTb, &playNn, margin, bootTb,
              bootNn, sc, /*scoreUngroundedPly1Nn=*/false);
          sumP += st.discountedReturn;
          if (st.tbBootstrapped)
            ++localBoot;
          if (st.survived)
            ++localSurv;
        }
        pieceMeans[c0] = sumP / static_cast<double>(perPiece);
      }
      oracles[i] = das::nb_ppi::expectedStationaryRow(pieceMeans, refTb.rngMode());
      tbBoots.fetch_add(localBoot, std::memory_order_relaxed);
      survCnt.fetch_add(localSurv, std::memory_order_relaxed);
      totEps.fetch_add(static_cast<uint64_t>(das::NUM_PIECES * perPiece),
                       std::memory_order_relaxed);
    }
  });

  s.n = static_cast<int>(nb);
  std::vector<double> errs;
  std::vector<double> cleanErrs;
  errs.reserve(nb);
  for (size_t i = 0; i < nb; ++i) {
    s.meanTb += tbReads[i];
    s.meanNn += nnReads[i];
    s.meanOracle += oracles[i];
    const double err = nnReads[i] - oracles[i];
    errs.push_back(err);
    s.mae += std::abs(err);
    if (das::isCleanLowBoard20(boards[i].rows, cleanMaxH)) {
      cleanErrs.push_back(err);
      s.cleanBias += err;
      s.cleanMae += std::abs(err);
    }
  }
  s.meanTb /= static_cast<double>(nb);
  s.meanNn /= static_cast<double>(nb);
  s.meanOracle /= static_cast<double>(nb);
  s.fidelity = s.meanNn - s.meanTb;
  s.anchorDepr = s.meanOracle - s.meanTb;
  s.bias = s.meanNn - s.meanOracle;
  s.mae /= static_cast<double>(nb);
  std::sort(errs.begin(), errs.end());
  s.p95pos = errs[std::min(nb - 1, static_cast<size_t>(0.95 * static_cast<double>(nb)))];
  s.cleanN = static_cast<int>(cleanErrs.size());
  if (!cleanErrs.empty()) {
    s.cleanBias /= static_cast<double>(cleanErrs.size());
    s.cleanMae /= static_cast<double>(cleanErrs.size());
    std::sort(cleanErrs.begin(), cleanErrs.end());
    s.cleanP95pos = cleanErrs[std::min(
        cleanErrs.size() - 1, static_cast<size_t>(0.95 * static_cast<double>(cleanErrs.size())))];
  }
  s.survPct = 100.0 * static_cast<double>(survCnt.load()) / static_cast<double>(totEps.load());
  s.tbTermPct = 100.0 * static_cast<double>(tbBoots.load()) / static_cast<double>(totEps.load());
  return s;
}

void printSummary(const char *label, const StratumSummary &s, bool showTb) {
  if (showTb) {
    printf("  %-18s (n=%3d): TB=%.4f NN=%.4f Or=%.4f | Fid=%+.4f Depr(Or-TB)=%+.4f | Bias=%+.4f "
           "MAE=%.4f p95=%+.4f | surv=%.1f%% tbBoot=%.1f%%\n",
           label, s.n, s.meanTb, s.meanNn, s.meanOracle, s.fidelity, s.anchorDepr, s.bias, s.mae,
           s.p95pos, s.survPct, s.tbTermPct);
  } else {
    printf("  %-18s (n=%3d):          NN=%.4f Or=%.4f |                             | Bias=%+.4f "
           "MAE=%.4f p95=%+.4f | surv=%.1f%% tbBoot=%.1f%%\n",
           label, s.n, s.meanNn, s.meanOracle, s.bias, s.mae, s.p95pos, s.survPct, s.tbTermPct);
  }
  fflush(stdout);
}

// Truly unbootstrapped (bootTb = nullptr, bootNn = nullptr) 200-line episodes from EMPTY.
double runEmptyUnbootstrapped(int games, const das::nb_ppi::BloomNbTablebase *playTb,
                              const das::TinyDasNet &playNn, double margin,
                              const das::nb_ppi::BloomNbTablebase &refTb, double evalGamma,
                              uint64_t baseSeed, das::detail::PersistentWorkerPool &pool,
                              double &outSe, int &outSurv) {
  if (games <= 0) {
    outSe = 0.0;
    outSurv = 0;
    return 0.0;
  }
  std::vector<double> rets(static_cast<size_t>(games), 0.0);
  std::atomic<int> nextG{0}, surv{0};
  const uint16_t emptyRows[das::BOARD_ROWS] = {};
  pool.run([&](int) {
    das::nb_ppi::W2EvalScratch sc;
    while (true) {
      const int g = nextG.fetch_add(1, std::memory_order_relaxed);
      if (g >= games)
        break;
      const uint64_t epSeed = baseSeed + static_cast<uint64_t>(g) * 1009ULL;
      das::Rng r0(epSeed ^ 0xA5A5A5A5ULL);
      const int c0 = r0.sampleOpeningPiece(refTb.rngMode());
      const int n0 = r0.sampleNextPiece(refTb.rngMode(), c0);
      const auto st = das::nb_ppi::runNbPlayoutEpisode(
          emptyRows, c0, n0, epSeed, /*targetLines=*/200, /*maxPieces=*/800, evalGamma,
          refTb.discountMode(), refTb.gravity(), refTb.rngMode(), refTb.inputSpeed(), playTb,
          &playNn, margin, /*bootTb=*/nullptr, /*bootNn=*/nullptr, sc,
          /*scoreUngroundedPly1Nn=*/false);
      rets[static_cast<size_t>(g)] = st.discountedReturn;
      if (st.survived && !st.pieceCapped)
        surv.fetch_add(1, std::memory_order_relaxed);
    }
  });
  double mean = 0.0;
  for (double r : rets)
    mean += r;
  mean /= static_cast<double>(games);
  double var = 0.0;
  for (double r : rets)
    var += (r - mean) * (r - mean);
  outSe = (games > 1)
              ? std::sqrt((var / static_cast<double>(games - 1)) / static_cast<double>(games))
              : 0.0;
  outSurv = surv.load();
  return mean;
}

double ceilTo005(double x) noexcept { return std::ceil(x * 20.0 - 1e-9) / 20.0; }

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
    } else if (tryPrefix(arg, "--walker-nn=", val)) {
      if (!markUniqueFlag(seen, "--walker-nn")
          || !parseNonEmptyPath(val, "--walker-nn", cfg.walkerNnPath))
        return 1;
    } else if (tryPrefix(arg, "--eval-gamma=", val)) {
      if (!markUniqueFlag(seen, "--eval-gamma")
          || !parseFlagDouble(val, "--eval-gamma", 0.0, 1.0, /*strictMin=*/true, cfg.evalGamma))
        return 1;
    } else if (tryPrefix(arg, "--dig-suite=", val)) {
      if (!markUniqueFlag(seen, "--dig-suite")
          || !parseNonEmptyPath(val, "--dig-suite", cfg.digSuitePath))
        return 1;
    } else if (tryPrefix(arg, "--margin=", val)) {
      if (!markUniqueFlag(seen, "--margin")
          || !parseFlagDouble(val, "--margin", 0.0, 100.0, false, cfg.margin))
        return 1;
    } else if (tryPrefix(arg, "--max-bdm-bias=", val)) {
      if (!markUniqueFlag(seen, "--max-bdm-bias")
          || !parseFlagDouble(val, "--max-bdm-bias", 0.0, 10.0, true, cfg.maxBdmBias))
        return 1;
    } else if (tryPrefix(arg, "--per-stratum=", val)) {
      if (!markUniqueFlag(seen, "--per-stratum")
          || !parseFlagInt(val, "--per-stratum", 1, 100000, cfg.perStratum))
        return 1;
    } else if (tryPrefix(arg, "--plays-hybrid=", val)) {
      if (!markUniqueFlag(seen, "--plays-hybrid")
          || !parseFlagInt(val, "--plays-hybrid", 1, 10000, cfg.playsHybrid))
        return 1;
    } else if (tryPrefix(arg, "--plays-nnonly=", val)) {
      if (!markUniqueFlag(seen, "--plays-nnonly")
          || !parseFlagInt(val, "--plays-nnonly", 1, 10000, cfg.playsNnOnly))
        return 1;
      cfg.hasNnOnlyFlags = true;
    } else if (tryPrefix(arg, "--empty-hybrid=", val)) {
      if (!markUniqueFlag(seen, "--empty-hybrid")
          || !parseFlagInt(val, "--empty-hybrid", 1, 100000, cfg.emptyGamesHybrid))
        return 1;
    } else if (tryPrefix(arg, "--empty-nnonly=", val)) {
      if (!markUniqueFlag(seen, "--empty-nnonly")
          || !parseFlagInt(val, "--empty-nnonly", 0, 100000, cfg.emptyGamesNnOnly))
        return 1;
      cfg.hasNnOnlyFlags = true;
    } else if (tryPrefix(arg, "--clean-max-h=", val)) {
      if (!markUniqueFlag(seen, "--clean-max-h")
          || !parseFlagInt(val, "--clean-max-h", 0, das::BOARD_ROWS, cfg.cleanMaxH))
        return 1;
    } else if (tryPrefix(arg, "--target-lines=", val)) {
      if (!markUniqueFlag(seen, "--target-lines")
          || !parseFlagInt(val, "--target-lines", 1, 10000, cfg.targetLines))
        return 1;
      cfg.hasTargetLinesFlag = true;
    } else if (tryPrefix(arg, "--max-pieces=", val)) {
      if (!markUniqueFlag(seen, "--max-pieces")
          || !parseFlagInt(val, "--max-pieces", 1, 100000, cfg.maxPieces))
        return 1;
      cfg.hasMaxPiecesFlag = true;
    } else if (tryPrefix(arg, "--skip-nnonly=", val)) {
      if (!markUniqueFlag(seen, "--skip-nnonly") || !parseFlagInt(val, "--skip-nnonly", 0, 1, iv))
        return 1;
      cfg.skipNnOnly = (iv != 0);
    } else if (tryPrefix(arg, "--nnonly-all-strata=", val)) {
      if (!markUniqueFlag(seen, "--nnonly-all-strata")
          || !parseFlagInt(val, "--nnonly-all-strata", 0, 1, iv))
        return 1;
      cfg.nnOnlyAllStrata = (iv != 0);
      cfg.hasNnOnlyFlags = true;
    } else if (tryPrefix(arg, "--fail-on-gate=", val)) {
      if (!markUniqueFlag(seen, "--fail-on-gate") || !parseFlagInt(val, "--fail-on-gate", 0, 1, iv))
        return 1;
      cfg.failOnGate = (iv != 0);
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
  if (cfg.tbPath.empty() || cfg.nnPath.empty()) {
    fprintf(stderr, "Error: --tb and --nn are required\n");
    return 1;
  }
  if (cfg.skipNnOnly && cfg.hasNnOnlyFlags) {
    fprintf(stderr, "Error: --skip-nnonly=1 cannot be combined with --plays-nnonly / "
                    "--empty-nnonly / --nnonly-all-strata\n");
    return 1;
  }

  const auto tStart = Clock::now();
  std::string err;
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
  auto nnCompatibleWithTb = [&](const das::TinyDasNet &net) noexcept {
    return das::nnLevelMatches(net, tb.level())
           && net.rngMode == tb.rngMode()
           && net.inputSpeed == tb.inputSpeed()
           && !net.isFiniteHorizon()
           && net.outDim == das::NUM_PIECES;
  };
  if (!nnCompatibleWithTb(nn)) {
    fprintf(stderr, "Error: --nn incompatible with --tb\n");
    return 1;
  }

  const double evalGamma = (cfg.evalGamma > 0.0) ? cfg.evalGamma : tb.gamma();
  const bool crossGamma = (std::abs(evalGamma - tb.gamma()) > 1e-12);
  if (crossGamma) {
    if (!cfg.hasTargetLinesFlag)
      cfg.targetLines = 160;
    if (!cfg.hasMaxPiecesFlag)
      cfg.maxPieces = 700;
  }
  if (!cfg.walkerNnPath.empty() && !crossGamma) {
    fprintf(stderr, "Error: --walker-nn requires --eval-gamma differing from --tb gamma\n");
    return 1;
  }
  das::TinyDasNet walkerNnStorage;
  const das::TinyDasNet *hybWalkerNn = &nn;
  if (!cfg.walkerNnPath.empty()) {
    if (!walkerNnStorage.loadForMode(cfg.walkerNnPath, das::PlayMode::NextBox, &err)) {
      fprintf(stderr, "Error loading --walker-nn: %s\n", err.c_str());
      return 1;
    }
    if (!nnCompatibleWithTb(walkerNnStorage)) {
      fprintf(stderr, "Error: --walker-nn incompatible with --tb\n");
      return 1;
    }
    hybWalkerNn = &walkerNnStorage;
  }

  printf("## NB Stratified Frontier Alignment Audit\n");
  printf("  TB: %s (%zu boards, E[V(0)]=%.5f, gamma=%.5f [%s], L%d %s)\n", cfg.tbPath.c_str(),
         tb.size(), tb.emptyExpectedValue(), tb.gamma(),
         tb.discountMode() == das::DiscountMode::PerLine ? "line" : "piece", tb.level(),
         tb.inputSpeed() == das::InputSpeed::Hz30 ? "30hz" : "10hz");
  printf("  NN: %s\n", cfg.nnPath.c_str());
  if (crossGamma) {
    printf("  Cross-gamma audit: evalGamma=%.5f (Hybrid W2 runs unbootstrapped; walkerNN=%s)\n",
           evalGamma, cfg.walkerNnPath.empty() ? "<same as --nn>" : cfg.walkerNnPath.c_str());
  }
  das::printOodProbes(nn);
  fflush(stdout);

  // Build fixed deterministic, deduplicated, mutually disjoint A / B_tb2 / B_dm / C audit sets.
  std::vector<AuditBoard> stratA, stratBtb2, stratBdm, stratC;
  std::unordered_set<das::BoardKey, BoardKeyHash> usedAuditKeys;
  {
    if (!cfg.digSuitePath.empty()) {
      das::DigDatasetHeaderV2 hdr{};
      std::vector<das::DigState20> digStates;
      if (!das::loadDigDataset(cfg.digSuitePath, hdr, digStates, &err)) {
        fprintf(stderr, "Error loading --dig-suite: %s\n", err.c_str());
        return 1;
      }
      if (!validateDigHeaderMatchesTb(hdr, tb, err)) {
        fprintf(stderr, "Error: --dig-suite header mismatch: %s\n", err.c_str());
        return 1;
      }
      const int nTake = std::min<int>(cfg.perStratum, static_cast<int>(digStates.size()));
      for (int i = 0; i < nTake; ++i) {
        AuditBoard ab{};
        std::memcpy(ab.rows, digStates[static_cast<size_t>(i)].rows, sizeof(ab.rows));
        if (das::encodeBoardKey(ab.rows, ab.key)) {
          if (!usedAuditKeys.insert(ab.key).second)
            continue;
        }
        stratC.push_back(ab);
      }
    }

    std::mt19937_64 rng(cfg.seed);
    das::Rng pieceRng(cfg.seed ^ 0xA5A5A5A5ULL);
    std::uniform_int_distribution<size_t> tbDist(0, tb.size() - 1);
    das::PlacementList pl1, pl2;
    uint16_t rows0[das::BOARD_ROWS], rows1[das::BOARD_ROWS], rows2[das::BOARD_ROWS],
        scratch2[das::BOARD_ROWS];

    // A: clean (0-hole, H <= 11) in-TB boards.
    int tries = 0;
    while (static_cast<int>(stratA.size()) < cfg.perStratum && tries < cfg.perStratum * 80) {
      ++tries;
      const das::BoardKey k = tb.keys()[tbDist(rng)];
      if (!das::decodeAndValidateBoardKey(k, rows0))
        continue;
      const das::Board20 b = das::Board20::fromRows(rows0);
      if (b.numHoles == 0 && boardHeight(b) <= 11 && usedAuditKeys.insert(k).second) {
        AuditBoard ab{};
        std::memcpy(ab.rows, rows0, sizeof(rows0));
        ab.key = k;
        ab.inTb = true;
        stratA.push_back(ab);
      }
    }

    // B_tb2 and B_dm (ply-2 double-miss leaves + 1-out double-miss).
    tries = 0;
    while ((static_cast<int>(stratBtb2.size()) < cfg.perStratum
            || static_cast<int>(stratBdm.size()) < cfg.perStratum)
           && tries < cfg.perStratum * 160) {
      ++tries;
      const das::BoardKey k0 = tb.keys()[tbDist(rng)];
      if (!das::decodeAndValidateBoardKey(k0, rows0))
        continue;
      const das::Board20 b0 = das::Board20::fromRows(rows0);
      const int c0 = pieceRng.sampleOpeningPiece(tb.rngMode());
      const int n0 = pieceRng.sampleNextPiece(tb.rngMode(), c0);
      das::findPlacements(b0, c0, tb.gravity(), pl1, tb.inputSpeed());
      if (pl1.count == 0)
        continue;
      const das::CompactPlacement &p1 = pl1.data[rng() % static_cast<uint64_t>(pl1.count)];
      const uint8_t lc1 = das::applyPlacement20(b0, c0, p1.rot, p1.x, p1.y, rows1);
      const int sr1 = (lc1 == 0) ? std::max(0, std::min<int>(b0.topNonEmptyRow, p1.y)) : 0;
      das::BoardKey k1{};
      if (!das::encodeBoardKey(rows1, k1, sr1) || tb.findId(k1) != das::INVALID_BOARD_ID)
        continue;
      const das::Board20 b1 = das::Board20::fromRows(rows1);
      const bool hasTb2 = hasAnyPly2TbHit(b1, k1, n0, tb, pl2, scratch2);
      if (hasTb2) {
        if (static_cast<int>(stratBtb2.size()) < cfg.perStratum
            && usedAuditKeys.insert(k1).second) {
          AuditBoard ab{};
          std::memcpy(ab.rows, rows1, sizeof(rows1));
          ab.key = k1;
          stratBtb2.push_back(ab);
        }
        if (static_cast<int>(stratBdm.size()) < cfg.perStratum && pl2.count > 0) {
          const das::CompactPlacement &p2 = pl2.data[rng() % static_cast<uint64_t>(pl2.count)];
          const uint8_t lc2 = das::applyPlacement20(b1, n0, p2.rot, p2.x, p2.y, rows2);
          const int sr2 = (lc2 == 0) ? std::max(0, std::min<int>(b1.topNonEmptyRow, p2.y)) : 0;
          das::BoardKey k2{};
          if (das::encodeBoardKey(rows2, k2, sr2)
              && tb.findId(k2) == das::INVALID_BOARD_ID
              && usedAuditKeys.insert(k2).second) {
            AuditBoard ab{};
            std::memcpy(ab.rows, rows2, sizeof(rows2));
            ab.key = k2;
            stratBdm.push_back(ab);
          }
        }
      } else if (static_cast<int>(stratBdm.size()) < cfg.perStratum
                 && usedAuditKeys.insert(k1).second) {
        AuditBoard ab{};
        std::memcpy(ab.rows, rows1, sizeof(rows1));
        ab.key = k1;
        stratBdm.push_back(ab);
      }
    }
  }
  if (stratA.empty() || stratBdm.empty()) {
    fprintf(stderr, "Error: failed to sample non-empty audit strata (A=%zu B_dm=%zu)\n",
            stratA.size(), stratBdm.size());
    return 1;
  }

  das::detail::PersistentWorkerPool pool(cfg.threads);

  // Part 1: Truly unbootstrapped V(0) from EMPTY (200 lines, residual tail <= evalGamma^200).
  const double tbE0 = tb.emptyExpectedValue();
  const uint16_t emptyRows[das::BOARD_ROWS] = {};
  const double nnE0 = evalNnExpected(nn, emptyRows, tb.gravity(), tb.rngMode());
  const double tailFactor200 = (tb.discountMode() == das::DiscountMode::PerLine)
                                   ? std::pow(evalGamma, 200)
                                   : std::pow(evalGamma, 500);
  double hybE0Se = 0.0, nnE0Se = 0.0;
  int hybSurv = 0, nnSurv = 0;
  const double hybE0Raw =
      runEmptyUnbootstrapped(cfg.emptyGamesHybrid, &tb, *hybWalkerNn, cfg.margin, tb, evalGamma,
                             cfg.seed + 100000ULL, pool, hybE0Se, hybSurv);
  // Adjust for exact stationary tail (1 / (1 - evalGamma^200)) when 100% survive to 200 lines:
  // report raw unbootstrapped directly AND tail-adjusted estimate clearly.
  const double hybSurvFrac =
      static_cast<double>(hybSurv) / static_cast<double>(cfg.emptyGamesHybrid);
  const double hybE0Est = hybE0Raw / std::max(0.5, 1.0 - hybSurvFrac * tailFactor200);
  const double nnOnlyE0Raw =
      (cfg.skipNnOnly || cfg.emptyGamesNnOnly == 0)
          ? 0.0
          : runEmptyUnbootstrapped(cfg.emptyGamesNnOnly, nullptr, nn, cfg.margin, tb, evalGamma,
                                   cfg.seed + 200000ULL, pool, nnE0Se, nnSurv);
  printf("\nPart 1 — Unbootstrapped EMPTY V(0) (200 lines, evalGamma=%.5f, residual tail=%.4f):\n",
         evalGamma, tailFactor200);
  printf("  TB E[V(0)] = %.4f%s | NN E[V(0)] = %.4f\n", tbE0, crossGamma ? " [walker gamma]" : "",
         nnE0);
  if (crossGamma) {
    printf("  Hybrid W2  (%dg): raw=%.4f +/- %.4f (infEst=%.4f, surv=%d/%d) | NN-Or = %+.4f\n",
           cfg.emptyGamesHybrid, hybE0Raw, hybE0Se, hybE0Est, hybSurv, cfg.emptyGamesHybrid,
           nnE0 - hybE0Est);
  } else {
    printf("  Hybrid W2  (%dg): raw=%.4f +/- %.4f (infEst=%.4f, surv=%d/%d) | AnchorDepr(Or-TB) = "
           "%+.4f\n",
           cfg.emptyGamesHybrid, hybE0Raw, hybE0Se, hybE0Est, hybSurv, cfg.emptyGamesHybrid,
           hybE0Est - tbE0);
  }
  if (!cfg.skipNnOnly && cfg.emptyGamesNnOnly > 0) {
    printf("  NN-only 2p (%dg): raw=%.4f +/- %.4f (surv=%d/%d) | OwnBias(NN-Or)    = %+.4f\n",
           cfg.emptyGamesNnOnly, nnOnlyE0Raw, nnE0Se, nnSurv, cfg.emptyGamesNnOnly,
           nnE0 - nnOnlyE0Raw);
  }
  fflush(stdout);

  // Part 2: Stratified audit under Hybrid W2 oracle.
  const bool allowHybBoot = !crossGamma;
  const int hybPerPiece = playsPerPiece(cfg.playsHybrid);
  printf("\nPart 2 — Stratified Audit (Hybrid W2 oracle, M=%d [%dx7 stratified], targetLines=%d, "
         "boot=%s):\n",
         hybPerPiece * das::NUM_PIECES, hybPerPiece, cfg.targetLines,
         allowHybBoot ? "tb" : "unboot");
  const StratumSummary hybA = auditStratum(
      stratA, &tb, nn, *hybWalkerNn, cfg.margin, tb, evalGamma, allowHybBoot, cfg.cleanMaxH,
      cfg.playsHybrid, cfg.targetLines, cfg.maxPieces, cfg.seed + 1000000ULL, pool);
  const StratumSummary hybBtb2 = auditStratum(
      stratBtb2, &tb, nn, *hybWalkerNn, cfg.margin, tb, evalGamma, allowHybBoot, cfg.cleanMaxH,
      cfg.playsHybrid, cfg.targetLines, cfg.maxPieces, cfg.seed + 2000000ULL, pool);
  const StratumSummary hybBdm = auditStratum(
      stratBdm, &tb, nn, *hybWalkerNn, cfg.margin, tb, evalGamma, allowHybBoot, cfg.cleanMaxH,
      cfg.playsHybrid, cfg.targetLines, cfg.maxPieces, cfg.seed + 3000000ULL, pool);
  const StratumSummary hybC = auditStratum(
      stratC, &tb, nn, *hybWalkerNn, cfg.margin, tb, evalGamma, allowHybBoot, cfg.cleanMaxH,
      cfg.playsHybrid, cfg.targetLines, cfg.maxPieces, cfg.seed + 4000000ULL, pool);
  printSummary("A_intb", hybA, !crossGamma);
  printSummary("B_tb2", hybBtb2, false);
  printSummary("B_dm (boundary)", hybBdm, false);
  if (hybBdm.cleanN > 0) {
    printf("    B_dm clean (0h, H<=%d, n=%d): Bias=%+.4f MAE=%.4f p95=%+.4f\n", cfg.cleanMaxH,
           hybBdm.cleanN, hybBdm.cleanBias, hybBdm.cleanMae, hybBdm.cleanP95pos);
  }
  if (!stratC.empty())
    printSummary("C_crisis", hybC, false);

  StratumSummary nnBdm{};
  if (!cfg.skipNnOnly) {
    const int nnPerPiece = playsPerPiece(cfg.playsNnOnly);
    printf("\nPart 3 — Conservative TB-Independent Own-Policy Bound (2-ply NN-only, M=%d [%dx7 "
           "stratified], targetLines=%d):\n",
           nnPerPiece * das::NUM_PIECES, nnPerPiece, cfg.targetLines);
    if (cfg.nnOnlyAllStrata) {
      const StratumSummary nnBtb2 =
          auditStratum(stratBtb2, nullptr, nn, nn, cfg.margin, tb, evalGamma,
                       /*allowHybBoot=*/false, cfg.cleanMaxH, cfg.playsNnOnly, cfg.targetLines,
                       cfg.maxPieces, cfg.seed + 5000000ULL, pool);
      printSummary("B_tb2 [NN-only]", nnBtb2, false);
    }
    nnBdm = auditStratum(stratBdm, nullptr, nn, nn, cfg.margin, tb, evalGamma,
                         /*allowHybBoot=*/false, cfg.cleanMaxH, cfg.playsNnOnly, cfg.targetLines,
                         cfg.maxPieces, cfg.seed + 6000000ULL, pool);
    printSummary("B_dm  [NN-only]", nnBdm, false);
    if (nnBdm.cleanN > 0) {
      printf("    B_dm clean [NN-only] (0h, H<=%d, n=%d): Bias=%+.4f MAE=%.4f p95=%+.4f\n",
             cfg.cleanMaxH, nnBdm.cleanN, nnBdm.cleanBias, nnBdm.cleanMae, nnBdm.cleanP95pos);
    }
    if (cfg.nnOnlyAllStrata && !stratC.empty()) {
      const StratumSummary nnC = auditStratum(
          stratC, nullptr, nn, nn, cfg.margin, tb, evalGamma, /*allowHybBoot=*/false, cfg.cleanMaxH,
          cfg.playsNnOnly, cfg.targetLines, cfg.maxPieces, cfg.seed + 7000000ULL, pool);
      printSummary("C_cri [NN-only]", nnC, false);
    }
  }

  // Canonical right-well OOD monotonicity check (cols 0..8 filled, col 9 well — matches
  // printOodProbes).
  auto probeCleanRightWell = [&](int h) {
    uint16_t rows[das::BOARD_ROWS];
    buildCanonicalCleanWellRows(h, rows);
    return evalNnExpected(nn, rows, tb.gravity(), tb.rngMode());
  };
  const double vH12 = probeCleanRightWell(12);
  const double vH14 = probeCleanRightWell(14);
  const double vH16 = probeCleanRightWell(16);
  const double vH18 = probeCleanRightWell(18);
  const double deadStackCap = std::min(0.50, std::max(0.10, 0.10 * nnE0));
  const bool oodMonotonic =
      (nnE0 > vH12 && vH12 > vH14 && vH14 > vH16 && vH16 > vH18 && vH18 <= deadStackCap);

  const double maxP95Bdm = cfg.skipNnOnly ? hybBdm.p95pos : std::max(hybBdm.p95pos, nnBdm.p95pos);
  const double recMargin = std::clamp(ceilTo005(maxP95Bdm), 0.05, 0.80);
  const double maxCleanP95 =
      cfg.skipNnOnly ? hybBdm.cleanP95pos : std::max(hybBdm.cleanP95pos, nnBdm.cleanP95pos);
  const double recCleanMargin =
      (hybBdm.cleanN > 0) ? std::clamp(ceilTo005(maxCleanP95), 0.05, recMargin) : recMargin;
  // Strict two-sided ceiling (no slack) on the tighter clean tier (which applies to 0-hole H<=12
  // boards near EMPTY and strictly implies nnE0 - recMargin <= hybE0Est).
  const bool ceilingOk = (nnE0 - recCleanMargin <= hybE0Est);
  const bool bdmStable = (maxP95Bdm <= 0.80);
  const bool bdmAccurate = (std::abs(hybBdm.bias) <= cfg.maxBdmBias);
  // Explicit positive sign-flip guards preventing overvaluing boundaries.
  const bool noSignFlip =
      (hybBdm.bias <= 0.15) && (hybA.bias <= 0.20) && (cfg.skipNnOnly || nnBdm.bias <= 0.25);
  const bool auditPass = oodMonotonic && ceilingOk && bdmStable && bdmAccurate && noSignFlip;

  printf("\n## Gate Summary (elapsed %.1fs)\n", secSince(tStart));
  printf("  OOD_MONOTONIC=%d (empty=%.3f > H12=%.3f > H14=%.3f > H16=%.3f > H18=%.3f <= %.3f)\n",
         oodMonotonic ? 1 : 0, nnE0, vH12, vH14, vH16, vH18, deadStackCap);
  if (crossGamma) {
    printf("  ANCHOR_DEPR_EMPTY(Or-TB)=N/A (cross-gamma walker TB)\n");
  } else {
    printf("  ANCHOR_DEPR_EMPTY(Or-TB)=%+.4f  (AnchorGate >= 0.60 fires=%d)\n", hybE0Est - tbE0,
           (hybE0Est - tbE0 >= 0.60) ? 1 : 0);
  }
  printf("  A_BIAS_HYB=%+.4f  BDM_BIAS_HYB=%+.4f  BDM_P95_HYB=%+.4f\n", hybA.bias, hybBdm.bias,
         hybBdm.p95pos);
  if (!cfg.skipNnOnly) {
    printf("  BDM_BIAS_NNONLY=%+.4f  BDM_P95_NNONLY=%+.4f\n", nnBdm.bias, nnBdm.p95pos);
  }
  printf("  CEILING_OK=%d (nnE0 - recCleanMargin = %.4f <= hybE0Est = %.4f; messy=%.4f)\n",
         ceilingOk ? 1 : 0, nnE0 - recCleanMargin, hybE0Est, nnE0 - recMargin);
  printf("  NO_SIGN_FLIP=%d  BDM_STABLE=%d  BDM_ACCURATE=%d\n", noSignFlip ? 1 : 0,
         bdmStable ? 1 : 0, bdmAccurate ? 1 : 0);
  printf("  RECOMMENDED_SOLVER_MARGIN=%.2f\n", recMargin);
  printf("  RECOMMENDED_CLEAN_MARGIN=%.2f\n", recCleanMargin);
  printf("  AUDIT_PASS=%d\n", auditPass ? 1 : 0);
  fflush(stdout);

  if (cfg.failOnGate && !auditPass) {
    return 2;
  }
  return 0;
}
