// probe_fh_frontier_20row.cpp — Standalone read-only two-part pre-solve frontier verification gate
// for finite-horizon SRTBS001 solves:
//   Part A: Streams an SRFHGR02 `.graph.bin` once in parallel waves with bottom-K min-hash
//           stratified reservoir sampling (height band x hole band) excluding training teacher
//           keys, and audits exact 2-ply pure-Bellman reference errors `(B - V_2ply)` across
//           target slices in game points.
//   Part B: Evaluates the 1..4 member ensemble minimum and every member in one fused pass on a
//           board-disjoint SRDIGT03 validation teacher file across 10-line decades and tiers 1..4,
//           prints the 6 canonical reference boards at aligned lines, checks the two-sided
//           empty-board ceiling unconditionally, and enforces 3-line OOD monotonicity.
// Exits 0 on gate PASS, 2 on gate FAIL, and 1 on CLI/IO/validation errors.

#include "cli_utils_20row.hpp"
#include "probe_fh_frontier_20row.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <vector>

namespace {

struct ProbeCliOptions {
  std::string tbPath;
  std::vector<std::string> nnPaths;
  std::string graphPath;
  std::vector<std::string> excludePaths;
  std::string valTeacherPath;
  std::vector<int> explicitSlices;
  size_t numKeys = das::FH_PROBE_DEFAULT_KEYS;
  double margin = 0.0;
  double maxP99OverPts = das::FH_PROBE_DEFAULT_MAX_P99_OVER_PTS;
  double maxEmptyOverPts = das::FH_PROBE_DEFAULT_MAX_EMPTY_OVER_PTS;
  uint64_t seed = 91000000ULL;
  int threads = 0;
  bool showHelp = false;
};

void printUsage(FILE *stream, const char *prog) {
  fprintf(
      stream,
      "Usage: %s --tb=FH_TBS --nn=NN_PATHS [options]\n"
      "  --tb=PATH                Prior-round SRTBS001 finite-horizon tablebase (required)\n"
      "  --nn=PATHS               1..4 comma-separated SRNNF002 or SRNNF001 seed models "
      "(required)\n"
      "  --graph=PATH             Optional SRFHGR02 .graph.bin for Part A off-policy 2-ply probe\n"
      "  --exclude-teacher=PATHS  Optional 1..4 comma-separated SRDIGT03 training teacher files\n"
      "                           excluded from Part A reservoir sampling (requires --graph)\n"
      "  --val-teacher=PATH       Optional board-disjoint SRDIGT03 validation teacher file for\n"
      "                           Part B decade x tier audit\n"
      "  --slices=CSV             Comma-separated line slices for Part A (default\n"
      "                           202,209,213,217,222,227 when covered, else <=6 evenly spaced;\n"
      "                           requires --graph)\n"
      "  --num-keys=N             Part A unique out-of-TB BoardKeys to sample (default 5000,\n"
      "                           max 200000; requires --graph)\n"
      "  --margin=F               Boundary safety margin in [0, 1] (SRNNF002: 36k-pt units;\n"
      "                           SRNNF001: fraction of E(L); default 0.0)\n"
      "  --max-p99-over=F         Part A p99(B - V_2ply) gate ceiling in game points (default\n"
      "                           12000.0; requires --graph)\n"
      "  --max-empty-over=F       Empty-board ceiling tolerance above TB0 in game points (default\n"
      "                           1500.0)\n"
      "  --seed=U64               Part A deterministic reservoir seed (default 91000000; requires\n"
      "                           --graph)\n"
      "  --threads=N              Worker threads (default auto)\n"
      "Exit codes: 0 = gate PASS, 2 = gate FAIL, 1 = CLI/IO/validation error.\n",
      prog);
}

bool parseSliceList(std::string_view val, std::vector<int> &out) {
  out.clear();
  if (val.empty()) {
    fprintf(stderr, "Error: empty --slices list\n");
    return false;
  }
  size_t pos = 0;
  while (pos <= val.size()) {
    const size_t comma = val.find(',', pos);
    const std::string_view tok =
        (comma == std::string_view::npos) ? val.substr(pos) : val.substr(pos, comma - pos);
    int v = 0;
    if (tok.empty()
        || !das::cli::parseStrictInt(tok, v)
        || v < 0
        || v >= das::FH_MAX_SUPPORTED_LINES) {
      out.clear();
      fprintf(stderr, "Error: invalid slice '%.*s' in --slices\n", static_cast<int>(tok.size()),
              tok.data());
      return false;
    }
    out.push_back(v);
    if (comma == std::string_view::npos) {
      break;
    }
    pos = comma + 1;
  }
  std::sort(out.begin(), out.end());
  out.erase(std::unique(out.begin(), out.end()), out.end());
  return !out.empty();
}

bool parseProbeCli(int argc, char **argv, ProbeCliOptions &o) {
  using namespace das::cli;
  std::unordered_set<std::string> seenFlags;
  bool hasNumKeys = false;
  bool hasMaxP99 = false;
  bool hasSeed = false;

  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    if (arg == "-h" || arg == "--help") {
      o.showHelp = true;
      return true;
    }
    std::string_view val;
    if (tryPrefix(arg, "--tb=", val)) {
      if (!markUniqueFlag(seenFlags, "--tb") || !parseNonEmptyPath(val, "--tb", o.tbPath)) {
        return false;
      }
      continue;
    }
    if (tryPrefix(arg, "--nn=", val)) {
      if (!markUniqueFlag(seenFlags, "--nn")
          || !parseCommaPathList(val, "--nn", static_cast<size_t>(das::FH_MAX_BOUNDARY_ENSEMBLE),
                                 o.nnPaths)) {
        return false;
      }
      continue;
    }
    if (tryPrefix(arg, "--graph=", val)) {
      if (!markUniqueFlag(seenFlags, "--graph")
          || !parseNonEmptyPath(val, "--graph", o.graphPath)) {
        return false;
      }
      continue;
    }
    if (tryPrefix(arg, "--exclude-teacher=", val)) {
      if (!markUniqueFlag(seenFlags, "--exclude-teacher")
          || !parseCommaPathList(val, "--exclude-teacher", 4U, o.excludePaths)) {
        return false;
      }
      continue;
    }
    if (tryPrefix(arg, "--val-teacher=", val)) {
      if (!markUniqueFlag(seenFlags, "--val-teacher")
          || !parseNonEmptyPath(val, "--val-teacher", o.valTeacherPath)) {
        return false;
      }
      continue;
    }
    if (tryPrefix(arg, "--slices=", val)) {
      if (!markUniqueFlag(seenFlags, "--slices") || !parseSliceList(val, o.explicitSlices)) {
        return false;
      }
      continue;
    }
    if (tryPrefix(arg, "--num-keys=", val)) {
      if (!markUniqueFlag(seenFlags, "--num-keys")) {
        return false;
      }
      if (!parseStrictInt(val, o.numKeys) || o.numKeys == 0U || o.numKeys > 200000U) {
        fprintf(stderr, "Error: invalid --num-keys (expected 1..200000)\n");
        return false;
      }
      hasNumKeys = true;
      continue;
    }
    if (tryPrefix(arg, "--margin=", val)) {
      if (!markUniqueFlag(seenFlags, "--margin")) {
        return false;
      }
      if (!parseStrictDouble(val, o.margin) || o.margin < 0.0 || o.margin > 1.0) {
        fprintf(stderr, "Error: invalid --margin (expected finite value in [0.0, 1.0])\n");
        return false;
      }
      continue;
    }
    if (tryPrefix(arg, "--max-p99-over=", val)) {
      if (!markUniqueFlag(seenFlags, "--max-p99-over")) {
        return false;
      }
      if (!parseStrictDouble(val, o.maxP99OverPts) || o.maxP99OverPts <= 0.0) {
        fprintf(stderr, "Error: invalid --max-p99-over (expected finite value > 0)\n");
        return false;
      }
      hasMaxP99 = true;
      continue;
    }
    if (tryPrefix(arg, "--max-empty-over=", val)) {
      if (!markUniqueFlag(seenFlags, "--max-empty-over")) {
        return false;
      }
      if (!parseStrictDouble(val, o.maxEmptyOverPts) || o.maxEmptyOverPts < 0.0) {
        fprintf(stderr, "Error: invalid --max-empty-over (expected finite value >= 0)\n");
        return false;
      }
      continue;
    }
    if (tryPrefix(arg, "--seed=", val)) {
      if (!markUniqueFlag(seenFlags, "--seed")) {
        return false;
      }
      if (!parseStrictInt(val, o.seed)) {
        fprintf(stderr, "Error: invalid --seed (expected uint64)\n");
        return false;
      }
      hasSeed = true;
      continue;
    }
    if (tryPrefix(arg, "--threads=", val)) {
      if (!markUniqueFlag(seenFlags, "--threads")) {
        return false;
      }
      if (!parseStrictInt(val, o.threads) || o.threads < 0) {
        fprintf(stderr, "Error: invalid --threads (expected >= 0)\n");
        return false;
      }
      continue;
    }
    fprintf(stderr, "Error: unknown arg '%.*s'\n", static_cast<int>(arg.size()), arg.data());
    return false;
  }

  if (o.tbPath.empty() || o.nnPaths.empty()) {
    fprintf(stderr, "Error: --tb and --nn are required\n");
    return false;
  }
  if (o.graphPath.empty()
      && (!o.excludePaths.empty()
          || !o.explicitSlices.empty()
          || hasNumKeys
          || hasMaxP99
          || hasSeed)) {
    fprintf(stderr,
            "Error: --exclude-teacher/--slices/--num-keys/--max-p99-over/--seed require --graph\n");
    return false;
  }
  if (o.threads == 0) {
    o.threads = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
  }
  return true;
}

std::vector<int> buildDefaultAuditSlices(int minLines, int maxLines) {
  static constexpr int CANONICAL_SLICES[] = {202, 209, 213, 217, 222, 227};
  if (minLines <= 202 && maxLines >= 227) {
    return std::vector<int>(std::begin(CANONICAL_SLICES), std::end(CANONICAL_SLICES));
  }
  std::vector<int> out;
  const int span = maxLines - minLines + 1;
  const int count = std::min(6, std::max(1, span));
  for (int i = 0; i < count; ++i) {
    const int l = (count == 1) ? minLines : (minLines + (i * (maxLines - minLines)) / (count - 1));
    out.push_back(l);
  }
  out.erase(std::unique(out.begin(), out.end()), out.end());
  return out;
}

std::vector<int> buildReferenceLines(int minLines, int maxLines) {
  static constexpr int CANONICAL_REF_LINES[] = {205, 213, 217, 225};
  std::vector<int> out;
  for (int l : CANONICAL_REF_LINES) {
    if (l >= minLines && l <= maxLines) {
      out.push_back(l);
    }
  }
  if (out.empty()) {
    out.push_back(minLines);
    if (maxLines > minLines) {
      out.push_back((minLines + maxLines) / 2);
      out.push_back(maxLines);
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
  }
  return out;
}

std::vector<int> buildOodLines(int minLines, int maxLines) {
  if (minLines <= 200 && maxLines >= 229) {
    return {200, 214, 229};
  }
  std::vector<int> out;
  out.push_back(minLines);
  const int mid = (minLines + maxLines) / 2;
  if (mid != minLines && mid != maxLines) {
    out.push_back(mid);
  }
  if (maxLines != minLines) {
    out.push_back(maxLines);
  }
  return out;
}

void printValReport(const char *label, const das::FhValDecadeTierReport &rep) {
  printf("  [%s] ALL (%zu dec, %zu ch): childMAE=%.0f pts | RMSE=%.0f pts | bias=%+.0f pts | "
         "top1=%.2f%% | regret=%.0f pts\n",
         label, rep.all.decisions, rep.all.children, rep.all.childMae, rep.all.childRmse,
         rep.all.childBias, rep.all.top1Pct, rep.all.meanRegret);
  for (size_t b = 0; b < rep.bandMetrics.size(); ++b) {
    const auto &m = rep.bandMetrics[b];
    if (m.children > 0 || m.decisions > 0) {
      printf("    L=%d..%d (%zu dec, %zu ch): childMAE=%.0f | bias=%+.0f | top1=%.2f%% | "
             "regret=%.0f\n",
             rep.bandLoLines[b], rep.bandHiLines[b], m.decisions, m.children, m.childMae,
             m.childBias, m.top1Pct, m.meanRegret);
    }
  }
  for (int t = 1; t <= static_cast<int>(das::OUT_OF_TB_MAX_TIER); ++t) {
    const auto &m = rep.tier[t];
    if (m.children > 0 || m.decisions > 0) {
      printf("    Tier %d (%zu dec, %zu ch): childMAE=%.0f | bias=%+.0f | top1=%.2f%% | "
             "regret=%.0f\n",
             t, m.decisions, m.children, m.childMae, m.childBias, m.top1Pct, m.meanRegret);
    }
  }
}

template <typename FhTbType>
bool runPartBAndCanonical(const das::FhBoundaryEnsemble &ensemble, const FhTbType &fhTb,
                          const std::vector<das::LabeledDecision20> &valLabeled,
                          const std::vector<uint8_t> &valTiers, double margin, int threads) {
  bool allFinite = true;
  printf("\n=== Part B: Board-Disjoint Val Audit, Canonical Boards & 3-Line OOD Gate ===\n");
  if (!valLabeled.empty()) {
    const auto fused =
        das::evaluateFhValTeacherEnsembleAndMembers(ensemble, fhTb, valLabeled, valTiers, threads);
    printValReport("ENS_MIN", fused.ensembleMin);
    if (fused.anyNonFinite) {
      allFinite = false;
    }
    if (ensemble.count > 1) {
      for (int m = 0; m < ensemble.count; ++m) {
        char tag[32];
        std::snprintf(tag, sizeof(tag), "MEMBER_%d", m);
        printValReport(tag, fused.members[static_cast<size_t>(m)]);
      }
    }
  }

  const auto refBoards = das::makeCanonicalFhReferenceBoards();
  const auto refLines = buildReferenceLines(fhTb.minLines(), fhTb.maxLines());
  printf("\n  Canonical Reference Boards E[B_ens(board, full, L)] (game points):\n");
  printf("    %-16s", "Board");
  for (int l : refLines) {
    printf(" |   L=%3d  ", l);
  }
  printf("\n");
  for (const auto &rb : refBoards) {
    printf("    %-16s", rb.name);
    for (int l : refLines) {
      const double ev =
          das::evalFhFrontierExpectedFullDasPts(ensemble, fhTb, rb.rows.data(), l, margin);
      if (!std::isfinite(ev)) {
        allFinite = false;
      }
      printf(" | %9.0f", ev);
    }
    printf("\n");
  }
  return allFinite;
}

void printCeilingReport(const das::FhCeilingGateResult &ceilRes, double maxEmptyOverPts) {
  printf("\n  Two-Sided Empty-Board Ceiling Gate (raw E[max(0, V_ens(0) - margin)] <= TB0 + %.0f, "
         "<= theoMax):\n",
         maxEmptyOverPts);
  for (const auto &r : ceilRes.rows) {
    printf("    L=%3d | rawB(0)=%8.0f | qB(0)=%8.0f | TB0=%8.0f | theo<=%8.0f | [%s]\n",
           r.lineCount, r.rawBoundaryEmptyPts, r.quantBoundaryEmptyPts, r.tbEmptyPts, r.theoMaxPts,
           r.passed ? "PASS" : "FAIL");
  }
}

void printOodGateReport(const das::FhOodGateResult &ood) {
  printf("\n  3-Line OOD Gate (clamped E[max(0, V_nn)], H8 > H12/H14, decay tol=%.3f, "
         "dead caps H14<=%.2f/%.2f H16<=%.2f/%.2f):\n",
         das::FH_OOD_INVERSION_TOL, das::FH_OOD_MEMBER_H14_CAP, das::FH_OOD_ENS_H14_CAP,
         das::FH_OOD_MEMBER_H16_CAP, das::FH_OOD_ENS_H16_CAP);
  for (const auto &r : ood.rows) {
    char who[16];
    if (r.memberIdx < 0) {
      std::snprintf(who, sizeof(who), "ENS_MIN ");
    } else {
      std::snprintf(who, sizeof(who), "MEMBER_%d", r.memberIdx);
    }
    printf("    L=%3d %s | H8=%.4f  H12=%.4f  H14=%.4f  H16=%.4f  [%s]\n", r.lineCount, who, r.h8,
           r.h12, r.h14, r.h16, r.passed ? "PASS" : "FAIL");
  }
}

} // namespace

int main(int argc, char **argv) {
  ProbeCliOptions opts{};
  if (!parseProbeCli(argc, argv, opts)) {
    return 1;
  }
  if (opts.showHelp) {
    printUsage(stdout, argv[0]);
    return 0;
  }

  const auto tStart = std::chrono::steady_clock::now();
  std::string err;

  das::MappedFhDasTablebase stagedTb;
  if (!stagedTb.open(opts.tbPath, &err, /*verifyKeys=*/false)) {
    fprintf(stderr, "Error loading --tb: %s\n", err.c_str());
    return 1;
  }
  if (stagedTb.maxLines() != stagedTb.terminalLines() - 1) {
    fprintf(stderr, "Error: --tb maxLines (%d) must equal terminalLines - 1 (%d)\n",
            stagedTb.maxLines(), stagedTb.terminalLines() - 1);
    return 1;
  }

  std::vector<das::TinyDasNet> nnModels(opts.nnPaths.size());
  std::vector<const das::TinyDasNet *> nnPtrs;
  nnPtrs.reserve(opts.nnPaths.size());
  for (size_t i = 0; i < opts.nnPaths.size(); ++i) {
    if (!nnModels[i].loadForMode(opts.nnPaths[i], das::PlayMode::NextBox, &err)) {
      fprintf(stderr, "Error loading --nn '%s': %s\n", opts.nnPaths[i].c_str(), err.c_str());
      return 1;
    }
    if (!nnModels[i].isFiniteHorizon()) {
      fprintf(stderr, "Error: --nn '%s' must be finite-horizon SRNNF002 or SRNNF001 (got %s)\n",
              opts.nnPaths[i].c_str(), nnModels[i].formatMagicTag());
      return 1;
    }
    nnPtrs.push_back(&nnModels[i]);
  }
  das::FhBoundaryEnsemble ensemble{};
  if (!das::validateFhBoundaryEnsemble(nnPtrs.data(), static_cast<int>(nnPtrs.size()),
                                       stagedTb.levelBand(), stagedTb.numDasBuckets(),
                                       stagedTb.rngMode(), ensemble, &err)) {
    fprintf(stderr, "Error validating --nn ensemble: %s\n", err.c_str());
    return 1;
  }

  if (ensemble.isHorizonNormalized()) {
    for (int l = stagedTb.minLines(); l <= stagedTb.maxLines(); ++l) {
      const double ev =
          stagedTb.hasLineCount(l) ? stagedTb.emptyBoardValueAt(l) : das::MISSING_BOARD_VALUE;
      if (!(ev > 0.0) || !std::isfinite(ev)) {
        fprintf(stderr, "Error: SRNNF001 requires positive --tb emptyBoardValue at L=%d\n", l);
        return 1;
      }
    }
  }

  const bool ranPartA = !opts.graphPath.empty();
  std::vector<int> auditSlices;
  if (ranPartA) {
    auditSlices = opts.explicitSlices.empty()
                      ? buildDefaultAuditSlices(stagedTb.minLines(), stagedTb.maxLines())
                      : opts.explicitSlices;
    for (int l : auditSlices) {
      if (!stagedTb.hasLineCount(l) || l < stagedTb.minLines() || l > stagedTb.maxLines()) {
        fprintf(stderr, "Error: --slices value L=%d is outside --tb [%d..%d]\n", l,
                stagedTb.minLines(), stagedTb.maxLines());
        return 1;
      }
    }
  }

  const das::TablebaseHeaderFh tbHdr = stagedTb.header();
  das::OutOfTbBoardKeySet excludeKeys;
  for (const std::string &exPath : opts.excludePaths) {
    das::OutOfTbTeacherDataset exDs;
    if (!das::loadOutOfTbTeacherDataset(exPath, exDs, &err)) {
      fprintf(stderr, "Error loading --exclude-teacher '%s': %s\n", exPath.c_str(), err.c_str());
      return 1;
    }
    if (!das::outOfTbTeacherHeaderMatchesFhTb(exDs, tbHdr, &err)) {
      fprintf(stderr, "Error validating --exclude-teacher '%s': %s\n", exPath.c_str(), err.c_str());
      return 1;
    }
    excludeKeys.insertAllDecisionAndMoveBoards(exDs);
  }

  std::vector<das::LabeledDecision20> valLabeled;
  std::vector<uint8_t> valTiers;
  if (!opts.valTeacherPath.empty()) {
    das::OutOfTbTeacherDataset valDs;
    if (!das::loadOutOfTbTeacherDataset(opts.valTeacherPath, valDs, &err)) {
      fprintf(stderr, "Error loading --val-teacher: %s\n", err.c_str());
      return 1;
    }
    std::vector<das::LabeledDecision20> unusedTrain;
    if (!das::splitOutOfTbTeacherToLabeledFh(valDs, stagedTb, /*valMod=*/1U, unusedTrain,
                                             valLabeled, &valTiers, nullptr, &err,
                                             ensemble.isFhRawPoints())) {
      fprintf(stderr, "Error validating --val-teacher: %s\n", err.c_str());
      return 1;
    }
    if (valLabeled.empty()) {
      fprintf(stderr, "Error: --val-teacher produced 0 validation decisions\n");
      return 1;
    }
  }

  const das::TinyDasNet &bn0 = *ensemble.primary();
  printf("FH Pre-Solve Frontier Gate (%s, M=%d, v%u, %dx%d, outDim=%d, margin=%.4f, threads=%d)\n",
         bn0.formatMagicTag(), ensemble.count, bn0.featureVersion, bn0.h1, bn0.h2, bn0.outDim,
         opts.margin, opts.threads);
  printf("  TB: %s (%llu boards, L%d [%d..%d, term=%d], K=%d, rt=%u, %s)\n", opts.tbPath.c_str(),
         static_cast<unsigned long long>(stagedTb.size()), stagedTb.levelBand(),
         stagedTb.minLines(), stagedTb.maxLines(), stagedTb.terminalLines(),
         stagedTb.numDasBuckets(), tbHdr.reactionTimeFrames, das::rngModeName(stagedTb.rngMode()));
  fflush(stdout);

  bool partAPassed = true;
  bool partBPassed = true;
  bool ceilingPassed = true;

  if (ranPartA) {
    const auto tA0 = std::chrono::steady_clock::now();
    const das::FhGraphReservoirSample sample = das::sampleStratifiedOutKeysFromGraph(
        opts.graphPath, tbHdr, opts.numKeys, opts.seed,
        excludeKeys.empty() ? nullptr : &excludeKeys, opts.threads);
    const size_t exclSetSize = excludeKeys.size();
    // Free exclusion hash table before building the ~492 MB TB index and touching slice pages.
    excludeKeys = das::OutOfTbBoardKeySet{};
    if (!sample.ok) {
      fprintf(stderr, "Error sampling --graph: %s\n", sample.error.c_str());
      return 1;
    }
    if (sample.keys.empty()) {
      fprintf(stderr, "Error: sampled 0 eligible out-of-TB keys from --graph '%s'\n",
              opts.graphPath.c_str());
      return 1;
    }
    const double sampSec =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - tA0).count();
    printf("\n=== Part A: Off-Policy .graph.bin 2-Ply Bellman Frontier Probe ===\n");
    printf("  Graph: %s | sampled=%zu/%zu unique out-of-TB keys (scanned %llu out-cells, "
           "exclCandHits=%llu, exclSet=%zu) in %.1fs\n",
           opts.graphPath.c_str(), sample.keys.size(), opts.numKeys,
           static_cast<unsigned long long>(sample.totalOutCellsScanned),
           static_cast<unsigned long long>(sample.excludedCandidateHits), exclSetSize, sampSec);

    das::IndexedFhDasTablebase fhTb;
    if (!fhTb.buildFromMapped(std::move(stagedTb), &err)) {
      fprintf(stderr, "Error indexing --tb: %s\n", err.c_str());
      return 1;
    }
    const das::DasRtMoveTables tables(das::moveConfigFromHeaderFh(tbHdr));
    const auto partA = das::auditFhFrontier2PlyBellman(sample.keys, fhTb, ensemble, tables,
                                                       auditSlices, opts.margin, opts.maxP99OverPts,
                                                       opts.threads, opts.maxEmptyOverPts);
    if (!partA.ok) {
      fprintf(stderr, "Error running Part A audit: %s\n", partA.error.c_str());
      return 1;
    }
    for (const auto &sa : partA.slices) {
      const bool sliceCeilOk =
          std::isfinite(sa.boundaryEmptyPts)
          && std::isfinite(sa.tbEmptyPts)
          && sa.tbEmptyPts > 0.0
          && std::isfinite(sa.theoMaxPts)
          && sa.boundaryEmptyPts <= sa.theoMaxPts + 1e-2
          && sa.boundaryEmptyPts <= sa.tbEmptyPts + opts.maxEmptyOverPts + 1e-2;
      printf("  [L=%3d] n=%zu | bias=%+7.0f | MAE=%6.0f | p50=%+7.0f | p90=%+7.0f | p95=%+7.0f | "
             "p99=%+7.0f | min=%+7.0f | max=%+7.0f | rawB(0)=%8.0f (TB0=%8.0f+%.0f, theo<=%8.0f, "
             "ceil=%s)\n",
             sa.lineCount, sa.stats.count, sa.stats.bias, sa.stats.mae, sa.stats.p50, sa.stats.p90,
             sa.stats.p95, sa.stats.p99, sa.stats.minUnder, sa.stats.maxOver, sa.boundaryEmptyPts,
             sa.tbEmptyPts, opts.maxEmptyOverPts, sa.theoMaxPts, sliceCeilOk ? "PASS" : "FAIL");
    }
    printf("  [POOLED] n=%zu | bias=%+7.0f | MAE=%6.0f | p50=%+7.0f | p90=%+7.0f | p95=%+7.0f | "
           "p99=%+7.0f (limit<=%.0f) | min=%+7.0f | max=%+7.0f\n",
           partA.pooled.count, partA.pooled.bias, partA.pooled.mae, partA.pooled.p50,
           partA.pooled.p90, partA.pooled.p95, partA.pooled.p99, opts.maxP99OverPts,
           partA.pooled.minUnder, partA.pooled.maxOver);
    partAPassed = partA.tailPassed;
    ceilingPassed = partA.ceilingPassed;

    partBPassed =
        runPartBAndCanonical(ensemble, fhTb, valLabeled, valTiers, opts.margin, opts.threads);
  } else {
    const auto ceilLines = buildDefaultAuditSlices(stagedTb.minLines(), stagedTb.maxLines());
    const auto ceilRes = das::checkFhEmptyBoardCeiling(ensemble, stagedTb, ceilLines, opts.margin,
                                                       opts.maxEmptyOverPts);
    ceilingPassed = ceilRes.allPassed;
    printCeilingReport(ceilRes, opts.maxEmptyOverPts);
    partBPassed =
        runPartBAndCanonical(ensemble, stagedTb, valLabeled, valTiers, opts.margin, opts.threads);
  }

  const auto oodLines =
      buildOodLines(static_cast<int>(tbHdr.minLines), static_cast<int>(tbHdr.maxLines));
  const auto ood =
      das::checkFhOodMonotonicityGate(ensemble, oodLines, static_cast<int>(tbHdr.terminalLines),
                                      static_cast<das::RngMode>(tbHdr.rngMode));
  printOodGateReport(ood);

  const bool gatePassed = partAPassed && partBPassed && ceilingPassed && ood.allPassed;
  const double totalSec =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count();
  printf("\nGATE VERDICT: %s (OOD=%s, PartA_p99=%s, PartB=%s, Ceiling=%s) in %.1fs\n",
         gatePassed ? "PASS" : "FAIL", ood.allPassed ? "PASS" : "FAIL",
         ranPartA ? (partAPassed ? "PASS" : "FAIL") : "SKIP", partBPassed ? "PASS" : "FAIL",
         ceilingPassed ? "PASS" : "FAIL", totalSec);
  fflush(stdout);
  return gatePassed ? 0 : 2;
}
