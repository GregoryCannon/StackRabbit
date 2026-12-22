// Deterministic paired finite-horizon endgame shootout harness (L = startLine -> terminalLines).
//
// Generates a single shared set of stationary-prefix entry snapshots (seed + g * 1315423911ULL)
// and evaluates one or more endgame arms head-to-head on the exact same game prefixes and piece
// sequences, reporting unconditional paired mean NES points, paired SE / sigma vs baseline and
// winner, per-decade TB hit rates (hit200-209, hit210-219, hit220-229), reach220, surv220->230,
// d220, TRT, and ms/move.
//
// Maps at most one SRTBS001 tablebase at a time (calling adviseLineRangeDontNeed + clear before
// switching files) so 16 GB hosts and 64 GB cloud VMs never hold two multi-GB FH tablebases
// resident simultaneously. Supports --save-base-scores / --load-base-scores so multi-step training
// curricula run the baseline once and compare every checkpoint on exact paired differences.

#include "experimental/das_tablebase/cli_utils_20row.hpp"
#include "experimental/das_tablebase/eval_adapter.hpp"
#include "experimental/das_tablebase/nnue_20row.hpp"
#include "experimental/das_tablebase/rt_nn_boundary_20row.hpp"
#include "experimental/das_tablebase/spatial_net_20row.hpp"
#include "experimental/das_tablebase/tablebase_fh_20row.hpp"
#include "experimental/das_tablebase/tablebase_io_20row.hpp"
#include "experimental/das_tablebase/tbnn_precompute_adapter.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

#if defined(__APPLE__)
#include <sys/sysctl.h>
#elif defined(__linux__) || defined(__unix__)
#include <unistd.h>
#endif

namespace {

uint64_t detectHostRamBytes() noexcept {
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

inline constexpr char BASE_SCORES_MAGIC[8] = {'S', 'R', 'F', 'H', 'B', 'S', '0', '1'};

struct BaseScoresHeader {
  char magic[8];
  uint32_t version;
  uint32_t attempts;
  uint32_t nValid;
  uint32_t startLine;
  uint32_t terminalLines;
  uint32_t prefixLines;
  uint32_t outPly;
  uint32_t outTopK;
  uint32_t outPly3Trigger;
  uint32_t reserved0;
  uint64_t seed;
  double statMargin;
  double statEmptyVal;
  uint64_t snapsHash;
  char armLabel[64];
};
static_assert(sizeof(BaseScoresHeader) == 144, "BaseScoresHeader must be 144 bytes");

struct ArmSpec {
  std::string label;
  std::string fhTbPath;      // "none" for stationary-only baseline
  std::string fhNnPath;      // "none" when fhTbPath == "none" or TB-only
  std::string spatialNnPath; // Optional SRSPN001 triggered on whole-turn !anyTbGroundedForPiece[n]
  int fhMinLine = 200;
  double outMarginFh = 0.015;
  double spatialMarginFh = 0.0;
};

struct Snap {
  das::Board20 board = das::Board20::empty();
  int curP = 0;
  int nextP = 0;
  int dasCharge = das::DAS_MAX_CHARGE;
  int lines = 200;
  uint64_t rngState = 0ULL;
  bool valid = false;
};

struct ArmResult {
  std::string name;
  std::vector<double> scores;
  double mean = 0.0;
  double se = 0.0;
  double r220Pct = 0.0;
  double survPct = 0.0;
  double d220Mean = 0.0;
  double hit200Pct = 0.0;
  double hit210Pct = 0.0;
  double hit220Pct = 0.0;
  double trtPct = 0.0;
  double msPerMove = 0.0;
  double sec = 0.0;
  uint64_t moves200 = 0;
  uint64_t moves210 = 0;
  uint64_t moves220 = 0;
};

void printUsage(FILE *stream, const char *prog) {
  fprintf(stream,
          "Usage:\n"
          "  %s --stat-tb=SRTBV004 --stat-nn=SRNNV001 --arm=SPEC [--arm=SPEC ...] [options]\n"
          "  --arm=LABEL|FH_TB|FH_NN|FH_MIN_LINE|OUT_MARGIN_FH[|SPATIAL_NN|SPATIAL_MARGIN_FH]\n"
          "                          Repeatable arm spec (use FH_TB=none for stationary-only;\n"
          "                          optional 6th/7th fields bind an SRSPN001 spatial evaluator\n"
          "                          and its separate margin in FH_POINT_UNIT=36k units)\n"
          "  --spatial-k1=N          Spatial search tier: 0=1-ply, >0=k1-pruned 2-ply, -1=full 2-ply "
          "(default 0)\n"
          "  --stat-margin=F         Stationary out-margin (default 0.10)\n"
          "  --prefix-lines=N        Stationary warm-up lines before startLine (default 20)\n"
          "  --start-line=N          Nominal FH entry line after prefix (130..229, default 200)\n"
          "  --terminal-lines=N      Horizon cutoff line (131..230, default 230)\n"
          "  --games=N               Warm-up attempt count (default 1000)\n"
          "  --seed=U64              Disjoint shootout base seed (default 31000000)\n"
          "  --out-ply=1|2|3         Runtime out-of-TB lookahead ply (default 3)\n"
          "  --out-topk=N            Runtime 3-ply topK (default 6)\n"
          "  --out-ply3-mode=MODE    allout|always|risk (default allout)\n"
          "  --save-base-scores=PATH Save Arm 0 per-game scores + metadata for later paired runs\n"
          "  --load-base-scores=PATH Load cached baseline scores for paired vsBase comparison\n"
          "  --threads=N             Worker threads (default auto)\n",
          prog);
}

bool parseArmSpec(std::string_view raw, ArmSpec &out, std::string &errOut) {
  std::vector<std::string_view> parts;
  size_t pos = 0;
  while (true) {
    const size_t sep = raw.find('|', pos);
    if (sep == std::string_view::npos) {
      parts.push_back(raw.substr(pos));
      break;
    }
    parts.push_back(raw.substr(pos, sep - pos));
    pos = sep + 1;
  }
  if (parts.size() != 5U && parts.size() != 7U) {
    errOut = "expected 5 or 7 '|'-separated fields: "
             "LABEL|FH_TB|FH_NN|FH_MIN_LINE|OUT_MARGIN_FH[|SPATIAL_NN|SPATIAL_MARGIN_FH]";
    return false;
  }

  if (parts[0].empty() || parts[1].empty() || parts[2].empty()) {
    errOut = "LABEL, FH_TB, and FH_NN must be non-empty in --arm";
    return false;
  }
  out.label = std::string(parts[0]);
  out.fhTbPath = std::string(parts[1]);
  out.fhNnPath = std::string(parts[2]);
  if (!das::cli::parseStrictInt(parts[3], out.fhMinLine)
      || out.fhMinLine < 0
      || out.fhMinLine > das::FH_MAX_SUPPORTED_LINES) {
    errOut = "invalid FH_MIN_LINE in --arm";
    return false;
  }
  if (!das::cli::parseStrictNonNegDoubleOrInf(parts[4], out.outMarginFh)) {
    errOut = "invalid OUT_MARGIN_FH in --arm (expected finite >= 0 or 'inf')";
    return false;
  }
  out.spatialNnPath = "none";
  out.spatialMarginFh = 0.0;
  if (parts.size() == 7U) {
    if (parts[5].empty()) {
      errOut = "SPATIAL_NN must be non-empty (or 'none') in 7-field --arm";
      return false;
    }
    out.spatialNnPath = std::string(parts[5]);
    if (!das::cli::parseStrictDouble(parts[6], out.spatialMarginFh) || out.spatialMarginFh < 0.0) {
      errOut = "invalid SPATIAL_MARGIN_FH in --arm (expected finite >= 0)";
      return false;
    }
    if (out.spatialNnPath == "none" && out.spatialMarginFh != 0.0) {
      errOut = "SPATIAL_MARGIN_FH must be 0 when SPATIAL_NN is 'none'";
      return false;
    }
  }
  return true;
}

uint64_t hashSnapshots(const std::vector<Snap> &snaps) noexcept {
  uint64_t h =
      das::detail::splitmix64Mix(static_cast<uint64_t>(snaps.size()) ^ 0x5352464842533031ULL);
  auto mix = [&](uint64_t v) noexcept {
    h = das::detail::splitmix64Mix(h ^ (v + 0x9E3779B97F4A7C15ULL));
  };
  for (const Snap &s : snaps) {
    const uint64_t meta = (s.valid ? 1ULL : 0ULL)
                          | (static_cast<uint64_t>(static_cast<uint32_t>(s.curP)) << 1)
                          | (static_cast<uint64_t>(static_cast<uint32_t>(s.nextP)) << 8)
                          | (static_cast<uint64_t>(static_cast<uint32_t>(s.dasCharge)) << 16)
                          | (static_cast<uint64_t>(static_cast<uint32_t>(s.lines)) << 32);
    mix(meta);
    if (!s.valid) {
      continue;
    }
    mix(s.rngState);
    const uint16_t *rows = s.board.rows();
    for (int r = 0; r < das::BOARD_ROWS; r += 4) {
      const uint64_t packed = static_cast<uint64_t>(rows[r])
                              | (static_cast<uint64_t>(rows[r + 1]) << 16)
                              | (static_cast<uint64_t>(rows[r + 2]) << 32)
                              | (static_cast<uint64_t>(rows[r + 3]) << 48);
      mix(packed);
    }
  }
  return h;
}

std::pair<double, double> pairedDiff(const std::vector<double> &a, const std::vector<double> &b,
                                     const std::vector<Snap> &snaps) noexcept {
  double sum = 0.0;
  double sumSq = 0.0;
  int n = 0;
  for (size_t i = 0; i < snaps.size(); ++i) {
    if (!snaps[i].valid) {
      continue;
    }
    const double d = a[i] - b[i];
    sum += d;
    sumSq += d * d;
    ++n;
  }
  if (n <= 1) {
    return {0.0, 0.0};
  }
  const double mean = sum / static_cast<double>(n);
  const double var =
      std::max(0.0, (sumSq - static_cast<double>(n) * mean * mean) / static_cast<double>(n - 1));
  return {mean, std::sqrt(var / static_cast<double>(n))};
}

bool saveBaseScoresFile(const std::string &path, const BaseScoresHeader &hdr,
                        const std::vector<Snap> &snaps, const std::vector<double> &scores,
                        std::string &errOut) {
  std::vector<uint8_t> validMask(snaps.size(), 0U);
  for (size_t i = 0; i < snaps.size(); ++i) {
    validMask[i] = snaps[i].valid ? 1U : 0U;
  }
  return das::detail::writeFileAtomically(
      path,
      [&](std::ofstream &out, const std::string &tmpPath, std::string *err) {
        out.write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));
        out.write(reinterpret_cast<const char *>(validMask.data()),
                  static_cast<std::streamsize>(validMask.size()));
        out.write(reinterpret_cast<const char *>(scores.data()),
                  static_cast<std::streamsize>(scores.size() * sizeof(double)));
        if (!out.good()) {
          if (err != nullptr) {
            *err = "Write error while saving baseline scores: " + tmpPath;
          }
          return false;
        }
        return true;
      },
      "SRFHBS01", &errOut);
}

bool loadBaseScoresFile(const std::string &path, const BaseScoresHeader &expected,
                        const std::vector<Snap> &snaps, std::string &labelOut,
                        std::vector<double> &scoresOut, std::string &errOut) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    errOut = "Failed to open --load-base-scores file: " + path;
    return false;
  }
  BaseScoresHeader hdr{};
  in.read(reinterpret_cast<char *>(&hdr), sizeof(hdr));
  if (!in.good()) {
    errOut = "Failed reading --load-base-scores header: " + path;
    return false;
  }
  if (std::memcmp(hdr.magic, BASE_SCORES_MAGIC, sizeof(BASE_SCORES_MAGIC)) != 0
      || hdr.version != 1U) {
    errOut = "Invalid magic/version in --load-base-scores: " + path;
    return false;
  }
  if (hdr.attempts != expected.attempts
      || hdr.nValid != expected.nValid
      || hdr.startLine != expected.startLine
      || hdr.terminalLines != expected.terminalLines
      || hdr.prefixLines != expected.prefixLines
      || hdr.outPly != expected.outPly
      || hdr.outTopK != expected.outTopK
      || hdr.outPly3Trigger != expected.outPly3Trigger
      || hdr.reserved0 != 0U
      || hdr.seed != expected.seed
      || !std::isfinite(hdr.statMargin)
      || !(std::abs(hdr.statMargin - expected.statMargin) <= 1e-12)
      || !std::isfinite(hdr.statEmptyVal)
      || !(std::abs(hdr.statEmptyVal - expected.statEmptyVal) <= 1e-9)
      || hdr.snapsHash != expected.snapsHash) {
    errOut = "--load-base-scores metadata or prefix snapshots do not match current configuration";
    return false;
  }
  std::vector<uint8_t> validMask(snaps.size(), 0U);
  scoresOut.assign(snaps.size(), 0.0);
  in.read(reinterpret_cast<char *>(validMask.data()),
          static_cast<std::streamsize>(validMask.size()));
  in.read(reinterpret_cast<char *>(scoresOut.data()),
          static_cast<std::streamsize>(scoresOut.size() * sizeof(double)));
  if (!in.good() || in.peek() != std::char_traits<char>::eof()) {
    errOut = "Truncated or oversized payload in --load-base-scores: " + path;
    return false;
  }
  for (size_t i = 0; i < snaps.size(); ++i) {
    if (validMask[i] > 1U
        || (validMask[i] != 0U) != snaps[i].valid
        || !std::isfinite(scoresOut[i])) {
      errOut = "--load-base-scores payload invalid or disagrees with current prefix snapshots";
      return false;
    }
  }
  hdr.armLabel[sizeof(hdr.armLabel) - 1] = '\0';
  labelOut = std::string(hdr.armLabel);
  return true;
}

} // namespace

int main(int argc, char **argv) {
  das::pinAccelerateSingleThread();
  using namespace das::cli;

  std::string statTbPath;
  std::string statNnPath;
  std::string saveBaseScoresPath;
  std::string loadBaseScoresPath;
  std::vector<ArmSpec> arms;
  double statMargin = 0.10;
  int prefixLines = 20;
  int startLine = 200;
  int terminalLines = 230;
  int games = 1000;
  uint64_t seed = 31000000ULL;
  int outPly = 3;
  int outTopK = 6;
  int spatialK1 = 0;
  das::OutPly3Trigger ply3Trigger = das::OutPly3Trigger::AllOut;
  int threads = 0;
  std::unordered_set<std::string> seenFlags;

  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    if (arg == "-h" || arg == "--help") {
      printUsage(stdout, argv[0]);
      return 0;
    }
    std::string_view val;
    if (tryPrefix(arg, "--stat-tb=", val)) {
      if (!markUniqueFlag(seenFlags, "--stat-tb")
          || !parseNonEmptyPath(val, "--stat-tb", statTbPath)) {
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--stat-nn=", val)) {
      if (!markUniqueFlag(seenFlags, "--stat-nn")
          || !parseNonEmptyPath(val, "--stat-nn", statNnPath)) {
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--arm=", val)) {
      ArmSpec spec{};
      std::string aErr;
      if (!parseArmSpec(val, spec, aErr)) {
        fprintf(stderr, "Error: invalid --arm '%.*s': %s\n", static_cast<int>(val.size()),
                val.data(), aErr.c_str());
        return 1;
      }
      arms.push_back(std::move(spec));
      continue;
    }
    if (tryPrefix(arg, "--stat-margin=", val)) {
      if (!markUniqueFlag(seenFlags, "--stat-margin")) {
        return 1;
      }
      if (!parseStrictDouble(val, statMargin) || statMargin < 0.0) {
        fprintf(stderr, "Error: invalid --stat-margin (expected finite >= 0)\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--prefix-lines=", val)) {
      if (!markUniqueFlag(seenFlags, "--prefix-lines")) {
        return 1;
      }
      if (!parseStrictInt(val, prefixLines) || prefixLines < 1) {
        fprintf(stderr, "Error: invalid --prefix-lines (expected integer >= 1)\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--start-line=", val)) {
      if (!markUniqueFlag(seenFlags, "--start-line")) {
        return 1;
      }
      if (!parseStrictInt(val, startLine) || startLine < 130 || startLine > 229) {
        fprintf(stderr, "Error: invalid --start-line (expected 130..229 for L19-L28 gravity)\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--terminal-lines=", val)) {
      if (!markUniqueFlag(seenFlags, "--terminal-lines")) {
        return 1;
      }
      if (!parseStrictInt(val, terminalLines) || terminalLines < 131 || terminalLines > 230) {
        fprintf(stderr, "Error: invalid --terminal-lines (expected 131..230 for L19-L28)\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--games=", val)) {
      if (!markUniqueFlag(seenFlags, "--games")) {
        return 1;
      }
      if (!parseStrictInt(val, games) || games <= 0) {
        fprintf(stderr, "Error: invalid --games (expected positive integer)\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--seed=", val)) {
      if (!markUniqueFlag(seenFlags, "--seed")) {
        return 1;
      }
      if (!parseStrictInt(val, seed)) {
        fprintf(stderr, "Error: invalid --seed (expected uint64)\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--out-ply=", val)) {
      if (!markUniqueFlag(seenFlags, "--out-ply")) {
        return 1;
      }
      if (!parseStrictInt(val, outPly) || outPly < 1 || outPly > 3) {
        fprintf(stderr, "Error: invalid --out-ply (expected 1, 2, or 3)\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--out-topk=", val)) {
      if (!markUniqueFlag(seenFlags, "--out-topk")) {
        return 1;
      }
      if (!parseStrictInt(val, outTopK) || outTopK < 1 || outTopK > 64) {
        fprintf(stderr, "Error: invalid --out-topk (expected 1..64)\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--out-ply3-mode=", val)) {
      if (!markUniqueFlag(seenFlags, "--out-ply3-mode")) {
        return 1;
      }
      if (!das::parseOutPly3Trigger(val, ply3Trigger)) {
        fprintf(stderr, "Error: invalid --out-ply3-mode (expected allout, always, or risk)\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--save-base-scores=", val)) {
      if (!markUniqueFlag(seenFlags, "--save-base-scores")
          || !parseNonEmptyPath(val, "--save-base-scores", saveBaseScoresPath)) {
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--load-base-scores=", val)) {
      if (!markUniqueFlag(seenFlags, "--load-base-scores")
          || !parseNonEmptyPath(val, "--load-base-scores", loadBaseScoresPath)) {
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--spatial-k1=", val)) {
      if (!markUniqueFlag(seenFlags, "--spatial-k1")) {
        return 1;
      }
      if (!parseStrictInt(val, spatialK1) || spatialK1 < -1 || spatialK1 > 64) {
        fprintf(stderr, "Error: invalid --spatial-k1 (expected -1..64)\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--threads=", val)) {
      if (!markUniqueFlag(seenFlags, "--threads")) {
        return 1;
      }
      if (!parseStrictInt(val, threads) || threads < 0) {
        fprintf(stderr, "Error: invalid --threads (expected >= 0)\n");
        return 1;
      }
      continue;
    }
    fprintf(stderr, "Error: unknown arg '%.*s'\n", static_cast<int>(arg.size()), arg.data());
    return 1;
  }

  if (statTbPath.empty() || statNnPath.empty() || arms.empty()) {
    fprintf(stderr, "Error: --stat-tb, --stat-nn, and at least one --arm are required\n");
    return 1;
  }
  if (startLine >= terminalLines) {
    fprintf(stderr, "Error: --start-line (%d) must be < --terminal-lines (%d)\n", startLine,
            terminalLines);
    return 1;
  }
  if (outPly != 3
      && (seenFlags.count("--out-topk") != 0U || seenFlags.count("--out-ply3-mode") != 0U)) {
    fprintf(stderr, "Error: --out-topk and --out-ply3-mode require --out-ply=3\n");
    return 1;
  }
  if (!saveBaseScoresPath.empty() && !loadBaseScoresPath.empty()) {
    fprintf(stderr, "Error: --save-base-scores and --load-base-scores are mutually exclusive\n");
    return 1;
  }
  if (threads == 0) {
    threads = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
  }

  std::string err;
  das::MappedDasRtTablebase statMap;
  das::IndexedDasRtTablebase statTb;
  if (!statMap.open(statTbPath, &err, /*verifyRecords=*/false)
      || !das::detail::indexAndReleaseMappedPrefixTb(statMap, statTb, &err)) {
    fprintf(stderr, "Error loading --stat-tb: %s\n", err.c_str());
    return 1;
  }
  if (statTb.level() != 19) {
    fprintf(stderr, "Error: --stat-tb must be L19 (got L%d)\n", statTb.level());
    return 1;
  }
  das::TinyDasNet statNn;
  if (!statNn.loadForMode(statNnPath, das::PlayMode::NextBox, &err)) {
    fprintf(stderr, "Error loading --stat-nn: %s\n", err.c_str());
    return 1;
  }
  if (statNn.isFiniteHorizon()
      || statNn.rngMode != statTb.rngMode()
      || !das::nnLevelMatches(statNn, statTb.level())
      || !das::nnSupportsDasBuckets(statNn, statTb.numDasBuckets())) {
    fprintf(stderr, "Error: --stat-nn is incompatible with --stat-tb\n");
    return 1;
  }

  const int K = statTb.numDasBuckets();
  const das::RngMode rngMode = statTb.rngMode();
  const int rtFrames = static_cast<int>(statTb.header().reactionTimeFrames);
  const das::MoveSearchConfig moveCfg = das::moveConfigFromHeaderV4(statTb.header());
  const das::DasRtMoveTables tables(moveCfg);
  const double eStat = statTb.emptyBoardValue();
  if (!(eStat > 0.0) || !std::isfinite(eStat)) {
    fprintf(stderr, "Error: --stat-tb has non-positive or non-finite empty-board value\n");
    return 1;
  }

  // Pre-validate every arm's FH TB header + NNUE + optional SpatialNet20 compatibility upfront.
  std::vector<das::TinyDasNet> armNns(arms.size());
  std::vector<das::SpatialNet20> armSpatials(arms.size());
  bool anySpatialArm = false;
  for (size_t ai = 0; ai < arms.size(); ++ai) {
    const ArmSpec &spec = arms[ai];
    if (spec.fhTbPath == "none") {
      if (spec.fhNnPath != "none") {
        fprintf(stderr, "Error: arm '%s' has FH_TB=none so FH_NN must be 'none'\n",
                spec.label.c_str());
        return 1;
      }
      if (spec.spatialNnPath != "none") {
        anySpatialArm = true;
        if (!armSpatials[ai].load(spec.spatialNnPath, &err)) {
          fprintf(stderr, "Error loading arm '%s' SPATIAL NN: %s\n", spec.label.c_str(),
                  err.c_str());
          return 1;
        }
        if (!armSpatials[ai].isFiniteHorizon()
            || !armSpatials[ai].supportsDasK2()
            || K != 2
            || spec.fhMinLine < armSpatials[ai].minLines()
            || spec.fhMinLine >= armSpatials[ai].terminalLines()
            || armSpatials[ai].terminalLines() != terminalLines) {
          fprintf(stderr, "Error: arm '%s' standalone SPATIAL NN metadata incompatible\n",
                  spec.label.c_str());
          return 1;
        }
      }
      continue;
    }
    if (outPly == 3
        && ply3Trigger == das::OutPly3Trigger::Risk
        && spec.fhNnPath != "none"
        && !std::isfinite(spec.outMarginFh)) {
      fprintf(stderr, "Error: arm '%s' combines --out-ply3-mode=risk with OUT_MARGIN_FH=inf\n",
              spec.label.c_str());
      return 1;
    }
    das::MappedFhDasTablebase probeTb;
    if (!probeTb.open(spec.fhTbPath, &err, /*verifyKeys=*/false)) {
      fprintf(stderr, "Error loading arm '%s' FH TB: %s\n", spec.label.c_str(), err.c_str());
      return 1;
    }
    if (probeTb.levelBand() != 19
        || probeTb.rngMode() != rngMode
        || probeTb.numDasBuckets() != K
        || probeTb.terminalLines() != terminalLines
        || das::moveConfigFromHeaderFh(probeTb.header()) != moveCfg) {
      fprintf(stderr, "Error: arm '%s' FH TB metadata/move-config disagrees with --stat-tb\n",
              spec.label.c_str());
      return 1;
    }
    if (spec.fhMinLine < probeTb.minLines() || spec.fhMinLine > probeTb.maxLines()) {
      fprintf(stderr, "Error: arm '%s' fhMinLine=%d outside FH TB slice range [%d..%d]\n",
              spec.label.c_str(), spec.fhMinLine, probeTb.minLines(), probeTb.maxLines());
      return 1;
    }
    if (spec.fhNnPath != "none") {
      if (!armNns[ai].loadForMode(spec.fhNnPath, das::PlayMode::NextBox, &err)) {
        fprintf(stderr, "Error loading arm '%s' FH NN: %s\n", spec.label.c_str(), err.c_str());
        return 1;
      }
      if (armNns[ai].rngMode != rngMode
          || !das::nnLevelMatches(armNns[ai], 19)
          || !das::nnSupportsDasBuckets(armNns[ai], K)) {
        fprintf(stderr, "Error: arm '%s' FH NN is incompatible with FH TB\n", spec.label.c_str());
        return 1;
      }
    }
    if (spec.spatialNnPath != "none") {
      anySpatialArm = true;
      if (!armSpatials[ai].load(spec.spatialNnPath, &err)) {
        fprintf(stderr, "Error loading arm '%s' SPATIAL NN: %s\n", spec.label.c_str(), err.c_str());
        return 1;
      }
      if (!armSpatials[ai].isFiniteHorizon()
          || !armSpatials[ai].supportsDasK2()
          || K != 2
          || armSpatials[ai].minLines() > probeTb.minLines()
          || armSpatials[ai].terminalLines() != terminalLines) {
        fprintf(stderr, "Error: arm '%s' SPATIAL NN metadata incompatible with FH TB\n",
                spec.label.c_str());
        return 1;
      }
    }
  }
  if (seenFlags.count("--spatial-k1") != 0U && !anySpatialArm) {
    fprintf(stderr, "Error: --spatial-k1 requires at least one --arm with SPATIAL_NN != 'none'\n");
    return 1;
  }

  // Generate shared stationary-prefix entry snapshots deterministically (1T == MT).
  const auto tw0 = std::chrono::steady_clock::now();
  std::vector<Snap> snaps(static_cast<size_t>(games));
  {
    das::FhPrefixWarmupConfig20 pcfg{};
    pcfg.prefixLines = prefixLines;
    pcfg.emptyStartFrac = 0.0;
    pcfg.outMargin = statMargin;
    const das::StepDiscountTable20 disc =
        das::StepDiscountTable20::make(statTb.gamma(), statTb.discountMode());
    const auto transProb = das::detail::buildTransitionProbMatrix(rngMode);
    const int poolThreads = std::max(1, std::min(threads, games));
    das::detail::PersistentWorkerPool pool(poolThreads);
    std::atomic<int> nextG{0};
    pool.run([&](int /*tid*/) {
      auto ws = std::make_unique<das::RtDecisionWorkspace>();
      std::vector<std::array<uint16_t, das::BOARD_ROWS>> cellRows(
          das::RtDecisionWorkspace::MAX_CELLS);
      std::vector<int> bestBkt(das::RtDecisionWorkspace::MAX_CELLS, 0);
      std::vector<uint8_t> guidedOut(das::RtDecisionWorkspace::MAX_CELLS, 0U);
      das::detail::RtPrefixWarmupScratch scr{ws.get(), &cellRows, &bestBkt, &guidedOut};
      for (;;) {
        const int g = nextG.fetch_add(1, std::memory_order_relaxed);
        if (g >= games) {
          break;
        }
        das::Rng rng(seed + static_cast<uint64_t>(g) * 1315423911ULL);
        das::Board20 b = das::Board20::empty();
        int cp = rng.sampleOpeningPiece(rngMode);
        int np = rng.sampleNextPiece(rngMode, cp);
        int bkt = K - 1;
        int ov = 0;
        if (das::detail::runStationaryPrefixWarmupRt20(b, cp, np, bkt, rng, statTb, &statNn, tables,
                                                       disc, transProb, pcfg, scr, ov)) {
          const int entryL = startLine + ov;
          if (entryL < terminalLines) {
            snaps[static_cast<size_t>(g)] = {
                b, cp, np, das::dasBucketRepresentativeCharge(bkt, K), entryL, rng.state, true,
            };
          }
        }
      }
    });
  }

  int nValid = 0;
  for (const auto &s : snaps) {
    if (s.valid) {
      ++nValid;
    }
  }
  if (nValid <= 1) {
    fprintf(stderr, "Error: insufficient valid prefix snapshots (%d/%d)\n", nValid, games);
    return 1;
  }
  const double warmSec =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - tw0).count();

  BaseScoresHeader metaHdr{};
  std::memcpy(metaHdr.magic, BASE_SCORES_MAGIC, sizeof(BASE_SCORES_MAGIC));
  metaHdr.version = 1U;
  metaHdr.attempts = static_cast<uint32_t>(games);
  metaHdr.nValid = static_cast<uint32_t>(nValid);
  metaHdr.startLine = static_cast<uint32_t>(startLine);
  metaHdr.terminalLines = static_cast<uint32_t>(terminalLines);
  metaHdr.prefixLines = static_cast<uint32_t>(prefixLines);
  metaHdr.outPly = static_cast<uint32_t>(outPly);
  metaHdr.outTopK = static_cast<uint32_t>(outTopK);
  metaHdr.outPly3Trigger = static_cast<uint32_t>(ply3Trigger);
  metaHdr.reserved0 = 0U;
  metaHdr.seed = seed;
  metaHdr.statMargin = statMargin;
  metaHdr.statEmptyVal = eStat;
  metaHdr.snapsHash = hashSnapshots(snaps);

  std::string baseLabel;
  std::vector<double> baseScores;
  bool hasExternalBase = false;
  if (!loadBaseScoresPath.empty()) {
    if (!loadBaseScoresFile(loadBaseScoresPath, metaHdr, snaps, baseLabel, baseScores, err)) {
      fprintf(stderr, "Error: %s\n", err.c_str());
      return 1;
    }
    hasExternalBase = true;
  }

  printf("Paired L=%d->%d Shootout (seed=%llu, attempts=%d, valid=%d [%.1f%%], warmup=%.1fs, "
         "ply=%d[k=%d], rt=%d, K=%d, threads=%d",
         startLine, terminalLines, static_cast<unsigned long long>(seed), games, nValid,
         100.0 * static_cast<double>(nValid) / static_cast<double>(games), warmSec, outPly, outTopK,
         rtFrames, K, threads);
  if (anySpatialArm) {
    printf(", spatialK1=%d, VECLIB_MAXIMUM_THREADS=%s", spatialK1,
           std::getenv("VECLIB_MAXIMUM_THREADS") ? std::getenv("VECLIB_MAXIMUM_THREADS") : "unset");
  }
  printf(")\n");
  if (hasExternalBase) {
    double bSum = 0.0;
    for (size_t i = 0; i < snaps.size(); ++i) {
      if (snaps[i].valid) {
        bSum += baseScores[i];
      }
    }
    printf("Loaded cached baseline: '%s' (mean=%.0f, file=%s)\n", baseLabel.c_str(),
           bSum / static_cast<double>(nValid), loadBaseScoresPath.c_str());
  }
  printf("-----------------------------------------------------------------------------------------"
         "-------------------------------------------------------------------------\n");
  fflush(stdout);

  const int poolThreads = std::max(1, std::min(threads, games));
  das::detail::PersistentWorkerPool pool(poolThreads);

  const uint64_t hostRamBytes = detectHostRamBytes();
  const uint64_t statApproxBytes =
      statTb.size() * (static_cast<uint64_t>(statTb.valuesPerBoard()) * sizeof(float) + 48ULL);

  std::string loadedFhPath;
  das::IndexedFhDasTablebase loadedFhTb;
  bool loadedFhResident = false;
  bool loadedFhAdvised = false;
  std::vector<ArmResult> results;
  results.reserve(arms.size());

  struct alignas(128) GameSlot {
    das::Board20 board = das::Board20::empty();
    das::Rng rng{0ULL};
    int curP = 0;
    int nextP = 0;
    int dasCharge = das::DAS_MAX_CHARGE;
    int lines = 0;
    int step = 0;
    double score = 0.0;
    double sAt220 = -1.0;
    bool reached220 = false;
    bool alive = false;
  };
  std::vector<GameSlot> slots(static_cast<size_t>(games));
  std::vector<std::unique_ptr<das::RtDecisionWorkspace>> workerWs(static_cast<size_t>(poolThreads));
  for (int t = 0; t < poolThreads; ++t) {
    workerWs[static_cast<size_t>(t)] = std::make_unique<das::RtDecisionWorkspace>();
  }
  const das::BackendContexts bc = das::BackendContexts::make10Hz();

  for (size_t ai = 0; ai < arms.size(); ++ai) {
    const ArmSpec &spec = arms[ai];
    const das::IndexedFhDasTablebase *fhTbPtr = nullptr;
    if (spec.fhTbPath != "none") {
      if (spec.fhTbPath != loadedFhPath) {
        if (loadedFhTb.isLoaded()) {
          loadedFhTb.adviseLineRangeDontNeed(loadedFhTb.minLines(), loadedFhTb.maxLines());
          loadedFhTb.clear();
        }
        if (!loadedFhTb.open(spec.fhTbPath, &err)) {
          fprintf(stderr, "Error indexing arm '%s' FH TB: %s\n", spec.label.c_str(), err.c_str());
          return 1;
        }
        loadedFhPath = spec.fhTbPath;
        const uint64_t fhApproxBytes = loadedFhTb.size()
                                       * (static_cast<uint64_t>(loadedFhTb.numSlices())
                                              * static_cast<uint64_t>(loadedFhTb.valuesPerBoard())
                                              * sizeof(uint16_t)
                                          + 48ULL);
        loadedFhResident = (hostRamBytes > 0ULL)
                           && ((statApproxBytes + fhApproxBytes) <= (hostRamBytes * 2ULL) / 5ULL);
        loadedFhAdvised = false;
      }
      fhTbPtr = &loadedFhTb;
    }
    const das::TinyDasNet *fhNnPtr =
        (spec.fhNnPath != "none" && armNns[ai].isLoaded()) ? &armNns[ai] : nullptr;
    const das::SpatialNet20 *spatialPtr =
        (spec.spatialNnPath != "none" && armSpatials[ai].isLoaded()) ? &armSpatials[ai] : nullptr;

    const auto t0 = std::chrono::steady_clock::now();
    ArmResult res{};
    res.name = spec.label;
    res.scores.assign(static_cast<size_t>(games), 0.0);
    std::atomic<uint64_t> totMoves{0};
    std::atomic<uint64_t> m200{0}, h200{0}, m210{0}, h210{0}, m220{0}, h220{0};
    std::atomic<uint64_t> totTetLines{0}, totCleared{0};

    for (int g = 0; g < games; ++g) {
      const Snap &s = snaps[static_cast<size_t>(g)];
      GameSlot &gs = slots[static_cast<size_t>(g)];
      gs = GameSlot{};
      if (!s.valid) {
        continue;
      }
      gs.board = s.board;
      gs.rng = das::Rng(s.rngState);
      gs.curP = s.curP;
      gs.nextP = s.nextP;
      gs.dasCharge = s.dasCharge;
      gs.lines = s.lines;
      gs.step = 0;
      gs.score = 0.0;
      gs.reached220 = (s.lines >= 220);
      gs.sAt220 = gs.reached220 ? 0.0 : -1.0;
      gs.alive = true;
    }

    auto runBand = [&](int bandEnd, bool &anyAliveOut) {
      std::atomic<int> nextG{0};
      std::atomic<bool> anyAliveAfterBand{false};
      pool.run([&](int tid) {
        das::RtDecisionWorkspace &ws = *workerWs[static_cast<size_t>(tid)];
        das::TbNnPrecomputeOptions opts{};
        opts.reactionTime = rtFrames;
        opts.outMargin = statMargin;
        opts.outCfg.ply = outPly;
        opts.outCfg.topK = outTopK;
        opts.outCfg.ply3Trigger = ply3Trigger;
        opts.rngMode = rngMode;
        opts.gamma = statTb.gamma();
        opts.discountMode = statTb.discountMode();
        opts.stationaryLevel = false;

        uint64_t lMoves = 0;
        uint64_t lm200 = 0, lh200 = 0, lm210 = 0, lh210 = 0, lm220 = 0, lh220 = 0;
        uint64_t lTet = 0, lClr = 0;
        bool localAnyAlive = false;

        for (;;) {
          const int g = nextG.fetch_add(1, std::memory_order_relaxed);
          if (g >= games) {
            break;
          }
          GameSlot &gs = slots[static_cast<size_t>(g)];
          if (!gs.alive) {
            continue;
          }
          if (gs.lines >= bandEnd) {
            localAnyAlive = true;
            continue;
          }
          GameState st = das::board20ToGameState(gs.board, das::fhLevelAtLines18Start(gs.lines),
                                                 gs.lines, bc, AGGRO);
          while (gs.alive && gs.lines < bandEnd && gs.step < 2000 && gs.lines < terminalLines) {
            opts.dasCharge = gs.dasCharge;
            das::TbNnPrecomputeResult pr{};
            const bool useFh = (gs.lines >= spec.fhMinLine)
                               && ((fhTbPtr != nullptr && fhTbPtr->hasLineCount(gs.lines))
                                   || (fhTbPtr == nullptr
                                       && spatialPtr != nullptr
                                       && gs.lines >= spatialPtr->minLines()
                                       && gs.lines < spatialPtr->terminalLines()));
            if (useFh) {
              auto fopts = opts;
              fopts.outMargin = spec.outMarginFh;
              fopts.spatialMarginFh = spec.spatialMarginFh;
              fopts.spatialK1 = spatialK1;
              pr = das::chooseTbNnFhRtMove(
                  st, gs.curP, gs.nextP, fhTbPtr, fhNnPtr, eStat, tables, ws, fopts, bc,
                  static_cast<const das::IndexedFhDasTablebase *>(nullptr), spatialPtr);
            } else {
              pr = das::chooseTbNnRtMove(st, gs.curP, gs.nextP, &statTb, &statNn, tables, ws, opts,
                                         bc);
            }
            if (!pr.hasMove) {
              gs.alive = false;
              break;
            }
            ++lMoves;
            if (gs.lines >= 200 && gs.lines <= 209) {
              ++lm200;
              if (pr.chosenInTb) {
                ++lh200;
              }
            } else if (gs.lines >= 210 && gs.lines <= 219) {
              ++lm210;
              if (pr.chosenInTb) {
                ++lh210;
              }
            } else if (gs.lines >= 220 && gs.lines <= 229) {
              ++lm220;
              if (pr.chosenInTb) {
                ++lh220;
              }
            }
            const int lc = pr.linesCleared;
            gs.score += das::fhRewardAtLines18Start(gs.lines, lc);
            lClr += static_cast<uint64_t>(lc);
            if (lc == 4) {
              lTet += 4ULL;
            }
            st = pr.afterState;
            gs.board = pr.afterBoard;
            gs.lines = st.lines;
            gs.dasCharge = pr.dasChargeAfter;
            if (!gs.reached220 && gs.lines >= 220) {
              gs.reached220 = true;
              gs.sAt220 = gs.score;
            }
            gs.curP = gs.nextP;
            gs.nextP = gs.rng.sampleNextPiece(rngMode, gs.curP);
            ++gs.step;
            if (gs.lines >= terminalLines) {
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

        totMoves.fetch_add(lMoves, std::memory_order_relaxed);
        m200.fetch_add(lm200, std::memory_order_relaxed);
        h200.fetch_add(lh200, std::memory_order_relaxed);
        m210.fetch_add(lm210, std::memory_order_relaxed);
        h210.fetch_add(lh210, std::memory_order_relaxed);
        m220.fetch_add(lm220, std::memory_order_relaxed);
        h220.fetch_add(lh220, std::memory_order_relaxed);
        totCleared.fetch_add(lClr, std::memory_order_relaxed);
        totTetLines.fetch_add(lTet, std::memory_order_relaxed);
        if (localAnyAlive) {
          anyAliveAfterBand.store(true, std::memory_order_relaxed);
        }
      });
      anyAliveOut = anyAliveAfterBand.load(std::memory_order_relaxed);
    };

    if (fhTbPtr == nullptr || loadedFhResident) {
      if (fhTbPtr != nullptr && !loadedFhAdvised) {
        loadedFhTb.adviseLineRangeWillNeed(loadedFhTb.minLines(), loadedFhTb.maxLines());
        loadedFhAdvised = true;
      }
      bool unusedAlive = false;
      runBand(terminalLines, unusedAlive);
    } else {
      constexpr int BAND_WIDTH = 2;
      const int fhMin = loadedFhTb.minLines();
      const int fhMax = loadedFhTb.maxLines();
      const int activeFhMin = std::max({fhMin, spec.fhMinLine, startLine});
      int prefetchedHi = activeFhMin - 1;
      int prevEvictStart = activeFhMin;
      for (int bandStart = startLine; bandStart < terminalLines; bandStart += BAND_WIDTH) {
        const int bandEnd = std::min(terminalLines, bandStart + BAND_WIDTH);
        // 3-ply runtime lookahead touches at most +12 lines ahead of the active band.
        const int wantHi = std::min(fhMax, bandEnd + 11);
        if (wantHi >= activeFhMin && wantHi > prefetchedHi) {
          const int prefLo = std::max(activeFhMin, prefetchedHi + 1);
          loadedFhTb.adviseLineRangeWillNeed(prefLo, wantHi);
          prefetchedHi = wantHi;
        }
        bool anyAliveAfterBand = false;
        runBand(bandEnd, anyAliveAfterBand);
        if (bandEnd > prevEvictStart && prevEvictStart <= fhMax) {
          loadedFhTb.adviseSlicesDontNeedBefore(prevEvictStart, std::min(fhMax + 1, bandEnd));
          prevEvictStart = std::min(fhMax + 1, bandEnd);
        }
        if (!anyAliveAfterBand) {
          break;
        }
      }
      if (prevEvictStart <= fhMax) {
        loadedFhTb.adviseSlicesDontNeedBefore(prevEvictStart, fhMax + 1);
      }
    }

    int r220 = 0;
    int s230 = 0;
    double sum = 0.0;
    double sumSq = 0.0;
    double sumD220 = 0.0;
    for (int g = 0; g < games; ++g) {
      if (!snaps[static_cast<size_t>(g)].valid) {
        continue;
      }
      const GameSlot &gs = slots[static_cast<size_t>(g)];
      res.scores[static_cast<size_t>(g)] = gs.score;
      sum += gs.score;
      sumSq += gs.score * gs.score;
      if (gs.reached220) {
        ++r220;
        sumD220 += (gs.score - gs.sAt220);
        if (gs.lines >= terminalLines) {
          ++s230;
        }
      }
    }
    res.sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    res.mean = sum / static_cast<double>(nValid);
    const double var = std::max(0.0, (sumSq - static_cast<double>(nValid) * res.mean * res.mean)
                                         / static_cast<double>(nValid - 1));
    res.se = std::sqrt(var / static_cast<double>(nValid));
    res.r220Pct = 100.0 * static_cast<double>(r220) / static_cast<double>(nValid);
    res.survPct = r220 > 0 ? (100.0 * static_cast<double>(s230) / static_cast<double>(r220)) : 0.0;
    res.d220Mean = r220 > 0 ? (sumD220 / static_cast<double>(r220)) : 0.0;
    res.moves200 = m200.load();
    res.moves210 = m210.load();
    res.moves220 = m220.load();
    res.hit200Pct =
        res.moves200 > 0
            ? (100.0 * static_cast<double>(h200.load()) / static_cast<double>(res.moves200))
            : 0.0;
    res.hit210Pct =
        res.moves210 > 0
            ? (100.0 * static_cast<double>(h210.load()) / static_cast<double>(res.moves210))
            : 0.0;
    res.hit220Pct =
        res.moves220 > 0
            ? (100.0 * static_cast<double>(h220.load()) / static_cast<double>(res.moves220))
            : 0.0;
    res.trtPct = totCleared.load() > 0 ? (100.0
                                          * static_cast<double>(totTetLines.load())
                                          / static_cast<double>(totCleared.load()))
                                       : 0.0;
    const uint64_t tm = totMoves.load();
    res.msPerMove =
        tm > 0 ? (1000.0 * res.sec * static_cast<double>(poolThreads) / static_cast<double>(tm))
               : 0.0;

    if (ai == 0 && !saveBaseScoresPath.empty()) {
      std::memset(metaHdr.armLabel, 0, sizeof(metaHdr.armLabel));
      const size_t copyLen = std::min(res.name.size(), sizeof(metaHdr.armLabel) - 1);
      std::memcpy(metaHdr.armLabel, res.name.data(), copyLen);
      if (!saveBaseScoresFile(saveBaseScoresPath, metaHdr, snaps, res.scores, err)) {
        fprintf(stderr, "Error: %s\n", err.c_str());
        return 1;
      }
    }

    const std::vector<double> *refScores = nullptr;
    if (hasExternalBase) {
      refScores = &baseScores;
    } else if (!results.empty()) {
      refScores = &results[0].scores;
    }
    std::pair<double, double> vsBase{0.0, 0.0};
    if (refScores != nullptr) {
      vsBase = pairedDiff(res.scores, *refScores, snaps);
    }
    const double zBase = (vsBase.second > 0.0) ? (vsBase.first / vsBase.second) : 0.0;

    printf("%-28s | mean=%7.0f +/-%4.0f | vsBase=%+6.0f +/-%4.0f (%+5.2fsig) | "
           "hit200=%5.1f%% hit210=%5.1f%% hit220=%5.1f%% | r220=%5.1f%% surv=%5.1f%% "
           "d220=%+6.0f | TRT=%4.1f%% | %.2fms | %.1fs\n",
           res.name.c_str(), res.mean, res.se, vsBase.first, vsBase.second, zBase, res.hit200Pct,
           res.hit210Pct, res.hit220Pct, res.r220Pct, res.survPct, res.d220Mean, res.trtPct,
           res.msPerMove, res.sec);
    fflush(stdout);
    results.push_back(std::move(res));
  }

  if (loadedFhTb.isLoaded()) {
    loadedFhTb.adviseLineRangeDontNeed(loadedFhTb.minLines(), loadedFhTb.maxLines());
    loadedFhTb.clear();
  }

  if (results.size() >= 2U) {
    size_t bestIdx = 0;
    for (size_t i = 1; i < results.size(); ++i) {
      if (results[i].mean > results[bestIdx].mean) {
        bestIdx = i;
      }
    }
    printf("\n=== Exact Paired Comparison vs #1 Winner: %s (mean=%.0f, nValid=%d) ===\n",
           results[bestIdx].name.c_str(), results[bestIdx].mean, nValid);
    for (size_t i = 0; i < results.size(); ++i) {
      const auto diff = pairedDiff(results[i].scores, results[bestIdx].scores, snaps);
      const double z = (diff.second > 0.0) ? (diff.first / diff.second) : 0.0;
      printf("  %-28s | mean=%7.0f | vsBest=%+6.0f +/-%4.0f (%+5.2f sigma)\n",
             results[i].name.c_str(), results[i].mean, diff.first, diff.second, z);
    }
  }
  return 0;
}
