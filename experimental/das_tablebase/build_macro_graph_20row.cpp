// build_macro_graph_20row.cpp — Policy-Closed MDP Macro-Graph Builder & Live Verifier.
//
// Modes:
//   --mode=discover  Discover dual Opt 1 (allOut) + Opt 2 (competitive double-miss) macro edges
//                    over a sorted core state set, deduplicating post-2-piece b'' into SRMAC002.
//   --mode=rollout   Run one additive M = 7 (1 x 7 stratified over n2) rollout pass
//                    for all macro nodes in SRMAC002 -> SRMRO002, with time-based resumable
//                    checkpointing and graceful SIGINT/SIGTERM partial persistence.
//   --mode=verify    Run live executable Closed-MDP verification (stationary discounted EMPTY
//                    return vs E[V_closed(0)] + paired full19 230-line NES gameplay) using the
//                    exact solved TB policy on core moves and live rollout policy on exits.

#include "cli_utils_20row.hpp"
#include "nb_macro_rollout.hpp"
#include "nnue_20row.hpp"
#include "solver_20row.hpp"
#include "tablebase_io_20row.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <vector>

#ifndef _WIN32
#include <signal.h>
#endif

namespace {

std::atomic<bool> gStopRequested{false};
static_assert(std::atomic<bool>::is_always_lock_free,
              "std::atomic<bool> must be lock-free for async-signal-safe interruption");

#ifndef _WIN32
extern "C" void dasMacroHandleStopSignal(int /*signum*/) {
  gStopRequested.store(true, std::memory_order_relaxed);
}

class ScopedStopSignalHandler {
public:
  ScopedStopSignalHandler() {
    gStopRequested.store(false, std::memory_order_relaxed);
    struct sigaction sa{};
    sa.sa_handler = dasMacroHandleStopSignal;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = SA_RESTART;
    if (sigaction(SIGINT, nullptr, &prevInt_) == 0 && prevInt_.sa_handler != SIG_IGN) {
      if (sigaction(SIGINT, &sa, &prevInt_) == 0) {
        installedInt_ = true;
      }
    }
    if (sigaction(SIGTERM, nullptr, &prevTerm_) == 0 && prevTerm_.sa_handler != SIG_IGN) {
      if (sigaction(SIGTERM, &sa, &prevTerm_) == 0) {
        installedTerm_ = true;
      }
    }
  }

  ~ScopedStopSignalHandler() { restore(); }

  void restore() {
    if (installedInt_) {
      sigaction(SIGINT, &prevInt_, nullptr);
      installedInt_ = false;
    }
    if (installedTerm_) {
      sigaction(SIGTERM, &prevTerm_, nullptr);
      installedTerm_ = false;
    }
  }

  ScopedStopSignalHandler(const ScopedStopSignalHandler &) = delete;
  ScopedStopSignalHandler &operator=(const ScopedStopSignalHandler &) = delete;

private:
  struct sigaction prevInt_{};
  struct sigaction prevTerm_{};
  bool installedInt_ = false;
  bool installedTerm_ = false;
};
#else
class ScopedStopSignalHandler {
public:
  ScopedStopSignalHandler() { gStopRequested.store(false, std::memory_order_relaxed); }
  void restore() {}
};
#endif

void printUsage(FILE *stream, const char *prog) {
  fprintf(
      stream,
      "Usage: %s --mode=discover|rollout|verify [options]\n"
      "Common options:\n"
      "  --states=PATH            Sorted core state set (SRSTV002 or SRTBV003)\n"
      "  --guide-nn=PATH          Stationary NB guide NNUE (SRNNV001)\n"
      "  --threads=N              Worker threads (default auto)\n"
      "Discover options (--mode=discover):\n"
      "  --out=PATH               Output SRMAC002 macro-graph path\n"
      "  --level=19|18            Stationary level (default 19)\n"
      "  --input-speed=10hz|30hz  Input speed (default inherited from --guide-nn)\n"
      "  --rng=nes|uniform        RNG mode (default nes)\n"
      "  --gamma=F                Discount factor for NN 2-ply ranking (default 0.975)\n"
      "  --discount-mode=line|piece (default line)\n"
      "  --beam=N                 Beam width for 2-ply NN exit selection (1..16, default 3)\n"
      "  --include-opt2=0|1       Emit Opt 2 competitive double-miss edges (default 1)\n"
      "  --opt2-min-gain=F        Min 2-ply NN gain over core to emit Opt 2 edge (default 0.0)\n"
      "  --max-boards=N           Optional prefix cap for 1%% timing probes (0 = all; skips save)\n"
      "Rollout options (--mode=rollout):\n"
      "  --graph=PATH             Input SRMAC002 macro-graph path\n"
      "  --out=PATH               Output SRMRO002 additive M = 7 rollout layer path\n"
      "  --pass-seed=U64          Unique seed for this M = 7 pass (default 1000001)\n"
      "  --h-max=N                Max rollout pieces before timeout (1..100, default 80)\n"
      "  --beam=N                 Clean-board beam width (1..16, default 3)\n"
      "  --crisis-beam=N          Optional crisis beam width (0 = disabled; > --beam up to 999,\n"
      "                           >= MAX_PLACEMENTS expands full 2-ply on holes>0 or "
      "H>=crisis-min-h)\n"
      "  --crisis-min-h=N         Height threshold for adaptive crisis beam (0..20, default 12)\n"
      "  --force-snap=0|1         Force immediate ply-1 snap into core (default 0 = NoSnap)\n"
      "  --gamma=F                Discount factor (default inherited from --graph)\n"
      "  --discount-mode=line|piece (default inherited from --graph)\n"
      "  --checkpoint-secs=N      Flush <out>.partial every N seconds (default 600)\n"
      "  --resume=0|1             Resume from matching <out>.partial if present (default 1)\n"
      "  --max-nodes=N            Optional prefix cap for 1%% timing probes (0 = all; skips save)\n"
      "Verify options (--mode=verify):\n"
      "  --tb=PATH                Solved Closed-MDP SRTBV003 tablebase\n"
      "  --graph=PATH             SRMAC002 macro-graph\n"
      "  --rollouts=P0[,P1,...]   SRMRO002 rollout layers used by the solved TB\n"
      "  --macro-allout-only=0|1  Match solver Opt 1 (1) vs Opt 2 (0) mode (default 1)\n"
      "  --macro-margin=F         Match solver --macro-margin (default 0.0)\n"
      "  --h-max=N                Override check (default inherited from --rollouts)\n"
      "  --beam=N                 Override check (default inherited from --rollouts)\n"
      "  --crisis-beam=N          Override check (default inherited from --rollouts)\n"
      "  --crisis-min-h=N         Override check (default inherited from --rollouts)\n"
      "  --force-snap=0|1         Override check (default inherited from --rollouts)\n"
      "  --games=N                Live stationary EMPTY MC games (default 1000, 0 = skip)\n"
      "  --full19-games=N         Live 230-line full19 games (default 200 on L19, 0 = skip)\n"
      "  --seed=U64               Base RNG seed (default 30000000)\n",
      prog);
}

bool validateModeFlags(const std::string &mode, const std::unordered_set<std::string> &seenFlags,
                       const std::unordered_set<std::string> &allowed) {
  for (const std::string &flag : seenFlags) {
    if (allowed.count(flag) == 0) {
      fprintf(stderr, "Error: flag %s is not valid for --mode=%s\n", flag.c_str(), mode.c_str());
      return false;
    }
  }
  return true;
}

} // namespace

int main(int argc, char **argv) {
  using namespace das::cli;

  std::string mode;
  std::string statesPath;
  std::string guideNnPath;
  std::string graphPath;
  std::string outPath;
  std::string tbPath;
  std::vector<std::string> rolloutPaths;

  int level = 19;
  bool hasInputSpeed = false;
  das::InputSpeed cliInputSpeed = das::InputSpeed::Hz30;
  das::RngMode rngMode = das::RngMode::Nes;
  bool hasGamma = false;
  double gamma = 0.975;
  bool hasDiscountMode = false;
  das::DiscountMode discountMode = das::DiscountMode::PerLine;
  bool hasBeam = false;
  int beamWidth = 3;
  bool hasCrisisBeam = false;
  int crisisBeam = 0;
  bool hasCrisisMinH = false;
  int crisisMinH = 12;
  bool includeOpt2 = true;
  double opt2MinGain = 0.0;
  uint64_t maxBoards = 0;

  uint64_t passSeed = 1000001ULL;
  bool hasHMax = false;
  int hMax = 80;
  bool hasForceSnap = false;
  bool forceSnap = false;
  int checkpointSecs = 600;
  bool resumePartial = true;
  uint64_t maxNodes = 0;

  bool macroAllOutOnly = true;
  double macroMargin = 0.0;
  int verifyMcGames = 1000;
  bool hasFull19Games = false;
  int verifyFull19Games = 200;
  uint64_t verifySeed = 30000000ULL;

  int numThreads = 0;
  std::unordered_set<std::string> seenFlags;

  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    if (arg == "-h" || arg == "--help") {
      printUsage(stdout, argv[0]);
      return 0;
    }
    std::string_view val;
    if (tryPrefix(arg, "--mode=", val)) {
      if (!markUniqueFlag(seenFlags, "--mode"))
        return 1;
      mode = std::string(val);
      continue;
    }
    if (tryPrefix(arg, "--states=", val)) {
      if (!markUniqueFlag(seenFlags, "--states") || !parseNonEmptyPath(val, "--states", statesPath))
        return 1;
      continue;
    }
    if (tryPrefix(arg, "--guide-nn=", val)) {
      if (!markUniqueFlag(seenFlags, "--guide-nn")
          || !parseNonEmptyPath(val, "--guide-nn", guideNnPath))
        return 1;
      continue;
    }
    if (tryPrefix(arg, "--graph=", val)) {
      if (!markUniqueFlag(seenFlags, "--graph") || !parseNonEmptyPath(val, "--graph", graphPath))
        return 1;
      continue;
    }
    if (tryPrefix(arg, "--out=", val)) {
      if (!markUniqueFlag(seenFlags, "--out") || !parseNonEmptyPath(val, "--out", outPath))
        return 1;
      continue;
    }
    if (tryPrefix(arg, "--tb=", val)) {
      if (!markUniqueFlag(seenFlags, "--tb") || !parseNonEmptyPath(val, "--tb", tbPath))
        return 1;
      continue;
    }
    if (tryPrefix(arg, "--rollouts=", val)) {
      if (!markUniqueFlag(seenFlags, "--rollouts")
          || !parseCommaPathList(val, "--rollouts", das::macro::MACRO_MAX_ROLLOUT_LAYERS,
                                 rolloutPaths))
        return 1;
      continue;
    }
    if (tryPrefix(arg, "--level=", val)) {
      if (!markUniqueFlag(seenFlags, "--level")
          || !parseStrictInt(val, level)
          || (level != 18 && level != 19)) {
        fprintf(stderr, "Error: invalid --level (expected 18 or 19)\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--input-speed=", val)) {
      if (!markUniqueFlag(seenFlags, "--input-speed") || !parseInputSpeed(val, cliInputSpeed)) {
        fprintf(stderr, "Error: invalid --input-speed (expected 10hz or 30hz)\n");
        return 1;
      }
      hasInputSpeed = true;
      continue;
    }
    if (tryPrefix(arg, "--rng=", val)) {
      if (!markUniqueFlag(seenFlags, "--rng") || !das::parseRngMode(val, rngMode)) {
        fprintf(stderr, "Error: invalid --rng (expected nes or uniform)\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--gamma=", val)) {
      if (!markUniqueFlag(seenFlags, "--gamma")
          || !parseStrictDouble(val, gamma)
          || gamma <= 0.0
          || gamma > 1.0) {
        fprintf(stderr, "Error: invalid --gamma (expected in (0, 1])\n");
        return 1;
      }
      hasGamma = true;
      continue;
    }
    if (tryPrefix(arg, "--discount-mode=", val)) {
      if (!markUniqueFlag(seenFlags, "--discount-mode")
          || !das::parseDiscountMode(val, discountMode)) {
        fprintf(stderr, "Error: invalid --discount-mode (expected line or piece)\n");
        return 1;
      }
      hasDiscountMode = true;
      continue;
    }
    if (tryPrefix(arg, "--beam=", val)) {
      if (!markUniqueFlag(seenFlags, "--beam")
          || !parseStrictInt(val, beamWidth)
          || beamWidth < 1
          || beamWidth > das::macro::MACRO_MAX_BEAM_WIDTH) {
        fprintf(stderr, "Error: invalid --beam (expected 1..%d)\n",
                das::macro::MACRO_MAX_BEAM_WIDTH);
        return 1;
      }
      hasBeam = true;
      continue;
    }
    if (tryPrefix(arg, "--crisis-beam=", val)) {
      if (!markUniqueFlag(seenFlags, "--crisis-beam")
          || !parseStrictInt(val, crisisBeam)
          || crisisBeam < 0
          || crisisBeam > das::macro::MACRO_MAX_CRISIS_BEAM) {
        fprintf(stderr, "Error: invalid --crisis-beam (expected 0 or > --beam up to %d)\n",
                das::macro::MACRO_MAX_CRISIS_BEAM);
        return 1;
      }
      hasCrisisBeam = true;
      continue;
    }
    if (tryPrefix(arg, "--crisis-min-h=", val)) {
      if (!markUniqueFlag(seenFlags, "--crisis-min-h")
          || !parseStrictInt(val, crisisMinH)
          || crisisMinH < 0
          || crisisMinH > das::BOARD_ROWS) {
        fprintf(stderr, "Error: invalid --crisis-min-h (expected 0..%d)\n", das::BOARD_ROWS);
        return 1;
      }
      hasCrisisMinH = true;
      continue;
    }
    if (tryPrefix(arg, "--include-opt2=", val)) {
      if (!markUniqueFlag(seenFlags, "--include-opt2") || !parseStrictBool01(val, includeOpt2)) {
        fprintf(stderr, "Error: invalid --include-opt2 (expected 0 or 1)\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--opt2-min-gain=", val)) {
      if (!markUniqueFlag(seenFlags, "--opt2-min-gain")
          || !parseStrictDouble(val, opt2MinGain)
          || opt2MinGain < 0.0) {
        fprintf(stderr, "Error: invalid --opt2-min-gain (expected >= 0)\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--max-boards=", val)) {
      if (!markUniqueFlag(seenFlags, "--max-boards") || !parseStrictInt(val, maxBoards)) {
        fprintf(stderr, "Error: invalid --max-boards\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--pass-seed=", val)) {
      if (!markUniqueFlag(seenFlags, "--pass-seed") || !parseStrictInt(val, passSeed)) {
        fprintf(stderr, "Error: invalid --pass-seed\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--h-max=", val)) {
      if (!markUniqueFlag(seenFlags, "--h-max")
          || !parseStrictInt(val, hMax)
          || hMax < 1
          || hMax > das::macro::MACRO_MAX_HMAX) {
        fprintf(stderr, "Error: invalid --h-max (expected 1..%d)\n", das::macro::MACRO_MAX_HMAX);
        return 1;
      }
      hasHMax = true;
      continue;
    }
    if (tryPrefix(arg, "--force-snap=", val)) {
      if (!markUniqueFlag(seenFlags, "--force-snap") || !parseStrictBool01(val, forceSnap)) {
        fprintf(stderr, "Error: invalid --force-snap (expected 0 or 1)\n");
        return 1;
      }
      hasForceSnap = true;
      continue;
    }
    if (tryPrefix(arg, "--checkpoint-secs=", val)) {
      if (!markUniqueFlag(seenFlags, "--checkpoint-secs")
          || !parseStrictInt(val, checkpointSecs)
          || checkpointSecs <= 0) {
        fprintf(stderr, "Error: invalid --checkpoint-secs (expected > 0)\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--resume=", val)) {
      if (!markUniqueFlag(seenFlags, "--resume") || !parseStrictBool01(val, resumePartial)) {
        fprintf(stderr, "Error: invalid --resume (expected 0 or 1)\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--max-nodes=", val)) {
      if (!markUniqueFlag(seenFlags, "--max-nodes") || !parseStrictInt(val, maxNodes)) {
        fprintf(stderr, "Error: invalid --max-nodes\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--macro-allout-only=", val)) {
      if (!markUniqueFlag(seenFlags, "--macro-allout-only")
          || !parseStrictBool01(val, macroAllOutOnly)) {
        fprintf(stderr, "Error: invalid --macro-allout-only (expected 0 or 1)\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--macro-margin=", val)) {
      if (!markUniqueFlag(seenFlags, "--macro-margin")
          || !parseStrictDouble(val, macroMargin)
          || macroMargin < 0.0) {
        fprintf(stderr, "Error: invalid --macro-margin (expected >= 0)\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--games=", val)) {
      if (!markUniqueFlag(seenFlags, "--games")
          || !parseStrictInt(val, verifyMcGames)
          || verifyMcGames < 0) {
        fprintf(stderr, "Error: invalid --games (expected >= 0)\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--full19-games=", val)) {
      if (!markUniqueFlag(seenFlags, "--full19-games")
          || !parseStrictInt(val, verifyFull19Games)
          || verifyFull19Games < 0) {
        fprintf(stderr, "Error: invalid --full19-games (expected >= 0)\n");
        return 1;
      }
      hasFull19Games = true;
      continue;
    }
    if (tryPrefix(arg, "--seed=", val)) {
      if (!markUniqueFlag(seenFlags, "--seed") || !parseStrictInt(val, verifySeed)) {
        fprintf(stderr, "Error: invalid --seed\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--threads=", val)) {
      if (!markUniqueFlag(seenFlags, "--threads")
          || !parseStrictInt(val, numThreads)
          || numThreads < 0) {
        fprintf(stderr, "Error: invalid --threads (expected >= 0)\n");
        return 1;
      }
      continue;
    }
    fprintf(stderr, "Error: unknown arg '%.*s'\n", static_cast<int>(arg.size()), arg.data());
    return 1;
  }

  if (mode == "discover") {
    const std::unordered_set<std::string> allowed = {
        "--mode",  "--states",       "--guide-nn",      "--threads",   "--out",
        "--level", "--input-speed",  "--rng",           "--gamma",     "--discount-mode",
        "--beam",  "--include-opt2", "--opt2-min-gain", "--max-boards"};
    if (!validateModeFlags(mode, seenFlags, allowed)) {
      return 1;
    }
  } else if (mode == "rollout") {
    const std::unordered_set<std::string> allowed = {
        "--mode",         "--states",     "--guide-nn", "--threads",       "--graph",
        "--out",          "--pass-seed",  "--h-max",    "--beam",          "--crisis-beam",
        "--crisis-min-h", "--force-snap", "--gamma",    "--discount-mode", "--checkpoint-secs",
        "--resume",       "--max-nodes"};
    if (!validateModeFlags(mode, seenFlags, allowed)) {
      return 1;
    }
  } else if (mode == "verify") {
    const std::unordered_set<std::string> allowed = {
        "--mode",         "--states",      "--guide-nn",          "--threads",      "--tb",
        "--graph",        "--rollouts",    "--macro-allout-only", "--macro-margin", "--h-max",
        "--beam",         "--crisis-beam", "--crisis-min-h",      "--force-snap",   "--games",
        "--full19-games", "--seed"};
    if (!validateModeFlags(mode, seenFlags, allowed)) {
      return 1;
    }
  } else {
    fprintf(stderr, "Error: --mode=discover|rollout|verify is required\n");
    return 1;
  }

  if (mode == "rollout") {
    if (hasCrisisBeam && crisisBeam > 0 && crisisBeam <= beamWidth) {
      fprintf(stderr, "Error: --crisis-beam=%d must be 0 (disabled) or > --beam=%d\n", crisisBeam,
              beamWidth);
      return 1;
    }
    if (hasCrisisMinH && crisisBeam <= beamWidth) {
      fprintf(stderr, "Error: --crisis-min-h requires --crisis-beam > --beam\n");
      return 1;
    }
  }
  if (statesPath.empty() || guideNnPath.empty()) {
    fprintf(stderr, "Error: --states and --guide-nn are required\n");
    return 1;
  }
  if (numThreads == 0) {
    numThreads = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
  }

  std::string err;
  std::vector<das::BoardKey> coreKeys;
  if (!das::loadInputBoardKeysAnyFormat(statesPath, coreKeys, &err)) {
    fprintf(stderr, "Error loading --states: %s\n", err.c_str());
    return 1;
  }

  das::TinyDasNet guideNn;
  if (!guideNn.loadForMode(guideNnPath, das::PlayMode::NextBox, &err)) {
    fprintf(stderr, "Error loading --guide-nn: %s\n", err.c_str());
    return 1;
  }
  if (guideNn.isFiniteHorizon()) {
    fprintf(stderr, "Error: --guide-nn must be a stationary SRNNV001 network\n");
    return 1;
  }
  const uint64_t guideNnHash = das::macro::computeFileHash64(guideNnPath, &err);
  if (!err.empty()) {
    fprintf(stderr, "Error hashing --guide-nn: %s\n", err.c_str());
    return 1;
  }

  ScopedStopSignalHandler stopGuard;

  // =========================================================================
  // MODE 1: DISCOVER (SRMAC002)
  // =========================================================================
  if (mode == "discover") {
    if (outPath.empty()) {
      fprintf(stderr, "Error: --out is required for --mode=discover\n");
      return 1;
    }
    if (das::detail::isSameFilePath(statesPath, outPath)
        || das::detail::isSameFilePath(guideNnPath, outPath)) {
      fprintf(stderr, "Error: --out must not alias --states or --guide-nn\n");
      return 1;
    }
    const das::InputSpeed speed = hasInputSpeed ? cliInputSpeed : guideNn.inputSpeed;
    if (guideNn.inputSpeed != speed) {
      fprintf(stderr, "Error: --guide-nn inputSpeed (%s) != --input-speed (%s)\n",
              das::inputSpeedName(guideNn.inputSpeed), das::inputSpeedName(speed));
      return 1;
    }
    if (guideNn.rngMode != rngMode) {
      fprintf(stderr, "Error: --guide-nn rng (%s) != --rng (%s)\n",
              das::rngModeName(guideNn.rngMode), das::rngModeName(rngMode));
      return 1;
    }
    if (!das::nnLevelMatches(guideNn, level)) {
      fprintf(stderr, "Error: --guide-nn level (%u) != --level (%d)\n",
              static_cast<unsigned>(guideNn.trainedLevel), level);
      return 1;
    }

    const size_t scanCount = (maxBoards > 0 && maxBoards < coreKeys.size())
                                 ? static_cast<size_t>(maxBoards)
                                 : coreKeys.size();
    printf("Discovering SRMAC002: core=%zu (scan=%zu) level=%d speed=%s rng=%s gamma=%.5f [%s] "
           "beam=%d opt2=%s(minGain=%.4f) threads=%d\n",
           coreKeys.size(), scanCount, level, das::inputSpeedName(speed), das::rngModeName(rngMode),
           gamma, das::discountModeName(discountMode), beamWidth, includeOpt2 ? "on" : "off",
           opt2MinGain, numThreads);
    fflush(stdout);

    const auto t0 = std::chrono::steady_clock::now();
    das::macro::MacroGraph graph;
    bool stopped = false;
    if (!das::macro::discoverMacroGraph(coreKeys, guideNn, guideNnHash, level, speed, rngMode,
                                        gamma, discountMode, beamWidth, includeOpt2, opt2MinGain,
                                        numThreads, /*verbose=*/true, &gStopRequested, stopped,
                                        graph, &err, maxBoards)) {
      fprintf(stderr, "Error during discovery: %s\n", err.c_str());
      return 1;
    }
    if (stopped) {
      fprintf(stderr, "INTERRUPTED during discovery (exit 130)\n");
      return 130;
    }
    const double wallSec =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const uint64_t opt2Edges = graph.header.numEdges - graph.header.numAllOutEdges;
    const double dedup = (graph.header.numMacroNodes > 0)
                             ? (static_cast<double>(graph.header.numEdges)
                                / static_cast<double>(graph.header.numMacroNodes))
                             : 0.0;

    if (maxBoards == 0) {
      if (!das::macro::saveMacroGraph(outPath, graph, &err)) {
        fprintf(stderr, "Error saving SRMAC002: %s\n", err.c_str());
        return 1;
      }
      stopGuard.restore();
      printf("DONE discover -> %s\n", outPath.c_str());
    } else {
      const double rate = (wallSec > 1e-6) ? (static_cast<double>(scanCount) / wallSec) : 0.0;
      const double projSec = (rate > 1e-6) ? (static_cast<double>(coreKeys.size()) / rate) : 0.0;
      printf("DONE discover timing slice (--max-boards=%zu/%zu; skipped saving %s; projected full "
             "%.1fs = %.1fm)\n",
             scanCount, coreKeys.size(), outPath.c_str(), projSec, projSec / 60.0);
    }
    printf("  core=%llu | edges=%llu (allOut=%llu, opt2=%llu) | unique_b''=%llu (dedup=%.2fx)\n"
           "  graphHash=%016llx | %.2fs (%.1f boards/s)\n",
           static_cast<unsigned long long>(graph.header.numCoreBoards),
           static_cast<unsigned long long>(graph.header.numEdges),
           static_cast<unsigned long long>(graph.header.numAllOutEdges),
           static_cast<unsigned long long>(opt2Edges),
           static_cast<unsigned long long>(graph.header.numMacroNodes), dedup,
           static_cast<unsigned long long>(graph.header.graphHash64), wallSec,
           wallSec > 1e-6 ? (static_cast<double>(scanCount) / wallSec) : 0.0);
    return 0;
  }

  // =========================================================================
  // MODE 2: ROLLOUT (SRMRO002 additive M = 7 pass)
  // =========================================================================
  if (mode == "rollout") {
    if (graphPath.empty() || outPath.empty()) {
      fprintf(stderr, "Error: --graph and --out are required for --mode=rollout\n");
      return 1;
    }
    if (das::detail::isSameFilePath(graphPath, outPath)
        || das::detail::isSameFilePath(statesPath, outPath)
        || das::detail::isSameFilePath(guideNnPath, outPath)) {
      fprintf(stderr, "Error: --out must not alias inputs\n");
      return 1;
    }

    das::macro::MacroGraph graph;
    if (!das::macro::loadMacroGraph(graphPath, graph, &err)) {
      fprintf(stderr, "Error loading --graph: %s\n", err.c_str());
      return 1;
    }
    const uint64_t coreHash = das::macro::computeCoreKeysHash64(coreKeys);
    if (coreKeys.size() != graph.header.numCoreBoards || coreHash != graph.header.coreStateHash64) {
      fprintf(stderr, "Error: --states does not match SRMAC002 coreStateHash64/numCoreBoards\n");
      return 1;
    }

    const int gLevel = static_cast<int>(graph.header.level);
    const das::InputSpeed gSpeed = static_cast<das::InputSpeed>(graph.header.inputSpeed);
    const das::RngMode gRng = static_cast<das::RngMode>(graph.header.rngMode);
    const double useGamma = hasGamma ? gamma : graph.header.gamma;
    const das::DiscountMode useDiscMode =
        hasDiscountMode ? discountMode : static_cast<das::DiscountMode>(graph.header.discountMode);

    if (guideNn.inputSpeed != gSpeed
        || guideNn.rngMode != gRng
        || !das::nnLevelMatches(guideNn, gLevel)) {
      fprintf(stderr,
              "Error: --guide-nn (level=%u, speed=%s, rng=%s) does not match SRMAC002 "
              "(level=%d, speed=%s, rng=%s)\n",
              static_cast<unsigned>(guideNn.trainedLevel), das::inputSpeedName(guideNn.inputSpeed),
              das::rngModeName(guideNn.rngMode), gLevel, das::inputSpeedName(gSpeed),
              das::rngModeName(gRng));
      return 1;
    }

    das::FlatBoardIndex coreIndex;
    if (!coreIndex.build(coreKeys, &err, /*buildBloom=*/true)) {
      fprintf(stderr, "Error building core FlatBoardIndex: %s\n", err.c_str());
      return 1;
    }
    // Release unused CSR edges and coreKeys to reduce peak RAM during multi-hour rollouts.
    graph.releaseEdges();
    std::vector<das::BoardKey>().swap(coreKeys);

    const uint64_t totalNodes = graph.header.numMacroNodes;
    const uint64_t targetNodes = (maxNodes > 0 && maxNodes < totalNodes) ? maxNodes : totalNodes;
    const std::string partialPath = outPath + ".partial";

    const das::macro::MacroRolloutPolicy rolloutPolicy =
        das::macro::MacroRolloutPolicy::adaptive(beamWidth, crisisBeam, crisisMinH, forceSnap);
    const uint16_t hdrCrisisBeam =
        rolloutPolicy.isAdaptive() ? static_cast<uint16_t>(rolloutPolicy.crisisBeam) : 0U;
    const uint16_t hdrCrisisMinH =
        rolloutPolicy.isAdaptive() ? static_cast<uint16_t>(rolloutPolicy.crisisMinH) : 0U;

    // Probe partial checkpoint BEFORE allocating full endpoints to avoid a 2x RAM spike on resume.
    das::macro::MacroRolloutLayer layer;
    uint64_t startNode = 0ULL;
    uint64_t sumPiecesRe = 0ULL;
    uint64_t sumLinesRe = 0ULL;
    bool resumed = false;
    if (resumePartial && maxNodes == 0 && std::filesystem::exists(partialPath)) {
      das::macro::MacroRolloutLayer prev;
      if (das::macro::loadMacroRollout(partialPath, prev, &err, /*allowPartial=*/true)) {
        const auto &ph = prev.header;
        const bool snapMatch = (prev.forceSnap() == forceSnap);
        if (ph.graphHash64 == graph.header.graphHash64
            && ph.guideNnHash64 == guideNnHash
            && ph.numMacroNodes == totalNodes
            && ph.passSeed == passSeed
            && ph.hMax == static_cast<uint32_t>(hMax)
            && ph.beamWidth == static_cast<uint32_t>(beamWidth)
            && ph.crisisBeam == hdrCrisisBeam
            && ph.crisisMinH == hdrCrisisMinH
            && ph.discountMode == static_cast<uint32_t>(useDiscMode)
            && std::abs(ph.gamma - useGamma) <= 1e-12
            && snapMatch) {
          layer = std::move(prev);
          startNode = layer.header.completedNodes;
          resumed = true;
          const size_t priorEp = static_cast<size_t>(startNode) * das::NUM_PIECES;
          for (size_t i = 0; i < priorEp; ++i) {
            if (layer.endpoints[i].isReentered()) {
              sumPiecesRe += layer.endpoints[i].dPieces();
              sumLinesRe += layer.endpoints[i].dLines();
            }
          }
          printf("Resuming from %s at completedNodes=%llu/%llu (%.1f%%)\n", partialPath.c_str(),
                 static_cast<unsigned long long>(startNode),
                 static_cast<unsigned long long>(totalNodes),
                 totalNodes > 0 ? (100.0 * static_cast<double>(startNode) / totalNodes) : 100.0);
        } else {
          fprintf(stderr, "Note: ignoring %s (header/guideNnHash mismatch with current config)\n",
                  partialPath.c_str());
        }
      } else {
        fprintf(stderr, "Note: ignoring unreadable partial file %s (%s)\n", partialPath.c_str(),
                err.c_str());
      }
    }

    if (!resumed) {
      layer.header = {};
      std::memcpy(layer.header.magic, das::macro::MACRO_ROLLOUT_MAGIC,
                  sizeof(das::macro::MACRO_ROLLOUT_MAGIC));
      layer.header.level = static_cast<uint32_t>(gLevel);
      layer.header.inputSpeed = static_cast<uint32_t>(gSpeed);
      layer.header.rngMode = static_cast<uint32_t>(gRng);
      layer.header.discountMode = static_cast<uint32_t>(useDiscMode);
      layer.header.gamma = useGamma;
      layer.header.hMax = static_cast<uint32_t>(hMax);
      layer.header.beamWidth = static_cast<uint32_t>(beamWidth);
      layer.header.flags = forceSnap ? das::macro::MACRO_ROLLOUT_FLAG_FORCE_SNAP : 0U;
      layer.header.crisisBeam = hdrCrisisBeam;
      layer.header.crisisMinH = hdrCrisisMinH;
      layer.header.graphHash64 = graph.header.graphHash64;
      layer.header.guideNnHash64 = guideNnHash;
      layer.header.numCoreBoards = graph.header.numCoreBoards;
      layer.header.numMacroNodes = totalNodes;
      layer.header.completedNodes = 0ULL;
      layer.header.passSeed = passSeed;
      layer.endpoints.resize(static_cast<size_t>(totalNodes) * das::NUM_PIECES);
    }

    const int gravity = das::getGravity20(gLevel);
    const das::StepDiscountTable20 disc = das::StepDiscountTable20::make(useGamma, useDiscMode);
    das::detail::PersistentWorkerPool pool(numThreads);

    printf("Running SRMRO002 rollout pass: nodes=%llu..%llu/%llu (x7 = %llu rollouts) "
           "seed=%llu hMax=%d beam=%d crisis=%u(H>=%u) snap=%s gamma=%.5f [%s] ckptSecs=%d "
           "threads=%d\n",
           static_cast<unsigned long long>(startNode), static_cast<unsigned long long>(targetNodes),
           static_cast<unsigned long long>(totalNodes),
           static_cast<unsigned long long>((targetNodes - startNode) * das::NUM_PIECES),
           static_cast<unsigned long long>(passSeed), hMax, beamWidth,
           static_cast<unsigned>(hdrCrisisBeam), static_cast<unsigned>(hdrCrisisMinH),
           forceSnap ? "on" : "off(NoSnap)", useGamma, das::discountModeName(useDiscMode),
           checkpointSecs, numThreads);
    fflush(stdout);

    // Scale sub-chunk and dynamic batch size down when adaptive crisis beam is active so
    // SIGINT/SIGTERM persistence stays responsive (~15-30s) and tail threads do not straggle.
    const uint64_t subChunkNodes = rolloutPolicy.isAdaptive() ? 2048ULL : 16384ULL;
    const uint64_t batchNodes = rolloutPolicy.isAdaptive() ? 32ULL : 256ULL;
    const auto t0 = std::chrono::steady_clock::now();
    auto lastCkptTime = t0;
    int nextProgressPct = (targetNodes > 0)
                              ? (static_cast<int>((startNode * 100ULL) / targetNodes) / 5 + 1) * 5
                              : 100;
    uint64_t curBegin = startNode;
    bool interrupted = false;

    while (curBegin < targetNodes) {
      if (gStopRequested.load(std::memory_order_relaxed)) {
        interrupted = true;
        break;
      }
      const uint64_t curEnd = std::min<uint64_t>(targetNodes, curBegin + subChunkNodes);

      std::atomic<uint64_t> nextIdx{curBegin};
      std::atomic<uint64_t> cRe{0}, cDied{0}, cTout{0}, cPieces{0}, cLines{0};

      pool.run([&](int /*tid*/) {
        das::macro::Beam3RolloutScratch sc{};
        uint64_t lRe = 0, lDied = 0, lTout = 0, lPieces = 0, lLines = 0;
        while (true) {
          const uint64_t b0 = nextIdx.fetch_add(batchNodes, std::memory_order_relaxed);
          if (b0 >= curEnd) {
            break;
          }
          const uint64_t b1 = std::min<uint64_t>(curEnd, b0 + batchNodes);
          for (uint64_t mid = b0; mid < b1; ++mid) {
            uint16_t startRows[das::BOARD_ROWS];
            das::decodeRawBoard25(graph.macroBoards[mid], startRows);
            for (int n2 = 0; n2 < das::NUM_PIECES; ++n2) {
              das::Rng rng(das::macro::macroRolloutEpisodeSeed(passSeed, mid, n2));
              const int nextP = rng.sampleNextPiece(gRng, n2);
              const das::macro::RolloutOutcome ro =
                  das::macro::runMacroRollout(startRows, n2, nextP, coreIndex, guideNn, gravity,
                                              gSpeed, gRng, disc, rng, hMax, rolloutPolicy, sc);
              layer
                  .endpoints[static_cast<size_t>(mid) * das::NUM_PIECES + static_cast<size_t>(n2)] =
                  ro.endpoint;
              if (ro.reentered) {
                ++lRe;
                lPieces += ro.endpoint.dPieces();
                lLines += ro.endpoint.dLines();
              } else if (ro.died) {
                ++lDied;
              } else {
                ++lTout;
              }
            }
          }
        }
        cRe.fetch_add(lRe, std::memory_order_relaxed);
        cDied.fetch_add(lDied, std::memory_order_relaxed);
        cTout.fetch_add(lTout, std::memory_order_relaxed);
        cPieces.fetch_add(lPieces, std::memory_order_relaxed);
        cLines.fetch_add(lLines, std::memory_order_relaxed);
      });

      layer.header.reenteredCount += cRe.load(std::memory_order_relaxed);
      layer.header.diedCount += cDied.load(std::memory_order_relaxed);
      layer.header.timeoutCount += cTout.load(std::memory_order_relaxed);
      sumPiecesRe += cPieces.load(std::memory_order_relaxed);
      sumLinesRe += cLines.load(std::memory_order_relaxed);
      layer.header.completedNodes = curEnd;
      curBegin = curEnd;

      const auto now = std::chrono::steady_clock::now();
      const double elapsed = std::chrono::duration<double>(now - t0).count();
      const double sinceCkpt = std::chrono::duration<double>(now - lastCkptTime).count();
      const int curPct =
          (targetNodes > 0) ? static_cast<int>((curBegin * 100ULL) / targetNodes) : 100;
      const bool dueCkpt = (maxNodes == 0
                            && curBegin < targetNodes
                            && sinceCkpt >= static_cast<double>(checkpointSecs));
      if (curPct >= nextProgressPct || curBegin == targetNodes || dueCkpt) {
        while (nextProgressPct <= curPct) {
          nextProgressPct += 5;
        }
        const uint64_t doneThisRun = curBegin - startNode;
        const double roRate =
            (elapsed > 1e-6) ? (static_cast<double>(doneThisRun * das::NUM_PIECES) / elapsed) : 0.0;
        const double remSec =
            (roRate > 1e-6)
                ? (static_cast<double>((targetNodes - curBegin) * das::NUM_PIECES) / roRate)
                : 0.0;
        const uint64_t totEp =
            layer.header.reenteredCount + layer.header.diedCount + layer.header.timeoutCount;
        printf("  [rollout] %llu/%llu (%.1f%%) | re=%.2f%% died=%.2f%% tout=%.2f%% | %.0f ro/s | "
               "elapsed=%.1fm ETA=%.1fm%s\n",
               static_cast<unsigned long long>(curBegin),
               static_cast<unsigned long long>(targetNodes),
               targetNodes > 0 ? (100.0 * static_cast<double>(curBegin) / targetNodes) : 100.0,
               totEp > 0 ? (100.0 * layer.header.reenteredCount / totEp) : 0.0,
               totEp > 0 ? (100.0 * layer.header.diedCount / totEp) : 0.0,
               totEp > 0 ? (100.0 * layer.header.timeoutCount / totEp) : 0.0, roRate,
               elapsed / 60.0, remSec / 60.0, dueCkpt ? " [ckpt]" : "");
        fflush(stdout);
      }

      if (dueCkpt) {
        if (!das::macro::saveMacroRollout(partialPath, layer, &err)) {
          fprintf(stderr, "WARNING: failed saving partial checkpoint %s: %s\n", partialPath.c_str(),
                  err.c_str());
        } else {
          lastCkptTime = std::chrono::steady_clock::now();
        }
      }
    }

    if (interrupted) {
      if (maxNodes == 0) {
        if (!das::macro::saveMacroRollout(partialPath, layer, &err)) {
          fprintf(stderr, "ERROR: failed saving partial checkpoint on interrupt: %s\n",
                  err.c_str());
          return 1;
        }
        fprintf(stderr,
                "INTERRUPTED rollout: persisted %llu/%llu nodes -> %s (resume with --resume=1; "
                "exit 130)\n",
                static_cast<unsigned long long>(layer.header.completedNodes),
                static_cast<unsigned long long>(totalNodes), partialPath.c_str());
      } else {
        fprintf(stderr, "INTERRUPTED timing slice (exit 130)\n");
      }
      return 130;
    }

    const double wallSec =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const uint64_t doneThisRun = curBegin - startNode;
    const uint64_t totEp =
        layer.header.reenteredCount + layer.header.diedCount + layer.header.timeoutCount;

    if (maxNodes > 0) {
      const double roRate =
          (wallSec > 1e-6) ? (static_cast<double>(doneThisRun * das::NUM_PIECES) / wallSec) : 0.0;
      const double projFullMin =
          (roRate > 1e-6) ? (static_cast<double>(totalNodes * das::NUM_PIECES) / roRate / 60.0)
                          : 0.0;
      printf("DONE rollout timing slice (%llu/%llu nodes, %.2fs, %.0f ro/s -> projected full pass "
             "%.1f min; skipped saving %s)\n",
             static_cast<unsigned long long>(targetNodes),
             static_cast<unsigned long long>(totalNodes), wallSec, roRate, projFullMin,
             outPath.c_str());
      return 0;
    }

    layer.header.flags |= das::macro::MACRO_ROLLOUT_FLAG_COMPLETE;
    if (!das::macro::saveMacroRollout(outPath, layer, &err)) {
      fprintf(stderr, "Error saving SRMRO002: %s\n", err.c_str());
      return 1;
    }
    std::error_code ec;
    std::filesystem::remove(partialPath, ec);
    stopGuard.restore();

    printf("DONE rollout -> %s\n"
           "  nodes=%llu (x7 = %llu rollouts) | re=%.2f%% died=%.2f%% tout=%.2f%%\n"
           "  reentered meanPieces=%.2f meanLines=%.2f | %.1fs (%.0f ro/s)\n",
           outPath.c_str(), static_cast<unsigned long long>(totalNodes),
           static_cast<unsigned long long>(totEp),
           totEp > 0 ? (100.0 * layer.header.reenteredCount / totEp) : 0.0,
           totEp > 0 ? (100.0 * layer.header.diedCount / totEp) : 0.0,
           totEp > 0 ? (100.0 * layer.header.timeoutCount / totEp) : 0.0,
           layer.header.reenteredCount > 0
               ? (static_cast<double>(sumPiecesRe) / layer.header.reenteredCount)
               : 0.0,
           layer.header.reenteredCount > 0
               ? (static_cast<double>(sumLinesRe) / layer.header.reenteredCount)
               : 0.0,
           wallSec,
           wallSec > 1e-6 ? (static_cast<double>(doneThisRun * das::NUM_PIECES) / wallSec) : 0.0);
    return 0;
  }

  // =========================================================================
  // MODE 3: VERIFY (Live Executable Closed-MDP MC + Full19 NES Gameplay)
  // =========================================================================
  if (tbPath.empty() || graphPath.empty() || rolloutPaths.empty()) {
    fprintf(stderr, "Error: --tb, --graph, and --rollouts are required for --mode=verify\n");
    return 1;
  }

  das::MappedDasTablebase tb;
  if (!tb.open(tbPath, &err)) {
    fprintf(stderr, "Error opening --tb: %s\n", err.c_str());
    return 1;
  }
  tb.adviseRandom();

  if (tb.level() != 19) {
    if (hasFull19Games && verifyFull19Games > 0) {
      fprintf(stderr, "Error: --full19-games requires an L19 --tb (got L%d)\n", tb.level());
      return 1;
    }
    verifyFull19Games = 0;
  }

  das::macro::MacroGraph graph;
  if (!das::macro::loadMacroGraph(graphPath, graph, &err)) {
    fprintf(stderr, "Error loading --graph: %s\n", err.c_str());
    return 1;
  }
  if (coreKeys.size() != graph.header.numCoreBoards
      || das::macro::computeCoreKeysHash64(coreKeys) != graph.header.coreStateHash64) {
    fprintf(stderr, "Error: --states does not match SRMAC002 coreStateHash64\n");
    return 1;
  }
  if (!macroAllOutOnly && (graph.header.flags & das::macro::MACRO_GRAPH_FLAG_DUAL_OPT2) == 0U) {
    fprintf(stderr,
            "Error: --macro-allout-only=0 requires an SRMAC002 built with --include-opt2=1\n");
    return 1;
  }
  if (tb.size() != graph.header.numCoreBoards) {
    fprintf(stderr, "Error: --tb board count (%llu) != SRMAC002 (%llu)\n",
            static_cast<unsigned long long>(tb.size()),
            static_cast<unsigned long long>(graph.header.numCoreBoards));
    return 1;
  }
  for (size_t i = 0; i < coreKeys.size(); ++i) {
    if (tb.keyAt(i) != coreKeys[i]) {
      fprintf(stderr, "Error: --tb keys do not match --states at index %zu\n", i);
      return 1;
    }
  }

  std::vector<das::macro::MacroRolloutLayer> layers(rolloutPaths.size());
  std::vector<const das::macro::MacroRolloutLayer *> layerPtrs;
  layerPtrs.reserve(rolloutPaths.size());
  std::unordered_set<uint64_t> seenPassSeeds;
  for (size_t k = 0; k < rolloutPaths.size(); ++k) {
    if (!das::macro::loadMacroRollout(rolloutPaths[k], layers[k], &err)) {
      fprintf(stderr, "Error loading rollout layer %s: %s\n", rolloutPaths[k].c_str(), err.c_str());
      return 1;
    }
    if (!das::macro::validateRolloutMatchesGraph(graph, layers[k], tb.level(), tb.inputSpeed(),
                                                 tb.rngMode(), tb.gamma(), tb.discountMode(),
                                                 &err)) {
      fprintf(stderr, "Error validating rollout layer %s: %s\n", rolloutPaths[k].c_str(),
              err.c_str());
      return 1;
    }
    if (k > 0 && !das::macro::validateRolloutLayerConsistency(layers[0], layers[k], &err)) {
      fprintf(stderr, "Error validating rollout layer %s: %s\n", rolloutPaths[k].c_str(),
              err.c_str());
      return 1;
    }
    if (!seenPassSeeds.insert(layers[k].header.passSeed).second) {
      fprintf(stderr, "Error: duplicate passSeed (%llu) across --rollouts\n",
              static_cast<unsigned long long>(layers[k].header.passSeed));
      return 1;
    }
    layerPtrs.push_back(&layers[k]);
  }

  // Inherit rollout policy parameters from layers[0] and reject conflicting CLI overrides or guide
  // NN.
  const int layerHMax = static_cast<int>(layers[0].header.hMax);
  const int layerBeam = static_cast<int>(layers[0].header.beamWidth);
  const int layerCrisisBeam = static_cast<int>(layers[0].header.crisisBeam);
  const int layerCrisisMinH = static_cast<int>(layers[0].header.crisisMinH);
  const bool layerForceSnap = layers[0].forceSnap();
  if (hasHMax && hMax != layerHMax) {
    fprintf(stderr, "Error: --h-max=%d conflicts with SRMRO002 hMax=%d\n", hMax, layerHMax);
    return 1;
  }
  if (hasBeam && beamWidth != layerBeam) {
    fprintf(stderr, "Error: --beam=%d conflicts with SRMRO002 beamWidth=%d\n", beamWidth,
            layerBeam);
    return 1;
  }
  if (hasCrisisBeam && crisisBeam != layerCrisisBeam) {
    fprintf(stderr, "Error: --crisis-beam=%d conflicts with SRMRO002 crisisBeam=%d\n", crisisBeam,
            layerCrisisBeam);
    return 1;
  }
  if (hasCrisisMinH && crisisMinH != layerCrisisMinH) {
    fprintf(stderr, "Error: --crisis-min-h=%d conflicts with SRMRO002 crisisMinH=%d\n", crisisMinH,
            layerCrisisMinH);
    return 1;
  }
  if (hasForceSnap && forceSnap != layerForceSnap) {
    fprintf(stderr, "Error: --force-snap=%d conflicts with SRMRO002 forceSnap=%d\n",
            forceSnap ? 1 : 0, layerForceSnap ? 1 : 0);
    return 1;
  }
  hMax = layerHMax;
  beamWidth = layerBeam;
  crisisBeam = layerCrisisBeam;
  crisisMinH = layerCrisisMinH;
  forceSnap = layerForceSnap;
  const das::macro::MacroRolloutPolicy verifyPolicy = layers[0].policy();

  if (layers[0].header.guideNnHash64 != guideNnHash) {
    fprintf(stderr,
            "Error: --guide-nn hash (%016llx) does not match SRMRO002 guideNnHash64 (%016llx)\n",
            static_cast<unsigned long long>(guideNnHash),
            static_cast<unsigned long long>(layers[0].header.guideNnHash64));
    return 1;
  }
  if (guideNn.inputSpeed != tb.inputSpeed()
      || guideNn.rngMode != tb.rngMode()
      || !das::nnLevelMatches(guideNn, tb.level())) {
    fprintf(stderr, "Error: --guide-nn does not match --tb level/speed/rng\n");
    return 1;
  }

  das::FlatBoardIndex coreIndex;
  if (!coreIndex.build(coreKeys, &err, /*buildBloom=*/true)) {
    fprintf(stderr, "Error building core index: %s\n", err.c_str());
    return 1;
  }
  const uint32_t emptyBoardId = coreIndex.find(das::EMPTY_BOARD_KEY);
  if (emptyBoardId == das::INVALID_BOARD_ID) {
    fprintf(stderr, "Error: EMPTY_BOARD_KEY missing from core states\n");
    return 1;
  }

  const auto discPow = das::macro::MacroDiscountPowers::make(tb.gamma(), tb.discountMode());
  das::detail::PersistentWorkerPool pool(numThreads);

  const int gravity = tb.gravity();
  const das::InputSpeed speed = tb.inputSpeed();
  const das::RngMode rngM = tb.rngMode();
  const das::StepDiscountTable20 disc =
      das::StepDiscountTable20::make(tb.gamma(), tb.discountMode());
  const auto transProb = das::detail::buildTransitionProbMatrix(rngM);

  auto getRowFromTb = [&](uint32_t cid, double outRow[das::NUM_PIECES]) noexcept {
    float rowF[das::NUM_PIECES];
    tb.copyValuesAt(cid, rowF);
    for (int c = 0; c < das::NUM_PIECES; ++c) {
      outRow[c] = static_cast<double>(rowF[c]);
    }
  };
  auto evalMacroOnTheFly = [&](const das::macro::MacroEdge &e, int nextP) noexcept {
    return das::macro::evalMacroEdgeOnTheFly(e, nextP, layerPtrs, tb, discPow, transProb, disc,
                                             macroMargin);
  };

  // 3A. Live Executable Stationary Closed-MDP MC
  if (verifyMcGames > 0) {
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<double> rets(static_cast<size_t>(verifyMcGames), 0.0);
    std::vector<uint64_t> stepsArr(static_cast<size_t>(verifyMcGames), 0);
    std::vector<uint64_t> macroExitsArr(static_cast<size_t>(verifyMcGames), 0);
    std::vector<uint64_t> macroReArr(static_cast<size_t>(verifyMcGames), 0);
    std::atomic<int> nextG{0};

    pool.run([&](int /*tid*/) {
      das::PlacementList pl1, pl2;
      das::macro::Beam3RolloutScratch rsc{};
      while (true) {
        const int g = nextG.fetch_add(1, std::memory_order_relaxed);
        if (g >= verifyMcGames) {
          break;
        }
        das::Rng rng(verifySeed + static_cast<uint64_t>(g) * 1009ULL);
        int curP = rng.sampleOpeningPiece(rngM);
        int nextP = rng.sampleNextPiece(rngM, curP);
        uint32_t curCid = emptyBoardId;
        double total = 0.0;
        double curDisc = 1.0;
        uint64_t steps = 0;
        uint64_t mExits = 0;
        uint64_t mRe = 0;

        while (steps < 25000ULL && curDisc >= 1e-12) {
          const das::Board20 b = das::Board20::fromKey(coreKeys[curCid]);
          const das::ClosedMdpCoreChoice20 ch = das::chooseClosedMdpCoreAction20(
              curCid, b, curP, nextP, gravity, speed, coreIndex, graph, transProb, disc,
              macroAllOutOnly, getRowFromTb, evalMacroOnTheFly, pl1, pl2);
          if (ch.kind == das::ClosedMdpCoreChoice20::Kind::None) {
            break;
          }
          if (ch.kind == das::ClosedMdpCoreChoice20::Kind::InCore) {
            total += curDisc * das::REWARD_NORM_TETRIS[ch.lc1];
            curDisc *= disc.f[ch.lc1];
            ++steps;
            curCid = ch.targetBoardId;
            curP = nextP;
            nextP = rng.sampleNextPiece(rngM, curP);
          } else if (ch.kind == das::ClosedMdpCoreChoice20::Kind::Tb2) {
            total += curDisc
                     * (das::REWARD_NORM_TETRIS[ch.lc1]
                        + disc.f[ch.lc1] * das::REWARD_NORM_TETRIS[ch.lc2]);
            curDisc *= disc.f[ch.lc1] * disc.f[ch.lc2];
            steps += 2;
            curCid = ch.targetBoardId;
            curP = rng.sampleNextPiece(rngM, nextP);
            nextP = rng.sampleNextPiece(rngM, curP);
          } else if (ch.kind == das::ClosedMdpCoreChoice20::Kind::MacroExit) {
            const das::macro::MacroEdge &e = graph.edges[ch.macroEdgeIdx];
            total +=
                curDisc
                * (das::REWARD_NORM_TETRIS[e.lc1] + disc.f[e.lc1] * das::REWARD_NORM_TETRIS[e.lc2]);
            curDisc *= disc.f[e.lc1] * disc.f[e.lc2];
            steps += 2;
            ++mExits;
            const int n2 = rng.sampleNextPiece(rngM, nextP);
            const int n3 = rng.sampleNextPiece(rngM, n2);
            uint16_t b2Rows[das::BOARD_ROWS];
            das::decodeRawBoard25(graph.macroBoards[e.macroId], b2Rows);
            const das::macro::RolloutOutcome ro =
                das::macro::runMacroRollout(b2Rows, n2, n3, coreIndex, guideNn, gravity, speed,
                                            rngM, disc, rng, hMax, verifyPolicy, rsc);
            total += curDisc * static_cast<double>(ro.endpoint.statDiscReward);
            steps += ro.endpoint.dPieces();
            if (!ro.reentered) {
              break;
            }
            ++mRe;
            curDisc *= discPow.stepDisc(ro.endpoint.dLines(), ro.endpoint.dPieces());
            curCid = ro.endpoint.reentryBoardId;
            curP = ro.endpoint.reentryCurPiece();
            nextP = rng.sampleNextPiece(rngM, curP);
          } else {
            total += curDisc * das::REWARD_NORM_TETRIS[ch.lc1];
            curDisc *= disc.f[ch.lc1];
            ++steps;
            ++mExits;
            const int n2 = rng.sampleNextPiece(rngM, nextP);
            const das::macro::RolloutOutcome ro =
                das::macro::runMacroRollout(ch.afterRows, nextP, n2, coreIndex, guideNn, gravity,
                                            speed, rngM, disc, rng, hMax, verifyPolicy, rsc);
            total += curDisc * static_cast<double>(ro.endpoint.statDiscReward);
            steps += ro.endpoint.dPieces();
            if (!ro.reentered) {
              break;
            }
            ++mRe;
            curDisc *= discPow.stepDisc(ro.endpoint.dLines(), ro.endpoint.dPieces());
            curCid = ro.endpoint.reentryBoardId;
            curP = ro.endpoint.reentryCurPiece();
            nextP = rng.sampleNextPiece(rngM, curP);
          }
        }
        rets[static_cast<size_t>(g)] = total;
        stepsArr[static_cast<size_t>(g)] = steps;
        macroExitsArr[static_cast<size_t>(g)] = mExits;
        macroReArr[static_cast<size_t>(g)] = mRe;
      }
    });

    double sum = 0.0, sumSq = 0.0;
    uint64_t totSteps = 0, totExits = 0, totRe = 0;
    for (int g = 0; g < verifyMcGames; ++g) {
      sum += rets[static_cast<size_t>(g)];
      totSteps += stepsArr[static_cast<size_t>(g)];
      totExits += macroExitsArr[static_cast<size_t>(g)];
      totRe += macroReArr[static_cast<size_t>(g)];
    }
    const double mean = sum / static_cast<double>(verifyMcGames);
    for (int g = 0; g < verifyMcGames; ++g) {
      const double d = rets[static_cast<size_t>(g)] - mean;
      sumSq += d * d;
    }
    const double se =
        (verifyMcGames > 1)
            ? std::sqrt(sumSq / (static_cast<double>(verifyMcGames) * (verifyMcGames - 1)))
            : 0.0;
    const double ev0 = tb.emptyBoardValue();
    const double diff = mean - ev0;
    const double z = (se > 1e-12) ? (std::abs(diff) / se) : 0.0;
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("LIVE_CLOSED_MC (%dg, seed=%llu, opt=%s, m=%.3f, layers=%zu, hMax=%d, beam=%d, "
           "crisis=%d(H>=%d), snap=%d):\n"
           "  realized=%.5f +/- %.5f vs E[V_closed(0)]=%.5f (diff=%+.5f, z=%.2f)\n"
           "  meanSteps=%.1f | macroExits=%.2f/g | liveReentry=%.2f%% | %.1fs\n",
           verifyMcGames, static_cast<unsigned long long>(verifySeed),
           macroAllOutOnly ? "Opt1" : "Opt2", macroMargin, layers.size(), hMax, beamWidth,
           crisisBeam, crisisMinH, forceSnap ? 1 : 0, mean, se, ev0, diff, z,
           static_cast<double>(totSteps) / verifyMcGames,
           static_cast<double>(totExits) / verifyMcGames,
           totExits > 0 ? (100.0 * static_cast<double>(totRe) / totExits) : 100.0, sec);
    fflush(stdout);
  }

  // 3B. Live Executable 230-line full19 NES Gameplay (100% NN-value-free TB + live rollout exits)
  if (verifyFull19Games > 0) {
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<uint64_t> scores(static_cast<size_t>(verifyFull19Games), 0);
    std::vector<int> linesArr(static_cast<size_t>(verifyFull19Games), 0);
    std::vector<int> tetLinesArr(static_cast<size_t>(verifyFull19Games), 0);
    std::vector<int> piecesArr(static_cast<size_t>(verifyFull19Games), 0);
    std::vector<uint8_t> goalArr(static_cast<size_t>(verifyFull19Games), 0);
    std::vector<uint64_t> sumMaxHArr(static_cast<size_t>(verifyFull19Games), 0);
    std::vector<uint64_t> inCoreMoves(static_cast<size_t>(verifyFull19Games), 0);
    std::vector<uint64_t> tb2Moves(static_cast<size_t>(verifyFull19Games), 0);
    std::vector<uint64_t> exitMoves(static_cast<size_t>(verifyFull19Games), 0);
    std::atomic<int> nextG{0};

    pool.run([&](int /*tid*/) {
      das::PlacementList pl1, pl2;
      das::macro::Beam3RolloutScratch rsc{};
      while (true) {
        const int g = nextG.fetch_add(1, std::memory_order_relaxed);
        if (g >= verifyFull19Games) {
          break;
        }
        das::Rng rng(verifySeed + static_cast<uint64_t>(g) * 1009ULL);
        int curP = rng.sampleOpeningPiece(rngM);
        int nextP = rng.sampleNextPiece(rngM, curP);
        uint32_t curCid = emptyBoardId;
        uint16_t curRows[das::BOARD_ROWS] = {};
        bool inCore = true;

        uint64_t score = 0;
        int lines = 0;
        int tetLines = 0;
        int curLevel = 19;
        int pieces = 0;
        uint64_t sumH = 0;
        uint64_t cIn = 0, cTb2 = 0, cEx = 0;

        auto applyLineScore = [&](uint8_t lc) {
          if (lc > 0) {
            curLevel = das::getLevelAfterLineClears20(curLevel, lines, lc);
            lines += lc;
            if (lc == 4) {
              tetLines += 4;
            }
            score += static_cast<uint64_t>(das::nesRawScore(lc, curLevel));
          }
        };

        while (lines < 230 && pieces < 5000) {
          const das::Board20 b =
              inCore ? das::Board20::fromKey(coreKeys[curCid]) : das::Board20::fromRows(curRows);
          const int maxH =
              (b.topNonEmptyRow < das::BOARD_ROWS) ? (das::BOARD_ROWS - b.topNonEmptyRow) : 0;
          sumH += static_cast<uint64_t>(maxH);

          if (inCore) {
            const das::ClosedMdpCoreChoice20 ch = das::chooseClosedMdpCoreAction20(
                curCid, b, curP, nextP, gravity, speed, coreIndex, graph, transProb, disc,
                macroAllOutOnly, getRowFromTb, evalMacroOnTheFly, pl1, pl2);
            if (ch.kind == das::ClosedMdpCoreChoice20::Kind::None) {
              break;
            }
            if (ch.kind == das::ClosedMdpCoreChoice20::Kind::InCore) {
              applyLineScore(ch.lc1);
              ++pieces;
              ++cIn;
              curCid = ch.targetBoardId;
              inCore = true;
              curP = nextP;
              nextP = rng.sampleNextPiece(rngM, curP);
            } else if (ch.kind == das::ClosedMdpCoreChoice20::Kind::Tb2) {
              applyLineScore(ch.lc1);
              ++pieces;
              ++cTb2;
              if (lines >= 230) {
                break;
              }
              applyLineScore(ch.lc2);
              ++pieces;
              ++cIn;
              curCid = ch.targetBoardId;
              inCore = true;
              curP = rng.sampleNextPiece(rngM, nextP);
              nextP = rng.sampleNextPiece(rngM, curP);
            } else if (ch.kind == das::ClosedMdpCoreChoice20::Kind::MacroExit) {
              const das::macro::MacroEdge &e = graph.edges[ch.macroEdgeIdx];
              applyLineScore(e.lc1);
              ++pieces;
              ++cEx;
              if (lines >= 230) {
                break;
              }
              applyLineScore(e.lc2);
              ++pieces;
              ++cEx;
              if (lines >= 230) {
                break;
              }
              das::decodeRawBoard25(graph.macroBoards[e.macroId], curRows);
              inCore = false;
              curP = rng.sampleNextPiece(rngM, nextP);
              nextP = rng.sampleNextPiece(rngM, curP);
            } else {
              applyLineScore(ch.lc1);
              ++pieces;
              ++cEx;
              std::memcpy(curRows, ch.afterRows, sizeof(curRows));
              inCore = false;
              curP = nextP;
              nextP = rng.sampleNextPiece(rngM, curP);
            }
          } else {
            const das::macro::Beam3StepResult sr = das::macro::pickMacroRolloutStep(
                b, curP, nextP, coreIndex, guideNn, gravity, speed, rngM, disc, verifyPolicy, rsc);
            if (sr.chosenIdx < 0) {
              break;
            }
            applyLineScore(sr.lc);
            ++pieces;
            ++cEx;
            if (sr.coreChildId != das::INVALID_BOARD_ID) {
              curCid = sr.coreChildId;
              inCore = true;
            } else {
              std::memcpy(curRows, rsc.rows1[sr.chosenIdx], sizeof(curRows));
              inCore = false;
            }
            curP = nextP;
            nextP = rng.sampleNextPiece(rngM, curP);
          }
        }

        scores[static_cast<size_t>(g)] = score;
        linesArr[static_cast<size_t>(g)] = lines;
        tetLinesArr[static_cast<size_t>(g)] = tetLines;
        piecesArr[static_cast<size_t>(g)] = pieces;
        goalArr[static_cast<size_t>(g)] = (lines >= 230) ? 1U : 0U;
        sumMaxHArr[static_cast<size_t>(g)] = sumH;
        inCoreMoves[static_cast<size_t>(g)] = cIn;
        tb2Moves[static_cast<size_t>(g)] = cTb2;
        exitMoves[static_cast<size_t>(g)] = cEx;
      }
    });

    double sumS = 0.0, sumSq = 0.0;
    uint64_t totL = 0, totTetL = 0, totP = 0, totH = 0, totIn = 0, totTb2 = 0, totEx = 0;
    int goals = 0;
    std::vector<uint64_t> sortedS = scores;
    std::sort(sortedS.begin(), sortedS.end());
    for (int g = 0; g < verifyFull19Games; ++g) {
      sumS += static_cast<double>(scores[static_cast<size_t>(g)]);
      totL += static_cast<uint64_t>(linesArr[static_cast<size_t>(g)]);
      totTetL += static_cast<uint64_t>(tetLinesArr[static_cast<size_t>(g)]);
      totP += static_cast<uint64_t>(piecesArr[static_cast<size_t>(g)]);
      totH += sumMaxHArr[static_cast<size_t>(g)];
      totIn += inCoreMoves[static_cast<size_t>(g)];
      totTb2 += tb2Moves[static_cast<size_t>(g)];
      totEx += exitMoves[static_cast<size_t>(g)];
      goals += goalArr[static_cast<size_t>(g)];
    }
    const double meanS = sumS / verifyFull19Games;
    for (int g = 0; g < verifyFull19Games; ++g) {
      const double d = static_cast<double>(scores[static_cast<size_t>(g)]) - meanS;
      sumSq += d * d;
    }
    const double seS =
        (verifyFull19Games > 1)
            ? std::sqrt(sumSq / (static_cast<double>(verifyFull19Games) * (verifyFull19Games - 1)))
            : 0.0;
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const uint64_t totMoves = totIn + totTb2 + totEx;
    printf("LIVE_CLOSED_FULL19 (%dg, seed=%llu, opt=%s, m=%.3f, layers=%zu):\n"
           "  Score: %.0f +/- %.0f | med=%llu p90=%llu max=%llu\n"
           "  Goal(230L): %d/%d (%.1f%%) | TRT=%.1f%% | avgLines=%.2f avgMaxH=%.2f\n"
           "  Moves: inCore=%.1f%% tb2=%.1f%% rolloutExit=%.1f%% | %.2fs (%.3f ms/mv)\n",
           verifyFull19Games, static_cast<unsigned long long>(verifySeed),
           macroAllOutOnly ? "Opt1" : "Opt2", macroMargin, layers.size(), meanS, seS,
           static_cast<unsigned long long>(sortedS[static_cast<size_t>(verifyFull19Games / 2)]),
           static_cast<unsigned long long>(
               sortedS[static_cast<size_t>(0.9 * (verifyFull19Games - 1))]),
           static_cast<unsigned long long>(sortedS.back()), goals, verifyFull19Games,
           100.0 * goals / verifyFull19Games, totL > 0 ? (100.0 * totTetL / totL) : 0.0,
           static_cast<double>(totL) / verifyFull19Games,
           totP > 0 ? (static_cast<double>(totH) / totP) : 0.0,
           totMoves > 0 ? (100.0 * totIn / totMoves) : 0.0,
           totMoves > 0 ? (100.0 * totTb2 / totMoves) : 0.0,
           totMoves > 0 ? (100.0 * totEx / totMoves) : 0.0, sec,
           totMoves > 0 ? (1000.0 * sec / static_cast<double>(totMoves)) : 0.0);
    fflush(stdout);
  }

  return 0;
}
