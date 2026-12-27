// Stationary NNB Level 18 MPI tablebase solver using pre-scored SRNBO001 bestOutStore files
// (produced by prescore_nnb_bestout + eval_server.py --all7).
//
// Reuses solver_20row.hpp's exact runNnbPolicyImprovementSweep20 (writeBestOut = false),
// runNnbPolicyEvalSweep20, computeExactNnbBellmanResidual20, summarizeMaxValueBoardNnb20, and
// writeNnbTablebase, plus runs exact Soft-Boundary Monte Carlo verification against the written
// float32 tablebase and exact pre-scored bestOutStore payoffs.

#include "experimental/das_tablebase/core_20row.hpp"
#include "experimental/das_tablebase/solver_20row.hpp"
#include "experimental/das_tablebase/tablebase_io_20row.hpp"

#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

struct BestOutHeaderV1 {
  char magic[8]; // "SRNBO001"
  uint64_t numBoards;
  uint64_t keysHash;
  double gamma;
  double margin;
  uint32_t topK;
  uint32_t level;
  uint32_t discountMode;
  uint32_t reserved;
};
static_assert(sizeof(BestOutHeaderV1) == 56, "BestOutHeaderV1 must be 56 bytes");

uint64_t computeKeysHash(const das::BoardKey *keys, size_t n) noexcept {
  uint64_t h = 0xCBF29CE484222325ULL ^ static_cast<uint64_t>(n);
  for (size_t i = 0; i < n; ++i) {
    h ^= keys[i].lo;
    h *= 0x100000001B3ULL;
    h ^= keys[i].hi;
    h *= 0x100000001B3ULL;
  }
  return h;
}

bool parseDoubleStrict(std::string_view s, double &out) {
  if (s.empty()) {
    return false;
  }
  std::string tmp(s);
  char *end = nullptr;
  errno = 0;
  const double v = std::strtod(tmp.c_str(), &end);
  if (errno != 0 || end != tmp.c_str() + tmp.size() || !std::isfinite(v)) {
    return false;
  }
  out = v;
  return true;
}

bool parseIntStrict(std::string_view s, int &out) {
  if (s.empty()) {
    return false;
  }
  std::string tmp(s);
  char *end = nullptr;
  errno = 0;
  const long long v = std::strtoll(tmp.c_str(), &end, 10);
  if (errno != 0
      || end != tmp.c_str() + tmp.size()
      || v < std::numeric_limits<int>::min()
      || v > std::numeric_limits<int>::max()) {
    return false;
  }
  out = static_cast<int>(v);
  return true;
}

// Dummy BoundaryFn with enabled = true; must never be called because writeBestOut == false
// everywhere and bestOutStore is always supplied.
struct PrecomputedNnbBoundaryFn {
  static constexpr bool enabled = true;
  void evalScaledNonNeg(const uint16_t /*afterRows*/[das::BOARD_ROWS],
                        double /*outVals*/[das::NUM_PIECES]) const noexcept {
    std::abort();
  }
  double margin() const noexcept { return 0.0; }
};

struct PrecomputedSoftMcResult {
  int numGames = 0;
  double meanReturn = 0.0;
  double stdError = 0.0;
  double zScore = std::numeric_limits<double>::quiet_NaN();
  double meanSteps = 0.0;
  double exitRate = 0.0;
};

PrecomputedSoftMcResult
runPrecomputedSoftMc(const std::vector<das::BoardKey> &keys, const das::FlatBoardIndex &index,
                     const das::MappedNnbTablebase &savedTb, const uint32_t *bestOutWords,
                     int gravity, const das::StepDiscountTable20 &disc, das::RngMode rngMode,
                     int numGames, uint64_t seed, int threads, double emptyVal) {
  PrecomputedSoftMcResult out{};
  out.numGames = numGames;
  const uint32_t emptyId = index.find(das::EMPTY_BOARD_KEY);
  if (emptyId == das::INVALID_BOARD_ID
      || bestOutWords == nullptr
      || numGames <= 0
      || !std::isfinite(emptyVal)
      || emptyVal < 0.0) {
    out.zScore = std::numeric_limits<double>::quiet_NaN();
    return out;
  }

  std::vector<double> returns(static_cast<size_t>(numGames), 0.0);
  std::vector<int> stepsArr(static_cast<size_t>(numGames), 0);
  std::vector<int> exitedArr(static_cast<size_t>(numGames), 0);

  const int nT = std::max(1, std::min(threads, numGames));
  auto worker = [&](int tid) {
    das::PlacementList pl;
    uint16_t srcRows[das::BOARD_ROWS];
    uint16_t afterRows[das::BOARD_ROWS];
    for (int g = tid; g < numGames; g += nT) {
      das::Rng rng(seed + static_cast<uint64_t>(g) * 1009ULL);
      uint32_t curId = emptyId;
      int curPiece = rng.sampleOpeningPiece(rngMode);
      double totalRet = 0.0;
      double discPow = 1.0;
      int steps = 0;
      bool exited = false;

      for (int s = 0; s < 25000; ++s) {
        if (discPow < 1e-12) {
          break;
        }
        das::decodeBoardKey(keys[curId], srcRows);
        const das::Board20 b = das::Board20::fromRows(srcRows);
        const das::TuckSetupInfo tucks = das::computeTuckSetupInfo(b);
        das::findPlacements10Hz(b, tucks, curPiece, gravity, pl);
        if (pl.count == 0) {
          break;
        }

        // Exact match to computeNnbPieceBackup20: compare precomputed bestOut against bestIn
        const uint32_t outWord = bestOutWords[static_cast<size_t>(curId) * das::NUM_PIECES
                                              + static_cast<size_t>(curPiece)];
        const bool haveBestOut = das::isTerminalPayoff(outWord);
        const double bestOutQ = haveBestOut ? das::unpackTerminalPayoff(outWord) : 0.0;

        bool haveBestIn = false;
        double bestInQ = 0.0;
        uint32_t bestInCid = das::INVALID_BOARD_ID;
        uint8_t bestInLc = 0;

        for (int m = 0; m < pl.count; ++m) {
          const auto &p = pl.data[m];
          const uint8_t lc = das::applyPlacement20(b, curPiece, p.rot, p.x, p.y, afterRows);
          const int sr =
              (lc == 0)
                  ? std::max(0, std::min(static_cast<int>(b.topNonEmptyRow), static_cast<int>(p.y)))
                  : 0;
          das::BoardKey ak{};
          const bool fitsKey = das::encodeBoardKey(afterRows, ak, sr);
          const uint32_t cid = fitsKey ? index.find(ak) : das::INVALID_BOARD_ID;
          if (cid != das::INVALID_BOARD_ID) {
            float rowVals[das::NUM_PIECES];
            savedTb.copyPieceValuesAt(static_cast<uint64_t>(cid), rowVals);
            const double cont = static_cast<double>(rowVals[curPiece]);
            const double q = das::REWARD_NORM_TETRIS[lc] + disc.f[lc] * cont;
            if (!haveBestIn || q > bestInQ) {
              haveBestIn = true;
              bestInQ = q;
              bestInCid = cid;
              bestInLc = lc;
            }
          }
        }

        // Exact tie-breaking: bestOut wins exact ties against bestIn (solver_20row.hpp:3435-3441)
        const bool chooseIn = haveBestIn && (!haveBestOut || bestInQ > bestOutQ);
        ++steps;
        if (chooseIn) {
          totalRet += discPow * das::REWARD_NORM_TETRIS[bestInLc];
          discPow *= disc.f[bestInLc];
          curId = bestInCid;
          curPiece = rng.sampleNextPiece(rngMode, curPiece);
        } else {
          if (haveBestOut) {
            totalRet += discPow * bestOutQ;
            exited = true;
          }
          break;
        }
      }
      returns[static_cast<size_t>(g)] = totalRet;
      stepsArr[static_cast<size_t>(g)] = steps;
      exitedArr[static_cast<size_t>(g)] = exited ? 1 : 0;
    }
  };

  std::vector<std::thread> ths;
  for (int t = 0; t < nT; ++t) {
    ths.emplace_back(worker, t);
  }
  for (auto &th : ths) {
    th.join();
  }

  double sum = 0.0, sumSteps = 0.0;
  int sumExit = 0;
  for (int g = 0; g < numGames; ++g) {
    sum += returns[static_cast<size_t>(g)];
    sumSteps += static_cast<double>(stepsArr[static_cast<size_t>(g)]);
    sumExit += exitedArr[static_cast<size_t>(g)];
  }
  const double n = static_cast<double>(numGames);
  out.meanReturn = sum / n;
  // Two-pass sample variance matching solver_20row.hpp:4250-4277
  double sumSqDiff = 0.0;
  for (int g = 0; g < numGames; ++g) {
    const double d = returns[static_cast<size_t>(g)] - out.meanReturn;
    sumSqDiff += d * d;
  }
  const double var = (numGames > 1) ? (sumSqDiff / static_cast<double>(numGames - 1)) : 0.0;
  out.stdError = std::sqrt(var / n);
  const double diff = std::abs(out.meanReturn - emptyVal);
  if (out.stdError > 1e-12) {
    out.zScore = diff / out.stdError;
  } else {
    out.zScore = (diff <= 1e-6) ? 0.0 : std::numeric_limits<double>::infinity();
  }
  out.meanSteps = sumSteps / n;
  out.exitRate = 100.0 * static_cast<double>(sumExit) / n;
  return out;
}

} // namespace

int main(int argc, char **argv) {
  std::string inTbPath;
  std::string bestOutPath;
  std::string outTbPath;
  int threads = 10;
  int maxOuter = 40;
  int innerSweeps = 40;
  int mcGames = 4000;
  double tol = 1e-5;
  double innerStopRatio = 5e-4;
  double minMcSteps = 0.0;
  bool failOnHoles = false;
  uint64_t mcSeed = 42000000ULL;

  for (int i = 1; i < argc; ++i) {
    std::string_view arg(argv[i]);
    auto getVal = [&](std::string_view pfx) -> std::string_view { return arg.substr(pfx.size()); };
    if (arg.rfind("--in-tb=", 0) == 0) {
      inTbPath = std::string(getVal("--in-tb="));
    } else if (arg.rfind("--best-out=", 0) == 0) {
      bestOutPath = std::string(getVal("--best-out="));
    } else if (arg.rfind("--out=", 0) == 0) {
      outTbPath = std::string(getVal("--out="));
    } else if (arg.rfind("--threads=", 0) == 0) {
      if (!parseIntStrict(getVal("--threads="), threads)) {
        std::fprintf(stderr, "Invalid --threads\n");
        return 1;
      }
    } else if (arg.rfind("--max-outer=", 0) == 0) {
      if (!parseIntStrict(getVal("--max-outer="), maxOuter)) {
        std::fprintf(stderr, "Invalid --max-outer\n");
        return 1;
      }
    } else if (arg.rfind("--tol=", 0) == 0) {
      if (!parseDoubleStrict(getVal("--tol="), tol)) {
        std::fprintf(stderr, "Invalid --tol\n");
        return 1;
      }
    } else if (arg.rfind("--mc-games=", 0) == 0) {
      if (!parseIntStrict(getVal("--mc-games="), mcGames)) {
        std::fprintf(stderr, "Invalid --mc-games\n");
        return 1;
      }
    } else if (arg.rfind("--min-mc-steps=", 0) == 0) {
      if (!parseDoubleStrict(getVal("--min-mc-steps="), minMcSteps) || minMcSteps < 0.0) {
        std::fprintf(stderr, "Invalid --min-mc-steps\n");
        return 1;
      }
    } else if (arg == "--fail-on-holes") {
      failOnHoles = true;
    } else {
      std::fprintf(stderr, "Unknown arg: %s\n", argv[i]);
      return 1;
    }
  }
  if (inTbPath.empty()
      || bestOutPath.empty()
      || outTbPath.empty()
      || threads <= 0
      || maxOuter <= 0
      || tol <= 0.0
      || mcGames < 0) {
    std::fprintf(stderr, "Invalid/missing args. Required: --in-tb --best-out --out (threads>=1, "
                         "max-outer>=1, tol>0, mc-games>=0)\n");
    return 1;
  }

  das::MappedNnbTablebase initTb;
  std::string err;
  if (!initTb.open(inTbPath, &err, false)) {
    std::fprintf(stderr, "Failed opening --in-tb: %s\n", err.c_str());
    return 1;
  }
  const size_t n = static_cast<size_t>(initTb.size());
  if (n == 0 || n >= static_cast<size_t>(das::INVALID_BOARD_ID)) {
    std::fprintf(stderr, "Invalid --in-tb board count: %zu\n", n);
    return 1;
  }
  const double gamma = initTb.gamma();
  const int level = initTb.level();
  const int gravity = initTb.gravity();
  const das::RngMode rngMode = initTb.rngMode();
  const das::DiscountMode discMode = initTb.discountMode();

  std::vector<das::BoardKey> sortedKeys(n);
  for (size_t i = 0; i < n; ++i) {
    sortedKeys[i] = initTb.keyAt(static_cast<uint64_t>(i));
  }
  const uint64_t keysHash = computeKeysHash(sortedKeys.data(), n);

  // Load and strictly validate SRNBO001 pre-scored bestOutStore
  BestOutHeaderV1 bHdr{};
  das::detail::PolicyActionStore20 bestOutStore;
  if (!bestOutStore.init(n, false, &err, das::NUM_PIECES)) {
    std::fprintf(stderr, "Failed init bestOutStore: %s\n", err.c_str());
    return 1;
  }
  {
    std::ifstream ifs(bestOutPath, std::ios::binary);
    if (!ifs) {
      std::fprintf(stderr, "Cannot open --best-out: %s\n", bestOutPath.c_str());
      return 1;
    }
    ifs.read(reinterpret_cast<char *>(&bHdr), sizeof(bHdr));
    if (!ifs || std::memcmp(bHdr.magic, "SRNBO001", 8) != 0) {
      std::fprintf(stderr, "Invalid SRNBO001 header in %s\n", bestOutPath.c_str());
      return 1;
    }
    if (bHdr.numBoards != static_cast<uint64_t>(n)
        || bHdr.keysHash != keysHash
        || !std::isfinite(bHdr.gamma)
        || std::abs(bHdr.gamma - gamma) > 1e-9
        || !std::isfinite(bHdr.margin)
        || bHdr.margin < 0.0
        || static_cast<int>(bHdr.level) != level
        || bHdr.discountMode != static_cast<uint32_t>(discMode)) {
      std::fprintf(stderr,
                   "Mismatch between --in-tb and --best-out! boards=%llu/%zu hash=%llx/%llx "
                   "gamma=%.5f/%.5f margin=%.4f level=%u/%d discMode=%u/%u\n",
                   static_cast<unsigned long long>(bHdr.numBoards), n,
                   static_cast<unsigned long long>(bHdr.keysHash),
                   static_cast<unsigned long long>(keysHash), bHdr.gamma, gamma, bHdr.margin,
                   bHdr.level, level, bHdr.discountMode, static_cast<unsigned>(discMode));
      return 1;
    }
    uint32_t *dst = bestOutStore.beginWriteChunk(0, n);
    ifs.read(reinterpret_cast<char *>(dst),
             static_cast<std::streamsize>(n * das::NUM_PIECES * sizeof(uint32_t)));
    if (!ifs
        || ifs.peek() != std::ifstream::traits_type::eof()
        || !bestOutStore.finishWriteChunk(0, n, &err)) {
      std::fprintf(stderr, "Payload size/read mismatch loading --best-out %s\n",
                   bestOutPath.c_str());
      return 1;
    }
  }

  das::FlatBoardIndex index;
  if (!index.build(sortedKeys, &err)) {
    std::fprintf(stderr, "Failed building FlatBoardIndex: %s\n", err.c_str());
    return 1;
  }

  das::detail::PolicyActionStore20 policyStore;
  if (!policyStore.init(n, false, &err, das::NUM_PIECES)) {
    std::fprintf(stderr, "Failed init policyStore: %s\n", err.c_str());
    return 1;
  }

  constexpr size_t vpb = das::NUM_PIECES;
  std::vector<double> vCur((n + 1) * vpb, 0.0);
  std::vector<double> vNext((n + 1) * vpb, 0.0);
  size_t warmMatched = 0;
  initTb.adviseSequential();
  if (!das::detail::initializeNnbValuesFromWarmStart(sortedKeys, initTb, 1.0, vCur, warmMatched,
                                                     err)) {
    std::fprintf(stderr, "Warm-start failed: %s\n", err.c_str());
    return 1;
  }
  initTb.close();

  const auto transProb = das::detail::buildTransitionProbMatrix(rngMode);
  std::array<double, das::NUM_PIECES> openingProb{};
  for (int c = 0; c < das::NUM_PIECES; ++c) {
    openingProb[static_cast<size_t>(c)] = das::openingPieceProb(rngMode, c);
  }
  const das::StepDiscountTable20 disc = das::StepDiscountTable20::make(gamma, discMode);
  das::detail::PersistentWorkerPool pool(threads);
  const uint32_t emptyId = index.find(das::EMPTY_BOARD_KEY);
  auto currentEmptyEv = [&]() -> double {
    if (emptyId == das::INVALID_BOARD_ID) {
      return das::MISSING_BOARD_VALUE;
    }
    double ev = 0.0;
    const double *row = &vCur[static_cast<size_t>(emptyId) * vpb];
    for (int c = 0; c < das::NUM_PIECES; ++c) {
      ev += openingProb[static_cast<size_t>(c)] * row[c];
    }
    return ev;
  };

  std::printf("Solving NNB SRTBN002 from pre-scored SRNBO001: boards=%zu level=%d gamma=%.5f "
              "margin=%.3f topK=%u warmMatched=%zu threads=%d\n",
              n, level, gamma, bHdr.margin, bHdr.topK, warmMatched, threads);
  std::fflush(stdout);

  const auto tStart = std::chrono::steady_clock::now();
  PrecomputedNnbBoundaryFn dummyBound{};
  bool converged = false;
  int outerDone = 0;
  int totalInner = 0;
  double maxV = 0.0;
  const double divergenceGuard = 100.0;

  for (int outer = 1; outer <= maxOuter; ++outer) {
    const auto tIter = std::chrono::steady_clock::now();
    double outerDiff = 0.0;
    double outerMaxV = 0.0;
    if (!das::detail::runNnbPolicyImprovementSweep20(sortedKeys, gravity, index, transProb, disc,
                                                     dummyBound, nullptr, &bestOutStore,
                                                     /*writeBestOut=*/false, pool, 512, vCur, vNext,
                                                     policyStore, outerDiff, outerMaxV, err)) {
      std::fprintf(stderr, "Policy improvement failed: %s\n", err.c_str());
      return 1;
    }
    vCur.swap(vNext);
    outerDone = outer;
    maxV = outerMaxV;
    if (outerMaxV > divergenceGuard) {
      std::fprintf(stderr, "ERROR: Divergence guard tripped (outer) maxV=%.4f\n", outerMaxV);
      return 1;
    }

    int innerRan = 0;
    double lastInnerDiff = 0.0;
    if (outerDiff > tol && innerSweeps > 0) {
      const double innerStop = std::max(tol * innerStopRatio, outerDiff * innerStopRatio);
      for (int inner = 1; inner <= innerSweeps; ++inner) {
        double innerDiff = 0.0;
        double innerMaxV = 0.0;
        if (!das::detail::runNnbPolicyEvalSweep20(n, transProb, disc, pool, 512, vCur, vNext,
                                                  policyStore, innerDiff, innerMaxV, err)) {
          std::fprintf(stderr, "Policy eval failed: %s\n", err.c_str());
          return 1;
        }
        vCur.swap(vNext);
        ++innerRan;
        ++totalInner;
        lastInnerDiff = innerDiff;
        maxV = innerMaxV;
        if (innerMaxV > divergenceGuard) {
          std::fprintf(stderr, "ERROR: Divergence guard tripped (inner) maxV=%.4f\n", innerMaxV);
          return 1;
        }
        if (innerDiff <= innerStop) {
          break;
        }
      }
    }
    const double iterSec =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - tIter).count();
    std::printf("[nnb-mpi] outer=%2d inner=%3d outerDiff=%.3e innerDiff=%.3e maxV=%.4f "
                "E[V(0)]=%.6f (%.2fs)\n",
                outer, innerRan, outerDiff, lastInnerDiff, maxV, currentEmptyEv(), iterSec);
    std::fflush(stdout);
    if (outerDiff <= tol) {
      converged = true;
      break;
    }
  }

  std::vector<double>().swap(vNext);
  policyStore.close();

  double bellmanRes = 0.0;
  if (!das::detail::computeExactNnbBellmanResidual20(sortedKeys, gravity, index, transProb, disc,
                                                     dummyBound, &bestOutStore, pool, 512, vCur,
                                                     bellmanRes, err)) {
    std::fprintf(stderr, "Residual check failed: %s\n", err.c_str());
    return 1;
  }

  const double emptyVal = currentEmptyEv();
  vCur.resize(n * vpb);
  const double totalSec =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count();

  const auto maxSummary = das::summarizeMaxValueBoardNnb20(sortedKeys, vCur, gamma, discMode);
  const auto hdr = das::makeNnbHeader(static_cast<uint64_t>(n), rngMode, level, gamma, discMode,
                                      emptyVal, bellmanRes);
  // Persist solved tablebase atomically BEFORE checking any failure gates!
  if (!das::writeNnbTablebase(outTbPath, hdr, sortedKeys, vCur, &err)) {
    std::fprintf(stderr, "Error saving --out: %s\n", err.c_str());
    return 1;
  }

  // Free float64 vCur before reloading saved float32 TB for exact post-write Soft-MC verification
  std::vector<double>().swap(vCur);

  std::printf("DONE solve_nnb_from_bestout -> %s\n"
              "  Converged: %s | outer=%d inner=%d | warmMatched=%zu | margin=%.3f topK=%u\n"
              "  E[V(0)]: %.6f | maxV: %.6f (theoreticalMax=%.4f) | residual: %.3e | %.2fs\n",
              outTbPath.c_str(), converged ? "YES" : "NO", outerDone, totalInner, warmMatched,
              bHdr.margin, bHdr.topK, emptyVal, maxV, maxSummary.theoreticalMax, bellmanRes,
              totalSec);
  if (maxSummary.found) {
    std::printf(
        "  maxVBoard: idx=%zu prev=%c H=%d holes=%d surf=[%d,%d,%d,%d,%d,%d,%d,%d,%d,%d] %s\n",
        maxSummary.boardIndex, das::PIECE_CHARS[maxSummary.pieceIndex], maxSummary.maxHeight,
        maxSummary.numHoles, maxSummary.surface[0], maxSummary.surface[1], maxSummary.surface[2],
        maxSummary.surface[3], maxSummary.surface[4], maxSummary.surface[5], maxSummary.surface[6],
        maxSummary.surface[7], maxSummary.surface[8], maxSummary.surface[9],
        maxSummary.exceedsTheoreticalMax ? "EXCEEDS_THEORETICAL_MAX!" : "ok");
    if (maxSummary.hasHoles) {
      std::fprintf(
          stderr,
          "WARNING: maxVBoard has holes=%d (possible OOD boundary overestimation / spire!)\n",
          maxSummary.numHoles);
    }
  }

  bool mcFailed = false;
  bool stepsFailed = false;
  if (mcGames > 0) {
    das::MappedNnbTablebase savedTb;
    if (!savedTb.open(outTbPath, &err, false)) {
      std::fprintf(stderr, "ERROR: Failed reloading saved TB for Soft-MC: %s\n", err.c_str());
      return 1;
    }
    const uint32_t *words = bestOutStore.readChunk(0, n, &err);
    if (words == nullptr) {
      std::fprintf(stderr, "ERROR: bestOutStore.readChunk failed: %s\n", err.c_str());
      return 1;
    }
    const auto mc = runPrecomputedSoftMc(sortedKeys, index, savedTb, words, gravity, disc, rngMode,
                                         mcGames, mcSeed, threads, emptyVal);
    savedTb.close();
    const bool pass = std::isfinite(mc.zScore) && (mc.zScore <= 3.5);
    mcFailed = !pass;
    stepsFailed = (minMcSteps > 0.0) && (mc.meanSteps < minMcSteps);
    std::printf("  Soft-MC (%dg, seed=%llu): mean=%.6f +/- %.6f vs E[V(0)]=%.6f (z=%.2f %s) "
                "steps=%.2f outTerm=%.2f%%\n",
                mc.numGames, static_cast<unsigned long long>(mcSeed), mc.meanReturn, mc.stdError,
                emptyVal, mc.zScore, pass ? "PASS" : "FAIL", mc.meanSteps, mc.exitRate);
    if (stepsFailed) {
      std::fprintf(stderr, "WARNING: Soft-MC meanSteps=%.2f < --min-mc-steps=%.2f\n", mc.meanSteps,
                   minMcSteps);
    }
  }
  std::fflush(stdout);

  if (maxSummary.exceedsTheoreticalMax) {
    std::fprintf(stderr, "ERROR: Saved tablebase exceeded theoreticalMax!\n");
    return 3;
  }
  if (!converged) {
    std::fprintf(stderr, "ERROR: Solver did not converge within maxOuter=%d (saved TB retained).\n",
                 maxOuter);
    return 4;
  }
  if (mcFailed) {
    std::fprintf(stderr, "ERROR: Soft-MC verification failed (z > 3.5); saved TB retained at %s.\n",
                 outTbPath.c_str());
    return 2;
  }
  if (failOnHoles && maxSummary.hasHoles) {
    std::fprintf(stderr, "ERROR: maxVBoard has holes=%d (--fail-on-holes); saved TB retained.\n",
                 maxSummary.numHoles);
    return 5;
  }
  if (stepsFailed) {
    std::fprintf(stderr,
                 "ERROR: Soft-MC steps collapsed below --min-mc-steps; saved TB retained.\n");
    return 6;
  }
  return 0;
}
