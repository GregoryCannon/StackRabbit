// Phase 1 Step 1.2: Multi-threaded C++ harvester for Anchor 3 (max5 = 14, 30 Hz L19).
// Uses matched pl975_tb2_g2_9m.tb.bin + pl975_tb2_g2_mixed_nonfits_9m.nn.bin (outMargin = 0.15)
// to generate leak-free SRDV0001 value datasets ((S, A) via CRN stop-at-neutral rollouts,
// hNeut = 8, rho = 0.8507, maxSteps = 120) and SRDD0001 2-ply NNB Q-ranking decision datasets.
//
// Compile:
//   clang++ -O3 -std=c++17 -Wall -Wextra -Werror -pthread \
//     -I experimental/das_tablebase experimental/cpp_distill/harvest_anchor30hz.cpp \
//     -o build/cpp_distill/harvest_anchor30hz
//
// Usage:
//   ./build/cpp_distill/harvest_anchor30hz --out-dir=build/cpp_distill/data/phase1 \
//     --split=val --scale=1.0 --threads=8 [--resume] [--repo-root=.]

#include "distill_common.hpp"
#include "../das_tablebase/nnue_20row.hpp"
#include "../das_tablebase/tablebase_io_20row.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr int kHNeut = 8;
constexpr int kMaxSteps = 120;
constexpr double kRhoEmp = 0.8507;
constexpr double kGamma = 0.975;
constexpr double kOutMargin = 0.15;

struct Teacher30Hz {
  das::IndexedDasTablebase tb9m;
  das::TinyDasNet nn;
  double vEmpty = 0.0;

  bool load(const std::string &repoRoot, std::string &err) {
    const std::string prefix = (repoRoot.empty() || repoRoot == ".") ? "" : (repoRoot + "/");
    if (!tb9m.open(prefix + "experimental/das_tablebase/data/l19_30hz/pl975_tb2_g2_9m.tb.bin", &err))
      return false;
    if (!nn.loadAnyMode(
            prefix + "experimental/das_tablebase/data/l19_30hz/pl975_tb2_g2_mixed_nonfits_9m.nn.bin",
            &err))
      return false;
    uint16_t emptyRows[das::BOARD_ROWS] = {};
    vEmpty = evalExpectedNnb(emptyRows, -1);
    return true;
  }

  // Exact NB continuation V(b, nextPiece) with spawn-collision (!hasAnyLegalMove -> 0.0) gate
  double evalNb(const uint16_t rows[das::BOARD_ROWS], int nextPiece) const noexcept {
    if (((rows[0] | rows[1]) & 0x0FCU) != 0U) {
      const das::Board20 b = das::Board20::fromRows(rows);
      if (!das::hasAnyLegalMove(b, nextPiece, das::GRAVITY_L19, das::InputSpeed::Hz30)) {
        return 0.0;
      }
    }
    das::BoardKey key{};
    if (das::encodeBoardKey(rows, key, 0)) {
      float v = 0.0f;
      if (tb9m.lookupPiece(key, nextPiece, v)) {
        return static_cast<double>(v);
      }
    }
    return std::max(0.0, static_cast<double>(nn.evalPiece(rows, nextPiece)) - kOutMargin);
  }

  // Exact 2-ply NNB continuation E_{n | prev}[V_NB(b, n)] with per-piece spawn-collision gate
  double evalExpectedNnb(const uint16_t rows[das::BOARD_ROWS], int prevPiece) const noexcept {
    const uint8_t aliveMask =
        distill::computePieceAliveMask(rows, das::GRAVITY_L19, das::InputSpeed::Hz30);
    if (aliveMask == 0U) return 0.0;

    das::BoardKey key{};
    float row[das::NUM_PIECES];
    bool hit = false;
    if (das::encodeBoardKey(rows, key, 0)) {
      hit = tb9m.lookup(key, row);
    }
    if (!hit) {
      nn.evalAll(rows, row);
      for (int p = 0; p < das::NUM_PIECES; ++p) {
        row[p] = static_cast<float>(std::max(0.0, static_cast<double>(row[p]) - kOutMargin));
      }
    }
    for (int p = 0; p < das::NUM_PIECES; ++p) {
      if (((aliveMask >> p) & 1U) == 0U) {
        row[p] = 0.0f;
      }
    }
    double sum = 0.0;
    if (prevPiece >= 0 && prevPiece < das::NUM_PIECES) {
      for (int p = 0; p < das::NUM_PIECES; ++p) {
        sum += (static_cast<double>(das::NES_TRANSITION_NUM[prevPiece][p]) /
                static_cast<double>(das::NES_TRANSITION_DENOM)) *
               static_cast<double>(row[p]);
      }
    } else {
      for (int p = 0; p < das::NUM_PIECES; ++p) {
        sum += das::NES_STATIONARY_PROB[p] * static_cast<double>(row[p]);
      }
    }
    return sum;
  }

  bool pickMoveFromPlacements(const das::Board20 &b, const das::PlacementList &pl, int curPiece,
                              int nextPiece, uint16_t outAfter[das::BOARD_ROWS],
                              int &outLc) const noexcept {
    if (pl.count == 0) return false;
    double bestQ = -1e18;
    uint16_t bestRows[das::BOARD_ROWS] = {};
    int bestLc = 0;
    uint16_t after[das::BOARD_ROWS];
    for (int i = 0; i < pl.count; ++i) {
      const auto &mv = pl.data[i];
      const int lc = das::applyPlacement20(b, curPiece, mv.rot, mv.x, mv.y, after);
      const double r = static_cast<double>(distill::nesClearRewardTeq(lc));
      const double disc =
          distill::PER_LINE_STEP_TIEBREAK * ((lc == 0) ? 1.0 : std::pow(kGamma, static_cast<double>(lc)));
      const double q = r + disc * evalNb(after, nextPiece);
      if (q > bestQ) {
        bestQ = q;
        bestLc = lc;
        std::memcpy(bestRows, after, sizeof(bestRows));
      }
    }
    std::memcpy(outAfter, bestRows, sizeof(bestRows));
    outLc = bestLc;
    return true;
  }

  bool pickMoveNb(const uint16_t rows[das::BOARD_ROWS], int curPiece, int nextPiece,
                  uint16_t outAfter[das::BOARD_ROWS], int &outLc) const noexcept {
    const das::Board20 b = das::Board20::fromRows(rows);
    das::PlacementList pl;
    das::findPlacements(b, curPiece, das::GRAVITY_L19, pl, das::InputSpeed::Hz30);
    return pickMoveFromPlacements(b, pl, curPiece, nextPiece, outAfter, outLc);
  }
};

struct RawCandidateBoard {
  uint16_t rows[das::BOARD_ROWS];
  uint8_t stratum;
};

struct RawDecisionParent {
  uint16_t rows[das::BOARD_ROWS];
  uint8_t curPiece;
  uint8_t stratum;
};

static uint8_t classifyStratum(const uint16_t rows[das::BOARD_ROWS]) noexcept {
  const auto m = distill::computeBoardMetrics(rows);
  if (distill::isNeutralMetrics(m, kHNeut)) return distill::STRATUM_NEUTRAL;
  if (m.maxAll >= 13) return distill::STRATUM_HIGH_CRISIS;
  if (m.numHoles >= 1) return distill::STRATUM_DIG;
  return distill::STRATUM_CLEAN_ABOVE;
}

static bool hasValidExistingValFile(const std::string &path, uint32_t minCount) {
  distill::DistillValFileHeader hdr{};
  std::vector<distill::DistillValRecord> recs;
  if (!distill::readValFile(path, hdr, recs)) return false;
  return hdr.count >= minCount;
}

static bool hasValidExistingDecFile(const std::string &path, uint32_t minCount) {
  distill::DistillDecFileHeader hdr{};
  std::vector<distill::DistillDecMeta> metas;
  std::vector<distill::DistillCandRecord> cands;
  if (!distill::readDecFile(path, hdr, metas, cands)) return false;
  return hdr.numDecisions >= minCount;
}

static bool runSplitHarvest(const Teacher30Hz &teacher, const char *splitName,
                            const std::string &outDir, uint64_t seed, int targetNeut,
                            int targetCleanAbove, int targetDig, int targetHigh, int targetSynth,
                            int crnTrials, int targetDecisions, int numThreads, bool resume,
                            const distill::ExclusionSet &excl) {
  const std::string valPath = outDir + "/val_a14_" + splitName + ".bin";
  const std::string decPath = outDir + "/dec_a14_" + splitName + ".bin";
  const int reqValTotal = targetNeut + targetCleanAbove + targetDig + targetHigh + targetSynth;
  const uint32_t minValCount =
      static_cast<uint32_t>(std::max(1, (reqValTotal * 80) / 100));
  const uint32_t minDecCount =
      static_cast<uint32_t>(std::max(1, (targetDecisions * 80) / 100));
  const bool skipVal = resume && hasValidExistingValFile(valPath, minValCount);
  const bool skipDec = resume && hasValidExistingDecFile(decPath, minDecCount);
  if (skipVal && skipDec) {
    std::printf("[30Hz %s] --resume: skipping already-complete %s & %s\n", splitName,
                valPath.c_str(), decPath.c_str());
    return true;
  }

  auto t0 = std::chrono::steady_clock::now();
  const int targets[5] = {
      skipVal ? 0 : targetNeut,
      skipVal ? 0 : targetCleanAbove,
      skipVal ? 0 : targetDig,
      skipVal ? 0 : targetHigh,
      skipVal ? 0 : targetSynth,
  };
  const int totalValTarget = targets[0] + targets[1] + targets[2] + targets[3] + targets[4];
  const int effTargetDec = skipDec ? 0 : targetDecisions;
  // Oversample decision parents by 20% to absorb post-expansion exclusion attrition cleanly.
  const int decParentCap =
      (effTargetDec > 0) ? (effTargetDec + std::max(4, effTargetDec / 5)) : 0;

  std::printf("\n[30Hz %s] targetVal=%d (neut=%d clean=%d dig=%d high=%d synth=%d, K=%d) | targetDec=%d\n",
              splitName, totalValTarget, targets[0], targets[1], targets[2], targets[3],
              targets[4], crnTrials, effTargetDec);

  distill::RowsOnlySet localValSeen;
  distill::RowsOnlySet localDecSeen;
  std::vector<RawCandidateBoard> valBoards;
  valBoards.reserve(static_cast<size_t>(totalValTarget));
  std::vector<RawDecisionParent> decParents;
  decParents.reserve(static_cast<size_t>(decParentCap));

  int counts[5] = {};
  int decCounts[4] = {};
  int decTargets[4] = {0, 0, 0, 0};
  if (decParentCap > 0) {
    decTargets[0] = (decParentCap * 30) / 100;
    decTargets[1] = (decParentCap * 25) / 100;
    decTargets[2] = (decParentCap * 30) / 100;
    decTargets[3] = decParentCap - decTargets[0] - decTargets[1] - decTargets[2];
    if (decTargets[0] == 0 && decParentCap >= 4) {
      decTargets[0] = decTargets[1] = decTargets[2] = decParentCap / 4;
      decTargets[3] = decParentCap - 3 * (decParentCap / 4);
    }
  }

  das::Rng rng(seed);
  // 1a. Synthetic tall/spire/wreck boards first (disjoint from excl and deduplicated in localValSeen)
  for (int guard = 0; counts[4] < targets[4] && guard < targets[4] * 12; ++guard) {
    uint16_t buf[das::BOARD_ROWS];
    if (!distill::sampleSyntheticTallBoard(rng, /*max5=*/14, &excl, buf)) continue;
    const auto key = distill::RowsOnlyKey::fromRows(buf);
    if (!localValSeen.insert(key).second) continue;
    RawCandidateBoard cb{};
    std::memcpy(cb.rows, buf, sizeof(buf));
    cb.stratum = distill::STRATUM_SYNTH_TALL;
    valBoards.push_back(cb);
    counts[4]++;
  }

  // 1b. Gameplay trajectories with adaptive epsilon shifting & stall breaker
  const int maxGames = std::max(800, std::max(totalValTarget, decParentCap) * 2);
  int prevTotalCollected = counts[0] + counts[1] + counts[2] + counts[3] +
                           static_cast<int>(decParents.size());
  int staleBatches = 0;

  for (int g = 0; g < maxGames; ++g) {
    const bool needLow = (counts[0] < targets[0] || counts[1] < targets[1] ||
                          decCounts[0] < decTargets[0] || decCounts[1] < decTargets[1]);
    const bool needHigh = (counts[2] < targets[2] || counts[3] < targets[3] ||
                           decCounts[2] < decTargets[2] || decCounts[3] < decTargets[3]);
    if (!needLow && !needHigh) break;

    // Adaptive epsilon: shift smoothly toward high eps when only dig/crisis remain, or low eps otherwise
    double epsCycle[4];
    if (needHigh && !needLow) {
      epsCycle[0] = 0.25;
      epsCycle[1] = 0.40;
      epsCycle[2] = 0.55;
      epsCycle[3] = 0.70;
    } else if (needLow && !needHigh) {
      epsCycle[0] = 0.0;
      epsCycle[1] = 0.03;
      epsCycle[2] = 0.08;
      epsCycle[3] = 0.14;
    } else {
      epsCycle[0] = 0.0;
      epsCycle[1] = 0.08;
      epsCycle[2] = 0.22;
      epsCycle[3] = 0.45;
    }
    const double eps = epsCycle[g & 3];
    const int maxPlies = (eps == 0.0) ? 240 : 180;
    const bool liftDecStride = (needHigh && !needLow);

    uint16_t rows[das::BOARD_ROWS] = {};
    int curP = rng.sampleOpeningPiece(das::RngMode::Nes);
    int nextP = rng.sampleNextPiece(das::RngMode::Nes, curP);

    for (int ply = 0; ply < maxPlies; ++ply) {
      const das::Board20 b = das::Board20::fromRows(rows);
      das::PlacementList pl;
      das::findPlacements(b, curP, das::GRAVITY_L19, pl, das::InputSpeed::Hz30);
      if (pl.count == 0) break;

      if (ply >= 3 && static_cast<int>(decParents.size()) < decParentCap &&
          (liftDecStride || (ply % 2 == 0))) {
        const uint8_t st = classifyStratum(rows);
        if (st < 4 && decCounts[st] < decTargets[st] && !excl.contains(rows)) {
          const auto key = distill::RowsOnlyKey::fromRows(rows);
          if (localDecSeen.insert(key).second) {
            RawDecisionParent dp{};
            std::memcpy(dp.rows, rows, sizeof(rows));
            dp.curPiece = static_cast<uint8_t>(curP);
            dp.stratum = st;
            decParents.push_back(dp);
            decCounts[st]++;
          }
        }
      }

      uint16_t after[das::BOARD_ROWS];
      int lc = 0;
      const double u = static_cast<double>(rng.nextU64() & 0xFFFFFFULL) / 16777216.0;
      if (eps > 0.0 && u < eps) {
        const auto &mv = pl.data[rng.nextInt(pl.count)];
        lc = das::applyPlacement20(b, curP, mv.rot, mv.x, mv.y, after);
      } else {
        if (!teacher.pickMoveFromPlacements(b, pl, curP, nextP, after, lc)) break;
      }
      std::memcpy(rows, after, sizeof(rows));
      curP = nextP;
      nextP = rng.sampleNextPiece(das::RngMode::Nes, curP);

      if (ply >= 2 && !skipVal) {
        const uint8_t st = classifyStratum(rows);
        if (st < 4 && counts[st] < targets[st] && !excl.contains(rows)) {
          const auto key = distill::RowsOnlyKey::fromRows(rows);
          if (localValSeen.insert(key).second) {
            RawCandidateBoard cb{};
            std::memcpy(cb.rows, rows, sizeof(rows));
            cb.stratum = st;
            valBoards.push_back(cb);
            counts[st]++;
          }
        }
      }
    }

    if ((g + 1) % 500 == 0) {
      const int curTotal = counts[0] + counts[1] + counts[2] + counts[3] +
                           static_cast<int>(decParents.size());
      const int gained = curTotal - prevTotalCollected;
      const int rem = (targets[0] - counts[0]) + (targets[1] - counts[1]) +
                      (targets[2] - counts[2]) + (targets[3] - counts[3]) +
                      (decParentCap - static_cast<int>(decParents.size()));
      std::printf("    [sample g=%d] val=(%d/%d,%d/%d,%d/%d,%d/%d) dec=(%d/%d,%d/%d,%d/%d,%d/%d)\n",
                  g + 1, counts[0], targets[0], counts[1], targets[1], counts[2], targets[2],
                  counts[3], targets[3], decCounts[0], decTargets[0], decCounts[1], decTargets[1],
                  decCounts[2], decTargets[2], decCounts[3], decTargets[3]);
      std::fflush(stdout);
      if (gained < std::max(5, rem / 200)) {
        staleBatches++;
        if (staleBatches >= 4) {
          std::printf("    [WARN] Sampling stalled after %d games (remaining=%d); proceeding.\n",
                      g + 1, rem);
          break;
        }
      } else {
        staleBatches = 0;
      }
      prevTotalCollected = curTotal;
    }
  }

  const double sampleSec =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("  Sampled %zu val boards (neut=%d/%d clean=%d/%d dig=%d/%d high=%d/%d synth=%d/%d) & %zu dec parents in %.2fs\n",
              valBoards.size(), counts[0], targets[0], counts[1], targets[1], counts[2], targets[2],
              counts[3], targets[3], counts[4], targets[4], decParents.size(), sampleSec);

  // 2. Label value boards in parallel across `numThreads`
  if (!skipVal) {
    auto tVal = std::chrono::steady_clock::now();
    std::vector<distill::DistillValRecord> valRecs(valBoards.size());
    std::vector<std::array<uint64_t, 5>> threadTimeouts(static_cast<size_t>(numThreads));
    std::vector<std::array<uint64_t, 5>> threadTrials(static_cast<size_t>(numThreads));
    {
      std::vector<std::thread> workers;
      for (int tid = 0; tid < numThreads; ++tid) {
        workers.emplace_back([&, tid]() {
          auto &tTo = threadTimeouts[static_cast<size_t>(tid)];
          auto &tTr = threadTrials[static_cast<size_t>(tid)];
          tTo.fill(0);
          tTr.fill(0);
          for (size_t i = static_cast<size_t>(tid); i < valBoards.size();
               i += static_cast<size_t>(numThreads)) {
            const auto &cb = valBoards[i];
            distill::DistillValRecord rec{};
            std::memcpy(rec.rows, cb.rows, sizeof(rec.rows));
            rec.anchorId = distill::ANCHOR_30HZ_L19;
            rec.stratum = cb.stratum;
            rec.prevPiece = -1;

            if (distill::isNeutralBoard(cb.rows, kHNeut)) {
              rec.S = 1.0f;
              rec.A = static_cast<float>(teacher.evalExpectedNnb(cb.rows, -1) - teacher.vEmpty);
              rec.numTrials = 0;
            } else {
              double sumAlive = 0.0;
              double sumA = 0.0;
              for (int k = 0; k < crnTrials; ++k) {
                das::Rng trng(distill::mixTrialSeed(seed + 1000000ULL, static_cast<uint64_t>(i),
                                                    static_cast<uint64_t>(k)));
                uint16_t cur[das::BOARD_ROWS];
                std::memcpy(cur, cb.rows, sizeof(cur));
                int cp = trng.sampleOpeningPiece(das::RngMode::Nes);
                int np = trng.sampleNextPiece(das::RngMode::Nes, cp);
                int pp = -1;
                double rTot = 0.0;
                int lTot = 0;
                bool alive = true;
                bool reachedNeut = false;
                for (int st = 0; st < kMaxSteps; ++st) {
                  if (distill::isNeutralBoard(cur, kHNeut)) {
                    reachedNeut = true;
                    break;
                  }
                  uint16_t nxt[das::BOARD_ROWS];
                  int lc = 0;
                  if (!teacher.pickMoveNb(cur, cp, np, nxt, lc)) {
                    alive = false;
                    break;
                  }
                  rTot += static_cast<double>(distill::nesClearRewardTeq(lc));
                  lTot += lc;
                  std::memcpy(cur, nxt, sizeof(cur));
                  pp = cp;
                  cp = np;
                  np = trng.sampleNextPiece(das::RngMode::Nes, cp);
                }
                if (alive && !reachedNeut && distill::isNeutralBoard(cur, kHNeut)) {
                  reachedNeut = true;
                }
                if (alive && !reachedNeut) {
                  // Check final-step spawn collision for `cp` so step-120 deaths never credit S=1
                  const das::Board20 bEnd = das::Board20::fromRows(cur);
                  if (!das::hasAnyLegalMove(bEnd, cp, das::GRAVITY_L19, das::InputSpeed::Hz30)) {
                    alive = false;
                  } else {
                    tTo[cb.stratum]++;
                  }
                }
                tTr[cb.stratum]++;
                if (!alive) {
                  sumA += rTot;
                } else {
                  sumAlive += 1.0;
                  const double dv = teacher.evalExpectedNnb(cur, pp) - teacher.vEmpty;
                  sumA += (rTot - (kRhoEmp / 4.0) * static_cast<double>(lTot) + dv);
                }
              }
              const double inv = 1.0 / static_cast<double>(crnTrials);
              rec.S = static_cast<float>(sumAlive * inv);
              rec.A = static_cast<float>(sumA * inv);
              rec.numTrials = static_cast<uint16_t>(crnTrials);
            }
            valRecs[i] = rec;
          }
        });
      }
      for (auto &w : workers) w.join();
    }
    const double valSec =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - tVal).count();

    std::array<uint64_t, 5> sumTo{}, sumTr{};
    for (int tid = 0; tid < numThreads; ++tid) {
      for (int s = 0; s < 5; ++s) {
        sumTo[static_cast<size_t>(s)] += threadTimeouts[static_cast<size_t>(tid)][static_cast<size_t>(s)];
        sumTr[static_cast<size_t>(s)] += threadTrials[static_cast<size_t>(tid)][static_cast<size_t>(s)];
      }
    }
    std::printf("  CRN timeouts by stratum: clean=%.2f%% dig=%.2f%% high=%.2f%% synth=%.2f%%\n",
                sumTr[1] ? 100.0 * sumTo[1] / sumTr[1] : 0.0,
                sumTr[2] ? 100.0 * sumTo[2] / sumTr[2] : 0.0,
                sumTr[3] ? 100.0 * sumTo[3] / sumTr[3] : 0.0,
                sumTr[4] ? 100.0 * sumTo[4] / sumTr[4] : 0.0);

    distill::DistillValFileHeader hdr{};
    std::memcpy(hdr.magic, distill::VAL_FILE_MAGIC, 8);
    hdr.version = 1U;
    hdr.anchorId = distill::ANCHOR_30HZ_L19;
    hdr.gravity = static_cast<uint8_t>(das::GRAVITY_L19);
    hdr.is30hz = 1U;
    hdr.hNeut = static_cast<uint8_t>(kHNeut);
    hdr.count = static_cast<uint32_t>(valRecs.size());
    hdr.rhoEmp = static_cast<float>(kRhoEmp);
    hdr.vEmpty = static_cast<float>(teacher.vEmpty);
    std::string err;
    if (!distill::writeValFileAtomic(valPath, hdr, valRecs, &err)) {
      std::fprintf(stderr, "ERROR writing %s: %s\n", valPath.c_str(), err.c_str());
      return false;
    }
    std::printf("  Labeled & saved %zu val records -> %s (%.2fs)\n", valRecs.size(),
                valPath.c_str(), valSec);
  }

  // 3. Label 2-ply NNB Q-ranking decisions in parallel
  if (!skipDec) {
    auto tDec = std::chrono::steady_clock::now();
    struct DecResult {
      bool valid = false;
      uint8_t curPiece = 0;
      uint8_t stratum = 0;
      std::vector<distill::DistillCandRecord> cands;
    };
    std::vector<DecResult> decRes(decParents.size());
    {
      std::vector<std::thread> workers;
      for (int tid = 0; tid < numThreads; ++tid) {
        workers.emplace_back([&, tid]() {
          for (size_t i = static_cast<size_t>(tid); i < decParents.size();
               i += static_cast<size_t>(numThreads)) {
            const auto &dp = decParents[i];
            const das::Board20 b = das::Board20::fromRows(dp.rows);
            das::PlacementList pl;
            das::findPlacements(b, dp.curPiece, das::GRAVITY_L19, pl, das::InputSpeed::Hz30);
            if (pl.count < 2) continue;

            DecResult dr;
            dr.curPiece = dp.curPiece;
            dr.stratum = dp.stratum;
            dr.cands.reserve(static_cast<size_t>(pl.count));
            uint16_t after[das::BOARD_ROWS];
            bool anyLeaked = false;
            for (int k = 0; k < pl.count; ++k) {
              const auto &mv = pl.data[k];
              const int lc = das::applyPlacement20(b, dp.curPiece, mv.rot, mv.x, mv.y, after);
              if (excl.contains(after)) {
                anyLeaked = true;
                break;
              }
              const uint8_t amask =
                  distill::computePieceAliveMask(after, das::GRAVITY_L19, das::InputSpeed::Hz30);
              const bool aliveAfter = (amask != 0U);
              const double r = static_cast<double>(distill::nesClearRewardTeq(lc));
              const double disc = distill::PER_LINE_STEP_TIEBREAK *
                                  ((lc == 0) ? 1.0 : std::pow(kGamma, static_cast<double>(lc)));
              const double vCont = aliveAfter ? teacher.evalExpectedNnb(after, dp.curPiece) : 0.0;
              distill::DistillCandRecord cr{};
              std::memcpy(cr.rows, after, sizeof(cr.rows));
              const double qVal = aliveAfter ? (r + disc * vCont) : ((lc > 0) ? r : -1e-4);
              cr.qTeacher = static_cast<float>(qVal);
              cr.lc = static_cast<uint8_t>(lc);
              cr.terminal = aliveAfter ? 0U : 1U;
              dr.cands.push_back(cr);
            }
            if (!anyLeaked && dr.cands.size() >= 2) {
              dr.valid = true;
              decRes[i] = std::move(dr);
            }
          }
        });
      }
      for (auto &w : workers) w.join();
    }

    std::vector<distill::DistillDecMeta> metas;
    std::vector<distill::DistillCandRecord> flatCands;
    metas.reserve(static_cast<size_t>(effTargetDec));
    flatCands.reserve(static_cast<size_t>(effTargetDec) * 26);
    for (size_t i = 0; i < decRes.size() && static_cast<int>(metas.size()) < effTargetDec; ++i) {
      if (!decRes[i].valid) continue;
      if (flatCands.size() + decRes[i].cands.size() >
          static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        break;
      }
      distill::DistillDecMeta dm{};
      dm.candOffset = static_cast<int32_t>(flatCands.size());
      dm.candCount = static_cast<uint16_t>(decRes[i].cands.size());
      dm.curPiece = decRes[i].curPiece;
      dm.anchorId = distill::ANCHOR_30HZ_L19;
      dm.stratum = decRes[i].stratum;
      metas.push_back(dm);
      flatCands.insert(flatCands.end(), decRes[i].cands.begin(), decRes[i].cands.end());
    }
    const double decSec =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - tDec).count();
    distill::DistillDecFileHeader hdr{};
    std::memcpy(hdr.magic, distill::DEC_FILE_MAGIC, 8);
    hdr.version = 1U;
    hdr.anchorId = distill::ANCHOR_30HZ_L19;
    hdr.gravity = static_cast<uint8_t>(das::GRAVITY_L19);
    hdr.is30hz = 1U;
    hdr.numDecisions = static_cast<uint32_t>(metas.size());
    hdr.numCands = static_cast<uint32_t>(flatCands.size());
    std::string err;
    if (!distill::writeDecFileAtomic(decPath, hdr, metas, flatCands, &err)) {
      std::fprintf(stderr, "ERROR writing %s: %s\n", decPath.c_str(), err.c_str());
      return false;
    }
    std::printf("  Labeled & saved %zu decisions (%zu cands) -> %s (%.2fs)\n", metas.size(),
                flatCands.size(), decPath.c_str(), decSec);
  }
  return true;
}

static bool parseStrictDouble(const std::string &s, double &out) {
  if (s.empty()) return false;
  errno = 0;
  char *end = nullptr;
  const double v = std::strtod(s.c_str(), &end);
  if (errno != 0 || end == s.c_str() || *end != '\0' || !std::isfinite(v)) return false;
  out = v;
  return true;
}

static bool parseStrictInt(const std::string &s, int &out) {
  if (s.empty()) return false;
  errno = 0;
  char *end = nullptr;
  const long v = std::strtol(s.c_str(), &end, 10);
  if (errno != 0 || end == s.c_str() || *end != '\0' || v < std::numeric_limits<int>::min() ||
      v > std::numeric_limits<int>::max()) {
    return false;
  }
  out = static_cast<int>(v);
  return true;
}

} // namespace

int main(int argc, char **argv) {
  std::string outDir = "build/cpp_distill/data/phase1";
  std::string repoRoot = ".";
  std::string splitMode = "val";
  double scale = 1.0;
  int numThreads = 8;
  bool resume = false;
  bool allowPartialVal = false;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "-h" || arg == "--help") {
      std::printf(
          "Usage: %s [--out-dir=PATH] [--repo-root=PATH] [--split=val|train|all] "
          "[--scale=0.01..1.0] [--threads=1..64] [--resume] [--allow-partial-val]\n",
          argv[0]);
      return 0;
    } else if (arg.rfind("--out-dir=", 0) == 0) {
      outDir = arg.substr(10);
    } else if (arg.rfind("--repo-root=", 0) == 0) {
      repoRoot = arg.substr(12);
    } else if (arg.rfind("--split=", 0) == 0) {
      splitMode = arg.substr(8);
    } else if (arg.rfind("--scale=", 0) == 0) {
      if (!parseStrictDouble(arg.substr(8), scale)) {
        std::fprintf(stderr, "Invalid --scale value: %s\n", arg.c_str());
        return 1;
      }
    } else if (arg.rfind("--threads=", 0) == 0) {
      if (!parseStrictInt(arg.substr(10), numThreads)) {
        std::fprintf(stderr, "Invalid --threads value: %s\n", arg.c_str());
        return 1;
      }
    } else if (arg == "--resume") {
      resume = true;
    } else if (arg == "--allow-partial-val") {
      allowPartialVal = true;
    } else {
      std::fprintf(stderr, "Unknown arg: %s\n", arg.c_str());
      return 1;
    }
  }
  if (outDir.empty()) {
    std::fprintf(stderr, "Empty --out-dir\n");
    return 1;
  }
  if (!(scale > 0.0 && scale <= 1.0)) {
    std::fprintf(stderr, "Invalid --scale=%.4f (expected (0, 1])\n", scale);
    return 1;
  }
  if (numThreads < 1 || numThreads > 64) {
    std::fprintf(stderr, "Invalid --threads=%d (expected 1..64)\n", numThreads);
    return 1;
  }
  if (splitMode != "val" && splitMode != "train" && splitMode != "all") {
    std::fprintf(stderr, "Invalid --split=%s (expected val|train|all)\n", splitMode.c_str());
    return 1;
  }

  std::error_code ec;
  std::filesystem::create_directories(outDir, ec);
  if (ec) {
    std::fprintf(stderr, "Failed creating %s: %s\n", outDir.c_str(), ec.message().c_str());
    return 1;
  }

  distill::ExclusionSet excl;
  std::string err;
  if (!excl.loadRepoDefaultExclusions(repoRoot, &err)) {
    std::fprintf(stderr, "Failed loading exclusion set: %s\n", err.c_str());
    return 1;
  }
  std::printf("[Anchor 3: 30 Hz L19] Loaded %zu repo exclusion keys | split=%s | scale=%.4f | threads=%d\n",
              excl.size(), splitMode.c_str(), scale, numThreads);

  Teacher30Hz teacher;
  if (!teacher.load(repoRoot, err)) {
    std::fprintf(stderr, "Failed loading 30Hz teacher: %s\n", err.c_str());
    return 1;
  }
  std::printf("[Anchor 3: 30 Hz L19] TB9M + NN loaded (E[V(0)] = %.4f)\n", teacher.vEmpty);

  auto sc = [&](int fullCount) -> int {
    return std::max(1, static_cast<int>(std::llround(static_cast<double>(fullCount) * scale)));
  };

  if (splitMode == "val" || splitMode == "all") {
    if (!runSplitHarvest(teacher, "val", outDir, 140300000ULL, sc(300), sc(260), sc(340), sc(150),
                         sc(150), /*crnTrials=*/32, sc(2000), numThreads, resume, excl)) {
      return 1;
    }
  }

  if (splitMode == "train" || splitMode == "all") {
    // Load EVERY *_val.bin file across ALL 3 anchors in outDir before harvesting training data!
    int valFilesLoaded = 0;
    if (!excl.addAllValFilesInDir(outDir, &err, /*requireAllSixAnchors=*/!allowPartialVal,
                                  &valFilesLoaded)) {
      std::fprintf(stderr, "Failed loading val files from %s into ExclusionSet: %s\n",
                   outDir.c_str(), err.c_str());
      return 1;
    }
    std::printf("[Anchor 3: 30 Hz L19] Loaded %d *_val.bin files from %s -> ExclusionSet=%zu keys\n",
                valFilesLoaded, outDir.c_str(), excl.size());
    if (!runSplitHarvest(teacher, "train", outDir, 120300000ULL, sc(7000), sc(6000), sc(8000),
                         sc(3500), sc(3500), /*crnTrials=*/16, sc(30000), numThreads, resume, excl)) {
      return 1;
    }
  }

  return 0;
}
