// Generates genuine CRN-labeled (K=16, 2-ply NB) probe-disjoint narrow/empty-wing spire boards
// for Anchor 3 (30 Hz L19, max5 = 14) using the exact same Teacher30Hz (9M TB + NN, outMargin=0.15)
// and leak-free exclusion contract as harvest_anchor30hz.cpp.
//
// Compile:
//   clang++ -O3 -std=c++20 -Wall -Wextra -Werror -pthread \
//     -I experimental/das_tablebase experimental/cpp_distill/harvest_a14_spires.cpp \
//     -o build/cpp_distill/harvest_a14_spires

#include "distill_common.hpp"
#include "../das_tablebase/nnue_20row.hpp"
#include "../das_tablebase/tablebase_io_20row.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr int kHNeut = 8;
constexpr int kMaxSteps = 120;
constexpr double kRhoEmp = 0.8507;
constexpr double kGamma = 0.975;
constexpr double kOutMargin = 0.15;
constexpr int kTrials = 16;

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
      if (((aliveMask >> p) & 1U) == 0U) row[p] = 0.0f;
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

  bool pickMoveNb(const uint16_t rows[das::BOARD_ROWS], int curPiece, int nextPiece,
                  uint16_t outAfter[das::BOARD_ROWS], int &outLc) const noexcept {
    const das::Board20 b = das::Board20::fromRows(rows);
    das::PlacementList pl;
    das::findPlacements(b, curPiece, das::GRAVITY_L19, pl, das::InputSpeed::Hz30);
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
};

// Samples diverse probe-disjoint narrow/empty-wing spires covering spawn/center/side columns
// (height 15..19, width 1..4, sparse/empty wings 0..3) so 30 Hz survival learns narrow-tower physics.
bool sampleEmptyWingSpire(das::Rng &rng, const distill::ExclusionSet &excl,
                          distill::RowsOnlySet &seen, uint16_t outRows[das::BOARD_ROWS]) {
  for (int attempt = 0; attempt < 64; ++attempt) {
    std::fill(outRows, outRows + das::BOARD_ROWS, uint16_t{0});
    const int width = 1 + rng.nextInt(4); // 1..4 columns wide
    int startCol = 0;
    if (rng.nextInt(10) < 7) {
      const int minC = std::max(0, 3 - width + 1);
      const int maxC = std::min(9 - width, 5);
      startCol = minC + rng.nextInt(std::max(1, maxC - minC + 1));
    } else {
      startCol = rng.nextInt(std::max(1, 10 - width));
    }
    const int peakH = 15 + rng.nextInt(5); // 15..19
    const int wingMode = rng.nextInt(3);   // 0: empty wings, 1: 0..2 sparse, 2: 0..3 uneven
    for (int c = 0; c < 10; ++c) {
      int hc = 0;
      if (c >= startCol && c < startCol + width) {
        hc = std::clamp(peakH - rng.nextInt(2), 14, 19);
      } else if (wingMode == 1 && c < 9) {
        hc = (rng.nextInt(2) == 0) ? 0 : rng.nextInt(3);
      } else if (wingMode == 2 && c < 9) {
        hc = rng.nextInt(4);
      }
      const uint16_t bit = static_cast<uint16_t>(1U << (9 - c));
      for (int r = das::BOARD_ROWS - hc; r < das::BOARD_ROWS; ++r) {
        outRows[r] |= bit;
      }
    }
    if (rng.nextInt(3) == 0) {
      const int nh = 1 + rng.nextInt(2);
      for (int k = 0; k < nh; ++k) {
        const int c = startCol + rng.nextInt(width);
        const int r = das::BOARD_ROWS - 1 - rng.nextInt(std::max(1, peakH - 2));
        outRows[r] &= static_cast<uint16_t>(~(1U << (9 - c)));
      }
    }
    for (int r = 0; r < das::BOARD_ROWS; ++r) {
      if ((outRows[r] & 0x3FFU) == 0x3FFU) outRows[r] &= 0x3FEU;
    }
    if (!distill::isValidBoardRows(outRows) || distill::isAllZeroBoard(outRows)) continue;
    if (excl.contains(outRows)) continue;
    const auto key = distill::RowsOnlyKey::fromRows(outRows);
    if (seen.find(key) != seen.end()) continue;
    seen.insert(key);
    return true;
  }
  return false;
}

} // namespace

int main() {
  const auto t0 = std::chrono::steady_clock::now();
  Teacher30Hz teacher;
  std::string err;
  if (!teacher.load(".", err)) {
    std::fprintf(stderr, "Load error: %s\n", err.c_str());
    return 1;
  }

  distill::ExclusionSet excl;
  if (!excl.loadRepoDefaultExclusions(".", &err)) {
    std::fprintf(stderr, "Exclusion error: %s\n", err.c_str());
    return 1;
  }
  int valLoaded = 0;
  if (!excl.addAllValFilesInDir("build/cpp_distill/data/phase1", &err, true, &valLoaded)) {
    std::fprintf(stderr, "Val exclusion error: %s\n", err.c_str());
    return 1;
  }
  if (!excl.addDistillValFile("build/cpp_distill/data/phase1/val_a14_train.bin", &err)) {
    std::fprintf(stderr, "Train dedup load error: %s\n", err.c_str());
    return 1;
  }

  constexpr int kCount = 800;
  das::Rng rng(129500001ULL);
  distill::RowsOnlySet seen;
  std::vector<std::array<uint16_t, das::BOARD_ROWS>> boards;
  boards.reserve(kCount);
  for (int i = 0; i < kCount; ++i) {
    std::array<uint16_t, das::BOARD_ROWS> b{};
    if (!sampleEmptyWingSpire(rng, excl, seen, b.data())) {
      std::fprintf(stderr, "Failed to sample spire board %d\n", i);
      return 1;
    }
    boards.push_back(b);
  }

  std::vector<distill::DistillValRecord> recs(kCount);
  const int hw = static_cast<int>(std::thread::hardware_concurrency());
  const int nThreads = std::max(1, std::min(8, hw > 0 ? hw : 4));
  std::vector<long long> threadTimeouts(static_cast<size_t>(nThreads), 0);
  {
    struct JoinGuard {
      std::vector<std::thread> threads;
      ~JoinGuard() {
        for (auto &th : threads) {
          if (th.joinable()) th.join();
        }
      }
    } guard;
    guard.threads.reserve(static_cast<size_t>(nThreads));
    for (int t = 0; t < nThreads; ++t) {
      guard.threads.emplace_back([&, t]() {
        const int start = (kCount * t) / nThreads;
        const int end = (kCount * (t + 1)) / nThreads;
        long long localTo = 0;
        for (int i = start; i < end; ++i) {
          const uint16_t *b0 = boards[i].data();
          double sSum = 0.0;
          double aSum = 0.0;
          for (int k = 0; k < kTrials; ++k) {
            das::Rng trng(distill::mixTrialSeed(129600000ULL, static_cast<uint64_t>(i),
                                                static_cast<uint64_t>(k)));
            uint16_t cur[das::BOARD_ROWS];
            std::memcpy(cur, b0, sizeof(cur));
            int curP = trng.sampleOpeningPiece(das::RngMode::Nes);
            int nextP = trng.sampleNextPiece(das::RngMode::Nes, curP);
            int prevP = -1;
            double rTot = 0.0;
            int lTot = 0;
            bool alive = true;
            bool reachedNeut = false;
            for (int step = 0; step < kMaxSteps; ++step) {
              if (distill::isNeutralBoard(cur, kHNeut)) {
                reachedNeut = true;
                break;
              }
              uint16_t nxt[das::BOARD_ROWS];
              int lc = 0;
              if (!teacher.pickMoveNb(cur, curP, nextP, nxt, lc)) {
                alive = false;
                break;
              }
              rTot += static_cast<double>(distill::nesClearRewardTeq(lc));
              lTot += lc;
              std::memcpy(cur, nxt, sizeof(cur));
              prevP = curP;
              curP = nextP;
              nextP = trng.sampleNextPiece(das::RngMode::Nes, curP);
            }
            if (alive && !reachedNeut && distill::isNeutralBoard(cur, kHNeut)) {
              reachedNeut = true;
            }
            if (alive && !reachedNeut) {
              const das::Board20 bEnd = das::Board20::fromRows(cur);
              if (!das::hasAnyLegalMove(bEnd, curP, das::GRAVITY_L19, das::InputSpeed::Hz30)) {
                alive = false;
              } else {
                localTo++;
              }
            }
            if (!alive) {
              aSum += rTot;
            } else {
              const double dv = teacher.evalExpectedNnb(cur, prevP) - teacher.vEmpty;
              sSum += 1.0;
              aSum += rTot - (kRhoEmp / 4.0) * static_cast<double>(lTot) + dv;
            }
          }
          distill::DistillValRecord rec{};
          std::memcpy(rec.rows, b0, sizeof(rec.rows));
          rec.S = static_cast<float>(sSum / static_cast<double>(kTrials));
          rec.A = static_cast<float>(aSum / static_cast<double>(kTrials));
          rec.anchorId = 2;
          rec.stratum = 4;
          rec.numTrials = kTrials;
          rec.prevPiece = -1;
          recs[i] = rec;
        }
        threadTimeouts[static_cast<size_t>(t)] = localTo;
      });
    }
  }
  long long totalTimeouts = 0;
  for (long long c : threadTimeouts) totalTimeouts += c;

  distill::DistillValFileHeader hdr{};
  std::memcpy(hdr.magic, distill::VAL_FILE_MAGIC, 8);
  hdr.version = 1;
  hdr.anchorId = 2;
  hdr.gravity = das::GRAVITY_L19;
  hdr.is30hz = 1;
  hdr.hNeut = kHNeut;
  hdr.count = static_cast<uint32_t>(recs.size());
  hdr.rhoEmp = static_cast<float>(kRhoEmp);
  hdr.vEmpty = static_cast<float>(teacher.vEmpty);

  const std::string outPath = "build/cpp_distill/data/phase1/val_a14_spires_train.bin";
  if (!distill::writeValFileAtomic(outPath, hdr, recs, &err)) {
    std::fprintf(stderr, "Write error: %s\n", err.c_str());
    return 1;
  }

  int deadCnt = 0;
  double sMean = 0.0, aMean = 0.0;
  for (const auto &r : recs) {
    if (r.S == 0.0f) deadCnt++;
    sMean += r.S;
    aMean += r.A;
  }
  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("Harvested %d genuine CRN 30Hz empty-wing spires in %.2fs -> %s\n", kCount, sec,
              outPath.c_str());
  std::printf("  S_mean=%.4f (S==0: %d/%d = %.1f%%) | A_mean=%+.4f | timeouts=%lld/%d (%.2f%%) | valFilesExcl=%d\n",
              sMean / kCount, deadCnt, kCount, 100.0 * deadCnt / kCount, aMean / kCount,
              totalTimeouts, kCount * kTrials, 100.0 * totalTimeouts / (kCount * kTrials),
              valLoaded);
  return 0;
}
