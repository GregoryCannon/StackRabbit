// Phase 1 Step 1.1: Calibrate neutral stopping sets N_r, equilibrium scoring rate rho_r,
// boundary continuity, and (A, S) <-> V_teacher correlation for C++-native anchor teachers:
//   - Anchor 3 (max5 = 14, 30 Hz L19): clean_500k_v2_opt2_m14_m05.tb.bin +
//       pl975_tb2_g2_9m.tb.bin + pl975_tb2_g2_mixed_nonfits_9m.nn.bin
//   - Anchor 2 C++ cross-check (max5 = 10, 10 Hz L18 NNB):
//       tb_spatial_g980_v3_m250.nnb.tb.bin + mixedpolish_g980_g1.nn.bin
//
// Compile:
//   clang++ -O3 -std=c++17 -Wall -Wextra -Werror -pthread \
//     -I experimental/das_tablebase experimental/cpp_distill/step1_1_calibrate_cpp.cpp \
//     -o build/cpp_distill/step1_1_calibrate_cpp

#include "distill_common.hpp"
#include "../das_tablebase/nnue_20row.hpp"
#include "../das_tablebase/tablebase_io_20row.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace {

struct Anchor30HzTeacher {
  das::IndexedDasTablebase tb9m;
  das::TinyDasNet nn;
  double vEmpty = 0.0;
  double outMargin = 0.15;

  bool load(std::string &err) {
    {
      das::MappedDasTablebase m;
      if (!m.open("experimental/das_tablebase/data/l19_30hz/pl975_tb2_g2_9m.tb.bin", &err))
        return false;
      if (!tb9m.buildFromMapped(m, &err)) return false;
      m.adviseDontNeed();
    }
    if (!nn.loadAnyMode("experimental/das_tablebase/data/l19_30hz/pl975_tb2_g2_mixed_nonfits_9m.nn.bin", &err))
      return false;
    uint16_t emptyRows[das::BOARD_ROWS] = {};
    vEmpty = evalExpectedNnb(emptyRows, -1);
    const double vEmptyNn = nn.evalExpectedRaw(emptyRows, das::RngMode::Nes);
    std::printf("[30Hz load] TB9M E[V(0)]=%.4f | NN E[V(0)]=%.4f | outMargin=%.2f\n",
                vEmpty, vEmptyNn, outMargin);
    return true;
  }

  // Exact NB continuation V(b, nextPiece) with matched outMargin on TB misses
  double evalNb(const uint16_t rows[das::BOARD_ROWS], int nextPiece, bool *outInTb = nullptr) const noexcept {
    das::BoardKey key{};
    if (das::encodeBoardKey(rows, key, 0)) {
      float v = 0.0f;
      if (tb9m.lookupPiece(key, nextPiece, v)) {
        if (outInTb) *outInTb = true;
        return static_cast<double>(v);
      }
    }
    if (outInTb) *outInTb = false;
    const double vn = static_cast<double>(nn.evalPiece(rows, nextPiece)) - outMargin;
    return std::max(0.0, vn);
  }

  // Exact NNB continuation E_{n | prev}[V_NB(b, n)] (or stationary if prev < 0)
  double evalExpectedNnb(const uint16_t rows[das::BOARD_ROWS], int prevPiece) const noexcept {
    das::BoardKey key{};
    float row[das::NUM_PIECES];
    bool hit = false;
    if (das::encodeBoardKey(rows, key, 0)) {
      hit = tb9m.lookup(key, row);
    }
    if (!hit) {
      nn.evalAll(rows, row);
      for (int p = 0; p < das::NUM_PIECES; ++p) {
        row[p] = std::max(0.0f, row[p]);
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

  // Greedy 1-ply NB move (knowing nextPiece for ultra-strong 30 Hz teacher)
  bool pickMove(const uint16_t rows[das::BOARD_ROWS], int curPiece, int nextPiece,
                uint16_t outAfter[das::BOARD_ROWS], int &outLc) const noexcept {
    const das::Board20 b = das::Board20::fromRows(rows);
    das::PlacementList pl;
    das::findPlacements(b, curPiece, das::GRAVITY_L19, pl, das::InputSpeed::Hz30);
    if (pl.count == 0) return false;

    double bestQ = -1e18;
    uint16_t bestRows[das::BOARD_ROWS] = {};
    int bestLc = 0;
    uint16_t after[das::BOARD_ROWS];
    constexpr double kGamma = 0.975;
    for (int i = 0; i < pl.count; ++i) {
      const auto &p = pl.data[i];
      const int lc = das::applyPlacement20(b, curPiece, p.rot, p.x, p.y, after);
      const double r = static_cast<double>(distill::nesClearRewardTeq(lc));
      const double disc = (lc == 0) ? 1.0 : std::pow(kGamma, static_cast<double>(lc));
      const double vNext = evalNb(after, nextPiece);
      const double q = r + disc * vNext;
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

struct Anchor18NnbCppTeacher {
  das::IndexedNnbTablebase tb;
  das::TinyDasNet nn;
  double vEmpty = 0.0;

  bool load(std::string &err) {
    if (!tb.load("experimental/das_tablebase/data/l18_nnb/dig_arch_lab/tb_spatial_g980_v3_m250.nnb.tb.bin", &err))
      return false;
    if (!nn.loadAnyMode("experimental/das_tablebase/data/l18_nnb/dig_arch_lab/mixedpolish_g980_g1.nn.bin", &err))
      return false;
    uint16_t emptyRows[das::BOARD_ROWS] = {};
    vEmpty = evalExpectedNnb(emptyRows, -1);
    return true;
  }

  double evalExpectedNnb(const uint16_t rows[das::BOARD_ROWS], int prevPiece) const noexcept {
    das::BoardKey key{};
    if (das::encodeBoardKey(rows, key, 0)) {
      if (prevPiece >= 0 && prevPiece < das::NUM_PIECES) {
        double v = 0.0;
        if (tb.lookupContinuation(key, prevPiece, v)) return v;
      } else {
        float row[das::NUM_PIECES];
        if (tb.lookupPiece(key, row)) {
          double sum = 0.0;
          for (int p = 0; p < das::NUM_PIECES; ++p) {
            sum += das::NES_STATIONARY_PROB[p] * static_cast<double>(row[p]);
          }
          return sum;
        }
      }
    }
    if (prevPiece >= 0 && prevPiece < das::NUM_PIECES) {
      return nn.evalContinuationNonNeg(rows, prevPiece);
    }
    float row[das::NUM_PIECES];
    nn.evalNnbAll(rows, row);
    double sum = 0.0;
    for (int p = 0; p < das::NUM_PIECES; ++p) {
      sum += das::NES_STATIONARY_PROB[p] * std::max(0.0, static_cast<double>(row[p]));
    }
    return sum;
  }

  bool pickMove(const uint16_t rows[das::BOARD_ROWS], int curPiece, int /*nextPiece*/,
                uint16_t outAfter[das::BOARD_ROWS], int &outLc) const noexcept {
    const das::Board20 b = das::Board20::fromRows(rows);
    das::PlacementList pl;
    das::findPlacements(b, curPiece, das::GRAVITY_L18, pl, das::InputSpeed::Hz10);
    if (pl.count == 0) return false;

    double bestQ = -1e18;
    uint16_t bestRows[das::BOARD_ROWS] = {};
    int bestLc = 0;
    uint16_t after[das::BOARD_ROWS];
    constexpr double kGamma = 0.980;
    for (int i = 0; i < pl.count; ++i) {
      const auto &p = pl.data[i];
      const int lc = das::applyPlacement20(b, curPiece, p.rot, p.x, p.y, after);
      const double r = static_cast<double>(distill::nesClearRewardTeq(lc));
      const double disc = (lc == 0) ? 1.0 : std::pow(kGamma, static_cast<double>(lc));
      const double vNext = evalExpectedNnb(after, curPiece);
      const double q = r + disc * vNext;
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

struct CrnResult {
  double S = 0.0;
  double A = 0.0;
  double avgSteps = 0.0;
  double timeoutFrac = 0.0;
};

template <typename Teacher>
CrnResult runCrnRollouts(const Teacher &teacher, const uint16_t startRows[das::BOARD_ROWS],
                         int hNeut, double rho, int numTrials, int maxSteps, bool forceStep1,
                         uint64_t seedBase, double gammaRef) {
  (void)gammaRef;
  double sumAlive = 0.0;
  double sumA = 0.0;
  double sumSteps = 0.0;
  int timeouts = 0;

  for (int k = 0; k < numTrials; ++k) {
    das::Rng rng(seedBase + static_cast<uint64_t>(k) * 0x9E3779B97F4A7C15ULL);
    uint16_t rows[das::BOARD_ROWS];
    std::memcpy(rows, startRows, sizeof(rows));
    int curP = rng.sampleOpeningPiece(das::RngMode::Nes);
    int nextP = rng.sampleNextPiece(das::RngMode::Nes, curP);
    int prevP = -1;

    double rTot = 0.0;
    int lTot = 0;
    bool alive = true;
    int steps = 0;
    bool reachedNeut = false;

    for (int t = 0; t < maxSteps; ++t) {
      if ((!forceStep1 || t > 0) && distill::isNeutralBoard(rows, hNeut)) {
        reachedNeut = true;
        break;
      }
      uint16_t after[das::BOARD_ROWS];
      int lc = 0;
      if (!teacher.pickMove(rows, curP, nextP, after, lc)) {
        alive = false;
        break;
      }
      rTot += static_cast<double>(distill::nesClearRewardTeq(lc));
      lTot += lc;
      std::memcpy(rows, after, sizeof(rows));
      prevP = curP;
      curP = nextP;
      nextP = rng.sampleNextPiece(das::RngMode::Nes, curP);
      steps++;
    }

    sumSteps += static_cast<double>(steps);
    if (!alive) {
      sumA += rTot;
    } else {
      if (!reachedNeut) timeouts++;
      sumAlive += 1.0;
      const double dv = teacher.evalExpectedNnb(rows, prevP) - teacher.vEmpty;
      sumA += (rTot - (rho / 4.0) * static_cast<double>(lTot) + dv);
    }
  }

  CrnResult res{};
  const double inv = 1.0 / static_cast<double>(numTrials);
  res.S = sumAlive * inv;
  res.A = sumA * inv;
  res.avgSteps = sumSteps * inv;
  res.timeoutFrac = static_cast<double>(timeouts) * inv;
  return res;
}

template <typename Teacher>
void calibrateAnchor(const char *label, const Teacher &teacher, int hNeut, int gravity,
                     das::InputSpeed speed, double gammaRef, uint64_t seed) {
  auto t0 = std::chrono::steady_clock::now();
  std::printf("\n====================================================================\n");
  std::printf("Step 1.1 Calibration: %s (hNeut=%d, V_teacher(empty)=%.4f)\n", label, hNeut,
              teacher.vEmpty);
  std::printf("====================================================================\n");

  // 1. Measure empirical rho (Teq per 4 lines) in clean surviving play + collect 200 diverse boards
  //    (including noisy eps=0.25 trajectories so we get rich dig, mid, high, and near-death states).
  das::Rng rng(seed);
  double totalRew = 0.0;
  int totalLines = 0;
  int totalTetrises = 0;
  int eqGames = 60;
  for (int g = 0; g < eqGames; ++g) {
    uint16_t rows[das::BOARD_ROWS] = {};
    int curP = rng.sampleOpeningPiece(das::RngMode::Nes);
    int nextP = rng.sampleNextPiece(das::RngMode::Nes, curP);
    for (int step = 0; step < 300; ++step) {
      uint16_t after[das::BOARD_ROWS];
      int lc = 0;
      if (!teacher.pickMove(rows, curP, nextP, after, lc)) break;
      totalRew += static_cast<double>(distill::nesClearRewardTeq(lc));
      totalLines += lc;
      if (lc == 4) totalTetrises++;
      std::memcpy(rows, after, sizeof(rows));
      curP = nextP;
      nextP = rng.sampleNextPiece(das::RngMode::Nes, curP);
    }
  }
  const double rho = (totalLines > 0) ? (4.0 * totalRew / static_cast<double>(totalLines)) : 0.75;
  const double trt = (totalLines > 0) ? (400.0 * totalTetrises / static_cast<double>(totalLines)) : 0.0;
  const double rhoFromGamma = 4.0 * (1.0 - gammaRef) * teacher.vEmpty;
  std::printf("Equilibrium play (%d games, %d lines): rho_emp = %.4f Teq/4L (TRT=%.1f%%) | 4*(1-g)*V0 = %.4f\n",
              eqGames, totalLines, rho, trt, rhoFromGamma);

  // 2. Collect 200 diverse calibration boards across clean-low, boundary (H=hNeut), mid, dig, high
  struct CalBoard {
    uint16_t rows[das::BOARD_ROWS];
    int stratum; // 0=neutral_boundary(H==hNeut), 1=clean_above, 2=dig, 3=high_crisis
    double vTeacher;
  };
  std::vector<CalBoard> boards;
  int counts[4] = {};
  const int targets[4] = {40, 50, 60, 50};
  for (int g = 0; g < 600 && static_cast<int>(boards.size()) < 200; ++g) {
    uint16_t rows[das::BOARD_ROWS] = {};
    int curP = rng.sampleOpeningPiece(das::RngMode::Nes);
    int nextP = rng.sampleNextPiece(das::RngMode::Nes, curP);
    const double eps = (g % 3 == 0) ? 0.0 : ((g % 3 == 1) ? 0.15 : 0.35);
    for (int step = 0; step < 180; ++step) {
      uint16_t after[das::BOARD_ROWS];
      int lc = 0;
      const das::Board20 b = das::Board20::fromRows(rows);
      das::PlacementList pl;
      das::findPlacements(b, curP, gravity, pl, speed);
      if (pl.count == 0) break;
      if (eps > 0.0 && (static_cast<double>(rng.nextU64() & 0xFFFFFFULL) / 16777216.0) < eps) {
        const auto &p = pl.data[rng.nextInt(pl.count)];
        lc = das::applyPlacement20(b, curP, p.rot, p.x, p.y, after);
      } else {
        if (!teacher.pickMove(rows, curP, nextP, after, lc)) break;
      }
      std::memcpy(rows, after, sizeof(rows));
      curP = nextP;
      nextP = rng.sampleNextPiece(das::RngMode::Nes, curP);

      if (step >= 6 && (step % 4 == 0)) {
        const auto m = distill::computeBoardMetrics(rows);
        const bool isNeut = distill::isNeutralBoard(rows, hNeut);
        int st = -1;
        if (isNeut && m.maxLeft9 == hNeut) st = 0;
        else if (!isNeut && m.numHoles == 0 && m.maxAll <= hNeut + 4) st = 1;
        else if (!isNeut && m.numHoles >= 1 && m.maxAll <= hNeut + 5) st = 2;
        else if (!isNeut && m.maxAll > hNeut + 5) st = 3;
        if (st >= 0 && counts[st] < targets[st]) {
          CalBoard cb{};
          std::memcpy(cb.rows, rows, sizeof(rows));
          cb.stratum = st;
          cb.vTeacher = teacher.evalExpectedNnb(rows, -1);
          boards.push_back(cb);
          counts[st]++;
          if (static_cast<int>(boards.size()) >= 200) break;
        }
      }
    }
  }
  std::printf("Sampled %zu cal boards: boundary(H=%d)=%d, clean_above=%d, dig=%d, high=%d\n",
              boards.size(), hNeut, counts[0], counts[1], counts[2], counts[3]);

  // 3. Run K=32 CRN rollouts per board across 8 threads
  constexpr int kTrials = 32;
  constexpr int kMaxSteps = 120;
  std::vector<CrnResult> results(boards.size());
  const int nThreads = 8;
  std::vector<std::thread> workers;
  for (int tid = 0; tid < nThreads; ++tid) {
    workers.emplace_back([&, tid]() {
      for (size_t i = static_cast<size_t>(tid); i < boards.size(); i += static_cast<size_t>(nThreads)) {
        const bool force1 = (boards[i].stratum == 0); // check continuity right on boundary!
        results[i] = runCrnRollouts(teacher, boards[i].rows, hNeut, rho, kTrials, kMaxSteps, force1,
                                    seed + 100000ULL + i * 1009ULL, gammaRef);
      }
    });
  }
  for (auto &w : workers) w.join();

  // Check boundary continuity on stratum 0 (H == hNeut)
  double bndSumS = 0.0, bndSumAbsDiffA = 0.0, bndSumDiffA = 0.0;
  int bndN = 0;
  double sumSteps = 0.0, sumTo = 0.0;
  std::vector<double> vTeachers, sVals, aVals;
  for (size_t i = 0; i < boards.size(); ++i) {
    sumSteps += results[i].avgSteps;
    sumTo += results[i].timeoutFrac;
    if (boards[i].stratum == 0) {
      const double aDirect = boards[i].vTeacher - teacher.vEmpty;
      bndSumS += results[i].S;
      bndSumDiffA += (results[i].A - aDirect);
      bndSumAbsDiffA += std::abs(results[i].A - aDirect);
      bndN++;
    } else {
      vTeachers.push_back(boards[i].vTeacher);
      sVals.push_back(results[i].S);
      aVals.push_back(results[i].A);
    }
  }
  if (bndN > 0) {
    std::printf("Boundary continuity (H=%d, n=%d): S_rollout=%.4f | mean(A_roll - A_direct)=%+.4f | MAE=%.4f Teq\n",
                hNeut, bndN, bndSumS / bndN, bndSumDiffA / bndN, bndSumAbsDiffA / bndN);
  }
  std::printf("Rollout stats (K=%d, maxSteps=%d): avgSteps=%.1f | timeoutFrac=%.3f%%\n",
              kTrials, kMaxSteps, sumSteps / boards.size(), 100.0 * sumTo / boards.size());

  // Fit best lambda & check correlation of (lambda * S + A) vs V_teacher on non-neutral boards
  double bestLam = teacher.vEmpty, bestSpear = -2.0, bestPear = -2.0;
  for (double lam = 2.0; lam <= 14.0; lam += 0.5) {
    std::vector<double> comb(vTeachers.size());
    for (size_t i = 0; i < vTeachers.size(); ++i) {
      comb[i] = std::max(0.0, lam * sVals[i] + aVals[i]);
    }
    const double sp = distill::computeSpearman(comb, vTeachers);
    const double pr = distill::computePearson(comb, vTeachers);
    if (sp > bestSpear) {
      bestSpear = sp;
      bestPear = pr;
      bestLam = lam;
    }
  }
  // Also evaluate at lam = V_teacher(empty)
  std::vector<double> combV0(vTeachers.size());
  for (size_t i = 0; i < vTeachers.size(); ++i) {
    combV0[i] = std::max(0.0, teacher.vEmpty * sVals[i] + aVals[i]);
  }
  std::printf("Non-neutral correlation vs V_teacher (n=%zu):\n", vTeachers.size());
  std::printf("  at lambda = V0 (%.2f): Spearman = %.4f, Pearson = %.4f\n",
              teacher.vEmpty, distill::computeSpearman(combV0, vTeachers),
              distill::computePearson(combV0, vTeachers));
  std::printf("  best lambda (%.2f)   : Spearman = %.4f, Pearson = %.4f\n",
              bestLam, bestSpear, bestPear);

  // 4. Synthetic OOD probe check
  const auto probes = distill::buildOodProbes();
  std::printf("OOD Probe realized (S, A) via CRN (K=%d):\n", kTrials);
  for (size_t i = 0; i < probes.size(); ++i) {
    const bool inNeut = distill::isNeutralBoard(probes[i].rows, hNeut);
    const double vt = teacher.evalExpectedNnb(probes[i].rows, -1);
    CrnResult cr{};
    if (inNeut) {
      cr.S = 1.0;
      cr.A = vt - teacher.vEmpty;
    } else {
      cr = runCrnRollouts(teacher, probes[i].rows, hNeut, rho, kTrials, kMaxSteps, false,
                          seed + 900000ULL + i * 7919ULL, gammaRef);
    }
    std::printf("  %-12s : S=%6.3f  A=%+7.3f  (V_teacher=%6.3f, %s)\n",
                probes[i].name, cr.S, cr.A, vt, inNeut ? "neutral" : "CRN");
  }
  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  std::printf("Elapsed: %.2fs\n", sec);
}

} // namespace

int main() {
  std::string err;
  {
    Anchor30HzTeacher t30;
    if (!t30.load(err)) {
      std::fprintf(stderr, "Failed loading 30Hz teacher: %s\n", err.c_str());
      return 1;
    }
    calibrateAnchor("Anchor 3: 30 Hz L19 (max5=14)", t30, /*hNeut=*/8,
                    das::GRAVITY_L19, das::InputSpeed::Hz30, 0.975, 140000001ULL);
  }
  {
    Anchor18NnbCppTeacher t18;
    if (!t18.load(err)) {
      std::fprintf(stderr, "Failed loading 18 NNB C++ teacher: %s\n", err.c_str());
      return 1;
    }
    calibrateAnchor("Anchor 2 (C++ NNUE check): 10 Hz L18 NNB (max5=10)", t18, /*hNeut=*/5,
                    das::GRAVITY_L18, das::InputSpeed::Hz10, 0.980, 140000002ULL);
  }
  return 0;
}
