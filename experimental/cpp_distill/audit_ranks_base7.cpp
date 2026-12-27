// Phase 0 Step 0.3: Audit src/data/ranks_base_7.cpp (surfaceRanksChunked) against
// our converged right-well tablebases across 30 Hz L19, 10 Hz L18 NNB, and 10 Hz L19 RT.
//
// Measures:
//   1. Within fixed height & Tetris-ready strata (0 holes, h[9] == 0, min(h[0..8]) >= 4):
//      Spearman rank correlation between rateSurface() and V_TB, plus cross-regime TB correlation.
//   2. 1-ply clean sibling move agreement (0-hole, 0-line-clear moves landing in-TB, where
//      post-move avgHeight is identical across all siblings!): top-1 agreement and mean Teq regret
//      of (a) rateSurface() alone vs (b) full production fastEval() vs (c) oracle V_TB.
//   3. Biggest systematic surface disagreements (shapes V_TB loves that ranks_base_7 hates, etc.).
//
// Compile:
//   clang++ -O3 -std=c++17 -Wall -Wextra -Werror \
//     -I experimental/das_tablebase experimental/cpp_distill/audit_ranks_base7.cpp \
//     -o build/cpp_distill/audit_ranks_base7

#include "../das_tablebase/eval_adapter.hpp"
#include "../das_tablebase/tablebase_io_20row.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

// Exact replica of rateSurface() from src/backend/eval.cpp with MAIN_WEIGHTS.extremeGapCoef (-3).
static float evalSurfaceRank(const int h[10], int *outB7Idx = nullptr,
                             int *outExcessGap = nullptr) noexcept {
  int b7index = 0;
  int excessGap = 0;
  for (int i = 0; i < 7; ++i) {
    int diff = h[i + 1] - h[i];
    if (std::abs(diff) > 3) {
      excessGap += std::abs(diff) - 3;
      diff = diff > 0 ? 3 : -3;
    }
    b7index = b7index * 7 + (diff + 3);
  }
  int diff7 = h[8] - h[7];
  if (diff7 < -2) {
    diff7 = -2;
  } else if (std::abs(diff7) > 3) {
    excessGap += std::abs(diff7) - 3;
    diff7 = diff7 > 0 ? 3 : -3;
  }
  b7index = b7index * 7 + (diff7 + 3);
  if (outB7Idx) *outB7Idx = b7index;
  if (outExcessGap) *outExcessGap = excessGap;

  const unsigned long long chunk = surfaceRanksChunked[b7index / 8];
  const unsigned int subIndex = static_cast<unsigned int>(b7index & 7);
  const int numShifts = static_cast<int>(7U - subIndex) * 8;
  const unsigned int byte = static_cast<unsigned int>((chunk >> numShifts) & 0xFFULL);
  const float scaledTo30 = (static_cast<float>(byte) / 255.0f) * 33.8f;
  const float rawScore = scaledTo30 + static_cast<float>(excessGap) * (-3.0f);
  return rawScore + 2.0f - (70.0f / std::max(3.0f, rawScore));
}

static double computePearson(const std::vector<double> &x, const std::vector<double> &y) {
  const size_t n = x.size();
  if (n < 3) return 0.0;
  double mx = 0.0, my = 0.0;
  for (size_t i = 0; i < n; ++i) {
    mx += x[i];
    my += y[i];
  }
  mx /= static_cast<double>(n);
  my /= static_cast<double>(n);
  double num = 0.0, dx2 = 0.0, dy2 = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double dx = x[i] - mx;
    const double dy = y[i] - my;
    num += dx * dy;
    dx2 += dx * dx;
    dy2 += dy * dy;
  }
  if (dx2 <= 0.0 || dy2 <= 0.0) return 0.0;
  return num / std::sqrt(dx2 * dy2);
}

static std::vector<double> toRanks(const std::vector<double> &v) {
  const size_t n = v.size();
  std::vector<size_t> idx(n);
  std::iota(idx.begin(), idx.end(), 0);
  std::sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return v[a] < v[b]; });
  std::vector<double> r(n);
  size_t i = 0;
  while (i < n) {
    size_t j = i;
    while (j + 1 < n && v[idx[j + 1]] == v[idx[i]]) ++j;
    const double avgRank = 0.5 * static_cast<double>(i + j);
    for (size_t k = i; k <= j; ++k) r[idx[k]] = avgRank;
    i = j + 1;
  }
  return r;
}

static double computeSpearman(const std::vector<double> &x, const std::vector<double> &y) {
  return computePearson(toRanks(x), toRanks(y));
}

struct CleanBoardSample {
  das::BoardKey key;
  int h[10];
  int sumH;
  int minLeft9;
  int maxLeft9;
  double vTb;
  double surfRank;
};

template <typename GetValFn>
void auditRegime(const char *name, das::InputSpeed speed, int level, uint64_t numBoards,
                 const std::function<das::BoardKey(uint64_t)> &keyAtFn, const GetValFn &valAtFn,
                 const std::function<bool(das::BoardKey, double &)> &lookupFn,
                 std::unordered_map<uint64_t, std::pair<double, int[10]>> *outSurfaceMeanMap) {
  std::printf("\n============================================================\n");
  std::printf("REGIME: %s  (boards=%llu)\n", name, static_cast<unsigned long long>(numBoards));
  std::printf("============================================================\n");

  // 1. Collect clean 0-hole right-well-open boards grouped into fixed avgH strata
  // (holding h[9] == 0 and min(h[0..8]) >= 4 so Tetris-readiness is constant!).
  struct Stratum {
    const char *label;
    int sumMin;
    int sumMax; // sum of cols 0..8
    std::vector<CleanBoardSample> samples;
  };
  std::vector<Stratum> strata = {
      {"low  (avgH 4.0..5.0, minH>=4)", 36, 45, {}},
      {"mid  (avgH 6.0..7.0, minH>=4)", 54, 63, {}},
      {"high (avgH 8.0..9.0, minH>=4)", 72, 81, {}},
      {"all clean (h9=0, sumH 18..90)", 18, 90, {}},
  };

  std::unordered_map<uint64_t, std::pair<double, int>> surfAcc;
  std::unordered_map<uint64_t, std::array<int, 10>> surfRepH;

  uint64_t cleanOpenCount = 0;
  for (uint64_t i = 0; i < numBoards; ++i) {
    const das::BoardKey key = keyAtFn(i);
    if (das::boardKeyNumHoles(key) != 0) continue;
    int h[10];
    uint64_t s = key.lo;
    int sum9 = 0;
    int min9 = 20;
    int max9 = 0;
    for (int c = 0; c < 10; ++c) {
      h[c] = static_cast<int>(s & 0x1FULL);
      s >>= 5;
      if (c < 9) {
        sum9 += h[c];
        min9 = std::min(min9, h[c]);
        max9 = std::max(max9, h[c]);
      }
    }
    if (h[9] != 0) continue;
    double v = 0.0;
    if (!valAtFn(i, v)) continue;
    cleanOpenCount++;

    int b7Idx = 0;
    int excessGap = 0;
    const float sr = evalSurfaceRank(h, &b7Idx, &excessGap);
    CleanBoardSample smp{};
    smp.key = key;
    std::memcpy(smp.h, h, sizeof(h));
    smp.sumH = sum9;
    smp.minLeft9 = min9;
    smp.maxLeft9 = max9;
    smp.vTb = v;
    smp.surfRank = sr;

    for (size_t si = 0; si < 3; ++si) {
      if (min9 >= 4 && sum9 >= strata[si].sumMin && sum9 <= strata[si].sumMax) {
        strata[si].samples.push_back(smp);
      }
    }
    if (sum9 >= 18 && sum9 <= 90) {
      strata[3].samples.push_back(smp);
    }
    // For cross-regime surface comparison: record clean boards at exact avgH ~ 6 (sum9 in 52..56,
    // min9 >= 4, excessGap == 0) keyed by b7Idx
    if (outSurfaceMeanMap != nullptr && min9 >= 4 && sum9 >= 52 && sum9 <= 56 && excessGap == 0) {
      auto &acc = surfAcc[static_cast<uint64_t>(b7Idx)];
      acc.first += v;
      acc.second += 1;
      if (acc.second == 1) {
        std::array<int, 10> arr{};
        for (int c = 0; c < 10; ++c) arr[c] = h[c];
        surfRepH[static_cast<uint64_t>(b7Idx)] = arr;
      }
    }
  }

  std::printf("Clean open-well boards scanned: %llu\n",
              static_cast<unsigned long long>(cleanOpenCount));
  for (auto &st : strata) {
    if (st.samples.size() < 20) {
      std::printf("  %-32s: n=%zu (too few)\n", st.label, st.samples.size());
      continue;
    }
    // Subsample evenly to <= 50,000 for fast exact Spearman
    const size_t step = std::max<size_t>(1, st.samples.size() / 50000);
    std::vector<double> xs, ys;
    xs.reserve(st.samples.size() / step + 1);
    ys.reserve(st.samples.size() / step + 1);
    for (size_t k = 0; k < st.samples.size(); k += step) {
      xs.push_back(st.samples[k].surfRank);
      ys.push_back(st.samples[k].vTb);
    }
    const double rho = computeSpearman(xs, ys);
    const double pear = computePearson(xs, ys);
    std::printf("  %-32s: n=%7zu (used %5zu) | Spearman=%.4f  Pearson=%.4f\n", st.label,
                st.samples.size(), xs.size(), rho, pear);
  }

  // Print worst disagreements in mid stratum (avgH 6.0..7.0, minH >= 4)
  if (strata[1].samples.size() >= 200) {
    const auto &smps = strata[1].samples;
    std::vector<double> srs, vts;
    srs.reserve(smps.size());
    vts.reserve(smps.size());
    for (const auto &s : smps) {
      srs.push_back(s.surfRank);
      vts.push_back(s.vTb);
    }
    auto rSr = toRanks(srs);
    auto rVt = toRanks(vts);
    const double invN = 1.0 / static_cast<double>(smps.size());
    std::vector<std::pair<double, size_t>> diffs;
    diffs.reserve(smps.size());
    for (size_t k = 0; k < smps.size(); ++k) {
      diffs.emplace_back((rVt[k] - rSr[k]) * invN, k);
    }
    std::sort(diffs.begin(), diffs.end());
    std::printf("  Top 5 boards TB LOVES that ranks_base_7 HATES (mid stratum):\n");
    for (int t = 0; t < 5 && t < static_cast<int>(diffs.size()); ++t) {
      const auto &item = diffs[diffs.size() - 1 - t];
      const auto &s = smps[item.second];
      std::printf("    h=[%d,%d,%d,%d,%d,%d,%d,%d,%d|%d]  V_TB=%.3f (pct=%.1f%%)  rateSurf=%.1f "
                  "(pct=%.1f%%)\n",
                  s.h[0], s.h[1], s.h[2], s.h[3], s.h[4], s.h[5], s.h[6], s.h[7], s.h[8], s.h[9],
                  s.vTb, 100.0 * rVt[item.second] * invN, s.surfRank,
                  100.0 * rSr[item.second] * invN);
    }
    std::printf("  Top 5 boards ranks_base_7 LOVES that TB HATES (mid stratum):\n");
    for (int t = 0; t < 5 && t < static_cast<int>(diffs.size()); ++t) {
      const auto &item = diffs[t];
      const auto &s = smps[item.second];
      std::printf("    h=[%d,%d,%d,%d,%d,%d,%d,%d,%d|%d]  V_TB=%.3f (pct=%.1f%%)  rateSurf=%.1f "
                  "(pct=%.1f%%)\n",
                  s.h[0], s.h[1], s.h[2], s.h[3], s.h[4], s.h[5], s.h[6], s.h[7], s.h[8], s.h[9],
                  s.vTb, 100.0 * rVt[item.second] * invN, s.surfRank,
                  100.0 * rSr[item.second] * invN);
    }
  }

  // 2. 1-ply clean sibling decision accuracy (0-hole, 0-line-clear moves landing in-TB, so
  //    every candidate has the EXACT same post-move average height!).
  const das::BackendContexts bc = das::BackendContexts::make(speed);
  das::Rng rng(20261224ULL ^ static_cast<uint64_t>(level * 131));
  const auto &pool = strata[3].samples;
  int decCount = 0;
  int surfTop1 = 0;
  int surfTop3 = 0;
  int fastTop1 = 0;
  int fastTop3 = 0;
  double surfRegretSum = 0.0;
  double fastRegretSum = 0.0;
  double randRegretSum = 0.0;
  double candSum = 0.0;

  std::vector<LockPlacement> moves;
  moves.reserve(64);
  if (!pool.empty()) {
    for (int trial = 0; trial < 20000 && decCount < 5000; ++trial) {
      const auto &parent = pool[static_cast<size_t>(rng.nextInt(static_cast<int>(pool.size())))];
      uint16_t pRows[das::BOARD_ROWS];
      das::decodeBoardKey(parent.key, pRows);
      const das::Board20 pb = das::Board20::fromRows(pRows);
      const GameState gs = das::board20ToGameState(pb, level, 40, bc, AGGRO);
      const EvalContext ctx = getEvalContext(gs, bc.lookup, false, AGGRO);
      const int pieceIdx = rng.nextInt(7);
      moves.clear();
      fastMoveSearch(gs, &PIECE_LIST[pieceIdx], ctx.pieceRangeContext.inputFrameTimeline, moves);
      if (moves.size() < 4) continue;

      struct Cand {
        double vTb;
        float surf;
        float fast;
      };
      std::vector<Cand> cands;
      cands.reserve(moves.size());
      for (const LockPlacement &m : moves) {
        GameState after = advanceGameState(gs, m, &ctx);
        if (after.lines != gs.lines) continue; // keep strictly 0-line-clear equal-height siblings
        if (after.numTrueHoles != 0) continue;
        if (after.surfaceArray[9] != 0) continue;
        const das::Board20 ab = das::gameStateToBoard20(after);
        das::BoardKey ak{};
        if (!das::encodeBoardKey(ab.rows(), ak)) continue;
        double vChild = 0.0;
        if (!lookupFn(ak, vChild)) continue;
        const float sr = evalSurfaceRank(after.surfaceArray);
        const float fe = fastEval(gs, after, m, &ctx, nullptr);
        cands.push_back({vChild, sr, fe});
      }
      if (cands.size() < 4) continue;

      // Sort descending by true V_TB
      std::sort(cands.begin(), cands.end(), [](const Cand &a, const Cand &b) {
        return a.vTb > b.vTb;
      });
      const double bestV = cands[0].vTb;
      const double top3V = cands[std::min<size_t>(2, cands.size() - 1)].vTb;

      size_t bestSurfIdx = 0;
      size_t bestFastIdx = 0;
      double meanV = 0.0;
      for (size_t k = 0; k < cands.size(); ++k) {
        meanV += cands[k].vTb;
        if (cands[k].surf > cands[bestSurfIdx].surf) bestSurfIdx = k;
        if (cands[k].fast > cands[bestFastIdx].fast) bestFastIdx = k;
      }
      meanV /= static_cast<double>(cands.size());

      if (bestSurfIdx == 0 || (bestV - cands[bestSurfIdx].vTb) < 1e-6) surfTop1++;
      if (cands[bestSurfIdx].vTb >= top3V - 1e-6) surfTop3++;
      if (bestFastIdx == 0 || (bestV - cands[bestFastIdx].vTb) < 1e-6) fastTop1++;
      if (cands[bestFastIdx].vTb >= top3V - 1e-6) fastTop3++;
      surfRegretSum += (bestV - cands[bestSurfIdx].vTb);
      fastRegretSum += (bestV - cands[bestFastIdx].vTb);
      randRegretSum += (bestV - meanV);
      candSum += static_cast<double>(cands.size());
      decCount++;
    }
  }

  if (decCount > 0) {
    std::printf("  1-ply Equal-Height Clean Sibling Decisions (n=%d, avg %.1f cands/dec):\n",
                decCount, candSum / decCount);
    std::printf("    rateSurface() only : top1=%5.2f%%  top3=%5.2f%%  meanRegret=%.4f Teq\n",
                100.0 * surfTop1 / decCount, 100.0 * surfTop3 / decCount,
                surfRegretSum / decCount);
    std::printf("    full fastEval()    : top1=%5.2f%%  top3=%5.2f%%  meanRegret=%.4f Teq\n",
                100.0 * fastTop1 / decCount, 100.0 * fastTop3 / decCount,
                fastRegretSum / decCount);
    std::printf("    random clean move  :                              meanRegret=%.4f Teq\n",
                randRegretSum / decCount);
  }

  if (outSurfaceMeanMap != nullptr) {
    for (const auto &kv : surfAcc) {
      auto &dst = (*outSurfaceMeanMap)[kv.first];
      dst.first = kv.second.first / static_cast<double>(kv.second.second);
      for (int c = 0; c < 10; ++c) dst.second[c] = surfRepH[kv.first][c];
    }
  }
}

} // namespace

int main() {
  std::string err;

  // 1. 30 Hz L19 Closed-MDP (500k clean core)
  das::MappedDasTablebase tb30;
  if (!tb30.open("experimental/das_tablebase/data/l19_30hz/macro_500k/"
                 "clean_500k_v2_opt2_m14_m05.tb.bin",
                 &err)) {
    std::fprintf(stderr, "Failed to open 30Hz TB: %s\n", err.c_str());
    return 1;
  }
  std::unordered_map<uint64_t, std::pair<double, int[10]>> map30;
  auditRegime(
      "30 Hz L19 Closed-MDP (max5=14)", das::InputSpeed::Hz30, 19, tb30.size(),
      [&](uint64_t i) { return tb30.keyAt(i); },
      [&](uint64_t i, double &out) {
        if (!tb30.recordValuesValidAt(i)) return false;
        float row[das::NUM_PIECES];
        tb30.copyValuesAt(i, row);
        out = das::expectedValueFromRow(row, tb30.rngMode());
        return std::isfinite(out);
      },
      [&](das::BoardKey k, double &out) {
        const uint64_t idx = tb30.findIndex(k);
        if (idx == das::MappedDasTablebase::NOT_FOUND || !tb30.recordValuesValidAt(idx))
          return false;
        float row[das::NUM_PIECES];
        tb30.copyValuesAt(idx, row);
        out = das::expectedValueFromRow(row, tb30.rngMode());
        return std::isfinite(out);
      },
      &map30);

  // 2. 10 Hz L18 NNB Spatial TB (5M)
  das::MappedNnbTablebase tb18;
  if (!tb18.open("experimental/das_tablebase/data/l18_nnb/dig_arch_lab/"
                 "tb_spatial_g980_v3_m250.nnb.tb.bin",
                 &err)) {
    std::fprintf(stderr, "Failed to open 10Hz L18 NNB TB: %s\n", err.c_str());
    return 1;
  }
  std::unordered_map<uint64_t, std::pair<double, int[10]>> map18;
  auditRegime(
      "10 Hz L18 NNB Spatial TB (max5=10)", das::InputSpeed::Hz10, 18, tb18.size(),
      [&](uint64_t i) { return tb18.keyAt(i); },
      [&](uint64_t i, double &out) {
        if (!tb18.recordValuesValidAt(i)) return false;
        out = tb18.expectedValueAt(i);
        return std::isfinite(out);
      },
      [&](das::BoardKey k, double &out) {
        uint64_t idx = 0;
        if (!tb18.findIndex(k, idx) || !tb18.recordValuesValidAt(idx)) return false;
        out = tb18.expectedValueAt(idx);
        return std::isfinite(out);
      },
      &map18);

  // 3. 10 Hz L19 18f RT Closed-MDP (1.5M)
  das::MappedDasRtTablebase tb19;
  if (!tb19.open("experimental/das_tablebase/data/rt18/phase2/"
                 "rt18_closed_1p5m_p0_opt2_m005.tb.bin",
                 &err)) {
    std::fprintf(stderr, "Failed to open 10Hz L19 RT Closed-MDP TB: %s\n", err.c_str());
    return 1;
  }
  const int kBuckets = tb19.numDasBuckets();
  const int fullBucket = kBuckets - 1;
  std::unordered_map<uint64_t, std::pair<double, int[10]>> map19;
  auditRegime(
      "10 Hz L19 18f RT Closed-MDP (max5=6)", das::InputSpeed::Hz10, 19, tb19.size(),
      [&](uint64_t i) { return tb19.keyAt(i); },
      [&](uint64_t i, double &out) {
        float vals[das::MAX_RT_VALUES_PER_BOARD];
        tb19.copyValuesAt(i, vals);
        float fullRow[das::NUM_PIECES];
        for (int p = 0; p < das::NUM_PIECES; ++p) {
          fullRow[p] = vals[p * kBuckets + fullBucket];
          if (!std::isfinite(fullRow[p]) || fullRow[p] < 0.0f) return false;
        }
        out = das::expectedValueFromRow(fullRow, tb19.rngMode());
        return std::isfinite(out);
      },
      [&](das::BoardKey k, double &out) {
        const uint64_t idx = tb19.findIndex(k);
        if (idx == das::MappedDasRtTablebase::NOT_FOUND) return false;
        float vals[das::MAX_RT_VALUES_PER_BOARD];
        tb19.copyValuesAt(idx, vals);
        float fullRow[das::NUM_PIECES];
        for (int p = 0; p < das::NUM_PIECES; ++p) {
          fullRow[p] = vals[p * kBuckets + fullBucket];
          if (!std::isfinite(fullRow[p]) || fullRow[p] < 0.0f) return false;
        }
        out = das::expectedValueFromRow(fullRow, tb19.rngMode());
        return std::isfinite(out);
      },
      &map19);

  // 4. Cross-regime surface correlation on overlapping clean avgH~6 shapes!
  std::printf("\n============================================================\n");
  std::printf("CROSS-REGIME SURFACE CORRELATION (shared b7 shapes, avgH~6, minH>=4)\n");
  std::printf("============================================================\n");
  auto comparePair = [](const char *label,
                        const std::unordered_map<uint64_t, std::pair<double, int[10]>> &a,
                        const std::unordered_map<uint64_t, std::pair<double, int[10]>> &b) {
    std::vector<double> va, vb, vs;
    for (const auto &kv : a) {
      auto it = b.find(kv.first);
      if (it == b.end()) continue;
      va.push_back(kv.second.first);
      vb.push_back(it->second.first);
      vs.push_back(evalSurfaceRank(kv.second.second));
    }
    std::printf("  %-34s: shared=%5zu | Spearman(A,B)=%.4f  (vs ranks: A=%.4f, B=%.4f)\n", label,
                va.size(), computeSpearman(va, vb), computeSpearman(va, vs),
                computeSpearman(vb, vs));
  };
  comparePair("30Hz L19  vs  10Hz L18 NNB", map30, map18);
  comparePair("30Hz L19  vs  10Hz L19 RT", map30, map19);
  comparePair("10Hz L18  vs  10Hz L19 RT", map18, map19);

  return 0;
}
