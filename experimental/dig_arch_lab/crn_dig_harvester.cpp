// Multi-threaded deep-horizon CRN (Common Random Numbers) TB-re-entry playout relabeler for
// NNB Level 18 SRDIGT02 datasets.
//
// For each crisis decision (board, curPiece) and all its legal placements a_1..a_K:
//   - Stratifies M = 64 shared future piece streams so stream[r][0] matches the exact
//     NES_TRANSITION_NUM[curPiece][n] / 64 distribution (zero ply-1 sampling variance!).
//   - Plays each candidate forward under (tb_g975r5 + walkerNn) up to H pieces (default 40),
//     terminating immediately with exact discounted TB value upon TB re-entry (ch.chosenInTb),
//     0 on topout, or walkerNn bootstrap if still out-of-TB after H pieces.
//   - Writes standard SRDIGT02 where contBellman = mean CRN continuation value and
//     qBellman = qRollout = rew(lc) + dFac(lc) * contBellman.

#include "experimental/das_tablebase/core_20row.hpp"
#include "experimental/das_tablebase/nnb_search_20row.hpp"
#include "experimental/das_tablebase/nnue_20row.hpp"
#include "experimental/das_tablebase/out_of_tb_teacher_20row.hpp"
#include "experimental/das_tablebase/tablebase_io_20row.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

struct Config {
  std::string inPath;
  std::string tbPath;
  std::string nnPath;
  std::string outPath;
  std::string survOutPath; // Optional: float32[M, 2] = (tb_reentry_frac, topout_frac) per move
  int maxDecisions = 0;    // 0 = all
  int offset = -1;         // >= 0 selects contiguous slice [offset .. offset + maxDecisions)
  int stridePhase = 0;     // Phase offset for disjoint strided shards (0..stride-1)
  int numStreams = 64;     // Exact NES denominator when 64 (or multiple of 64)
  int horizon = 40;
  double outMargin = 0.05;
  int threads = 10;
  uint64_t seed = 91000000ULL;
  // Optional tier caps (0 = no cap)
  int maxT1 = 0;
  int maxT2 = 0;
  int maxT3 = 0;
};

struct RelabelStats {
  std::atomic<uint64_t> totalRollouts{0};
  std::atomic<uint64_t> totalSteps{0};
  std::atomic<uint64_t> tbReentries{0};
  std::atomic<uint64_t> topouts{0};
  std::atomic<uint64_t> horizonCaps{0};
};

double runOneCrnContinuation(const das::Board20 &startBoard, int startPrev, const int8_t *pieceSeq,
                             int horizon, int gravity, double gamma, das::DiscountMode discMode,
                             const das::StepDiscountTable20 &disc,
                             const das::IndexedNnbTablebase &tb, const das::TinyDasNet &nn,
                             double outMargin, das::PlacementList &pl, uint64_t &stepsOut,
                             uint8_t &endReasonOut) noexcept {
  // Fast spawn-death check on startBoard before first step
  const uint16_t *sr = startBoard.rows();
  if ((((sr[0] | sr[1] | sr[2]) & das::FULL_ROW_MASK) != 0U)
      && !das::anyPieceHasLegalMove10Hz(sr, gravity)) {
    endReasonOut = 1; // topout
    return 0.0;
  }

  das::Board20 b = startBoard;
  int prev = startPrev;
  double accRew = 0.0;
  double discPow = 1.0;

  for (int t = 0; t < horizon; ++t) {
    const int curP = static_cast<int>(pieceSeq[t]);
    const das::HybridNnbChoice20 ch =
        das::chooseHybridNnbMove20(b, curP, gravity, gamma, discMode, &tb, &nn, outMargin, pl);
    ++stepsOut;
    if (!ch.hasMove) {
      endReasonOut = 1; // topout
      return accRew;
    }
    accRew += discPow * das::REWARD_NORM_TETRIS[ch.linesCleared];
    discPow *= disc.f[ch.linesCleared];

    if (ch.chosenInTb) {
      double tbCont = 0.0;
      if (tb.lookupContinuation(ch.afterKey, curP, tbCont)) {
        endReasonOut = 0; // TB re-entry
        return accRew + discPow * tbCont;
      }
    }
    b = ch.afterBoard;
    prev = curP;
  }

  // Still alive and out-of-TB at horizon H: bootstrap with walker non-negative continuation
  double raw = 0.0, nonNeg = 0.0;
  nn.evalContinuationPair(b.rows(), prev, raw, nonNeg, gravity);
  endReasonOut = 2; // horizon cap
  return accRew + discPow * nonNeg;
}

bool writeSrDigT02(const std::string &path, const das::OutOfTbTeacherDataset &ds) {
  const std::string tmpPath = path + ".tmp";
  {
    std::ofstream ofs(tmpPath, std::ios::binary | std::ios::trunc);
    if (!ofs) {
      return false;
    }
    ofs.write(reinterpret_cast<const char *>(&ds.header), sizeof(ds.header));
    if (!ds.decisions.empty()) {
      ofs.write(reinterpret_cast<const char *>(ds.decisions.data()),
                static_cast<std::streamsize>(ds.decisions.size()
                                             * sizeof(das::OutOfTbTeacherDecisionRec)));
    }
    if (!ds.moves.empty()) {
      ofs.write(reinterpret_cast<const char *>(ds.moves.data()),
                static_cast<std::streamsize>(ds.moves.size() * sizeof(das::OutOfTbTeacherMoveRec)));
    }
    if (!ofs.good()) {
      return false;
    }
  }
  return std::rename(tmpPath.c_str(), path.c_str()) == 0;
}

} // namespace

int main(int argc, char **argv) {
  Config cfg;
  for (int i = 1; i < argc; ++i) {
    std::string_view arg(argv[i]);
    auto getVal = [&](std::string_view pfx) -> std::string_view { return arg.substr(pfx.size()); };
    if (arg.rfind("--in=", 0) == 0) {
      cfg.inPath = std::string(getVal("--in="));
    } else if (arg.rfind("--tb=", 0) == 0) {
      cfg.tbPath = std::string(getVal("--tb="));
    } else if (arg.rfind("--nn=", 0) == 0) {
      cfg.nnPath = std::string(getVal("--nn="));
    } else if (arg.rfind("--out=", 0) == 0) {
      cfg.outPath = std::string(getVal("--out="));
    } else if (arg.rfind("--surv-out=", 0) == 0) {
      cfg.survOutPath = std::string(getVal("--surv-out="));
    } else if (arg.rfind("--max-decisions=", 0) == 0) {
      cfg.maxDecisions = std::atoi(std::string(getVal("--max-decisions=")).c_str());
    } else if (arg.rfind("--offset=", 0) == 0) {
      cfg.offset = std::atoi(std::string(getVal("--offset=")).c_str());
    } else if (arg.rfind("--stride-phase=", 0) == 0) {
      cfg.stridePhase = std::atoi(std::string(getVal("--stride-phase=")).c_str());
    } else if (arg.rfind("--streams=", 0) == 0) {
      cfg.numStreams = std::atoi(std::string(getVal("--streams=")).c_str());
    } else if (arg.rfind("--horizon=", 0) == 0) {
      cfg.horizon = std::atoi(std::string(getVal("--horizon=")).c_str());
    } else if (arg.rfind("--out-margin=", 0) == 0) {
      cfg.outMargin = std::atof(std::string(getVal("--out-margin=")).c_str());
    } else if (arg.rfind("--threads=", 0) == 0) {
      cfg.threads = std::atoi(std::string(getVal("--threads=")).c_str());
    } else if (arg.rfind("--seed=", 0) == 0) {
      cfg.seed = std::strtoull(std::string(getVal("--seed=")).c_str(), nullptr, 10);
    } else if (arg.rfind("--max-t1=", 0) == 0) {
      cfg.maxT1 = std::atoi(std::string(getVal("--max-t1=")).c_str());
    } else if (arg.rfind("--max-t2=", 0) == 0) {
      cfg.maxT2 = std::atoi(std::string(getVal("--max-t2=")).c_str());
    } else if (arg.rfind("--max-t3=", 0) == 0) {
      cfg.maxT3 = std::atoi(std::string(getVal("--max-t3=")).c_str());
    } else {
      std::fprintf(stderr, "Unknown arg: %s\n", argv[i]);
      return 1;
    }
  }
  if (cfg.inPath.empty() || cfg.tbPath.empty() || cfg.nnPath.empty() || cfg.outPath.empty()) {
    std::fprintf(stderr, "Required: --in --tb --nn --out\n");
    return 1;
  }

  // Load source SRDIGT02
  das::OutOfTbTeacherDataset src;
  {
    std::ifstream ifs(cfg.inPath, std::ios::binary);
    if (!ifs) {
      std::fprintf(stderr, "Cannot open --in: %s\n", cfg.inPath.c_str());
      return 1;
    }
    ifs.read(reinterpret_cast<char *>(&src.header), sizeof(src.header));
    if (std::memcmp(src.header.magic, "SRDIGT02", 8) != 0) {
      std::fprintf(stderr, "Input is not SRDIGT02\n");
      return 1;
    }
    src.decisions.resize(src.header.numDecisions);
    src.moves.resize(src.header.totalMoves);
    ifs.read(reinterpret_cast<char *>(src.decisions.data()),
             static_cast<std::streamsize>(src.decisions.size()
                                          * sizeof(das::OutOfTbTeacherDecisionRec)));
    ifs.read(reinterpret_cast<char *>(src.moves.data()),
             static_cast<std::streamsize>(src.moves.size() * sizeof(das::OutOfTbTeacherMoveRec)));
    if (!ifs) {
      std::fprintf(stderr, "Short read on --in\n");
      return 1;
    }
  }

  // Select decisions (deterministic stride/quota across tiers so T1/T2/T3 are representative)
  std::vector<size_t> selectedIdx;
  if (cfg.maxT1 > 0 || cfg.maxT2 > 0 || cfg.maxT3 > 0) {
    int got[4] = {};
    const int cap[4] = {0, cfg.maxT1, cfg.maxT2, cfg.maxT3};
    for (size_t i = 0; i < src.decisions.size(); ++i) {
      const uint8_t t = src.decisions[i].crisisTier;
      if (t >= 1U && t <= 3U && (cap[t] == 0 || got[t] < cap[t])) {
        if (cap[t] > 0) {
          ++got[t];
          selectedIdx.push_back(i);
        }
      }
    }
  } else if (cfg.offset >= 0) {
    const size_t start = std::min<size_t>(static_cast<size_t>(cfg.offset), src.decisions.size());
    const size_t avail = src.decisions.size() - start;
    const size_t n = (cfg.maxDecisions > 0)
                         ? std::min<size_t>(static_cast<size_t>(cfg.maxDecisions), avail)
                         : avail;
    selectedIdx.reserve(n);
    for (size_t k = 0; k < n; ++k) {
      selectedIdx.push_back(start + k);
    }
  } else {
    const size_t n =
        (cfg.maxDecisions > 0)
            ? std::min<size_t>(static_cast<size_t>(cfg.maxDecisions), src.decisions.size())
            : src.decisions.size();
    selectedIdx.reserve(n);
    // Evenly stride across input with phase offset so multiple 12k shards are strictly disjoint
    for (size_t k = 0; k < n; ++k) {
      const size_t base = (k * src.decisions.size()) / n;
      selectedIdx.push_back((base + static_cast<size_t>(cfg.stridePhase)) % src.decisions.size());
    }
  }

  // Build compacted output dataset structure before parallel labeling
  das::OutOfTbTeacherDataset outDs;
  outDs.header = src.header;
  outDs.header.harvestSeed = cfg.seed;
  outDs.header.rolloutHorizon = static_cast<uint32_t>(cfg.horizon);
  outDs.header.rolloutCount = static_cast<uint32_t>(cfg.numStreams);
  outDs.decisions.reserve(selectedIdx.size());
  for (size_t idx : selectedIdx) {
    auto rec = src.decisions[idx];
    const uint32_t srcOff = rec.moveOffset;
    rec.moveOffset = static_cast<uint32_t>(outDs.moves.size());
    rec.hasRolloutQ = 1U;
    outDs.decisions.push_back(rec);
    for (uint16_t m = 0; m < rec.moveCount; ++m) {
      outDs.moves.push_back(src.moves[static_cast<size_t>(srcOff + m)]);
    }
  }
  outDs.header.numDecisions = static_cast<uint32_t>(outDs.decisions.size());
  outDs.header.totalMoves = static_cast<uint32_t>(outDs.moves.size());

  // Load TB and walker NN
  das::IndexedNnbTablebase tb;
  double tbGamma = 0.975;
  das::DiscountMode tbDiscMode = das::DiscountMode::PerLine;
  int tbLevel = 18;
  int gravity = das::GRAVITY_L18;
  das::RngMode tbRng = das::RngMode::Nes;
  das::InputSpeed tbInputSpeed = das::InputSpeed::Hz10;
  {
    das::MappedNnbTablebase mtb;
    std::string err;
    if (!mtb.open(cfg.tbPath, &err, false) || !tb.buildFromMapped(mtb, &err)) {
      std::fprintf(stderr, "Failed loading TB: %s\n", err.c_str());
      return 1;
    }
    tbGamma = mtb.gamma();
    tbDiscMode = mtb.discountMode();
    tbLevel = mtb.level();
    gravity = mtb.gravity();
    tbRng = mtb.rngMode();
    tbInputSpeed = mtb.inputSpeed();
    mtb.close();
  }
  if (tbRng != das::RngMode::Nes || tbInputSpeed != das::InputSpeed::Hz10) {
    std::fprintf(stderr, "Unsupported TB rngMode=%u inputSpeed=%u (requires NES 10Hz)\n",
                 static_cast<unsigned>(tbRng), static_cast<unsigned>(tbInputSpeed));
    return 1;
  }
  das::TinyDasNet nn;
  {
    std::string err;
    if (!nn.loadForMode(cfg.nnPath, das::PlayMode::NoNextBox, &err)) {
      std::fprintf(stderr, "Failed loading NN: %s\n", err.c_str());
      return 1;
    }
    if (nn.isFiniteHorizon()
        || nn.rngMode != tbRng
        || nn.inputSpeed != tbInputSpeed
        || (nn.trainedLevel != 0U && static_cast<int>(nn.trainedLevel) != tbLevel)) {
      std::fprintf(stderr, "Walker NN metadata mismatch with TB\n");
      return 1;
    }
  }

  outDs.header.level = static_cast<uint32_t>(tbLevel);
  outDs.header.rngMode = static_cast<uint32_t>(tbRng);
  outDs.header.discountMode = static_cast<uint32_t>(tbDiscMode);
  outDs.header.inputSpeed = static_cast<uint8_t>(tbInputSpeed);
  outDs.header.gamma = tbGamma;

  const das::StepDiscountTable20 disc = das::StepDiscountTable20::make(tbGamma, tbDiscMode);
  const size_t totalDec = outDs.decisions.size();
  const int nThreads = std::max(1, std::min(cfg.threads, static_cast<int>(totalDec)));

  std::fprintf(stderr,
               "[crn_harvester] Starting %zu decisions (%zu moves) | level=%d gamma=%.5f "
               "discMode=%u | streams=%d horizon=%d threads=%d outMargin=%.3f\n",
               totalDec, outDs.moves.size(), tbLevel, tbGamma, static_cast<unsigned>(tbDiscMode),
               cfg.numStreams, cfg.horizon, nThreads, cfg.outMargin);
  std::fflush(stderr);

  const auto tStart = std::chrono::steady_clock::now();
  std::atomic<size_t> nextDec{0};
  std::atomic<size_t> doneDec{0};
  RelabelStats stats;
  std::vector<float> survOut(cfg.survOutPath.empty() ? 0U : outDs.moves.size() * 2U, 0.0f);

  auto worker = [&](int /*tid*/) {
    das::PlacementList pl;
    std::vector<int8_t> seqBuf(static_cast<size_t>(cfg.numStreams)
                               * static_cast<size_t>(cfg.horizon));
    while (true) {
      const size_t di = nextDec.fetch_add(1, std::memory_order_relaxed);
      if (di >= totalDec) {
        break;
      }
      auto &d = outDs.decisions[di];
      const int curP = static_cast<int>(d.curPiece);
      das::Rng rng(cfg.seed + static_cast<uint64_t>(di) * 1000003ULL + 17ULL);

      // Build CRN piece sequences: stratify ply-0 exactly by NES_TRANSITION_NUM/64 when divisible
      // by 64
      const bool exactStrat64 = (cfg.numStreams % das::NES_TRANSITION_DENOM) == 0;
      if (exactStrat64) {
        const int reps = cfg.numStreams / das::NES_TRANSITION_DENOM;
        int sIdx = 0;
        for (int n = 0; n < das::NUM_PIECES; ++n) {
          const int cnt = das::NES_TRANSITION_NUM[curP][n] * reps;
          for (int c = 0; c < cnt; ++c) {
            int8_t *row = &seqBuf[static_cast<size_t>(sIdx) * static_cast<size_t>(cfg.horizon)];
            int p = n;
            row[0] = static_cast<int8_t>(p);
            for (int t = 1; t < cfg.horizon; ++t) {
              p = rng.sampleNextPiece(das::RngMode::Nes, p);
              row[t] = static_cast<int8_t>(p);
            }
            ++sIdx;
          }
        }
      } else {
        // Rounded proportional NES ply-1 counts summing exactly to cfg.numStreams
        int sIdx = 0;
        double cumExact = 0.0;
        int cumAssigned = 0;
        for (int n = 0; n < das::NUM_PIECES; ++n) {
          cumExact += das::pieceTransitionProb(das::RngMode::Nes, curP, n)
                      * static_cast<double>(cfg.numStreams);
          const int targetCum = (n == das::NUM_PIECES - 1)
                                    ? cfg.numStreams
                                    : static_cast<int>(std::llround(cumExact));
          const int cnt = std::max(0, targetCum - cumAssigned);
          cumAssigned += cnt;
          for (int c = 0; c < cnt; ++c) {
            int8_t *row = &seqBuf[static_cast<size_t>(sIdx) * static_cast<size_t>(cfg.horizon)];
            int p = n;
            row[0] = static_cast<int8_t>(p);
            for (int t = 1; t < cfg.horizon; ++t) {
              p = rng.sampleNextPiece(das::RngMode::Nes, p);
              row[t] = static_cast<int8_t>(p);
            }
            ++sIdx;
          }
        }
      }

      float bestQ = 0.0f;
      uint64_t locSteps = 0, locTb = 0, locTop = 0, locCap = 0;
      for (uint16_t m = 0; m < d.moveCount; ++m) {
        auto &mr = outDs.moves[static_cast<size_t>(d.moveOffset + m)];
        const double rew1 = das::REWARD_NORM_TETRIS[mr.linesCleared];
        const double dFac1 = disc.f[mr.linesCleared];
        if ((mr.flags & das::OUT_OF_TB_MOVE_FLAG_TERMINAL) != 0U) {
          mr.contBellman = 0.0f;
          mr.qBellman = static_cast<float>(rew1);
          mr.qRollout = mr.qBellman;
          if (!survOut.empty()) {
            const size_t mi = static_cast<size_t>(d.moveOffset + m);
            survOut[2U * mi + 0U] = 0.0f;
            survOut[2U * mi + 1U] = 1.0f;
          }
          if (m == 0 || mr.qBellman > bestQ) {
            bestQ = mr.qBellman;
          }
          continue;
        }
        das::BoardKey ak{};
        double tbCont = 0.0;
        if (das::encodeBoardKey(mr.afterRows, ak, 0) && tb.lookupContinuation(ak, curP, tbCont)) {
          mr.flags = das::OUT_OF_TB_MOVE_FLAG_IN_TB | das::OUT_OF_TB_MOVE_FLAG_SUPERVISED;
          mr.contBellman = static_cast<float>(std::max(0.0, tbCont));
          mr.qBellman =
              static_cast<float>(std::max(0.0, rew1 + dFac1 * static_cast<double>(mr.contBellman)));
          mr.qRollout = mr.qBellman;
          if (!survOut.empty()) {
            const size_t mi = static_cast<size_t>(d.moveOffset + m);
            survOut[2U * mi + 0U] = 1.0f;
            survOut[2U * mi + 1U] = 0.0f;
          }
          if (m == 0 || mr.qBellman > bestQ) {
            bestQ = mr.qBellman;
          }
          continue;
        }
        const das::Board20 b1 = das::Board20::fromRows(mr.afterRows);
        double sumCont = 0.0;
        int mvTb = 0, mvTop = 0;
        for (int sIdx = 0; sIdx < cfg.numStreams; ++sIdx) {
          const int8_t *seqPtr =
              &seqBuf[static_cast<size_t>(sIdx) * static_cast<size_t>(cfg.horizon)];
          uint8_t reason = 0;
          sumCont +=
              runOneCrnContinuation(b1, curP, seqPtr, cfg.horizon, gravity, tbGamma, tbDiscMode,
                                    disc, tb, nn, cfg.outMargin, pl, locSteps, reason);
          if (reason == 0) {
            ++locTb;
            ++mvTb;
          } else if (reason == 1) {
            ++locTop;
            ++mvTop;
          } else {
            ++locCap;
          }
        }
        if (!survOut.empty()) {
          const size_t mi = static_cast<size_t>(d.moveOffset + m);
          survOut[2U * mi + 0U] = static_cast<float>(mvTb) / static_cast<float>(cfg.numStreams);
          survOut[2U * mi + 1U] = static_cast<float>(mvTop) / static_cast<float>(cfg.numStreams);
        }
        const double meanCont = std::max(0.0, sumCont / static_cast<double>(cfg.numStreams));
        const double meanQ = std::max(0.0, rew1 + dFac1 * meanCont);
        mr.contBellman = static_cast<float>(meanCont);
        mr.qBellman = static_cast<float>(meanQ);
        mr.qRollout = mr.qBellman;
        mr.flags = das::OUT_OF_TB_MOVE_FLAG_SUPERVISED;
        if (m == 0 || mr.qBellman > bestQ) {
          bestQ = mr.qBellman;
        }
      }
      d.vParentBellman = bestQ;
      stats.totalRollouts.fetch_add(static_cast<uint64_t>(d.moveCount)
                                        * static_cast<uint64_t>(cfg.numStreams),
                                    std::memory_order_relaxed);
      stats.totalSteps.fetch_add(locSteps, std::memory_order_relaxed);
      stats.tbReentries.fetch_add(locTb, std::memory_order_relaxed);
      stats.topouts.fetch_add(locTop, std::memory_order_relaxed);
      stats.horizonCaps.fetch_add(locCap, std::memory_order_relaxed);

      const size_t done = doneDec.fetch_add(1, std::memory_order_relaxed) + 1;
      if (done == totalDec || (done % 500 == 0)) {
        const double elapsed =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count();
        const double rate = static_cast<double>(done) / std::max(elapsed, 1e-6);
        const double eta = static_cast<double>(totalDec - done) / std::max(rate, 1e-6);
        const uint64_t rTot =
            std::max<uint64_t>(1, stats.tbReentries + stats.topouts + stats.horizonCaps);
        std::fprintf(
            stderr,
            "[progress] %zu/%zu dec (%.1f dec/s) | elapsed %.1fs ETA %.1fs | "
            "avgSteps=%.2f | TB=%.1f%% top=%.1f%% cap=%.1f%%\n",
            done, totalDec, rate, elapsed, eta,
            static_cast<double>(stats.totalSteps.load()) / static_cast<double>(rTot),
            100.0 * static_cast<double>(stats.tbReentries.load()) / static_cast<double>(rTot),
            100.0 * static_cast<double>(stats.topouts.load()) / static_cast<double>(rTot),
            100.0 * static_cast<double>(stats.horizonCaps.load()) / static_cast<double>(rTot));
        std::fflush(stderr);
      }
    }
  };

  std::vector<std::thread> workers;
  workers.reserve(static_cast<size_t>(nThreads));
  for (int t = 0; t < nThreads; ++t) {
    workers.emplace_back(worker, t);
  }
  for (auto &th : workers) {
    th.join();
  }

  if (!writeSrDigT02(cfg.outPath, outDs)) {
    std::fprintf(stderr, "Failed writing %s\n", cfg.outPath.c_str());
    return 1;
  }
  if (!cfg.survOutPath.empty()) {
    std::ofstream sfs(cfg.survOutPath, std::ios::binary | std::ios::trunc);
    if (!sfs
        || !sfs.write(reinterpret_cast<const char *>(survOut.data()),
                      static_cast<std::streamsize>(survOut.size() * sizeof(float)))) {
      std::fprintf(stderr, "Failed writing %s\n", cfg.survOutPath.c_str());
      return 1;
    }
  }
  const double totalSec =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count();
  std::fprintf(stderr, "[crn_harvester] Wrote %zu dec (%zu moves) -> %s in %.2fs\n",
               outDs.decisions.size(), outDs.moves.size(), cfg.outPath.c_str(), totalSec);
  return 0;
}
