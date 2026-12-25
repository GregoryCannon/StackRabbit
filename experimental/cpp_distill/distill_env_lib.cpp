// Fast multi-threaded C++ shared library (libcpp_distill.dylib) for batched Python/MPS CRN
// stop-at-neutral rollouts, shared IndexedNnbTablebase fast-path lookup, exact spawn-collision
// aliveMask gating, exact ExclusionSet deduplication, synthetic tall-board generation, and
// 2-ply selective (k5) candidate expansion across any (InputSpeed, gravity) regime.
//
// Compile:
//   clang++ -O3 -std=c++17 -Wall -Wextra -Werror -pthread -shared -fPIC \
//     -I experimental/das_tablebase experimental/cpp_distill/distill_env_lib.cpp \
//     -o build/py_dylibs/libcpp_distill.dylib

#include "distill_common.hpp"
#include "../das_tablebase/tablebase_io_20row.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr int kExpandThreads = 6;

inline void lookupTbOptional(const das::IndexedNnbTablebase *tb, const uint16_t after[das::BOARD_ROWS],
                             int prevPiece, uint8_t aliveMask, uint8_t &outInTb,
                             float &outTbVal) noexcept {
  if (aliveMask == 0U) {
    outInTb = 1U; // Dead on spawn: continuation is strictly 0.0, skip NN evaluation
    outTbVal = 0.0f;
    return;
  }
  if (tb != nullptr) {
    das::BoardKey key{};
    double vTb = 0.0;
    if (das::encodeBoardKey(after, key, 0) && tb->lookupContinuation(key, prevPiece, vTb)) {
      outInTb = 1U;
      outTbVal = static_cast<float>(vTb);
      return;
    }
  }
  outInTb = 0U;
  outTbVal = 0.0f;
}

struct RolloutSession {
  int gravity = 2;
  das::InputSpeed speed = das::InputSpeed::Hz10;
  int hNeut = 4;
  int maxSteps = 120;
  int numSlots = 0;

  // Non-owning pointer to a shared IndexedNnbTablebase (lifetime managed by distill_nnb_tb_*).
  const das::IndexedNnbTablebase *nnbTb = nullptr;

  std::vector<uint16_t> boards; // numSlots * 20
  std::vector<uint8_t> curPiece;
  std::vector<uint8_t> prevPiece; // 0..6 or 0xFF
  std::vector<uint8_t> alive;     // 1 while active
  std::vector<uint8_t> dead;      // 1 if topped out
  std::vector<uint8_t> reachedNeut;
  std::vector<int32_t> steps;
  std::vector<int32_t> linesTot;
  std::vector<float> rewTot;
  std::vector<das::Rng> rngs;

  // Candidate buffers populated by distill_session_expand()
  std::vector<int32_t> activeSlots;
  std::vector<int32_t> candOffsets; // size = activeSlots.size() + 1
  std::vector<uint16_t> candRows;   // numCands * 20
  std::vector<uint8_t> candLc;
  std::vector<uint8_t> candCurPiece;
  std::vector<uint8_t> candInTb;     // 1 if resolved in C++ (TB hit OR terminal aliveMask==0)
  std::vector<float> candTbVal;      // continuation value if candInTb == 1
  std::vector<uint8_t> candAliveMask; // 7-bit mask of legal next pieces on `after`

  // Scratch buffers for arbitrary batch 1-ply expansion (used for 2-ply k5 lookahead)
  std::vector<int32_t> batchOffsets;
  std::vector<uint16_t> batchRows;
  std::vector<uint8_t> batchLc;
  std::vector<uint8_t> batchInTb;
  std::vector<float> batchTbVal;
  std::vector<uint8_t> batchAliveMask;
};

struct LocalExpandBuf {
  std::vector<int32_t> activeSlots;
  std::vector<int32_t> candCounts;
  std::vector<uint16_t> rows;
  std::vector<uint8_t> lc;
  std::vector<uint8_t> curPiece;
  std::vector<uint8_t> inTb;
  std::vector<float> tbVal;
  std::vector<uint8_t> aliveMask;
};

} // namespace

extern "C" {

// ---------- Shared IndexedNnbTablebase Handle API ----------

void *distill_nnb_tb_load(const char *path) {
  if (path == nullptr || path[0] == '\0') return nullptr;
  try {
    auto tb = std::make_unique<das::IndexedNnbTablebase>();
    std::string err;
    if (!tb->load(path, &err)) {
      std::fprintf(stderr, "distill_nnb_tb_load failed (%s): %s\n", path, err.c_str());
      return nullptr;
    }
    return static_cast<void *>(tb.release());
  } catch (...) {
    return nullptr;
  }
}

void distill_nnb_tb_destroy(void *tbPtr) {
  delete static_cast<das::IndexedNnbTablebase *>(tbPtr);
}

int distill_nnb_tb_lookup(void *tbPtr, int numBoards, const uint16_t *rows,
                          const int32_t *prevPieces, uint8_t *outHit, float *outVal) {
  if (numBoards <= 0) return 0;
  if (rows == nullptr || prevPieces == nullptr || outHit == nullptr || outVal == nullptr) {
    return -1;
  }
  const auto *tb = static_cast<const das::IndexedNnbTablebase *>(tbPtr);
  int hits = 0;
  for (int i = 0; i < numBoards; ++i) {
    const uint16_t *r = &rows[static_cast<size_t>(i) * das::BOARD_ROWS];
    das::BoardKey key{};
    if (tb != nullptr && das::encodeBoardKey(r, key, 0)) {
      const int pp = prevPieces[i];
      if (pp >= 0 && pp < das::NUM_PIECES) {
        double v = 0.0;
        if (tb->lookupContinuation(key, pp, v)) {
          outHit[i] = 1U;
          outVal[i] = static_cast<float>(v);
          hits++;
          continue;
        }
      } else {
        float pv[das::NUM_PIECES];
        if (tb->lookupPiece(key, pv)) {
          double sum = 0.0;
          for (int p = 0; p < das::NUM_PIECES; ++p) {
            sum += das::NES_STATIONARY_PROB[p] * static_cast<double>(pv[p]);
          }
          outHit[i] = 1U;
          outVal[i] = static_cast<float>(sum);
          hits++;
          continue;
        }
      }
    }
    outHit[i] = 0U;
    outVal[i] = 0.0f;
  }
  return hits;
}

// ---------- Rollout Session API ----------

void *distill_session_create(int gravity, int is30hz, int hNeut, int maxSteps,
                             void *optionalSharedNnbTb) {
  if (gravity < 1 || gravity > 3 || maxSteps <= 0) return nullptr;
  try {
    auto *s = new RolloutSession();
    s->gravity = gravity;
    s->speed = (is30hz != 0) ? das::InputSpeed::Hz30 : das::InputSpeed::Hz10;
    s->hNeut = hNeut;
    s->maxSteps = maxSteps;
    s->nnbTb = static_cast<const das::IndexedNnbTablebase *>(optionalSharedNnbTb);
    return static_cast<void *>(s);
  } catch (...) {
    return nullptr;
  }
}

void distill_session_destroy(void *ptr) {
  delete static_cast<RolloutSession *>(ptr);
}

int distill_session_reset(void *ptr, int numSlots, const uint16_t *startRows,
                          const uint64_t *seeds, int forceStep1) {
  if (ptr == nullptr || numSlots < 0) return -1;
  if (numSlots > 0 && (startRows == nullptr || seeds == nullptr)) return -1;
  try {
    auto *s = static_cast<RolloutSession *>(ptr);
    s->numSlots = numSlots;
    const size_t n = static_cast<size_t>(numSlots);
    if (n > 0) {
      s->boards.assign(startRows, startRows + n * das::BOARD_ROWS);
    } else {
      s->boards.clear();
    }
    s->curPiece.resize(n);
    s->prevPiece.assign(n, 0xFFU);
    s->alive.assign(n, 1U);
    s->dead.assign(n, 0U);
    s->reachedNeut.assign(n, 0U);
    s->steps.assign(n, 0);
    s->linesTot.assign(n, 0);
    s->rewTot.assign(n, 0.0f);
    s->rngs.clear();
    s->rngs.reserve(n);

    for (int i = 0; i < numSlots; ++i) {
      const size_t ui = static_cast<size_t>(i);
      // Always pass through splitmix64Mix so sequential or Weyl-strided caller seeds
      // can NEVER share shifted SplitMix64 piece streams!
      s->rngs.emplace_back(das::detail::splitmix64Mix(seeds[ui]));
      s->curPiece[ui] = static_cast<uint8_t>(s->rngs.back().sampleOpeningPiece(das::RngMode::Nes));
      if (forceStep1 == 0 &&
          distill::isNeutralBoard(&s->boards[ui * das::BOARD_ROWS], s->hNeut)) {
        s->alive[ui] = 0U;
        s->reachedNeut[ui] = 1U;
      }
    }
    return 0;
  } catch (...) {
    return -1;
  }
}

int distill_session_expand(void *ptr, int *outNumActive) {
  if (ptr == nullptr || outNumActive == nullptr) return -1;
  try {
    auto *s = static_cast<RolloutSession *>(ptr);
    s->activeSlots.clear();
    s->candOffsets.clear();
    s->candRows.clear();
    s->candLc.clear();
    s->candCurPiece.clear();
    s->candInTb.clear();
    s->candTbVal.clear();
    s->candAliveMask.clear();

    // Collect currently alive slot indices first
    std::vector<int> liveIdx;
    liveIdx.reserve(static_cast<size_t>(s->numSlots));
    for (int i = 0; i < s->numSlots; ++i) {
      if (s->alive[static_cast<size_t>(i)] != 0U) {
        liveIdx.push_back(i);
      }
    }
    const int nLive = static_cast<int>(liveIdx.size());
    const int nThreads = (nLive >= 256) ? std::min(kExpandThreads, nLive / 64) : 1;

    std::vector<LocalExpandBuf> bufs(static_cast<size_t>(nThreads));
    auto worker = [&](int tid) {
      const int start = (nLive * tid) / nThreads;
      const int end = (nLive * (tid + 1)) / nThreads;
      auto &buf = bufs[static_cast<size_t>(tid)];
      uint16_t after[das::BOARD_ROWS];
      for (int idx = start; idx < end; ++idx) {
        const int slot = liveIdx[static_cast<size_t>(idx)];
        const size_t ui = static_cast<size_t>(slot);
        const uint16_t *rows = &s->boards[ui * das::BOARD_ROWS];
        const das::Board20 b = das::Board20::fromRows(rows);
        das::PlacementList pl;
        const int p = static_cast<int>(s->curPiece[ui]);
        das::findPlacements(b, p, s->gravity, pl, s->speed);
        if (pl.count == 0) {
          s->alive[ui] = 0U;
          s->dead[ui] = 1U;
          continue;
        }
        buf.activeSlots.push_back(slot);
        buf.candCounts.push_back(pl.count);
        for (int k = 0; k < pl.count; ++k) {
          const auto &mv = pl.data[k];
          const uint8_t lc = das::applyPlacement20(b, p, mv.rot, mv.x, mv.y, after);
          const uint8_t amask = distill::computePieceAliveMask(after, s->gravity, s->speed);
          uint8_t inTb = 0U;
          float tbVal = 0.0f;
          lookupTbOptional(s->nnbTb, after, p, amask, inTb, tbVal);
          buf.rows.insert(buf.rows.end(), after, after + das::BOARD_ROWS);
          buf.lc.push_back(lc);
          buf.curPiece.push_back(static_cast<uint8_t>(p));
          buf.inTb.push_back(inTb);
          buf.tbVal.push_back(tbVal);
          buf.aliveMask.push_back(amask);
        }
      }
    };

    if (nThreads == 1) {
      worker(0);
    } else {
      std::vector<std::thread> ths;
      ths.reserve(static_cast<size_t>(nThreads));
      for (int t = 0; t < nThreads; ++t) ths.emplace_back(worker, t);
      for (auto &th : ths) th.join();
    }

    size_t totalAct = 0, totalCands = 0;
    for (const auto &b : bufs) {
      totalAct += b.activeSlots.size();
      totalCands += b.lc.size();
    }
    if (totalCands > static_cast<size_t>(std::numeric_limits<int32_t>::max())) return -1;
    s->activeSlots.reserve(totalAct);
    s->candOffsets.reserve(totalAct + 1);
    s->candRows.reserve(totalCands * das::BOARD_ROWS);
    s->candLc.reserve(totalCands);
    s->candCurPiece.reserve(totalCands);
    s->candInTb.reserve(totalCands);
    s->candTbVal.reserve(totalCands);
    s->candAliveMask.reserve(totalCands);
    s->candOffsets.push_back(0);

    int32_t running = 0;
    for (const auto &b : bufs) {
      s->activeSlots.insert(s->activeSlots.end(), b.activeSlots.begin(), b.activeSlots.end());
      for (int32_t c : b.candCounts) {
        running += c;
        s->candOffsets.push_back(running);
      }
      s->candRows.insert(s->candRows.end(), b.rows.begin(), b.rows.end());
      s->candLc.insert(s->candLc.end(), b.lc.begin(), b.lc.end());
      s->candCurPiece.insert(s->candCurPiece.end(), b.curPiece.begin(), b.curPiece.end());
      s->candInTb.insert(s->candInTb.end(), b.inTb.begin(), b.inTb.end());
      s->candTbVal.insert(s->candTbVal.end(), b.tbVal.begin(), b.tbVal.end());
      s->candAliveMask.insert(s->candAliveMask.end(), b.aliveMask.begin(), b.aliveMask.end());
    }

    *outNumActive = static_cast<int>(s->activeSlots.size());
    return static_cast<int>(s->candLc.size());
  } catch (...) {
    return -1;
  }
}

void distill_session_get_cands(void *ptr, int32_t *outOffsets, uint16_t *outRows, uint8_t *outLc,
                               uint8_t *outCurPiece, uint8_t *outInTb, float *outTbVal,
                               uint8_t *outAliveMask) {
  if (ptr == nullptr) return;
  auto *s = static_cast<RolloutSession *>(ptr);
  if (!s->candOffsets.empty() && outOffsets != nullptr) {
    std::memcpy(outOffsets, s->candOffsets.data(), s->candOffsets.size() * sizeof(int32_t));
  }
  if (!s->candLc.empty()) {
    if (outRows) std::memcpy(outRows, s->candRows.data(), s->candRows.size() * sizeof(uint16_t));
    if (outLc) std::memcpy(outLc, s->candLc.data(), s->candLc.size() * sizeof(uint8_t));
    if (outCurPiece)
      std::memcpy(outCurPiece, s->candCurPiece.data(), s->candCurPiece.size() * sizeof(uint8_t));
    if (outInTb) std::memcpy(outInTb, s->candInTb.data(), s->candInTb.size() * sizeof(uint8_t));
    if (outTbVal) std::memcpy(outTbVal, s->candTbVal.data(), s->candTbVal.size() * sizeof(float));
    if (outAliveMask)
      std::memcpy(outAliveMask, s->candAliveMask.data(), s->candAliveMask.size() * sizeof(uint8_t));
  }
}

void distill_session_get_active_slots(void *ptr, int32_t *outSlots) {
  if (ptr == nullptr || outSlots == nullptr) return;
  auto *s = static_cast<RolloutSession *>(ptr);
  if (!s->activeSlots.empty()) {
    std::memcpy(outSlots, s->activeSlots.data(), s->activeSlots.size() * sizeof(int32_t));
  }
}

static inline void applyChosenStep(RolloutSession *s, size_t a, int32_t localIdx) noexcept {
  const int32_t s0 = s->candOffsets[a];
  const int32_t s1 = s->candOffsets[a + 1];
  if (localIdx < 0 || s0 + localIdx >= s1) {
    localIdx = 0;
  }
  const int slot = s->activeSlots[a];
  const size_t ui = static_cast<size_t>(slot);
  const int globalIdx = s0 + localIdx;
  const uint16_t *chosenRows = &s->candRows[static_cast<size_t>(globalIdx) * das::BOARD_ROWS];
  const uint8_t lc = s->candLc[static_cast<size_t>(globalIdx)];
  const uint8_t amask = s->candAliveMask[static_cast<size_t>(globalIdx)];
  std::memcpy(&s->boards[ui * das::BOARD_ROWS], chosenRows, das::BOARD_ROWS * sizeof(uint16_t));
  s->linesTot[ui] += static_cast<int32_t>(lc);
  s->rewTot[ui] += distill::nesClearRewardTeq(static_cast<int>(lc));
  s->steps[ui] += 1;
  const int prevP = static_cast<int>(s->curPiece[ui]);
  s->prevPiece[ui] = static_cast<uint8_t>(prevP);
  const int nextP = s->rngs[ui].sampleNextPiece(das::RngMode::Nes, prevP);
  s->curPiece[ui] = static_cast<uint8_t>(nextP);
  if (distill::isNeutralBoard(chosenRows, s->hNeut)) {
    s->alive[ui] = 0U;
    s->reachedNeut[ui] = 1U;
  } else if (s->steps[ui] >= s->maxSteps) {
    // Check final-step spawn collision so a step-maxSteps top-out is never credited S=1.0!
    s->alive[ui] = 0U;
    if (((amask >> nextP) & 1U) == 0U) {
      s->dead[ui] = 1U;
    }
  }
}

int distill_session_step(void *ptr, const int32_t *chosenLocalIdx) {
  if (ptr == nullptr) return -1;
  auto *s = static_cast<RolloutSession *>(ptr);
  const size_t nAct = s->activeSlots.size();
  if (nAct > 0 && chosenLocalIdx == nullptr) return -1;
  for (size_t a = 0; a < nAct; ++a) {
    applyChosenStep(s, a, chosenLocalIdx[a]);
  }
  return 0;
}

// Fast C++ argmax step directly over Q-values (eliminates Python loop over active slots).
int distill_session_step_argmax(void *ptr, const float *candQ) {
  if (ptr == nullptr) return -1;
  auto *s = static_cast<RolloutSession *>(ptr);
  const size_t nAct = s->activeSlots.size();
  if (nAct > 0 && candQ == nullptr) return -1;
  for (size_t a = 0; a < nAct; ++a) {
    const int32_t s0 = s->candOffsets[a];
    const int32_t s1 = s->candOffsets[a + 1];
    int32_t bestLocal = 0;
    float bestQ = candQ[s0];
    for (int32_t k = s0 + 1; k < s1; ++k) {
      if (candQ[k] > bestQ) {
        bestQ = candQ[k];
        bestLocal = k - s0;
      }
    }
    applyChosenStep(s, a, bestLocal);
  }
  return 0;
}

void distill_session_get_results(void *ptr, uint16_t *outFinalRows, uint8_t *outPrevPiece,
                                 uint8_t *outDead, uint8_t *outReachedNeut, int32_t *outSteps,
                                 int32_t *outLines, float *outRew) {
  if (ptr == nullptr) return;
  auto *s = static_cast<RolloutSession *>(ptr);
  const size_t n = static_cast<size_t>(s->numSlots);
  if (n == 0) return;
  if (outFinalRows)
    std::memcpy(outFinalRows, s->boards.data(), n * das::BOARD_ROWS * sizeof(uint16_t));
  if (outPrevPiece) std::memcpy(outPrevPiece, s->prevPiece.data(), n * sizeof(uint8_t));
  if (outDead) std::memcpy(outDead, s->dead.data(), n * sizeof(uint8_t));
  if (outReachedNeut) std::memcpy(outReachedNeut, s->reachedNeut.data(), n * sizeof(uint8_t));
  if (outSteps) std::memcpy(outSteps, s->steps.data(), n * sizeof(int32_t));
  if (outLines) std::memcpy(outLines, s->linesTot.data(), n * sizeof(int32_t));
  if (outRew) std::memcpy(outRew, s->rewTot.data(), n * sizeof(float));
}

// Multi-threaded batch 1-ply expansion of arbitrary (board[i], piece[i]) pairs.
int distill_expand_batch_pairs(void *ptr, int numPairs, const uint16_t *boards,
                               const uint8_t *pieces) {
  if (ptr == nullptr || numPairs < 0) return -1;
  if (numPairs > 0 && (boards == nullptr || pieces == nullptr)) return -1;
  try {
    auto *s = static_cast<RolloutSession *>(ptr);
    s->batchOffsets.clear();
    s->batchRows.clear();
    s->batchLc.clear();
    s->batchInTb.clear();
    s->batchTbVal.clear();
    s->batchAliveMask.clear();

    const int nThreads = (numPairs >= 256) ? std::min(kExpandThreads, numPairs / 64) : 1;
    std::vector<LocalExpandBuf> bufs(static_cast<size_t>(nThreads));

    auto worker = [&](int tid) {
      const int start = (numPairs * tid) / nThreads;
      const int end = (numPairs * (tid + 1)) / nThreads;
      auto &buf = bufs[static_cast<size_t>(tid)];
      buf.candCounts.reserve(static_cast<size_t>(end - start));
      uint16_t after[das::BOARD_ROWS];
      for (int i = start; i < end; ++i) {
        const int p = static_cast<int>(pieces[i]);
        if (p < 0 || p >= das::NUM_PIECES) {
          buf.candCounts.push_back(0);
          continue;
        }
        const uint16_t *rows = &boards[static_cast<size_t>(i) * das::BOARD_ROWS];
        const das::Board20 b = das::Board20::fromRows(rows);
        das::PlacementList pl;
        das::findPlacements(b, p, s->gravity, pl, s->speed);
        buf.candCounts.push_back(pl.count);
        for (int k = 0; k < pl.count; ++k) {
          const auto &mv = pl.data[k];
          const uint8_t lc = das::applyPlacement20(b, p, mv.rot, mv.x, mv.y, after);
          const uint8_t amask = distill::computePieceAliveMask(after, s->gravity, s->speed);
          uint8_t inTb = 0U;
          float tbVal = 0.0f;
          lookupTbOptional(s->nnbTb, after, p, amask, inTb, tbVal);
          buf.rows.insert(buf.rows.end(), after, after + das::BOARD_ROWS);
          buf.lc.push_back(lc);
          buf.inTb.push_back(inTb);
          buf.tbVal.push_back(tbVal);
          buf.aliveMask.push_back(amask);
        }
      }
    };

    if (nThreads == 1) {
      worker(0);
    } else {
      std::vector<std::thread> ths;
      ths.reserve(static_cast<size_t>(nThreads));
      for (int t = 0; t < nThreads; ++t) ths.emplace_back(worker, t);
      for (auto &th : ths) th.join();
    }

    size_t totalCands = 0;
    for (const auto &b : bufs) totalCands += b.lc.size();
    if (totalCands > static_cast<size_t>(std::numeric_limits<int32_t>::max())) return -1;
    s->batchOffsets.reserve(static_cast<size_t>(numPairs) + 1);
    s->batchRows.reserve(totalCands * das::BOARD_ROWS);
    s->batchLc.reserve(totalCands);
    s->batchInTb.reserve(totalCands);
    s->batchTbVal.reserve(totalCands);
    s->batchAliveMask.reserve(totalCands);
    s->batchOffsets.push_back(0);

    int32_t running = 0;
    for (const auto &b : bufs) {
      for (int32_t c : b.candCounts) {
        running += c;
        s->batchOffsets.push_back(running);
      }
      s->batchRows.insert(s->batchRows.end(), b.rows.begin(), b.rows.end());
      s->batchLc.insert(s->batchLc.end(), b.lc.begin(), b.lc.end());
      s->batchInTb.insert(s->batchInTb.end(), b.inTb.begin(), b.inTb.end());
      s->batchTbVal.insert(s->batchTbVal.end(), b.tbVal.begin(), b.tbVal.end());
      s->batchAliveMask.insert(s->batchAliveMask.end(), b.aliveMask.begin(), b.aliveMask.end());
    }
    return static_cast<int>(s->batchLc.size());
  } catch (...) {
    return -1;
  }
}

void distill_get_batch_pairs(void *ptr, int32_t *outOffsets, uint16_t *outRows, uint8_t *outLc,
                             uint8_t *outInTb, float *outTbVal, uint8_t *outAliveMask) {
  if (ptr == nullptr) return;
  auto *s = static_cast<RolloutSession *>(ptr);
  if (!s->batchOffsets.empty() && outOffsets != nullptr) {
    std::memcpy(outOffsets, s->batchOffsets.data(), s->batchOffsets.size() * sizeof(int32_t));
  }
  if (!s->batchLc.empty()) {
    if (outRows) std::memcpy(outRows, s->batchRows.data(), s->batchRows.size() * sizeof(uint16_t));
    if (outLc) std::memcpy(outLc, s->batchLc.data(), s->batchLc.size() * sizeof(uint8_t));
    if (outInTb) std::memcpy(outInTb, s->batchInTb.data(), s->batchInTb.size() * sizeof(uint8_t));
    if (outTbVal) std::memcpy(outTbVal, s->batchTbVal.data(), s->batchTbVal.size() * sizeof(float));
    if (outAliveMask)
      std::memcpy(outAliveMask, s->batchAliveMask.data(), s->batchAliveMask.size() * sizeof(uint8_t));
  }
}

void distill_compute_metrics(int numBoards, const uint16_t *rows, int32_t *outMaxLeft9,
                             int32_t *outMaxAll, int32_t *outCol9H, int32_t *outNumHoles,
                             int32_t *outMaxAdjDiff) {
  if (numBoards <= 0 || rows == nullptr) return;
  for (int i = 0; i < numBoards; ++i) {
    const auto m = distill::computeBoardMetrics(&rows[static_cast<size_t>(i) * das::BOARD_ROWS]);
    if (outMaxLeft9) outMaxLeft9[i] = m.maxLeft9;
    if (outMaxAll) outMaxAll[i] = m.maxAll;
    if (outCol9H) outCol9H[i] = m.col9H;
    if (outNumHoles) outNumHoles[i] = m.numHoles;
    if (outMaxAdjDiff) outMaxAdjDiff[i] = m.maxAdjDiff;
  }
}

void distill_compute_alive_masks(int numBoards, const uint16_t *rows, int gravity, int is30hz,
                                 uint8_t *outMasks) {
  if (numBoards <= 0 || rows == nullptr || outMasks == nullptr || gravity < 1 || gravity > 3) return;
  const das::InputSpeed speed = (is30hz != 0) ? das::InputSpeed::Hz30 : das::InputSpeed::Hz10;
  for (int i = 0; i < numBoards; ++i) {
    outMasks[i] =
        distill::computePieceAliveMask(&rows[static_cast<size_t>(i) * das::BOARD_ROWS], gravity, speed);
  }
}

int distill_build_ood_probes(uint16_t *outRows, int maxProbes) {
  if (outRows == nullptr || maxProbes <= 0) return -1;
  try {
    const auto probes = distill::buildOodProbes();
    const int n = std::min(maxProbes, static_cast<int>(probes.size()));
    for (int i = 0; i < n; ++i) {
      std::memcpy(&outRows[static_cast<size_t>(i) * das::BOARD_ROWS],
                  probes[static_cast<size_t>(i)].rows, das::BOARD_ROWS * sizeof(uint16_t));
    }
    return n;
  } catch (...) {
    return -1;
  }
}

// ---------- ExclusionSet & Synthetic Board Generator C API ----------

void *distill_excl_create_default_at(const char *repoRoot) {
  try {
    auto *ex = new distill::ExclusionSet();
    std::string err;
    const std::string root = (repoRoot != nullptr && repoRoot[0] != '\0') ? repoRoot : ".";
    if (!ex->loadRepoDefaultExclusions(root, &err)) {
      std::fprintf(stderr, "distill_excl_create_default_at failed: %s\n", err.c_str());
      delete ex;
      return nullptr;
    }
    return static_cast<void *>(ex);
  } catch (...) {
    return nullptr;
  }
}

void distill_excl_destroy(void *ptr) {
  delete static_cast<distill::ExclusionSet *>(ptr);
}

int distill_excl_size(void *ptr) {
  if (ptr == nullptr) return -1;
  return static_cast<int>(static_cast<distill::ExclusionSet *>(ptr)->size());
}

int distill_excl_load_dir_val_files(void *ptr, const char *dir, int requireAllSix) {
  if (ptr == nullptr || dir == nullptr) return -1;
  try {
    auto *ex = static_cast<distill::ExclusionSet *>(ptr);
    std::string err;
    int filesLoaded = 0;
    if (!ex->addAllValFilesInDir(dir, &err, requireAllSix != 0, &filesLoaded)) {
      std::fprintf(stderr, "distill_excl_load_dir_val_files failed: %s\n", err.c_str());
      return -1;
    }
    return static_cast<int>(ex->size());
  } catch (...) {
    return -1;
  }
}

void distill_excl_insert_batch(void *ptr, int numBoards, const uint16_t *rows) {
  if (ptr == nullptr || numBoards <= 0 || rows == nullptr) return;
  try {
    auto *ex = static_cast<distill::ExclusionSet *>(ptr);
    for (int i = 0; i < numBoards; ++i) {
      ex->insert(&rows[static_cast<size_t>(i) * das::BOARD_ROWS]);
    }
  } catch (...) {
  }
}

void distill_excl_contains_batch(void *ptr, int numBoards, const uint16_t *rows, uint8_t *outHits) {
  if (ptr == nullptr || numBoards <= 0 || rows == nullptr || outHits == nullptr) return;
  const auto *ex = static_cast<const distill::ExclusionSet *>(ptr);
  for (int i = 0; i < numBoards; ++i) {
    outHits[i] = ex->contains(&rows[static_cast<size_t>(i) * das::BOARD_ROWS]) ? 1U : 0U;
  }
}

int distill_sample_synth_tall(int count, int max5TapHeight, uint64_t seed, void *exclPtr,
                              uint16_t *outRows) {
  if (count <= 0 || outRows == nullptr) return 0;
  try {
    const auto *excl = static_cast<const distill::ExclusionSet *>(exclPtr);
    distill::RowsOnlySet seen;
    das::Rng rng(seed);
    int produced = 0;
    const int64_t maxGuard = static_cast<int64_t>(count) * 8LL;
    for (int64_t guard = 0; produced < count && guard < maxGuard; ++guard) {
      uint16_t buf[das::BOARD_ROWS];
      if (!distill::sampleSyntheticTallBoard(rng, max5TapHeight, excl, buf)) continue;
      const auto key = distill::RowsOnlyKey::fromRows(buf);
      if (!seen.insert(key).second) continue;
      std::memcpy(&outRows[static_cast<size_t>(produced) * das::BOARD_ROWS], buf, sizeof(buf));
      produced++;
    }
    return produced;
  } catch (...) {
    return -1;
  }
}

} // extern "C"
