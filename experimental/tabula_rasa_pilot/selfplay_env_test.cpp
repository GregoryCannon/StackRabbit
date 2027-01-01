// Unit tests for experimental/tabula_rasa_pilot/selfplay_env.cpp (run via python3 run_cpp.py).
// NOTE: Because this test #includes "selfplay_env.cpp" and run_cpp.py only checks this file's
// mtime, delete build/py_dylibs/libexperimental_tabula_rasa_pilot_selfplay_env_test.dylib
// after editing selfplay_env.cpp to force a rebuild.

#include "selfplay_env.cpp"

#include <cmath>
#include <cstdio>
#include <limits>

namespace {

int gFailures = 0;

#define CHECK(cond)                                                                                \
  do {                                                                                             \
    if (!(cond)) {                                                                                 \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                         \
      ++gFailures;                                                                                 \
    }                                                                                              \
  } while (0)

void testSeededZeroHoleInvariantsAndSymmetry() {
  das::Rng rng(1234567ULL);
  int nonEmpty = 0;
  int minColHits[das::BOARD_WIDTH] = {};
  constexpr int SAMPLES = 20000;
  for (int i = 0; i < SAMPLES; ++i) {
    const das::Board20 b = tr_pilot::sampleSeededZeroHoleBoard(rng, 7);
    CHECK(b.numHoles == 0U);
    int minH = 99;
    int maxH = 0;
    int totalCells = 0;
    for (int c = 0; c < das::BOARD_WIDTH; ++c) {
      const int hc = static_cast<int>(b.surface[c]);
      minH = std::min(minH, hc);
      maxH = std::max(maxH, hc);
      totalCells += hc;
    }
    CHECK(minH == 0);
    CHECK(maxH <= 7);
    CHECK((totalCells % 2) == 0);
    if (totalCells > 0) {
      ++nonEmpty;
    }
    int bitCount = 0;
    for (int r = 0; r < das::BOARD_ROWS; ++r) {
      const uint16_t row = b.rows()[r];
      CHECK(row != das::FULL_ROW_MASK);
      bitCount += __builtin_popcount(row);
    }
    CHECK(bitCount == totalCells);
    for (int p = 0; p < das::NUM_PIECES; ++p) {
      CHECK(das::hasAnyLegalMove10Hz(b, p, das::GRAVITY_L18));
      CHECK(das::hasAnyLegalMove10Hz(b, p, das::GRAVITY_L19));
    }
    const int wcol = tr_pilot::findUniqueDeepWellCol(b, 1);
    if (wcol >= 0) {
      minColHits[wcol] += 1;
    }
  }
  CHECK(nonEmpty > SAMPLES - 100);
  int leftHalf = 0;
  int rightHalf = 0;
  for (int c = 0; c < das::BOARD_WIDTH; ++c) {
    CHECK(minColHits[c] > 200);
    if (c < 5) {
      leftHalf += minColHits[c];
    } else {
      rightHalf += minColHits[c];
    }
  }
  // Exact mirror symmetry: left vs right half and col 0 vs col 9 must agree within 5%
  const double halfDiff =
      std::abs(static_cast<double>(leftHalf - rightHalf)) / static_cast<double>(leftHalf + rightHalf);
  const double edgeDiff = std::abs(static_cast<double>(minColHits[0] - minColHits[9]))
                          / static_cast<double>(minColHits[0] + minColHits[9]);
  CHECK(halfDiff < 0.03);
  CHECK(edgeDiff < 0.05);
}

void testAnyPieceHasLegalMoveFastPathParity() {
  das::Rng rng(777ULL);
  for (int t = 0; t < 2000; ++t) {
    uint16_t rows[das::BOARD_ROWS] = {};
    // Build random top rows to exercise both fast-path (row 0 cols 3..6 empty) and slow-path.
    for (int r = 0; r < 4; ++r) {
      rows[r] = static_cast<uint16_t>(rng.nextU64() & das::FULL_ROW_MASK);
    }
    const das::Board20 b = das::Board20::fromRows(rows);
    for (int grav : {das::GRAVITY_L18, das::GRAVITY_L19, das::GRAVITY_L29}) {
      for (das::InputSpeed spd : {das::InputSpeed::Hz10, das::InputSpeed::Hz12, das::InputSpeed::Hz30}) {
        bool exact = false;
        for (int p = 0; p < das::NUM_PIECES; ++p) {
          if (das::hasAnyLegalMove(b, p, grav, spd)) {
            exact = true;
            break;
          }
        }
        CHECK(tr_pilot::anyPieceHasLegalMove(rows, grav, spd) == exact);
      }
    }
  }
}

void testFindUniqueDeepWellCol() {
  // Tied minimum columns must return -1.
  uint16_t rows[das::BOARD_ROWS] = {};
  for (int r = 16; r < 20; ++r) {
    rows[r] = static_cast<uint16_t>(das::FULL_ROW_MASK & ~(1U << 0) & ~(1U << 9));
  }
  const das::Board20 tied = das::Board20::fromRows(rows);
  CHECK(tr_pilot::findUniqueDeepWellCol(tied, 1) == -1);

  // Unique right well (col 9) of depth 4.
  for (int r = 16; r < 20; ++r) {
    rows[r] = static_cast<uint16_t>(das::FULL_ROW_MASK & ~(1U << 0));
  }
  const das::Board20 rightWell = das::Board20::fromRows(rows);
  CHECK(tr_pilot::findUniqueDeepWellCol(rightWell, 4) == 9);
  CHECK(tr_pilot::findUniqueDeepWellCol(rightWell, 5) == -1);
}

void testLineCapAndPieceCapAndBoltzmann() {
  // Piece cap termination (max_pieces = 3): toppedOut == 0 && hitLineCap == 0 && pieces == 3.
  constexpr int N = 8;
  constexpr int MAX_CANDS = N * das::MAX_PLACEMENTS;
  void *env = tr_env_create(N, 130, 3, 0.0F, 111ULL);
  CHECK(env != nullptr);

  std::vector<int32_t> offsets(N + 1);
  std::vector<uint16_t> rows(static_cast<size_t>(MAX_CANDS) * das::BOARD_ROWS);
  std::vector<uint8_t> piece(MAX_CANDS);
  std::vector<int32_t> lines(MAX_CANDS);
  std::vector<int32_t> level(MAX_CANDS);
  std::vector<float> reward(MAX_CANDS);
  std::vector<uint8_t> terminal(MAX_CANDS);
  std::vector<uint8_t> hitCap(MAX_CANDS);
  std::vector<float> qVals(MAX_CANDS, 0.0F);
  std::vector<float> tempMults(N, 0.2F);
  tempMults[0] = 0.0F; // greedy slot
  std::vector<int32_t> chosen(N, 0);
  std::vector<float> regret(N, 0.0F);
  std::vector<tr_pilot::EpisodeSummary> summaries(N);

  int doneTotal = 0;
  for (int step = 0; step < 3; ++step) {
    const int total =
        tr_env_expand(env, MAX_CANDS, offsets.data(), rows.data(), piece.data(), lines.data(),
                      level.data(), reward.data(), terminal.data(), hitCap.data());
    CHECK(total > 0);
    // Put a NaN in candidate 0 of slot 0 and huge value in candidate 1 to verify NaN sanitization.
    qVals[offsets[0]] = std::numeric_limits<float>::quiet_NaN();
    if (offsets[1] - offsets[0] > 1) {
      qVals[offsets[0] + 1] = 10.0F;
    }
    const int selRc =
        tr_env_select_boltzmann(env, N, total, offsets.data(), qVals.data(), tempMults.data(),
                                0.03F, 0.40F, 5, chosen.data(), regret.data());
    CHECK(selRc == 0);
    // Truncated num_cands must be rejected
    CHECK(tr_env_select_boltzmann(env, N, total - 1, offsets.data(), qVals.data(), tempMults.data(),
                                  0.03F, 0.40F, 5, chosen.data(), regret.data())
          == -1);
    if (offsets[1] - offsets[0] > 1) {
      CHECK(chosen[0] == 1);
      CHECK(regret[0] == 0.0F);
    }
    const int nDone = tr_env_step(env, N, chosen.data(), 0, summaries.data());
    if (step < 2) {
      CHECK(nDone == 0);
    } else {
      CHECK(nDone == N);
      for (int i = 0; i < nDone; ++i) {
        CHECK(summaries[static_cast<size_t>(i)].pieces == 3);
        CHECK(summaries[static_cast<size_t>(i)].toppedOut == 0U);
        CHECK(summaries[static_cast<size_t>(i)].hitLineCap == 0U);
      }
      doneTotal += nDone;
    }
  }
  CHECK(doneTotal == N);
  tr_env_destroy(env);

  // Line-cap termination test: max_lines = 1, pick any clearing move or highest bottom-row fill.
  void *envCap = tr_env_create(8, 1, 200, 0.0F, 222ULL);
  CHECK(envCap != nullptr);
  int capCleared = 0;
  for (int step = 0; step < 100 && capCleared < 8; ++step) {
    const int total =
        tr_env_expand(envCap, MAX_CANDS, offsets.data(), rows.data(), piece.data(), lines.data(),
                      level.data(), reward.data(), terminal.data(), hitCap.data());
    if (total == 0) {
      break;
    }
    for (int g = 0; g < 8; ++g) {
      const int s = offsets[g];
      const int e = offsets[g + 1];
      int best = 0;
      int bestScore = -1;
      for (int i = s; i < e; ++i) {
        if (hitCap[i] != 0U) {
          CHECK(terminal[i] == 1U);
          best = i - s;
          break;
        }
        const int botFill = __builtin_popcount(rows[static_cast<size_t>(i) * das::BOARD_ROWS + 19]);
        if (botFill > bestScore) {
          bestScore = botFill;
          best = i - s;
        }
      }
      chosen[g] = best;
    }
    const int nDone = tr_env_step(envCap, 8, chosen.data(), 0, summaries.data());
    for (int i = 0; i < nDone; ++i) {
      if (summaries[static_cast<size_t>(i)].hitLineCap != 0U) {
        CHECK(summaries[static_cast<size_t>(i)].lines >= 1);
        CHECK(summaries[static_cast<size_t>(i)].score >= 760);
        ++capCleared;
      }
    }
  }
  CHECK(capCleared >= 4);
  tr_env_destroy(envCap);
}

void testAbiBoundaryGuards() {
  // Invalid create arguments
  CHECK(tr_env_create(0, 130, 100, 0.0F, 1ULL) == nullptr);
  CHECK(tr_env_create(4, 0, 100, 0.0F, 1ULL) == nullptr);
  CHECK(tr_env_create(4, 130, 100, -0.1F, 1ULL) == nullptr);
  CHECK(tr_env_create(4, 130, 100, 1.1F, 1ULL) == nullptr);
  CHECK(tr_env_create(4, 130, 100, std::numeric_limits<float>::quiet_NaN(), 1ULL) == nullptr);

  // Invalid create_ex & set_scaffold arguments
  CHECK(tr_env_create_ex(4, 30, 0, 19, 1, 0.0F, 5, 0, 0.35F, 1ULL) == nullptr);
  CHECK(tr_env_create_ex(4, 30, 100, 10, 1, 0.0F, 5, 0, 0.35F, 1ULL) == nullptr);
  CHECK(tr_env_create_ex(4, 30, 100, 19, 1, 0.0F, 1, 0, 0.35F, 1ULL) == nullptr);
  CHECK(tr_env_create_ex(4, 30, 100, 19, 1, 0.0F, 8, 0, 0.35F, 1ULL) == nullptr);
  CHECK(tr_env_create_ex(4, 30, 100, 19, 1, 0.0F, 5, -2, 0.35F, 1ULL) == nullptr);
  CHECK(tr_env_create_ex(4, 30, 100, 19, 1, 0.0F, 5, 10, 0.35F, 1ULL) == nullptr);
  CHECK(tr_env_create_ex(4, 30, 100, 19, 1, 0.0F, 5, 0, -0.1F, 1ULL) == nullptr);
  CHECK(tr_env_create_ex(4, 30, 100, 19, 1, 0.0F, 5, 0, 1.5F, 1ULL) == nullptr);
  CHECK(tr_env_create_ex(4, 30, 100, 19, 1, 0.0F, 5, 0, std::numeric_limits<float>::quiet_NaN(), 1ULL)
        == nullptr);

  void *env = tr_env_create(2, 130, 100, 0.0F, 99ULL);
  CHECK(env != nullptr);
  CHECK(tr_env_set_seed_frac(env, -0.1F) == -1);
  CHECK(tr_env_set_seed_frac(env, std::numeric_limits<float>::quiet_NaN()) == -1);
  CHECK(tr_env_set_seed_frac(env, 0.2F) == 0);
  CHECK(tr_env_set_scaffold(nullptr, 0.0F, -1, 1.0F) == -1);
  CHECK(tr_env_set_scaffold(env, -0.1F, -1, 1.0F) == -1);
  CHECK(tr_env_set_scaffold(env, 0.5F, 10, 0.35F) == -1);
  CHECK(tr_env_set_scaffold(env, 0.5F, 0, std::numeric_limits<float>::infinity()) == -1);
  CHECK(tr_env_set_scaffold(env, 0.5F, 0, 0.35F) == 0);
  CHECK(tr_env_set_scaffold(env, 0.0F, -1, 1.0F) == 0);

  // Null pointer checks & overflow checks
  int32_t offsets[3] = {};
  uint16_t rows[2 * das::MAX_PLACEMENTS * das::BOARD_ROWS] = {};
  uint8_t piece[2 * das::MAX_PLACEMENTS] = {};
  int32_t lines[2 * das::MAX_PLACEMENTS] = {};
  int32_t level[2 * das::MAX_PLACEMENTS] = {};
  float reward[2 * das::MAX_PLACEMENTS] = {};
  uint8_t terminal[2 * das::MAX_PLACEMENTS] = {};
  uint8_t hitCap[2 * das::MAX_PLACEMENTS] = {};
  CHECK(tr_env_expand(env, 100, offsets, nullptr, piece, lines, level, reward, terminal, hitCap) == -1);
  CHECK(tr_env_expand(env, 1, offsets, rows, piece, lines, level, reward, terminal, hitCap) == -1);

  const int total =
      tr_env_expand(env, 2 * das::MAX_PLACEMENTS, offsets, rows, piece, lines, level, reward,
                    terminal, hitCap);
  CHECK(total > 0);

  tr_pilot::EpisodeSummary summaries[2];
  // Wrong num_games rejected
  int32_t chosen[2] = {0, 0};
  CHECK(tr_env_step(env, 1, chosen, 1, summaries) == -1);
  // Invalid index in slot 1 must reject BEFORE mutating slot 0
  int32_t badChosen[2] = {0, 9999};
  CHECK(tr_env_step(env, 2, badChosen, 1, summaries) == -1);
  // Valid step succeeds
  CHECK(tr_env_step(env, 2, chosen, 1, summaries) >= 0);
  // Calling step twice without expand must fail (gs.cands cleared)
  CHECK(tr_env_step(env, 2, chosen, 1, summaries) == -1);

  tr_env_destroy(env);
}

void testVanillaAndSeededRollout() {
  constexpr int N = 16;
  constexpr int MAX_CANDS = N * das::MAX_PLACEMENTS;
  void *env = tr_env_create(N, 130, 500, 0.25F, 42ULL);
  CHECK(env != nullptr);

  std::vector<int32_t> offsets(N + 1);
  std::vector<uint16_t> rows(static_cast<size_t>(MAX_CANDS) * das::BOARD_ROWS);
  std::vector<uint8_t> piece(MAX_CANDS);
  std::vector<int32_t> lines(MAX_CANDS);
  std::vector<int32_t> level(MAX_CANDS);
  std::vector<float> reward(MAX_CANDS);
  std::vector<uint8_t> terminal(MAX_CANDS);
  std::vector<uint8_t> hitCap(MAX_CANDS);
  std::vector<int32_t> chosen(N, 0);
  std::vector<tr_pilot::EpisodeSummary> summaries(N);

  das::Rng pickRng(999ULL);
  int completed = 0;
  int seededCompleted = 0;
  int vanillaCompleted = 0;

  for (int step = 0; step < 300; ++step) {
    const int total =
        tr_env_expand(env, MAX_CANDS, offsets.data(), rows.data(), piece.data(), lines.data(),
                      level.data(), reward.data(), terminal.data(), hitCap.data());
    CHECK(total > 0);
    for (int g = 0; g < N; ++g) {
      const int cnt = offsets[g + 1] - offsets[g];
      CHECK(cnt > 0);
      chosen[g] = pickRng.nextInt(cnt);
    }
    const int nDone = tr_env_step(env, N, chosen.data(), 1, summaries.data());
    CHECK(nDone >= 0 && nDone <= N);
    for (int i = 0; i < nDone; ++i) {
      const auto &s = summaries[static_cast<size_t>(i)];
      CHECK(s.pieces >= 1);
      CHECK(s.lines >= s.startLines);
      CHECK(s.toppedOut == 1U || s.hitLineCap == 1U || s.pieces == 500);
      if (s.wasSeeded) {
        CHECK(s.startLines <= 115);
        ++seededCompleted;
      } else {
        CHECK(s.startLines == 0);
        ++vanillaCompleted;
      }
      ++completed;
    }
  }
  CHECK(completed > 50);
  CHECK(seededCompleted > 5);
  CHECK(vanillaCompleted > 20);

  // Eval mode (auto_reset=0, force_vanilla=1): all games finish and stay done.
  CHECK(tr_env_reset_all(env, 777ULL, 1) == 0);
  int evalDone = 0;
  for (int step = 0; step < 500; ++step) {
    const int total =
        tr_env_expand(env, MAX_CANDS, offsets.data(), rows.data(), piece.data(), lines.data(),
                      level.data(), reward.data(), terminal.data(), hitCap.data());
    if (total == 0) {
      break;
    }
    for (int g = 0; g < N; ++g) {
      const int cnt = offsets[g + 1] - offsets[g];
      chosen[g] = (cnt > 0) ? pickRng.nextInt(cnt) : 0;
    }
    const int nDone = tr_env_step(env, N, chosen.data(), 0, summaries.data());
    CHECK(nDone >= 0);
    for (int i = 0; i < nDone; ++i) {
      CHECK(summaries[static_cast<size_t>(i)].wasSeeded == 0U);
      CHECK(summaries[static_cast<size_t>(i)].startLines == 0);
    }
    evalDone += nDone;
  }
  CHECK(evalDone == N);

  tr_env_destroy(env);
}

void testLevel18And19Scoring() {
  CHECK(tr_pilot::levelForLines(18, false, 0, 0) == 18);
  CHECK(tr_pilot::levelForLines(18, false, 0, 129) == 18);
  CHECK(tr_pilot::levelForLines(18, false, 0, 130) == 19);
  CHECK(tr_pilot::levelForLines(18, false, 0, 140) == 20);
  CHECK(tr_pilot::levelForLines(19, true, 0, 0) == 19);
  CHECK(tr_pilot::levelForLines(19, true, 0, 150) == 19);
  CHECK(tr_pilot::levelForLines(19, false, 130, 0) == 19);
  CHECK(tr_pilot::levelForLines(19, false, 130, 10) == 20);
  CHECK(tr_pilot::levelForLines(19, false, 130, 100) == 29);
  CHECK(das::nesRawScore(1, 18) == 760);
  CHECK(das::nesRawScore(2, 18) == 1900);
  CHECK(das::nesRawScore(3, 18) == 5700);
  CHECK(das::nesRawScore(4, 18) == 22800);
  CHECK(das::nesRawScore(1, 19) == 800);
  CHECK(das::nesRawScore(2, 19) == 2000);
  CHECK(das::nesRawScore(3, 19) == 6000);
  CHECK(das::nesRawScore(4, 19) == 24000);
  CHECK(das::getLevelAfterLineClears20(18, 126, 4) == 19);
  CHECK(das::nesRawScore(4, das::getLevelAfterLineClears20(18, 126, 4)) == 24000);
}

void testTargetedWellBoardsAndScaffoldDiscount() {
  das::Rng rng(20261222ULL);
  for (int w : {0, 6, 7, 9}) {
    double sumCells = 0.0;
    for (int i = 0; i < 2000; ++i) {
      const das::Board20 b = tr_pilot::sampleTargetedWellBoard(rng, w, 5);
      CHECK(b.numHoles == 0U);
      CHECK(b.surface[w] == 0);
      int cells = 0;
      for (int c = 0; c < das::BOARD_WIDTH; ++c) {
        if (c != w) {
          CHECK(b.surface[c] >= 1 && b.surface[c] <= 5);
        }
        cells += b.surface[c];
      }
      CHECK((cells % 2) == 0);
      // Every piece must be playable on Level 19 10 Hz, AND vertical I must specifically reach col w!
      for (int p = 0; p < das::NUM_PIECES; ++p) {
        CHECK(das::hasAnyLegalMove10Hz(b, p, das::GRAVITY_L19));
      }
      das::PlacementList iPl;
      das::findPlacements10Hz(b, 0, das::GRAVITY_L19, iPl);
      bool canDropVerticalIInWell = false;
      for (int k = 0; k < iPl.count; ++k) {
        if (iPl.data[k].rot == 1 && (static_cast<int>(iPl.data[k].x) + 2) == w) {
          canDropVerticalIInWell = true;
          break;
        }
      }
      CHECK(canDropVerticalIInWell);
      sumCells += cells;
    }
    // Identical mean cell count across all target columns (within sampling noise)
    const double meanCells = sumCells / 2000.0;
    CHECK(meanCells > 24.0 && meanCells < 34.0);
  }

  // Verify fixed Level 19 + off-target Tetris discount vs Phase-2 pure mode via tr_env_set_scaffold
  void *env = tr_env_create_ex(1, 30, 500, 19, 1, 0.0F, 5, 9, 0.35F, 55ULL);
  CHECK(env != nullptr);
  auto *impl = static_cast<tr_pilot::SelfPlayEnv *>(env);
  // Set up a 4-high board with a unique well in col 6 (off-target when targetWell=9) + I piece
  uint16_t rows[das::BOARD_ROWS] = {};
  for (int r = 16; r < 20; ++r) {
    rows[r] = static_cast<uint16_t>(das::FULL_ROW_MASK & ~(1U << (9 - 6)));
  }
  impl->games[0].board = das::Board20::fromRows(rows);
  impl->games[0].curPiece = 0; // I piece
  impl->games[0].lines = 0;
  impl->games[0].level = 19;

  int32_t offsets[2];
  uint16_t outRows[das::MAX_PLACEMENTS * das::BOARD_ROWS];
  uint8_t outPiece[das::MAX_PLACEMENTS];
  int32_t outLines[das::MAX_PLACEMENTS];
  int32_t outLevel[das::MAX_PLACEMENTS];
  float outReward[das::MAX_PLACEMENTS];
  uint8_t outTerm[das::MAX_PLACEMENTS];
  uint8_t outHitCap[das::MAX_PLACEMENTS];

  int tot = tr_env_expand(env, das::MAX_PLACEMENTS, offsets, outRows, outPiece, outLines, outLevel,
                          outReward, outTerm, outHitCap);
  CHECK(tot > 0);
  int discTetIdx = -1;
  for (int i = 0; i < tot; ++i) {
    if (outLines[i] == 4) {
      CHECK(outLevel[i] == 19);
      CHECK(std::abs(outReward[i] - 24000.0F * 0.35F) < 1.0F);
      discTetIdx = i;
    }
  }
  CHECK(discTetIdx >= 0);

  // Stepping the discounted off-target Tetris must still award authentic 24,000 raw score!
  tr_pilot::EpisodeSummary sum{};
  CHECK(tr_env_step(env, 1, &discTetIdx, 0, &sum) == 0);
  CHECK(impl->games[0].score == 24000);
  CHECK(impl->games[0].tetrisWellCol[6] == 1);

  // Restore board and switch scaffold to targetWell=6 -> exact 24,000 training reward
  impl->games[0].board = das::Board20::fromRows(rows);
  impl->games[0].curPiece = 0;
  impl->games[0].lines = 0;
  impl->games[0].level = 19;
  impl->games[0].score = 0;
  CHECK(tr_env_set_scaffold(env, 0.0F, 6, 0.35F) == 0);
  tot = tr_env_expand(env, das::MAX_PLACEMENTS, offsets, outRows, outPiece, outLines, outLevel,
                      outReward, outTerm, outHitCap);
  bool foundFullTargetTet = false;
  for (int i = 0; i < tot; ++i) {
    if (outLines[i] == 4) {
      CHECK(std::abs(outReward[i] - 24000.0F) < 1.0F);
      foundFullTargetTet = true;
    }
  }
  CHECK(foundFullTargetTet);

  // Turn scaffold 100% off and verify fixed_level_mode holds level 19 across 136+4 transition line
  impl->games[0].lines = 136;
  impl->maxLines = 200;
  CHECK(tr_env_set_scaffold(env, 0.0F, -1, 1.0F) == 0);
  tot = tr_env_expand(env, das::MAX_PLACEMENTS, offsets, outRows, outPiece, outLines, outLevel,
                      outReward, outTerm, outHitCap);
  int tetIdx = -1;
  for (int i = 0; i < tot; ++i) {
    if (outLines[i] == 140) {
      CHECK(outLevel[i] == 19);
      CHECK(std::abs(outReward[i] - 24000.0F) < 1.0F);
      tetIdx = i;
      break;
    }
  }
  CHECK(tetIdx >= 0);
  CHECK(tr_env_step(env, 1, &tetIdx, 0, &sum) == 0);
  CHECK(impl->games[0].score == 24000);
  CHECK(impl->games[0].level == 19);

  tr_env_destroy(env);
}

void testNextPieceSummaryAndBoardStatsAnd2Ply() {
  // 1) Board stats on empty, holed, and done games + ABI guards
  void *env = tr_env_create_ex(2, 100, 500, 19, 1, 0.0F, 5, -1, 1.0F, 9001ULL);
  CHECK(env != nullptr);
  auto *impl = static_cast<tr_pilot::SelfPlayEnv *>(env);

  uint8_t maxH[2] = {99, 99};
  uint8_t holes[2] = {99, 99};
  CHECK(tr_env_get_board_stats(nullptr, 2, maxH, holes) == -1);
  CHECK(tr_env_get_board_stats(env, 1, maxH, holes) == -1);
  CHECK(tr_env_get_board_stats(env, 2, maxH, holes) == 0);
  CHECK(maxH[0] == 0U && holes[0] == 0U);
  CHECK(maxH[1] == 0U && holes[1] == 0U);

  // Set game 0 to height 6 with 2 holes (rows 14..19, col 0 open at rows 18..19 under col 0 cap at row 17)
  uint16_t hrows[das::BOARD_ROWS] = {};
  hrows[14] = static_cast<uint16_t>(1U << 5); // col 4 height 6
  hrows[15] = static_cast<uint16_t>(1U << 5);
  hrows[16] = static_cast<uint16_t>(1U << 5);
  hrows[17] = static_cast<uint16_t>((1U << 9) | (1U << 5)); // col 0 cap at row 17
  hrows[18] = static_cast<uint16_t>(1U << 5);               // hole at (18, 0)
  hrows[19] = static_cast<uint16_t>(1U << 5);               // hole at (19, 0)
  impl->games[0].board = das::Board20::fromRows(hrows);
  impl->games[1].done = true;
  CHECK(tr_env_get_board_stats(env, 2, maxH, holes) == 0);
  CHECK(maxH[0] == 6U && holes[0] == 2U);
  CHECK(maxH[1] == 0U && holes[1] == 0U);

  // 2) Exact 2-ply expand + reduce parity vs independent brute-force C++ calculation
  impl->games[1].done = false;
  impl->games[0].curPiece = 2; // L
  impl->games[1].curPiece = 0; // I
  constexpr int MAX_C1 = 2 * das::MAX_PLACEMENTS;
  int32_t off1[3] = {};
  std::vector<uint16_t> r1(static_cast<size_t>(MAX_C1) * das::BOARD_ROWS);
  std::vector<uint8_t> p1(MAX_C1);
  std::vector<int32_t> l1(MAX_C1);
  std::vector<int32_t> lv1(MAX_C1);
  std::vector<float> rw1(MAX_C1);
  std::vector<uint8_t> t1(MAX_C1);
  std::vector<uint8_t> hc1(MAX_C1);
  const int tot1 = tr_env_expand(env, MAX_C1, off1, r1.data(), p1.data(), l1.data(), lv1.data(),
                                 rw1.data(), t1.data(), hc1.data());
  CHECK(tot1 > 4);

  int32_t pairG[3] = {0, 0, 1};
  int32_t pairC[3] = {0, 1, 0};
  uint8_t pairPrev[3] = {p1[off1[0]], p1[off1[0] + 1], p1[off1[1]]};
  float pairR1[3] = {rw1[off1[0]] / 24000.0F, rw1[off1[0] + 1] / 24000.0F,
                     rw1[off1[1]] / 24000.0F};

  constexpr int MAX_C2 = 3 * 7 * das::MAX_PLACEMENTS;
  std::vector<int32_t> slotOff(3 * 7 + 1);
  std::vector<uint16_t> r2(static_cast<size_t>(MAX_C2) * das::BOARD_ROWS);
  std::vector<uint8_t> p2(MAX_C2);
  std::vector<int32_t> l2(MAX_C2);
  std::vector<int32_t> lv2(MAX_C2);
  std::vector<float> rw2(MAX_C2);
  std::vector<uint8_t> t2(MAX_C2);
  std::vector<uint8_t> hc2(MAX_C2);

  // ABI guards on expand_2ply
  CHECK(tr_env_expand_2ply(nullptr, 3, pairG, pairC, MAX_C2, slotOff.data(), r2.data(), p2.data(),
                           l2.data(), lv2.data(), rw2.data(), t2.data(), hc2.data())
        == -1);
  CHECK(tr_env_expand_2ply(env, 0, nullptr, nullptr, 0, slotOff.data(), nullptr, nullptr, nullptr,
                           nullptr, nullptr, nullptr, nullptr)
        == 0);
  CHECK(slotOff[0] == 0);
  // Overflow guard
  CHECK(tr_env_expand_2ply(env, 3, pairG, pairC, 5, slotOff.data(), r2.data(), p2.data(),
                           l2.data(), lv2.data(), rw2.data(), t2.data(), hc2.data())
        == -1);

  const int tot2 = tr_env_expand_2ply(env, 3, pairG, pairC, MAX_C2, slotOff.data(), r2.data(),
                                      p2.data(), l2.data(), lv2.data(), rw2.data(), t2.data(),
                                      hc2.data());
  CHECK(tot2 > 100);
  CHECK(slotOff[3 * 7] == tot2);

  // Synthetic deterministic leaf score: 0.1 * popcount(bottom row) + rw2 / 24000
  std::vector<float> q2(static_cast<size_t>(tot2));
  for (int j = 0; j < tot2; ++j) {
    const int bot = __builtin_popcount(r2[static_cast<size_t>(j) * das::BOARD_ROWS + 19]);
    q2[static_cast<size_t>(j)] = rw2[static_cast<size_t>(j)] / 24000.0F + 0.1F * bot;
  }
  float outQ2[3] = {};
  CHECK(tr_env_reduce_2ply(3, pairPrev, pairR1, slotOff.data(), tot2, q2.data(), outQ2) == 0);

  // Independent brute-force verification
  for (int pi = 0; pi < 3; ++pi) {
    const auto &ce1 = impl->games[static_cast<size_t>(pairG[pi])].cands[static_cast<size_t>(pairC[pi])];
    const das::Board20 b1 = das::Board20::fromRows(ce1.afterRows);
    const das::TuckSetupInfo tk1 = das::computeTuckSetupInfo(b1);
    double refExp = 0.0;
    for (int q = 0; q < das::NUM_PIECES; ++q) {
      das::PlacementList pl;
      das::findPlacements10Hz(b1, tk1, q, das::GRAVITY_L19, pl);
      CHECK((slotOff[pi * 7 + q + 1] - slotOff[pi * 7 + q]) == pl.count);
      double best = 0.0;
      for (int j = 0; j < pl.count; ++j) {
        uint16_t rr[das::BOARD_ROWS];
        const uint8_t lc = das::applyPlacement20(b1, q, pl.data[j].rot, pl.data[j].x, pl.data[j].y, rr);
        const double sc = static_cast<double>(das::nesRawScore(lc, 19)) / 24000.0
                          + 0.1 * __builtin_popcount(rr[19]);
        if (sc > best) {
          best = sc;
        }
      }
      refExp += (static_cast<double>(das::NES_TRANSITION_NUM[ce1.piece][q]) / 64.0) * best;
    }
    const double refQ2 = static_cast<double>(pairR1[pi]) + refExp;
    CHECK(std::abs(static_cast<double>(outQ2[pi]) - refQ2) < 1e-5);
  }

  // Reduce ABI guards: truncated num_cands2, invalid prevP, non-finite r1, non-finite q2, INT_MAX overflow, negative clamp
  CHECK(tr_env_reduce_2ply(3, pairPrev, pairR1, slotOff.data(), tot2 - 1, q2.data(), outQ2) == -1);
  uint8_t badPrev[3] = {7, 0, 0};
  CHECK(tr_env_reduce_2ply(3, badPrev, pairR1, slotOff.data(), tot2, q2.data(), outQ2) == -1);
  float badR1[3] = {std::numeric_limits<float>::quiet_NaN(), 0.0F, 0.0F};
  CHECK(tr_env_reduce_2ply(3, pairPrev, badR1, slotOff.data(), tot2, q2.data(), outQ2) == -1);
  std::vector<float> badQ2 = q2;
  badQ2[0] = std::numeric_limits<float>::infinity();
  CHECK(tr_env_reduce_2ply(3, pairPrev, pairR1, slotOff.data(), tot2, badQ2.data(), outQ2) == -1);
  CHECK(tr_env_reduce_2ply(std::numeric_limits<int>::max() / 7 + 1, pairPrev, pairR1,
                           slotOff.data(), tot2, q2.data(), outQ2)
        == -1);
  CHECK(tr_env_expand_2ply(env, std::numeric_limits<int>::max() / 7 + 1, pairG, pairC, MAX_C2,
                           slotOff.data(), r2.data(), p2.data(), l2.data(), lv2.data(), rw2.data(),
                           t2.data(), hc2.data())
        == -1);

  // Negative leaf Q values must clamp to 0.0 per next-piece slot
  std::vector<float> negQ2(static_cast<size_t>(tot2), -0.5F);
  CHECK(tr_env_reduce_2ply(3, pairPrev, pairR1, slotOff.data(), tot2, negQ2.data(), outQ2) == 0);
  for (int pi = 0; pi < 3; ++pi) {
    CHECK(std::abs(outQ2[pi] - pairR1[pi]) < 1e-6F);
  }

  // Spawn top-out empty slot in reduce_2ply must contribute exact 0.0
  int32_t emptySlots[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  uint8_t prev0[1] = {0};
  float r1Zero[1] = {0.5F};
  float outEmpty[1] = {-99.0F};
  CHECK(tr_env_reduce_2ply(1, prev0, r1Zero, emptySlots, 0, nullptr, outEmpty) == 0);
  CHECK(std::abs(outEmpty[0] - 0.5F) < 1e-6F);

  // Masked Boltzmann selection (-1e9F): validCnt == 0, validCnt == 1, and qSpread exclusion
  {
    int32_t mOff[3] = {0, 4, 8};
    float mQ[8] = {-1.0e9F, 5.0F, 4.9F, -1.0e9F, -1.0e9F, 3.0F, -1.0e9F, -1.0e9F};
    float mTm[2] = {0.40F, 0.40F};
    int32_t mCh[2] = {-1, -1};
    float mReg[2] = {-1.0F, -1.0F};
    for (int rep = 0; rep < 30; ++rep) {
      CHECK(tr_env_select_boltzmann(env, 2, 8, mOff, mQ, mTm, 0.03F, 0.40F, 5, mCh, mReg) == 0);
      CHECK(mCh[0] == 1 || mCh[0] == 2); // Never picks masked 0 or 3
      CHECK(mCh[1] == 1 && mReg[1] == 0.0F); // validCnt == 1 -> greedy on index 1
    }
    float allMasked[8] = {-1.0e9F, -1.0e9F, -1.0e9F, -1.0e9F, -1.0e9F, -1.0e9F, -1.0e9F, -1.0e9F};
    CHECK(tr_env_select_boltzmann(env, 2, 8, mOff, allMasked, mTm, 0.03F, 0.40F, 5, mCh, mReg) == 0);
    CHECK(mCh[0] == 0 && mReg[0] == 0.0F);
  }

  // Reject OOB game, OOB cand, done game, and terminal ply-1 candidate in expand_2ply
  int32_t badG[1] = {5};
  int32_t okC[1] = {0};
  CHECK(tr_env_expand_2ply(env, 1, badG, okC, MAX_C2, slotOff.data(), r2.data(), p2.data(),
                           l2.data(), lv2.data(), rw2.data(), t2.data(), hc2.data())
        == -1);
  int32_t okG[1] = {0};
  int32_t badC[1] = {999};
  CHECK(tr_env_expand_2ply(env, 1, okG, badC, MAX_C2, slotOff.data(), r2.data(), p2.data(),
                           l2.data(), lv2.data(), rw2.data(), t2.data(), hc2.data())
        == -1);
  impl->games[1].done = true;
  int32_t doneG[1] = {1};
  CHECK(tr_env_expand_2ply(env, 1, doneG, okC, MAX_C2, slotOff.data(), r2.data(), p2.data(),
                           l2.data(), lv2.data(), rw2.data(), t2.data(), hc2.data())
        == -1);

  // Real ply-2 hitCap2, off_target_tet_mult discount on ply 2, and terminal ply-1 rejection
  tr_env_destroy(env);
  void *env2 = tr_env_create_ex(1, 4, 200, 19, 1, 0.0F, 5, 9, 0.35F, 777ULL);
  auto *impl2 = static_cast<tr_pilot::SelfPlayEnv *>(env2);
  uint16_t well6[das::BOARD_ROWS] = {};
  for (int r = 16; r < 20; ++r) {
    well6[r] = static_cast<uint16_t>(das::FULL_ROW_MASK & ~(1U << (das::BOARD_WIDTH - 1 - 6)));
  }
  impl2->games[0].board = das::Board20::fromRows(well6);
  impl2->games[0].curPiece = 1; // O (cannot clear the col-6 well on ply 1, leaves it open for I on ply 2)
  const int totW = tr_env_expand(env2, MAX_C1, off1, r1.data(), p1.data(), l1.data(), lv1.data(),
                                 rw1.data(), t1.data(), hc1.data());
  CHECK(totW > 0);
  // Find a non-terminal O placement that does not cover col 6 (rows 16..19 keep col 6 open)
  int keepOpenIdx = -1;
  for (int i = 0; i < totW; ++i) {
    if (t1[i] == 0U && l1[i] == 0) {
      bool open6 = true;
      for (int r = 0; r < 20; ++r) {
        if ((r1[static_cast<size_t>(i) * 20 + r] & (1U << (9 - 6))) != 0U) {
          open6 = false;
          break;
        }
      }
      if (open6) {
        keepOpenIdx = i;
        break;
      }
    }
  }
  CHECK(keepOpenIdx >= 0);
  int32_t g0[1] = {0};
  int32_t cOpen[1] = {keepOpenIdx};
  const int totW2 = tr_env_expand_2ply(env2, 1, g0, cOpen, MAX_C2, slotOff.data(), r2.data(),
                                       p2.data(), l2.data(), lv2.data(), rw2.data(), t2.data(),
                                       hc2.data());
  CHECK(totW2 > 0);
  bool sawPly2DiscHitCap = false;
  for (int j = slotOff[0]; j < slotOff[1]; ++j) { // nextP == 0 (I piece)
    if (l2[j] == 4) {
      CHECK(hc2[j] == 1U && t2[j] == 1U);
      CHECK(std::abs(rw2[j] - 24000.0F * 0.35F) < 1.0F);
      sawPly2DiscHitCap = true;
    }
  }
  CHECK(sawPly2DiscHitCap);

  // Now put piece I on ply 1 so a Tetris candidate is terminal (hitLineCap=1) -> expand_2ply must reject it,
  // and stepping it must emit EpisodeSummary::hitLineCap == 1 && nextPiece == 0xFF.
  impl2->games[0].curPiece = 0;
  const int totI = tr_env_expand(env2, MAX_C1, off1, r1.data(), p1.data(), l1.data(), lv1.data(),
                                 rw1.data(), t1.data(), hc1.data());
  int termTetIdx = -1;
  for (int i = 0; i < totI; ++i) {
    if (hc1[i] == 1U) {
      termTetIdx = i;
      break;
    }
  }
  CHECK(termTetIdx >= 0);
  int32_t cTerm[1] = {termTetIdx};
  CHECK(tr_env_expand_2ply(env2, 1, g0, cTerm, MAX_C2, slotOff.data(), r2.data(), p2.data(),
                           l2.data(), lv2.data(), rw2.data(), t2.data(), hc2.data())
        == -1);
  tr_pilot::EpisodeSummary capSum{};
  CHECK(tr_env_step(env2, 1, cTerm, 0, &capSum) == 1);
  CHECK(capSum.hitLineCap == 1U && capSum.toppedOut == 0U && capSum.nextPiece == 0xFFU);
  tr_env_destroy(env2);

  // 3) Verify EpisodeSummary::nextPiece on piece-cap (0..6) and real top-out (0..6 & dead spawn)
  void *envPC = tr_env_create_ex(2, 100, 1, 19, 1, 0.0F, 5, -1, 1.0F, 42ULL);
  CHECK(envPC != nullptr);
  const int totPC = tr_env_expand(envPC, MAX_C1, off1, r1.data(), p1.data(), l1.data(), lv1.data(),
                                  rw1.data(), t1.data(), hc1.data());
  CHECK(totPC > 0);
  int32_t ch[2] = {0, 0};
  tr_pilot::EpisodeSummary sums[2] = {};
  CHECK(tr_env_step(envPC, 2, ch, 0, sums) == 2);
  for (int i = 0; i < 2; ++i) {
    CHECK(sums[i].hitLineCap == 0U && sums[i].toppedOut == 0U);
    CHECK(sums[i].nextPiece < das::NUM_PIECES);
  }
  tr_env_destroy(envPC);

  // Real spawn top-out: fill rows 0..19 except col 9 on row 0..19 -> next piece spawns dead
  void *envTO = tr_env_create_ex(1, 100, 100, 19, 1, 0.0F, 5, -1, 1.0F, 123ULL);
  auto *implTO = static_cast<tr_pilot::SelfPlayEnv *>(envTO);
  // Leave rows 0..2 empty so move 0 is legal, fill rows 3..19 with alternating pattern -> play until topout
  int toppedCount = 0;
  for (int step = 0; step < 60 && toppedCount == 0; ++step) {
    const int totT = tr_env_expand(envTO, MAX_C1, off1, r1.data(), p1.data(), l1.data(), lv1.data(),
                                   rw1.data(), t1.data(), hc1.data());
    CHECK(totT > 0);
    // Pick candidate with highest top row (smallest topNonEmptyRow) to force rapid topout
    int highestIdx = 0;
    int bestRow = 20;
    for (int i = 0; i < totT; ++i) {
      int topR = 20;
      for (int r = 0; r < 20; ++r) {
        if (r1[static_cast<size_t>(i) * 20 + r] != 0U) {
          topR = r;
          break;
        }
      }
      if (topR < bestRow) {
        bestRow = topR;
        highestIdx = i;
      }
    }
    tr_pilot::EpisodeSummary toSum{};
    const int nd = tr_env_step(envTO, 1, &highestIdx, 0, &toSum);
    if (nd == 1) {
      CHECK(toSum.toppedOut == 1U && toSum.hitLineCap == 0U);
      CHECK(toSum.nextPiece < das::NUM_PIECES);
      CHECK(!das::hasAnyLegalMove10Hz(implTO->games[0].board, toSum.nextPiece, das::GRAVITY_L19));
      toppedCount += 1;
    }
  }
  CHECK(toppedCount == 1);
  tr_env_destroy(envTO);
}

void testExpandBoardsAll7AndDedup() {
  // 1) Bit-exact parity between tr_expand_boards_all7 and tr_env_expand_2ply
  void *env = tr_env_create_ex(2, 100, 100, 19, 1, 0.0F, 5, -1, 1.0F, 777ULL);
  CHECK(env != nullptr);
  constexpr int MAX_C1 = 2 * das::MAX_PLACEMENTS;
  int32_t off1[3] = {};
  std::vector<uint16_t> r1(static_cast<size_t>(MAX_C1) * 20);
  std::vector<uint8_t> p1(MAX_C1), t1(MAX_C1), hc1(MAX_C1);
  std::vector<int32_t> l1(MAX_C1), lv1(MAX_C1);
  std::vector<float> rw1(MAX_C1);
  const int tot1 = tr_env_expand(env, MAX_C1, off1, r1.data(), p1.data(), l1.data(), lv1.data(),
                                 rw1.data(), t1.data(), hc1.data());
  CHECK(tot1 >= 4);

  int32_t pg[2] = {0, 1};
  int32_t pc[2] = {0, 0};
  constexpr int MAX_C2 = 2 * 7 * das::MAX_PLACEMENTS;
  std::vector<int32_t> soA(15), soB(15);
  std::vector<uint16_t> rA(static_cast<size_t>(MAX_C2) * 20), rB(static_cast<size_t>(MAX_C2) * 20);
  std::vector<uint8_t> pA(MAX_C2), pB(MAX_C2), tA(MAX_C2), tB(MAX_C2), hcA(MAX_C2), hcB(MAX_C2);
  std::vector<int32_t> lA(MAX_C2), lB(MAX_C2), lvA(MAX_C2), lvB(MAX_C2);
  std::vector<float> rwA(MAX_C2), rwB(MAX_C2);

  const int nA = tr_env_expand_2ply(env, 2, pg, pc, MAX_C2, soA.data(), rA.data(), pA.data(),
                                    lA.data(), lvA.data(), rwA.data(), tA.data(), hcA.data());
  uint16_t parRows[2 * 20];
  int32_t parLines[2] = {l1[off1[0]], l1[off1[1]]};
  int32_t parLevel[2] = {lv1[off1[0]], lv1[off1[1]]};
  std::memcpy(parRows, r1.data() + static_cast<size_t>(off1[0]) * 20, 20 * sizeof(uint16_t));
  std::memcpy(parRows + 20, r1.data() + static_cast<size_t>(off1[1]) * 20, 20 * sizeof(uint16_t));
  const int nB = tr_expand_boards_all7(2, parRows, parLines, parLevel, 100, 19, 1, MAX_C2,
                                       soB.data(), rB.data(), pB.data(), lB.data(), lvB.data(),
                                       rwB.data(), tB.data(), hcB.data());
  CHECK(nA > 0 && nA == nB);
  for (int i = 0; i <= 14; ++i) CHECK(soA[i] == soB[i]);
  for (int i = 0; i < nA; ++i) {
    CHECK(pA[i] == pB[i] && lA[i] == lB[i] && lvA[i] == lvB[i]);
    CHECK(rwA[i] == rwB[i] && tA[i] == tB[i] && hcA[i] == hcB[i]);
    CHECK(std::memcmp(rA.data() + static_cast<size_t>(i) * 20,
                      rB.data() + static_cast<size_t>(i) * 20, 20 * sizeof(uint16_t))
          == 0);
  }
  // Boundary rejection: terminal parent (lines >= max_lines), bad start_level, overflow
  int32_t badLines[1] = {100};
  int32_t okLv[1] = {19};
  CHECK(tr_expand_boards_all7(1, parRows, badLines, okLv, 100, 19, 1, MAX_C2, soB.data(), rB.data(),
                              pB.data(), lB.data(), lvB.data(), rwB.data(), tB.data(), hcB.data())
        == -1);
  CHECK(tr_expand_boards_all7(1, parRows, parLines, okLv, 100, 15, 1, MAX_C2, soB.data(), rB.data(),
                              pB.data(), lB.data(), lvB.data(), rwB.data(), tB.data(), hcB.data())
        == -1);
  CHECK(tr_expand_boards_all7(1, parRows, parLines, okLv, 100, 19, 1, 1, soB.data(), rB.data(),
                              pB.data(), lB.data(), lvB.data(), rwB.data(), tB.data(), hcB.data())
        == -1);
  tr_env_destroy(env);

  // 2) Exact dedup invariants over (rows[20], lines, level)
  constexpr int D = 6;
  uint16_t dRows[D * 20] = {};
  int32_t dLines[D] = {10, 10, 10, 11, 10, 10};
  int32_t dLevel[D] = {19, 19, 19, 19, 18, 19};
  dRows[0 * 20 + 19] = 0x3FE;
  dRows[1 * 20 + 19] = 0x3FE; // exact dup of 0
  dRows[2 * 20 + 19] = 0x1FF; // distinct rows
  dRows[3 * 20 + 19] = 0x3FE; // distinct lines
  dRows[4 * 20 + 19] = 0x3FE; // distinct level
  dRows[5 * 20 + 19] = 0x1FF; // exact dup of 2
  int32_t uniqIdx[D] = {}, invMap[D] = {};
  const int nU = tr_dedup_boards(D, dRows, dLines, dLevel, uniqIdx, invMap);
  CHECK(nU == 4);
  CHECK(invMap[0] == invMap[1] && invMap[2] == invMap[5]);
  CHECK(invMap[0] != invMap[2] && invMap[0] != invMap[3] && invMap[0] != invMap[4]);
  for (int i = 0; i < D; ++i) {
    const int ref = uniqIdx[invMap[i]];
    CHECK(dLines[ref] == dLines[i] && dLevel[ref] == dLevel[i]);
    CHECK(std::memcmp(dRows + static_cast<size_t>(ref) * 20, dRows + static_cast<size_t>(i) * 20,
                      20 * sizeof(uint16_t))
          == 0);
  }
  CHECK(tr_dedup_boards(0, nullptr, nullptr, nullptr, nullptr, nullptr) == 0);
  CHECK(tr_dedup_boards(-1, dRows, dLines, dLevel, uniqIdx, invMap) == -1);
}

void testHz12AndStationaryUncappedMode() {
  // 1) Verify exact 12 Hz Level 29 (1G) vertical-I reachability geometry:
  //    - Empty board: col 0 is unreachable (5 shifts -> frame 20, already locked at y=16);
  //      cols 1..9 are reachable.
  //    - Height-4 solid shelf across non-well cols: cols 1 and 9 become unreachable for vertical I
  //      (collides on frame 14 before shift 4 on frame 15), while cols 2..8 remain Tetris-capable.
  {
    const das::Board20 empty = das::Board20::empty();
    das::PlacementList pl;
    das::findPlacements(empty, 0, das::GRAVITY_L29, pl, das::InputSpeed::Hz12);
    bool vertCol[das::BOARD_WIDTH] = {};
    for (int i = 0; i < pl.count; ++i) {
      if (pl.data[i].rot == 1) {
        const int col = static_cast<int>(pl.data[i].x) + 2;
        CHECK(col >= 0 && col < das::BOARD_WIDTH);
        vertCol[col] = true;
      }
    }
    CHECK(!vertCol[0]);
    for (int c = 1; c < das::BOARD_WIDTH; ++c) {
      CHECK(vertCol[c]);
    }

    for (int well = 0; well < das::BOARD_WIDTH; ++well) {
      uint16_t rows[das::BOARD_ROWS] = {};
      const uint16_t wellMask = static_cast<uint16_t>(das::FULL_ROW_MASK ^ das::colBitMask(well));
      for (int r = das::BOARD_ROWS - 4; r < das::BOARD_ROWS; ++r) {
        rows[r] = wellMask;
      }
      const das::Board20 b = das::Board20::fromRows(rows);
      das::findPlacements(b, 0, das::GRAVITY_L29, pl, das::InputSpeed::Hz12);
      bool canTetris = false;
      for (int i = 0; i < pl.count; ++i) {
        if (pl.data[i].rot == 1 && (static_cast<int>(pl.data[i].x) + 2) == well) {
          uint16_t after[das::BOARD_ROWS];
          if (das::applyPlacement20(b, 0, pl.data[i].rot, pl.data[i].x, pl.data[i].y, after) == 4U) {
            canTetris = true;
          }
        }
      }
      const bool expectTetris = (well >= 2 && well <= 8);
      CHECK(canTetris == expectTetris);
    }
  }

  // 2) ABI boundary guards for tr_env_create_ex2 & tr_expand_boards_all7_ex2
  CHECK(tr_env_create_ex2(4, 0, 100, 29, 1, 0.0F, 3, -1, 1.0F, 99, 0, 1ULL) == nullptr);
  CHECK(tr_env_create_ex2(4, 0, 100, 29, 1, 0.0F, 3, -1, 1.0F, 2, 2, 1ULL) == nullptr);
  CHECK(tr_env_create_ex2(4, 30, 100, 29, 1, 0.0F, 3, -1, 1.0F, 2, 0, 1ULL) == nullptr);
  CHECK(tr_env_create_ex2(4, 0, 100, 29, 1, 0.0F, 3, -1, 1.0F, 2, 1, 1ULL) == nullptr);
  {
    uint16_t dummyR[20] = {};
    int32_t dummyL[1] = {0};
    int32_t dummyLv[1] = {29};
    int32_t so[8] = {};
    uint16_t outR[16 * 20] = {};
    uint8_t outP[16] = {}, outT[16] = {}, outHc[16] = {};
    int32_t outL[16] = {}, outLv[16] = {};
    float outRw[16] = {};
    CHECK(tr_expand_boards_all7_ex2(1, dummyR, dummyL, dummyLv, 0, 29, 1, 0, 99, 0, 16, so, outR,
                                    outP, outL, outLv, outRw, outT, outHc)
          == -1);
    CHECK(tr_expand_boards_all7_ex2(1, dummyR, dummyL, dummyLv, 0, 29, 1, 0, 2, 2, 16, so, outR,
                                    outP, outL, outLv, outRw, outT, outHc)
          == -1);
    CHECK(tr_expand_boards_all7_ex2(1, dummyR, dummyL, dummyLv, 30, 29, 1, 0, 2, 0, 16, so, outR,
                                    outP, outL, outLv, outRw, outT, outHc)
          == -1);
    CHECK(tr_expand_boards_all7_ex2(1, dummyR, dummyL, dummyLv, 0, 29, 1, 0, 2, 1, 16, so, outR,
                                    outP, outL, outLv, outRw, outT, outHc)
          == -1);
  }

  // 2b) 12 Hz overhang/tuck path exercises SHIFT_Y_TABLE[2] cleanly across gravities 1, 2, 3.
  {
    uint16_t tuckRows[das::BOARD_ROWS] = {};
    // Open cols 0..3 beside an overhang ledge at col 4 (empty rows 18..19, roof at row 17).
    tuckRows[19] = 0x01FU; // cols 5..9 filled
    tuckRows[18] = 0x01FU; // cols 5..9 filled
    tuckRows[17] = 0x03FU; // cols 4..9 filled (overhang at col 4)
    const das::Board20 tb = das::Board20::fromRows(tuckRows);
    const das::TuckSetupInfo ti = das::computeTuckSetupInfo(tb);
    CHECK(ti.any);
    das::PlacementList plTuck;
    for (int g : {das::GRAVITY_L29, das::GRAVITY_L19, das::GRAVITY_L18}) {
      for (int p = 0; p < das::NUM_PIECES; ++p) {
        das::findPlacements(tb, ti, p, g, plTuck, das::InputSpeed::Hz12);
        CHECK(plTuck.count > 0 && plTuck.count < das::MAX_PLACEMENTS);
      }
    }
  }

  // 2c) Seeded stationary reset keeps startLines == 0 and never trips hitLineCap.
  {
    void *seededEnv = tr_env_create_ex2(4, 0, 200, 29, 1, 1.0F, 3, -1, 1.0F,
                                        static_cast<int>(das::InputSpeed::Hz12), 0, 77712ULL);
    CHECK(seededEnv != nullptr);
    constexpr int MAX_CS = 4 * das::MAX_PLACEMENTS;
    int32_t offS[5] = {};
    std::vector<uint16_t> rS(static_cast<size_t>(MAX_CS) * 20);
    std::vector<uint8_t> pS(MAX_CS), tS(MAX_CS), hcS(MAX_CS);
    std::vector<int32_t> lS(MAX_CS), lvS(MAX_CS);
    std::vector<float> rwS(MAX_CS);
    const int totS = tr_env_expand(seededEnv, MAX_CS, offS, rS.data(), pS.data(), lS.data(),
                                   lvS.data(), rwS.data(), tS.data(), hcS.data());
    CHECK(totS >= 4);
    for (int i = 0; i < totS; ++i) {
      CHECK(hcS[i] == 0U);
      CHECK(lS[i] <= 4); // started at line 0
    }
    tr_env_destroy(seededEnv);
  }

  // 3) Stationary uncapped 12 Hz Level 29 rollout: never sets hitLineCap, always fixed level 29,
  //    and tr_env_expand_2ply matches tr_expand_boards_all7_ex bit-identically.
  void *env = tr_env_create_ex2(4, 0, 200, 29, 1, 0.0F, 3, -1, 1.0F,
                                static_cast<int>(das::InputSpeed::Hz12), 0, 2912ULL);
  CHECK(env != nullptr);
  constexpr int MAX_C1 = 4 * das::MAX_PLACEMENTS;
  int32_t off1[5] = {};
  std::vector<uint16_t> r1(static_cast<size_t>(MAX_C1) * 20);
  std::vector<uint8_t> p1(MAX_C1), t1(MAX_C1), hc1(MAX_C1);
  std::vector<int32_t> l1(MAX_C1), lv1(MAX_C1);
  std::vector<float> rw1(MAX_C1);
  const int tot1 = tr_env_expand(env, MAX_C1, off1, r1.data(), p1.data(), l1.data(), lv1.data(),
                                 rw1.data(), t1.data(), hc1.data());
  CHECK(tot1 >= 4);
  for (int i = 0; i < tot1; ++i) {
    CHECK(hc1[i] == 0U);
    CHECK(lv1[i] == 29);
  }

  int32_t pg[2] = {0, 1};
  int32_t pc[2] = {0, 0};
  constexpr int MAX_C2 = 2 * 7 * das::MAX_PLACEMENTS;
  std::vector<int32_t> soA(15), soB(15);
  std::vector<uint16_t> rA(static_cast<size_t>(MAX_C2) * 20), rB(static_cast<size_t>(MAX_C2) * 20);
  std::vector<uint8_t> pA(MAX_C2), pB(MAX_C2), tA(MAX_C2), tB(MAX_C2), hcA(MAX_C2), hcB(MAX_C2);
  std::vector<int32_t> lA(MAX_C2), lB(MAX_C2), lvA(MAX_C2), lvB(MAX_C2);
  std::vector<float> rwA(MAX_C2), rwB(MAX_C2);
  const int nA = tr_env_expand_2ply(env, 2, pg, pc, MAX_C2, soA.data(), rA.data(), pA.data(),
                                    lA.data(), lvA.data(), rwA.data(), tA.data(), hcA.data());
  uint16_t parRows[2 * 20];
  int32_t parLines[2] = {l1[off1[0]], l1[off1[1]]};
  int32_t parLevel[2] = {lv1[off1[0]], lv1[off1[1]]};
  std::memcpy(parRows, r1.data() + static_cast<size_t>(off1[0]) * 20, 20 * sizeof(uint16_t));
  std::memcpy(parRows + 20, r1.data() + static_cast<size_t>(off1[1]) * 20, 20 * sizeof(uint16_t));
  const int nB = tr_expand_boards_all7_ex2(
      2, parRows, parLines, parLevel, 0, 29, 1, 0, static_cast<int>(das::InputSpeed::Hz12), 0,
      MAX_C2, soB.data(), rB.data(), pB.data(), lB.data(), lvB.data(), rwB.data(), tB.data(),
      hcB.data());
  CHECK(nA > 0 && nA == nB);
  for (int i = 0; i <= 14; ++i) CHECK(soA[i] == soB[i]);
  for (int i = 0; i < nA; ++i) {
    CHECK(hcA[i] == 0U && hcB[i] == 0U);
    CHECK(pA[i] == pB[i] && lA[i] == lB[i] && lvA[i] == lvB[i]);
    CHECK(rwA[i] == rwB[i] && tA[i] == tB[i]);
    CHECK(std::memcmp(rA.data() + static_cast<size_t>(i) * 20,
                      rB.data() + static_cast<size_t>(i) * 20, 20 * sizeof(uint16_t))
          == 0);
  }
  tr_env_destroy(env);
}

void testRandomSeedWellRangeMode() {
  // 1) ABI guards & mutual exclusion between targetWell and seedWellRange
  CHECK(tr_env_set_seed_well_range(nullptr, 2, 8) == -1);
  void *envTgt = tr_env_create_ex2(2, 0, 100, 29, 1, 0.5F, 5, 4, 0.25F,
                                   static_cast<int>(das::InputSpeed::Hz12), 0, 11ULL);
  CHECK(envTgt != nullptr);
  CHECK(tr_env_set_seed_well_range(envTgt, 2, 8) == -1);   // rejected while targetWell == 4
  CHECK(tr_env_set_seed_well_range(envTgt, -1, -1) == 0);  // clearing is always allowed
  CHECK(tr_env_set_scaffold(envTgt, 0.3F, -1, 1.0F) == 0); // transition to untargeted Phase 2
  CHECK(tr_env_set_seed_well_range(envTgt, -1, 5) == -1);
  CHECK(tr_env_set_seed_well_range(envTgt, 2, -1) == -1);
  CHECK(tr_env_set_seed_well_range(envTgt, 6, 5) == -1);
  CHECK(tr_env_set_seed_well_range(envTgt, 2, 10) == -1);
  CHECK(tr_env_set_seed_well_range(envTgt, -2, 8) == -1);
  CHECK(tr_env_set_seed_well_range(envTgt, 2, 8) == 0);
  // Setting targetWell >= 0 while seedWellRange is active must be rejected
  CHECK(tr_env_set_scaffold(envTgt, 0.5F, 4, 0.25F) == -1);
  CHECK(tr_env_set_seed_well_range(envTgt, -1, -1) == 0);
  CHECK(tr_env_set_scaffold(envTgt, 0.5F, 4, 0.25F) == 0);
  tr_env_destroy(envTgt);

  // 2) Uniform well distribution across cols 2..8 on 12 Hz L29 stationary mode (seedMaxH=5)
  constexpr int N = 2800;
  void *env = tr_env_create_ex2(N, 0, 200, 29, 1, 1.0F, 5, -1, 1.0F,
                                static_cast<int>(das::InputSpeed::Hz12), 0, 20261226ULL);
  CHECK(env != nullptr);
  CHECK(tr_env_set_seed_well_range(env, 2, 8) == 0);
  CHECK(tr_env_reset_all(env, 20261226ULL, 0) == 0);
  auto *impl = static_cast<tr_pilot::SelfPlayEnv *>(env);
  int wellHits[das::BOARD_WIDTH] = {};
  for (int g = 0; g < N; ++g) {
    const auto &gs = impl->games[static_cast<size_t>(g)];
    CHECK(gs.wasSeeded);
    CHECK(gs.lines == 0 && gs.startLines == 0 && gs.level == 29);
    CHECK(gs.board.numHoles == 0U);
    int zeroCount = 0;
    int wellCol = -1;
    for (int c = 0; c < das::BOARD_WIDTH; ++c) {
      const int hc = static_cast<int>(gs.board.surface[c]);
      if (hc == 0) {
        ++zeroCount;
        wellCol = c;
      } else {
        CHECK(hc >= 1 && hc <= 5);
      }
    }
    CHECK(zeroCount == 1);
    CHECK(wellCol >= 2 && wellCol <= 8);
    if (wellCol >= 0 && wellCol < das::BOARD_WIDTH) {
      wellHits[wellCol] += 1;
    }
    // Every piece must be playable and vertical I must reach the open well at 12 Hz L29
    for (int p = 0; p < das::NUM_PIECES; ++p) {
      CHECK(das::hasAnyLegalMove(gs.board, p, das::GRAVITY_L29, das::InputSpeed::Hz12));
    }
    das::PlacementList iPl;
    das::findPlacements(gs.board, 0, das::GRAVITY_L29, iPl, das::InputSpeed::Hz12);
    bool canDropI = false;
    for (int k = 0; k < iPl.count; ++k) {
      if (iPl.data[k].rot == 1 && (static_cast<int>(iPl.data[k].x) + 2) == wellCol) {
        canDropI = true;
        break;
      }
    }
    CHECK(canDropI);
  }
  CHECK(wellHits[0] == 0 && wellHits[1] == 0 && wellHits[9] == 0);
  for (int c = 2; c <= 8; ++c) {
    // Expected 400 per column (sigma = 18.5); [300, 500] is > 5 sigma wide
    CHECK(wellHits[c] >= 300 && wellHits[c] <= 500);
  }

  // 3) force_vanilla=1 must override active seedWellRange and produce 100% empty boards
  CHECK(tr_env_reset_all(env, 9999ULL, 1) == 0);
  for (int g = 0; g < N; ++g) {
    const auto &gs = impl->games[static_cast<size_t>(g)];
    CHECK(!gs.wasSeeded);
    CHECK(gs.board.topNonEmptyRow == das::BOARD_ROWS);
  }
  tr_env_destroy(env);

  // 4) Auto-reset in tr_env_step preserves seedWellRange (2..8), stationary hitLineCap == 0,
  //    and unshaped 1.0x raw NES Tetris reward (36,000 pts at L29) across every column in 2..8.
  {
    constexpr int M = 16;
    constexpr int MAX_CM = M * das::MAX_PLACEMENTS;
    void *envStep = tr_env_create_ex2(M, 0, 5, 29, 1, 1.0F, 5, -1, 0.25F,
                                      static_cast<int>(das::InputSpeed::Hz12), 0, 12345ULL);
    CHECK(envStep != nullptr);
    CHECK(tr_env_set_seed_well_range(envStep, 2, 8) == 0);
    CHECK(tr_env_reset_all(envStep, 12345ULL, 0) == 0);
    auto *stepImpl = static_cast<tr_pilot::SelfPlayEnv *>(envStep);

    std::vector<int32_t> off(M + 1);
    std::vector<uint16_t> r(static_cast<size_t>(MAX_CM) * 20);
    std::vector<uint8_t> p(MAX_CM), t(MAX_CM), hc(MAX_CM);
    std::vector<int32_t> l(MAX_CM), lv(MAX_CM);
    std::vector<float> rw(MAX_CM);
    std::vector<int32_t> chosen(M, 0);
    std::vector<tr_pilot::EpisodeSummary> sums(M);

    // Check unshaped 1.0x Tetris reward on every well col in 2..8 (even though off_target_tet_mult=0.25)
    for (int w = 2; w <= 8; ++w) {
      uint16_t tetRows[das::BOARD_ROWS] = {};
      const uint16_t mask = static_cast<uint16_t>(das::FULL_ROW_MASK ^ das::colBitMask(w));
      for (int rr = das::BOARD_ROWS - 4; rr < das::BOARD_ROWS; ++rr) {
        tetRows[rr] = mask;
      }
      stepImpl->games[0].board = das::Board20::fromRows(tetRows);
      stepImpl->games[0].curPiece = 0; // I piece
      stepImpl->games[0].lines = 0;
      stepImpl->games[0].level = 29;
      const int tot = tr_env_expand(envStep, MAX_CM, off.data(), r.data(), p.data(), l.data(),
                                    lv.data(), rw.data(), t.data(), hc.data());
      CHECK(tot > 0);
      bool found36k = false;
      for (int i = off[0]; i < off[1]; ++i) {
        if (l[i] == 4) {
          CHECK(hc[i] == 0U);
          CHECK(std::fabs(rw[i] - 36000.0F) < 1e-3F);
          found36k = true;
        }
      }
      CHECK(found36k);
    }

    // Run 6 steps so every game hits max_pieces=5 and auto-resets via tr_env_step
    CHECK(tr_env_reset_all(envStep, 54321ULL, 0) == 0);
    int doneCnt = 0;
    for (int step = 0; step < 6; ++step) {
      const int tot = tr_env_expand(envStep, MAX_CM, off.data(), r.data(), p.data(), l.data(),
                                    lv.data(), rw.data(), t.data(), hc.data());
      CHECK(tot >= M);
      for (int g = 0; g < M; ++g) {
        chosen[g] = 0;
      }
      const int nDone = tr_env_step(envStep, M, chosen.data(), 1, sums.data());
      CHECK(nDone >= 0);
      for (int i = 0; i < nDone; ++i) {
        CHECK(sums[static_cast<size_t>(i)].wasSeeded == 1U);
        CHECK(sums[static_cast<size_t>(i)].startLines == 0);
        CHECK(sums[static_cast<size_t>(i)].hitLineCap == 0U);
        const int g = sums[static_cast<size_t>(i)].gameIdx;
        const auto &gs = stepImpl->games[static_cast<size_t>(g)];
        CHECK(gs.wasSeeded && gs.board.numHoles == 0U && gs.startLines == 0);
        int wCol = -1;
        int zCnt = 0;
        for (int c = 0; c < das::BOARD_WIDTH; ++c) {
          if (gs.board.surface[c] == 0) {
            ++zCnt;
            wCol = c;
          }
        }
        CHECK(zCnt == 1 && wCol >= 2 && wCol <= 8);
      }
      doneCnt += nDone;
    }
    CHECK(doneCnt >= M);
    tr_env_destroy(envStep);
  }
}

void testDasQtMoveGenParityAndPropagation() {
  // 1) Exact Level 29 DAS+QT vertical-I reachability on H4 and H5 shelves (das = 16)
  //    plus quicktap (MOVE_FLAG_QUICKTAP, dasAfter = 0) vs wall-charge (MOVE_FLAG_WALL_CHARGE, dasAfter = 16).
  {
    const auto &tables29 = tr_pilot::getDasQtTables(das::GRAVITY_L29);
    for (int shelfH : {4, 5}) {
      for (int w = 0; w < das::BOARD_WIDTH; ++w) {
        uint16_t rows[das::BOARD_ROWS] = {};
        const uint16_t mask = static_cast<uint16_t>(das::FULL_ROW_MASK ^ das::colBitMask(w));
        for (int r = das::BOARD_ROWS - shelfH; r < das::BOARD_ROWS; ++r) {
          rows[r] = mask;
        }
        const das::Board20 b = das::Board20::fromRows(rows);
        das::DasMoveList ml;
        tables29.searchMoves(b, 0, das::DasStartState::spawn(0, 16), ml);
        bool foundTet = false;
        int bestDas = -1;
        uint8_t bestFlags = 0;
        for (int i = 0; i < ml.count; ++i) {
          const auto &mv = ml.data[i];
          if (mv.rot == 1 && (static_cast<int>(mv.x) + 2) == w) {
            uint16_t after[das::BOARD_ROWS];
            if (das::applyPlacement20(b, 0, mv.rot, mv.x, mv.y, after) == 4U) {
              foundTet = true;
              if (static_cast<int>(mv.dasChargeAfter) > bestDas) {
                bestDas = static_cast<int>(mv.dasChargeAfter);
                bestFlags = mv.flags;
              }
            }
          }
        }
        if (shelfH == 4) {
          const bool expectTet = (w >= 1 && w <= 9);
          CHECK(foundTet == expectTet);
          if (w == 1 || w == 9) {
            CHECK(bestDas == 0);
            CHECK((bestFlags & das::MOVE_FLAG_QUICKTAP) != 0U);
          } else if (w >= 2 && w <= 8) {
            CHECK(bestDas == 16);
          }
        } else {
          // shelfH == 5: exactly c2..c8 remain Tetris-capable at das = 16 (all ending at das = 16).
          const bool expectTet = (w >= 2 && w <= 8);
          CHECK(foundTet == expectTet);
          if (expectTet) {
            CHECK(bestDas == 16);
          }
        }
      }
    }
  }

  // 2) Exact 0-mismatch parity of tr_env_expand_das vs DasRtMoveTables::searchRt across
  //    gravities {1, 2, 3}, das in {0, 5, 10, 14, 15, 16}, and realistic/overhang/high boards.
  {
    const int testLevels[3] = {29, 19, 18};
    const int testDas[6] = {0, 5, 10, 14, 15, 16};
    std::vector<das::Board20> boards;
    boards.push_back(das::Board20::empty());
    // H4 c1 well (forces quicktap at das=16) and H4 c2 well (wall-charge)
    for (int w : {1, 2, 5, 9}) {
      uint16_t r[das::BOARD_ROWS] = {};
      const uint16_t m = static_cast<uint16_t>(das::FULL_ROW_MASK ^ das::colBitMask(w));
      for (int row = 16; row < 20; ++row) r[row] = m;
      boards.push_back(das::Board20::fromRows(r));
    }
    // Overhang / tuck board
    {
      uint16_t r[das::BOARD_ROWS] = {};
      r[19] = 0x01FU;
      r[18] = 0x01FU;
      r[17] = 0x03FU;
      boards.push_back(das::Board20::fromRows(r));
    }
    // Random mid/high boards (heights 6..15)
    das::Rng brng(20261227ULL);
    for (int k = 0; k < 12; ++k) {
      uint16_t r[das::BOARD_ROWS] = {};
      const int top = 5 + static_cast<int>(brng.nextU64() % 10);
      for (int row = top; row < 20; ++row) {
        uint16_t mask = static_cast<uint16_t>(brng.nextU64() & 0x3FFU);
        if (mask == 0x3FFU) mask = 0x3FEU;
        r[row] = mask;
      }
      boards.push_back(das::Board20::fromRows(r));
    }

    for (int lv : testLevels) {
      const int grav = das::getGravity20(lv);
      const auto &tables = tr_pilot::getDasQtTables(grav);
      void *env = tr_env_create_v3(1, 0, 200, lv, 1, 0, 0.0F, 5, -1, 1.0F,
                                   static_cast<int>(tr_pilot::PilotInputMode::DasQt), 0, 99ULL);
      CHECK(env != nullptr);
      auto *impl = static_cast<tr_pilot::SelfPlayEnv *>(env);

      int32_t off[2] = {};
      std::vector<uint16_t> outR(das::MAX_PLACEMENTS * 20);
      std::vector<uint8_t> outP(das::MAX_PLACEMENTS), outT(das::MAX_PLACEMENTS),
          outHc(das::MAX_PLACEMENTS), outD(das::MAX_PLACEMENTS), outF(das::MAX_PLACEMENTS);
      std::vector<int32_t> outL(das::MAX_PLACEMENTS), outLv(das::MAX_PLACEMENTS);
      std::vector<float> outRw(das::MAX_PLACEMENTS);

      for (const auto &b : boards) {
        for (int p = 0; p < das::NUM_PIECES; ++p) {
          for (int d : testDas) {
            impl->games[0].board = b;
            impl->games[0].curPiece = p;
            impl->games[0].dasCharge = d;
            impl->games[0].lines = 0;
            impl->games[0].level = lv;
            impl->games[0].done = false;

            const int tot = tr_env_expand_das(
                env, das::MAX_PLACEMENTS, off, outR.data(), outP.data(), outL.data(), outLv.data(),
                outRw.data(), outT.data(), outHc.data(), outD.data(), outF.data());
            das::DasMoveList refMl;
            tables.searchMoves(b, p, das::DasStartState::spawn(p, d), refMl);
            das::DasRtSearchResult rtRes;
            tables.searchRt(b, p, d, rtRes);
            CHECK(tot == refMl.count);
            CHECK(rtRes.numUniqueCells == refMl.count);
            CHECK(off[0] == 0 && off[1] == refMl.count);
            for (int i = 0; i < refMl.count; ++i) {
              const auto &mv = refMl.data[i];
              CHECK(rtRes.uniqueCells[i].x == mv.x && rtRes.uniqueCells[i].y == mv.y &&
                    rtRes.uniqueCells[i].rot == mv.rot &&
                    rtRes.adjEdges[i].dasAfter == mv.dasChargeAfter);
              uint16_t expAfter[das::BOARD_ROWS];
              const uint8_t lc = das::applyPlacement20(b, p, mv.rot, mv.x, mv.y, expAfter);
              CHECK(std::memcmp(outR.data() + static_cast<size_t>(i) * 20, expAfter,
                                sizeof(expAfter))
                    == 0);
              CHECK(outP[i] == static_cast<uint8_t>(p));
              CHECK(outL[i] == static_cast<int32_t>(lc));
              CHECK(outLv[i] == lv);
              CHECK(outHc[i] == 0U);
              CHECK(outD[i] == mv.dasChargeAfter);
              CHECK(outF[i] == mv.flags);
              const bool expAlive = tr_pilot::anyPieceHasLegalMoveForMode(
                  expAfter, grav, static_cast<int>(mv.dasChargeAfter),
                  tr_pilot::PilotInputMode::DasQt);
              CHECK(outT[i] == (expAlive ? 0U : 1U));
            }
          }
        }
      }
      tr_env_destroy(env);
    }
  }

  // 3) Exact parity of hasAnyLegalMoveDasQt vs DasRtMoveTables::searchMoves across
  //    2,000 random high-stack boards x gravities {1, 2, 3} x das in {0, 5, 10, 14, 15, 16}.
  {
    das::Rng rng(777729ULL);
    const int gravs[3] = {das::GRAVITY_L29, das::GRAVITY_L19, das::GRAVITY_L18};
    const int dList[6] = {0, 5, 10, 14, 15, 16};
    for (int trial = 0; trial < 2000; ++trial) {
      uint16_t r[das::BOARD_ROWS] = {};
      const int top = static_cast<int>(rng.nextU64() % 7); // rows 0..6
      for (int row = top; row < 20; ++row) {
        uint16_t mask = static_cast<uint16_t>(rng.nextU64() & 0x3FFU);
        if (mask == 0x3FFU) mask = 0x3FEU;
        r[row] = mask;
      }
      const das::Board20 b = das::Board20::fromRows(r);
      const int g = gravs[trial % 3];
      const int d = dList[trial % 6];
      const int p = static_cast<int>(rng.nextU64() % das::NUM_PIECES);
      const auto &tables = tr_pilot::getDasQtTables(g);
      das::DasMoveList ml;
      tables.searchMoves(b, p, das::DasStartState::spawn(p, d), ml);
      const bool fast = tr_pilot::hasAnyLegalMoveDasQt(b, p, g, d);
      CHECK(fast == (ml.count > 0));
    }
  }

  // 4) Exact dasCharge propagation across tr_env_step_ex, tr_env_set_init_das,
  //    tr_env_get_das_charge, EpisodeDasStats, and 2-ply parity using exact ply-1 dasAfter (d' != 16).
  {
    void *env = tr_env_create_v3(2, 0, 5, 29, 1, 0, 0.0F, 5, -1, 1.0F,
                                 static_cast<int>(tr_pilot::PilotInputMode::DasQt), 0, 555ULL);
    CHECK(env != nullptr);
    auto *impl = static_cast<tr_pilot::SelfPlayEnv *>(env);

    // Default initDasCharge is 16
    uint8_t curD[2] = {};
    CHECK(tr_env_get_das_charge(env, 2, curD) == 0);
    CHECK(curD[0] == 16U && curD[1] == 16U);

    // ABI boundary checks
    CHECK(tr_env_set_init_das(env, -1) == -1);
    CHECK(tr_env_set_init_das(env, 17) == -1);
    CHECK(tr_env_set_init_das(env, 10) == 0);
    CHECK(tr_env_reset_all(env, 555ULL, 1) == 0);
    CHECK(tr_env_get_das_charge(env, 2, curD) == 0);
    CHECK(curD[0] == 10U && curD[1] == 10U);
    CHECK(tr_env_set_init_das(env, 16) == 0);
    CHECK(tr_env_reset_all(env, 555ULL, 1) == 0);

    // Put game 0 on H4 shelf with well c1 and piece I at das=16 so picking the Tetris move
    // executes a QuickTap with MOVE_FLAG_QUICKTAP and dasAfter=0; put game 1 on H4 shelf c2
    // so picking the Tetris move executes a non-QT placement with dasAfter=16.
    for (int g = 0; g < 2; ++g) {
      const int w = (g == 0) ? 1 : 2;
      uint16_t r[das::BOARD_ROWS] = {};
      const uint16_t mask = static_cast<uint16_t>(das::FULL_ROW_MASK ^ das::colBitMask(w));
      for (int row = 16; row < 20; ++row) r[row] = mask;
      impl->games[static_cast<size_t>(g)].board = das::Board20::fromRows(r);
      impl->games[static_cast<size_t>(g)].curPiece = 0; // I piece
      impl->games[static_cast<size_t>(g)].dasCharge = 16;
    }

    constexpr int MAX_C1 = 2 * das::MAX_PLACEMENTS;
    int32_t off1[3] = {};
    std::vector<uint16_t> r1(static_cast<size_t>(MAX_C1) * 20);
    std::vector<uint8_t> p1(MAX_C1), t1(MAX_C1), hc1(MAX_C1), d1(MAX_C1), f1(MAX_C1);
    std::vector<int32_t> l1(MAX_C1), lv1(MAX_C1);
    std::vector<float> rw1(MAX_C1);
    const int tot1 = tr_env_expand_das(env, MAX_C1, off1, r1.data(), p1.data(), l1.data(),
                                       lv1.data(), rw1.data(), t1.data(), hc1.data(), d1.data(),
                                       f1.data());
    CHECK(tot1 >= 2);

    int32_t tetLocal[2] = {-1, -1};
    for (int g = 0; g < 2; ++g) {
      for (int i = off1[g]; i < off1[g + 1]; ++i) {
        if (l1[i] == 4) {
          tetLocal[g] = i - off1[g];
          break;
        }
      }
      CHECK(tetLocal[g] >= 0);
    }
    const int g0Cand = off1[0] + tetLocal[0];
    const int g1Cand = off1[1] + tetLocal[1];
    CHECK(d1[g0Cand] == 0U && (f1[g0Cand] & das::MOVE_FLAG_QUICKTAP) != 0U);
    CHECK(d1[g1Cand] == 16U);
    // Legacy tr_env_expand and tr_env_expand_2ply MUST reject DasQt envs
    CHECK(tr_env_expand(env, MAX_C1, off1, r1.data(), p1.data(), l1.data(), lv1.data(), rw1.data(),
                        t1.data(), hc1.data())
          == -1);
    {
      // Confirm MOVE_FLAG_WALL_CHARGE fires on a real wall-charge placement (empty board, vertical I
      // at col 9 with das=0 -> holds into right wall to recharge or H4 c2 well; verify at least one
      // candidate in game 0 or game 1 carries MOVE_FLAG_WALL_CHARGE).
      bool sawWallCharge = false;
      for (int i = off1[0]; i < off1[2]; ++i) {
        if ((f1[i] & das::MOVE_FLAG_WALL_CHARGE) != 0U) {
          CHECK(d1[i] == 16U);
          sawWallCharge = true;
        }
      }
      CHECK(sawWallCharge);
    }

    // Verify 2-ply uses EXACT ply-1 dasAfter (0 for game 0 vs 16 for game 1), and matches
    // tr_expand_boards_all7_das bit-for-bit!
    // Both ply-1 Tetris moves leave an empty board; game 0 has dasAfter=0 while game 1 has dasAfter=16.
    // On an empty board at L29, das=0 produces strictly fewer ply-2 placements than das=16!
    int32_t pg[2] = {0, 1};
    int32_t pc[2] = {tetLocal[0], tetLocal[1]};
    constexpr int MAX_C2 = 2 * 7 * das::MAX_PLACEMENTS;
    std::vector<int32_t> soA(15), soB(15);
    std::vector<uint16_t> rA(static_cast<size_t>(MAX_C2) * 20), rB(static_cast<size_t>(MAX_C2) * 20);
    std::vector<uint8_t> pA(MAX_C2), pB(MAX_C2), tA(MAX_C2), tB(MAX_C2), hcA(MAX_C2), hcB(MAX_C2),
        dA(MAX_C2), dB(MAX_C2);
    std::vector<int32_t> lA(MAX_C2), lB(MAX_C2), lvA(MAX_C2), lvB(MAX_C2);
    std::vector<float> rwA(MAX_C2), rwB(MAX_C2);

    const int nA = tr_env_expand_2ply_das(env, 2, pg, pc, MAX_C2, soA.data(), rA.data(), pA.data(),
                                          lA.data(), lvA.data(), rwA.data(), tA.data(), hcA.data(),
                                          dA.data());
    CHECK(tr_env_expand_2ply(env, 2, pg, pc, MAX_C2, soB.data(), rB.data(), pB.data(), lB.data(),
                             lvB.data(), rwB.data(), tB.data(), hcB.data())
          == -1);
    uint16_t parRows[2 * 20];
    int32_t parLines[2] = {l1[g0Cand], l1[g1Cand]};
    int32_t parLevel[2] = {lv1[g0Cand], lv1[g1Cand]};
    uint8_t parDas[2] = {d1[g0Cand], d1[g1Cand]};
    std::memcpy(parRows, r1.data() + static_cast<size_t>(g0Cand) * 20, 20 * sizeof(uint16_t));
    std::memcpy(parRows + 20, r1.data() + static_cast<size_t>(g1Cand) * 20, 20 * sizeof(uint16_t));
    const int nB = tr_expand_boards_all7_das(
        2, parRows, parLines, parLevel, parDas, 0, 29, 1, 0,
        static_cast<int>(tr_pilot::PilotInputMode::DasQt), 0, MAX_C2, soB.data(), rB.data(),
        pB.data(), lB.data(), lvB.data(), rwB.data(), tB.data(), hcB.data(), dB.data());
    CHECK(nA > 0 && nA == nB);
    const int cntG0 = soA[7] - soA[0];
    const int cntG1 = soA[14] - soA[7];
    CHECK(cntG0 > 0 && cntG1 > cntG0); // proves ply-2 used d'=0 vs d'=16 on identical empty boards!
    for (int i = 0; i <= 14; ++i) CHECK(soA[i] == soB[i]);
    for (int i = 0; i < nA; ++i) {
      CHECK(pA[i] == pB[i] && lA[i] == lB[i] && lvA[i] == lvB[i]);
      CHECK(rwA[i] == rwB[i] && tA[i] == tB[i] && hcA[i] == hcB[i] && dA[i] == dB[i]);
      CHECK(std::memcmp(rA.data() + static_cast<size_t>(i) * 20,
                        rB.data() + static_cast<size_t>(i) * 20, 20 * sizeof(uint16_t))
            == 0);
    }

    // Legacy tr_expand_boards_all7_ex2 must reject DasQt; tr_expand_boards_all7_das must reject das > 16
    CHECK(tr_expand_boards_all7_ex2(2, parRows, parLines, parLevel, 0, 29, 1, 0,
                                    static_cast<int>(tr_pilot::PilotInputMode::DasQt), 0, MAX_C2,
                                    soB.data(), rB.data(), pB.data(), lB.data(), lvB.data(),
                                    rwB.data(), tB.data(), hcB.data())
          == -1);
    uint8_t badDas[2] = {17, 16};
    CHECK(tr_expand_boards_all7_das(2, parRows, parLines, parLevel, badDas, 0, 29, 1, 0,
                                    static_cast<int>(tr_pilot::PilotInputMode::DasQt), 0, MAX_C2,
                                    soB.data(), rB.data(), pB.data(), lB.data(), lvB.data(),
                                    rwB.data(), tB.data(), hcB.data(), dB.data())
          == -1);

    // Step and confirm dasCharge updates to 0 (game 0) and 16 (game 1), and EpisodeDasStats records it.
    tr_pilot::EpisodeSummary sums[2] = {};
    tr_pilot::EpisodeDasStats dstats[2] = {};
    CHECK(tr_env_step_ex(env, 2, tetLocal, 1, sums, dstats) == 0);
    CHECK(tr_env_get_das_charge(env, 2, curD) == 0);
    CHECK(curD[0] == 0U && curD[1] == 16U);
    CHECK(impl->games[0].qtMoves == 1 && impl->games[0].lowDasMoves == 1 &&
          impl->games[0].incomingDasSum == 16);
    CHECK(impl->games[1].qtMoves == 0 && impl->games[1].lowDasMoves == 0 &&
          impl->games[1].incomingDasSum == 16);

    // Finish remaining 4 pieces to hit maxPieces=5 and verify EpisodeDasStats output + auto-reset to das=16
    int totalDone = 0;
    bool sawG0Stats = false;
    for (int st = 0; st < 4; ++st) {
      const int tStep = tr_env_expand_das(env, MAX_C1, off1, r1.data(), p1.data(), l1.data(),
                                          lv1.data(), rw1.data(), t1.data(), hc1.data(), d1.data(),
                                          f1.data());
      CHECK(tStep >= 2);
      int32_t ch[2] = {0, 0};
      const int nd = tr_env_step_ex(env, 2, ch, 1, sums, dstats);
      CHECK(nd >= 0);
      for (int i = 0; i < nd; ++i) {
        CHECK(sums[i].gameIdx == dstats[i].gameIdx);
        if (dstats[i].gameIdx == 0) {
          CHECK(dstats[i].qtMoves >= 1);
          CHECK(dstats[i].lowDasMoves >= 1);
          CHECK(dstats[i].incomingDasSum >= 16);
          sawG0Stats = true;
        }
      }
      totalDone += nd;
    }
    CHECK(totalDone == 2 && sawG0Stats);
    CHECK(tr_env_get_das_charge(env, 2, curD) == 0);
    CHECK(curD[0] == 16U && curD[1] == 16U); // auto-reset restored initDasCharge = 16
    tr_env_destroy(env);
  }

  // 5) Exact dedup invariants of tr_dedup_boards_das: identical (rows, lines, level) with
  //    different das MUST stay distinct; identical (rows, lines, level, das) MUST collapse.
  {
    constexpr int D = 6;
    uint16_t dRows[D * 20] = {};
    int32_t dLines[D] = {10, 10, 10, 10, 10, 10};
    int32_t dLevel[D] = {29, 29, 29, 29, 29, 29};
    uint8_t dDas[D] = {16, 16, 0, 10, 0, 16};
    dRows[0 * 20 + 19] = 0x3FE;
    dRows[1 * 20 + 19] = 0x3FE; // dup of 0 (das=16)
    dRows[2 * 20 + 19] = 0x3FE; // same board, das=0 -> distinct
    dRows[3 * 20 + 19] = 0x3FE; // same board, das=10 -> distinct
    dRows[4 * 20 + 19] = 0x3FE; // dup of 2 (das=0)
    dRows[5 * 20 + 19] = 0x1FF; // different board, das=16 -> distinct
    int32_t uniqIdx[D] = {}, invMap[D] = {};
    const int nU = tr_dedup_boards_das(D, dRows, dLines, dLevel, dDas, uniqIdx, invMap);
    CHECK(nU == 4);
    CHECK(invMap[0] == invMap[1] && invMap[2] == invMap[4]);
    CHECK(invMap[0] != invMap[2] && invMap[0] != invMap[3] && invMap[2] != invMap[3] &&
          invMap[0] != invMap[5]);
    for (int i = 0; i < D; ++i) {
      const int ref = uniqIdx[invMap[i]];
      CHECK(dDas[ref] == dDas[i] && dLines[ref] == dLines[i] && dLevel[ref] == dLevel[i]);
      CHECK(std::memcmp(dRows + static_cast<size_t>(ref) * 20, dRows + static_cast<size_t>(i) * 20,
                        20 * sizeof(uint16_t))
            == 0);
    }
    CHECK(tr_dedup_boards_das(0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr) == 0);
    CHECK(tr_dedup_boards_das(1, dRows, dLines, dLevel, nullptr, uniqIdx, invMap) == -1);
  }

  // 6) Verify seed_well_range = 2..8 with seed_max_h = 5 under DAS+QT at Level 29 (das = 16):
  //    zero dead starts across all 7 pieces and 100% playable vertical-I into the seeded well.
  {
    constexpr int N = 2800;
    void *env = tr_env_create_v3(N, 0, 200, 29, 1, 0, 1.0F, 5, -1, 1.0F,
                                 static_cast<int>(tr_pilot::PilotInputMode::DasQt), 0, 20261227ULL);
    CHECK(env != nullptr);
    CHECK(tr_env_set_seed_well_range(env, 2, 8) == 0);
    CHECK(tr_env_reset_all(env, 20261227ULL, 0) == 0);
    auto *impl = static_cast<tr_pilot::SelfPlayEnv *>(env);
    const auto &tables29 = tr_pilot::getDasQtTables(das::GRAVITY_L29);
    int wellHits[das::BOARD_WIDTH] = {};
    for (int g = 0; g < N; ++g) {
      const auto &gs = impl->games[static_cast<size_t>(g)];
      CHECK(gs.wasSeeded && gs.dasCharge == 16 && gs.board.numHoles == 0U);
      int wellCol = -1;
      int zeroCnt = 0;
      for (int c = 0; c < das::BOARD_WIDTH; ++c) {
        if (gs.board.surface[c] == 0) {
          ++zeroCnt;
          wellCol = c;
        }
      }
      CHECK(zeroCnt == 1 && wellCol >= 2 && wellCol <= 8);
      if (wellCol >= 0 && wellCol < das::BOARD_WIDTH) wellHits[wellCol] += 1;
      for (int p = 0; p < das::NUM_PIECES; ++p) {
        CHECK(tr_pilot::hasAnyLegalMoveDasQt(gs.board, p, das::GRAVITY_L29, 16));
      }
      das::DasMoveList iMl;
      tables29.searchMoves(gs.board, 0, das::DasStartState::spawn(0, 16), iMl);
      bool canDropI = false;
      for (int k = 0; k < iMl.count; ++k) {
        if (iMl.data[k].rot == 1 && (static_cast<int>(iMl.data[k].x) + 2) == wellCol) {
          canDropI = true;
          break;
        }
      }
      CHECK(canDropI);
    }
    for (int c = 2; c <= 8; ++c) {
      CHECK(wellHits[c] >= 300 && wellHits[c] <= 500);
    }
    tr_env_destroy(env);
  }
}

void testLevel26BaseLines200AndStartPoolDas() {
  // 1) Level 26 + base_lines=200 validation and authentic NES progression (200..233).
  CHECK(tr_pilot::isSupportedStartLevel(26));
  CHECK(tr_pilot::isValidBaseLines(26, false, 200));
  CHECK(!tr_pilot::isValidBaseLines(26, false, 0));
  CHECK(!tr_pilot::isValidBaseLines(26, false, 130));
  CHECK(tr_pilot::isValidBaseLines(26, true, 0));
  CHECK(!tr_pilot::isValidBaseLines(26, true, 200));
  CHECK(tr_pilot::levelForLines(26, false, 200, 0) == 26);
  CHECK(tr_pilot::levelForLines(26, false, 200, 9) == 26);
  CHECK(tr_pilot::levelForLines(26, false, 200, 10) == 27);
  CHECK(tr_pilot::levelForLines(26, false, 200, 19) == 27);
  CHECK(tr_pilot::levelForLines(26, false, 200, 20) == 28);
  CHECK(tr_pilot::levelForLines(26, false, 200, 29) == 28);
  CHECK(tr_pilot::levelForLines(26, false, 200, 30) == 29);
  CHECK(tr_pilot::levelForLines(26, false, 200, 33) == 29);

  // Reject invalid (startLevel=26, fixed=0, baseLines=0)
  CHECK(tr_env_create_v3(2, 30, 200, 26, 0, 0, 0.0F, 5, -1, 1.0F,
                         static_cast<int>(tr_pilot::PilotInputMode::DasQt), 1, 1ULL)
        == nullptr);

  // 2) Authentic 229 -> 233 crossing Tetris at Level 29 score (36,000) under DasQt
  void *env26 = tr_env_create_v3(1, 30, 200, 26, 0, 200, 0.0F, 5, -1, 1.0F,
                                 static_cast<int>(tr_pilot::PilotInputMode::DasQt), 1, 2629ULL);
  CHECK(env26 != nullptr);
  uint16_t wellRows[das::BOARD_ROWS] = {};
  for (int r = 16; r < 20; ++r) {
    wellRows[r] = static_cast<uint16_t>(das::FULL_ROW_MASK ^ (1U << (9 - 2))); // c2 H4 well
  }
  const int32_t inL = 29;
  const int32_t inLv = 28;
  const uint8_t inPrev = 1; // O -> force I piece after reset
  const uint8_t inDas = 10;
  tr_pilot::EpisodeSummary imm[1] = {};
  CHECK(tr_env_reset_from_boards_das(env26, 1, 123ULL, wellRows, &inL, &inLv, &inPrev, &inDas, imm)
        == 0);
  uint8_t curDas[1] = {99};
  CHECK(tr_env_get_das_charge(env26, 1, curDas) == 0 && curDas[0] == 10);
  // Set curPiece directly to I (0) to verify exact 229 -> 233 Tetris crossing at L29 score = 36,000.
  static_cast<tr_pilot::SelfPlayEnv *>(env26)->games[0].curPiece = 0;
  int32_t offs[2] = {};
  uint16_t outRows[das::MAX_PLACEMENTS * das::BOARD_ROWS] = {};
  uint8_t outPiece[das::MAX_PLACEMENTS] = {}, outTerm[das::MAX_PLACEMENTS] = {},
          outHit[das::MAX_PLACEMENTS] = {}, outDas[das::MAX_PLACEMENTS] = {},
          outFlags[das::MAX_PLACEMENTS] = {};
  int32_t outLines[das::MAX_PLACEMENTS] = {}, outLevel[das::MAX_PLACEMENTS] = {};
  float outRew[das::MAX_PLACEMENTS] = {};
  const int tot = tr_env_expand_das(env26, das::MAX_PLACEMENTS, offs, outRows, outPiece, outLines,
                                    outLevel, outRew, outTerm, outHit, outDas, outFlags);
  CHECK(tot > 0);
  bool foundCrossingTetris = false;
  for (int i = 0; i < tot; ++i) {
    if (outLines[i] == 33) {
      CHECK(outLevel[i] == 29);
      CHECK(std::fabs(outRew[i] - 36000.0F) < 1e-3F);
      CHECK(outHit[i] == 1U && outTerm[i] == 1U);
      foundCrossingTetris = true;
    }
  }
  CHECK(foundCrossingTetris);
  // Reject invalid das=17 and nullptr in_das in reset_from_boards_das
  const uint8_t badDas = 17;
  CHECK(tr_env_reset_from_boards_das(env26, 1, 123ULL, wellRows, &inL, &inLv, &inPrev, &badDas, imm)
        == -1);
  CHECK(tr_env_reset_from_boards_das(env26, 1, 123ULL, wellRows, &inL, &inLv, &inPrev, nullptr, imm)
        == -1);

  // 3) StartPoolEntry custom das in finite-horizon L26 (lines in 0..29) and stationary L29 (lines==0)
  uint16_t poolRows[3 * das::BOARD_ROWS] = {};
  int32_t poolLines26[3] = {0, 12, 24};
  uint8_t poolPrev[3] = {0, 3, 0xFF};
  uint8_t poolDas[3] = {0, 10, 16};
  uint8_t badPoolDas[3] = {0, 17, 16};
  CHECK(tr_env_set_start_pool_das(env26, 1.0F, 3, poolRows, poolLines26, poolPrev, badPoolDas) == -1);
  CHECK(tr_env_set_start_pool_das(env26, 1.0F, 3, poolRows, poolLines26, poolPrev, nullptr) == -1);
  CHECK(tr_env_set_start_pool_das(env26, 1.0F, 3, poolRows, poolLines26, poolPrev, poolDas) == 0);
  CHECK(tr_env_reset_all(env26, 2601ULL, 0) == 0);
  CHECK(tr_env_get_das_charge(env26, 1, curDas) == 0
        && (curDas[0] == 0 || curDas[0] == 10 || curDas[0] == 16));
  tr_env_destroy(env26);

  void *env29 = tr_env_create_v3(64, 0, 200, 29, 1, 0, 0.0F, 5, -1, 1.0F,
                                 static_cast<int>(tr_pilot::PilotInputMode::DasQt), 0, 2900ULL);
  CHECK(env29 != nullptr);
  int32_t badStatLines[3] = {0, 1, 0};
  int32_t okStatLines[3] = {0, 0, 0};
  CHECK(tr_env_set_start_pool_das(env29, 1.0F, 3, poolRows, badStatLines, poolPrev, poolDas) == -1);
  CHECK(tr_env_set_start_pool_das(env29, 1.0F, 3, poolRows, okStatLines, poolPrev, poolDas) == 0);
  CHECK(tr_env_reset_all(env29, 2901ULL, 0) == 0);
  uint8_t gotDas[64] = {};
  CHECK(tr_env_get_das_charge(env29, 64, gotDas) == 0);
  int cnt0 = 0, cnt10 = 0, cnt16 = 0;
  for (int g = 0; g < 64; ++g) {
    CHECK(gotDas[g] == 0 || gotDas[g] == 10 || gotDas[g] == 16);
    if (gotDas[g] == 0) ++cnt0;
    if (gotDas[g] == 10) ++cnt10;
    if (gotDas[g] == 16) ++cnt16;
  }
  CHECK(cnt0 > 5 && cnt10 > 5 && cnt16 > 5);
  // Clearing pool with non-null pool_das must fail; clearing with null succeeds
  CHECK(tr_env_set_start_pool_das(env29, 0.0F, 0, nullptr, nullptr, nullptr, poolDas) == -1);
  CHECK(tr_env_set_start_pool_das(env29, 0.0F, 0, nullptr, nullptr, nullptr, nullptr) == 0);
  // Backwards-compatible tr_env_set_start_pool honors initDasCharge (default 16, or custom via tr_env_set_init_das)
  CHECK(tr_env_set_init_das(env29, 10) == 0);
  CHECK(tr_env_set_start_pool(env29, 1.0F, 3, poolRows, okStatLines, poolPrev) == 0);
  CHECK(tr_env_reset_all(env29, 2902ULL, 0) == 0);
  CHECK(tr_env_get_das_charge(env29, 64, gotDas) == 0);
  for (int g = 0; g < 64; ++g) {
    CHECK(gotDas[g] == 10);
  }
  tr_env_destroy(env29);

  // Periodic env rejects pool_das != nullptr, pool_das == nullptr on _das, and in_das on _das
  void *env10 = tr_env_create_v3(1, 30, 200, 26, 0, 200, 0.0F, 5, -1, 1.0F,
                                 static_cast<int>(tr_pilot::PilotInputMode::Hz10), 1, 10ULL);
  CHECK(env10 != nullptr);
  CHECK(tr_env_set_start_pool_das(env10, 1.0F, 3, poolRows, poolLines26, poolPrev, poolDas) == -1);
  CHECK(tr_env_set_start_pool_das(env10, 1.0F, 3, poolRows, poolLines26, poolPrev, nullptr) == -1);
  CHECK(tr_env_reset_from_boards_das(env10, 1, 123ULL, wellRows, &inL, &inLv, &inPrev, &inDas, imm)
        == -1);
  CHECK(tr_env_reset_from_boards_das(env10, 1, 123ULL, wellRows, &inL, &inLv, &inPrev, nullptr, imm)
        == -1);
  tr_env_destroy(env10);
}

void testDasQtRt18PlanScoringAndStep() {
  // 1) Create a DasQtRt18 L19 environment and verify expand + score_rt_plans + step_rt parity
  //    against a direct DasRtMoveTables::searchRt reference, plus fail-fast mode guards.
  constexpr int N = 4;
  void *env = tr_env_create_v3(N, 100, 200, 19, 1, 0, 0.0F, 5, -1, 1.0F,
                               static_cast<int>(tr_pilot::PilotInputMode::DasQtRt18), 1, 1819ULL);
  CHECK(env != nullptr);
  auto *impl = static_cast<tr_pilot::SelfPlayEnv *>(env);

  constexpr int MAX_C = N * das::MAX_PLACEMENTS;
  constexpr int MAX_P = N * tr_pilot::MAX_RT_PLANS_PER_GAME;
  int32_t off[N + 1] = {};
  std::vector<uint16_t> rows(static_cast<size_t>(MAX_C) * 20);
  std::vector<uint8_t> piece(MAX_C), term(MAX_C), hit(MAX_C), dasA(MAX_C), flags(MAX_C);
  std::vector<int32_t> lines(MAX_C), level(MAX_C);
  std::vector<float> rew(MAX_C);
  int32_t planOff[N + 1] = {};
  std::vector<float> planQ(MAX_P, 0.0F);
  int32_t chPlan[N] = {};
  int32_t chCand[N] = {};
  tr_pilot::EpisodeSummary sums[N] = {};
  tr_pilot::EpisodeDasStats dstats[N] = {};

  const int tot = tr_env_expand_das(env, MAX_C, off, rows.data(), piece.data(), lines.data(),
                                    level.data(), rew.data(), term.data(), hit.data(), dasA.data(),
                                    flags.data());
  CHECK(tot > N);

  // Fail-fast guards: step_rt before scoring must fail; legacy step_ex must fail on DasQtRt18
  CHECK(tr_env_step_rt(env, N, chPlan, 0, sums, dstats, chCand) == -1);
  CHECK(tr_env_step_ex(env, N, chPlan, 0, sums, dstats) == -1);
  CHECK(tr_env_expand(env, MAX_C, off, rows.data(), piece.data(), lines.data(), level.data(),
                      rew.data(), term.data(), hit.data())
        == -1);

  // Deterministic synthetic 7-head values v_all7[c, np] = 1.0 + 0.01*c + 0.1*np
  std::vector<float> vAll7(static_cast<size_t>(tot) * das::NUM_PIECES, 0.0F);
  for (int c = 0; c < tot; ++c) {
    for (int np = 0; np < das::NUM_PIECES; ++np) {
      vAll7[static_cast<size_t>(c) * das::NUM_PIECES + static_cast<size_t>(np)] =
          1.0F + 0.01F * static_cast<float>(c % 37) + 0.1F * static_cast<float>(np);
    }
  }
  const int totPlans =
      tr_env_score_rt_plans(env, tot, vAll7.data(), 24000.0F, 0, MAX_P, planOff, planQ.data());
  CHECK(totPlans >= N);

  // Verify exact plan count and exact expected Q for game 0 vs direct searchRt reference
  das::DasRtSearchResult refRes;
  das::RtSearchScratch refScratch;
  const auto &g0 = impl->games[0];
  tr_pilot::getDasQtRt18Tables(das::GRAVITY_L19)
      .searchRt(g0.board, g0.curPiece, g0.dasCharge, refRes, &refScratch);
  int refPlans = refRes.numEarlyMoves;
  for (int a = 0; a < refRes.numAdjStates; ++a) {
    if (refRes.adjMoveOffset[a + 1] > refRes.adjMoveOffset[a]) {
      ++refPlans;
    }
  }
  CHECK((planOff[1] - planOff[0]) == refPlans);
  // Check a multi-edge adjustment plan (end - beg > 1) Q matches manual weighted sum over bestC per nextPiece
  {
    const auto &gs0 = impl->games[0];
    int multiPlan = -1;
    for (int p = 0; p < (planOff[1] - planOff[0]); ++p) {
      if ((gs0.rtPlanOffsets[static_cast<size_t>(p + 1)] - gs0.rtPlanOffsets[static_cast<size_t>(p)]) > 1U) {
        multiPlan = p;
        break;
      }
    }
    CHECK(multiPlan >= 0);
    const uint16_t beg = gs0.rtPlanOffsets[static_cast<size_t>(multiPlan)];
    const uint16_t end = gs0.rtPlanOffsets[static_cast<size_t>(multiPlan + 1)];
    double refQ = 0.0;
    for (int np = 0; np < das::NUM_PIECES; ++np) {
      float best = -1e9F;
      for (uint16_t j = beg; j < end; ++j) {
        const int cidx = static_cast<int>(gs0.rtPlanEdgeCands[j]);
        const float qv = rew[cidx] / 24000.0F
                         + vAll7[static_cast<size_t>(cidx) * das::NUM_PIECES + np];
        if (qv > best) {
          best = qv;
        }
      }
      refQ += (static_cast<double>(das::NES_TRANSITION_NUM[gs0.curPiece][np]) / 64.0) * best;
    }
    CHECK(std::abs(static_cast<double>(planQ[multiPlan]) - refQ) < 1e-5);
  }

  // Error guards: NaN in vAll7 must fail without mutating state; reset_from_boards_das must clear RT plans
  {
    std::vector<float> badV = vAll7;
    badV[0] = std::numeric_limits<float>::quiet_NaN();
    CHECK(tr_env_score_rt_plans(env, tot, badV.data(), 24000.0F, 0, MAX_P, planOff, planQ.data())
          == -1);
    uint16_t zRows[N * 20] = {};
    int32_t zL[N] = {}, zLv[N] = {19, 19, 19, 19};
    uint8_t zPrev[N] = {0, 1, 2, 3}, zDas[N] = {16, 16, 16, 16};
    CHECK(tr_env_reset_from_boards_das(env, N, 777ULL, zRows, zL, zLv, zPrev, zDas, sums) == 0);
    CHECK(tr_env_step_rt(env, N, chPlan, 0, sums, dstats, chCand) == -1);
  }

  // Pick greedy plan for each game and run 15 steps cleanly with auto_reset=1
  for (int step = 0; step < 15; ++step) {
    const int t = tr_env_expand_das(env, MAX_C, off, rows.data(), piece.data(), lines.data(),
                                    level.data(), rew.data(), term.data(), hit.data(), dasA.data(),
                                    flags.data());
    CHECK(t > 0);
    std::vector<float> v7(static_cast<size_t>(t) * das::NUM_PIECES, 2.0F);
    const int tpCnt =
        tr_env_score_rt_plans(env, t, v7.data(), 24000.0F, 1, MAX_P, planOff, planQ.data());
    CHECK(tpCnt >= N);
    for (int g = 0; g < N; ++g) {
      int bestP = 0;
      float bestV = -1e9F;
      for (int p = 0; p < planOff[g + 1] - planOff[g]; ++p) {
        if (planQ[planOff[g] + p] > bestV) {
          bestV = planQ[planOff[g] + p];
          bestP = p;
        }
      }
      chPlan[g] = bestP;
    }
    const int nd = tr_env_step_rt(env, N, chPlan, 1, sums, dstats, chCand);
    CHECK(nd >= 0);
    for (int g = 0; g < N; ++g) {
      CHECK(chCand[g] >= 0 && chCand[g] < (off[g + 1] - off[g]));
    }
  }
  // Verify tr_env_step_rt_with_overrides rejects invalid overrides without mutating state,
  // supports nullptr fallback, executes exact afterRows for overridden candidates, and skips done slots.
  {
    const int t = tr_env_expand_das(env, MAX_C, off, rows.data(), piece.data(), lines.data(),
                                    level.data(), rew.data(), term.data(), hit.data(), dasA.data(),
                                    flags.data());
    CHECK(t > 0);
    std::vector<float> v7(static_cast<size_t>(t) * das::NUM_PIECES, 1.0F);
    const int tpCnt =
        tr_env_score_rt_plans(env, t, v7.data(), 24000.0F, 1, MAX_P, planOff, planQ.data());
    CHECK(tpCnt >= N);
    for (int g = 0; g < N; ++g) {
      chPlan[g] = 0;
    }
    auto *se = static_cast<tr_pilot::SelfPlayEnv *>(env);
    const auto boardSnap = se->games[0].board;
    const int linesSnap = se->games[0].lines;
    const int levelSnap = se->games[0].level;
    const int piecesSnap = se->games[0].pieces;

    int32_t badOv[N] = {};
    badOv[0] = off[1] - off[0];
    for (int g = 1; g < N; ++g) {
      badOv[g] = -1;
    }
    CHECK(tr_env_step_rt_with_overrides(env, N, chPlan, badOv, 1, sums, dstats, chCand) == -1);
    badOv[0] = -2;
    CHECK(tr_env_step_rt_with_overrides(env, N, chPlan, badOv, 1, sums, dstats, chCand) == -1);
    constexpr size_t kRowBytes = das::BOARD_ROWS * sizeof(uint16_t);
    CHECK(std::memcmp(se->games[0].board.rows(), boardSnap.rows(), kRowBytes) == 0);
    CHECK(se->games[0].lines == linesSnap);
    CHECK(se->games[0].level == levelSnap);
    CHECK(se->games[0].pieces == piecesSnap);

    // Pick a candidate whose afterRows differs from candidate 0 (non-vacuous override check).
    int32_t pickOv = 0;
    for (int c = 1; c < (off[1] - off[0]); ++c) {
      if (std::memcmp(se->games[0].cands[static_cast<size_t>(c)].afterRows,
                      se->games[0].cands[0].afterRows, kRowBytes)
          != 0) {
        pickOv = c;
        break;
      }
    }
    uint16_t expAfter[das::BOARD_ROWS] = {};
    std::memcpy(expAfter, se->games[0].cands[static_cast<size_t>(pickOv)].afterRows, kRowBytes);
    int32_t ov[N] = {};
    ov[0] = pickOv;
    for (int g = 1; g < N; ++g) {
      ov[g] = -1;
    }
    const int ndOv = tr_env_step_rt_with_overrides(env, N, chPlan, ov, 1, sums, dstats, chCand);
    CHECK(ndOv >= 0);
    CHECK(chCand[0] == ov[0]);
    CHECK(std::memcmp(se->games[0].board.rows(), expAfter, kRowBytes) == 0);
    for (int g = 1; g < N; ++g) {
      CHECK(chCand[g] >= 0 && chCand[g] < (off[g + 1] - off[g]));
    }

    // Verify nullptr override fallback and done-game skipping.
    uint8_t doneMask[N] = {};
    doneMask[0] = 1U;
    CHECK(tr_env_mark_done(env, N, doneMask) == 1);
    const int t2 = tr_env_expand_das(env, MAX_C, off, rows.data(), piece.data(), lines.data(),
                                     level.data(), rew.data(), term.data(), hit.data(), dasA.data(),
                                     flags.data());
    CHECK(t2 > 0);
    std::vector<float> v72(static_cast<size_t>(t2) * das::NUM_PIECES, 1.0F);
    CHECK(tr_env_score_rt_plans(env, t2, v72.data(), 24000.0F, 1, MAX_P, planOff, planQ.data())
          >= N - 1);
    const int ndNull =
        tr_env_step_rt_with_overrides(env, N, chPlan, nullptr, 0, sums, dstats, chCand);
    CHECK(ndNull >= 0);
    CHECK(chCand[0] == 0);
  }
  tr_env_destroy(env);
}

} // namespace

int main() {
  testSeededZeroHoleInvariantsAndSymmetry();
  testAnyPieceHasLegalMoveFastPathParity();
  testFindUniqueDeepWellCol();
  testLineCapAndPieceCapAndBoltzmann();
  testAbiBoundaryGuards();
  testVanillaAndSeededRollout();
  testLevel18And19Scoring();
  testTargetedWellBoardsAndScaffoldDiscount();
  testNextPieceSummaryAndBoardStatsAnd2Ply();
  testExpandBoardsAll7AndDedup();
  testHz12AndStationaryUncappedMode();
  testRandomSeedWellRangeMode();
  testDasQtMoveGenParityAndPropagation();
  testLevel26BaseLines200AndStartPoolDas();
  testDasQtRt18PlanScoringAndStep();
  if (gFailures != 0) {
    std::fprintf(stderr, "selfplay_env_test FAILED (%d failures)\n", gFailures);
    return 1;
  }
  std::printf("selfplay_env_test PASSED\n");
  return 0;
}
