// nnb_playout_labeler.cpp — Phase 2 tool: playout-based value labels for stationary NNB (L18/L19)
//
// TB-FREE by construction: the frozen tablebase is never opened, never read, never
// consulted — not for values, not for structure, not for board sources. All inputs are
// the existing NN (walker policy, horizon bootstrap, level/rngMode), unlabeled state
// sets (board sources), the Dig Suite, and CLI structural flags (γ, discount mode).
// This is the pilot's illustrative core: the label pipeline heals the warp using only
// playouts + the improving net. TB-based diagnostics (residual tables) live in the
// separate join tool `nnb_label_residual.cpp`.
//
// This is the Phase 2 labeling tool — it produces the training signal that tests
// whether reality-anchored playout labels fix the warp (H>10/holed boards valued
// as near-dead by the frozen TB).
//
// Frozen-TB isolation (S7/S8, tightened): the TB is excluded from the label's tail (S7:
// NN π-mean bootstrap) and from the walk's decisions (S8: NN-only walker) — after k rounds
// the NN is wiser than the frozen TB on the warped region, and both the policy and the
// bootstrap must consume the improving estimates or the warp persists. This tool now takes
// that to its logical end: it never opens the TB at all. Structural parameters (γ, discount
// mode) are CLI flags; level and rngMode come from the NN's own header; board sources are
// unlabeled state sets + the Dig Suite.
//
// Units: labels are γ-discounted Tetris-equivalents (Teq) — the TB's own units
// (SRTBN002, rewardMode = NormTetris). 1.0 Teq = one Tetris = 4 lines, level-independent.
// Residual = playout return − TB value, unit-comparable with no conversion.
// NES points are reported alongside as a secondary human-readable metric only.
//
// Build (repo root):
//   clang++ -O3 -march=native -std=c++17 -pthread -Wall -Wextra -Werror -I. -Isrc \
//     experimental/das_tablebase/nnb_playout_labeler.cpp -o build/nnb_playout_labeler
//
// Example (gen-0 net = the frozen TB's own distilled net, per S4):
//   ./build/nnb_playout_labeler --nn=data/l19_nnb/dec1_19stat_nnb_g950_15m_r2.nn.bin \
//     --states=data/l19_nnb/dec1_19stat_nnb_g950_15m_r2.states.bin \
//     --dig-suite=data/l19_nnb/dec1_19stat_nnb_dig_suite_500.dig.bin \
//     --per-stratum=20 --m=350 --h=8 --threads=10

#include "board_key.hpp"
#include "core_20row.hpp"
#include "dig_benchmark_dataset_20row.hpp"
#include "nnb_search_20row.hpp"
#include "nnue_20row.hpp"
#include "tablebase_io_20row.hpp" // for das::detail::PersistentWorkerPool and the key-set
                                  // loader (keys only, never values); SRTB-magic files are
                                  // rejected in loadBoards, so no TB type is ever exercised

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace {

using das::Board20;
using das::BoardKey;

// ---------------- config ----------------

struct Config {
  std::string nnPath;
  std::string statesPath;
  std::string digSuitePath;
  std::string outPath = "nnb_playout_labels.tsv";
  long perStratum = 20;
  long m = 350;
  int h = 8;
  int threads = 1;
  double safetyMargin = 0.05; // production NNB harvest default
  double bootstrapScale =
      1.0; // multiplier on the horizon bootstrap read (gamma-change scaffolding)
  double epsilon = 0.0;
  double gamma = 0.950; // structural: the pilot's discount factor (was the TB's γ)
  das::DiscountMode discMode = das::DiscountMode::PerLine; // structural (was the TB's)
  std::string rankOutPath;    // rank-group TSV output (empty = rank pass disabled)
  int rankCands = 8;          // top-K candidates by the net's read (+ random off-top-K)
  long rankPlays = 100;       // playouts per candidate child
  bool rankSourceNet = false; // true = trueQ from the net's own reads (the rank-distill
                              // control: targets = the teacher's own contrasts, no playouts)
  uint64_t seed = 42;
};

// ---------------- strata ----------------

enum Stratum {
  S_CLEAN_LOW = 0,
  S_CLEAN_MID,
  S_CLEAN_TALL,
  S_ONE_HOLE,
  S_MULTI_HOLE,
  S_WRECK,
  S_DIG_SUITE,
  S_COUNT
};

const char *stratumName(int s) {
  static const char *k[S_COUNT] = {
      "clean_low(0h,H<=8)", "clean_mid(0h,H9-11)", "clean_tall(0h,H>=12)",
      "one_hole",           "multi_hole(2-3)",     "wreck(4+)",
      "dig_suite"};
  return k[s];
}

int stratumOf(const Board20 &b) {
  const int holes = b.numHoles;
  const int height =
      (b.topNonEmptyRow < das::BOARD_ROWS) ? (das::BOARD_ROWS - b.topNonEmptyRow) : 0;
  if (holes == 0) {
    if (height <= 8)
      return S_CLEAN_LOW;
    if (height <= 11)
      return S_CLEAN_MID;
    return S_CLEAN_TALL;
  }
  if (holes == 1)
    return S_ONE_HOLE;
  if (holes <= 3)
    return S_MULTI_HOLE;
  return S_WRECK;
}

// ---------------- helpers ----------------

// Starting line counter for stationary eval at a given level (L19 → line 130, L18 → 0).
static int stationaryEvalStartLines(int level) noexcept {
  return (level == 19) ? 130 : ((level == 29) ? 230 : 0);
}

// ---------------- board loading & sampling ----------------

struct BoardEntry {
  Board20 board;
  BoardKey key;
  int stratum;
  int prevPiece; // piece placed to reach this board — conditions the root-piece sample
                 // P(·|prev) and the residual tool's V_TB(b, prev) diagnostic join
  int rootPiece; // dealt piece at the root: >= 0 fixes it (Dig Suite records it);
                 // -1 = sample per trajectory from P(·|prevPiece)
};

static bool loadBoards(const Config &cfg, const das::TinyDasNet &nn,
                       std::vector<BoardEntry> boards[S_COUNT], std::string &err) {
  if (cfg.statesPath.empty()) {
    err = "No board source: --states is required (unlabeled state-set file);"
          " the labeler never reads the frozen TB";
    return false;
  }
  {
    // Enforce the TB-free claim structurally: --states must not be a frozen-TB file.
    std::ifstream probe(cfg.statesPath, std::ios::binary);
    char magic[8] = {};
    probe.read(magic, 8);
    if (std::memcmp(magic, "SRTB", 4) == 0) {
      err = "--states points at a frozen tablebase (SRTB magic) — the labeler never reads"
            " the TB, not even for board sources; pass an SRSTV state set instead";
      return false;
    }
  }
  std::vector<BoardKey> keys;
  if (!das::loadInputBoardKeysAnyFormat(cfg.statesPath, keys, &err))
    return false;
  std::mt19937_64 shuffler(cfg.seed);
  std::shuffle(keys.begin(), keys.end(), shuffler);

  // prevPiece sampling follows the TB's piece distribution (NES stationary marginal,
  // or uniform) so the (board, prev) label pair matches the TB's conditioning.
  static constexpr uint64_t PIECE_RNG_DOMAIN_XOR = 0xA5A5A5A5A5A5A5A5ULL; // decorrelates
  das::Rng pieceRng(cfg.seed ^ PIECE_RNG_DOMAIN_XOR);                     //  the two streams

  long got[S_COUNT] = {};
  for (const BoardKey &k : keys) {
    bool done = true;
    for (int s = 0; s < S_DIG_SUITE; ++s)
      done = done && (got[s] >= cfg.perStratum);
    if (done)
      break;
    uint16_t rows[das::BOARD_ROWS];
    if (!das::decodeAndValidateBoardKey(k, rows))
      continue;
    Board20 b = Board20::fromRows(rows);
    const int s = stratumOf(b);
    if (got[s] >= cfg.perStratum)
      continue;
    BoardEntry e;
    e.board = b;
    e.key = k;
    e.stratum = s;
    e.prevPiece = pieceRng.sampleOpeningPiece(nn.rngMode);
    e.rootPiece = -1;
    boards[s].push_back(e);
    ++got[s];
  }

  // Dig Suite boards: use loadDigDataset (SRDIG format, not readable by
  // loadInputBoardKeysAnyFormat).
  if (!cfg.digSuitePath.empty()) {
    das::DigDatasetHeaderV2 hdr;
    std::vector<das::DigState20> digStates;
    if (!das::loadDigDataset(cfg.digSuitePath, hdr, digStates, &err)) {
      err = "Failed to load Dig Suite: " + err;
      return false;
    }
    if (hdr.playMode != static_cast<uint32_t>(das::PlayMode::NoNextBox)) {
      err = "Dig Suite playMode mismatch (expected NoNextBox)";
      return false;
    }
    // The suite must match the labeling configuration (the NN's level/rngMode and the
    // CLI γ/discount mode), or labels would be computed under mismatched discounts,
    // levels, or piece distributions.
    const int level = static_cast<int>(nn.trainedLevel);
    if (hdr.level != static_cast<uint32_t>(level)) {
      err = "Dig Suite level mismatch (suite="
            + std::to_string(hdr.level)
            + ", nn="
            + std::to_string(level)
            + ")";
      return false;
    }
    if (hdr.gamma != cfg.gamma) {
      err = "Dig Suite gamma mismatch (suite="
            + std::to_string(hdr.gamma)
            + ", --gamma="
            + std::to_string(cfg.gamma)
            + ")";
      return false;
    }
    if (hdr.rngMode != static_cast<uint32_t>(nn.rngMode)) {
      err = "Dig Suite rngMode mismatch vs NN";
      return false;
    }
    if (hdr.discountMode != static_cast<uint32_t>(cfg.discMode)) {
      err = "Dig Suite discountMode mismatch vs --disc-mode";
      return false;
    }
    long dropped = 0;
    for (const auto &ds : digStates) {
      if (ds.lines != 0) {
        err = "Dig Suite contains non-stationary states (lines != 0)";
        return false;
      }
      if (ds.curPiece < 0 || ds.curPiece >= das::NUM_PIECES) {
        err = "Dig Suite state with out-of-range curPiece";
        return false;
      }
      Board20 b = Board20::fromRows(ds.rows);
      BoardEntry e;
      e.board = b;
      e.stratum = S_DIG_SUITE;
      e.prevPiece = static_cast<int>(ds.prevPiece); // -1 (opening): root is still fixed;
                                                    // the residual join skips the TB lookup
      e.rootPiece = static_cast<int>(ds.curPiece);  // the dealt piece IS part of the state
      if (das::encodeBoardKey(ds.rows, e.key)) {
        boards[S_DIG_SUITE].push_back(e);
      } else {
        ++dropped; // ≥ 10 empty cells below surface: not keyable
      }
    }
    if (dropped > 0) {
      printf("  Dig Suite: %ld boards loaded, %ld dropped (unkeyable rows)\n",
             static_cast<long>(boards[S_DIG_SUITE].size()), dropped);
    }
  }

  long total = 0;
  for (int s = 0; s < S_COUNT; ++s) {
    total += static_cast<long>(boards[s].size());
    if (s == S_DIG_SUITE) {
      printf("  stratum %-22s : %ld boards (all)\n", stratumName(s),
             static_cast<long>(boards[s].size()));
    } else {
      printf("  stratum %-22s : %ld boards (wanted %ld)\n", stratumName(s),
             static_cast<long>(boards[s].size()), cfg.perStratum);
    }
  }
  if (total == 0) {
    err = "No boards decoded";
    return false;
  }
  return true;
}

// ---------------- rank-pass data ----------------

struct RankCandRow {
  BoardKey rootKey;
  BoardKey childKey;
  int rootPiece; // the dealt piece at the decision (= the piece placed to reach the child)
  int candIdx;
  int lc;
  double trueQ; // reward + disc.f[lc] × mean child playout return (Teq)
  double se;
  long count;
};

// ---------------- γ-discounted playout with label accumulation ----------------

struct TrajResult {
  double discountedReturn = 0; // γ-discounted return in Teq (the TB's own units)
  int linesCleared = 0;
  int64_t rawScore = 0; // secondary metric: NES points
  bool survived = true;
};

// Walks one truncated γ-discounted playout under the greedy 1-ply NNB policy.
// Reward/discount convention matches the reference (dig_benchmark_20row.cpp:624-627):
// the full per-clear reward is applied at the pre-clear discount, then the discount
// is multiplied by disc.f[lc] (which folds in the PerLine step tie-break, or reduces
// to gamma per move for PerPiece discounting).
static TrajResult walkPlayout(const Board20 &board, int curPiece, int startLine, int h,
                              double epsilon, double gamma, das::DiscountMode discMode,
                              das::RngMode rngMode, const das::StepDiscountTable20 &disc,
                              const das::TinyDasNet &nn, double safetyMargin, double bootstrapScale,
                              das::PlacementList &pl, das::Rng &rng) {
  TrajResult res;
  das::HybridNnbOptions20 opts;
  opts.gateNonKeyToZero = true;
  opts.allOutPly2TopK = 0; // 1-ply for the pilot

  Board20 work = board;
  int placedPiece = curPiece;
  int lastPlaced = -1; // the piece just placed to reach `work` (valid after ≥ 1 placement)
  int linesSoFar = 0;
  const int gravity = nn.v3Gravity();
  int level = static_cast<int>(nn.trainedLevel); // main() guards: trainedLevel is 18 or 19
  double discount = 1.0;

  for (int t = 0; t < h; ++t) {
    // ε-greedy exploration: with probability epsilon, pick a random placement.
    das::HybridNnbChoice20 ch;
    if (epsilon > 0 && rng.nextUniform01() < epsilon) {
      // Enumerate placements and pick one uniformly at random.
      das::findPlacements10Hz(work, das::computeTuckSetupInfo(work), placedPiece, gravity, pl);
      if (pl.count == 0) {
        res.survived = false;
        break;
      }
      const auto &rp = pl.data[rng.nextU64() % static_cast<uint64_t>(pl.count)];
      uint16_t aRows[das::BOARD_ROWS];
      const uint8_t rlc = das::applyPlacement20(work, placedPiece, rp.rot, rp.x, rp.y, aRows);
      ch.hasMove = true;
      ch.linesCleared = rlc;
      ch.afterBoard = Board20::fromRows(aRows);
      ch.allOut = false; // exploration moves don't have full evaluation
    } else {
      // Walker policy (S8): NN-only by construction — the playouts measure the IMPROVING
      // policy, so the walk consults the current value estimates (the NN). The structural
      // discount parameters (γ, discMode) still shape the search's semantics.
      ch = das::chooseHybridNnbMove20(work, placedPiece, gravity, gamma, discMode,
                                      /*tb=*/nullptr, &nn, safetyMargin, pl, opts);
      if (!ch.hasMove) {
        res.survived = false;
        break;
      }
    }

    const int lc = ch.linesCleared;
    if (lc > 0) {
      // γ-discounted Teq reward: level-independent by NormTetris normalization.
      res.discountedReturn += discount * das::REWARD_NORM_TETRIS[lc];
      // NES points (secondary metric): production level formula takes the line count
      // BEFORE the clear plus the number of lines cleared.
      const int lvAfter = das::getLevelAfterLineClears20(level, startLine + linesSoFar, lc);
      res.rawScore += das::nesRawScore(lc, lvAfter);
      level = lvAfter;
      linesSoFar += lc;
      res.linesCleared += lc;
    }
    discount *= disc.f[lc];
    lastPlaced = placedPiece;
    work = ch.afterBoard;

    // Sample the next piece (conditioned on the piece just placed via the NES no-repeat RNG).
    placedPiece = static_cast<int>(rng.sampleNextPiece(rngMode, lastPlaced));
  }

  if (!res.survived || lastPlaced < 0)
    return res; // deaths contribute 0 after death

  // Bootstrap: γ^(total lines) × V̂(horizon board) — the NN's piece-agnostic π-mean read
  // (S6/S7). The bootstrap carries weight γ^(lines at horizon) ≈ 0.85–1.0 at h=6 (few lines
  // clear in 6 moves), so the tail must come from the thing being trained — a frozen-TB tail
  // would re-anchor every label to the TB's warped values and persist the warp (Principle 4).
  // The NN read takes raw rows, so unkeyable horizon boards need no special case.
  // Unclamped — a negative prediction is near-death signal, and clamping to 0 would
  // over-value exactly the boards whose warp we measure.
  float preds[das::NN_MAX_OUT_DIM];
  nn.evalAllOutputs(work.rows(), preds, nullptr);
  res.discountedReturn += discount * bootstrapScale * das::expectedValueFromRow(preds, rngMode);
  return res;
}

// ---------------- per-board statistics ----------------

struct BoardResult {
  BoardKey key;
  int stratum;
  int prevPiece;
  double meanDiscountedReturn = 0; // Teq
  double seDiscountedReturn = 0;   // Teq
  double meanLines = 0;
  double meanRawScore = 0; // NES points (secondary)
  double survivalPct = 0;
  long count = 0;
};

// ---------------- rank pass (Test 4) ----------------

// For one decision (root board + dealt piece): enumerate placements, thin to the top-K
// by the net's own read (+1 random off-top-K), then estimate each candidate's trueQ.
//   playout source: trueQ_i = reward_i + disc.f[lc_i] × mean of M′ playouts rooted at
//     (child_i, next piece ~ P(·|rootPiece)) — CRN-seeded so all candidates of the
//     decision share per-playout uniform streams (anti-repeat diverges only where the
//     placed pieces differ), making sibling DIFFERENCES — what the CE loss and the
//     chooser consume — far less noisy than independent estimates.
//   net source: trueQ_i = the net's own slot read (the rank-distill control: targets =
//     the teacher's own contrasts; no playouts).
// Emits one RankCandRow per selected candidate. Child value labels are emitted to the
// main TSV by the caller (playout source only).
static void rankPassForBoard(const BoardEntry &be, const Config &cfg, const das::TinyDasNet &nn,
                             const das::StepDiscountTable20 &disc, das::RngMode rngMode,
                             int startLine, das::PlacementList &pl, std::vector<RankCandRow> &out,
                             std::vector<BoardResult> &childValueRows) {
  const int gravity = nn.v3Gravity();
  // The decision's dealt piece: recorded for Dig Suite states, else drawn once
  // (deterministically from the board identity).
  const int rootPiece =
      (be.rootPiece >= 0)
          ? be.rootPiece
          : static_cast<int>(das::Rng(das::hashBoardKeyShard(be.key) ^ cfg.seed)
                                 .sampleNextPiece(rngMode, be.prevPiece)); // P(·|prev), on-policy

  das::findPlacements10Hz(be.board, das::computeTuckSetupInfo(be.board), rootPiece, gravity, pl);
  if (pl.count < 2)
    return; // no ranking signal

  struct Cand {
    das::CompactPlacement placement;
    Board20 child;
    int lc;
    double score; // net read used for thinning
    double trueQ = 0, se = 0, meanRet = 0;
    BoardKey key;
    bool keyable = false;
    long count = 0;
  };
  std::vector<Cand> cands;
  cands.reserve(static_cast<size_t>(pl.count));
  for (int m = 0; m < pl.count; ++m) {
    uint16_t aRows[das::BOARD_ROWS];
    const uint8_t lc = das::applyPlacement20(
        be.board, rootPiece, pl.data[static_cast<size_t>(m)].rot, pl.data[static_cast<size_t>(m)].x,
        pl.data[static_cast<size_t>(m)].y, aRows);
    // Unkeyable children (≥10 empty cells below surface) are excluded uniformly for BOTH
    // sources: their keys cannot round-trip through the rank TSV, and the trainer would
    // silently drop any group containing one.
    BoardKey k;
    if (!das::encodeBoardKey(aRows, k))
      continue;
    Cand c;
    c.placement = pl.data[static_cast<size_t>(m)];
    c.child = Board20::fromRows(aRows);
    c.lc = lc;
    c.key = k;
    c.keyable = true;
    double raw = 0, nonNeg = 0;
    nn.evalContinuationPair(aRows, rootPiece, raw, nonNeg, gravity);
    // Thin by the RAW slot read: matches the walker's all-out ordering (tb=nullptr) and
    // the trainer's ungated predQ — nonNeg would clamp negative reads into fake ties.
    c.score = raw;
    cands.push_back(c);
  }
  if (cands.size() < 2)
    return; // no ranking signal among keyable candidates

  // Thin: top-K by score + 1 random off-top-K (guards thinning bias).
  std::vector<size_t> order(cands.size());
  for (size_t i = 0; i < cands.size(); ++i)
    order[i] = i;
  std::sort(order.begin(), order.end(),
            [&](size_t a, size_t b) { return cands[a].score > cands[b].score; });
  das::Rng pickRng(das::hashBoardKeyShard(be.key) ^ (cfg.seed + 0x5EEDULL));
  std::vector<size_t> chosen;
  const int K = std::min<int>(cfg.rankCands, static_cast<int>(cands.size()));
  for (int i = 0; i < K && i < static_cast<int>(order.size()); ++i)
    chosen.push_back(order[static_cast<size_t>(i)]);
  if (static_cast<int>(order.size()) > K) {
    const size_t off =
        order[static_cast<size_t>(K)
              + pickRng.nextU64() % static_cast<uint64_t>(order.size() - static_cast<size_t>(K))];
    chosen.push_back(off);
  }

  // Estimate trueQ per chosen candidate.
  const uint64_t decisionSeed = das::hashBoardKeyShard(be.key) * 0x9E3779B97F4A7C15ULL
                                + static_cast<uint64_t>(rootPiece) * 31ULL;
  for (size_t ci : chosen) {
    Cand &c = cands[ci];
    if (cfg.rankSourceNet) {
      // The teacher's own contrast: the RAW slot read — bit-equivalent to the trainer's
      // predQ for non-dead-spawn children, so the control's targets are exactly the
      // teacher's ordering (a clamped nonNeg here would fake ties at 0).
      double raw = 0, nonNeg = 0;
      uint16_t aRows[das::BOARD_ROWS];
      std::memcpy(aRows, c.child.rows(), sizeof(uint16_t) * das::BOARD_ROWS);
      nn.evalContinuationPair(aRows, rootPiece, raw, nonNeg, gravity);
      c.trueQ = das::REWARD_NORM_TETRIS[c.lc] + disc.f[c.lc] * raw;
      c.se = 0;
      c.count = 0;
    } else {
      // CRN: the same per-playout seed for every candidate of this decision.
      double sum = 0, sumSq = 0;
      long deaths = 0;
      for (long p = 0; p < cfg.rankPlays; ++p) {
        das::Rng seqRng(decisionSeed + static_cast<uint64_t>(p) * 7919ULL);
        const int nextPiece = static_cast<int>(seqRng.sampleNextPiece(rngMode, rootPiece));
        auto r =
            walkPlayout(c.child, nextPiece, startLine, cfg.h, cfg.epsilon, cfg.gamma, cfg.discMode,
                        rngMode, disc, nn, cfg.safetyMargin, cfg.bootstrapScale, pl, seqRng);
        sum += r.discountedReturn;
        sumSq += r.discountedReturn * r.discountedReturn;
        if (!r.survived)
          ++deaths;
      }
      const double n = static_cast<double>(cfg.rankPlays);
      c.meanRet = sum / n;
      c.trueQ = das::REWARD_NORM_TETRIS[c.lc] + disc.f[c.lc] * c.meanRet;
      const double var = std::max(0.0, sumSq / n - c.meanRet * c.meanRet);
      c.se = std::sqrt(var / n);
      c.count = cfg.rankPlays;
      // Child value row for the main TSV (doubles as a value-training sample).
      BoardResult br;
      br.key = c.key;
      br.stratum = stratumOf(c.child); // the child's own stratum, not the root's
      br.prevPiece = rootPiece;
      br.meanDiscountedReturn = c.meanRet;
      br.seDiscountedReturn = c.se;
      br.meanLines = 0;
      br.meanRawScore = 0;
      br.survivalPct = 100.0 * (1.0 - static_cast<double>(deaths) / n);
      br.count = c.count;
      childValueRows.push_back(br);
    }
    RankCandRow row;
    row.rootKey = be.key;
    row.childKey = c.key;
    row.rootPiece = rootPiece;
    row.candIdx = static_cast<int>(ci);
    row.lc = c.lc;
    row.trueQ = c.trueQ;
    row.se = c.se;
    row.count = c.count;
    out.push_back(row);
  }
}

// ---------------- main labeling pass ----------------

static int runLabel(const Config &cfg, const das::TinyDasNet &nn,
                    const std::vector<BoardEntry> boards[S_COUNT]) {
  const int startLine = stationaryEvalStartLines(static_cast<int>(nn.trainedLevel));
  const das::StepDiscountTable20 disc = das::StepDiscountTable20::make(cfg.gamma, cfg.discMode);
  const das::RngMode rngMode = nn.rngMode;

  printf("## NNB Playout Labels (per-stratum=%ld, M=%ld, h=%d, ε=%.2f, margin=%.2f, γ=%.4f, "
         "disc=%s)\n\n",
         cfg.perStratum, cfg.m, cfg.h, cfg.epsilon, cfg.safetyMargin, cfg.gamma,
         das::discountModeName(cfg.discMode));

  // Flatten all boards into one work list, INTERLEAVING strata round-robin: the static
  // equal partition of runSubrange would otherwise hand each thread a near-pure stratum,
  // and per-trajectory cost spans ~1.8× clean→dig (BM-4) — the slowest chunk would set
  // wall time (~28% inflation at 100k boards). Interleaving blends costs per chunk.
  std::vector<BoardEntry> all;
  size_t total = 0;
  for (int s = 0; s < S_COUNT; ++s)
    total += boards[s].size();
  all.reserve(total);
  for (size_t idx = 0; all.size() < total; ++idx) {
    for (int s = 0; s < S_COUNT; ++s) {
      if (idx < boards[s].size())
        all.push_back(boards[s][idx]);
    }
  }

  std::vector<BoardResult> results(all.size());
  std::atomic<long> doneBoards{0};
  std::atomic<long> lastProgress{0};
  const auto labelT0 = std::chrono::steady_clock::now();
  const bool rankEnabled = !cfg.rankOutPath.empty();
  std::vector<std::vector<RankCandRow>> rankRows(rankEnabled ? all.size() : 0);
  std::vector<std::vector<BoardResult>> childValueRows(rankEnabled ? all.size() : 0);

  const int poolThreads = std::max(1, std::min(cfg.threads, 16));
  das::detail::PersistentWorkerPool pool(poolThreads);

  // Parallel over disjoint board subranges: each board is processed by exactly one
  // thread, writing only results[i] (no shared mutable state during the parallel phase).
  pool.runSubrange(0, all.size(), /*minParallelWork=*/2, [&](int, size_t begin, size_t end) {
    das::PlacementList pl;
    for (size_t i = begin; i < end; ++i) {
      const BoardEntry &be = all[i];

      BoardResult br;
      br.key = be.key;
      br.stratum = be.stratum;
      br.prevPiece = be.prevPiece;

      // Walk M playouts. Per-trajectory RNG: mixed with the board's key hash so
      // different boards never share piece/ε streams (S2: fresh RNG per trajectory).
      static constexpr uint64_t GOLDEN_RATIO_64 = 0x9E3779B97F4A7C15ULL; // hash avalanche
      static constexpr uint64_t TRAJ_STRIDE = 7919ULL;                   // per-trajectory stride
      const uint64_t boardSeed = das::hashBoardKeyShard(be.key) * GOLDEN_RATIO_64;
      std::vector<double> returns;
      returns.reserve(static_cast<size_t>(cfg.m));
      long deaths = 0;
      double sumLines = 0, sumRawScore = 0;
      for (long seq = 0; seq < cfg.m; ++seq) {
        das::Rng seqRng(cfg.seed + boardSeed + static_cast<uint64_t>(seq) * TRAJ_STRIDE);
        // Root piece: fixed for Dig Suite states (the dealt piece is part of the
        // recorded state); sampled from P(·|prev) for state-set boards, matching the
        // value function's next-piece distribution.
        const int cur = (be.rootPiece >= 0)
                            ? be.rootPiece
                            : static_cast<int>(seqRng.sampleNextPiece(rngMode, be.prevPiece));
        auto r = walkPlayout(be.board, cur, startLine, cfg.h, cfg.epsilon, cfg.gamma, cfg.discMode,
                             rngMode, disc, nn, cfg.safetyMargin, cfg.bootstrapScale, pl, seqRng);
        returns.push_back(r.discountedReturn);
        sumLines += r.linesCleared;
        sumRawScore += static_cast<double>(r.rawScore);
        if (!r.survived)
          ++deaths;
      }

      // Per-board stats.
      br.count = static_cast<long>(returns.size());
      double sum = 0, sumSq = 0;
      for (double v : returns) {
        sum += v;
        sumSq += v * v;
      }
      br.meanDiscountedReturn = sum / br.count;
      br.seDiscountedReturn =
          br.count > 1
              ? std::sqrt(std::max(0.0, sumSq / br.count
                                            - br.meanDiscountedReturn * br.meanDiscountedReturn)
                          / br.count)
              : 0;
      br.meanLines = sumLines / br.count;
      br.meanRawScore = sumRawScore / br.count;
      br.survivalPct = 100.0 * (1.0 - static_cast<double>(deaths) / br.count);
      results[i] = br;
      if (rankEnabled) {
        rankPassForBoard(be, cfg, nn, disc, rngMode, startLine, pl, rankRows[i], childValueRows[i]);
      }
      const long done = doneBoards.fetch_add(1, std::memory_order_relaxed) + 1;
      // stderr is unbuffered: live progress. Prints every 2,000 boards and at completion.
      if (done % 2000 == 0 || done == static_cast<long>(all.size())) {
        long last = lastProgress.load(std::memory_order_relaxed);
        if (done - last >= 2000 || done == static_cast<long>(all.size())) {
          if (lastProgress.compare_exchange_strong(last, done)) {
            const double sec =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - labelT0).count();
            const double eta =
                sec / static_cast<double>(done) * (static_cast<double>(all.size()) - done);
            fprintf(stderr, "  [progress] %ld/%zu boards (%.0f%%) — %.1fs elapsed, ETA %.0fs\n",
                    done, all.size(), 100.0 * done / static_cast<double>(all.size()), sec, eta);
          }
        }
      }
    }
  });

  // Sequential output phase (no races): per-board TSV rows + per-stratum aggregation.
  std::ofstream out(cfg.outPath);
  std::ofstream rankOut;
  if (rankEnabled) {
    rankOut.open(cfg.rankOutPath);
    if (!rankOut.is_open()) {
      fprintf(stderr, "Error: cannot open rank output file %s\n", cfg.rankOutPath.c_str());
      return 1;
    }
    rankOut << "group_key\troot_piece\tcand_idx\tchild_key\tplaced_piece\tlc\ttrueQ\tse\tcount\n";
  }
  if (!out.is_open()) {
    fprintf(stderr, "Error: cannot open output file %s\n", cfg.outPath.c_str());
    return 1;
  }
  out
      << "stratum\tboard_key\tprev_piece\tmean_return_teq\tse\tmean_lines"
      << "\tmean_raw_score\tsurvival_pct\tcount\n";
  // Provenance stamp (the residual join tool parses it to verify γ agreement).
  char gammaStamp[32];
  snprintf(gammaStamp, sizeof(gammaStamp), "%.17g", cfg.gamma); // exact double round-trip
  out
      << "# gamma="
      << gammaStamp
      << " disc="
      << das::discountModeName(cfg.discMode)
      << " level="
      << static_cast<unsigned>(nn.trainedLevel)
      << " h="
      << cfg.h
      << " m="
      << cfg.m
      << " eps="
      << cfg.epsilon
      << " margin="
      << cfg.safetyMargin
      << " bootstrap_scale="
      << cfg.bootstrapScale
      << " nn="
      << cfg.nnPath
      << " states="
      << cfg.statesPath
      << " seed="
      << cfg.seed
      << "\n";

  struct StratumAgg {
    long nBoards = 0;
    double sumMeanReturn = 0, sumMeanLines = 0, sumMeanScore = 0, sumSurvival = 0;
  };
  StratumAgg aggs[S_COUNT];

  for (const BoardResult &br : results) {
    char keyHex[37];
    snprintf(keyHex, sizeof(keyHex), "%016lx%016lx", static_cast<unsigned long>(br.key.lo),
             static_cast<unsigned long>(br.key.hi));
    out
        << stratumName(br.stratum)
        << "\t"
        << keyHex
        << "\t"
        << br.prevPiece
        << "\t"
        << br.meanDiscountedReturn
        << "\t"
        << br.seDiscountedReturn
        << "\t"
        << br.meanLines
        << "\t"
        << br.meanRawScore
        << "\t"
        << br.survivalPct
        << "\t"
        << br.count
        << "\n";

    auto &ag = aggs[br.stratum];
    ++ag.nBoards;
    ag.sumMeanReturn += br.meanDiscountedReturn;
    ag.sumMeanLines += br.meanLines;
    ag.sumMeanScore += br.meanRawScore;
    ag.sumSurvival += br.survivalPct;
  }
  // Child value rows (rank mode): emit after the roots so trainers can stream roots first.
  // Guarded by rankEnabled: when rank is off, childValueRows is empty and must not be indexed.
  for (size_t i = 0; rankEnabled && i < all.size(); ++i) {
    for (const BoardResult &br : childValueRows[i]) {
      char keyHex[37];
      snprintf(keyHex, sizeof(keyHex), "%016lx%016lx", static_cast<unsigned long>(br.key.lo),
               static_cast<unsigned long>(br.key.hi));
      out
          << stratumName(br.stratum)
          << "\t"
          << keyHex
          << "\t"
          << br.prevPiece
          << "\t"
          << br.meanDiscountedReturn
          << "\t"
          << br.seDiscountedReturn
          << "\t"
          << br.meanLines
          << "\t"
          << br.meanRawScore
          << "\t"
          << br.survivalPct
          << "\t"
          << br.count
          << "\n";
    }
  }
  if (rankEnabled) {
    long groups = 0;
    for (size_t i = 0; i < all.size(); ++i) {
      if (rankRows[i].empty())
        continue;
      ++groups;
      char rootHex[37];
      snprintf(rootHex, sizeof(rootHex), "%016lx%016lx", static_cast<unsigned long>(all[i].key.lo),
               static_cast<unsigned long>(all[i].key.hi));
      for (const RankCandRow &r : rankRows[i]) {
        char childHex[37];
        snprintf(childHex, sizeof(childHex), "%016lx%016lx",
                 static_cast<unsigned long>(r.childKey.lo),
                 static_cast<unsigned long>(r.childKey.hi));
        rankOut
            << rootHex
            << "\t"
            << r.rootPiece
            << "\t"
            << r.candIdx
            << "\t"
            << childHex
            << "\t"
            << r.rootPiece
            << "\t"
            << r.lc
            << "\t"
            << r.trueQ
            << "\t"
            << r.se
            << "\t"
            << r.count
            << "\n";
      }
    }
    rankOut.close();
    printf("  Rank groups written to: %s (%ld groups)\n", cfg.rankOutPath.c_str(), groups);
  }
  out.close();

  // Per-stratum summary table.
  printf("\n  %-22s %6s %12s %10s %12s %8s\n", "stratum", "boards", "mean_ret(Teq)", "mean_lns",
         "mean_scr(pts)", "surv%");
  printf("  %s\n", std::string(76, '-').c_str());
  for (int s = 0; s < S_COUNT; ++s) {
    const auto &ag = aggs[s];
    if (ag.nBoards == 0) {
      printf("  %-22s %6s\n", stratumName(s), "-");
      continue;
    }
    const double meanRet = ag.sumMeanReturn / ag.nBoards;
    const double meanLns = ag.sumMeanLines / ag.nBoards;
    const double meanScr = ag.sumMeanScore / ag.nBoards;
    const double surv = ag.sumSurvival / ag.nBoards;
    printf("  %-22s %6ld %12.4f %10.2f %12.0f %8.1f\n", stratumName(s), ag.nBoards, meanRet,
           meanLns, meanScr, surv);
  }

  const long childRowCount = rankEnabled
                                 ? std::accumulate(childValueRows.begin(), childValueRows.end(), 0L,
                                                   [](long acc, const std::vector<BoardResult> &v) {
                                                     return acc + static_cast<long>(v.size());
                                                   })
                                 : 0;
  printf("\n  Per-board labels written to: %s (%zu root boards + %ld rank-child rows)\n",
         cfg.outPath.c_str(), all.size(), childRowCount);
  printf("  Units: γ-discounted Teq (1.0 = one Tetris = 4 lines; level-independent).\n"
         "  Residual tables (playout vs the frozen TB) are computed separately by\n"
         "  nnb_label_residual — this tool never reads the TB.\n");
  return 0;
}

// ---------------- main ----------------

} // namespace

int main(int argc, char **argv) {
  Config cfg;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto val = [&](const char *flag) -> std::string {
      const std::string pfx = std::string("--") + flag + "=";
      return (a.rfind(pfx, 0) == 0) ? a.substr(pfx.size()) : std::string();
    };
    if (a.rfind("--nn=", 0) == 0)
      cfg.nnPath = val("nn");
    else if (a.rfind("--states=", 0) == 0)
      cfg.statesPath = val("states");
    else if (a.rfind("--dig-suite=", 0) == 0)
      cfg.digSuitePath = val("dig-suite");
    else if (a.rfind("--out=", 0) == 0)
      cfg.outPath = val("out");
    else if (a.rfind("--per-stratum=", 0) == 0)
      cfg.perStratum = std::atol(val("per-stratum").c_str());
    else if (a.rfind("--m=", 0) == 0)
      cfg.m = std::atol(val("m").c_str());
    else if (a.rfind("--h=", 0) == 0)
      cfg.h = std::atoi(val("h").c_str());
    else if (a.rfind("--threads=", 0) == 0)
      cfg.threads = std::atoi(val("threads").c_str());
    else if (a.rfind("--safety-margin=", 0) == 0)
      cfg.safetyMargin = std::atof(val("safety-margin").c_str());
    else if (a.rfind("--bootstrap-scale=", 0) == 0)
      cfg.bootstrapScale = std::atof(val("bootstrap-scale").c_str());
    else if (a.rfind("--epsilon=", 0) == 0)
      cfg.epsilon = std::atof(val("epsilon").c_str());
    else if (a.rfind("--gamma=", 0) == 0) {
      cfg.gamma = std::atof(val("gamma").c_str());
      if (cfg.gamma <= 0.0 || cfg.gamma > 1.0) {
        fprintf(stderr, "Error: --gamma must be in (0, 1]\n");
        return 1;
      }
    } else if (a.rfind("--disc-mode=", 0) == 0) {
      const std::string dm = val("disc-mode");
      if (dm == "line")
        cfg.discMode = das::DiscountMode::PerLine;
      else if (dm == "piece")
        cfg.discMode = das::DiscountMode::PerPiece;
      else {
        fprintf(stderr, "Error: invalid --disc-mode '%s' (expected line or piece)\n", dm.c_str());
        return 1;
      }
    } else if (a.rfind("--rank-out=", 0) == 0)
      cfg.rankOutPath = val("rank-out");
    else if (a.rfind("--rank-cands=", 0) == 0)
      cfg.rankCands = std::atoi(val("rank-cands").c_str());
    else if (a.rfind("--rank-plays=", 0) == 0)
      cfg.rankPlays = std::atol(val("rank-plays").c_str());
    else if (a.rfind("--rank-source=", 0) == 0) {
      const std::string rs = val("rank-source");
      if (rs == "playout")
        cfg.rankSourceNet = false;
      else if (rs == "net")
        cfg.rankSourceNet = true;
      else {
        fprintf(stderr, "Error: invalid --rank-source '%s' (expected playout or net)\n",
                rs.c_str());
        return 1;
      }
    } else if (a.rfind("--seed=", 0) == 0)
      cfg.seed = std::strtoull(a.c_str() + 7, nullptr, 10);
    else {
      fprintf(
          stderr,
          "Unknown arg: %s\n"
          "Usage: nnb_playout_labeler (TB-free: never reads the frozen tablebase)\n"
          "  --nn=PATH            NNB net (PlayMode::NoNextBox) — walker, bootstrap, level, "
          "rngMode\n"
          "  --states=PATH        unlabeled state-set file (required board source)\n"
          "  --dig-suite=PATH     optional NNB Dig Suite (.dig.bin)\n"
          "  --out=PATH           per-board labels output TSV (default: nnb_playout_labels.tsv)\n"
          "  --per-stratum=N      boards per stratum (default 20)\n"
          "  --m=N                playouts per board (default 350)\n"
          "  --h=N                truncation horizon (default 8)\n"
          "  --threads=N          worker threads (default 1; capped at 16)\n"
          "  --safety-margin=F    NNB safety margin (default 0.05; inert with the NN-only\n"
          "                       walker — kept for config parity with production harvests)\n"
          "  --bootstrap-scale=F  multiplier on the horizon bootstrap read (default 1.0;\n"
          "                       use the measured cross-gamma scale ratio when --gamma\n"
          "                       differs from the walker's trained gamma)\n"
          "  --epsilon=F          ε-greedy exploration in [0,1] (default 0)\n"
          "  --gamma=F            discount factor in (0,1] (default 0.950)\n"
          "  --disc-mode=line|piece  discount mode (default line)\n"
          "  --rank-out=PATH      rank-group TSV output (enables the rank pass)\n"
          "  --rank-cands=K       top-K candidates by net read, +1 random off-top-K (default 8)\n"
          "  --rank-plays=N       playouts per candidate child (default 100)\n"
          "  --rank-source=...    playout (MC trueQ) or net (the teacher's own contrasts —\n"
          "                       the rank-distill control; no playouts)\n"
          "  --seed=N             RNG seed (default 42)\n",
          a.c_str());
      return 1;
    }
  }
  if (cfg.nnPath.empty()) {
    fprintf(stderr, "Error: --nn is required\n");
    return 1;
  }
  if (cfg.statesPath.empty()) {
    fprintf(stderr, "Error: --states is required (unlabeled state-set file; the labeler"
                    " never reads the frozen TB, so it cannot sample boards from it)\n");
    return 1;
  }
  if (cfg.h <= 0 || cfg.h > 1000 || cfg.m < 1 || cfg.perStratum < 1) {
    fprintf(stderr, "Error: --h must be [1,1000] (upper bound guards against runaway"
                    " trajectory costs), --m and --per-stratum must be >= 1\n");
    return 1;
  }
  if (cfg.epsilon < 0.0 || cfg.epsilon > 1.0) {
    fprintf(stderr, "Error: --epsilon must be in [0,1]\n");
    return 1;
  }
  if (!(cfg.bootstrapScale > 0.0) || !std::isfinite(cfg.bootstrapScale)) {
    fprintf(stderr, "Error: --bootstrap-scale must be a positive finite number\n");
    return 1;
  }
  if (!cfg.rankOutPath.empty() && (cfg.rankCands < 2 || cfg.rankPlays < 1)) {
    fprintf(stderr, "Error: --rank-cands must be >= 2 and --rank-plays >= 1\n");
    return 1;
  }
  if (cfg.rankOutPath.empty() && (cfg.rankCands != 8 || cfg.rankPlays != 100)) {
    printf("  (note: --rank-cands/--rank-plays/--rank-source are ignored without --rank-out)\n");
  }

  std::string err;
  das::TinyDasNet nn;
  if (!nn.loadForMode(cfg.nnPath, das::PlayMode::NoNextBox, &err)) {
    fprintf(stderr, "Error loading --nn: %s\n", err.c_str());
    return 1;
  }
  if (nn.isFiniteHorizon()) {
    fprintf(stderr, "Error: --nn must be a stationary NNB net (got %s)\n", nn.formatMagicTag());
    return 1;
  }
  if (nn.trainedLevel != 18 && nn.trainedLevel != 19) {
    fprintf(stderr, "Error: --nn must be an L18 or L19 net (got trainedLevel %u)\n",
            static_cast<unsigned>(nn.trainedLevel));
    return 1;
  }
  if (nn.outDim != das::NUM_PIECES) {
    fprintf(stderr,
            "Error: --nn must have %d outputs V̂(b, prev) (got outDim %d —"
            " single-output nets need the §9.7 migration first)\n",
            das::NUM_PIECES, nn.outDim);
    return 1;
  }
  printf("## NNB Playout Labeler (TB-free)\n");
  printf("  NN: %s (fv=%u, inDim=%d, outDim=%d, lvl=%u, rng=%s)\n", cfg.nnPath.c_str(),
         nn.featureVersion, nn.inDim, nn.outDim, static_cast<unsigned>(nn.trainedLevel),
         das::rngModeName(nn.rngMode));

  std::vector<BoardEntry> boards[S_COUNT];
  if (!loadBoards(cfg, nn, boards, err)) {
    fprintf(stderr, "Error sampling boards: %s\n", err.c_str());
    return 1;
  }

  return runLabel(cfg, nn, boards);
}
