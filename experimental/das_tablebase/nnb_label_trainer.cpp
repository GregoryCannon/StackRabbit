// nnb_label_trainer.cpp — Phase 3 mini-trainer: trains a TinyDasNet directly from
// playout labels (the TB-free pipeline's training step).
//
// Input: a labels TSV from nnb_playout_labeler (header + #-provenance lines + per-board
// rows). Each row (board key, prevPiece, mean_return_teq, ...) becomes a value-only
// training sample: all 7 output slots are supervised toward the board's playout label.
// Per S6's corollary, prev ~ π rows make the MSE-optimal per-head read the π-averaged
// value — this trains single-output semantics into the (currently 7-output) net.
//
// Modes: label-only (TB-free; inputs are the labels TSV and an optional warm-start
// net, the frozen tablebase is never opened), or mixed (--tb: TB distillation
// decisions sampled from the frozen TB and merged with the label rows, which then
// carry --fringe-frac of total sample weight).
//
// Build (repo root):
//   clang++ -O3 -march=native -std=c++17 -pthread -Wall -Wextra -Werror -I. -Isrc \
//     experimental/das_tablebase/nnb_label_trainer.cpp -o build/nnb_label_trainer
//
// Example (gen-1 mini-climb, warm start from gen-0):
//   ./build/nnb_label_trainer --labels=gen1_train_labels.tsv \
//     --init-nn=data/l19_nnb/dec1_19stat_nnb_g950_15m_r2.nn.bin \
//     --out=data/l19_nnb/gen1_playout.nn.bin --epochs=40 --threads=8
//
// Example (mixed distillation + fringe persistence, cold):
//   ./build/nnb_label_trainer --labels=fringe_reads.tsv --tb=tb.nnb.tb.bin \
//     --fringe-frac=0.15 --feature-version=3 --epochs=35 --out=clean_mixed.nn.bin

#include "board_key.hpp"
#include "core_20row.hpp"
#include "nnb_search_20row.hpp"
#include "nnue_20row.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>

namespace {

using das::BoardKey;
using das::LabeledDecision20;
using das::LabeledMoveCand20;

struct Args {
  std::string labelsPath;
  std::string outPath;
  std::string initNnPath;
  int epochs = 40;
  double lr = 2.0e-3;
  int batchSize = 256;
  int valEvery = 20; // hold out every Nth row for validation
  uint64_t seed = 12345;
  int threads = 8;
  int h1 = 128;
  int h2 = 64;
  int featureVersion = 0;  // 0 = inherit from --init-nn (or v2 for cold starts); 3 = fv3, 5 = fv5
  std::string rankPath;    // rank-group TSV from the labeler's --rank-out
  double rankWeight = 4.0; // Boltzmann CE weight (the old pipeline's 4.0)
  // Mixed distillation mode (--tb): sample TB decisions and merge with the label
  // rows (fringe values), weighted so fringe rows carry --fringe-frac of total
  // gradient weight. Without --tb the label rows alone are the training set.
  std::string tbPath;
  std::string guidePath; // optional sampler guide net (nullptr behavior when absent)
  int games = 12000;
  int maxDecisions = 600000;
  int valDecisions = 15000;
  double fringeFrac = 0.15; // label-row share of total sample weight (mixed mode)
  // Sampler pass-throughs: see NnbDistillSampleConfig20 in nnb_search_20row.hpp.
  double dangerFrac = 0.15;
  double dangerEps = 0.35;
  double recoverFrac = 0.25;
  double recoverEps = 0.08;
  double rolloutMargin = 0.6;
};

bool parseHexKey(const std::string &hex, BoardKey &out) {
  if (hex.size() != 32)
    return false;
  uint64_t lo = 0, hi = 0;
  for (int i = 0; i < 32; ++i) {
    const char c = hex[i];
    if (!std::isxdigit(static_cast<unsigned char>(c)))
      return false;
    const uint64_t v =
        static_cast<uint64_t>(std::isdigit(static_cast<unsigned char>(c))
                                  ? (c - '0')
                                  : (std::tolower(static_cast<unsigned char>(c)) - 'a' + 10));
    if (i < 16)
      lo = (lo << 4) | v;
    else
      hi = (hi << 4) | v;
  }
  out.lo = lo;
  out.hi = hi;
  return true;
}

} // namespace

int main(int argc, char **argv) {
  const das::DiscountMode cfg_default_disc = das::DiscountMode::PerLine;
  Args a;
  bool mixedFlagSet = false;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto val = [&](const char *flag) -> std::string {
      const std::string pfx = std::string("--") + flag + "=";
      return (arg.rfind(pfx, 0) == 0) ? arg.substr(pfx.size()) : std::string();
    };
    std::string v;
    if ((v = val("labels")).size() > 0)
      a.labelsPath = v;
    else if ((v = val("out")).size() > 0)
      a.outPath = v;
    else if ((v = val("init-nn")).size() > 0)
      a.initNnPath = v;
    else if ((v = val("epochs")).size() > 0)
      a.epochs = std::atoi(v.c_str());
    else if ((v = val("lr")).size() > 0)
      a.lr = std::atof(v.c_str());
    else if ((v = val("bs")).size() > 0)
      a.batchSize = std::atoi(v.c_str());
    else if ((v = val("val-every")).size() > 0)
      a.valEvery = std::atoi(v.c_str());
    else if ((v = val("seed")).size() > 0)
      a.seed = std::strtoull(v.c_str(), nullptr, 10);
    else if ((v = val("threads")).size() > 0)
      a.threads = std::atoi(v.c_str());
    else if ((v = val("h1")).size() > 0)
      a.h1 = std::atoi(v.c_str());
    else if ((v = val("h2")).size() > 0)
      a.h2 = std::atoi(v.c_str());
    else if (arg.rfind("--feature-version=", 0) == 0) {
      const std::string fvStr = arg.substr(18);
      char *endPtr = nullptr;
      const long parsed = std::strtol(fvStr.c_str(), &endPtr, 10);
      if (fvStr.empty()
          || endPtr == nullptr
          || *endPtr != '\0'
          || (parsed != 2 && parsed != 3 && parsed != 5)) {
        fprintf(stderr, "Error: invalid --feature-version='%s' (expected 2, 3, or 5)\n",
                fvStr.c_str());
        return 1;
      }
      a.featureVersion = static_cast<int>(parsed);
    } else if ((v = val("rank")).size() > 0)
      a.rankPath = v;
    else if ((v = val("rank-weight")).size() > 0)
      a.rankWeight = std::atof(v.c_str());
    else if ((v = val("tb")).size() > 0)
      a.tbPath = v;
    else if ((v = val("guide-nn")).size() > 0) {
      a.guidePath = v;
      mixedFlagSet = true;
    } else if ((v = val("games")).size() > 0) {
      a.games = std::atoi(v.c_str());
      mixedFlagSet = true;
    } else if ((v = val("max-decisions")).size() > 0) {
      a.maxDecisions = std::atoi(v.c_str());
      mixedFlagSet = true;
    } else if ((v = val("val-decisions")).size() > 0) {
      a.valDecisions = std::atoi(v.c_str());
      mixedFlagSet = true;
    } else if ((v = val("fringe-frac")).size() > 0) {
      a.fringeFrac = std::atof(v.c_str());
      mixedFlagSet = true;
    } else if ((v = val("danger-frac")).size() > 0) {
      a.dangerFrac = std::atof(v.c_str());
      mixedFlagSet = true;
    } else if ((v = val("danger-eps")).size() > 0) {
      a.dangerEps = std::atof(v.c_str());
      mixedFlagSet = true;
    } else if ((v = val("recover-frac")).size() > 0) {
      a.recoverFrac = std::atof(v.c_str());
      mixedFlagSet = true;
    } else if ((v = val("recover-eps")).size() > 0) {
      a.recoverEps = std::atof(v.c_str());
      mixedFlagSet = true;
    } else if ((v = val("rollout-margin")).size() > 0) {
      a.rolloutMargin = std::atof(v.c_str());
      mixedFlagSet = true;
    } else {
      fprintf(stderr,
              "Unknown arg: %s\n"
              "Usage: nnb_label_trainer --labels=TSV --out=NN [--init-nn=NN]\n"
              "  [--epochs=40] [--lr=2e-3] [--bs=256] [--val-every=20] [--seed=N]\n"
              "  [--threads=8] [--h1=128] [--h2=64] [--feature-version=2|3|5]\n"
              "  [--rank=TSV] [--rank-weight=4.0]  rank groups (Boltzmann CE over sibling trueQ)\n"
              "  [--tb=TB] [--guide-nn=NN] [--games=12000] [--max-decisions=600000]\n"
              "  [--val-decisions=15000] [--fringe-frac=0.15] [--danger-frac=0.15]\n"
              "  [--danger-eps=0.35] [--recover-frac=0.25] [--recover-eps=0.08]\n"
              "  [--rollout-margin=0.6]  mixed mode (requires --labels + --tb): fringe rows carry\n"
              "  --fringe-frac share of total sample weight (not row count); rank rows keep weight "
              "1.0\n",
              arg.c_str());
      return 1;
    }
  }
  if (a.labelsPath.empty() || a.outPath.empty()) {
    fprintf(stderr, "Error: --labels and --out are required\n");
    return 1;
  }
  if (a.epochs < 1 || a.batchSize < 1 || a.valEvery < 2 || a.h1 < 1 || a.h2 < 1) {
    fprintf(stderr, "Error: invalid training hyperparameters\n");
    return 1;
  }
  const bool mixedMode = !a.tbPath.empty();
  if (mixedFlagSet && !mixedMode) {
    fprintf(stderr,
            "Error: mixed-mode flags (--guide-nn/--games/--fringe-frac/...) require --tb\n");
    return 1;
  }
  if (!(a.fringeFrac >= 0.0 && a.fringeFrac <= 0.95)
      || a.games < 1
      || a.maxDecisions < 1
      || a.valDecisions < 1
      || a.dangerFrac < 0.0
      || a.dangerFrac > 1.0
      || a.recoverFrac < 0.0
      || a.recoverFrac > 1.0
      || a.recoverFrac + a.dangerFrac > 1.0
      || a.dangerEps < 0.0
      || a.dangerEps > 1.0
      || a.recoverEps < 0.0
      || a.recoverEps > 1.0
      || a.rolloutMargin < 0.0
      || (mixedMode && !(a.fringeFrac > 0.0))) {
    fprintf(stderr,
            "Error: invalid mixed-mode hyperparameters (fringe=%.3f games=%d maxDec=%d "
            "valDec=%d dangerFrac=%.3f dangerEps=%.3f recoverFrac=%.3f recoverEps=%.3f "
            "rolloutMargin=%.3f)\n",
            a.fringeFrac, a.games, a.maxDecisions, a.valDecisions, a.dangerFrac, a.dangerEps,
            a.recoverFrac, a.recoverEps, a.rolloutMargin);
    return 1;
  }

  // Optional warm start (policy iteration: gen-k trains from gen-k−1).
  das::TinyDasNet warm;
  const bool warmStart = !a.initNnPath.empty();
  if (warmStart) {
    std::string err;
    if (!warm.loadForMode(a.initNnPath, das::PlayMode::NoNextBox, &err)) {
      fprintf(stderr, "Error loading --init-nn: %s\n", err.c_str());
      return 1;
    }
    if (warm.h1 != a.h1 || warm.h2 != a.h2) {
      fprintf(stderr, "Error: --init-nn arch %dx%dx%dx%d does not match --h1/--h2 (%d/%d)\n",
              warm.inDim, warm.h1, warm.h2, warm.outDim, a.h1, a.h2);
      return 1;
    }
  }
  const uint32_t featVer =
      (a.featureVersion != 0)
          ? static_cast<uint32_t>(a.featureVersion)
          : (warmStart ? warm.featureVersion
                       : (mixedMode ? das::NN_FEATURE_VERSION_V3 : das::NN_FEATURE_VERSION_V2));
  if (featVer != das::NN_FEATURE_VERSION_V2
      && featVer != das::NN_FEATURE_VERSION_V3
      && featVer != das::NN_FEATURE_VERSION_V5) {
    fprintf(stderr, "Error: --feature-version must be 2, 3, or 5\n");
    return 1;
  }

  // Load the labels TSV.
  std::ifstream in(a.labelsPath);
  if (!in.is_open()) {
    fprintf(stderr, "Error: cannot open labels file %s\n", a.labelsPath.c_str());
    return 1;
  }
  std::string line;
  std::getline(in, line); // header
  if (line.find("mean_return_teq") == std::string::npos) {
    fprintf(stderr, "Error: %s does not look like a labels TSV\n", a.labelsPath.c_str());
    return 1;
  }
  // Provenance stamp: the rank loss's predQ discount table MUST match the labeler's
  // trueQ table, so read γ/disc-mode from the stamp and configure training with them.
  double stampGamma = -1.0;
  int stampLevel = -1;
  das::DiscountMode stampDisc = cfg_default_disc;
  bool hasStamp = false;
  while (true) {
    if (in.peek() != '#')
      break;
    std::getline(in, line);
    hasStamp = true;
    const std::size_t g = line.find("gamma=");
    if (g != std::string::npos)
      stampGamma = std::strtod(line.c_str() + g + 6, nullptr);
    const std::size_t lm = line.find("level=");
    if (lm != std::string::npos)
      stampLevel = std::atoi(line.c_str() + lm + 6);
    const std::size_t dm = line.find("disc=");
    if (dm != std::string::npos) {
      const std::string d = line.substr(dm + 5, line.find_first_of(" \t", dm) - (dm + 5));
      if (d == "line")
        stampDisc = das::DiscountMode::PerLine;
      else if (d == "piece")
        stampDisc = das::DiscountMode::PerPiece;
    }
  }
  if (!hasStamp || stampGamma < 0.0) {
    fprintf(stderr, "Error: labels TSV carries no γ provenance stamp — regenerate with the"
                    " current labeler (the rank predQ table must match the trueQ table)\n");
    return 1;
  }
  // Mixed mode: open the TB now so its level joins the derivation below.
  das::IndexedNnbTablebase tb;
  int tbLevel = 0;
  if (!a.tbPath.empty()) {
    std::string tbErr;
    if (!tb.open(a.tbPath, &tbErr)) {
      fprintf(stderr, "Error loading --tb: %s\n", tbErr.c_str());
      return 1;
    }
    tbLevel = tb.level();
  }
  // Level: valid (18/19) labels stamp wins, then TB level, then warm net (legacy 0 = L19);
  // cold unstamped runs default to L19. tbLevel==0 means no --tb was given.
  if (stampLevel != -1 && stampLevel != 0 && stampLevel != 18 && stampLevel != 19) {
    fprintf(stderr, "Error: labels stamp carries unsupported level=%d (want 18 or 19)\n",
            stampLevel);
    return 1;
  }
  int trainLevel = 19;
  if (stampLevel == 18 || stampLevel == 19) {
    trainLevel = stampLevel;
    if (warmStart && warm.trainedLevel != 0 && warm.trainedLevel != stampLevel) {
      fprintf(stderr, "Error: labels level=%d != --init-nn trainedLevel=%u\n", stampLevel,
              static_cast<unsigned>(warm.trainedLevel));
      return 1;
    }
    if (tbLevel != 0 && tbLevel != stampLevel) {
      fprintf(stderr, "Error: labels level=%d != --tb level=%d\n", stampLevel, tbLevel);
      return 1;
    }
  } else if (tbLevel != 0) {
    trainLevel = tbLevel;
    if (warmStart && warm.trainedLevel != 0 && warm.trainedLevel != tbLevel) {
      fprintf(stderr, "Error: --tb level=%d != --init-nn trainedLevel=%u\n", tbLevel,
              static_cast<unsigned>(warm.trainedLevel));
      return 1;
    }
  } else if (warmStart && warm.trainedLevel != 0) {
    trainLevel = static_cast<int>(warm.trainedLevel);
  }
  if (trainLevel != 18 && trainLevel != 19) {
    fprintf(stderr,
            "Error: unsupported training level %d (labels stamp level=%d, tb level=%d, "
            "warm level=%u)\n",
            trainLevel, stampLevel, tbLevel,
            warmStart ? static_cast<unsigned>(warm.trainedLevel) : 0U);
    return 1;
  }

  std::vector<LabeledDecision20> train, val;
  long badRows = 0, decodeFails = 0;
  long rowNum = 0;
  while (std::getline(in, line)) {
    ++rowNum;
    if (line.empty())
      continue;
    std::istringstream ss(line);
    std::string stratum, keyHex, tok;
    long prev = 0;
    double ret = 0;
    if (!std::getline(ss, stratum, '\t')
        || !std::getline(ss, keyHex, '\t')
        || !std::getline(ss, tok, '\t')
        || (prev = std::strtol(tok.c_str(), nullptr, 10), false)
        || !std::getline(ss, tok, '\t')
        || ((ret = std::strtod(tok.c_str(), nullptr)), false)) {
      ++badRows;
      continue;
    }
    BoardKey k;
    if (!parseHexKey(keyHex, k)) {
      ++badRows;
      continue;
    }
    uint16_t rows[das::BOARD_ROWS];
    if (!das::decodeAndValidateBoardKey(k, rows)) {
      ++decodeFails;
      continue;
    }

    LabeledDecision20 d{};
    std::memcpy(d.rows.data(), rows, sizeof(uint16_t) * das::BOARD_ROWS);
    d.curPiece = (prev >= 0 && prev < das::NUM_PIECES) ? static_cast<int>(prev) : 0;
    d.lineCount = -1; // stationary
    d.boardInTb = true;
    d.hasRankingSignal = false;
    d.vStarDim = das::NUM_PIECES;
    d.sampleWeight = 1.0f;
    // All 7 slots supervised toward the board's playout label (S6: the MSE-optimal
    // per-head read is the π-averaged value — single-output semantics).
    for (int p = 0; p < das::NUM_PIECES; ++p)
      d.vStar[static_cast<size_t>(p)] = static_cast<float>(ret);
    // Every valEvery-th row is held out; the interleaved TSV order spreads strata evenly.
    if (rowNum % a.valEvery == 0)
      val.push_back(d);
    else
      train.push_back(d);
  }
  // Snapshot: mixed-mode fringe weighting applies to label rows only; any rank
  // decisions appended below keep weight 1.0.
  const size_t labelTrainCount = train.size();
  // Rank groups (optional): Boltzmann-CE samples over sibling candidates.
  // The decision's parent value is NOT supervised here (boardInTb=false) — the root
  // board's value comes from its own row in the labels TSV; no double supervision.
  long rankGroups = 0, rankCands = 0, rankBad = 0;
  if (!a.rankPath.empty()) {
    std::ifstream rin(a.rankPath);
    if (!rin.is_open()) {
      fprintf(stderr, "Error: cannot open rank file %s\n", a.rankPath.c_str());
      return 1;
    }
    std::string rline;
    std::getline(rin, rline); // header
    struct RankRow {
      std::string group;
      int rootPiece;
      int lc;
      BoardKey childKey;
      double trueQ;
    };
    std::vector<RankRow> rows;
    while (std::getline(rin, rline)) {
      if (rline.empty())
        continue;
      std::istringstream ss(rline);
      RankRow r;
      std::string tok;
      long piece = 0;
      auto parseLong = [](const std::string &t, long &out) {
        if (t.empty())
          return false;
        char *end = nullptr;
        out = std::strtol(t.c_str(), &end, 10);
        return end == t.c_str() + t.size();
      };
      auto parseDouble = [](const std::string &t, double &out) {
        if (t.empty())
          return false;
        char *end = nullptr;
        out = std::strtod(t.c_str(), &end);
        return end == t.c_str() + t.size();
      };
      double tq = 0;
      long lc = 0, placed = 0, candIdx = 0;
      // Columns: 1 group_key, 2 root_piece, 3 cand_idx, 4 child_key, 5 placed_piece,
      //          6 lc, 7 trueQ, 8 se, 9 count.
      if (!std::getline(ss, r.group, '\t')
          || !std::getline(ss, tok, '\t')
          || !parseLong(tok, piece)
          || !std::getline(ss, tok, '\t')
          || !parseLong(tok, candIdx)
          || !std::getline(ss, tok, '\t')
          || !parseHexKey(tok, r.childKey)
          || !std::getline(ss, tok, '\t')
          || !parseLong(tok, placed)
          || !std::getline(ss, tok, '\t')
          || !parseLong(tok, lc)
          || !std::getline(ss, tok, '\t')
          || !parseDouble(tok, tq)
          || lc < 0
          || lc > 4
          || piece < 0
          || piece >= das::NUM_PIECES
          || !std::isfinite(tq)) {
        ++rankBad;
        continue;
      }
      r.rootPiece = static_cast<int>(piece);
      r.lc = static_cast<int>(lc);
      r.trueQ = tq;
      rows.push_back(r);
    }
    // Group by key (groups are contiguous in the file, but don't rely on it).
    std::stable_sort(rows.begin(), rows.end(),
                     [](const RankRow &x, const RankRow &y) { return x.group < y.group; });
    size_t i = 0;
    long groupNum = 0;
    std::string lastGroup;
    bool haveLast = false;
    while (i < rows.size()) {
      size_t j = i;
      while (j < rows.size() && rows[j].group == rows[i].group)
        ++j;
      const size_t n = j - i;
      const bool duplicate = haveLast && rows[i].group == lastGroup;
      lastGroup = rows[i].group;
      haveLast = true;
      if (n >= 2 && !duplicate) {
        LabeledDecision20 d{};
        BoardKey rootKey;
        if (parseHexKey(rows[i].group, rootKey)) {
          uint16_t rootRows[das::BOARD_ROWS];
          if (das::decodeAndValidateBoardKey(rootKey, rootRows)) {
            std::memcpy(d.rows.data(), rootRows, sizeof(uint16_t) * das::BOARD_ROWS);
            d.curPiece = rows[i].rootPiece;
            d.lineCount = -1;
            d.boardInTb = false; // parent value comes from the labels TSV row
            d.hasRankingSignal = true;
            d.sampleWeight = 1.0f;
            bool ok = true;
            for (size_t k = i; k < j && ok; ++k) {
              uint16_t childRows[das::BOARD_ROWS];
              if (!das::decodeAndValidateBoardKey(rows[k].childKey, childRows)) {
                ok = false;
                break;
              }
              LabeledMoveCand20 mv{};
              std::memcpy(mv.afterRows.data(), childRows, sizeof(uint16_t) * das::BOARD_ROWS);
              mv.linesCleared = static_cast<uint8_t>(rows[k].lc);
              mv.outIdx = static_cast<uint8_t>(rows[i].rootPiece);
              mv.superviseChildVal = false; // child values are their own value rows
              mv.qStar = rows[k].trueQ;
              d.moves.push_back(mv);
              ++rankCands;
            }
            if (ok) {
              if (groupNum % a.valEvery == 0)
                val.push_back(d);
              else
                train.push_back(d);
              ++rankGroups;
            }
          }
        }
      }
      ++groupNum;
      i = j;
    }
  }
  // Mixed mode: sample TB distillation decisions and merge with the label rows,
  // weighted so label (fringe) rows carry --fringe-frac of total gradient weight.
  // Weights preserve the unweighted total: tbW*nTbTrain + fringeW*nFringe == nTot.
  if (mixedMode) {
    if (std::abs(tb.gamma() - stampGamma) > 1e-12) {
      fprintf(stderr, "Error: --tb gamma=%.17g != labels stamp gamma=%.17g\n", tb.gamma(),
              stampGamma);
      return 1;
    }
    if (tb.discountMode() != stampDisc) {
      fprintf(stderr, "Error: --tb discount mode != labels stamp disc mode\n");
      return 1;
    }
    das::TinyDasNet guide;
    const bool hasGuide = !a.guidePath.empty();
    if (hasGuide) {
      std::string guideErr;
      if (!guide.loadForMode(a.guidePath, das::PlayMode::NoNextBox, &guideErr)) {
        fprintf(stderr, "Error loading --guide-nn: %s\n", guideErr.c_str());
        return 1;
      }
      if (!das::nnLevelMatches(guide, trainLevel)) {
        fprintf(stderr, "Error: --guide-nn (level=%u) is incompatible with training level %d\n",
                static_cast<unsigned>(guide.trainedLevel), trainLevel);
        return 1;
      }
      if (guide.isFiniteHorizon()
          || guide.outDim != das::NUM_PIECES
          || guide.rngMode != tb.rngMode()) {
        fprintf(stderr, "Error: --guide-nn must be a stationary 7-output net matching --tb rng\n");
        return 1;
      }
    }
    das::NnbDistillSampleConfig20 scfg{};
    scfg.numGames = a.games;
    scfg.maxDecisions = a.maxDecisions;
    scfg.maxLinesPerGame = (trainLevel == 18) ? 130 : 100;
    scfg.recoverFrac = a.recoverFrac;
    scfg.recoverEps = a.recoverEps;
    scfg.dangerFrac = a.dangerFrac;
    scfg.dangerEps = a.dangerEps;
    scfg.rolloutMargin = a.rolloutMargin;
    scfg.baseSeed = a.seed;
    scfg.numThreads = a.threads;
    std::vector<LabeledDecision20> tbTrain, tbVal;
    das::NnbDistillSampleStats20 tbStats{};
    das::sampleDistillDatasetNnb20(tb, hasGuide ? &guide : nullptr, scfg, tbTrain, tbStats);
    das::NnbDistillSampleConfig20 vcfg = scfg;
    vcfg.maxDecisions = a.valDecisions;
    vcfg.numGames = std::max(200, a.valDecisions / 15);
    vcfg.baseSeed = scfg.baseSeed ^ 0xA5A5A5A5A5A5A5A5ULL;
    das::NnbDistillSampleStats20 tbValStats{};
    das::sampleDistillDatasetNnb20(tb, hasGuide ? &guide : nullptr, vcfg, tbVal, tbValStats);
    tb.clear(); // free index+values before training; sampling is synchronous above
    const size_t nTbTrain = tbTrain.size();
    const size_t nFringe = labelTrainCount;
    const size_t nTot = nTbTrain + nFringe;
    if (nTbTrain == 0 || nFringe == 0 || tbVal.empty()) {
      fprintf(stderr, "Error: mixed sampling produced tbTrain=%zu fringe=%zu tbVal=%zu decisions\n",
              nTbTrain, nFringe, tbVal.size());
      return 1;
    }
    const double tbW =
        ((1.0 - a.fringeFrac) * static_cast<double>(nTot)) / static_cast<double>(nTbTrain);
    const double fringeW =
        (a.fringeFrac * static_cast<double>(nTot)) / static_cast<double>(nFringe);
    for (auto &d : tbTrain)
      d.sampleWeight = static_cast<float>(tbW);
    for (size_t i = 0; i < labelTrainCount; ++i)
      train[i].sampleWeight = static_cast<float>(fringeW);
    train.reserve(train.size() + tbTrain.size());
    train.insert(train.end(), std::make_move_iterator(tbTrain.begin()),
                 std::make_move_iterator(tbTrain.end()));
    val.reserve(val.size() + tbVal.size());
    val.insert(val.end(), std::make_move_iterator(tbVal.begin()),
               std::make_move_iterator(tbVal.end()));
    printf("  mixed: tb=%s tbTrain=%zu (parentInTb=%zu, children/dec=%.1f, w=%.3f) fringe=%zu "
           "(w=%.3f, frac=%.2f)\n",
           a.tbPath.c_str(), nTbTrain, tbStats.parentInTb,
           static_cast<double>(tbStats.supervisedChildren) / std::max<size_t>(1, nTbTrain), tbW,
           nFringe, fringeW, a.fringeFrac);
  }
  if (train.empty() || val.empty()) {
    fprintf(stderr, "Error: dataset too small (train=%zu val=%zu)\n", train.size(), val.size());
    return 1;
  }
  printf("## Playout-label trainer (%s)\n",
         mixedMode ? "mixed TB-distill + fringe labels" : "TB-free");
  printf("  labels: %s\n", a.labelsPath.c_str());
  if (!a.rankPath.empty()) {
    printf("  rank: %s (weight %.2f, groups=%ld cands=%ld bad=%ld)\n", a.rankPath.c_str(),
           a.rankWeight, rankGroups, rankCands, rankBad);
  }
  printf("  samples: train=%zu val=%zu (badRows=%ld decodeFails=%ld)\n", train.size(), val.size(),
         badRows, decodeFails);
  printf("  arch: %ux%ux%ux7 fv=%u lvl=%d, warmStart=%s, epochs=%d lr=%.4g bs=%d threads=%d\n\n",
         das::nnInputDimForFeatureVersion(featVer), a.h1, a.h2, featVer, trainLevel,
         warmStart ? "yes" : "no", a.epochs, a.lr, a.batchSize, a.threads);

  das::NnTrainConfig20 cfg;
  cfg.featureVersion = featVer;
  cfg.playMode = das::PlayMode::NoNextBox;
  cfg.level = trainLevel; // labels stamp / TB / warm net level; cold unstamped defaults to L19
  cfg.outDim = das::NUM_PIECES;
  cfg.gamma = stampGamma;       // from the labels TSV's provenance stamp
  cfg.discountMode = stampDisc; // ditto — predQ's discount table matches trueQ's
  cfg.h1 = a.h1;
  cfg.h2 = a.h2;
  cfg.epochs = a.epochs;
  cfg.batchSize = a.batchSize;
  cfg.lr = a.lr;
  // Mixed mode uses the universal stationary recipe (val 3 / child 3 / rank 1.5 /
  // Huber 0.25); label-only mode keeps the playout mini-trainer defaults (parent
  // value only, since child values are their own rows).
  constexpr double kMixedValWeight = 3.0;
  constexpr double kMixedChildValWeight = 3.0;
  constexpr double kMixedRankWeight = 1.5;
  constexpr double kMixedHuberDelta = 0.25;
  cfg.valWeight = mixedMode ? kMixedValWeight : 1.0;
  cfg.childValWeight = mixedMode ? kMixedChildValWeight : 0.0;
  // Rank loss applies when rank groups are present; mixed mode without --rank still
  // ranks TB-distillation moves (weight 1.5), label-only mode disables it.
  cfg.rankWeight = !a.rankPath.empty() ? a.rankWeight : (mixedMode ? kMixedRankWeight : 0.0);
  cfg.huberDelta = mixedMode ? kMixedHuberDelta : 0.5;
  cfg.overestWeight = 1.0;
  // Mixed val mixes distillation and fringe rows at unequal weights, so pooled
  // val MAE is not a clean selection metric: keep the final (cosine-decayed) epoch.
  cfg.selectBestOnVal = !mixedMode;
  cfg.seed = mixedMode ? (a.seed ^ 0x517CC1B727220A95ULL) : a.seed;
  cfg.numThreads = a.threads;

  das::TinyDasNet net;
  std::string err;
  try {
    net = das::trainTinyDasNet(train, val, warmStart ? warm.rngMode : das::RngMode::Nes, cfg,
                               warmStart ? &warm : nullptr);
  } catch (const std::exception &ex) {
    fprintf(stderr, "Error: training failed: %s\n", ex.what());
    return 1;
  }
  if (!net.save(a.outPath, &err)) {
    fprintf(stderr, "Error: save failed: %s\n", err.c_str());
    return 1;
  }
  printf("Saved %s\n", a.outPath.c_str());
  return 0;
}
