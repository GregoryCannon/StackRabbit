// Fixed-seed multi-threaded benchmark CLI for 20-row NES Tetris (10 Hz DAS).
// Supports Next-Box (Stationary L19, Stationary L18, Non-Stationary L19->28, Full NTSC 18 -> 29)
// and No-Next-Box (Stationary L19 / L18, pure 10 Hz DAS):
//   - eval1ply         : fast 1-ply eval.cpp (NNB)
//   - eval2ply         : fast 0-frame 2-ply eval.cpp (NB, 10 Hz, no playouts)
//   - precompute       : production StackRabbit precompute (NB, fullMoveSearch + RT + DAS)
//   - tbnn             : Hybrid TB + NNUE (or standalone NNUE) for both NB (0f/RT/FH) and NNB
//   - tbnn-precompute  : exact RT + fullMoveSearch + DAS penalties + Hybrid TB + NNUE (NB)

#include "cli_utils_20row.hpp"
#include "das_engine_20row.hpp"
#include "eval_adapter.hpp"
#include "nnue_20row.hpp"
#include "spatial_net_20row.hpp"
#include "tablebase_io_20row.hpp"
#include "tbnn_precompute_adapter.hpp"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <vector>

namespace {

constexpr int FULL18_TRANS_WINDOW_LO = 120;
constexpr int FULL18_TRANSITION_LINES = 130;
constexpr int FULL18_TRANS_WINDOW_HI = 140;
constexpr int FULL18_ENDGAME_200 = 200;
constexpr int FULL18_ENDGAME_210 = 210;
constexpr int FULL18_ENDGAME_LO = 220;
constexpr int FULL18_KILLSCREEN_LINES = 230;

enum class BenchMode {
  L19,     // Stationary Level 19 (default 100 lines; stationary eval lines=130)
  L18,     // Stationary Level 18 (default 130 lines; stationary eval lines=0)
  L19To28, // Non-stationary Level 19 -> 28 (L=130..230 with exact 20x..29x/30x scoring)
  Full18,  // Full NTSC 18 -> 29 (L=0..230 with exact level-ups & NES scoring)
  Full19,  // Full NTSC 19 -> 29 (L=0..230; L19 for 0..139, L20..L28 for 140..229)
};

enum class AgentKind {
  Eval1Ply,
  Eval2Ply,
  Precompute,
  TbNn,
  TbNnPrecompute,
};

struct BenchConfig {
  das::PlayMode playMode = das::PlayMode::NextBox;
  bool hasPlayMode = false;
  das::InputSpeed inputSpeed = das::InputSpeed::Hz10;
  bool hasInputSpeed = false;
  BenchMode mode = BenchMode::Full18;
  bool hasMode = false;
  AgentKind agent = AgentKind::Eval2Ply;
  bool hasAgent = false;
  int games = 500;
  uint64_t seed = 30000000ULL;
  int threads = 0; // 0 = auto
  std::optional<int> maxLines;
  bool uncappedLines = false;
  int maxPieces = 2000;
  int reactionTime = 18;
  bool hasRt = false;
  int useDas = 1;
  bool hasDas = false;
  int playoutCount = 0;
  int playoutLength = 0;
  int pruningBreadth = 12;
  bool hasPrecomputeOnlyFlag = false;
  bool hasPlayoutFlag = false;
  AggressionLevel aggro = AGGRO;
  bool hasAggro = false;
  das::RngMode rngMode = das::RngMode::Nes;

  // TB + NNUE options (single regime, or dual --tb-l18/--nn-l18 + --tb-l19/--nn-l19 for full18)
  std::string tbPath;
  std::string nnPath;
  std::string tbFhPath;
  std::string nnFhPath;
  std::string tbL18Path;
  std::string nnL18Path;
  std::string tbL19Path;
  std::string nnL19Path;
  std::string tbFhL18Path;
  std::string nnFhL18Path;
  std::string tbFhL19Path;
  std::string nnFhL19Path;
  std::string nnFhSpatialPath;
  std::string nnFhSpatialL19Path;
  std::string nnSpatialPath;
  std::string nnSpatialL19Path;
  double gamma = 0.995;
  das::DiscountMode discountMode = das::DiscountMode::PerPiece;
  double outMargin = 0.25;
  bool hasOutMargin = false;
  double outMarginFh = 0.04;
  bool hasOutMarginFh = false;
  double spatialMarginStat = 0.0;
  bool hasSpatialMarginStat = false;
  int spatialK1Stat = 0;
  bool hasSpatialK1Stat = false;
  double spatialMarginFh = 0.0;
  bool hasSpatialMarginFh = false;
  int spatialK1 = 0;
  bool hasSpatialK1 = false;
  int outPly = 2;
  bool hasOutPly = false;
  int outTopK = das::NN_DEFAULT_3PLY_TOPK;
  das::OutPly3Trigger outPly3Mode = das::OutPly3Trigger::Always;
  int outPly3MinHeight = das::NN_DEFAULT_3PLY_MIN_HEIGHT;
  int outPly3MinHoles = das::NN_DEFAULT_3PLY_MIN_HOLES;
  bool hasOutTopK = false;
  bool hasOutPly3Mode = false;
  bool hasOutPly3RiskThresh = false;
  bool hasTbNnFlag = false;
  bool gammaSet = false;
  bool discountModeSet = false;
  bool hasTransBlendStart = false;
  int transBlendStart = 0; // 0 = off; 1..128 = linearly blend L18->L19 on lines (start+1..129)
  bool hasTransBlendMode = false;
  das::TransBlendMode transBlendMode = das::TransBlendMode::Full;
  bool hasFhMinLine = false;
  int fhMinLine = 0; // Optional floor restricting FH TB activation to gameLines >= fhMinLine

  // NNB staged allOut search options
  int allOutPly2TopK = 0;
  bool hasAllOutPly2 = false;
  int allOutPly3BeamK1 = 0;
  int allOutPly3BeamK2 = 0;
  bool hasAllOutPly3 = false;
  bool startRtAnchor = false;

  std::string dumpGamesPath;
};

// Loaded tablebases (stationary tb/rtTb and/or finite-horizon fhTb) and NNUEs (stationary nn and
// optional finite-horizon nnFh) for a single speed regime. `nn` is always stationary SRNNV001;
// `nnFh` holds any finite-horizon override (SRNNF001 or SRNNV001).
struct RegimeModel {
  RegimeModel() = default;
  RegimeModel(const RegimeModel &) = delete;
  RegimeModel &operator=(const RegimeModel &) = delete;

  das::IndexedDasTablebase tb;
  das::IndexedDasRtTablebase rtTb;
  das::IndexedFhDasTablebase fhTb;
  das::TinyDasNet nn;
  das::TinyDasNet nnFh;
  das::SpatialNet20 spatialStat;
  das::SpatialNet20 spatialFh;
  double gamma = 0.995;
  das::DiscountMode discountMode = das::DiscountMode::PerPiece;
  double statEmptyVal = 0.0;

  bool isLoaded() const noexcept {
    return tb.isLoaded()
           || rtTb.isLoaded()
           || fhTb.isLoaded()
           || nn.isLoaded()
           || nnFh.isLoaded()
           || spatialStat.isLoaded();
  }
  bool useRtPath() const noexcept {
    return rtTb.isLoaded()
           || fhTb.isLoaded()
           || spatialStat.isLoaded()
           || (nn.isLoaded() && nn.outDim > das::NUM_PIECES)
           || (nnFh.isLoaded() && nnFh.outDim > das::NUM_PIECES);
  }
  bool hasFhTb() const noexcept { return fhTb.isLoaded(); }
  const das::IndexedDasTablebase *tbPtr() const noexcept { return tb.isLoaded() ? &tb : nullptr; }
  const das::IndexedDasRtTablebase *rtTbPtr() const noexcept {
    return rtTb.isLoaded() ? &rtTb : nullptr;
  }
  const das::IndexedFhDasTablebase *fhTbPtr() const noexcept {
    return fhTb.isLoaded() ? &fhTb : nullptr;
  }
  const das::TinyDasNet *nnPtr() const noexcept { return nn.isLoaded() ? &nn : nullptr; }
  const das::TinyDasNet *fhNnPtr() const noexcept { return nnFh.isLoaded() ? &nnFh : nnPtr(); }
  bool hasFhHorizonNn() const noexcept {
    const das::TinyDasNet *p = fhNnPtr();
    return p != nullptr && p->isFiniteHorizon();
  }
  std::string nnLabel() const {
    std::string lbl;
    if (nnFh.isLoaded()) {
      const char *fhTag = nnFh.isFiniteHorizon() ? "fh" : "on";
      lbl = nn.isLoaded() ? (std::string("on+") + fhTag) : std::string(fhTag);
    } else {
      lbl = nn.isLoaded() ? "on" : "off";
    }
    if (spatialStat.isLoaded()) {
      lbl = (lbl == "off") ? "spStat" : (lbl + "+spStat");
    }
    if (spatialFh.isLoaded()) {
      lbl = (lbl == "off") ? "spFh" : (lbl + "+spFh");
    }
    return lbl;
  }
  std::string tbLabel() const {
    if (fhTb.isLoaded()) {
      const std::string base = rtTb.isLoaded() ? "v4+fh" : (tb.isLoaded() ? "v3+fh" : "fh");
      const int span = fhTb.maxLines() - fhTb.minLines() + 1;
      char buf[64];
      if (fhTb.numSlices() < span) {
        std::snprintf(buf, sizeof(buf), "%s[%d..%d/%ds]", base.c_str(), fhTb.minLines(),
                      fhTb.maxLines(), fhTb.numSlices());
      } else {
        std::snprintf(buf, sizeof(buf), "%s[%d..%d]", base.c_str(), fhTb.minLines(),
                      fhTb.maxLines());
      }
      return std::string(buf);
    }
    return rtTb.isLoaded() ? "v4" : (tb.isLoaded() ? "v3" : "off");
  }
};

// Non-owning per-regime model pointers for a benchmark run (both point to the same RegimeModel
// in single-model mode, or distinct L18 and L19+ RegimeModels in dual full18 mode).
struct ActiveModels {
  const RegimeModel *l18 = nullptr;
  const RegimeModel *l19Plus = nullptr;

  const RegimeModel *forLevel(int level) const noexcept { return (level <= 18) ? l18 : l19Plus; }
};

struct GameOutcome {
  uint64_t score = 0;
  // Unconditional milestone scores: games topping out before a milestone record final score.
  uint64_t scoreAt120 = 0;
  uint64_t scoreAt130 = 0;
  uint64_t scoreAt140 = 0;
  uint64_t scoreAt200 = 0;
  uint64_t scoreAt220 = 0;
  uint64_t scoreAt230 = 0;
  double normTetris = 0.0;
  double empPerLine975 = 0.0;
  double endDiscPow975 = 0.0;
  uint64_t tbHits = 0;
  uint64_t allOutMoves = 0;
  uint64_t ply3Moves = 0;
  uint64_t moves220to229 = 0;
  uint64_t tbHits220to229 = 0;
  uint64_t sumMaxHeight = 0;
  int lines = 0;
  int linesAt230 = 0;
  int pieces = 0;
  int tetrisCount = 0;
  int8_t maxHAt120 = -1;
  int8_t maxHAt130 = -1;
  int8_t maxHAt140 = -1;
  bool reached120 = false;
  bool reachedTransition = false;
  bool reached140 = false;
  bool reached220 = false;
  bool reachedGoal = false;
  bool reachedKillscreen = false;
  bool reachedMaxout = false;
  bool toppedOut = false;
};

const char *modeName(BenchMode m) {
  switch (m) {
  case BenchMode::L19:
    return "l19";
  case BenchMode::L18:
    return "l18";
  case BenchMode::L19To28:
    return "l19-28";
  case BenchMode::Full18:
    return "full18";
  case BenchMode::Full19:
    return "full19";
  }
  return "unknown";
}

const char *agentName(AgentKind a) {
  switch (a) {
  case AgentKind::Eval1Ply:
    return "eval1ply";
  case AgentKind::Eval2Ply:
    return "eval2ply";
  case AgentKind::Precompute:
    return "precompute";
  case AgentKind::TbNn:
    return "tbnn";
  case AgentKind::TbNnPrecompute:
    return "tbnn-precompute";
  }
  return "unknown";
}

int resolvedLineGoal(const BenchConfig &cfg) {
  if (cfg.uncappedLines)
    return 0;
  if (cfg.maxLines.has_value())
    return *cfg.maxLines;
  if (cfg.mode == BenchMode::L19 || cfg.mode == BenchMode::L19To28)
    return 100;
  if (cfg.mode == BenchMode::L18)
    return 130;
  return 230;
}

int boardMaxHeight(const das::Board20 &b) noexcept {
  return (b.topNonEmptyRow < das::BOARD_ROWS) ? (das::BOARD_ROWS - b.topNonEmptyRow) : 0;
}

struct GameSimSlot {
  das::Rng rng{0ULL};
  GameState st{};
  das::Board20 b20 = das::Board20::empty();
  bool b20Authoritative = false;
  int curLevel = 18;
  int curP = 0;
  int nextP = 0;
  int dasCharge = 0;
  double discPow975 = 1.0;
  bool done = false;
  GameOutcome out{};
};

void initGameSlot(GameSimSlot &gs, const BenchConfig &cfg, const das::BackendContexts &bc,
                  int gameIdx) {
  const int startLevel = (cfg.mode == BenchMode::L19
                          || cfg.mode == BenchMode::L19To28
                          || cfg.mode == BenchMode::Full19)
                             ? 19
                             : 18;
  const int startLines = (cfg.mode == BenchMode::L19 || cfg.mode == BenchMode::L19To28) ? 130 : 0;
  gs.rng = das::Rng(cfg.seed + static_cast<uint64_t>(gameIdx) * 1009ULL);
  gs.st = das::board20ToGameState(das::Board20::empty(), startLevel, startLines, bc, cfg.aggro);
  gs.b20 = das::Board20::empty();
  gs.b20Authoritative = false;
  gs.curLevel = startLevel;
  gs.curP = gs.rng.sampleOpeningPiece(cfg.rngMode);
  gs.nextP = gs.rng.sampleNextPiece(cfg.rngMode, gs.curP);
  if (cfg.inputSpeed == das::InputSpeed::Hz30 || !cfg.useDas) {
    gs.dasCharge = -1;
  } else if (cfg.startRtAnchor) {
    gs.dasCharge = das::dasBucketRepresentativeCharge(1, 2);
  } else {
    gs.dasCharge = 0;
  }
  gs.discPow975 = 1.0;
  gs.done = false;
  gs.out = GameOutcome{};
}

// Advances a single game until top-out, piece/line cap, or `startLines + out.lines >=
// stopAtGameLines`.
void advanceGameUntil(GameSimSlot &gs, int stopAtGameLines, const BenchConfig &cfg,
                      const das::BackendContexts &bc, double calibratedMovesPerMs7T,
                      const ActiveModels &models,
                      const std::array<std::unique_ptr<das::DasRtMoveTables>, 4> &rtTablesByGrav,
                      das::RtDecisionWorkspace *rtWs, std::vector<LockPlacement> &m1,
                      std::vector<LockPlacement> &m2) {
  if (gs.done) {
    return;
  }
  const bool isNonStationary = (cfg.mode == BenchMode::Full18
                                || cfg.mode == BenchMode::Full19
                                || cfg.mode == BenchMode::L19To28);
  const bool stationary = !isNonStationary;
  const int startLines = (cfg.mode == BenchMode::L19 || cfg.mode == BenchMode::L19To28) ? 130 : 0;
  const int lineGoal = resolvedLineGoal(cfg);

  const das::NnSearchConfig20 outCfg{cfg.outPly, cfg.outTopK, cfg.outPly3Mode, cfg.outPly3MinHeight,
                                     cfg.outPly3MinHoles};
  auto toUnifiedRegime = [](const RegimeModel *m) {
    das::IndexedUnifiedModels::NbRegime r{};
    if (m != nullptr) {
      r.v3Tb = m->tbPtr();
      r.rtTb = m->rtTbPtr();
      r.fhTb = m->fhTbPtr();
      r.nn = m->nnPtr();
      r.nnFh = m->nnFh.isLoaded() ? &m->nnFh : nullptr;
      r.spatialStat = m->spatialStat.isLoaded() ? &m->spatialStat : nullptr;
      r.spatialFh = m->spatialFh.isLoaded() ? &m->spatialFh : nullptr;
      r.gamma = m->gamma;
      r.discountMode = m->discountMode;
      r.statEmptyVal = m->statEmptyVal;
    }
    return r;
  };
  das::IndexedUnifiedModels engineModels{};
  engineModels.nb.dualRegime = (models.l18 != models.l19Plus);
  engineModels.nb.primary = toUnifiedRegime(models.l18);
  engineModels.nb.l19Plus = toUnifiedRegime(models.l19Plus);
  for (int g = 1; g <= 3; ++g) {
    engineModels.rtTablesByGrav[static_cast<size_t>(g)] =
        rtTablesByGrav[static_cast<size_t>(g)].get();
  }
  das::UnifiedEngineConfig engineCfg{};
  engineCfg.playMode = das::PlayMode::NextBox;
  engineCfg.inputSpeed = cfg.inputSpeed;
  engineCfg.outMargin = cfg.outMargin;
  engineCfg.outMarginFh =
      cfg.hasOutMarginFh ? cfg.outMarginFh : (cfg.hasOutMargin ? cfg.outMargin : 0.04);
  engineCfg.spatialMarginStat = cfg.spatialMarginStat;
  engineCfg.spatialK1Stat = cfg.spatialK1Stat;
  engineCfg.spatialMarginFh = cfg.spatialMarginFh;
  engineCfg.spatialK1 = cfg.spatialK1;
  engineCfg.outCfg = outCfg;
  engineCfg.rngMode = cfg.rngMode;
  engineCfg.aggro = cfg.aggro;
  engineCfg.enableHorizonRouting = isNonStationary;
  engineCfg.stationaryAfterState = stationary;
  engineCfg.transBlendStart = (cfg.mode == BenchMode::Full18) ? cfg.transBlendStart : 0;
  engineCfg.transBlendMode = cfg.transBlendMode;
  engineCfg.fhMinLine = cfg.hasFhMinLine ? cfg.fhMinLine : 0;

  const das::StepDiscountTable20 disc975 =
      das::StepDiscountTable20::make(0.975, das::DiscountMode::PerLine);
  auto &rng = gs.rng;
  auto &st = gs.st;
  auto &b20 = gs.b20;
  auto &b20Authoritative = gs.b20Authoritative;
  auto &curLevel = gs.curLevel;
  auto &curP = gs.curP;
  auto &nextP = gs.nextP;
  auto &dasCharge = gs.dasCharge;
  auto &out = gs.out;

  while (out.pieces < cfg.maxPieces) {
    if (lineGoal > 0 && out.lines >= lineGoal) {
      gs.done = true;
      break;
    }
    if (startLines + out.lines >= stopAtGameLines) {
      return;
    }

    int cleared = 0;
    const RegimeModel *activeModel = models.forLevel(curLevel);
    const bool useRtTbPath = (activeModel != nullptr) && activeModel->useRtPath();

    if (cfg.agent == AgentKind::Eval2Ply) {
      out.sumMaxHeight += static_cast<uint64_t>(boardMaxHeight(das::gameStateToBoard20(st)));
      das::Eval2PlyResult er =
          das::chooseEval2PlyMove(st, curP, nextP, bc, cfg.aggro, stationary, m1, m2);
      if (!er.hasMove) {
        out.toppedOut = true;
        break;
      }
      cleared = er.linesCleared;
      st = er.afterState;
      curLevel = st.level;
    } else if (cfg.agent == AgentKind::Precompute) {
      out.sumMaxHeight += static_cast<uint64_t>(boardMaxHeight(das::gameStateToBoard20(st)));
      das::PrecomputeOptions opts;
      opts.inputSpeed = cfg.inputSpeed;
      opts.dasCharge = (cfg.inputSpeed == das::InputSpeed::Hz30) ? -1 : dasCharge;
      opts.reactionTime = (out.pieces == 0) ? 0 : cfg.reactionTime;
      opts.playoutCount = cfg.playoutCount;
      opts.playoutLength = cfg.playoutLength;
      opts.pruningBreadth = cfg.pruningBreadth;
      opts.calibratedMovesPerMs7T = calibratedMovesPerMs7T;
      opts.aggro = cfg.aggro;
      opts.stationaryLevel = stationary;

      das::PrecomputeMoveResult pr = das::chooseProductionPrecomputeMove(st, curP, nextP, opts, bc);
      if (!pr.hasMove) {
        out.toppedOut = true;
        break;
      }
      cleared = pr.linesCleared;
      dasCharge = (cfg.inputSpeed == das::InputSpeed::Hz30 || !cfg.useDas) ? -1 : pr.dasChargeAfter;
      st = pr.afterState;
      curLevel = st.level;
    } else if (cfg.agent == AgentKind::TbNn && !useRtTbPath) {
      if (!b20Authoritative) {
        b20 = das::gameStateToBoard20(st);
        b20Authoritative = true;
      }
      out.sumMaxHeight += static_cast<uint64_t>(boardMaxHeight(b20));
      const int gravity = das::getGravity20(curLevel);
      das::HybridMoveChoice20 ch = das::chooseHybridMove20(
          b20, curP, nextP, gravity, activeModel->gamma, activeModel->tbPtr(), activeModel->nnPtr(),
          cfg.outMargin, cfg.rngMode, outCfg, activeModel->discountMode, cfg.inputSpeed);
      if (!ch.found) {
        out.toppedOut = true;
        break;
      }
      cleared = ch.linesCleared;
      if (ch.chosenInTb)
        out.tbHits++;
      const int gameLines = startLines + out.lines;
      if (isNonStationary
          && gameLines >= FULL18_ENDGAME_LO
          && gameLines < FULL18_KILLSCREEN_LINES) {
        out.moves220to229++;
        if (ch.chosenInTb)
          out.tbHits220to229++;
      }
      if (ch.usedAllOutFallback)
        out.allOutMoves++;
      if (ch.usedPly3)
        out.ply3Moves++;
      b20 = das::Board20::fromRows(ch.afterRows);
      if (!stationary && cleared > 0) {
        curLevel = das::getLevelAfterLineClears20(curLevel, gameLines, cleared);
      }
    } else {
      if (b20Authoritative) {
        st = das::board20ToGameState(b20, curLevel, startLines + out.lines, bc, cfg.aggro);
        if (cfg.useDas) {
          dasCharge = DAS_CHARGE_MAX;
        }
        b20Authoritative = false;
      }
      out.sumMaxHeight += static_cast<uint64_t>(boardMaxHeight(das::gameStateToBoard20(st)));
      engineCfg.dasCharge = dasCharge;
      engineCfg.reactionTime =
          (cfg.agent == AgentKind::TbNn || (!cfg.startRtAnchor && out.pieces == 0))
              ? 0
              : cfg.reactionTime;
      const int gameLines = startLines + out.lines;
      const das::UnifiedMoveResult um =
          das::chooseUnifiedDasMove(st, curP, nextP, engineModels, engineCfg, rtWs, bc);
      assert(um.error == nullptr);
      const das::TbNnPrecomputeResult &pr = um.move;
      if (!pr.hasMove) {
        out.toppedOut = true;
        break;
      }
      cleared = pr.linesCleared;
      dasCharge = cfg.useDas ? pr.dasChargeAfter : -1;
      if (pr.chosenInTb)
        out.tbHits++;
      if (isNonStationary
          && gameLines >= FULL18_ENDGAME_LO
          && gameLines < FULL18_KILLSCREEN_LINES) {
        out.moves220to229++;
        if (pr.chosenInTb)
          out.tbHits220to229++;
      }
      if (pr.usedAllOutFallback)
        out.allOutMoves++;
      if (pr.usedPly3)
        out.ply3Moves++;
      st = pr.afterState;
      curLevel = st.level;
    }

    if (cleared > 0 && cleared <= 4) {
      const int prevLines = out.lines;
      const int prevGameLines = startLines + prevLines;
      out.lines += cleared;
      const int newGameLines = startLines + out.lines;
      out.score += static_cast<uint64_t>(das::nesRawScore(cleared, curLevel));
      if (cfg.mode == BenchMode::Full18) {
        const bool crossed120 =
            (prevGameLines < FULL18_TRANS_WINDOW_LO && newGameLines >= FULL18_TRANS_WINDOW_LO);
        const bool crossed130 =
            (prevGameLines < FULL18_TRANSITION_LINES && newGameLines >= FULL18_TRANSITION_LINES);
        const bool crossed140 =
            (prevGameLines < FULL18_TRANS_WINDOW_HI && newGameLines >= FULL18_TRANS_WINDOW_HI);
        const int8_t postMaxH = (crossed120 || crossed130 || crossed140)
                                    ? static_cast<int8_t>(boardMaxHeight(
                                          b20Authoritative ? b20 : das::gameStateToBoard20(st)))
                                    : static_cast<int8_t>(-1);
        if (crossed120) {
          out.scoreAt120 = out.score;
          out.maxHAt120 = postMaxH;
        }
        if (crossed130) {
          out.scoreAt130 = out.score;
          out.maxHAt130 = postMaxH;
        }
        if (crossed140) {
          out.scoreAt140 = out.score;
          out.maxHAt140 = postMaxH;
        }
      } else if (cfg.mode == BenchMode::Full19) {
        if (prevGameLines < FULL18_TRANS_WINDOW_HI && newGameLines >= FULL18_TRANS_WINDOW_HI) {
          out.scoreAt140 = out.score;
          out.maxHAt140 = static_cast<int8_t>(
              boardMaxHeight(b20Authoritative ? b20 : das::gameStateToBoard20(st)));
        }
      }
      if (isNonStationary) {
        if (prevGameLines < FULL18_ENDGAME_200 && newGameLines >= FULL18_ENDGAME_200) {
          out.scoreAt200 = out.score;
        }
        if (prevGameLines < FULL18_ENDGAME_LO && newGameLines >= FULL18_ENDGAME_LO) {
          out.scoreAt220 = out.score;
        }
        if (prevGameLines < FULL18_KILLSCREEN_LINES && newGameLines >= FULL18_KILLSCREEN_LINES) {
          out.scoreAt230 = out.score;
          out.linesAt230 = newGameLines;
        }
      }
      out.empPerLine975 += gs.discPow975 * das::REWARD_NORM_TETRIS[cleared];
      out.normTetris += das::REWARD_NORM_TETRIS[cleared];
      if (cleared == 4)
        out.tetrisCount++;
    }
    gs.discPow975 *= disc975.f[(cleared >= 0 && cleared <= 4) ? cleared : 0];
    out.pieces++;
    curP = nextP;
    nextP = rng.sampleNextPiece(cfg.rngMode, curP);
  }
  gs.done = true;
}

GameOutcome finalizeGameSlot(GameSimSlot &gs, const BenchConfig &cfg) {
  const bool isNonStationary = (cfg.mode == BenchMode::Full18
                                || cfg.mode == BenchMode::Full19
                                || cfg.mode == BenchMode::L19To28);
  const int startLines = (cfg.mode == BenchMode::L19 || cfg.mode == BenchMode::L19To28) ? 130 : 0;
  const int lineGoal = resolvedLineGoal(cfg);
  GameOutcome &out = gs.out;
  const int finalGameLines = startLines + out.lines;
  if (cfg.mode == BenchMode::Full18) {
    if (finalGameLines < FULL18_TRANS_WINDOW_LO)
      out.scoreAt120 = out.score;
    if (finalGameLines < FULL18_TRANSITION_LINES)
      out.scoreAt130 = out.score;
    if (finalGameLines < FULL18_TRANS_WINDOW_HI)
      out.scoreAt140 = out.score;
  } else if (cfg.mode == BenchMode::Full19) {
    if (finalGameLines < FULL18_TRANS_WINDOW_HI)
      out.scoreAt140 = out.score;
  }
  if (isNonStationary) {
    if (finalGameLines < FULL18_ENDGAME_200)
      out.scoreAt200 = out.score;
    if (finalGameLines < FULL18_ENDGAME_LO)
      out.scoreAt220 = out.score;
    if (finalGameLines < FULL18_KILLSCREEN_LINES)
      out.scoreAt230 = out.score;
  }
  out.endDiscPow975 = out.toppedOut ? 0.0 : gs.discPow975;
  out.reached120 = (cfg.mode == BenchMode::Full18) && (finalGameLines >= FULL18_TRANS_WINDOW_LO);
  out.reachedTransition = (cfg.mode == BenchMode::Full18 || cfg.mode == BenchMode::L18)
                          && (out.lines >= FULL18_TRANSITION_LINES);
  out.reached140 = (cfg.mode == BenchMode::Full18 || cfg.mode == BenchMode::Full19)
                   && (finalGameLines >= FULL18_TRANS_WINDOW_HI);
  out.reached220 = isNonStationary && (finalGameLines >= FULL18_ENDGAME_LO);
  out.reachedKillscreen = isNonStationary && (finalGameLines >= FULL18_KILLSCREEN_LINES);
  out.reachedGoal = (lineGoal > 0) && (out.lines >= lineGoal);
  out.reachedMaxout = (out.score >= 999999ULL);
  return out;
}

GameOutcome
runSingleGame(const BenchConfig &cfg, const das::BackendContexts &bc, double calibratedMovesPerMs7T,
              const ActiveModels &models,
              const std::array<std::unique_ptr<das::DasRtMoveTables>, 4> &rtTablesByGrav,
              das::RtDecisionWorkspace *rtWs, int gameIdx, std::vector<LockPlacement> &m1,
              std::vector<LockPlacement> &m2) {
  GameSimSlot gs;
  initGameSlot(gs, cfg, bc, gameIdx);
  advanceGameUntil(gs, std::numeric_limits<int>::max(), cfg, bc, calibratedMovesPerMs7T, models,
                   rtTablesByGrav, rtWs, m1, m2);
  return finalizeGameSlot(gs, cfg);
}

double percentileSorted(const std::vector<double> &sortedVals, double q) {
  if (sortedVals.empty())
    return 0.0;
  const double pos = q * static_cast<double>(sortedVals.size() - 1);
  const size_t lo = static_cast<size_t>(pos);
  const size_t hi = std::min(sortedVals.size() - 1, lo + 1);
  const double frac = pos - static_cast<double>(lo);
  return sortedVals[lo] * (1.0 - frac) + sortedVals[hi] * frac;
}

// Holds an O(1) memory-mapped tablebase handle during header/CLI validation so large
// FlatBoardIndex builds only run after all regimes and flags pass validation.
struct StagedRegimeTb {
  das::MappedDasTablebase mappedTb;
  das::MappedDasRtTablebase mappedRtTb;
  das::MappedFhDasTablebase mappedFhTb;
  const char *fhSourceFlag = "";

  bool hasStationaryFallback(const RegimeModel &model) const noexcept {
    return mappedRtTb.isLoaded()
           || mappedTb.isLoaded()
           || model.nn.isLoaded()
           || model.spatialStat.isLoaded();
  }
  bool hasStationaryRt(const RegimeModel &model) const noexcept {
    return mappedRtTb.isLoaded()
           || model.spatialStat.isLoaded()
           || (model.nn.isLoaded() && model.nn.outDim > das::NUM_PIECES);
  }
  bool useRtPath(const RegimeModel &model) const noexcept {
    return hasStationaryRt(model)
           || mappedFhTb.isLoaded()
           || (model.nnFh.isLoaded() && model.nnFh.outDim > das::NUM_PIECES);
  }
  int dasBuckets(const RegimeModel &model) const noexcept {
    if (mappedFhTb.isLoaded()) {
      return mappedFhTb.numDasBuckets();
    }
    return das::resolveRtBucketCount(mappedRtTb.isLoaded() ? &mappedRtTb : nullptr, model.nnPtr(),
                                     model.spatialStat.isLoaded() ? &model.spatialStat : nullptr);
  }
};

struct RegimeCliSpec {
  const std::string &tbPath;
  const std::string &nnPath;
  const std::string &fhTbPath;
  const std::string &fhNnPath;
  const std::string &spatialStatPath;
  std::optional<int> expectedLevel;
  const char *tbFlag;
  const char *nnFlag;
  const char *fhFlag;
  const char *fhNnFlag;
  const char *spatialStatFlag;
  bool allowFhNnOnMainFlag = false;
};

bool stageRegimeModel(const RegimeCliSpec &spec, const BenchConfig &cfg, RegimeModel &out,
                      StagedRegimeTb &staged, das::cli::InputSpeedResolver &speedResolver) {
  out.gamma = cfg.gamma;
  out.discountMode = cfg.discountMode;
  std::string effectiveFhTbPath = spec.fhTbPath;
  const char *effectiveFhFlag = spec.fhFlag;
  const bool isNonStationary = (cfg.mode == BenchMode::Full18
                                || cfg.mode == BenchMode::Full19
                                || cfg.mode == BenchMode::L19To28);

  if (!spec.tbPath.empty()) {
    auto openAndValidateMapped = [&](auto &mapped, const char *fmtPrefix) -> bool {
      std::string err;
      if (!mapped.open(spec.tbPath, &err, /*verifyRecords=*/false)) {
        fprintf(stderr, "Error loading %s%s: %s\n", fmtPrefix, spec.tbFlag, err.c_str());
        return false;
      }
      if (mapped.rngMode() != cfg.rngMode) {
        fprintf(stderr, "Error: %s rng (%s) does not match --rng=%s\n", spec.tbFlag,
                das::rngModeName(mapped.rngMode()), das::rngModeName(cfg.rngMode));
        return false;
      }
      if (spec.expectedLevel.has_value() && mapped.level() != *spec.expectedLevel) {
        fprintf(stderr, "Error: %s level (%d) does not match expected level %d\n", spec.tbFlag,
                mapped.level(), *spec.expectedLevel);
        return false;
      }
      if (cfg.gammaSet && std::abs(mapped.gamma() - cfg.gamma) > 1e-9) {
        fprintf(stderr, "Error: --gamma (%.5f) does not match %s gamma (%.5f)\n", cfg.gamma,
                spec.tbFlag, mapped.gamma());
        return false;
      }
      if (cfg.discountModeSet && mapped.discountMode() != cfg.discountMode) {
        fprintf(stderr, "Error: --discount-mode (%s) does not match %s (%s)\n",
                das::discountModeName(cfg.discountMode), spec.tbFlag,
                das::discountModeName(mapped.discountMode()));
        return false;
      }
      out.gamma = mapped.gamma();
      out.discountMode = mapped.discountMode();
      return true;
    };

    const std::string magic = das::peekFileMagic(spec.tbPath);
    if (magic == std::string(das::TABLEBASE_FH_MAGIC, 8)) {
      if (!effectiveFhTbPath.empty()) {
        fprintf(stderr, "Error: %s is already an SRTBS001 tablebase; cannot also pass %s\n",
                spec.tbFlag, spec.fhFlag);
        return false;
      }
      effectiveFhTbPath = spec.tbPath;
      effectiveFhFlag = spec.tbFlag;
    } else if (magic == std::string(das::TABLEBASE_V4_MAGIC, 8)) {
      if (!openAndValidateMapped(staged.mappedRtTb, "SRTBV004 "))
        return false;
      if (!speedResolver.checkOrAdopt(das::InputSpeed::Hz10, spec.tbFlag))
        return false;
    } else {
      if (!openAndValidateMapped(staged.mappedTb, ""))
        return false;
      if (!speedResolver.checkOrAdopt(staged.mappedTb.inputSpeed(), spec.tbFlag))
        return false;
    }
  }
  staged.fhSourceFlag = effectiveFhFlag;
  if (!effectiveFhTbPath.empty()) {
    if (!isNonStationary) {
      fprintf(stderr,
              "Error: SRTBS001 %s requires a non-stationary mode (--mode=l19-28, --mode=full18, or "
              "--mode=full19)\n",
              effectiveFhFlag);
      return false;
    }
    if (!speedResolver.checkOrAdopt(das::InputSpeed::Hz10, effectiveFhFlag))
      return false;
    std::string err;
    if (!staged.mappedFhTb.open(effectiveFhTbPath, &err, /*verifyKeys=*/false)) {
      fprintf(stderr, "Error loading SRTBS001 %s: %s\n", effectiveFhFlag, err.c_str());
      return false;
    }
    if (staged.mappedFhTb.rngMode() != cfg.rngMode) {
      fprintf(stderr, "Error: %s rng (%s) does not match --rng=%s\n", effectiveFhFlag,
              das::rngModeName(staged.mappedFhTb.rngMode()), das::rngModeName(cfg.rngMode));
      return false;
    }
    if (spec.expectedLevel.has_value() && staged.mappedFhTb.levelBand() != *spec.expectedLevel) {
      fprintf(stderr, "Error: %s levelBand (%d) does not match expected level %d\n",
              effectiveFhFlag, staged.mappedFhTb.levelBand(), *spec.expectedLevel);
      return false;
    }
    if (staged.mappedRtTb.isLoaded()
        && staged.mappedFhTb.numDasBuckets() != staged.mappedRtTb.numDasBuckets()) {
      fprintf(stderr, "Error: %s K=%d does not match %s K=%d\n", effectiveFhFlag,
              staged.mappedFhTb.numDasBuckets(), spec.tbFlag, staged.mappedRtTb.numDasBuckets());
      return false;
    }
    if (staged.mappedRtTb.isLoaded()
        && !das::moveSearchHeaderRulesMatch(staged.mappedRtTb.header(),
                                            staged.mappedFhTb.header())) {
      fprintf(stderr, "Error: %s move-search rules do not match %s\n", effectiveFhFlag,
              spec.tbFlag);
      return false;
    }
    if (staged.mappedTb.isLoaded()) {
      fprintf(stderr, "Error: %s (SRTBS001) cannot be paired with 0-frame SRTBV003 %s\n",
              effectiveFhFlag, spec.tbFlag);
      return false;
    }
  }
  if (!spec.nnPath.empty()) {
    std::string err;
    das::TinyDasNet loadedNn;
    if (!loadedNn.loadForMode(spec.nnPath, das::PlayMode::NextBox, &err)) {
      fprintf(stderr, "Error loading %s: %s\n", spec.nnFlag, err.c_str());
      return false;
    }
    if (loadedNn.rngMode != cfg.rngMode) {
      fprintf(stderr, "Error: %s rng (%s) does not match --rng=%s\n", spec.nnFlag,
              das::rngModeName(loadedNn.rngMode), das::rngModeName(cfg.rngMode));
      return false;
    }
    if (!speedResolver.checkOrAdopt(loadedNn.inputSpeed, spec.nnFlag)) {
      return false;
    }
    if (loadedNn.inputSpeed != das::InputSpeed::Hz10
        && (loadedNn.outDim > das::NUM_PIECES || loadedNn.isFiniteHorizon())) {
      fprintf(stderr, "Error: %s 30hz NNUE is only supported for stationary 0f (outDim=7)\n",
              spec.nnFlag);
      return false;
    }
    const int targetLevel =
        spec.expectedLevel.has_value()
            ? *spec.expectedLevel
            : (staged.mappedRtTb.isLoaded()
                   ? staged.mappedRtTb.level()
                   : (staged.mappedTb.isLoaded()
                          ? staged.mappedTb.level()
                          : (staged.mappedFhTb.isLoaded() ? staged.mappedFhTb.levelBand() : 0)));
    if (targetLevel != 0 && !das::nnLevelMatches(loadedNn, targetLevel)) {
      fprintf(stderr, "Error: %s (fv=%u, level=%u) is incompatible with target level %d\n",
              spec.nnFlag, loadedNn.featureVersion, static_cast<unsigned>(loadedNn.trainedLevel),
              targetLevel);
      return false;
    }
    if (loadedNn.isFiniteHorizon()) {
      const bool fhOnly = staged.mappedFhTb.isLoaded()
                          && !staged.mappedRtTb.isLoaded()
                          && !staged.mappedTb.isLoaded();
      if (!spec.allowFhNnOnMainFlag || !fhOnly) {
        fprintf(stderr,
                "Error: %s is an %s finite-horizon net (use %s with an SRTBS001 tablebase, "
                "or pass %s to --nn only in single-regime SRTBS001-only mode)\n",
                spec.nnFlag, loadedNn.formatMagicTag(), spec.fhNnFlag, loadedNn.formatMagicTag());
        return false;
      }
      if (!spec.fhNnPath.empty()) {
        fprintf(stderr, "Error: %s is already an %s net; cannot also pass %s\n", spec.nnFlag,
                loadedNn.formatMagicTag(), spec.fhNnFlag);
        return false;
      }
      if (!das::nnSupportsDasBuckets(loadedNn, staged.mappedFhTb.numDasBuckets())) {
        fprintf(stderr, "Error: %s outDim (%d) is incompatible with SRTBS001 %s K=%d\n",
                spec.nnFlag, loadedNn.outDim, effectiveFhFlag, staged.mappedFhTb.numDasBuckets());
        return false;
      }
      // Route SRNNF001 into out.nnFh so out.nn always holds stationary SRNNV001 only.
      out.nnFh = std::move(loadedNn);
    } else {
      if (staged.mappedRtTb.isLoaded()
          && !das::nnSupportsDasBuckets(loadedNn, staged.mappedRtTb.numDasBuckets())) {
        fprintf(stderr, "Error: %s outDim (%d) is incompatible with SRTBV004 %s K=%d\n",
                spec.nnFlag, loadedNn.outDim, spec.tbFlag, staged.mappedRtTb.numDasBuckets());
        return false;
      }
      if (staged.mappedFhTb.isLoaded()
          && !das::nnSupportsDasBuckets(loadedNn, staged.mappedFhTb.numDasBuckets())) {
        fprintf(stderr, "Error: %s outDim (%d) is incompatible with SRTBS001 %s K=%d\n",
                spec.nnFlag, loadedNn.outDim, effectiveFhFlag, staged.mappedFhTb.numDasBuckets());
        return false;
      }
      if (staged.mappedTb.isLoaded() && loadedNn.outDim != das::NUM_PIECES) {
        fprintf(stderr, "Error: %s outDim (%d) must be %d when paired with SRTBV003 %s\n",
                spec.nnFlag, loadedNn.outDim, das::NUM_PIECES, spec.tbFlag);
        return false;
      }
      out.nn = std::move(loadedNn);
    }
  }
  if (!spec.fhNnPath.empty()) {
    if (!staged.mappedFhTb.isLoaded()) {
      fprintf(stderr, "Error: %s requires an SRTBS001 finite-horizon tablebase (%s)\n",
              spec.fhNnFlag, spec.fhFlag);
      return false;
    }
    std::string err;
    if (!out.nnFh.loadForMode(spec.fhNnPath, das::PlayMode::NextBox, &err)) {
      fprintf(stderr, "Error loading %s: %s\n", spec.fhNnFlag, err.c_str());
      return false;
    }
    if (out.nnFh.rngMode != cfg.rngMode) {
      fprintf(stderr, "Error: %s rng (%s) does not match --rng=%s\n", spec.fhNnFlag,
              das::rngModeName(out.nnFh.rngMode), das::rngModeName(cfg.rngMode));
      return false;
    }
    if (!speedResolver.checkOrAdopt(out.nnFh.inputSpeed, spec.fhNnFlag)) {
      return false;
    }
    const int fhTargetLevel =
        spec.expectedLevel.has_value() ? *spec.expectedLevel : staged.mappedFhTb.levelBand();
    if (fhTargetLevel != 0 && !das::nnLevelMatches(out.nnFh, fhTargetLevel)) {
      fprintf(stderr, "Error: %s (fv=%u, level=%u) is incompatible with target level %d\n",
              spec.fhNnFlag, out.nnFh.featureVersion, static_cast<unsigned>(out.nnFh.trainedLevel),
              fhTargetLevel);
      return false;
    }
    if (!das::nnSupportsDasBuckets(out.nnFh, staged.mappedFhTb.numDasBuckets())) {
      fprintf(stderr, "Error: %s outDim (%d) is incompatible with SRTBS001 %s K=%d\n",
              spec.fhNnFlag, out.nnFh.outDim, effectiveFhFlag, staged.mappedFhTb.numDasBuckets());
      return false;
    }
  }
  if (!spec.spatialStatPath.empty()) {
    if (staged.mappedTb.isLoaded()) {
      fprintf(stderr, "Error: %s requires RT mode (incompatible with 0-frame SRTBV003 %s)\n",
              spec.spatialStatFlag, spec.tbFlag);
      return false;
    }
    if (!speedResolver.checkOrAdopt(das::InputSpeed::Hz10, spec.spatialStatFlag)) {
      return false;
    }
    std::string spErr;
    if (!out.spatialStat.load(spec.spatialStatPath, &spErr)) {
      fprintf(stderr, "Error loading %s: %s\n", spec.spatialStatFlag, spErr.c_str());
      return false;
    }
    if (out.spatialStat.isFiniteHorizon() || !out.spatialStat.supportsDasK2()) {
      fprintf(stderr, "Error: %s must be a stationary K=2 SRSPN001 net\n", spec.spatialStatFlag);
      return false;
    }
    if (staged.mappedRtTb.isLoaded() && staged.mappedRtTb.numDasBuckets() != 2) {
      fprintf(stderr, "Error: %s requires K=2 SRTBV004 (%s has K=%d)\n", spec.spatialStatFlag,
              spec.tbFlag, staged.mappedRtTb.numDasBuckets());
      return false;
    }
    if (staged.mappedFhTb.isLoaded() && staged.mappedFhTb.numDasBuckets() != 2) {
      fprintf(stderr, "Error: %s requires K=2 SRTBS001 (%s has K=%d)\n", spec.spatialStatFlag,
              effectiveFhFlag, staged.mappedFhTb.numDasBuckets());
      return false;
    }
    if (out.nn.isLoaded() && out.nn.numDasBuckets() >= 2 && out.nn.numDasBuckets() != 2) {
      fprintf(stderr, "Error: %s requires K=2 NNUE (%s has K=%d)\n", spec.spatialStatFlag,
              spec.nnFlag, out.nn.numDasBuckets());
      return false;
    }
    printf("Loaded stationary spatial net (%s): %s (spatialMarginStat=%.4f, spatialK1Stat=%d, "
           "VECLIB_MAXIMUM_THREADS=%s)\n",
           spec.spatialStatFlag, spec.spatialStatPath.c_str(), cfg.spatialMarginStat,
           cfg.spatialK1Stat,
           std::getenv("VECLIB_MAXIMUM_THREADS") ? std::getenv("VECLIB_MAXIMUM_THREADS") : "unset");
  }
  return true;
}

bool finishIndexRegimeModel(const char *tbFlag, const char *fhFlag, StagedRegimeTb &staged,
                            RegimeModel &out) {
  std::string err;
  if (staged.mappedRtTb.isLoaded()) {
    staged.mappedRtTb.adviseSequential();
    const bool ok = out.rtTb.buildFromMapped(staged.mappedRtTb, &err);
    staged.mappedRtTb.adviseDontNeed();
    staged.mappedRtTb.close();
    if (!ok) {
      fprintf(stderr, "Error indexing SRTBV004 %s: %s\n", tbFlag, err.c_str());
      return false;
    }
  } else if (staged.mappedTb.isLoaded()) {
    staged.mappedTb.adviseSequential();
    const bool ok = out.tb.buildFromMapped(staged.mappedTb, &err);
    staged.mappedTb.adviseDontNeed();
    staged.mappedTb.close();
    if (!ok) {
      fprintf(stderr, "Error indexing %s: %s\n", tbFlag, err.c_str());
      return false;
    }
  }
  if (staged.mappedFhTb.isLoaded()) {
    const bool ok = out.fhTb.buildFromMapped(std::move(staged.mappedFhTb), &err);
    if (!ok) {
      fprintf(stderr, "Error indexing SRTBS001 %s: %s\n", fhFlag, err.c_str());
      return false;
    }
  }
  const das::TinyDasNet *fhNn = out.fhNnPtr();
  if (out.rtTb.isLoaded() && out.rtTb.emptyBoardValue() > 0.0) {
    out.statEmptyVal = out.rtTb.emptyBoardValue();
  } else if (out.tb.isLoaded() && out.tb.emptyBoardValue() > 0.0) {
    out.statEmptyVal = out.tb.emptyBoardValue();
  } else if (fhNn != nullptr && !fhNn->isFiniteHorizon() && out.fhTb.isLoaded()) {
    out.statEmptyVal =
        das::evalNnEmptyBoardExpectedRt(*fhNn, out.fhTb.numDasBuckets(), out.fhTb.rngMode());
  }
  return true;
}

struct NnbGameOutcome {
  int64_t score = 0;
  int lines = 0;
  int tetrisLines = 0;
  int pieces = 0;
  bool reachedGoal = false;
  bool toppedOut = false;
  uint64_t sumMaxH = 0;
  uint64_t tbHits = 0;
  uint64_t allOutMoves = 0;
  uint64_t ply2Moves = 0;
  uint64_t ply2TbReentries = 0;
  uint64_t ply3Moves = 0;
  uint64_t ply3TbReentries = 0;
  double empPerLine975 = 0.0;
  double empPerLine985 = 0.0;
};

struct MeanAndSe {
  double mean = 0.0;
  double se = 0.0;
};

template <typename Getter>
MeanAndSe computeNnbMeanAndSe(const std::vector<NnbGameOutcome> &outcomes, Getter &&get) noexcept {
  if (outcomes.empty()) {
    return {};
  }
  const double dn = static_cast<double>(outcomes.size());
  double sum = 0.0;
  for (const auto &o : outcomes) {
    sum += get(o);
  }
  const double mean = sum / dn;
  if (outcomes.size() <= 1) {
    return {mean, 0.0};
  }
  double sumSqDiff = 0.0;
  for (const auto &o : outcomes) {
    const double d = get(o) - mean;
    sumSqDiff += d * d;
  }
  return {mean, std::sqrt((sumSqDiff / (dn - 1.0)) / dn)};
}

bool validateDumpGamesPath(const std::string &path) {
  if (path.empty()) {
    return true;
  }
  const std::filesystem::path p(path);
  const std::filesystem::path parent = p.parent_path();
  std::error_code ec;
  if (!parent.empty() && !std::filesystem::is_directory(parent, ec)) {
    fprintf(stderr, "Error: --dump-games parent directory does not exist: %s\n",
            parent.string().c_str());
    return false;
  }
  if (std::filesystem::is_directory(p, ec)) {
    fprintf(stderr, "Error: --dump-games path is a directory: %s\n", path.c_str());
    return false;
  }
  return true;
}

template <typename OutcomeT, typename RowGetter>
bool writeGamesCsv(const std::string &path, uint64_t baseSeed,
                   const std::vector<OutcomeT> &outcomes, RowGetter &&getRow) {
  if (path.empty()) {
    return true;
  }
  const std::string tmpPath = path + ".tmp";
  FILE *f = std::fopen(tmpPath.c_str(), "wb");
  if (f == nullptr) {
    fprintf(stderr, "Error: failed to open --dump-games output '%s' for writing\n",
            tmpPath.c_str());
    return false;
  }
  bool ok =
      (std::fprintf(f, "game_idx,seed,score,lines,pieces,tetris_lines,reached_goal,topped_out\n")
       > 0);
  for (size_t g = 0; ok && g < outcomes.size(); ++g) {
    const uint64_t gameSeed = baseSeed + static_cast<uint64_t>(g) * 1009ULL;
    const auto row = getRow(outcomes[g]);
    ok = (std::fprintf(f, "%zu,%llu,%llu,%d,%d,%d,%d,%d\n", g,
                       static_cast<unsigned long long>(gameSeed),
                       static_cast<unsigned long long>(row.score), row.lines, row.pieces,
                       row.tetrisLines, row.reachedGoal ? 1 : 0, row.toppedOut ? 1 : 0)
          > 0);
  }
  if (std::fflush(f) != 0) {
    ok = false;
  }
  if (std::fclose(f) != 0) {
    ok = false;
  }
  if (!ok) {
    std::remove(tmpPath.c_str());
    fprintf(stderr, "Error: failed writing --dump-games CSV '%s'\n", path.c_str());
    return false;
  }
  if (std::rename(tmpPath.c_str(), path.c_str()) != 0) {
    std::remove(tmpPath.c_str());
    fprintf(stderr, "Error: failed renaming temp CSV '%s' -> '%s'\n", tmpPath.c_str(),
            path.c_str());
    return false;
  }
  return true;
}

void printDualBucketRtOodProbes(const char *tag, const RegimeModel &model) {
  if (!model.rtTb.isLoaded() || !model.nn.isLoaded() || model.nn.isFiniteHorizon()) {
    return;
  }
  const int K = model.rtTb.numDasBuckets();
  if (K != 2 || model.nn.outDim != das::NUM_PIECES * 2) {
    return;
  }
  auto makeClean = [](int h) {
    std::array<uint16_t, das::BOARD_ROWS> rows{};
    for (int r = das::BOARD_ROWS - h; r < das::BOARD_ROWS; ++r) {
      rows[static_cast<size_t>(r)] = 0x3FEU; // 9 cols filled, col 9 well open
    }
    return rows;
  };
  auto makeHoled = [](int h, int holeCount) {
    std::array<uint16_t, das::BOARD_ROWS> rows{};
    const uint16_t mask9 = 0x3FEU;
    for (int r = das::BOARD_ROWS - h; r < das::BOARD_ROWS; ++r) {
      rows[static_cast<size_t>(r)] = mask9;
    }
    for (int k = 0; k < holeCount && k < h - 1; ++k) {
      const int r = das::BOARD_ROWS - 1 - k;
      const int c = (k * 3) % 8;
      rows[static_cast<size_t>(r)] &= static_cast<uint16_t>(~(1U << (9 - c)));
    }
    return rows;
  };
  auto makeSpire = []() {
    std::array<uint16_t, das::BOARD_ROWS> rows{};
    for (int r = 2; r < das::BOARD_ROWS; ++r) {
      rows[static_cast<size_t>(r)] = 0x070U; // center spire H=18
    }
    return rows;
  };
  struct Probe {
    const char *name;
    std::array<uint16_t, das::BOARD_ROWS> rows;
  };
  const std::array<Probe, 7> probes = {{
      {"empty", {}},
      {"clean_H8", makeClean(8)},
      {"clean_H12", makeClean(12)},
      {"clean_H14", makeClean(14)},
      {"clean_H16", makeClean(16)},
      {"3hole_H12", makeHoled(12, 3)},
      {"spire_H18", makeSpire()},
  }};
  for (int kb = 1; kb >= 0; --kb) {
    printf("OOD probes [%s, dasBucket=%d]:", tag, kb);
    for (const auto &p : probes) {
      float nnRow[das::MAX_RT_VALUES_PER_BOARD] = {};
      das::evalNnRtRow(model.nn, p.rows.data(), K, nnRow);
      double acc = 0.0;
      for (int c = 0; c < das::NUM_PIECES; ++c) {
        acc += das::openingPieceProb(model.nn.rngMode, c)
               * static_cast<double>(nnRow[das::rtValueIndex(c, kb, K)]);
      }
      printf(" %s=%.4f", p.name, acc);
    }
    printf("\n");
  }
}

const char *deathDecadeBinName(bool toppedOut, int finalGameLines) noexcept {
  if (!toppedOut) {
    return "alive";
  }
  if (finalGameLines < FULL18_TRANS_WINDOW_LO) {
    return "0-119";
  }
  if (finalGameLines < FULL18_TRANSITION_LINES) {
    return "120-129";
  }
  if (finalGameLines < FULL18_ENDGAME_200) {
    return "130-199";
  }
  if (finalGameLines < FULL18_ENDGAME_210) {
    return "200-209";
  }
  if (finalGameLines < FULL18_ENDGAME_LO) {
    return "210-219";
  }
  if (finalGameLines < FULL18_KILLSCREEN_LINES) {
    return "220-229";
  }
  return "230+";
}

bool writeNbGamesCsv(const std::string &path, uint64_t baseSeed, int startLines,
                     const std::vector<GameOutcome> &outcomes) {
  if (path.empty()) {
    return true;
  }
  const std::string tmpPath = path + ".tmp";
  FILE *f = std::fopen(tmpPath.c_str(), "wb");
  if (f == nullptr) {
    fprintf(stderr, "Error: failed to open --dump-games output '%s' for writing\n",
            tmpPath.c_str());
    return false;
  }
  bool ok = (std::fprintf(f, "game_idx,seed,score,lines,pieces,tetris_lines,reached_goal,"
                             "topped_out,score_at_200,score_at_220,death_bin,emp975,end_disc975\n")
             > 0);
  for (size_t g = 0; ok && g < outcomes.size(); ++g) {
    const uint64_t gameSeed = baseSeed + static_cast<uint64_t>(g) * 1009ULL;
    const auto &o = outcomes[g];
    const int finalGameLines = startLines + o.lines;
    ok = (std::fprintf(
              f, "%zu,%llu,%llu,%d,%d,%d,%d,%d,%llu,%llu,%s,%.6f,%.6f\n", g,
              static_cast<unsigned long long>(gameSeed), static_cast<unsigned long long>(o.score),
              o.lines, o.pieces, o.tetrisCount * 4, o.reachedGoal ? 1 : 0, o.toppedOut ? 1 : 0,
              static_cast<unsigned long long>(o.scoreAt200),
              static_cast<unsigned long long>(o.scoreAt220),
              deathDecadeBinName(o.toppedOut, finalGameLines), o.empPerLine975, o.endDiscPow975)
          > 0);
  }
  if (std::fflush(f) != 0) {
    ok = false;
  }
  if (std::fclose(f) != 0) {
    ok = false;
  }
  if (!ok) {
    std::remove(tmpPath.c_str());
    fprintf(stderr, "Error: failed writing --dump-games CSV '%s'\n", path.c_str());
    return false;
  }
  if (std::rename(tmpPath.c_str(), path.c_str()) != 0) {
    std::remove(tmpPath.c_str());
    fprintf(stderr, "Error: failed renaming temp CSV '%s' -> '%s'\n", tmpPath.c_str(),
            path.c_str());
    return false;
  }
  return true;
}

struct CsvGameRow {
  uint64_t score = 0;
  int lines = 0;
  int pieces = 0;
  int tetrisLines = 0;
  bool reachedGoal = false;
  bool toppedOut = false;
};

int runNnbBenchmark(const BenchConfig &cfg) {
  int level = (cfg.mode == BenchMode::L18) ? 18 : 19;
  double gamma = cfg.gammaSet ? cfg.gamma : 0.975;
  das::DiscountMode discMode = cfg.discountModeSet ? cfg.discountMode : das::DiscountMode::PerLine;
  const double outMargin = cfg.hasOutMargin ? cfg.outMargin : 0.15;

  std::string err;
  das::MappedNnbTablebase mappedTb;
  das::IndexedNnbTablebase tb;
  das::TinyDasNet nn;

  if (!cfg.tbPath.empty()) {
    if (!mappedTb.open(cfg.tbPath, &err, /*verifyRecords=*/false)) {
      fprintf(stderr, "Error loading --tb: %s\n", err.c_str());
      return 1;
    }
    if (mappedTb.rngMode() != cfg.rngMode) {
      fprintf(stderr, "Error: --tb rng (%s) does not match --rng=%s\n",
              das::rngModeName(mappedTb.rngMode()), das::rngModeName(cfg.rngMode));
      return 1;
    }
    if (cfg.hasMode && level != mappedTb.level()) {
      fprintf(stderr, "Error: --mode=%s (L%d) does not match --tb level (%d)\n", modeName(cfg.mode),
              level, mappedTb.level());
      return 1;
    }
    if (cfg.gammaSet && std::abs(gamma - mappedTb.gamma()) > 1e-9) {
      fprintf(stderr, "Error: --gamma (%.6f) does not match --tb gamma (%.6f)\n", gamma,
              mappedTb.gamma());
      return 1;
    }
    if (cfg.discountModeSet && discMode != mappedTb.discountMode()) {
      fprintf(stderr, "Error: --discount-mode (%s) does not match --tb discount-mode (%s)\n",
              das::discountModeName(discMode), das::discountModeName(mappedTb.discountMode()));
      return 1;
    }
    gamma = mappedTb.gamma();
    discMode = mappedTb.discountMode();
    level = mappedTb.level();
  }
  if (!cfg.nnPath.empty()) {
    if (!nn.loadForMode(cfg.nnPath, das::PlayMode::NoNextBox, &err)) {
      fprintf(stderr, "Error loading --nn: %s\n", err.c_str());
      return 1;
    }
    if (nn.isFiniteHorizon()) {
      fprintf(stderr,
              "Error: --nn is a finite-horizon NNB net (%s), not valid on "
              "stationary NNB slot\n",
              nn.formatMagicTag());
      return 1;
    }
    if (nn.inputSpeed != das::InputSpeed::Hz10) {
      fprintf(stderr, "Error: --nn input-speed (%s) is not supported in No-Next-Box mode\n",
              das::inputSpeedName(nn.inputSpeed));
      return 1;
    }
    if (nn.rngMode != cfg.rngMode) {
      fprintf(stderr, "Error: --nn rng (%s) does not match --rng=%s\n",
              das::rngModeName(nn.rngMode), das::rngModeName(cfg.rngMode));
      return 1;
    }
    if (!das::nnLevelMatches(nn, level)) {
      fprintf(stderr, "Error: --nn (fv=%u, level=%u) is incompatible with target level %d\n",
              nn.featureVersion, static_cast<unsigned>(nn.trainedLevel), level);
      return 1;
    }
  }
  if (mappedTb.isLoaded()) {
    mappedTb.adviseSequential();
    const bool ok = tb.buildFromMapped(mappedTb, &err);
    mappedTb.adviseDontNeed();
    mappedTb.close();
    if (!ok) {
      fprintf(stderr, "Error indexing --tb: %s\n", err.c_str());
      return 1;
    }
  }

  int maxLines = (level == 18) ? 130 : 100;
  if (cfg.uncappedLines) {
    maxLines = 0;
  } else if (cfg.maxLines.has_value()) {
    maxLines = *cfg.maxLines;
  }
  const int goalLines = (level == 18) ? 130 : 100;
  const int64_t levelMult = static_cast<int64_t>(level + 1);
  static constexpr int64_t LINE_CLEAR_BASE[5] = {0, 40, 100, 300, 1200};
  const das::StepDiscountTable20 disc975 =
      das::StepDiscountTable20::make(0.975, das::DiscountMode::PerLine);
  const das::StepDiscountTable20 disc985 =
      das::StepDiscountTable20::make(0.985, das::DiscountMode::PerLine);

  const das::BackendContexts bc = (cfg.agent == AgentKind::Eval1Ply)
                                      ? das::BackendContexts::make10Hz()
                                      : das::BackendContexts{};
  const int evalStartLines = (level == 19) ? 130 : 0;

  das::IndexedUnifiedModels engineModels{};
  engineModels.nnb.dualRegime = false;
  engineModels.nnb.primary.nnbTb = tb.isLoaded() ? &tb : nullptr;
  engineModels.nnb.primary.nn = nn.isLoaded() ? &nn : nullptr;
  engineModels.nnb.primary.gamma = gamma;
  engineModels.nnb.primary.discountMode = discMode;
  engineModels.nnb.primary.statEmptyVal = tb.isLoaded() ? tb.emptyBoardValue() : 0.0;

  das::UnifiedEngineConfig engineCfg{};
  engineCfg.playMode = das::PlayMode::NoNextBox;
  engineCfg.outMargin = outMargin;
  engineCfg.rngMode = cfg.rngMode;
  engineCfg.aggro = cfg.aggro;
  engineCfg.nnbAllOutPly2TopK = cfg.allOutPly2TopK;
  engineCfg.nnbAllOutPly3BeamK1 = cfg.allOutPly3BeamK1;
  engineCfg.nnbAllOutPly3BeamK2 = cfg.allOutPly3BeamK2;

  const int hw = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
  const int threads = std::max(1, std::min(cfg.threads > 0 ? cfg.threads : hw, cfg.games));
  std::vector<NnbGameOutcome> outcomes(static_cast<size_t>(cfg.games));
  const auto t0 = std::chrono::steady_clock::now();

  auto recordStep = [&](NnbGameOutcome &out, int lc, const das::Board20 &b, double &pow975,
                        double &pow985) noexcept {
    out.score += LINE_CLEAR_BASE[lc] * levelMult;
    out.empPerLine975 += pow975 * das::REWARD_NORM_TETRIS[lc];
    out.empPerLine985 += pow985 * das::REWARD_NORM_TETRIS[lc];
    pow975 *= disc975.f[lc];
    pow985 *= disc985.f[lc];
    out.lines += lc;
    if (lc == 4) {
      out.tetrisLines += 4;
    }
    ++out.pieces;
    out.sumMaxH += static_cast<uint64_t>(boardMaxHeight(b));
  };

  std::atomic<int> nextGame{0};
  das::detail::PersistentWorkerPool pool(threads);
  pool.run([&](int /*tid*/) {
    das::PlacementList pl;
    std::vector<LockPlacement> evalMoves;

    while (true) {
      const int g = nextGame.fetch_add(1, std::memory_order_relaxed);
      if (g >= cfg.games) {
        break;
      }
      das::Rng rng(cfg.seed + static_cast<uint64_t>(g) * 1009ULL);
      int curPiece = rng.sampleOpeningPiece(cfg.rngMode);
      NnbGameOutcome out{};
      double pow975 = 1.0;
      double pow985 = 1.0;

      if (cfg.agent == AgentKind::Eval1Ply) {
        GameState st =
            das::board20ToGameState(das::Board20::empty(), level, evalStartLines, bc, cfg.aggro);
        for (int step = 0; step < cfg.maxPieces; ++step) {
          if (maxLines > 0 && out.lines >= maxLines) {
            break;
          }
          const auto res = das::chooseEval1PlyMove(st, curPiece, bc, cfg.aggro, true, evalMoves);
          if (!res.hasMove) {
            out.toppedOut = true;
            break;
          }
          st = res.afterState;
          const das::Board20 b20 = das::gameStateToBoard20(st);
          recordStep(out, res.linesCleared, b20, pow975, pow985);
          curPiece = rng.sampleNextPiece(cfg.rngMode, curPiece);
        }
      } else {
        das::Board20 board = das::Board20::empty();
        for (int step = 0; step < cfg.maxPieces; ++step) {
          if (maxLines > 0 && out.lines >= maxLines) {
            break;
          }
          const das::UnifiedMoveResult um = das::chooseUnifiedDasMoveBoard20(
              board, level, 0, curPiece, engineModels, engineCfg, pl);
          assert(um.error == nullptr);
          const das::TbNnPrecomputeResult &mv = um.move;
          if (!mv.hasMove) {
            out.toppedOut = true;
            break;
          }
          if (mv.chosenInTb) {
            ++out.tbHits;
          }
          if (mv.usedAllOutFallback) {
            ++out.allOutMoves;
          }
          if (mv.usedPly2) {
            ++out.ply2Moves;
            if (mv.ply2HasTbBranch) {
              ++out.ply2TbReentries;
            }
          }
          if (mv.usedPly3) {
            ++out.ply3Moves;
            if (mv.ply3HasTbBranch) {
              ++out.ply3TbReentries;
            }
          }
          board = mv.afterBoard;
          recordStep(out, mv.linesCleared, board, pow975, pow985);
          curPiece = rng.sampleNextPiece(cfg.rngMode, curPiece);
        }
      }
      out.reachedGoal = (out.lines >= goalLines);
      outcomes[static_cast<size_t>(g)] = out;
    }
  });

  const double elapsed =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  std::vector<int64_t> scores(static_cast<size_t>(cfg.games));
  uint64_t totalLines = 0, totalTetrisLines = 0, totalPieces = 0;
  uint64_t totalMaxH = 0, totalTbHits = 0, totalAllOut = 0, totalPly2 = 0, totalPly2TbReentry = 0;
  uint64_t totalPly3 = 0, totalPly3TbReentry = 0;
  int goalCount = 0;

  for (int g = 0; g < cfg.games; ++g) {
    const auto &o = outcomes[static_cast<size_t>(g)];
    scores[static_cast<size_t>(g)] = o.score;
    totalLines += static_cast<uint64_t>(o.lines);
    totalTetrisLines += static_cast<uint64_t>(o.tetrisLines);
    totalPieces += static_cast<uint64_t>(o.pieces);
    totalMaxH += o.sumMaxH;
    totalTbHits += o.tbHits;
    totalAllOut += o.allOutMoves;
    totalPly2 += o.ply2Moves;
    totalPly2TbReentry += o.ply2TbReentries;
    totalPly3 += o.ply3Moves;
    totalPly3TbReentry += o.ply3TbReentries;
    if (o.reachedGoal) {
      ++goalCount;
    }
  }
  std::sort(scores.begin(), scores.end());
  const double dn = static_cast<double>(cfg.games);
  const auto scoreStats = computeNnbMeanAndSe(
      outcomes, [](const NnbGameOutcome &o) { return static_cast<double>(o.score); });
  const auto emp975Stats =
      computeNnbMeanAndSe(outcomes, [](const NnbGameOutcome &o) { return o.empPerLine975; });
  const auto emp985Stats =
      computeNnbMeanAndSe(outcomes, [](const NnbGameOutcome &o) { return o.empPerLine985; });

  const int64_t median = scores[static_cast<size_t>(cfg.games / 2)];
  const int64_t p90 = scores[static_cast<size_t>(std::min<int64_t>(
      static_cast<int64_t>(cfg.games) - 1, (static_cast<int64_t>(cfg.games) * 9) / 10))];
  const int64_t maxScore = scores.back();
  const double normT = scoreStats.mean / static_cast<double>(1200 * levelMult);
  const double trtPct =
      (totalLines > 0) ? (100.0 * static_cast<double>(totalTetrisLines) / totalLines) : 0.0;
  const double hitPct =
      (totalPieces > 0) ? (100.0 * static_cast<double>(totalTbHits) / totalPieces) : 0.0;
  const double allOutPct =
      (totalPieces > 0) ? (100.0 * static_cast<double>(totalAllOut) / totalPieces) : 0.0;
  const double ply2ReentryPct =
      (totalPly2 > 0) ? (100.0 * static_cast<double>(totalPly2TbReentry) / totalPly2) : 0.0;
  const double ply3Pct =
      (totalPieces > 0) ? (100.0 * static_cast<double>(totalPly3) / totalPieces) : 0.0;
  const double ply3ReentryPct =
      (totalPly3 > 0) ? (100.0 * static_cast<double>(totalPly3TbReentry) / totalPly3) : 0.0;
  const double avgMaxH = (totalPieces > 0) ? (static_cast<double>(totalMaxH) / totalPieces) : 0.0;
  const double msPerMove =
      (totalPieces > 0) ? (1000.0 * elapsed / static_cast<double>(totalPieces)) : 0.0;

  std::string searchTag;
  const std::string ply2Part =
      das::cli::formatAllOutPly2Tag(cfg.allOutPly2TopK, das::ALL_OUT_PLY2_ALL_MOVES);
  if (!ply2Part.empty()) {
    searchTag = ", " + ply2Part;
  }
  if (cfg.allOutPly3BeamK1 > 0) {
    searchTag += ", allOutPly3="
                 + std::to_string(cfg.allOutPly3BeamK1)
                 + "x"
                 + std::to_string(cfg.allOutPly3BeamK2);
  }

  if (cfg.agent == AgentKind::Eval1Ply) {
    printf("NNB Bench (eval1ply, aggro=%s, L%d, envRng=%s, maxLines=%d, games=%d, seed=%llu):\n",
           das::aggroLevelName(cfg.aggro), level, das::rngModeName(cfg.rngMode), maxLines,
           cfg.games, static_cast<unsigned long long>(cfg.seed));
  } else if (tb.isLoaded()) {
    printf("NNB Bench (tbnn, L%d, envRng=%s, maxLines=%d, games=%d, seed=%llu, m=%.3f%s):\n", level,
           das::rngModeName(cfg.rngMode), maxLines, cfg.games,
           static_cast<unsigned long long>(cfg.seed), outMargin, searchTag.c_str());
  } else {
    printf("NNB Bench (tbnn standaloneNN, L%d, envRng=%s, maxLines=%d, games=%d, seed=%llu%s):\n",
           level, das::rngModeName(cfg.rngMode), maxLines, cfg.games,
           static_cast<unsigned long long>(cfg.seed), searchTag.c_str());
  }
  if (tb.isLoaded()) {
    printf("  TB: rng=%s boards=%zu gamma=%.4f [%s] E[V(0)]=%.4f\n", das::rngModeName(tb.rngMode()),
           tb.size(), tb.gamma(), das::discountModeName(tb.discountMode()), tb.emptyBoardValue());
  }
  if (nn.isLoaded()) {
    printf("  NN: rng=%s (fv=%u, %dx%dx%dx%d)\n", das::rngModeName(nn.rngMode), nn.featureVersion,
           nn.inDim, nn.h1, nn.h2, nn.outDim);
  }
  printf("  Score: %.1f +/- %.1f (med=%lld p90=%lld max=%lld, normT=%.3f)\n", scoreStats.mean,
         scoreStats.se, static_cast<long long>(median), static_cast<long long>(p90),
         static_cast<long long>(maxScore), normT);
  printf("  Goal(%dl): %.2f%% | Lines: %.2f | Pieces: %.1f | TRT: %.2f%% | avgMaxH: %.2f\n",
         goalLines, 100.0 * goalCount / dn, static_cast<double>(totalLines) / dn,
         static_cast<double>(totalPieces) / dn, trtPct, avgMaxH);
  if (cfg.agent == AgentKind::TbNn && tb.isLoaded()) {
    if (cfg.allOutPly3BeamK1 > 0) {
      printf("  TB Hit: %.2f%% | allOut: %.2f%% (ply2AnyTB2=%.2f%%) | ply3: %.2f%% "
             "(ply3AnyTB3=%.2f%%) | Wall: %.2fs (%.4f ms/mv)\n",
             hitPct, allOutPct, ply2ReentryPct, ply3Pct, ply3ReentryPct, elapsed, msPerMove);
    } else if (cfg.allOutPly2TopK > 0) {
      printf("  TB Hit: %.2f%% | allOut: %.2f%% (ply2AnyTB2=%.2f%%) | Wall: %.2fs (%.4f ms/mv)\n",
             hitPct, allOutPct, ply2ReentryPct, elapsed, msPerMove);
    } else {
      printf("  TB Hit: %.2f%% | allOut: %.2f%% | Wall: %.2fs (%.4f ms/mv)\n", hitPct, allOutPct,
             elapsed, msPerMove);
    }
  } else if (cfg.agent == AgentKind::TbNn && cfg.allOutPly3BeamK1 > 0) {
    printf("  ply3: %.2f%% | Wall: %.2fs (%.4f ms/mv)\n", ply3Pct, elapsed, msPerMove);
  } else {
    printf("  Wall: %.2fs (%.4f ms/mv)\n", elapsed, msPerMove);
  }
  if (maxLines > 0) {
    printf("  empPerLine975 [capped@%dl]: %.4f +/- %.4f | empPerLine985 [capped@%dl]: %.4f +/- "
           "%.4f\n",
           maxLines, emp975Stats.mean, emp975Stats.se, maxLines, emp985Stats.mean, emp985Stats.se);
  } else {
    printf("  empPerLine975 [uncapped]: %.4f +/- %.4f | empPerLine985 [uncapped]: %.4f +/- %.4f\n",
           emp975Stats.mean, emp975Stats.se, emp985Stats.mean, emp985Stats.se);
  }
  if (!writeGamesCsv(cfg.dumpGamesPath, cfg.seed, outcomes, [](const NnbGameOutcome &o) {
        return CsvGameRow{static_cast<uint64_t>(std::max<int64_t>(0, o.score)),
                          o.lines,
                          o.pieces,
                          o.tetrisLines,
                          o.reachedGoal,
                          o.toppedOut};
      })) {
    return 1;
  }
  return 0;
}

} // namespace

int main(int argc, char **argv) {
  das::pinAccelerateSingleThread();
  using namespace das::cli;

  BenchConfig cfg;
  std::unordered_set<std::string> seenFlags;
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    if (arg == "-h" || arg == "--help") {
      printf(
          "Usage: %s [--play-mode=nb|nnb] --mode=l19|l18|l19-28|full18|full19 "
          "--agent=eval1ply|eval2ply|precompute|tbnn|tbnn-precompute [options]\n"
          "  --play-mode=nb|nnb         Play mode (auto-detected from SRTBN002/SRNNN002 or "
          "--agent=eval1ply; NNB defaults --mode=l19)\n"
          "  --mode=M                   l19 (stat L19, 100l), l18 (stat L18, 130l), l19-28\n"
          "                             (L19->28, 130..230l), full18 (L18->29, 0..230l), or\n"
          "                             full19 (L19->29, 0..230l; L19 0..139, L20..L28 140..229;\n"
          "                             single-regime only)\n"
          "  --input-speed=10hz|30hz    Input speed (default 10hz, or inherited from\n"
          "                             SRTBV003/SRNNV001; 30hz is NB stationary-0f tap-mode\n"
          "                             only: defaults --das=0 --rt=0, rejects --das=1 and\n"
          "                             SRTBV004/SRTBS001/FH/NNB)\n"
          "  --games=N --seed=U64 --threads=N --rng=nes|uniform --max-lines=N|0|uncapped "
          "--max-pieces=N\n"
          "  --aggro=safe|aggro|hyper   eval.cpp aggression (eval1ply/eval2ply/precompute)\n"
          "  --rt=0..60 --das=0|1 --playouts=N --playout-len=N --breadth=-2..1156 (NB)\n"
          "  --tb=PATH --nn=PATH [--tb-fh=PATH] [--nn-fh=PATH] (single regime; --tb accepts "
          "SRTBV003/V4/SRTBS001 [NB] or SRTBN002 [NNB]; --nn accepts SRNNV001/F001/F002 or "
          "SRNNN002)\n"
          "  --tb-l18=PATH --nn-l18=PATH --tb-l19=PATH --nn-l19=PATH [--tb-fh-l18=PATH] "
          "[--nn-fh-l18=PATH] [--tb-fh-l19=PATH] [--nn-fh-l19=PATH] (NB dual full18)\n"
          "  --gamma=F --discount-mode=piece|line --out-margin=F|inf [--out-margin-fh=F|inf "
          "(SRNNF002/SRNNF001 margin, default 0.04)]\n"
          "  --nn-spatial=PATH / --nn-spatial-l19=PATH             SRSPN001 triggered stationary "
          "spatial net\n"
          "  --spatial-margin-stat=F --spatial-k1-stat=-1|0|1..64  Stationary spatial margin (Teq) "
          "& tier\n"
          "  --nn-fh-spatial=PATH / --nn-fh-spatial-l19=PATH  SRSPN001 triggered spatial FH net\n"
          "  --spatial-margin-fh=F --spatial-k1=-1|0|1..64    Spatial FH margin (36k units) & "
          "tier\n"
          "  --out-ply=1|2|3 --out-topk=N --out-ply3-mode=always|allout|risk "
          "--out-ply3-min-h=0..21 --out-ply3-min-holes=0..200 (NB)\n"
          "  --trans-blend-start=0..128 --trans-blend-mode=full|fast2 --fh-min-line=N (NB)\n"
          "  --allout-ply2-top-k=K|all  2-ply expectimax on NNB allOut turns (0=off)\n"
          "  --allout-ply3-beam=K1xK2   Selective 3-ply beam on NNB allOut double-misses "
          "(0x0=off; 1<=K1<=%d, 1<=K2<=%d)\n"
          "  --start-rt-anchor          Align move 0 to dasBucket=1 (repDas=15) & rt=cfg.rt\n"
          "                             (NB tbnn-precompute only; matches SRTBV004 "
          "emptyBoardValue)\n"
          "  --dump-games=PATH          Write per-game CSV (game_idx,seed,score,lines,pieces,"
          "tetris_lines,reached_goal,topped_out[,score_at_200,score_at_220,death_bin,emp975,"
          "end_disc975])\n",
          argv[0], das::MAX_PLY3_BEAM_K1, das::MAX_PLY3_BEAM_K2);
      return 0;
    }

    std::string_view val;
    if (tryPrefix(arg, "--play-mode=", val)) {
      if (!markUniqueFlag(seenFlags, "--play-mode")) {
        return 1;
      }
      if (!parsePlayMode(val, cfg.playMode)) {
        fprintf(stderr, "Error: invalid --play-mode '%.*s' (expected nb or nnb)\n",
                static_cast<int>(val.size()), val.data());
        return 1;
      }
      cfg.hasPlayMode = true;
      continue;
    }
    if (tryPrefix(arg, "--input-speed=", val)) {
      if (!markUniqueFlag(seenFlags, "--input-speed")) {
        return 1;
      }
      if (!das::parseInputSpeed(val, cfg.inputSpeed)) {
        fprintf(stderr, "Error: invalid --input-speed '%.*s' (expected 10hz or 30hz)\n",
                static_cast<int>(val.size()), val.data());
        return 1;
      }
      cfg.hasInputSpeed = true;
      continue;
    }
    if (tryPrefix(arg, "--mode=", val)) {
      if (!markUniqueFlag(seenFlags, "--mode")) {
        return 1;
      }
      if (val == "l19") {
        cfg.mode = BenchMode::L19;
      } else if (val == "l18") {
        cfg.mode = BenchMode::L18;
      } else if (val == "l19-28") {
        cfg.mode = BenchMode::L19To28;
      } else if (val == "full18") {
        cfg.mode = BenchMode::Full18;
      } else if (val == "full19") {
        cfg.mode = BenchMode::Full19;
      } else {
        fprintf(stderr,
                "Error: invalid --mode '%.*s' (expected l19, l18, l19-28, full18, or full19)\n",
                static_cast<int>(val.size()), val.data());
        return 1;
      }
      cfg.hasMode = true;
      continue;
    }
    if (tryPrefix(arg, "--agent=", val)) {
      if (!markUniqueFlag(seenFlags, "--agent")) {
        return 1;
      }
      if (val == "eval1ply") {
        cfg.agent = AgentKind::Eval1Ply;
      } else if (val == "eval2ply") {
        cfg.agent = AgentKind::Eval2Ply;
      } else if (val == "precompute") {
        cfg.agent = AgentKind::Precompute;
      } else if (val == "tbnn") {
        cfg.agent = AgentKind::TbNn;
      } else if (val == "tbnn-precompute") {
        cfg.agent = AgentKind::TbNnPrecompute;
      } else {
        fprintf(stderr,
                "Error: invalid --agent '%.*s' (expected eval1ply, eval2ply, precompute, tbnn, "
                "or tbnn-precompute)\n",
                static_cast<int>(val.size()), val.data());
        return 1;
      }
      cfg.hasAgent = true;
      continue;
    }
    if (tryPrefix(arg, "--aggro=", val)) {
      if (!markUniqueFlag(seenFlags, "--aggro")) {
        return 1;
      }
      if (!das::parseAggroLevel(val, cfg.aggro)) {
        fprintf(stderr, "Error: invalid --aggro '%.*s' (expected safe, aggro, or hyper)\n",
                static_cast<int>(val.size()), val.data());
        return 1;
      }
      cfg.hasAggro = true;
      continue;
    }
    auto tryPathFlag = [&](std::string_view prefix, const char *flagName, std::string &dst,
                           bool &hadError) -> bool {
      if (!tryPrefix(arg, prefix, val)) {
        return false;
      }
      if (!markUniqueFlag(seenFlags, flagName) || !parseNonEmptyPath(val, flagName, dst)) {
        hadError = true;
        return true;
      }
      cfg.hasTbNnFlag = true;
      return true;
    };
    bool pathFlagErr = false;
    if (tryPathFlag("--tb=", "--tb", cfg.tbPath, pathFlagErr)
        || tryPathFlag("--nn=", "--nn", cfg.nnPath, pathFlagErr)
        || tryPathFlag("--tb-fh=", "--tb-fh", cfg.tbFhPath, pathFlagErr)
        || tryPathFlag("--nn-fh=", "--nn-fh", cfg.nnFhPath, pathFlagErr)
        || tryPathFlag("--tb-l18=", "--tb-l18", cfg.tbL18Path, pathFlagErr)
        || tryPathFlag("--nn-l18=", "--nn-l18", cfg.nnL18Path, pathFlagErr)
        || tryPathFlag("--tb-l19=", "--tb-l19", cfg.tbL19Path, pathFlagErr)
        || tryPathFlag("--nn-l19=", "--nn-l19", cfg.nnL19Path, pathFlagErr)
        || tryPathFlag("--tb-fh-l18=", "--tb-fh-l18", cfg.tbFhL18Path, pathFlagErr)
        || tryPathFlag("--nn-fh-l18=", "--nn-fh-l18", cfg.nnFhL18Path, pathFlagErr)
        || tryPathFlag("--tb-fh-l19=", "--tb-fh-l19", cfg.tbFhL19Path, pathFlagErr)
        || tryPathFlag("--nn-fh-l19=", "--nn-fh-l19", cfg.nnFhL19Path, pathFlagErr)
        || tryPathFlag("--nn-fh-spatial=", "--nn-fh-spatial", cfg.nnFhSpatialPath, pathFlagErr)
        || tryPathFlag("--nn-fh-spatial-l19=", "--nn-fh-spatial-l19", cfg.nnFhSpatialL19Path,
                       pathFlagErr)
        || tryPathFlag("--nn-spatial=", "--nn-spatial", cfg.nnSpatialPath, pathFlagErr)
        || tryPathFlag("--nn-spatial-l19=", "--nn-spatial-l19", cfg.nnSpatialL19Path,
                       pathFlagErr)) {
      if (pathFlagErr) {
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--rng=", val)) {
      if (!markUniqueFlag(seenFlags, "--rng")) {
        return 1;
      }
      if (!das::parseRngMode(val, cfg.rngMode)) {
        fprintf(stderr, "Error: invalid --rng value '%.*s' (expected nes or uniform)\n",
                static_cast<int>(val.size()), val.data());
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--games=", val)) {
      if (!markUniqueFlag(seenFlags, "--games")) {
        return 1;
      }
      if (!parseStrictInt(val, cfg.games) || cfg.games <= 0) {
        fprintf(stderr, "Error: invalid --games (expected integer > 0)\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--seed=", val)) {
      if (!markUniqueFlag(seenFlags, "--seed")) {
        return 1;
      }
      if (!parseStrictInt(val, cfg.seed)) {
        fprintf(stderr, "Error: invalid --seed (expected unsigned 64-bit integer)\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--threads=", val)) {
      if (!markUniqueFlag(seenFlags, "--threads")) {
        return 1;
      }
      if (!parseStrictInt(val, cfg.threads) || cfg.threads < 0) {
        fprintf(stderr, "Error: invalid --threads (expected integer >= 0)\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--max-lines=", val)) {
      if (!markUniqueFlag(seenFlags, "--max-lines")) {
        return 1;
      }
      if (val == "uncapped") {
        cfg.uncappedLines = true;
        cfg.maxLines.reset();
      } else {
        int ml = 0;
        if (!parseStrictInt(val, ml) || ml < 0) {
          fprintf(stderr, "Error: invalid --max-lines (expected integer >= 0 or 'uncapped')\n");
          return 1;
        }
        if (ml == 0) {
          cfg.uncappedLines = true;
          cfg.maxLines.reset();
        } else {
          cfg.uncappedLines = false;
          cfg.maxLines = ml;
        }
      }
      continue;
    }
    if (tryPrefix(arg, "--max-pieces=", val)) {
      if (!markUniqueFlag(seenFlags, "--max-pieces")) {
        return 1;
      }
      if (!parseStrictInt(val, cfg.maxPieces) || cfg.maxPieces <= 0) {
        fprintf(stderr, "Error: invalid --max-pieces (expected integer > 0)\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--rt=", val)) {
      if (!markUniqueFlag(seenFlags, "--rt")) {
        return 1;
      }
      if (!parseStrictInt(val, cfg.reactionTime) || cfg.reactionTime < 0 || cfg.reactionTime > 60) {
        fprintf(stderr, "Error: invalid --rt (expected integer in 0..60)\n");
        return 1;
      }
      cfg.hasRt = true;
      cfg.hasPrecomputeOnlyFlag = true;
      continue;
    }
    if (tryPrefix(arg, "--das=", val)) {
      if (!markUniqueFlag(seenFlags, "--das")) {
        return 1;
      }
      if (!parseStrictInt(val, cfg.useDas) || (cfg.useDas != 0 && cfg.useDas != 1)) {
        fprintf(stderr, "Error: invalid --das (expected 0 or 1)\n");
        return 1;
      }
      cfg.hasDas = true;
      cfg.hasPrecomputeOnlyFlag = true;
      continue;
    }
    if (tryPrefix(arg, "--playouts=", val)) {
      if (!markUniqueFlag(seenFlags, "--playouts")) {
        return 1;
      }
      if (!parseStrictInt(val, cfg.playoutCount) || cfg.playoutCount < 0) {
        fprintf(stderr, "Error: invalid --playouts (expected integer >= 0)\n");
        return 1;
      }
      cfg.hasPrecomputeOnlyFlag = true;
      cfg.hasPlayoutFlag = true;
      continue;
    }
    if (tryPrefix(arg, "--playout-len=", val)) {
      if (!markUniqueFlag(seenFlags, "--playout-len")) {
        return 1;
      }
      if (!parseStrictInt(val, cfg.playoutLength)
          || cfg.playoutLength < 0
          || cfg.playoutLength > 20) {
        fprintf(stderr, "Error: invalid --playout-len (expected integer in 0..20)\n");
        return 1;
      }
      cfg.hasPrecomputeOnlyFlag = true;
      cfg.hasPlayoutFlag = true;
      continue;
    }
    if (tryPrefix(arg, "--breadth=", val)) {
      if (!markUniqueFlag(seenFlags, "--breadth")) {
        return 1;
      }
      if (!parseStrictInt(val, cfg.pruningBreadth)
          || cfg.pruningBreadth < -2
          || cfg.pruningBreadth > 1156) {
        fprintf(stderr, "Error: invalid --breadth (expected integer in -2..1156)\n");
        return 1;
      }
      cfg.hasPrecomputeOnlyFlag = true;
      cfg.hasPlayoutFlag = true;
      continue;
    }
    if (tryPrefix(arg, "--gamma=", val)) {
      if (!markUniqueFlag(seenFlags, "--gamma")) {
        return 1;
      }
      if (!parseStrictDouble(val, cfg.gamma) || cfg.gamma <= 0.0 || cfg.gamma > 1.0) {
        fprintf(stderr, "Error: invalid --gamma (expected in (0, 1])\n");
        return 1;
      }
      cfg.hasTbNnFlag = true;
      cfg.gammaSet = true;
      continue;
    }
    if (tryPrefix(arg, "--discount-mode=", val)) {
      if (!markUniqueFlag(seenFlags, "--discount-mode")) {
        return 1;
      }
      if (!das::parseDiscountMode(val, cfg.discountMode)) {
        fprintf(stderr, "Error: invalid --discount-mode (expected piece or line)\n");
        return 1;
      }
      cfg.hasTbNnFlag = true;
      cfg.discountModeSet = true;
      continue;
    }
    if (tryPrefix(arg, "--out-margin=", val)) {
      if (!markUniqueFlag(seenFlags, "--out-margin")) {
        return 1;
      }
      if (!parseStrictNonNegDoubleOrInf(val, cfg.outMargin)) {
        fprintf(stderr, "Error: invalid --out-margin (expected >= 0 or 'inf')\n");
        return 1;
      }
      cfg.hasOutMargin = true;
      cfg.hasTbNnFlag = true;
      continue;
    }
    if (tryPrefix(arg, "--out-margin-fh=", val)) {
      if (!markUniqueFlag(seenFlags, "--out-margin-fh")) {
        return 1;
      }
      if (!parseStrictNonNegDoubleOrInf(val, cfg.outMarginFh)) {
        fprintf(stderr, "Error: invalid --out-margin-fh (expected >= 0 or 'inf')\n");
        return 1;
      }
      cfg.hasOutMarginFh = true;
      cfg.hasTbNnFlag = true;
      continue;
    }
    if (tryPrefix(arg, "--out-ply=", val)) {
      if (!markUniqueFlag(seenFlags, "--out-ply")) {
        return 1;
      }
      if (!parseStrictInt(val, cfg.outPly) || cfg.outPly < 1 || cfg.outPly > 3) {
        fprintf(stderr, "Error: invalid --out-ply (expected 1, 2, or 3)\n");
        return 1;
      }
      cfg.hasOutPly = true;
      cfg.hasTbNnFlag = true;
      continue;
    }
    if (tryPrefix(arg, "--out-topk=", val)) {
      if (!markUniqueFlag(seenFlags, "--out-topk")) {
        return 1;
      }
      if (!parseStrictInt(val, cfg.outTopK) || cfg.outTopK < 1) {
        fprintf(stderr, "Error: invalid --out-topk (expected >= 1)\n");
        return 1;
      }
      cfg.hasOutTopK = true;
      cfg.hasTbNnFlag = true;
      continue;
    }
    if (tryPrefix(arg, "--out-ply3-mode=", val)) {
      if (!markUniqueFlag(seenFlags, "--out-ply3-mode")) {
        return 1;
      }
      if (!das::parseOutPly3Trigger(val, cfg.outPly3Mode)) {
        fprintf(stderr, "Error: invalid --out-ply3-mode (expected always, allout, or risk)\n");
        return 1;
      }
      cfg.hasOutPly3Mode = true;
      cfg.hasTbNnFlag = true;
      continue;
    }
    if (tryPrefix(arg, "--out-ply3-min-h=", val)) {
      if (!markUniqueFlag(seenFlags, "--out-ply3-min-h")) {
        return 1;
      }
      if (!parseStrictInt(val, cfg.outPly3MinHeight)
          || cfg.outPly3MinHeight < 0
          || cfg.outPly3MinHeight > das::BOARD_ROWS + 1) {
        fprintf(stderr,
                "Error: invalid --out-ply3-min-h (expected integer in 0..21; 21 disables)\n");
        return 1;
      }
      cfg.hasOutPly3RiskThresh = true;
      cfg.hasTbNnFlag = true;
      continue;
    }
    if (tryPrefix(arg, "--out-ply3-min-holes=", val)) {
      if (!markUniqueFlag(seenFlags, "--out-ply3-min-holes")) {
        return 1;
      }
      constexpr int MAX_HOLE_THRESHOLD = das::BOARD_ROWS * das::BOARD_WIDTH;
      if (!parseStrictInt(val, cfg.outPly3MinHoles)
          || cfg.outPly3MinHoles < 0
          || cfg.outPly3MinHoles > MAX_HOLE_THRESHOLD) {
        fprintf(stderr,
                "Error: invalid --out-ply3-min-holes (expected integer in 0..200; 200 disables)\n");
        return 1;
      }
      cfg.hasOutPly3RiskThresh = true;
      cfg.hasTbNnFlag = true;
      continue;
    }
    if (tryPrefix(arg, "--trans-blend-start=", val)) {
      if (!markUniqueFlag(seenFlags, "--trans-blend-start")) {
        return 1;
      }
      if (!parseStrictInt(val, cfg.transBlendStart)
          || cfg.transBlendStart < 0
          || cfg.transBlendStart >= FULL18_TRANSITION_LINES - 1) {
        fprintf(stderr,
                "Error: invalid --trans-blend-start (expected integer in 0..128; 0 disables)\n");
        return 1;
      }
      cfg.hasTransBlendStart = true;
      cfg.hasTbNnFlag = true;
      continue;
    }
    if (tryPrefix(arg, "--trans-blend-mode=", val)) {
      if (!markUniqueFlag(seenFlags, "--trans-blend-mode")) {
        return 1;
      }
      if (!das::parseTransBlendMode(val, cfg.transBlendMode)) {
        fprintf(stderr, "Error: invalid --trans-blend-mode (expected full|fast2)\n");
        return 1;
      }
      cfg.hasTransBlendMode = true;
      cfg.hasTbNnFlag = true;
      continue;
    }
    if (tryPrefix(arg, "--fh-min-line=", val)) {
      if (!markUniqueFlag(seenFlags, "--fh-min-line")) {
        return 1;
      }
      if (!parseStrictInt(val, cfg.fhMinLine)
          || cfg.fhMinLine < 0
          || cfg.fhMinLine > das::FH_MAX_SUPPORTED_LINES) {
        fprintf(stderr, "Error: invalid --fh-min-line (expected integer in 0..%d)\n",
                das::FH_MAX_SUPPORTED_LINES);
        return 1;
      }
      cfg.hasFhMinLine = true;
      cfg.hasTbNnFlag = true;
      continue;
    }
    if (tryPrefix(arg, "--allout-ply2-top-k=", val)) {
      if (!markUniqueFlag(seenFlags, "--allout-ply2-top-k")) {
        return 1;
      }
      if (!parseAllOutPly2TopK(val, das::ALL_OUT_PLY2_ALL_MOVES, cfg.allOutPly2TopK)) {
        fprintf(stderr,
                "Error: invalid --allout-ply2-top-k (expected non-negative integer or 'all')\n");
        return 1;
      }
      cfg.hasAllOutPly2 = true;
      cfg.hasTbNnFlag = true;
      continue;
    }
    if (tryPrefix(arg, "--allout-ply3-beam=", val)) {
      if (!markUniqueFlag(seenFlags, "--allout-ply3-beam")) {
        return 1;
      }
      if (!parsePly3Beam(val, das::MAX_PLY3_BEAM_K1, das::MAX_PLY3_BEAM_K2, cfg.allOutPly3BeamK1,
                         cfg.allOutPly3BeamK2)) {
        fprintf(stderr,
                "Error: invalid --allout-ply3-beam (expected 0x0 or K1xK2 with 1<=K1<=%d, "
                "1<=K2<=%d)\n",
                das::MAX_PLY3_BEAM_K1, das::MAX_PLY3_BEAM_K2);
        return 1;
      }
      cfg.hasAllOutPly3 = true;
      cfg.hasTbNnFlag = true;
      continue;
    }
    if (tryPrefix(arg, "--spatial-margin-stat=", val)) {
      if (!markUniqueFlag(seenFlags, "--spatial-margin-stat")) {
        return 1;
      }
      if (!parseStrictDouble(val, cfg.spatialMarginStat) || cfg.spatialMarginStat < 0.0) {
        fprintf(stderr, "Error: invalid --spatial-margin-stat (expected finite >= 0)\n");
        return 1;
      }
      cfg.hasSpatialMarginStat = true;
      cfg.hasTbNnFlag = true;
      continue;
    }
    if (tryPrefix(arg, "--spatial-k1-stat=", val)) {
      if (!markUniqueFlag(seenFlags, "--spatial-k1-stat")) {
        return 1;
      }
      if (!parseStrictInt(val, cfg.spatialK1Stat)
          || cfg.spatialK1Stat < -1
          || cfg.spatialK1Stat > 64) {
        fprintf(stderr, "Error: invalid --spatial-k1-stat (expected -1..64)\n");
        return 1;
      }
      cfg.hasSpatialK1Stat = true;
      cfg.hasTbNnFlag = true;
      continue;
    }
    if (tryPrefix(arg, "--spatial-margin-fh=", val)) {
      if (!markUniqueFlag(seenFlags, "--spatial-margin-fh")) {
        return 1;
      }
      if (!parseStrictDouble(val, cfg.spatialMarginFh) || cfg.spatialMarginFh < 0.0) {
        fprintf(stderr, "Error: invalid --spatial-margin-fh (expected finite >= 0)\n");
        return 1;
      }
      cfg.hasSpatialMarginFh = true;
      cfg.hasTbNnFlag = true;
      continue;
    }
    if (tryPrefix(arg, "--spatial-k1=", val)) {
      if (!markUniqueFlag(seenFlags, "--spatial-k1")) {
        return 1;
      }
      if (!parseStrictInt(val, cfg.spatialK1) || cfg.spatialK1 < -1 || cfg.spatialK1 > 64) {
        fprintf(stderr, "Error: invalid --spatial-k1 (expected -1..64)\n");
        return 1;
      }
      cfg.hasSpatialK1 = true;
      cfg.hasTbNnFlag = true;
      continue;
    }
    if (arg == "--start-rt-anchor") {
      if (!markUniqueFlag(seenFlags, "--start-rt-anchor")) {
        return 1;
      }
      cfg.startRtAnchor = true;
      continue;
    }
    if (tryPrefix(arg, "--dump-games=", val)) {
      if (!markUniqueFlag(seenFlags, "--dump-games")) {
        return 1;
      }
      if (val.empty()) {
        fprintf(stderr, "Error: --dump-games requires a non-empty path\n");
        return 1;
      }
      cfg.dumpGamesPath = std::string(val);
      continue;
    }
    fprintf(stderr, "Error: unknown arg '%.*s'\n", static_cast<int>(arg.size()), arg.data());
    return 1;
  }
  if (!validateDumpGamesPath(cfg.dumpGamesPath)) {
    return 1;
  }

  // Resolve PlayMode (NextBox vs NoNextBox) with fail-fast magic inspection and conflict detection.
  std::optional<das::PlayMode> detectedMode;
  auto mergeDetectedMode = [&](das::PlayMode m, const char *src) -> bool {
    if (cfg.hasPlayMode && cfg.playMode != m) {
      fprintf(stderr,
              "Error: %s implies --play-mode=%s, conflicting with explicit --play-mode=%s\n", src,
              das::playModeName(m), das::playModeName(cfg.playMode));
      return false;
    }
    if (detectedMode.has_value() && *detectedMode != m) {
      fprintf(stderr, "Error: %s implies --play-mode=%s, conflicting with another flag (%s)\n", src,
              das::playModeName(m), das::playModeName(*detectedMode));
      return false;
    }
    detectedMode = m;
    return true;
  };

  if (cfg.hasAgent) {
    if (cfg.agent == AgentKind::Eval1Ply) {
      if (!mergeDetectedMode(das::PlayMode::NoNextBox, "--agent=eval1ply")) {
        return 1;
      }
    } else if (cfg.agent == AgentKind::Eval2Ply
               || cfg.agent == AgentKind::Precompute
               || cfg.agent == AgentKind::TbNnPrecompute) {
      if (!mergeDetectedMode(das::PlayMode::NextBox, "--agent")) {
        return 1;
      }
    }
  }
  if (!cfg.tbPath.empty()) {
    const std::string magic = das::peekFileMagic(cfg.tbPath);
    if (magic.empty()) {
      fprintf(stderr, "Error: failed to open or read header of --tb: %s\n", cfg.tbPath.c_str());
      return 1;
    }
    if (magic == std::string(das::NNB_TB_MAGIC, 8)) {
      if (!mergeDetectedMode(das::PlayMode::NoNextBox, "--tb (SRTBN002)")) {
        return 1;
      }
    } else if (magic == std::string(das::TABLEBASE_V3_MAGIC, 8)
               || magic == std::string(das::TABLEBASE_V4_MAGIC, 8)
               || magic == std::string(das::TABLEBASE_FH_MAGIC, 8)) {
      if (!mergeDetectedMode(das::PlayMode::NextBox, "--tb (Next-Box TB)")) {
        return 1;
      }
    } else {
      fprintf(stderr, "Error: unsupported --tb format '%s' (%s)\n", magic.c_str(),
              cfg.tbPath.c_str());
      return 1;
    }
  }
  if (!cfg.nnPath.empty()) {
    const std::string magic = das::peekFileMagic(cfg.nnPath);
    if (magic.empty()) {
      fprintf(stderr, "Error: failed to open or read header of --nn: %s\n", cfg.nnPath.c_str());
      return 1;
    }
    if (magic == std::string(das::NN_NNB_FILE_MAGIC, 8)
        || magic == std::string(das::NN_NNB_FH_FILE_MAGIC, 8)) {
      if (!mergeDetectedMode(das::PlayMode::NoNextBox, "--nn (NNB NNUE)")) {
        return 1;
      }
    } else if (magic == std::string(das::NN_FILE_MAGIC, 8)
               || magic == std::string(das::NN_FH_FILE_MAGIC, 8)
               || magic == std::string(das::NN_FH_RAW_FILE_MAGIC, 8)) {
      if (!mergeDetectedMode(das::PlayMode::NextBox, "--nn (Next-Box NNUE)")) {
        return 1;
      }
    } else {
      fprintf(stderr, "Error: unsupported --nn format '%s' (%s)\n", magic.c_str(),
              cfg.nnPath.c_str());
      return 1;
    }
  }
  if (!cfg.hasPlayMode && detectedMode.has_value()) {
    cfg.playMode = *detectedMode;
  }

  const bool hasSingleModel = !cfg.tbPath.empty()
                              || !cfg.nnPath.empty()
                              || !cfg.tbFhPath.empty()
                              || !cfg.nnFhPath.empty()
                              || !cfg.nnSpatialPath.empty()
                              || !cfg.nnFhSpatialPath.empty();
  const bool hasDualModel = !cfg.tbL18Path.empty()
                            || !cfg.nnL18Path.empty()
                            || !cfg.tbL19Path.empty()
                            || !cfg.nnL19Path.empty()
                            || !cfg.tbFhL18Path.empty()
                            || !cfg.nnFhL18Path.empty()
                            || !cfg.tbFhL19Path.empty()
                            || !cfg.nnFhL19Path.empty()
                            || !cfg.nnSpatialL19Path.empty()
                            || !cfg.nnFhSpatialL19Path.empty();

  if (cfg.playMode == das::PlayMode::NoNextBox) {
    if (cfg.hasInputSpeed && cfg.inputSpeed != das::InputSpeed::Hz10) {
      fprintf(stderr, "Error: --input-speed=30hz is not supported with --play-mode=nnb\n");
      return 1;
    }
    if (!cfg.hasAgent) {
      cfg.agent =
          (!cfg.tbPath.empty() || !cfg.nnPath.empty()) ? AgentKind::TbNn : AgentKind::Eval1Ply;
    }
    if (!cfg.hasMode) {
      cfg.mode = BenchMode::L19;
    }
    if (cfg.mode != BenchMode::L19 && cfg.mode != BenchMode::L18) {
      fprintf(stderr,
              "Error: --play-mode=nnb supports stationary --mode=l19 or --mode=l18 only "
              "(got --mode=%s)\n",
              modeName(cfg.mode));
      return 1;
    }
    if (cfg.hasPrecomputeOnlyFlag
        || hasDualModel
        || !cfg.tbFhPath.empty()
        || !cfg.nnFhPath.empty()
        || cfg.hasOutMarginFh
        || cfg.hasOutPly
        || cfg.hasOutTopK
        || cfg.hasOutPly3Mode
        || cfg.hasOutPly3RiskThresh
        || cfg.hasTransBlendStart
        || cfg.hasTransBlendMode
        || cfg.hasFhMinLine
        || cfg.startRtAnchor
        || !cfg.nnSpatialPath.empty()
        || !cfg.nnSpatialL19Path.empty()
        || cfg.hasSpatialMarginStat
        || cfg.hasSpatialK1Stat
        || !cfg.nnFhSpatialPath.empty()
        || !cfg.nnFhSpatialL19Path.empty()
        || cfg.hasSpatialMarginFh
        || cfg.hasSpatialK1) {
      fprintf(stderr, "Error: Next-Box-only flags (--rt/--das/--playouts/--tb-l18/--tb-l19/--tb-fh/"
                      "--nn-fh/--nn-spatial*/--nn-fh-spatial*/--out-margin-fh/--spatial-margin*/"
                      "--spatial-k1*/--out-ply/--out-topk/--out-ply3-*/--trans-blend-*/"
                      "--fh-min-line/--start-rt-anchor) are not supported with --play-mode=nnb\n");
      return 1;
    }
    if (cfg.agent == AgentKind::Eval1Ply) {
      if (cfg.hasTbNnFlag) {
        fprintf(stderr,
                "Error: --tb/--nn/--out-margin/--allout-ply2-top-k/--allout-ply3-beam/--gamma/"
                "--discount-mode cannot be used with --agent=eval1ply\n");
        return 1;
      }
    } else {
      if (cfg.hasAggro) {
        fprintf(stderr, "Error: --aggro can only be used with --agent=eval1ply in NNB mode\n");
        return 1;
      }
      if (cfg.allOutPly3BeamK1 > 0 && cfg.allOutPly2TopK == 0) {
        fprintf(stderr, "Error: --allout-ply3-beam requires --allout-ply2-top-k > 0\n");
        return 1;
      }
      if (cfg.allOutPly3BeamK1 > 0 && cfg.allOutPly3BeamK1 > cfg.allOutPly2TopK) {
        fprintf(stderr, "Error: --allout-ply3-beam K1 (%d) exceeds --allout-ply2-top-k (%d)\n",
                cfg.allOutPly3BeamK1, cfg.allOutPly2TopK);
        return 1;
      }
      if (cfg.tbPath.empty() && cfg.nnPath.empty()) {
        fprintf(stderr, "Error: --play-mode=nnb --agent=tbnn requires at least one of --tb or "
                        "--nn\n");
        return 1;
      }
    }
    return runNnbBenchmark(cfg);
  }

  // Next-Box validation (reject NNB-only flags).
  if (cfg.hasAllOutPly2 || cfg.hasAllOutPly3) {
    fprintf(stderr, "Error: --allout-ply2-top-k/--allout-ply3-beam are only supported with "
                    "--play-mode=nnb\n");
    return 1;
  }

  const bool isTbNnAgent = (cfg.agent == AgentKind::TbNn || cfg.agent == AgentKind::TbNnPrecompute);
  const bool isPrecomputeAgent =
      (cfg.agent == AgentKind::Precompute || cfg.agent == AgentKind::TbNnPrecompute);

  if (!isPrecomputeAgent && cfg.hasPrecomputeOnlyFlag) {
    fprintf(stderr,
            "Error: --rt/--das/--playouts/--playout-len/--breadth require precompute agent\n");
    return 1;
  }
  if (!isTbNnAgent && cfg.hasTbNnFlag) {
    fprintf(stderr, "Error: --tb*/--nn*/--gamma/--discount-mode/--out-margin/--spatial-margin*/"
                    "--spatial-k1*/--out-ply/--out-topk/--out-ply3-*/--trans-blend-*/--fh-min-line "
                    "require tbnn or tbnn-precompute\n");
    return 1;
  }
  if (cfg.hasOutTopK && cfg.outPly != 3) {
    fprintf(stderr, "Error: --out-topk requires --out-ply=3\n");
    return 1;
  }
  if (cfg.hasOutPly3Mode && cfg.outPly != 3) {
    fprintf(stderr, "Error: --out-ply3-mode requires --out-ply=3\n");
    return 1;
  }
  if (cfg.hasOutPly3RiskThresh
      && (cfg.outPly != 3 || cfg.outPly3Mode != das::OutPly3Trigger::Risk)) {
    fprintf(
        stderr,
        "Error: --out-ply3-min-h/--out-ply3-min-holes require --out-ply=3 --out-ply3-mode=risk\n");
    return 1;
  }
  if (hasSingleModel && hasDualModel) {
    fprintf(stderr, "Error: single-regime model flags (--tb/--nn/--tb-fh/--nn-fh/--nn-spatial/"
                    "--nn-fh-spatial) are mutually exclusive with dual-regime (*-l18/*-l19) "
                    "flags\n");
    return 1;
  }
  if (hasDualModel && cfg.mode != BenchMode::Full18) {
    fprintf(stderr, "Error: dual-regime (*-l18/*-l19) model flags require --mode=full18\n");
    return 1;
  }
  if (hasDualModel && cfg.tbL18Path.empty() && cfg.nnL18Path.empty() && cfg.tbFhL18Path.empty()) {
    fprintf(stderr, "Error: dual full18 mode requires --tb-l18, --tb-fh-l18, and/or --nn-l18\n");
    return 1;
  }
  if (hasDualModel
      && cfg.tbL19Path.empty()
      && cfg.nnL19Path.empty()
      && cfg.tbFhL19Path.empty()
      && cfg.nnSpatialL19Path.empty()) {
    fprintf(stderr, "Error: dual full18 mode requires --tb-l19, --tb-fh-l19, --nn-l19, and/or "
                    "--nn-spatial-l19\n");
    return 1;
  }
  if (cfg.hasTransBlendStart && (!hasDualModel || cfg.mode != BenchMode::Full18)) {
    fprintf(stderr, "Error: --trans-blend-start requires --mode=full18 with dual L18 + L19 "
                    "models\n");
    return 1;
  }
  if (cfg.hasTransBlendMode && cfg.transBlendStart <= 0) {
    fprintf(stderr, "Error: --trans-blend-mode requires --trans-blend-start > 0\n");
    return 1;
  }
  if ((cfg.hasSpatialMarginFh || cfg.hasSpatialK1)
      && cfg.nnFhSpatialPath.empty()
      && cfg.nnFhSpatialL19Path.empty()) {
    fprintf(stderr, "Error: --spatial-margin-fh/--spatial-k1 require --nn-fh-spatial or "
                    "--nn-fh-spatial-l19\n");
    return 1;
  }
  if ((cfg.hasSpatialMarginStat || cfg.hasSpatialK1Stat)
      && cfg.nnSpatialPath.empty()
      && cfg.nnSpatialL19Path.empty()) {
    fprintf(stderr, "Error: --spatial-margin-stat/--spatial-k1-stat require --nn-spatial or "
                    "--nn-spatial-l19\n");
    return 1;
  }
  if (cfg.hasOutPly3Mode) {
    const bool l18HasNn = !cfg.nnL18Path.empty() || !cfg.nnFhL18Path.empty();
    const bool l19HasNn = !cfg.nnL19Path.empty() || !cfg.nnFhL19Path.empty();
    const bool singleHasNn = !cfg.nnPath.empty() || !cfg.nnFhPath.empty();
    const bool nnMissing = hasDualModel ? (!l18HasNn || !l19HasNn) : !singleHasNn;
    if (nnMissing) {
      fprintf(stderr,
              "Error: --out-ply3-mode requires --nn/--nn-fh (or both L18 and L19 NNUE flags)\n");
      return 1;
    }
  }
  if (cfg.outPly == 3
      && cfg.outPly3Mode == das::OutPly3Trigger::Risk
      && (!std::isfinite(cfg.outMargin)
          || (cfg.hasOutMarginFh && !std::isfinite(cfg.outMarginFh)))) {
    fprintf(stderr, "Error: --out-ply3-mode=risk requires finite --out-margin/--out-margin-fh "
                    "(use allout with inf)\n");
    return 1;
  }
  if (cfg.agent == AgentKind::TbNnPrecompute && cfg.hasPlayoutFlag) {
    fprintf(stderr, "Error: --playouts/--playout-len/--breadth apply only to --agent=precompute\n");
    return 1;
  }
  if (cfg.agent == AgentKind::TbNnPrecompute && cfg.rngMode != das::RngMode::Nes) {
    fprintf(stderr, "Error: --agent=tbnn-precompute uses NES transition probabilities in collapse "
                    "(requires --rng=nes)\n");
    return 1;
  }
  if (isTbNnAgent && !hasSingleModel && !hasDualModel) {
    fprintf(stderr,
            "Error: --agent=%s requires --tb/--nn or dual --tb-l18/--nn-l18 + --tb-l19/--nn-l19\n",
            agentName(cfg.agent));
    return 1;
  }
  if (cfg.agent == AgentKind::Precompute) {
    constexpr long long MAX_PRECOMPUTE_PLAYOUT_MOVES = 99999999LL;
    const long long totalVol =
        (cfg.pruningBreadth < 0)
            ? static_cast<long long>(cfg.playoutCount)
            : static_cast<long long>(cfg.playoutCount) * static_cast<long long>(cfg.playoutLength);
    if (totalVol > MAX_PRECOMPUTE_PLAYOUT_MOVES) {
      fprintf(stderr, "Error: playout volume %lld exceeds MAX_PRECOMPUTE_PLAYOUT_MOVES\n", totalVol);
      return 1;
    }
  }

  const int lineGoal = resolvedLineGoal(cfg);
  RegimeModel modelSingle;
  RegimeModel modelL18;
  RegimeModel modelL19;
  ActiveModels models{};
  bool needRtTables = false;

  auto validateFhOnlyCoverage = [&](const StagedRegimeTb &st, const RegimeModel &mdl, int reqMin,
                                    int reqMax, const char *regimeLabel) -> bool {
    if (!st.mappedFhTb.isLoaded() || st.hasStationaryFallback(mdl)) {
      return true;
    }
    if (reqMax < reqMin) {
      fprintf(stderr,
              "Error: %s FH-only model (%s [%d..%d]) requires a finite --max-lines cap within the "
              "FH slice range (or a stationary fallback TB/NN)\n",
              regimeLabel, st.fhSourceFlag, st.mappedFhTb.minLines(), st.mappedFhTb.maxLines());
      return false;
    }
    if (st.mappedFhTb.minLines() > reqMin || st.mappedFhTb.maxLines() < reqMax) {
      fprintf(stderr,
              "Error: %s FH-only model (%s [%d..%d]) does not cover required lines [%d..%d] "
              "(provide a stationary fallback TB/NN or adjust --max-lines)\n",
              regimeLabel, st.fhSourceFlag, st.mappedFhTb.minLines(), st.mappedFhTb.maxLines(),
              reqMin, reqMax);
      return false;
    }
    return true;
  };

  auto validateFhMinLine = [&](const StagedRegimeTb *fhReg, const RegimeModel *fhMdl) -> bool {
    if (!cfg.hasFhMinLine) {
      return true;
    }
    if (fhReg == nullptr || !fhReg->mappedFhTb.isLoaded()) {
      fprintf(stderr, "Error: --fh-min-line requires an SRTBS001 finite-horizon TB\n");
      return false;
    }
    if (cfg.fhMinLine < fhReg->mappedFhTb.minLines()
        || cfg.fhMinLine > fhReg->mappedFhTb.maxLines()) {
      fprintf(stderr, "Error: --fh-min-line=%d outside FH TB slice range [%d..%d]\n", cfg.fhMinLine,
              fhReg->mappedFhTb.minLines(), fhReg->mappedFhTb.maxLines());
      return false;
    }
    if (cfg.fhMinLine > fhReg->mappedFhTb.minLines() && !fhReg->hasStationaryFallback(*fhMdl)) {
      fprintf(stderr,
              "Error: --fh-min-line=%d exceeds FH TB minLines=%d without a stationary fallback "
              "TB/NN\n",
              cfg.fhMinLine, fhReg->mappedFhTb.minLines());
      return false;
    }
    return true;
  };

  InputSpeedResolver speedResolver{};
  if (cfg.hasInputSpeed) {
    speedResolver.checkOrAdopt(cfg.inputSpeed, "--input-speed");
  }

  if (hasDualModel) {
    StagedRegimeTb stagedL18;
    StagedRegimeTb stagedL19;
    const std::string emptyPath;
    const RegimeCliSpec specL18{
        cfg.tbL18Path, cfg.nnL18Path, cfg.tbFhL18Path, cfg.nnFhL18Path, emptyPath, 18,
        "--tb-l18",    "--nn-l18",    "--tb-fh-l18",   "--nn-fh-l18",   "",        false};
    const RegimeCliSpec specL19{cfg.tbL19Path,   cfg.nnL19Path,        cfg.tbFhL19Path,
                                cfg.nnFhL19Path, cfg.nnSpatialL19Path, 19,
                                "--tb-l19",      "--nn-l19",           "--tb-fh-l19",
                                "--nn-fh-l19",   "--nn-spatial-l19",   false};
    if (!stageRegimeModel(specL18, cfg, modelL18, stagedL18, speedResolver)
        || !stageRegimeModel(specL19, cfg, modelL19, stagedL19, speedResolver)) {
      return 1;
    }
    if (cfg.hasOutMarginFh && !modelL18.hasFhHorizonNn() && !modelL19.hasFhHorizonNn()) {
      fprintf(stderr,
              "Error: --out-margin-fh requires a finite-horizon NNUE (SRNNF002 or SRNNF001)\n");
      return 1;
    }
    if (cfg.hasFhMinLine) {
      if (stagedL18.mappedFhTb.isLoaded() && stagedL19.mappedFhTb.isLoaded()) {
        fprintf(stderr,
                "Error: --fh-min-line is ambiguous when both --tb-fh-l18 and --tb-fh-l19 are "
                "loaded\n");
        return 1;
      }
      const StagedRegimeTb *fhReg = stagedL19.mappedFhTb.isLoaded()
                                        ? &stagedL19
                                        : (stagedL18.mappedFhTb.isLoaded() ? &stagedL18 : nullptr);
      const RegimeModel *fhMdl = stagedL19.mappedFhTb.isLoaded() ? &modelL19 : &modelL18;
      if (!validateFhMinLine(fhReg, fhMdl)) {
        return 1;
      }
    }
    const int reqL18Max = (lineGoal > 0) ? std::min(FULL18_TRANSITION_LINES - 1, lineGoal - 1)
                                         : (FULL18_TRANSITION_LINES - 1);
    if (!validateFhOnlyCoverage(stagedL18, modelL18, 0, reqL18Max, "L18")) {
      return 1;
    }
    if (lineGoal == 0 || lineGoal > FULL18_TRANSITION_LINES) {
      const int reqL19Max = (lineGoal > 0) ? (lineGoal - 1) : -1;
      if (!validateFhOnlyCoverage(stagedL19, modelL19, FULL18_TRANSITION_LINES, reqL19Max, "L19")) {
        return 1;
      }
    }
    needRtTables = stagedL18.useRtPath(modelL18) || stagedL19.useRtPath(modelL19);
    if (stagedL18.mappedFhTb.isLoaded()
        && stagedL19.mappedFhTb.isLoaded()
        && stagedL18.mappedFhTb.numDasBuckets() != stagedL19.mappedFhTb.numDasBuckets()) {
      fprintf(stderr, "Error: --tb-fh-l18 K=%d does not match --tb-fh-l19 K=%d\n",
              stagedL18.mappedFhTb.numDasBuckets(), stagedL19.mappedFhTb.numDasBuckets());
      return 1;
    }
    if (cfg.transBlendStart > 0
        && stagedL18.mappedFhTb.isLoaded()
        && stagedL18.mappedFhTb.maxLines() > cfg.transBlendStart) {
      fprintf(stderr,
              "Error: --trans-blend-start=%d overlaps --tb-fh-l18 [%d..%d] (disable "
              "--trans-blend-start when using finite-horizon L18 transition slices)\n",
              cfg.transBlendStart, stagedL18.mappedFhTb.minLines(),
              stagedL18.mappedFhTb.maxLines());
      return 1;
    }
    if (cfg.transBlendStart > 0) {
      if (!stagedL18.hasStationaryRt(modelL18) || !stagedL19.hasStationaryRt(modelL19)) {
        fprintf(stderr, "Error: --trans-blend-start requires stationary V_RT models (SRTBV004 or "
                        "multi-bucket SRNNV001) on both L18 and L19\n");
        return 1;
      }
      if (stagedL18.dasBuckets(modelL18) != stagedL19.dasBuckets(modelL19)) {
        fprintf(stderr,
                "Error: --trans-blend-start requires matching DAS bucket counts K on L18 "
                "(%d) and L19 (%d)\n",
                stagedL18.dasBuckets(modelL18), stagedL19.dasBuckets(modelL19));
        return 1;
      }
      if (modelL18.discountMode != modelL19.discountMode) {
        fprintf(stderr,
                "Error: --trans-blend-start requires matching discount modes on L18 (%s) and L19 "
                "(%s)\n",
                das::discountModeName(modelL18.discountMode),
                das::discountModeName(modelL19.discountMode));
        return 1;
      }
      if (std::abs(modelL18.gamma - modelL19.gamma) > 1e-6) {
        fprintf(stderr,
                "Error: --trans-blend-start requires matching gamma on L18 (%.5f) and L19 (%.5f)\n",
                modelL18.gamma, modelL19.gamma);
        return 1;
      }
    }
    if (needRtTables && !cfg.useDas) {
      fprintf(stderr,
              "Error: --das=0 is unsupported with SRTBV004/SRTBS001 tablebases, multi-bucket "
              "NNUE, or --nn-spatial*\n");
      return 1;
    }
    if (!finishIndexRegimeModel("--tb-l18", stagedL18.fhSourceFlag, stagedL18, modelL18)
        || !finishIndexRegimeModel("--tb-l19", stagedL19.fhSourceFlag, stagedL19, modelL19)) {
      return 1;
    }
    models = {&modelL18, &modelL19};
  } else if (hasSingleModel) {
    std::optional<int> expectedLevel;
    if (cfg.mode == BenchMode::L19
        || cfg.mode == BenchMode::L19To28
        || cfg.mode == BenchMode::Full19)
      expectedLevel = 19;
    else if (cfg.mode == BenchMode::L18)
      expectedLevel = 18;
    StagedRegimeTb stagedSingle;
    const RegimeCliSpec specSingle{cfg.tbPath,        cfg.nnPath,    cfg.tbFhPath,   cfg.nnFhPath,
                                   cfg.nnSpatialPath, expectedLevel, "--tb",         "--nn",
                                   "--tb-fh",         "--nn-fh",     "--nn-spatial", true};
    if (!stageRegimeModel(specSingle, cfg, modelSingle, stagedSingle, speedResolver)) {
      return 1;
    }
    if (cfg.hasOutMarginFh && !modelSingle.hasFhHorizonNn()) {
      fprintf(stderr,
              "Error: --out-margin-fh requires a finite-horizon NNUE (SRNNF002 or SRNNF001)\n");
      return 1;
    }
    if (!validateFhMinLine(&stagedSingle, &modelSingle)) {
      return 1;
    }
    if (cfg.mode == BenchMode::L19To28) {
      const int reqMax = (lineGoal > 0) ? (FULL18_TRANSITION_LINES + lineGoal - 1) : -1;
      if (!validateFhOnlyCoverage(stagedSingle, modelSingle, FULL18_TRANSITION_LINES, reqMax,
                                  "l19-28")) {
        return 1;
      }
    } else if (cfg.mode == BenchMode::Full18 || cfg.mode == BenchMode::Full19) {
      const int reqMax = (lineGoal > 0) ? (lineGoal - 1) : -1;
      if (!validateFhOnlyCoverage(stagedSingle, modelSingle, 0, reqMax, modeName(cfg.mode))) {
        return 1;
      }
    }
    needRtTables = stagedSingle.useRtPath(modelSingle);
    if (needRtTables && !cfg.useDas) {
      fprintf(stderr,
              "Error: --das=0 is unsupported with SRTBV004/SRTBS001 tablebases, multi-bucket "
              "NNUE, or --nn-spatial*\n");
      return 1;
    }
    if (!finishIndexRegimeModel("--tb", stagedSingle.fhSourceFlag, stagedSingle, modelSingle)) {
      return 1;
    }
    models = {&modelSingle, &modelSingle};
  }
  cfg.inputSpeed = speedResolver.resolvedOrDefault();
  if (cfg.startRtAnchor) {
    if (cfg.agent != AgentKind::TbNnPrecompute
        || !cfg.useDas
        || cfg.inputSpeed == das::InputSpeed::Hz30) {
      fprintf(stderr,
              "Error: --start-rt-anchor requires --agent=tbnn-precompute with 10hz --das=1\n");
      return 1;
    }
    if ((models.l18 != nullptr && models.l18->tb.isLoaded())
        || (models.l19Plus != nullptr && models.l19Plus->tb.isLoaded())) {
      fprintf(stderr, "Error: --start-rt-anchor requires SRTBV004 (not 0-frame SRTBV003)\n");
      return 1;
    }
    if ((models.l18 != nullptr
         && models.l18->rtTb.isLoaded()
         && models.l18->rtTb.numDasBuckets() != 2)
        || (models.l19Plus != nullptr
            && models.l19Plus->rtTb.isLoaded()
            && models.l19Plus->rtTb.numDasBuckets() != 2)) {
      fprintf(stderr, "Error: --start-rt-anchor requires K=2 SRTBV004 tablebases\n");
      return 1;
    }
  }
  if (!cfg.nnFhSpatialPath.empty()) {
    std::string spErr;
    if (hasDualModel) {
      fprintf(stderr, "Error: use --nn-fh-spatial-l19 with dual full18 models\n");
      return 1;
    }
    if (!modelSingle.fhTb.isLoaded()) {
      fprintf(stderr, "Error: --nn-fh-spatial requires an SRTBS001 --tb-fh\n");
      return 1;
    }
    if (!modelSingle.spatialFh.load(cfg.nnFhSpatialPath, &spErr)) {
      fprintf(stderr, "Error loading --nn-fh-spatial: %s\n", spErr.c_str());
      return 1;
    }
    if (!modelSingle.spatialFh.isFiniteHorizon()
        || !modelSingle.spatialFh.supportsDasK2()
        || modelSingle.fhTb.numDasBuckets() != 2
        || modelSingle.spatialFh.minLines() > modelSingle.fhTb.minLines()
        || modelSingle.spatialFh.terminalLines() != modelSingle.fhTb.terminalLines()) {
      fprintf(stderr, "Error: --nn-fh-spatial metadata incompatible with SRTBS001 --tb-fh\n");
      return 1;
    }
    printf("Loaded spatial FH net: %s (spatialMarginFh=%.4f, spatialK1=%d, "
           "VECLIB_MAXIMUM_THREADS=%s)\n",
           cfg.nnFhSpatialPath.c_str(), cfg.spatialMarginFh, cfg.spatialK1,
           std::getenv("VECLIB_MAXIMUM_THREADS") ? std::getenv("VECLIB_MAXIMUM_THREADS") : "unset");
  }
  if (!cfg.nnFhSpatialL19Path.empty()) {
    std::string spErr;
    if (!hasDualModel || !modelL19.fhTb.isLoaded()) {
      fprintf(stderr, "Error: --nn-fh-spatial-l19 requires dual full18 with --tb-fh-l19\n");
      return 1;
    }
    if (!modelL19.spatialFh.load(cfg.nnFhSpatialL19Path, &spErr)) {
      fprintf(stderr, "Error loading --nn-fh-spatial-l19: %s\n", spErr.c_str());
      return 1;
    }
    if (!modelL19.spatialFh.isFiniteHorizon()
        || !modelL19.spatialFh.supportsDasK2()
        || modelL19.fhTb.numDasBuckets() != 2
        || modelL19.spatialFh.minLines() > modelL19.fhTb.minLines()
        || modelL19.spatialFh.terminalLines() != modelL19.fhTb.terminalLines()) {
      fprintf(stderr,
              "Error: --nn-fh-spatial-l19 metadata incompatible with SRTBS001 --tb-fh-l19\n");
      return 1;
    }
    printf("Loaded L19 spatial FH net: %s (spatialMarginFh=%.4f, spatialK1=%d, "
           "VECLIB_MAXIMUM_THREADS=%s)\n",
           cfg.nnFhSpatialL19Path.c_str(), cfg.spatialMarginFh, cfg.spatialK1,
           std::getenv("VECLIB_MAXIMUM_THREADS") ? std::getenv("VECLIB_MAXIMUM_THREADS") : "unset");
  }
  if (hasDualModel) {
    printDualBucketRtOodProbes("l18", modelL18);
    printDualBucketRtOodProbes("l19", modelL19);
  } else {
    printDualBucketRtOodProbes(modeName(cfg.mode), modelSingle);
  }
  if (cfg.inputSpeed == das::InputSpeed::Hz30) {
    if (cfg.hasDas && cfg.useDas == 1) {
      fprintf(stderr, "Error: --das=1 is incompatible with 30hz input speed (tap mode)\n");
      return 1;
    }
    if (!cfg.hasDas) {
      cfg.useDas = 0;
    }
    if (!cfg.hasRt) {
      cfg.reactionTime = 0;
    }
  }
  std::array<std::unique_ptr<das::DasRtMoveTables>, 4> rtTablesByGrav{};
  if (needRtTables) {
    const auto buildForGravity = [&](int g, const RegimeModel &src) {
      das::MoveSearchConfig gc =
          src.rtTb.isLoaded()
              ? das::moveConfigFromHeaderV4(src.rtTb.header())
              : (src.fhTb.isLoaded() ? das::moveConfigFromHeaderFh(src.fhTb.header())
                                     : das::MoveSearchConfig{});
      gc.reactionTime = (cfg.agent == AgentKind::TbNn) ? 0 : cfg.reactionTime;
      gc.gravity = g;
      rtTablesByGrav[static_cast<size_t>(g)] = std::make_unique<das::DasRtMoveTables>(gc);
    };
    if (cfg.mode == BenchMode::L19) {
      buildForGravity(das::GRAVITY_L19, *models.l19Plus);
    } else if (cfg.mode == BenchMode::Full19) {
      buildForGravity(das::GRAVITY_L19, *models.l19Plus);
      if (lineGoal == 0 || lineGoal > FULL18_KILLSCREEN_LINES) {
        buildForGravity(das::GRAVITY_L29, *models.l19Plus);
      }
    } else if (cfg.mode == BenchMode::L19To28) {
      buildForGravity(das::GRAVITY_L19, *models.l19Plus);
      if (lineGoal == 0 || FULL18_TRANSITION_LINES + lineGoal > FULL18_KILLSCREEN_LINES) {
        buildForGravity(das::GRAVITY_L29, *models.l19Plus);
      }
    } else if (cfg.mode == BenchMode::L18) {
      buildForGravity(das::GRAVITY_L18, *models.l18);
    } else {
      if (models.l18 != nullptr && models.l18->useRtPath()) {
        buildForGravity(das::GRAVITY_L18, *models.l18);
      }
      if (models.l19Plus != nullptr && models.l19Plus->useRtPath()) {
        if (lineGoal == 0
            || lineGoal > FULL18_TRANSITION_LINES
            || (cfg.transBlendStart > 0 && lineGoal > cfg.transBlendStart + 1)) {
          buildForGravity(das::GRAVITY_L19, *models.l19Plus);
        }
        if (lineGoal == 0 || lineGoal > FULL18_KILLSCREEN_LINES) {
          buildForGravity(das::GRAVITY_L29, *models.l19Plus);
        }
      }
    }
  }

  const das::BackendContexts bc = das::BackendContexts::make(cfg.inputSpeed);
  double calibratedMovesPerMs7T = 0.0;
  if (cfg.agent == AgentKind::Precompute && cfg.pruningBreadth == -2) {
    calibratedMovesPerMs7T = das::calibratePrecomputeSpeed7T(bc);
  }
  const int hw = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
  int numThreads = cfg.threads;
  if (numThreads == 0) {
    if (cfg.agent == AgentKind::Precompute) {
      numThreads = (cfg.pruningBreadth == -2) ? 1 : std::min(2, hw);
    } else {
      numThreads = hw;
    }
  }
  numThreads = std::min(numThreads, cfg.games);
  if (cfg.agent == AgentKind::Precompute && cfg.pruningBreadth == -2 && numThreads > 1) {
    fprintf(stderr,
            "Warning: --breadth=-2 with --threads=%d oversubscribes wall-clock ms deadlines\n",
            numThreads);
  }

  // When benchmarking with a large multi-slice FH TB (>16 slices, e.g. 41 GB 100-slice L19-28),
  // advance all games in lockstep 4-line bands with MADV_WILLNEED prefetch + sparse-anchor-safe
  // eviction so the entire multi-hundred-game run makes ONE sequential sweep over the FH mmap.
  const das::IndexedFhDasTablebase *largeFhL18 = (isTbNnAgent
                                                  && cfg.mode == BenchMode::Full18
                                                  && models.l18 != nullptr
                                                  && models.l18->fhTb.isLoaded()
                                                  && models.l18->fhTb.numSlices() >= 16)
                                                     ? &models.l18->fhTb
                                                     : nullptr;
  const das::IndexedFhDasTablebase *largeFhL19 = (isTbNnAgent
                                                  && models.l19Plus != nullptr
                                                  && models.l19Plus->fhTb.isLoaded()
                                                  && models.l19Plus->fhTb.numSlices() >= 16)
                                                     ? &models.l19Plus->fhTb
                                                     : nullptr;
  const bool useLockstepFhBands = (cfg.games >= 32)
                                  && (cfg.mode == BenchMode::Full18
                                      || cfg.mode == BenchMode::Full19
                                      || cfg.mode == BenchMode::L19To28)
                                  && (largeFhL18 != nullptr || largeFhL19 != nullptr);

  std::vector<GameOutcome> outcomes(static_cast<size_t>(cfg.games));
  std::atomic<int> nextGame{0};
  std::atomic<int> doneGames{0};

  const auto t0 = std::chrono::steady_clock::now();
  if (useLockstepFhBands) {
    std::vector<GameSimSlot> slots(static_cast<size_t>(cfg.games));
    for (int g = 0; g < cfg.games; ++g) {
      initGameSlot(slots[static_cast<size_t>(g)], cfg, bc, g);
    }
    das::detail::PersistentWorkerPool pool(numThreads);
    struct alignas(128) BenchWorkerScratch {
      std::vector<LockPlacement> m1;
      std::vector<LockPlacement> m2;
      std::unique_ptr<das::RtDecisionWorkspace> rtWs;
    };
    std::vector<BenchWorkerScratch> wScratch(static_cast<size_t>(numThreads));
    for (auto &ws : wScratch) {
      ws.m1.reserve(64);
      ws.m2.reserve(64);
      if (needRtTables) {
        ws.rtWs = std::make_unique<das::RtDecisionWorkspace>();
      }
    }

    auto runBandTo = [&](int stopAtGameLines) {
      std::atomic<int> cursor{0};
      pool.run([&](int tid) {
        auto &ws = wScratch[static_cast<size_t>(tid)];
        while (true) {
          const int c0 = cursor.fetch_add(4, std::memory_order_relaxed);
          if (c0 >= cfg.games) {
            break;
          }
          const int c1 = std::min(cfg.games, c0 + 4);
          for (int g = c0; g < c1; ++g) {
            advanceGameUntil(slots[static_cast<size_t>(g)], stopAtGameLines, cfg, bc,
                             calibratedMovesPerMs7T, models, rtTablesByGrav, ws.rtWs.get(), ws.m1,
                             ws.m2);
          }
        }
      });
    };

    constexpr int BAND_WIDTH = 4;
    auto sweepFhTb = [&](const das::IndexedFhDasTablebase &fhTb) {
      const int minL =
          cfg.hasFhMinLine ? std::max(fhTb.minLines(), cfg.fhMinLine) : fhTb.minLines();
      const int maxL = fhTb.maxLines();
      if (minL > maxL) {
        return;
      }
      runBandTo(minL);
      const int initHi = std::min(maxL, minL + BAND_WIDTH + 3);
      for (int l = minL; l <= initHi; ++l) {
        fhTb.adviseSliceWillNeed(l);
      }
      for (int bandStart = minL; bandStart <= maxL; bandStart += BAND_WIDTH) {
        const int bandEnd = std::min(maxL + 1, bandStart + BAND_WIDTH);
        const int prefLo = bandStart + BAND_WIDTH + 4;
        const int prefHi = std::min(maxL, bandEnd + BAND_WIDTH + 3);
        for (int l = prefLo; l <= prefHi; ++l) {
          fhTb.adviseSliceWillNeed(l);
        }
        runBandTo(bandEnd);
        fhTb.adviseSlicesDontNeedBefore(bandStart, bandEnd);
      }
    };

    if (cfg.mode == BenchMode::Full18 && largeFhL18 != nullptr) {
      sweepFhTb(*largeFhL18);
    }
    if (largeFhL19 != nullptr && largeFhL19 != largeFhL18) {
      sweepFhTb(*largeFhL19);
    }
    runBandTo(std::numeric_limits<int>::max());
    for (int g = 0; g < cfg.games; ++g) {
      outcomes[static_cast<size_t>(g)] = finalizeGameSlot(slots[static_cast<size_t>(g)], cfg);
    }
  } else {
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(numThreads));
    for (int tid = 0; tid < numThreads; ++tid) {
      workers.emplace_back([&]() {
        std::vector<LockPlacement> m1, m2;
        m1.reserve(64);
        m2.reserve(64);
        std::unique_ptr<das::RtDecisionWorkspace> rtWs =
            needRtTables ? std::make_unique<das::RtDecisionWorkspace>() : nullptr;
        while (true) {
          const int g = nextGame.fetch_add(1, std::memory_order_relaxed);
          if (g >= cfg.games)
            break;
          outcomes[static_cast<size_t>(g)] = runSingleGame(cfg, bc, calibratedMovesPerMs7T, models,
                                                           rtTablesByGrav, rtWs.get(), g, m1, m2);
          const int done = doneGames.fetch_add(1, std::memory_order_relaxed) + 1;
          if (cfg.agent == AgentKind::Precompute
              && cfg.games >= 20
              && (done % 10 == 0 || done == cfg.games)) {
            const double sec =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            fprintf(stderr, "[precompute] %d/%d games done (%.1fs, %.1fs/game)\n", done, cfg.games,
                    sec, sec / done);
          }
        }
      });
    }
    for (auto &w : workers)
      w.join();
  }
  const double elapsed =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

  double sumScore = 0.0, sumScore120 = 0.0, sumScore130 = 0.0, sumScore140 = 0.0, sumScore200 = 0.0,
         sumScore220Uncond = 0.0, sumScore230 = 0.0, sumNorm = 0.0, sumEmp975 = 0.0,
         sumEndDisc975 = 0.0, sumLines = 0.0, sumPieces = 0.0;
  double sumScore220Cond = 0.0, sumDScore220All = 0.0, sumDScore220Surv = 0.0;
  double sumEndLinesKs = 0.0;
  uint64_t totalPieces = 0, totalTbHits = 0, totalAllOut = 0, totalPly3 = 0, totalHeightSum = 0;
  uint64_t totalMoves220 = 0, totalTbHits220 = 0;
  uint64_t totalTetrisLines = 0;
  int count120 = 0, transCount = 0, count140 = 0, count220 = 0, ksCount = 0, goalCount = 0,
      maxoutCount = 0;
  int deathsLt120 = 0, deaths120to129 = 0, deaths130to139 = 0, deaths140plus = 0;
  int deaths130to199 = 0, deaths200to209 = 0, deaths210to219 = 0, deaths220to229 = 0,
      deaths230plus = 0;
  uint64_t sumH120 = 0, sumH130 = 0, sumH140 = 0;
  int cntH120 = 0, cntH130 = 0, cntH140 = 0;
  const int summaryStartLines =
      (cfg.mode == BenchMode::L19 || cfg.mode == BenchMode::L19To28) ? 130 : 0;
  std::vector<double> scores;
  scores.reserve(outcomes.size());

  for (const auto &o : outcomes) {
    const double sc = static_cast<double>(o.score);
    scores.push_back(sc);
    sumScore += sc;
    sumScore120 += static_cast<double>(o.scoreAt120);
    sumScore130 += static_cast<double>(o.scoreAt130);
    sumScore140 += static_cast<double>(o.scoreAt140);
    sumScore200 += static_cast<double>(o.scoreAt200);
    sumScore220Uncond += static_cast<double>(o.scoreAt220);
    sumScore230 += static_cast<double>(o.scoreAt230);
    sumNorm += o.normTetris;
    sumEmp975 += o.empPerLine975;
    sumEndDisc975 += o.endDiscPow975;
    sumLines += o.lines;
    sumPieces += o.pieces;
    totalPieces += static_cast<uint64_t>(o.pieces);
    totalTbHits += o.tbHits;
    totalAllOut += o.allOutMoves;
    totalPly3 += o.ply3Moves;
    totalMoves220 += o.moves220to229;
    totalTbHits220 += o.tbHits220to229;
    totalHeightSum += o.sumMaxHeight;
    totalTetrisLines += static_cast<uint64_t>(o.tetrisCount) * 4ULL;
    if (o.reached120)
      count120++;
    if (o.reachedTransition)
      transCount++;
    if (o.reached140)
      count140++;
    if (o.reached220) {
      count220++;
      sumScore220Cond += static_cast<double>(o.scoreAt220);
      sumDScore220All += static_cast<double>(o.scoreAt230 - o.scoreAt220);
    }
    if (o.reachedKillscreen) {
      ksCount++;
      sumDScore220Surv += static_cast<double>(o.scoreAt230 - o.scoreAt220);
      sumEndLinesKs += static_cast<double>(o.linesAt230);
    }
    if (o.reachedGoal)
      goalCount++;
    if (o.reachedMaxout)
      maxoutCount++;
    if (o.maxHAt120 >= 0) {
      sumH120 += static_cast<uint64_t>(o.maxHAt120);
      cntH120++;
    }
    if (o.maxHAt130 >= 0) {
      sumH130 += static_cast<uint64_t>(o.maxHAt130);
      cntH130++;
    }
    if (o.maxHAt140 >= 0) {
      sumH140 += static_cast<uint64_t>(o.maxHAt140);
      cntH140++;
    }
    if (o.toppedOut) {
      const int dLines = summaryStartLines + o.lines;
      if (dLines < 120)
        deathsLt120++;
      else if (dLines < 130)
        deaths120to129++;
      else if (dLines < 140)
        deaths130to139++;
      else
        deaths140plus++;
      if (dLines >= 130 && dLines < 200)
        deaths130to199++;
      else if (dLines >= 200 && dLines < 210)
        deaths200to209++;
      else if (dLines >= 210 && dLines < 220)
        deaths210to219++;
      else if (dLines >= 220 && dLines < 230)
        deaths220to229++;
      else if (dLines >= 230)
        deaths230plus++;
    }
  }

  const double n = static_cast<double>(cfg.games);
  const double meanScore = sumScore / n;
  const double meanNorm = sumNorm / n;
  const double meanEmp975 = sumEmp975 / n;
  const double meanEndDisc975 = sumEndDisc975 / n;
  const double renewalDenom = std::max(1e-9, 1.0 - meanEndDisc975);
  const double meanEmp975Inf = meanEmp975 / renewalDenom;

  double varScoreAcc = 0.0, varNormAcc = 0.0, varEmp975Acc = 0.0, varEmp975InfAcc = 0.0;
  for (const auto &o : outcomes) {
    const double ds = static_cast<double>(o.score) - meanScore;
    const double dn = o.normTetris - meanNorm;
    const double de = o.empPerLine975 - meanEmp975;
    const double uInf = (o.empPerLine975 - meanEmp975Inf * (1.0 - o.endDiscPow975)) / renewalDenom;
    varScoreAcc += ds * ds;
    varNormAcc += dn * dn;
    varEmp975Acc += de * de;
    varEmp975InfAcc += uInf * uInf;
  }
  const double seScore = (cfg.games > 1) ? std::sqrt((varScoreAcc / (n - 1.0)) / n) : 0.0;
  const double seNorm = (cfg.games > 1) ? std::sqrt((varNormAcc / (n - 1.0)) / n) : 0.0;
  const double seEmp975 = (cfg.games > 1) ? std::sqrt((varEmp975Acc / (n - 1.0)) / n) : 0.0;
  const double seEmp975Inf = (cfg.games > 1) ? std::sqrt((varEmp975InfAcc / (n - 1.0)) / n) : 0.0;

  std::sort(scores.begin(), scores.end());
  const double medScore = percentileSorted(scores, 0.50);
  const double p90Score = percentileSorted(scores, 0.90);
  const double maxScore = scores.empty() ? 0.0 : scores.back();
  const double trtPct =
      (sumLines > 0.0) ? (100.0 * static_cast<double>(totalTetrisLines) / sumLines) : 0.0;
  const double avgMaxH =
      totalPieces ? (static_cast<double>(totalHeightSum) / static_cast<double>(totalPieces)) : 0.0;

  if (cfg.agent == AgentKind::Eval2Ply) {
    printf(
        "BENCH mode=%s speed=%s agent=%s games=%d seed=%llu rng=%s aggro=%s goal=%d threads=%d\n",
        modeName(cfg.mode), das::inputSpeedName(cfg.inputSpeed), agentName(cfg.agent), cfg.games,
        static_cast<unsigned long long>(cfg.seed), das::rngModeName(cfg.rngMode),
        das::aggroLevelName(cfg.aggro), lineGoal, numThreads);
  } else if (cfg.agent == AgentKind::Precompute) {
    printf("BENCH mode=%s speed=%s agent=%s games=%d seed=%llu rng=%s aggro=%s goal=%d rt=%d "
           "das=%d playouts=%dx%d b=%d threads=%d\n",
           modeName(cfg.mode), das::inputSpeedName(cfg.inputSpeed), agentName(cfg.agent), cfg.games,
           static_cast<unsigned long long>(cfg.seed), das::rngModeName(cfg.rngMode),
           das::aggroLevelName(cfg.aggro), lineGoal, cfg.reactionTime, cfg.useDas, cfg.playoutCount,
           cfg.playoutLength, cfg.pruningBreadth, numThreads);
  } else {
    printf("BENCH mode=%s speed=%s agent=%s games=%d seed=%llu rng=%s goal=%d", modeName(cfg.mode),
           das::inputSpeedName(cfg.inputSpeed), agentName(cfg.agent), cfg.games,
           static_cast<unsigned long long>(cfg.seed), das::rngModeName(cfg.rngMode), lineGoal);
    if (cfg.agent == AgentKind::TbNnPrecompute) {
      printf(" rt=%d das=%d", cfg.reactionTime, cfg.useDas);
    }
    const bool anyFhHorizonNn = hasDualModel
                                    ? (modelL18.hasFhHorizonNn() || modelL19.hasFhHorizonNn())
                                    : modelSingle.hasFhHorizonNn();
    printf(" m=%.2f", cfg.outMargin);
    if (anyFhHorizonNn) {
      const double effFhMargin =
          cfg.hasOutMarginFh ? cfg.outMarginFh : (cfg.hasOutMargin ? cfg.outMargin : 0.04);
      printf(" mFh=%.3f", effFhMargin);
    }
    printf(" ply=%d", cfg.outPly);
    if (cfg.outPly == 3) {
      if (cfg.outPly3Mode == das::OutPly3Trigger::Risk) {
        printf("[risk,h>=%d,holes>=%d,k=%d]", cfg.outPly3MinHeight, cfg.outPly3MinHoles,
               cfg.outTopK);
      } else {
        printf("[%s,k=%d]", das::outPly3TriggerName(cfg.outPly3Mode), cfg.outTopK);
      }
    }
    if (cfg.hasFhMinLine) {
      printf(" fhMin=%d", cfg.fhMinLine);
    }
    if (hasDualModel) {
      if (cfg.transBlendStart > 0) {
        printf(" transBlend=%d->130[%s]", cfg.transBlendStart,
               das::transBlendModeName(cfg.transBlendMode));
      }
      const std::string l18Lbl = modelL18.tbLabel();
      const std::string l19Lbl = modelL19.tbLabel();
      const std::string l18Nn = modelL18.nnLabel();
      const std::string l19Nn = modelL19.nnLabel();
      printf(" gamma=l18:%.4f[%s],l19:%.4f[%s] tb=dual(l18=%s,l19=%s) nn=dual(l18=%s,l19=%s) "
             "threads=%d\n",
             modelL18.gamma, das::discountModeName(modelL18.discountMode), modelL19.gamma,
             das::discountModeName(modelL19.discountMode), l18Lbl.c_str(), l19Lbl.c_str(),
             l18Nn.c_str(), l19Nn.c_str(), numThreads);
    } else {
      const std::string sLbl = modelSingle.tbLabel();
      const std::string sNn = modelSingle.nnLabel();
      printf(" gamma=%.4f[%s] tb=%s nn=%s threads=%d\n", modelSingle.gamma,
             das::discountModeName(modelSingle.discountMode), sLbl.c_str(), sNn.c_str(),
             numThreads);
    }
  }
  printf("  Score:      %.0f +/- %.0f | med=%.0f p90=%.0f max=%.0f\n", meanScore, seScore, medScore,
         p90Score, maxScore);
  printf("  NormTetris: %.3f +/- %.3f | lines=%.2f pieces=%.1f | TRT=%.1f%% | avgMaxH=%.2f\n",
         meanNorm, seNorm, sumLines / n, sumPieces / n, trtPct, avgMaxH);
  printf("  Emp975:     raw=%.4f +/- %.4f | inf=%.4f +/- %.4f (meanD=%.4f%s)", meanEmp975, seEmp975,
         meanEmp975Inf, seEmp975Inf, meanEndDisc975, cfg.startRtAnchor ? ", anchor=RT" : "");
  if (!hasDualModel
      && modelSingle.rtTb.isLoaded()
      && modelSingle.rtTb.emptyBoardValue() > 0.0
      && modelSingle.discountMode == das::DiscountMode::PerLine
      && std::abs(modelSingle.gamma - 0.975) < 1e-9) {
    const double tb0 = modelSingle.rtTb.emptyBoardValue();
    printf(" | TB(0)=%.4f | diff=%+.4f", tb0, meanEmp975Inf - tb0);
  }
  printf("\n");
  auto printEndgameSummary = [&]() {
    const double surv220to230 =
        (count220 > 0) ? (100.0 * static_cast<double>(ksCount) / static_cast<double>(count220))
                       : 0.0;
    auto fmtOpt = [](double num, int cnt, const char *fmt) -> std::string {
      if (cnt <= 0)
        return "n/a";
      char buf[32];
      std::snprintf(buf, sizeof(buf), fmt, num / static_cast<double>(cnt));
      return std::string(buf);
    };
    const std::string s220 = fmtOpt(sumScore220Cond, count220, "%.0f");
    const std::string dAll = fmtOpt(sumDScore220All, count220, "+%.0f");
    const std::string dSurv = fmtOpt(sumDScore220Surv, ksCount, "+%.0f");
    const std::string endL = fmtOpt(sumEndLinesKs, ksCount, "%.2f");
    printf("  Endgame:    surv220->230=%d/%d (%.1f%%) | scoreAt220=%s (uncond:%.0f) | "
           "scoreAt200=%.0f | dScore(220->230)=%s (surv:%s) | avgKsEndLines=%s",
           ksCount, count220, surv220to230, s220.c_str(), sumScore220Uncond / n, sumScore200 / n,
           dAll.c_str(), dSurv.c_str(), endL.c_str());
    if (isTbNnAgent && totalMoves220 > 0) {
      printf(" | hit220-229=%.2f%%",
             100.0 * static_cast<double>(totalTbHits220) / static_cast<double>(totalMoves220));
    }
    printf("\n");
    if (cfg.mode == BenchMode::Full18) {
      printf("  Deaths:     0-119=%d | 120-129=%d | 130-199=%d | 200-209=%d | 210-219=%d | "
             "220-229=%d",
             deathsLt120, deaths120to129, deaths130to199, deaths200to209, deaths210to219,
             deaths220to229);
      if (deaths230plus > 0) {
        printf(" | 230+=%d", deaths230plus);
      }
      printf("\n");
    }
  };
  if (cfg.mode == BenchMode::Full18) {
    printf("  Rates:      trans(L>=130)=%.1f%% | ks(L>=230)=%.1f%% | maxout(>=1M)=%.1f%% | "
           "scoreAt130=%.0f | scoreAt230=%.0f\n",
           100.0 * transCount / n, 100.0 * ksCount / n, 100.0 * maxoutCount / n, sumScore130 / n,
           sumScore230 / n);
    if (lineGoal == 0 || lineGoal >= FULL18_TRANS_WINDOW_HI) {
      const double surv120to140 =
          (count120 > 0) ? (100.0 * static_cast<double>(count140) / static_cast<double>(count120))
                         : 0.0;
      auto fmtAvgH = [](uint64_t sum, int cnt) -> std::string {
        if (cnt <= 0)
          return "n/a";
        char buf[16];
        std::snprintf(buf, sizeof(buf), "%.2f",
                      static_cast<double>(sum) / static_cast<double>(cnt));
        return std::string(buf);
      };
      const std::string h120 = fmtAvgH(sumH120, cntH120);
      const std::string h130 = fmtAvgH(sumH130, cntH130);
      const std::string h140 = fmtAvgH(sumH140, cntH140);
      printf("  Trans:      surv120->140=%d/%d (%.1f%%) | ", count140, count120, surv120to140);
      if (lineGoal == FULL18_TRANS_WINDOW_HI) {
        printf("deaths(<120/120-129/130-139)=%d/%d/%d", deathsLt120, deaths120to129,
               deaths130to139);
      } else if (lineGoal > FULL18_TRANS_WINDOW_HI) {
        printf("deaths(<120/120-129/130-139/140-%d)=%d/%d/%d/%d", lineGoal - 1, deathsLt120,
               deaths120to129, deaths130to139, deaths140plus);
      } else {
        printf("deaths(<120/120-129/130-139/140+)=%d/%d/%d/%d", deathsLt120, deaths120to129,
               deaths130to139, deaths140plus);
      }
      printf(" | avgH(@120/@130/@140)=%s/%s/%s | scoreAt120=%.0f scoreAt140=%.0f\n", h120.c_str(),
             h130.c_str(), h140.c_str(), sumScore120 / n, sumScore140 / n);
    }
    if (lineGoal == 0 || lineGoal >= FULL18_KILLSCREEN_LINES) {
      printEndgameSummary();
    }
  } else if (cfg.mode == BenchMode::Full19) {
    printf("  Rates:      trans(L>=140)=%.1f%% | ks(L>=230)=%.1f%% | goal(%dl)=%.1f%% | "
           "maxout(>=1M)=%.1f%% | scoreAt140=%.0f | scoreAt230=%.0f\n",
           100.0 * count140 / n, 100.0 * ksCount / n, lineGoal, 100.0 * goalCount / n,
           100.0 * maxoutCount / n, sumScore140 / n, sumScore230 / n);
    if (lineGoal == 0 || lineGoal >= FULL18_KILLSCREEN_LINES) {
      printEndgameSummary();
    }
  } else if (cfg.mode == BenchMode::L19To28) {
    printf("  Rates:      ks(L>=230)=%.1f%% | goal(%dl)=%.1f%% | scoreAt230=%.0f\n",
           100.0 * ksCount / n, lineGoal, 100.0 * goalCount / n, sumScore230 / n);
    if (lineGoal == 0 || FULL18_TRANSITION_LINES + lineGoal >= FULL18_KILLSCREEN_LINES) {
      printEndgameSummary();
    }
  } else {
    printf("  Rates:      goal(%dl)=%.1f%% | maxout(>=1M)=%.1f%%\n", lineGoal,
           100.0 * goalCount / n, 100.0 * maxoutCount / n);
  }
  if (isTbNnAgent && totalPieces > 0) {
    printf("  TB Stats:   hit=%.2f%% | allOut=%.2f%%",
           100.0 * static_cast<double>(totalTbHits) / static_cast<double>(totalPieces),
           100.0 * static_cast<double>(totalAllOut) / static_cast<double>(totalPieces));
    if (cfg.outPly == 3) {
      printf(" | ply3=%.2f%%",
             100.0 * static_cast<double>(totalPly3) / static_cast<double>(totalPieces));
    }
    printf("\n");
  }
  printf("  Speed:      %.2fs total | %.1f mv/s | %.3f ms/mv (wall)\n", elapsed,
         static_cast<double>(totalPieces) / std::max(1e-6, elapsed),
         (elapsed * 1000.0) / std::max<uint64_t>(1, totalPieces));
  if (!writeNbGamesCsv(cfg.dumpGamesPath, cfg.seed, summaryStartLines, outcomes)) {
    return 1;
  }
  return 0;
}
