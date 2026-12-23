#ifndef DAS_TABLEBASE_DAS_ENGINE_20ROW_HPP
#define DAS_TABLEBASE_DAS_ENGINE_20ROW_HPP

// Unified single-entrypoint 20-row DAS Tablebase + NNUE move router.
//
// Owns all play-mode and regime/policy routing in one place:
//   - PlayMode::NextBox: L18 stationary (0f or V_RT) vs. L18->L19 transition blending vs. L19+
//     stationary vs. finite-horizon SRTBS001 specialists, plus SRNNF001 vs. stationary out-of-TB
//     margin selection and optional unbacked-RT ply capping.
//   - PlayMode::NoNextBox: stationary 10 Hz V(b, prev) hybrid search (SRTBN002 + SRNNN002) with
//     optional 2-ply allOut expectimax and selective 3-ply beam rescue.
//
// Callers (benchmark_20row, das_inspector, and future live_game_server integrations) bind their
// loaded model views (Indexed* or Mapped*) once and issue generic requests through
// resolveUnifiedRoute(), chooseUnifiedDasMove(), or the zero-overhead Board20 overload
// chooseUnifiedDasMoveBoard20().

#include "nnb_search_20row.hpp"
#include "tbnn_precompute_adapter.hpp"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace das {

inline constexpr int UNIFIED_L18_TRANSITION_LINES = 130;

enum class UnifiedRouteKind : uint8_t {
  Stationary0f = 0,
  StationaryRt = 1,
  TransBlend = 2,
  FiniteHorizon = 3,
};

inline const char *unifiedRouteKindName(UnifiedRouteKind kind) noexcept {
  switch (kind) {
  case UnifiedRouteKind::Stationary0f:
    return "stationary_0f";
  case UnifiedRouteKind::StationaryRt:
    return "stationary_rt";
  case UnifiedRouteKind::TransBlend:
    return "trans_blend";
  case UnifiedRouteKind::FiniteHorizon:
    return "finite_horizon";
  }
  return "unknown";
}

// Non-owning view of one Next-Box speed regime's loaded tablebases and NNUEs.
template <typename V3TbType, typename RtTbType, typename FhTbType> struct UnifiedNbRegimeModels {
  const V3TbType *v3Tb = nullptr;
  const RtTbType *rtTb = nullptr;
  const FhTbType *fhTb = nullptr;
  const TinyDasNet *nn = nullptr;
  const TinyDasNet *nnFh = nullptr;
  const SpatialNet20 *spatialStat = nullptr;
  const SpatialNet20 *spatialFh = nullptr;
  double gamma = 0.995;
  DiscountMode discountMode = DiscountMode::PerPiece;
  double statEmptyVal = 0.0;

  bool hasV3Tb() const noexcept { return v3Tb != nullptr && v3Tb->isLoaded(); }
  bool hasRtTb() const noexcept { return rtTb != nullptr && rtTb->isLoaded(); }
  bool hasFhTb() const noexcept { return fhTb != nullptr && fhTb->isLoaded(); }
  bool hasNn() const noexcept {
    return nn != nullptr
           && nn->isLoaded()
           && nn->playMode == PlayMode::NextBox
           && !nn->isFiniteHorizon();
  }
  bool hasFhNn() const noexcept {
    return nnFh != nullptr && nnFh->isLoaded() && nnFh->playMode == PlayMode::NextBox;
  }
  const TinyDasNet *effectiveFhNn() const noexcept {
    return hasFhNn() ? nnFh : (hasNn() ? nn : nullptr);
  }
  bool hasSpatialStat() const noexcept {
    return spatialStat != nullptr
           && spatialStat->isLoaded()
           && !spatialStat->isFiniteHorizon()
           && spatialStat->supportsDasK2();
  }
  bool hasStationaryRt() const noexcept {
    return hasRtTb() || (!hasV3Tb() && ((hasNn() && nn->outDim > NUM_PIECES) || hasSpatialStat()));
  }
  bool useRtPath() const noexcept { return hasStationaryRt() || hasFhTb(); }
};

// Non-owning view of one No-Next-Box speed regime's loaded tablebase and NNUEs.
// Kept strictly distinct from UnifiedNbRegimeModels so NB SRTBS001 pointers can never be confused
// with future SRTBSN01 NNB finite-horizon tablebases.
template <typename NnbTbType> struct UnifiedNnbRegimeModels {
  const NnbTbType *nnbTb = nullptr;
  const TinyDasNet *nn = nullptr;
  const TinyDasNet *nnFh = nullptr;
  double gamma = 0.975;
  DiscountMode discountMode = DiscountMode::PerLine;
  double statEmptyVal = 0.0;

  bool hasNnbTb() const noexcept { return nnbTb != nullptr && nnbTb->isLoaded(); }
  bool hasNn() const noexcept {
    return nn != nullptr
           && nn->isLoaded()
           && nn->playMode == PlayMode::NoNextBox
           && !nn->isFiniteHorizon();
  }
  bool hasFhNn() const noexcept {
    return nnFh != nullptr && nnFh->isLoaded() && nnFh->playMode == PlayMode::NoNextBox;
  }
  bool hasModel() const noexcept { return hasNnbTb() || hasNn(); }
};

// Non-owning bundle of symmetric per-mode (Next-Box and No-Next-Box) single- or dual-regime models
// plus gravity-indexed RT move tables (used only by Next-Box RT routes).
template <typename V3TbType, typename RtTbType, typename FhTbType,
          typename NnbTbType = IndexedNnbTablebase>
struct UnifiedEngineModels {
  using NbRegime = UnifiedNbRegimeModels<V3TbType, RtTbType, FhTbType>;
  using NnbRegime = UnifiedNnbRegimeModels<NnbTbType>;

  struct NbBundle {
    bool dualRegime = false;
    NbRegime primary{}; // Single-regime model, or L18 regime when dualRegime == true
    NbRegime l19Plus{}; // L19+ regime when dualRegime == true

    const NbRegime &regimeForLevel(int level) const noexcept {
      return (dualRegime && level >= 19) ? l19Plus : primary;
    }
  };

  struct NnbBundle {
    bool dualRegime = false;
    NnbRegime primary{}; // Single-regime model, or L18 regime when dualRegime == true
    NnbRegime l19Plus{}; // L19+ regime when dualRegime == true

    const NnbRegime &regimeForLevel(int level) const noexcept {
      return (dualRegime && level >= 19) ? l19Plus : primary;
    }
  };

  NbBundle nb{};
  NnbBundle nnb{};
  const DasRtMoveTables *rtTablesByGrav[4] = {}; // Indexed by gravity in [1..3]

  const NbRegime &nbRegimeForLevel(int level) const noexcept { return nb.regimeForLevel(level); }
  const NnbRegime &nnbRegimeForLevel(int level) const noexcept { return nnb.regimeForLevel(level); }

  const DasRtMoveTables *rtTablesForLevel(int level) const noexcept {
    const int g = getGravity20(level);
    return (g >= 1 && g <= 3) ? rtTablesByGrav[static_cast<size_t>(g)] : nullptr;
  }
};

// Per-request routing & search configuration passed into resolveUnifiedRoute /
// chooseUnifiedDasMove / chooseUnifiedDasMoveBoard20.
struct UnifiedEngineConfig {
  PlayMode playMode = PlayMode::NextBox;
  InputSpeed inputSpeed = InputSpeed::Hz10;
  int dasCharge = DAS_CHARGE_MAX;
  int reactionTime = 18;
  double outMargin = 0.25;
  double outMarginFh = 0.04; // Applied when FiniteHorizon uses a horizon-normalized SRNNF001 net
  double spatialMarginStat = 0.0; // Separate margin (Teq) for triggered stationary spatial RT turns
  int spatialK1Stat = 0; // 0 = 1-ply stationary spatial, >0 = k1-pruned 2-ply, -1 = unpruned 2-ply
  double spatialMarginFh =
      0.0; // Separate margin (in FH_POINT_UNIT = 36k units) for triggered spatial FH turns
  int spatialK1 =
      0; // 0 = 1-ply spatial FH, >0 = k1-pruned 2-ply spatial FH, -1 = unpruned 2-ply spatial FH
  NnSearchConfig20 outCfg = NnSearchConfig20::ply2();
  RngMode rngMode = RngMode::Nes;
  AggressionLevel aggro = AGGRO;
  bool enableHorizonRouting = true;  // Enables FH slice activation and L18->L19 transition blending
  bool stationaryAfterState = false; // Holds returned afterState level/lines fixed when true
  int transBlendStart = 0; // 0 disables; 1..128 linearly blends L18->L19 on lines start+1..129
  TransBlendMode transBlendMode = TransBlendMode::Full;
  int fhMinLine = 0; // 0 uses fhTb->minLines(); >0 activates FH only for lines >= fhMinLine
  bool capUnbackedRtToPly2 = false; // Caps ply<=2 when an RT route lacks a loaded TB
  int nnbAllOutPly2TopK = 0; // NNB allOut 2-ply expectimax cap (0=off; ALL_OUT_PLY2_ALL_MOVES=all)
  int nnbAllOutPly3BeamK1 =
      0; // NNB double-miss 3-ply beam ply-1 width (0=off; 1..MAX_PLY3_BEAM_K1)
  int nnbAllOutPly3BeamK2 =
      0; // NNB double-miss 3-ply beam ply-2 width (0=off; 1..MAX_PLY3_BEAM_K2)
};

// Resolved route for a given (playMode, level, lines) query. Pure and deterministic so callers like
// das_inspector (/state-info, /moves) and chooseUnifiedDasMove always agree 100%.
template <typename V3TbType, typename RtTbType, typename FhTbType,
          typename NnbTbType = IndexedNnbTablebase>
struct UnifiedRouteDecision {
  using NbRegime = UnifiedNbRegimeModels<V3TbType, RtTbType, FhTbType>;
  using NnbRegime = UnifiedNnbRegimeModels<NnbTbType>;

  PlayMode playMode = PlayMode::NextBox;
  UnifiedRouteKind kind = UnifiedRouteKind::Stationary0f;
  const NbRegime *nbActive = nullptr;
  const NbRegime *nbBlendTarget = nullptr;
  const NnbRegime *nnbActive = nullptr;
  const FhTbType *terminalFhTb = nullptr;
  const DasRtMoveTables *moveTables = nullptr;
  const DasRtMoveTables *l19MoveTables = nullptr;
  double blendAlpha = 0.0;
  double effectiveMargin = 0.0;
  int effectivePly = 2;
  int dasBuckets = 1;

  bool isNnb() const noexcept { return playMode == PlayMode::NoNextBox; }
  bool isFh() const noexcept { return kind == UnifiedRouteKind::FiniteHorizon; }
  bool isBlend() const noexcept { return kind == UnifiedRouteKind::TransBlend; }
  bool usesRtMoveTables() const noexcept {
    return playMode == PlayMode::NextBox && kind != UnifiedRouteKind::Stationary0f;
  }

  const char *regimeLabel(int level) const noexcept {
    if (playMode == PlayMode::NoNextBox) {
      return (level >= 19) ? "L19+ NNB" : "L18 NNB";
    }
    if (kind == UnifiedRouteKind::FiniteHorizon) {
      return (level >= 19) ? "L19 FH" : "L18 FH";
    }
    if (kind == UnifiedRouteKind::TransBlend) {
      return "L18->L19";
    }
    return (level >= 19) ? "L19+" : "L18";
  }
};

using IndexedUnifiedModels = UnifiedEngineModels<IndexedDasTablebase, IndexedDasRtTablebase,
                                                 IndexedFhDasTablebase, IndexedNnbTablebase>;
using MappedUnifiedModels = UnifiedEngineModels<MappedDasTablebase, MappedDasRtTablebase,
                                                MappedFhDasTablebase, MappedNnbTablebase>;
using IndexedUnifiedRoute = UnifiedRouteDecision<IndexedDasTablebase, IndexedDasRtTablebase,
                                                 IndexedFhDasTablebase, IndexedNnbTablebase>;
using MappedUnifiedRoute = UnifiedRouteDecision<MappedDasTablebase, MappedDasRtTablebase,
                                                MappedFhDasTablebase, MappedNnbTablebase>;

template <typename V3TbType, typename RtTbType, typename FhTbType, typename NnbTbType>
inline UnifiedRouteDecision<V3TbType, RtTbType, FhTbType, NnbTbType>
resolveUnifiedRoute(int level, int lines,
                    const UnifiedEngineModels<V3TbType, RtTbType, FhTbType, NnbTbType> &models,
                    const UnifiedEngineConfig &cfg) noexcept {
  UnifiedRouteDecision<V3TbType, RtTbType, FhTbType, NnbTbType> d{};
  d.playMode = cfg.playMode;
  d.effectiveMargin = cfg.outMargin;

  if (cfg.playMode == PlayMode::NoNextBox) {
    d.kind = UnifiedRouteKind::Stationary0f;
    d.nnbActive = &models.nnb.regimeForLevel(level);
    d.dasBuckets = 1;
    if (cfg.nnbAllOutPly2TopK > 0 && cfg.nnbAllOutPly3BeamK1 > 0 && cfg.nnbAllOutPly3BeamK2 > 0) {
      d.effectivePly = 3;
    } else if (cfg.nnbAllOutPly2TopK > 0) {
      d.effectivePly = 2;
    } else {
      d.effectivePly = 1;
    }
    return d;
  }

  const auto &active = models.nb.regimeForLevel(level);
  d.nbActive = &active;
  d.effectivePly = cfg.outCfg.ply;

  if (!active.useRtPath()) {
    d.kind = UnifiedRouteKind::Stationary0f;
    d.dasBuckets = 1;
    return d;
  }

  d.moveTables = models.rtTablesForLevel(level);

  const bool fhActive = cfg.enableHorizonRouting
                        && active.hasFhTb()
                        && active.fhTb->hasLineCount(lines)
                        && (cfg.fhMinLine <= 0 || lines >= cfg.fhMinLine);
  if (fhActive) {
    d.kind = UnifiedRouteKind::FiniteHorizon;
    d.dasBuckets = active.fhTb->numDasBuckets();
    if (models.nb.dualRegime && level <= 18 && models.nb.l19Plus.hasFhTb()) {
      d.terminalFhTb = models.nb.l19Plus.fhTb;
    }
    const TinyDasNet *effFhNn = active.effectiveFhNn();
    if (effFhNn != nullptr && effFhNn->isFiniteHorizon()) {
      d.effectiveMargin = cfg.outMarginFh;
    }
    return d;
  }

  d.dasBuckets = resolveRtBucketCount(active.hasRtTb() ? active.rtTb : nullptr,
                                      active.hasNn() ? active.nn : nullptr,
                                      active.hasSpatialStat() ? active.spatialStat : nullptr);

  const bool blendActive = cfg.enableHorizonRouting
                           && models.nb.dualRegime
                           && cfg.transBlendStart > 0
                           && cfg.transBlendStart <= UNIFIED_L18_TRANSITION_LINES - 2
                           && level <= 18
                           && lines > cfg.transBlendStart
                           && lines < UNIFIED_L18_TRANSITION_LINES
                           && models.nb.primary.hasStationaryRt()
                           && models.nb.l19Plus.hasStationaryRt();
  if (blendActive) {
    d.kind = UnifiedRouteKind::TransBlend;
    d.nbBlendTarget = &models.nb.l19Plus;
    d.l19MoveTables = models.rtTablesForLevel(19);
    d.blendAlpha = static_cast<double>(lines - cfg.transBlendStart)
                   / static_cast<double>(UNIFIED_L18_TRANSITION_LINES - cfg.transBlendStart);
    if (cfg.capUnbackedRtToPly2 && (!active.hasRtTb() || !models.nb.l19Plus.hasRtTb())) {
      d.effectivePly = std::min(d.effectivePly, 2);
    }
    return d;
  }

  d.kind = UnifiedRouteKind::StationaryRt;
  if (cfg.capUnbackedRtToPly2 && !active.hasRtTb()) {
    d.effectivePly = std::min(d.effectivePly, 2);
  }
  return d;
}

struct UnifiedMoveResult {
  TbNnPrecomputeResult move{};
  PlayMode playMode = PlayMode::NextBox;
  UnifiedRouteKind routeKind = UnifiedRouteKind::Stationary0f;
  double blendAlpha = 0.0;
  double effectiveMargin = 0.0;
  int effectivePly = 2;
  int dasBuckets = 1;
  const char *error = nullptr; // Non-null only on caller misconfiguration
};

// Zero-overhead Board20 entrypoint for PlayMode::NoNextBox: skips GameState construction while
// routing through resolveUnifiedRoute() and populating the exact same UnifiedMoveResult fields.
template <typename V3TbType, typename RtTbType, typename FhTbType, typename NnbTbType>
inline UnifiedMoveResult chooseUnifiedDasMoveBoard20(
    const Board20 &board, int level, int lines, int curPieceIdx,
    const UnifiedEngineModels<V3TbType, RtTbType, FhTbType, NnbTbType> &models,
    const UnifiedEngineConfig &cfg, PlacementList &plScratch,
    std::vector<ScoredNnbMove20> *scoredOut = nullptr) noexcept {
  UnifiedMoveResult out{};
  out.playMode = cfg.playMode;
  if (cfg.playMode != PlayMode::NoNextBox) {
    out.error = "chooseUnifiedDasMoveBoard20 requires PlayMode::NoNextBox";
    return out;
  }
  if (curPieceIdx < 0 || curPieceIdx >= NUM_PIECES) {
    out.error = "Invalid curPieceIdx";
    return out;
  }

  const auto route = resolveUnifiedRoute(level, lines, models, cfg);
  out.routeKind = route.kind;
  out.blendAlpha = route.blendAlpha;
  out.effectiveMargin = route.effectiveMargin;
  out.effectivePly = route.effectivePly;
  out.dasBuckets = route.dasBuckets;

  const auto *reg = route.nnbActive;
  if (reg == nullptr) {
    out.error = "Missing active NNB regime";
    return out;
  }

  HybridNnbOptions20 nnbOpts{};
  nnbOpts.gateNonKeyToZero = false;
  nnbOpts.allOutPly2TopK = cfg.nnbAllOutPly2TopK;
  nnbOpts.allOutPly3BeamK1 = cfg.nnbAllOutPly3BeamK1;
  nnbOpts.allOutPly3BeamK2 = cfg.nnbAllOutPly3BeamK2;

  const HybridNnbChoice20 ch = chooseHybridNnbMove20(
      board, curPieceIdx, getGravity20(level), reg->gamma, reg->discountMode,
      reg->hasNnbTb() ? reg->nnbTb : nullptr, reg->hasNn() ? reg->nn : nullptr,
      route.effectiveMargin, plScratch, nnbOpts, scoredOut);

  out.move.hasMove = ch.hasMove;
  out.move.rot = static_cast<int>(ch.move.rot);
  out.move.x = static_cast<int>(ch.move.x);
  out.move.y = static_cast<int>(ch.move.y);
  out.move.tuckInput = ch.move.tuckInput;
  out.move.dasChargeAfter = DAS_CHARGE_MAX;
  out.move.linesCleared = static_cast<int>(ch.linesCleared);
  out.move.anyPly1InTb = ch.anyInTb;
  out.move.chosenInTb = ch.chosenInTb;
  out.move.usedAllOutFallback = ch.allOut;
  out.move.usedPly2 = ch.usedPly2;
  out.move.ply2HasTbBranch = ch.ply2HasTbBranch;
  out.move.usedPly3 = ch.usedPly3;
  out.move.ply3HasTbBranch = ch.ply3HasTbBranch;
  out.move.chosenScore = ch.chosenScore;
  out.move.afterBoard = ch.afterBoard;
  return out;
}

// Single backend entrypoint: resolves the active play mode and regime/route from
// (cfg.playMode, state.level, state.lines) and executes the exact move search.
//   - PlayMode::NoNextBox accepts nextPieceIdx == -1 (or any valid 0..6, ignored) and needs no ws.
//   - PlayMode::NextBox requires nextPieceIdx in [0..6]; `ws` may be null only on Stationary0f.
template <typename V3TbType, typename RtTbType, typename FhTbType, typename NnbTbType>
inline UnifiedMoveResult
chooseUnifiedDasMove(const GameState &state, int curPieceIdx, int nextPieceIdx,
                     const UnifiedEngineModels<V3TbType, RtTbType, FhTbType, NnbTbType> &models,
                     const UnifiedEngineConfig &cfg, RtDecisionWorkspace *ws,
                     const BackendContexts &bc) {
  UnifiedMoveResult out{};
  out.playMode = cfg.playMode;
  if (curPieceIdx < 0 || curPieceIdx >= NUM_PIECES) {
    out.error = "Invalid curPieceIdx";
    return out;
  }

  if (cfg.playMode == PlayMode::NoNextBox) {
    if (cfg.inputSpeed != InputSpeed::Hz10) {
      out.error = "30hz inputSpeed is not supported in PlayMode::NoNextBox";
      return out;
    }
    if (nextPieceIdx < -1 || nextPieceIdx >= NUM_PIECES) {
      out.error = "Invalid nextPieceIdx for PlayMode::NoNextBox (expected -1 or 0..6)";
      return out;
    }
    PlacementList pl;
    UnifiedMoveResult nnbOut = chooseUnifiedDasMoveBoard20(
        gameStateToBoard20(state), state.level, state.lines, curPieceIdx, models, cfg, pl);
    if (nnbOut.error == nullptr && nnbOut.move.hasMove) {
      const int nextLines =
          cfg.stationaryAfterState ? state.lines : (state.lines + nnbOut.move.linesCleared);
      const int nextLevel =
          cfg.stationaryAfterState
              ? state.level
              : getLevelAfterLineClears20(state.level, state.lines, nnbOut.move.linesCleared);
      nnbOut.move.afterState =
          board20ToGameState(nnbOut.move.afterBoard, nextLevel, nextLines, bc, cfg.aggro);
    }
    return nnbOut;
  }

  if (nextPieceIdx < 0 || nextPieceIdx >= NUM_PIECES) {
    out.error = "Invalid nextPieceIdx for PlayMode::NextBox";
    return out;
  }

  const auto route = resolveUnifiedRoute(state.level, state.lines, models, cfg);
  out.routeKind = route.kind;
  out.blendAlpha = route.blendAlpha;
  out.effectiveMargin = route.effectiveMargin;
  out.effectivePly = route.effectivePly;
  out.dasBuckets = route.dasBuckets;

  TbNnPrecomputeOptions opts;
  opts.inputSpeed = cfg.inputSpeed;
  opts.dasCharge = (cfg.inputSpeed == InputSpeed::Hz30) ? -1 : cfg.dasCharge;
  opts.reactionTime = cfg.reactionTime;
  opts.gamma = route.nbActive->gamma;
  opts.discountMode = route.nbActive->discountMode;
  opts.outMargin = route.effectiveMargin;
  opts.spatialMarginStat = cfg.spatialMarginStat;
  opts.spatialK1Stat = cfg.spatialK1Stat;
  opts.spatialMarginFh = cfg.spatialMarginFh;
  opts.spatialK1 = cfg.spatialK1;
  opts.outCfg = cfg.outCfg;
  opts.outCfg.ply = route.effectivePly;
  opts.rngMode = cfg.rngMode;
  opts.aggro = cfg.aggro;
  opts.stationaryLevel = cfg.stationaryAfterState;

  if (route.kind == UnifiedRouteKind::Stationary0f) {
    out.move =
        chooseTbNnPrecomputeMove(state, curPieceIdx, nextPieceIdx,
                                 route.nbActive->hasV3Tb() ? route.nbActive->v3Tb : nullptr,
                                 route.nbActive->hasNn() ? route.nbActive->nn : nullptr, opts, bc);
    return out;
  }

  if (cfg.inputSpeed != InputSpeed::Hz10) {
    out.error = "30hz inputSpeed is only supported on Stationary0f routes";
    return out;
  }

  if (ws == nullptr) {
    out.error = "Missing RtDecisionWorkspace for RT move route";
    return out;
  }
  if (route.moveTables == nullptr) {
    out.error = "Missing DasRtMoveTables for requested level";
    return out;
  }

  if (route.kind == UnifiedRouteKind::FiniteHorizon) {
    out.move = chooseTbNnFhRtMove(state, curPieceIdx, nextPieceIdx, route.nbActive->fhTb,
                                  route.nbActive->effectiveFhNn(), route.nbActive->statEmptyVal,
                                  *route.moveTables, *ws, opts, bc, route.terminalFhTb,
                                  route.nbActive->spatialFh);
    return out;
  }

  if (route.kind == UnifiedRouteKind::TransBlend) {
    if (route.nbBlendTarget == nullptr || route.l19MoveTables == nullptr) {
      out.error = "Missing Level 19 DasRtMoveTables for transition blend route";
      return out;
    }
    const RtEvalRegime<RtTbType> regA{route.nbActive->hasRtTb() ? route.nbActive->rtTb : nullptr,
                                      route.nbActive->hasNn() ? route.nbActive->nn : nullptr,
                                      route.moveTables,
                                      route.nbActive->gamma,
                                      route.nbActive->discountMode,
                                      route.nbActive->hasSpatialStat() ? route.nbActive->spatialStat
                                                                       : nullptr};
    const RtEvalRegime<RtTbType> regB{
        route.nbBlendTarget->hasRtTb() ? route.nbBlendTarget->rtTb : nullptr,
        route.nbBlendTarget->hasNn() ? route.nbBlendTarget->nn : nullptr,
        route.l19MoveTables,
        route.nbBlendTarget->gamma,
        route.nbBlendTarget->discountMode,
        route.nbBlendTarget->hasSpatialStat() ? route.nbBlendTarget->spatialStat : nullptr};
    out.move =
        chooseTbNnRtBlendedMove(state, curPieceIdx, nextPieceIdx, regA, regB, route.blendAlpha,
                                *route.moveTables, *ws, opts, bc, cfg.transBlendMode);
    return out;
  }

  out.move = chooseTbNnRtMove(
      state, curPieceIdx, nextPieceIdx, route.nbActive->hasRtTb() ? route.nbActive->rtTb : nullptr,
      route.nbActive->hasNn() ? route.nbActive->nn : nullptr, *route.moveTables, *ws, opts, bc,
      route.nbActive->hasSpatialStat() ? route.nbActive->spatialStat : nullptr);
  return out;
}

} // namespace das

#endif // DAS_TABLEBASE_DAS_ENGINE_20ROW_HPP
