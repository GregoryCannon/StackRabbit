#ifndef DAS_TABLEBASE_DAS_ENGINE_20ROW_HPP
#define DAS_TABLEBASE_DAS_ENGINE_20ROW_HPP

// Unified single-entrypoint 20-row DAS Tablebase + NNUE move router.
//
// Owns all regime/policy routing in one place (L18 stationary vs. L18->L19 transition blending vs.
// L19+ stationary vs. finite-horizon SRTBS001 specialists, plus SRNNF001 vs. stationary out-of-TB
// margin selection and optional unbacked-RT ply capping). Callers (benchmark_20row, das_inspector,
// and future live_game_server integrations) bind their loaded model views (Indexed* or Mapped*)
// once and issue generic (GameState, curPiece, nextPiece, dasCharge) requests through
// chooseUnifiedDasMove() / resolveUnifiedRoute().

#include "tbnn_precompute_adapter.hpp"

#include <algorithm>
#include <cstdint>

namespace das {

inline constexpr int UNIFIED_L18_TRANSITION_LINES = 130;

enum class UnifiedRouteKind : uint8_t {
  Stationary0f = 0,
  StationaryRt = 1,
  TransBlendRt = 2,
  FiniteHorizonRt = 3,
};

inline const char *unifiedRouteKindName(UnifiedRouteKind kind) noexcept {
  switch (kind) {
  case UnifiedRouteKind::Stationary0f:
    return "stationary_0f";
  case UnifiedRouteKind::StationaryRt:
    return "stationary_rt";
  case UnifiedRouteKind::TransBlendRt:
    return "trans_blend_rt";
  case UnifiedRouteKind::FiniteHorizonRt:
    return "finite_horizon_rt";
  }
  return "unknown";
}

// Non-owning view of one speed regime's loaded tablebases and NNUEs.
template <typename V3TbType, typename RtTbType, typename FhTbType> struct UnifiedRegimeModels {
  const V3TbType *v3Tb = nullptr;
  const RtTbType *rtTb = nullptr;
  const FhTbType *fhTb = nullptr;
  const TinyDasNet *nn = nullptr;
  const TinyDasNet *nnFh = nullptr;
  double gamma = 0.995;
  DiscountMode discountMode = DiscountMode::PerPiece;
  double statEmptyVal = 0.0;

  bool hasV3Tb() const noexcept { return v3Tb != nullptr && v3Tb->isLoaded(); }
  bool hasRtTb() const noexcept { return rtTb != nullptr && rtTb->isLoaded(); }
  bool hasFhTb() const noexcept { return fhTb != nullptr && fhTb->isLoaded(); }
  bool hasNn() const noexcept { return nn != nullptr && nn->isLoaded(); }
  bool hasFhNn() const noexcept { return nnFh != nullptr && nnFh->isLoaded(); }
  const TinyDasNet *effectiveFhNn() const noexcept {
    return hasFhNn() ? nnFh : (hasNn() ? nn : nullptr);
  }
  bool hasStationaryRt() const noexcept {
    return hasRtTb() || (!hasV3Tb() && hasNn() && nn->outDim > NUM_PIECES);
  }
  bool useRtPath() const noexcept { return hasStationaryRt() || hasFhTb(); }
};

// Non-owning bundle of single- or dual-regime models and gravity-indexed RT move tables.
template <typename V3TbType, typename RtTbType, typename FhTbType> struct UnifiedEngineModels {
  using Regime = UnifiedRegimeModels<V3TbType, RtTbType, FhTbType>;

  bool dualRegime = false;
  Regime primary{}; // Single-regime model, or L18 regime when dualRegime == true
  Regime l19Plus{}; // L19+ regime when dualRegime == true
  const DasRtMoveTables *rtTablesByGrav[4] = {}; // Indexed by gravity in [1..3]

  const Regime &regimeForLevel(int level) const noexcept {
    return (dualRegime && level >= 19) ? l19Plus : primary;
  }

  const DasRtMoveTables *rtTablesForLevel(int level) const noexcept {
    const int g = getGravity20(level);
    return (g >= 1 && g <= 3) ? rtTablesByGrav[static_cast<size_t>(g)] : nullptr;
  }
};

// Per-request routing & search configuration passed into resolveUnifiedRoute /
// chooseUnifiedDasMove.
struct UnifiedEngineConfig {
  int dasCharge = DAS_CHARGE_MAX;
  int reactionTime = 18;
  double outMargin = 0.25;
  double outMarginFh = 0.04; // Applied when FiniteHorizonRt uses a horizon-normalized SRNNF001 net
  NnSearchConfig20 outCfg = NnSearchConfig20::ply2();
  RngMode rngMode = RngMode::Nes;
  AggressionLevel aggro = AGGRO;
  bool enableHorizonRouting = true;  // Enables FH slice activation and L18->L19 transition blending
  bool stationaryAfterState = false; // Holds returned afterState level/lines fixed when true
  int transBlendStart = 0; // 0 disables; 1..128 linearly blends L18->L19 on lines start+1..129
  TransBlendMode transBlendMode = TransBlendMode::Full;
  int fhMinLine = 0; // 0 uses fhTb->minLines(); >0 activates FH only for lines >= fhMinLine
  bool capUnbackedRtToPly2 = false; // Caps ply<=2 when an RT route lacks a loaded TB
};

// Resolved route for a given (level, lines) query. Pure and deterministic so callers like
// das_inspector (/state-info, /moves) and chooseUnifiedDasMove always agree 100%.
template <typename V3TbType, typename RtTbType, typename FhTbType> struct UnifiedRouteDecision {
  using Regime = UnifiedRegimeModels<V3TbType, RtTbType, FhTbType>;

  UnifiedRouteKind kind = UnifiedRouteKind::Stationary0f;
  const Regime *active = nullptr;
  const Regime *blendTarget = nullptr;
  const FhTbType *terminalFhTb = nullptr;
  const DasRtMoveTables *moveTables = nullptr;
  const DasRtMoveTables *l19MoveTables = nullptr;
  double blendAlpha = 0.0;
  double effectiveMargin = 0.0;
  int effectivePly = 2;
  int dasBuckets = 1;

  bool isFh() const noexcept { return kind == UnifiedRouteKind::FiniteHorizonRt; }
  bool isBlend() const noexcept { return kind == UnifiedRouteKind::TransBlendRt; }
  bool isRt() const noexcept { return kind != UnifiedRouteKind::Stationary0f; }

  const char *regimeLabel(int level) const noexcept {
    if (kind == UnifiedRouteKind::FiniteHorizonRt) {
      return (level >= 19) ? "L19 FH" : "L18 FH";
    }
    if (kind == UnifiedRouteKind::TransBlendRt) {
      return "L18->L19";
    }
    return (level >= 19) ? "L19+" : "L18";
  }
};

using IndexedUnifiedModels =
    UnifiedEngineModels<IndexedDasTablebase, IndexedDasRtTablebase, IndexedFhDasTablebase>;
using MappedUnifiedModels =
    UnifiedEngineModels<MappedDasTablebase, MappedDasRtTablebase, MappedFhDasTablebase>;
using IndexedUnifiedRoute =
    UnifiedRouteDecision<IndexedDasTablebase, IndexedDasRtTablebase, IndexedFhDasTablebase>;
using MappedUnifiedRoute =
    UnifiedRouteDecision<MappedDasTablebase, MappedDasRtTablebase, MappedFhDasTablebase>;

template <typename V3TbType, typename RtTbType, typename FhTbType>
inline UnifiedRouteDecision<V3TbType, RtTbType, FhTbType>
resolveUnifiedRoute(int level, int lines,
                    const UnifiedEngineModels<V3TbType, RtTbType, FhTbType> &models,
                    const UnifiedEngineConfig &cfg) noexcept {
  UnifiedRouteDecision<V3TbType, RtTbType, FhTbType> d{};
  const auto &active = models.regimeForLevel(level);
  d.active = &active;
  d.effectiveMargin = cfg.outMargin;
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
    d.kind = UnifiedRouteKind::FiniteHorizonRt;
    d.dasBuckets = active.fhTb->numDasBuckets();
    if (models.dualRegime && level <= 18 && models.l19Plus.hasFhTb()) {
      d.terminalFhTb = models.l19Plus.fhTb;
    }
    const TinyDasNet *effFhNn = active.effectiveFhNn();
    if (effFhNn != nullptr && effFhNn->isHorizonNormalized) {
      d.effectiveMargin = cfg.outMarginFh;
    }
    return d;
  }

  d.dasBuckets = resolveRtBucketCount(active.hasRtTb() ? active.rtTb : nullptr,
                                      active.hasNn() ? active.nn : nullptr);

  const bool blendActive = cfg.enableHorizonRouting
                           && models.dualRegime
                           && cfg.transBlendStart > 0
                           && cfg.transBlendStart <= UNIFIED_L18_TRANSITION_LINES - 2
                           && level <= 18
                           && lines > cfg.transBlendStart
                           && lines < UNIFIED_L18_TRANSITION_LINES
                           && models.primary.hasStationaryRt()
                           && models.l19Plus.hasStationaryRt();
  if (blendActive) {
    d.kind = UnifiedRouteKind::TransBlendRt;
    d.blendTarget = &models.l19Plus;
    d.l19MoveTables = models.rtTablesForLevel(19);
    d.blendAlpha = static_cast<double>(lines - cfg.transBlendStart)
                   / static_cast<double>(UNIFIED_L18_TRANSITION_LINES - cfg.transBlendStart);
    if (cfg.capUnbackedRtToPly2 && (!active.hasRtTb() || !models.l19Plus.hasRtTb())) {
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
  UnifiedRouteKind routeKind = UnifiedRouteKind::Stationary0f;
  double blendAlpha = 0.0;
  double effectiveMargin = 0.0;
  int effectivePly = 2;
  int dasBuckets = 1;
  const char *error = nullptr; // Non-null only on caller misconfiguration (missing ws/move tables)
};

// Single backend entrypoint: resolves the active regime/route from (state.level, state.lines) and
// executes the exact move search (0f stationary, V_RT stationary, L18->L19 transition blend, or
// finite-horizon SRTBS001). `ws` may be null only when the resolved route is Stationary0f.
template <typename V3TbType, typename RtTbType, typename FhTbType>
inline UnifiedMoveResult
chooseUnifiedDasMove(const GameState &state, int curPieceIdx, int nextPieceIdx,
                     const UnifiedEngineModels<V3TbType, RtTbType, FhTbType> &models,
                     const UnifiedEngineConfig &cfg, RtDecisionWorkspace *ws,
                     const BackendContexts &bc) {
  const auto route = resolveUnifiedRoute(state.level, state.lines, models, cfg);
  UnifiedMoveResult out{};
  out.routeKind = route.kind;
  out.blendAlpha = route.blendAlpha;
  out.effectiveMargin = route.effectiveMargin;
  out.effectivePly = route.effectivePly;
  out.dasBuckets = route.dasBuckets;

  TbNnPrecomputeOptions opts;
  opts.dasCharge = cfg.dasCharge;
  opts.reactionTime = cfg.reactionTime;
  opts.gamma = route.active->gamma;
  opts.discountMode = route.active->discountMode;
  opts.outMargin = route.effectiveMargin;
  opts.outCfg = cfg.outCfg;
  opts.outCfg.ply = route.effectivePly;
  opts.rngMode = cfg.rngMode;
  opts.aggro = cfg.aggro;
  opts.stationaryLevel = cfg.stationaryAfterState;

  if (route.kind == UnifiedRouteKind::Stationary0f) {
    out.move = chooseTbNnPrecomputeMove(
        state, curPieceIdx, nextPieceIdx, route.active->hasV3Tb() ? route.active->v3Tb : nullptr,
        route.active->hasNn() ? route.active->nn : nullptr, opts, bc);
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

  if (route.kind == UnifiedRouteKind::FiniteHorizonRt) {
    out.move = chooseTbNnFhRtMove(state, curPieceIdx, nextPieceIdx, route.active->fhTb,
                                  route.active->effectiveFhNn(), route.active->statEmptyVal,
                                  *route.moveTables, *ws, opts, bc, route.terminalFhTb);
    return out;
  }

  if (route.kind == UnifiedRouteKind::TransBlendRt) {
    if (route.blendTarget == nullptr || route.l19MoveTables == nullptr) {
      out.error = "Missing Level 19 DasRtMoveTables for transition blend route";
      return out;
    }
    const RtEvalRegime<RtTbType> regA{route.active->hasRtTb() ? route.active->rtTb : nullptr,
                                      route.active->hasNn() ? route.active->nn : nullptr,
                                      route.moveTables, route.active->gamma,
                                      route.active->discountMode};
    const RtEvalRegime<RtTbType> regB{
        route.blendTarget->hasRtTb() ? route.blendTarget->rtTb : nullptr,
        route.blendTarget->hasNn() ? route.blendTarget->nn : nullptr, route.l19MoveTables,
        route.blendTarget->gamma, route.blendTarget->discountMode};
    out.move =
        chooseTbNnRtBlendedMove(state, curPieceIdx, nextPieceIdx, regA, regB, route.blendAlpha,
                                *route.moveTables, *ws, opts, bc, cfg.transBlendMode);
    return out;
  }

  out.move = chooseTbNnRtMove(
      state, curPieceIdx, nextPieceIdx, route.active->hasRtTb() ? route.active->rtTb : nullptr,
      route.active->hasNn() ? route.active->nn : nullptr, *route.moveTables, *ws, opts, bc);
  return out;
}

} // namespace das

#endif // DAS_TABLEBASE_DAS_ENGINE_20ROW_HPP
