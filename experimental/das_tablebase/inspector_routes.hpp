#ifndef DAS_TABLEBASE_INSPECTOR_ROUTES_HPP
#define DAS_TABLEBASE_INSPECTOR_ROUTES_HPP

// HTTP route handlers for the 20x10 DAS Tablebase + NNUE browser inspector.
// Supports Next-Box (single-regime SRTBV003/SRTBV004/SRTBS001 and dual-regime L18 + L19+ with
// optional transition blending and SRTBS001/SRNNF001 overlays) and No-Next-Box (SRTBN002 +
// SRNNN002 with optional 2-ply allOut and 3-ply beam search), either standalone or simultaneously
// with live per-request playMode=nb|nnb switching, routing through das_engine_20row.hpp.

#include "cli_utils_20row.hpp"
#include "das_engine_20row.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace das {

struct HttpRouteResult {
  int status = 200;
  std::string contentType = "application/json; charset=utf-8";
  std::string body;
};

struct InspectorRegimeView {
  const MappedDasTablebase *tb = nullptr;
  const MappedDasRtTablebase *rtTb = nullptr;
  const MappedFhDasTablebase *fhTb = nullptr;
  const TinyDasNet *nn = nullptr;
  const TinyDasNet *nnFh = nullptr;
  double fallbackGamma = 0.995;
  DiscountMode fallbackDiscountMode = DiscountMode::PerPiece;
  bool isL19Regime = false;

  bool hasV3Tb() const noexcept { return tb != nullptr && tb->isLoaded(); }
  bool hasRtTb() const noexcept { return rtTb != nullptr && rtTb->isLoaded(); }
  bool hasFhTb() const noexcept { return fhTb != nullptr && fhTb->isLoaded(); }
  bool hasTb() const noexcept { return hasV3Tb() || hasRtTb() || hasFhTb(); }
  bool hasStatTb() const noexcept { return hasV3Tb() || hasRtTb(); }
  bool hasNn() const noexcept { return nn != nullptr && nn->isLoaded(); }
  bool hasFhNn() const noexcept { return nnFh != nullptr && nnFh->isLoaded(); }
  const TinyDasNet *effectiveFhNn() const noexcept {
    return hasFhNn() ? nnFh : (hasNn() ? nn : nullptr);
  }
  bool useRtPath() const noexcept {
    return hasRtTb() || hasFhTb() || (!hasV3Tb() && hasNn() && nn->outDim > NUM_PIECES);
  }
  int numDasBuckets() const noexcept {
    if (hasRtTb())
      return rtTb->numDasBuckets();
    if (hasFhTb())
      return fhTb->numDasBuckets();
    if (hasFhNn() && nnFh->numDasBuckets() >= 2)
      return nnFh->numDasBuckets();
    if (hasNn() && nn->numDasBuckets() >= 2)
      return nn->numDasBuckets();
    return 1;
  }
  uint64_t boardCount() const noexcept {
    if (hasRtTb())
      return rtTb->size();
    if (hasV3Tb())
      return tb->size();
    if (hasFhTb())
      return fhTb->size();
    return 0;
  }
  double emptyBoardValue() const noexcept {
    if (hasRtTb())
      return rtTb->emptyBoardValue();
    if (hasV3Tb())
      return tb->emptyBoardValue();
    return MISSING_BOARD_VALUE;
  }
  double bellmanResidual() const noexcept {
    if (hasRtTb())
      return rtTb->header().bellmanResidual;
    if (hasV3Tb())
      return tb->bellmanResidual();
    return 0.0;
  }
  double gamma() const noexcept {
    if (hasRtTb())
      return rtTb->gamma();
    if (hasV3Tb())
      return tb->gamma();
    return fallbackGamma;
  }
  DiscountMode discountMode() const noexcept {
    if (hasRtTb())
      return rtTb->discountMode();
    if (hasV3Tb())
      return tb->discountMode();
    return fallbackDiscountMode;
  }
  RngMode rngMode() const noexcept {
    if (hasRtTb())
      return rtTb->rngMode();
    if (hasFhTb())
      return fhTb->rngMode();
    if (hasV3Tb())
      return tb->rngMode();
    if (hasFhNn())
      return nnFh->rngMode;
    if (hasNn())
      return nn->rngMode;
    return RngMode::Nes;
  }
  int tbLevel() const noexcept {
    if (hasRtTb())
      return rtTb->level();
    if (hasV3Tb())
      return tb->level();
    if (hasFhTb())
      return fhTb->levelBand();
    return isL19Regime ? 19 : 18;
  }
};

struct InspectorContext {
  // Primary regime (single-regime mode, or Level 18 regime in dual-regime mode).
  MappedDasTablebase tb;
  MappedDasRtTablebase rtTb;
  MappedFhDasTablebase fhTb;
  TinyDasNet nn;
  TinyDasNet nnFh;
  std::string configuredTbPath;
  std::string configuredNnPath;
  std::string configuredFhTbPath;
  std::string configuredFhNnPath;

  // Secondary Level 19+ regime (used when dualRegime == true for level >= 19, and blended with L18
  // on lines transBlendStart+1..129 when transBlendStart > 0).
  bool dualRegime = false;
  int transBlendStart = 0; // 0 = disabled; 1..128 = linearly blend L18->L19 on lines start+1..129
  TransBlendMode transBlendMode = TransBlendMode::Full;
  int fhMinLine = 0; // 0 = use fhTb->minLines(); >0 = activate FH only for lines >= fhMinLine
  double defaultMarginFh = 0.04; // Out-of-TB margin for horizon-normalized SRNNF001 nets
  MappedDasTablebase tbL19;
  MappedDasRtTablebase rtTbL19;
  MappedFhDasTablebase fhTbL19;
  TinyDasNet nnL19;
  TinyDasNet nnFhL19;
  std::string configuredTbL19Path;
  std::string configuredNnL19Path;
  std::string configuredFhTbL19Path;
  std::string configuredFhNnL19Path;

  // No-Next-Box (NNB) regime (uses MappedNnbTablebase mmap with ~0 RAM).
  MappedNnbTablebase nnbTb;
  TinyDasNet nnbNn;
  std::string configuredNnbTbPath;
  std::string configuredNnbNnPath;
  PlayMode defaultPlayMode = PlayMode::NextBox;
  int nnbLevel = 19;
  double defaultNnbMargin = 0.15;
  double defaultNnbGamma = 0.975;
  DiscountMode defaultNnbDiscountMode = DiscountMode::PerLine;
  int nnbAllOutPly2TopK = 0;
  int nnbAllOutPly3BeamK1 = 0;
  int nnbAllOutPly3BeamK2 = 0;

  BackendContexts bc = BackendContexts::make10Hz();
  InputSpeed inputSpeed = InputSpeed::Hz10;
  std::array<std::unique_ptr<DasRtMoveTables>, 4> rtTablesByGrav{};
  mutable std::unique_ptr<RtDecisionWorkspace> rtWs;
  MoveSearchConfig rtMoveCfg{};

  int level = 19;
  AggressionLevel aggro = AGGRO;
  double defaultMargin = 0.25;
  int defaultOutPly = 2;
  double defaultGamma = 0.995;
  DiscountMode defaultDiscountMode = DiscountMode::PerPiece;

  bool isNbConfigured() const noexcept {
    return !configuredTbPath.empty()
           || !configuredNnPath.empty()
           || !configuredFhTbPath.empty()
           || !configuredFhNnPath.empty()
           || !configuredTbL19Path.empty()
           || !configuredNnL19Path.empty()
           || !configuredFhTbL19Path.empty()
           || !configuredFhNnL19Path.empty();
  }
  bool isNnbConfigured() const noexcept {
    return !configuredNnbTbPath.empty() || !configuredNnbNnPath.empty();
  }
  bool isTbLoaded() const noexcept { return tb.isLoaded() || rtTb.isLoaded() || fhTb.isLoaded(); }
  bool isNnLoaded() const noexcept { return nn.isLoaded() || nnFh.isLoaded(); }
  bool isNbLoaded() const noexcept {
    return isTbLoaded()
           || isNnLoaded()
           || (dualRegime && (l19Regime().hasTb() || l19Regime().hasNn() || l19Regime().hasFhNn()));
  }
  bool isNnbTbLoaded() const noexcept { return nnbTb.isLoaded(); }
  bool isNnbNnLoaded() const noexcept { return nnbNn.isLoaded(); }
  bool isNnbLoaded() const noexcept { return nnbTb.isLoaded() || nnbNn.isLoaded(); }
  bool anyFhLoaded() const noexcept {
    return fhTb.isLoaded() || (dualRegime && fhTbL19.isLoaded());
  }
  int activeNnbLevel() const noexcept {
    if (nnbTb.isLoaded())
      return nnbTb.level();
    if (nnbNn.isLoaded() && nnbNn.trainedLevel != 0U)
      return static_cast<int>(nnbNn.trainedLevel);
    return nnbLevel;
  }
  double activeNnbGamma() const noexcept {
    return nnbTb.isLoaded() ? nnbTb.gamma() : defaultNnbGamma;
  }
  DiscountMode activeNnbDiscountMode() const noexcept {
    return nnbTb.isLoaded() ? nnbTb.discountMode() : defaultNnbDiscountMode;
  }
  RngMode activeNnbRngMode() const noexcept {
    if (nnbTb.isLoaded())
      return nnbTb.rngMode();
    if (nnbNn.isLoaded())
      return nnbNn.rngMode;
    return RngMode::Nes;
  }

  InspectorRegimeView primaryRegime() const noexcept {
    return {&tb, &rtTb, &fhTb, &nn, &nnFh, defaultGamma, defaultDiscountMode, false};
  }
  InspectorRegimeView l19Regime() const noexcept {
    return {&tbL19, &rtTbL19, &fhTbL19, &nnL19, &nnFhL19, defaultGamma, defaultDiscountMode, true};
  }
  InspectorRegimeView regimeForLevel(int reqLevel) const noexcept {
    if (dualRegime && reqLevel >= 19) {
      return l19Regime();
    }
    return primaryRegime();
  }
  using UnifiedModels = MappedUnifiedModels;
  using UnifiedRoute = MappedUnifiedRoute;

  UnifiedModels unifiedModels() const noexcept {
    auto toNbReg = [](const InspectorRegimeView &r) {
      UnifiedModels::NbRegime out{};
      out.v3Tb = r.tb;
      out.rtTb = r.rtTb;
      out.fhTb = r.fhTb;
      out.nn = r.nn;
      out.nnFh = r.nnFh;
      out.gamma = r.gamma();
      out.discountMode = r.discountMode();
      out.statEmptyVal = r.emptyBoardValue();
      return out;
    };
    UnifiedModels m{};
    m.nb.dualRegime = dualRegime;
    m.nb.primary = toNbReg(primaryRegime());
    if (dualRegime) {
      m.nb.l19Plus = toNbReg(l19Regime());
    }
    m.nnb.dualRegime = false;
    m.nnb.primary.nnbTb = nnbTb.isLoaded() ? &nnbTb : nullptr;
    m.nnb.primary.nn = nnbNn.isLoaded() ? &nnbNn : nullptr;
    m.nnb.primary.gamma = activeNnbGamma();
    m.nnb.primary.discountMode = activeNnbDiscountMode();
    m.nnb.primary.statEmptyVal = nnbTb.isLoaded() ? nnbTb.emptyBoardValue() : 0.0;
    for (int g = 1; g <= 3; ++g) {
      m.rtTablesByGrav[static_cast<size_t>(g)] = rtTablesByGrav[static_cast<size_t>(g)].get();
    }
    return m;
  }

  UnifiedEngineConfig makeUnifiedConfig(int dasCharge, int rt, double margin, double marginFh,
                                        int ply, RngMode rngMode, bool stationaryAfter,
                                        bool capUnbacked = true) const noexcept {
    UnifiedEngineConfig cfg{};
    cfg.playMode = PlayMode::NextBox;
    cfg.inputSpeed = inputSpeed;
    cfg.dasCharge = (inputSpeed == InputSpeed::Hz30) ? -1 : dasCharge;
    cfg.reactionTime = rt;
    cfg.outMargin = margin;
    cfg.outMarginFh = marginFh;
    cfg.outCfg = NnSearchConfig20{ply, NN_DEFAULT_3PLY_TOPK, OutPly3Trigger::AllOut};
    cfg.rngMode = rngMode;
    cfg.aggro = aggro;
    cfg.enableHorizonRouting = true;
    cfg.stationaryAfterState = stationaryAfter;
    cfg.transBlendStart = transBlendStart;
    cfg.transBlendMode = transBlendMode;
    cfg.fhMinLine = fhMinLine;
    cfg.capUnbackedRtToPly2 = capUnbacked;
    return cfg;
  }

  UnifiedEngineConfig makeUnifiedNnbConfig(double margin, RngMode rngMode, int ply2TopK, int ply3K1,
                                           int ply3K2) const noexcept {
    UnifiedEngineConfig cfg{};
    cfg.playMode = PlayMode::NoNextBox;
    cfg.dasCharge = DAS_CHARGE_MAX;
    cfg.reactionTime = 0;
    cfg.outMargin = margin;
    cfg.rngMode = rngMode;
    cfg.aggro = aggro;
    cfg.enableHorizonRouting = false;
    cfg.stationaryAfterState = true;
    cfg.nnbAllOutPly2TopK = ply2TopK;
    cfg.nnbAllOutPly3BeamK1 = ply3K1;
    cfg.nnbAllOutPly3BeamK2 = ply3K2;
    return cfg;
  }

  int effectiveFhMinLine(const InspectorRegimeView &reg) const noexcept {
    if (!reg.hasFhTb())
      return 0;
    return (fhMinLine > 0) ? std::max(fhMinLine, reg.fhTb->minLines()) : reg.fhTb->minLines();
  }

  bool anyRtLoaded() const noexcept {
    return primaryRegime().useRtPath() || (dualRegime && l19Regime().useRtPath());
  }
  bool anyRtTbLoaded() const noexcept {
    return primaryRegime().hasRtTb()
           || primaryRegime().hasFhTb()
           || (dualRegime && (l19Regime().hasRtTb() || l19Regime().hasFhTb()));
  }
  int activeLevel() const noexcept {
    if (dualRegime)
      return 18;
    const InspectorRegimeView r = primaryRegime();
    return r.hasTb() ? r.tbLevel() : level;
  }
  double activeGamma() const noexcept { return primaryRegime().gamma(); }
  DiscountMode activeDiscountMode() const noexcept { return primaryRegime().discountMode(); }
  RngMode activeRngMode() const noexcept { return primaryRegime().rngMode(); }
  int configuredRtFrames() const noexcept { return anyRtLoaded() ? rtMoveCfg.reactionTime : 0; }
  double effectiveDefaultMargin() const noexcept {
    return anyRtLoaded() ? std::min(defaultMargin, 0.15) : defaultMargin;
  }
  // Only default to selective 3-ply when an SRTBV004 or SRTBS001 tablebase is loaded; pure NN-only
  // RT runs without TB grounding and stays at 2-ply by default to avoid un-prescreened 3-ply
  // stalls.
  int effectiveDefaultPly() const noexcept { return anyRtTbLoaded() ? 3 : defaultOutPly; }

  RtDecisionWorkspace &workspace() const {
    if (!rtWs) {
      rtWs = std::make_unique<RtDecisionWorkspace>();
    }
    return *rtWs;
  }

  // Transactional reload: stages all TBs, NNUEs, and RT move tables before committing so any error
  // preserves the currently live state cleanly.
  bool reloadConfigured(std::string *errOut = nullptr) {
    struct StagedRegime {
      MappedDasTablebase v3;
      MappedDasRtTablebase v4;
      MappedFhDasTablebase fh;
      TinyDasNet net;
      TinyDasNet netFh;
    };

    auto moveConfigsMatch = [](const MoveSearchConfig &a, const MoveSearchConfig &b) noexcept {
      return a.reactionTime == b.reactionTime
             && a.enableQuicktaps == b.enableQuicktaps
             && a.quicktapDelayFrames == b.quicktapDelayFrames
             && a.enableSlowTaps == b.enableSlowTaps
             && a.enablePoleVaults == b.enablePoleVaults
             && a.enableTucks == b.enableTucks
             && a.dpadGapFrames == b.dpadGapFrames
             && a.rotGapFrames == b.rotGapFrames;
    };

    auto stageOne = [&](const std::string &tbPath, const std::string &nnPath,
                        const std::string &fhTbPath, const std::string &fhNnPath, const char *label,
                        StagedRegime &out) -> bool {
      if (!tbPath.empty()) {
        const std::string magic = peekFileMagic(tbPath);
        if (magic.empty()) {
          if (errOut)
            *errOut = std::string(label) + ": failed to open or read header of " + tbPath;
          return false;
        }
        if (magic == "SRTBV004") {
          if (!out.v4.open(tbPath, errOut)) {
            return false;
          }
          out.v4.adviseRandom();
        } else if (magic == "SRTBV003") {
          if (!out.v3.open(tbPath, errOut)) {
            return false;
          }
          out.v3.adviseRandom();
        } else if (magic == "SRTBS001") {
          if (!fhTbPath.empty()) {
            if (errOut)
              *errOut = std::string(label) + ": cannot pass SRTBS001 to both --tb and --tb-fh";
            return false;
          }
          if (!out.fh.open(tbPath, errOut)) {
            return false;
          }
          out.fh.adviseRandom();
        } else {
          if (errOut) {
            *errOut = std::string(label)
                      + ": unsupported tablebase format '"
                      + magic
                      + "' (expected SRTBV003, SRTBV004, or SRTBS001)";
          }
          return false;
        }
      }
      if (!fhTbPath.empty()) {
        const std::string magic = peekFileMagic(fhTbPath);
        if (magic.empty()) {
          if (errOut)
            *errOut = std::string(label) + ": failed to open or read header of " + fhTbPath;
          return false;
        }
        if (magic != "SRTBS001") {
          if (errOut) {
            *errOut = std::string(label) + ": --tb-fh expects SRTBS001 (got '" + magic + "')";
          }
          return false;
        }
        if (!out.fh.open(fhTbPath, errOut)) {
          return false;
        }
        out.fh.adviseRandom();
      }
      if (out.v3.isLoaded() && out.fh.isLoaded()) {
        if (errOut)
          *errOut = std::string(label)
                    + ": cannot combine non-RT SRTBV003 with RT SRTBS001 finite-horizon tablebase";
        return false;
      }
      if (!nnPath.empty()) {
        if (!out.net.loadForMode(nnPath, PlayMode::NextBox, errOut)) {
          return false;
        }
        if (out.net.isFiniteHorizon()) {
          // Allow finite-horizon nets (SRNNF001 / SRNNF002) via --nn only for standalone FH-only
          // regimes (no stationary TB and no explicit --nn-fh); otherwise require --nn-fh so
          // stationary and FH nets stay separated.
          if (!out.fh.isLoaded() || out.v4.isLoaded() || out.v3.isLoaded() || !fhNnPath.empty()) {
            if (errOut)
              *errOut = std::string(label)
                        + ": "
                        + out.net.formatMagicTag()
                        + " finite-horizon NNUE must be passed via --nn-fh (or paired "
                          "with standalone SRTBS001)";
            return false;
          }
          out.netFh = std::move(out.net);
          out.net = TinyDasNet{};
        }
      }
      if (!fhNnPath.empty()) {
        if (!out.fh.isLoaded()) {
          if (errOut)
            *errOut = std::string(label) + ": --nn-fh requires a loaded SRTBS001 tablebase";
          return false;
        }
        if (!out.netFh.loadForMode(fhNnPath, PlayMode::NextBox, errOut)) {
          return false;
        }
      }
      if (out.v4.isLoaded() && out.net.isLoaded()) {
        if (out.net.inputSpeed != InputSpeed::Hz10) {
          if (errOut)
            *errOut = std::string(label) + ": 30hz NNUE is not supported with SRTBV004";
          return false;
        }
        if (out.v4.rngMode() != out.net.rngMode) {
          if (errOut)
            *errOut = std::string(label) + ": TB rngMode does not match NNUE rngMode";
          return false;
        }
        if (!nnSupportsDasBuckets(out.net, out.v4.numDasBuckets())) {
          if (errOut)
            *errOut = std::string(label) + ": NNUE outDim is incompatible with SRTBV004 K";
          return false;
        }
        if (!nnLevelMatches(out.net, out.v4.level())) {
          if (errOut)
            *errOut = std::string(label) + ": NNUE trainedLevel/featureVersion does not match TB";
          return false;
        }
      }
      if (out.v3.isLoaded() && out.net.isLoaded()) {
        if (out.v3.inputSpeed() != out.net.inputSpeed) {
          if (errOut)
            *errOut = std::string(label) + ": TB inputSpeed does not match NNUE inputSpeed";
          return false;
        }
        if (out.v3.rngMode() != out.net.rngMode) {
          if (errOut)
            *errOut = std::string(label) + ": TB rngMode does not match NNUE rngMode";
          return false;
        }
        if (out.net.outDim != NUM_PIECES) {
          if (errOut)
            *errOut = std::string(label) + ": SRTBV003 requires 7-output NNUE";
          return false;
        }
        if (!nnLevelMatches(out.net, out.v3.level())) {
          if (errOut)
            *errOut = std::string(label) + ": NNUE trainedLevel/featureVersion does not match TB";
          return false;
        }
      }
      if (!out.v3.isLoaded()
          && out.net.isLoaded()
          && out.net.inputSpeed != InputSpeed::Hz10
          && out.net.outDim > NUM_PIECES) {
        if (errOut)
          *errOut = std::string(label) + ": 30hz NNUE only supports stationary 0f (7 outputs)";
        return false;
      }
      if (out.fh.isLoaded()) {
        if ((out.net.isLoaded() && out.net.inputSpeed != InputSpeed::Hz10)
            || (out.netFh.isLoaded() && out.netFh.inputSpeed != InputSpeed::Hz10)) {
          if (errOut)
            *errOut = std::string(label) + ": 30hz NNUE is not supported with SRTBS001";
          return false;
        }
        if (out.v4.isLoaded()) {
          if (out.v4.rngMode() != out.fh.rngMode()) {
            if (errOut)
              *errOut = std::string(label) + ": SRTBV004 and SRTBS001 rngMode do not match";
            return false;
          }
          if (out.v4.numDasBuckets() != out.fh.numDasBuckets()) {
            if (errOut)
              *errOut = std::string(label) + ": SRTBV004 and SRTBS001 DAS bucket count K mismatch";
            return false;
          }
          if (out.v4.level() != out.fh.levelBand()) {
            if (errOut)
              *errOut = std::string(label) + ": SRTBV004 level does not match SRTBS001 levelBand";
            return false;
          }
          if (!moveConfigsMatch(moveConfigFromHeaderV4(out.v4.header()),
                                moveConfigFromHeaderFh(out.fh.header()))) {
            if (errOut)
              *errOut =
                  std::string(label) + ": SRTBV004 and SRTBS001 move-search configs do not match";
            return false;
          }
        }
        if (out.netFh.isLoaded()) {
          if (out.fh.rngMode() != out.netFh.rngMode) {
            if (errOut)
              *errOut = std::string(label) + ": SRTBS001 rngMode does not match FH NNUE rngMode";
            return false;
          }
          if (!nnSupportsDasBuckets(out.netFh, out.fh.numDasBuckets())) {
            if (errOut)
              *errOut = std::string(label) + ": FH NNUE outDim is incompatible with SRTBS001 K";
            return false;
          }
          if (!nnLevelMatches(out.netFh, out.fh.levelBand())) {
            if (errOut)
              *errOut = std::string(label)
                        + ": FH NNUE trainedLevel/featureVersion does not match SRTBS001 levelBand";
            return false;
          }
          if (!out.netFh.isFiniteHorizon()
              && (!out.v4.isLoaded() || !(out.v4.emptyBoardValue() > 0.0))) {
            if (errOut)
              *errOut =
                  std::string(label)
                  + ": stationary SRNNV001 --nn-fh requires stationary SRTBV004 emptyBoardValue";
            return false;
          }
        }
        if (out.net.isLoaded()) {
          if (out.fh.rngMode() != out.net.rngMode) {
            if (errOut)
              *errOut = std::string(label) + ": SRTBS001 rngMode does not match NNUE rngMode";
            return false;
          }
          if (!nnSupportsDasBuckets(out.net, out.fh.numDasBuckets())) {
            if (errOut)
              *errOut = std::string(label) + ": NNUE outDim is incompatible with SRTBS001 K";
            return false;
          }
          if (!nnLevelMatches(out.net, out.fh.levelBand())) {
            if (errOut)
              *errOut = std::string(label)
                        + ": NNUE trainedLevel/featureVersion does not match SRTBS001 levelBand";
            return false;
          }
          if (!out.netFh.isLoaded() && (!out.v4.isLoaded() || !(out.v4.emptyBoardValue() > 0.0))) {
            if (errOut)
              *errOut = std::string(label)
                        + ": stationary SRNNV001 fallback on SRTBS001 requires stationary SRTBV004";
            return false;
          }
        }
      }
      return true;
    };

    if (transBlendStart < 0 || transBlendStart > UNIFIED_L18_TRANSITION_LINES - 2) {
      if (errOut)
        *errOut = "Invalid transBlendStart (expected 0..128; 0 disables)";
      return false;
    }
    if (!isValidTransBlendMode(transBlendMode)) {
      if (errOut)
        *errOut = "Invalid transBlendMode (expected full|fast2)";
      return false;
    }
    if (fhMinLine < 0 || fhMinLine > FH_MAX_SUPPORTED_LINES) {
      if (errOut)
        *errOut = "Invalid fhMinLine (expected 0.." + std::to_string(FH_MAX_SUPPORTED_LINES) + ")";
      return false;
    }
    if (std::isnan(defaultMarginFh) || defaultMarginFh < 0.0) {
      if (errOut)
        *errOut = "Invalid defaultMarginFh (expected non-negative float or inf)";
      return false;
    }
    if (transBlendStart > 0 && !dualRegime) {
      if (errOut)
        *errOut = "transBlendStart > 0 requires dual-regime L18 + L19 models";
      return false;
    }
    if (nnbAllOutPly2TopK < 0) {
      if (errOut)
        *errOut = "Invalid nnbAllOutPly2TopK (expected >= 0)";
      return false;
    }
    if ((nnbAllOutPly3BeamK1 != 0 || nnbAllOutPly3BeamK2 != 0)
        && (nnbAllOutPly3BeamK1 < 1
            || nnbAllOutPly3BeamK1 > MAX_PLY3_BEAM_K1
            || nnbAllOutPly3BeamK2 < 1
            || nnbAllOutPly3BeamK2 > MAX_PLY3_BEAM_K2)) {
      if (errOut)
        *errOut = "Invalid nnbAllOutPly3BeamK1/K2";
      return false;
    }
    if (nnbAllOutPly3BeamK1 > 0 && nnbAllOutPly2TopK < nnbAllOutPly3BeamK1) {
      if (errOut)
        *errOut = "nnbAllOutPly3BeamK1 requires nnbAllOutPly2TopK >= nnbAllOutPly3BeamK1";
      return false;
    }

    struct StagedNnbRegime {
      MappedNnbTablebase tb;
      TinyDasNet net;
    };
    StagedNnbRegime stagedNnb;
    if (!configuredNnbTbPath.empty()) {
      const std::string magic = peekFileMagic(configuredNnbTbPath);
      if (magic.empty()) {
        if (errOut)
          *errOut = "NNB: failed to open or read header of " + configuredNnbTbPath;
        return false;
      }
      if (magic != std::string(NNB_TB_MAGIC, 8)) {
        if (errOut)
          *errOut = "NNB: unsupported tablebase format '" + magic + "' (expected SRTBN002)";
        return false;
      }
      if (!stagedNnb.tb.open(configuredNnbTbPath, errOut)) {
        return false;
      }
      stagedNnb.tb.adviseRandom();
    }
    if (!configuredNnbNnPath.empty()) {
      if (!stagedNnb.net.loadForMode(configuredNnbNnPath, PlayMode::NoNextBox, errOut)) {
        return false;
      }
      if (stagedNnb.net.isFiniteHorizon()) {
        if (errOut)
          *errOut = "NNB: finite-horizon "
                    + std::string(stagedNnb.net.formatMagicTag())
                    + " is not supported on stationary NNB slot";
        return false;
      }
      if (stagedNnb.net.inputSpeed != InputSpeed::Hz10) {
        if (errOut)
          *errOut = "NNB: 30hz NNUE is not supported in No-Next-Box mode";
        return false;
      }
    }
    if (stagedNnb.tb.isLoaded() && stagedNnb.net.isLoaded()) {
      if (stagedNnb.tb.rngMode() != stagedNnb.net.rngMode) {
        if (errOut)
          *errOut = "NNB: TB rngMode does not match NNUE rngMode";
        return false;
      }
      if (!nnLevelMatches(stagedNnb.net, stagedNnb.tb.level())) {
        if (errOut)
          *errOut = "NNB: NNUE trainedLevel/featureVersion does not match SRTBN002 TB level";
        return false;
      }
    } else if (stagedNnb.net.isLoaded() && !nnLevelMatches(stagedNnb.net, nnbLevel)) {
      if (errOut)
        *errOut = "NNB: NNUE trainedLevel/featureVersion does not match configured NNB level";
      return false;
    }

    StagedRegime primary;
    if (!stageOne(configuredTbPath, configuredNnPath, configuredFhTbPath, configuredFhNnPath,
                  dualRegime ? "L18" : "Primary", primary)) {
      return false;
    }
    StagedRegime secondary;
    if (dualRegime) {
      if (!stageOne(configuredTbL19Path, configuredNnL19Path, configuredFhTbL19Path,
                    configuredFhNnL19Path, "L19", secondary)) {
        return false;
      }
      if (primary.v4.isLoaded() && primary.v4.level() != 18) {
        if (errOut)
          *errOut = "Dual-regime --tb-l18 must be a Level 18 tablebase";
        return false;
      }
      if (primary.v3.isLoaded() && primary.v3.level() != 18) {
        if (errOut)
          *errOut = "Dual-regime --tb-l18 must be a Level 18 tablebase";
        return false;
      }
      if (primary.fh.isLoaded() && primary.fh.levelBand() != 18) {
        if (errOut)
          *errOut = "Dual-regime --tb-fh-l18 must be a Level 18 SRTBS001 tablebase";
        return false;
      }
      if (secondary.v4.isLoaded() && secondary.v4.level() != 19) {
        if (errOut)
          *errOut = "Dual-regime --tb-l19 must be a Level 19 tablebase";
        return false;
      }
      if (secondary.v3.isLoaded() && secondary.v3.level() != 19) {
        if (errOut)
          *errOut = "Dual-regime --tb-l19 must be a Level 19 tablebase";
        return false;
      }
      if (secondary.fh.isLoaded() && secondary.fh.levelBand() != 19) {
        if (errOut)
          *errOut = "Dual-regime --tb-fh-l19 must be a Level 19 SRTBS001 tablebase";
        return false;
      }
      auto stagedUsesRt = [](const StagedRegime &sr) noexcept -> bool {
        if (sr.v4.isLoaded() || sr.fh.isLoaded())
          return true;
        if (sr.v3.isLoaded())
          return false;
        return sr.net.isLoaded() && sr.net.outDim > NUM_PIECES;
      };
      auto stagedHasRng = [](const StagedRegime &sr) noexcept -> bool {
        return sr.v4.isLoaded()
               || sr.fh.isLoaded()
               || sr.v3.isLoaded()
               || sr.net.isLoaded()
               || sr.netFh.isLoaded();
      };
      auto stagedRngMode = [](const StagedRegime &sr) noexcept -> RngMode {
        if (sr.v4.isLoaded())
          return sr.v4.rngMode();
        if (sr.fh.isLoaded())
          return sr.fh.rngMode();
        if (sr.v3.isLoaded())
          return sr.v3.rngMode();
        if (sr.netFh.isLoaded())
          return sr.netFh.rngMode;
        return sr.net.rngMode;
      };
      if (stagedUsesRt(primary) != stagedUsesRt(secondary)) {
        if (errOut)
          *errOut = "Dual-regime cannot mix RT (SRTBV004/SRTBS001/multi-bucket NN) with non-RT "
                    "(SRTBV003)";
        return false;
      }
      if (stagedHasRng(primary)
          && stagedHasRng(secondary)
          && stagedRngMode(primary) != stagedRngMode(secondary)) {
        if (errOut)
          *errOut = "Dual-regime L18 and L19 rngMode do not match";
        return false;
      }
      auto stagedMoveCfgOpt = [](const StagedRegime &sr,
                                 MoveSearchConfig &outCfg) noexcept -> bool {
        if (sr.v4.isLoaded()) {
          outCfg = moveConfigFromHeaderV4(sr.v4.header());
          return true;
        }
        if (sr.fh.isLoaded()) {
          outCfg = moveConfigFromHeaderFh(sr.fh.header());
          return true;
        }
        return false;
      };
      MoveSearchConfig c18{}, c19{};
      if (stagedMoveCfgOpt(primary, c18)
          && stagedMoveCfgOpt(secondary, c19)
          && !moveConfigsMatch(c18, c19)) {
        if (errOut)
          *errOut = "Dual-regime move-search configs (rt/taps/tucks/gaps) do not match";
        return false;
      }
      if (primary.fh.isLoaded()
          && secondary.fh.isLoaded()
          && primary.fh.numDasBuckets() != secondary.fh.numDasBuckets()) {
        if (errOut) {
          *errOut = "Dual-regime L18 and L19 SRTBS001 DAS bucket counts K do not match ("
                    + std::to_string(primary.fh.numDasBuckets())
                    + " vs "
                    + std::to_string(secondary.fh.numDasBuckets())
                    + ")";
        }
        return false;
      }
      if (transBlendStart > 0 && primary.fh.isLoaded() && primary.fh.maxLines() > transBlendStart) {
        if (errOut)
          *errOut = "transBlendStart conflicts with overlapping L18 SRTBS001 slices";
        return false;
      }
      if (transBlendStart > 0) {
        auto stagedHasStationaryRt = [](const StagedRegime &sr) noexcept -> bool {
          return sr.v4.isLoaded()
                 || (!sr.v3.isLoaded() && sr.net.isLoaded() && sr.net.outDim > NUM_PIECES);
        };
        if (!stagedHasStationaryRt(primary) || !stagedHasStationaryRt(secondary)) {
          if (errOut)
            *errOut = "transBlendStart requires stationary V_RT (SRTBV004 or multi-bucket NNUE) "
                      "on both L18 and L19";
          return false;
        }
        const int k18 = resolveRtBucketCount(primary.v4.isLoaded() ? &primary.v4 : nullptr,
                                             primary.net.isLoaded() ? &primary.net : nullptr);
        const int k19 = resolveRtBucketCount(secondary.v4.isLoaded() ? &secondary.v4 : nullptr,
                                             secondary.net.isLoaded() ? &secondary.net : nullptr);
        if (k18 != k19) {
          if (errOut) {
            *errOut = "transBlendStart requires matching DAS bucket counts K on L18 ("
                      + std::to_string(k18)
                      + ") and L19 ("
                      + std::to_string(k19)
                      + ")";
          }
          return false;
        }
        if (primary.v4.isLoaded() && secondary.v4.isLoaded()) {
          if (primary.v4.discountMode() != secondary.v4.discountMode()) {
            if (errOut) {
              *errOut = std::string("transBlendStart requires matching discount modes on L18 (")
                        + discountModeName(primary.v4.discountMode())
                        + ") and L19 ("
                        + discountModeName(secondary.v4.discountMode())
                        + ")";
            }
            return false;
          }
          if (std::abs(primary.v4.gamma() - secondary.v4.gamma()) > 1e-6) {
            if (errOut) {
              char buf[128];
              std::snprintf(buf, sizeof(buf),
                            "transBlendStart requires matching gamma on L18 (%.5f) and L19 (%.5f)",
                            primary.v4.gamma(), secondary.v4.gamma());
              *errOut = buf;
            }
            return false;
          }
        }
      }
    }

    auto stagedInputSpeed = [](const StagedRegime &sr) noexcept -> InputSpeed {
      if (sr.v3.isLoaded())
        return sr.v3.inputSpeed();
      if (sr.v4.isLoaded() || sr.fh.isLoaded())
        return InputSpeed::Hz10;
      if (sr.net.isLoaded())
        return sr.net.inputSpeed;
      return InputSpeed::Hz10;
    };
    const InputSpeed primarySpeed = stagedInputSpeed(primary);
    if (dualRegime && primarySpeed != stagedInputSpeed(secondary)) {
      if (errOut)
        *errOut = "Dual-regime L18 and L19 inputSpeed do not match";
      return false;
    }
    if (primarySpeed != InputSpeed::Hz10 && (stagedNnb.tb.isLoaded() || stagedNnb.net.isLoaded())) {
      if (errOut)
        *errOut = "Cannot mix 30hz Next-Box models with 10hz NNB models";
      return false;
    }

    const bool anyFhStaged = primary.fh.isLoaded() || (dualRegime && secondary.fh.isLoaded());
    if (fhMinLine > 0) {
      if (!anyFhStaged) {
        if (errOut)
          *errOut = "fhMinLine > 0 requires a loaded SRTBS001 tablebase";
        return false;
      }
      if (dualRegime && primary.fh.isLoaded() && secondary.fh.isLoaded()) {
        if (errOut)
          *errOut = "fhMinLine > 0 is ambiguous when both L18 and L19 SRTBS001 tablebases are "
                    "loaded";
        return false;
      }
      const MappedFhDasTablebase &fhTarget =
          (dualRegime && secondary.fh.isLoaded()) ? secondary.fh : primary.fh;
      if (fhMinLine < fhTarget.minLines() || fhMinLine > fhTarget.maxLines()) {
        if (errOut) {
          *errOut = "fhMinLine ("
                    + std::to_string(fhMinLine)
                    + ") is outside loaded SRTBS001 slice range ["
                    + std::to_string(fhTarget.minLines())
                    + ".."
                    + std::to_string(fhTarget.maxLines())
                    + "]";
        }
        return false;
      }
    }

    // Inherit fallback gamma/discountMode from a loaded sibling TB so asymmetric (TB + NN-only)
    // dual-regime setups evaluate the NN-only side under the same Bellman discount schedule.
    double stagedFallbackGamma = defaultGamma;
    DiscountMode stagedFallbackDisc = defaultDiscountMode;
    if (primary.v4.isLoaded()) {
      stagedFallbackGamma = primary.v4.gamma();
      stagedFallbackDisc = primary.v4.discountMode();
    } else if (primary.v3.isLoaded()) {
      stagedFallbackGamma = primary.v3.gamma();
      stagedFallbackDisc = primary.v3.discountMode();
    } else if (dualRegime && secondary.v4.isLoaded()) {
      stagedFallbackGamma = secondary.v4.gamma();
      stagedFallbackDisc = secondary.v4.discountMode();
    } else if (dualRegime && secondary.v3.isLoaded()) {
      stagedFallbackGamma = secondary.v3.gamma();
      stagedFallbackDisc = secondary.v3.discountMode();
    }

    const bool needRtTables =
        primary.v4.isLoaded()
        || primary.fh.isLoaded()
        || (!primary.v3.isLoaded() && primary.net.isLoaded() && primary.net.outDim > NUM_PIECES)
        || (dualRegime
            && (secondary.v4.isLoaded()
                || secondary.fh.isLoaded()
                || (!secondary.v3.isLoaded()
                    && secondary.net.isLoaded()
                    && secondary.net.outDim > NUM_PIECES)));
    MoveSearchConfig stagedMoveCfg{};
    if (primary.v4.isLoaded()) {
      stagedMoveCfg = moveConfigFromHeaderV4(primary.v4.header());
    } else if (primary.fh.isLoaded()) {
      stagedMoveCfg = moveConfigFromHeaderFh(primary.fh.header());
    } else if (dualRegime && secondary.v4.isLoaded()) {
      stagedMoveCfg = moveConfigFromHeaderV4(secondary.v4.header());
    } else if (dualRegime && secondary.fh.isLoaded()) {
      stagedMoveCfg = moveConfigFromHeaderFh(secondary.fh.header());
    }
    std::array<std::unique_ptr<DasRtMoveTables>, 4> stagedTables{};
    if (needRtTables) {
      for (int g = 1; g <= 3; ++g) {
        MoveSearchConfig mc = stagedMoveCfg;
        mc.gravity = g;
        if (!mc.isValid()) {
          if (errOut)
            *errOut = "Invalid RT MoveSearchConfig in tablebase header";
          return false;
        }
        stagedTables[static_cast<size_t>(g)] = std::make_unique<DasRtMoveTables>(mc);
      }
    }

    // Commit staged state atomically (both NB and NNB passed all validation checks).
    if (!configuredTbPath.empty() || !configuredFhTbPath.empty()) {
      tb = std::move(primary.v3);
      rtTb = std::move(primary.v4);
      fhTb = std::move(primary.fh);
    }
    if (!configuredNnPath.empty() || !configuredFhNnPath.empty()) {
      nn = std::move(primary.net);
      nnFh = std::move(primary.netFh);
    }
    if (dualRegime) {
      if (!configuredTbL19Path.empty() || !configuredFhTbL19Path.empty()) {
        tbL19 = std::move(secondary.v3);
        rtTbL19 = std::move(secondary.v4);
        fhTbL19 = std::move(secondary.fh);
      }
      if (!configuredNnL19Path.empty() || !configuredFhNnL19Path.empty()) {
        nnL19 = std::move(secondary.net);
        nnFhL19 = std::move(secondary.netFh);
      }
    }
    if (isNbConfigured()) {
      defaultGamma = stagedFallbackGamma;
      defaultDiscountMode = stagedFallbackDisc;
      rtMoveCfg = stagedMoveCfg;
      rtTablesByGrav = std::move(stagedTables);
      inputSpeed = primarySpeed;
      bc = BackendContexts::make(primarySpeed);
    } else {
      inputSpeed = InputSpeed::Hz10;
      bc = BackendContexts::make10Hz();
    }
    if (!configuredNnbTbPath.empty()) {
      nnbTb = std::move(stagedNnb.tb);
    }
    if (!configuredNnbNnPath.empty()) {
      nnbNn = std::move(stagedNnb.net);
    }
    return true;
  }
};

namespace inspector {

inline std::string jsonEscape(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 4);
  for (unsigned char c : s) {
    switch (c) {
    case '"':
      out += "\\\"";
      break;
    case '\\':
      out += "\\\\";
      break;
    case '\n':
      out += "\\n";
      break;
    case '\r':
      out += "\\r";
      break;
    case '\t':
      out += "\\t";
      break;
    default:
      if (c < 0x20) {
        char buf[7];
        std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(c));
        out += buf;
      } else {
        out.push_back(static_cast<char>(c));
      }
      break;
    }
  }
  return out;
}

inline HttpRouteResult jsonError(int status, std::string_view msg) {
  return {status, "application/json; charset=utf-8",
          std::string("{\"error\":\"") + jsonEscape(msg) + "\"}"};
}

inline std::string fmtDouble(double v) {
  if (!std::isfinite(v))
    return "null";
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.10g", v);
  return std::string(buf);
}

inline std::string fmtSci(double v) {
  if (!std::isfinite(v))
    return "null";
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.4e", v);
  return std::string(buf);
}

inline std::string formatBoard200(const uint16_t rows[BOARD_ROWS]) {
  std::string s(BOARD_ROWS * BOARD_WIDTH, '0');
  for (int r = 0; r < BOARD_ROWS; ++r) {
    const uint16_t mask = rows[r] & FULL_ROW_MASK;
    for (int c = 0; c < BOARD_WIDTH; ++c) {
      if ((mask >> (9 - c)) & 1U) {
        s[static_cast<size_t>(r * BOARD_WIDTH + c)] = '1';
      }
    }
  }
  return s;
}

inline bool parseBoard200Strict(std::string_view text, uint16_t outRows[BOARD_ROWS]) {
  for (int r = 0; r < BOARD_ROWS; ++r)
    outRows[r] = 0;
  if (text == "empty") {
    return true;
  }
  if (text.size() != static_cast<size_t>(BOARD_ROWS * BOARD_WIDTH)) {
    return false;
  }
  for (int r = 0; r < BOARD_ROWS; ++r) {
    uint16_t row = 0;
    for (int c = 0; c < BOARD_WIDTH; ++c) {
      const char ch = text[static_cast<size_t>(r * BOARD_WIDTH + c)];
      if (ch == '1' || ch == 'X' || ch == 'x' || ch == '#') {
        row |= static_cast<uint16_t>(1U << (9 - c));
      } else if (ch != '0' && ch != '.') {
        return false;
      }
    }
    outRows[r] = row;
  }
  return true;
}

inline bool parsePieceStrict(std::string_view text, int &outPiece) {
  if (text.size() != 1)
    return false;
  const char c = text[0];
  if (c >= '0' && c <= '6') {
    outPiece = c - '0';
    return true;
  }
  const char up = (c >= 'a' && c <= 'z') ? static_cast<char>(c - 'a' + 'A') : c;
  for (int p = 0; p < NUM_PIECES; ++p) {
    if (PIECE_CHARS[p] == up) {
      outPiece = p;
      return true;
    }
  }
  return false;
}

inline int hexNibble(char c) {
  if (c >= '0' && c <= '9')
    return c - '0';
  if (c >= 'a' && c <= 'f')
    return 10 + (c - 'a');
  if (c >= 'A' && c <= 'F')
    return 10 + (c - 'A');
  return -1;
}

inline bool urlDecodeStrict(std::string_view raw, std::string &out) {
  out.clear();
  out.reserve(raw.size());
  for (size_t i = 0; i < raw.size(); ++i) {
    const char c = raw[i];
    if (c == '%') {
      if (i + 2 >= raw.size())
        return false;
      const int hi = hexNibble(raw[i + 1]);
      const int lo = hexNibble(raw[i + 2]);
      if (hi < 0 || lo < 0)
        return false;
      const char decoded = static_cast<char>((hi << 4) | lo);
      if (decoded == '\0')
        return false;
      out.push_back(decoded);
      i += 2;
    } else if (c == '+') {
      out.push_back(' ');
    } else {
      out.push_back(c);
    }
  }
  return true;
}

inline bool parseQueryStrict(std::string_view query, std::map<std::string, std::string> &outParams,
                             std::string &errMsg) {
  outParams.clear();
  if (query.empty())
    return true;
  size_t pos = 0;
  while (pos <= query.size()) {
    const size_t amp = query.find('&', pos);
    const std::string_view part =
        (amp == std::string_view::npos) ? query.substr(pos) : query.substr(pos, amp - pos);
    if (part.empty()) {
      errMsg = "Empty query parameter segment";
      return false;
    }
    const size_t eq = part.find('=');
    if (eq == std::string_view::npos
        || eq == 0
        || part.find('=', eq + 1) != std::string_view::npos) {
      errMsg = "Malformed query parameter (expected key=value)";
      return false;
    }
    std::string k, v;
    if (!urlDecodeStrict(part.substr(0, eq), k) || !urlDecodeStrict(part.substr(eq + 1), v)) {
      errMsg = "Malformed percent-encoding in query string";
      return false;
    }
    if (outParams.find(k) != outParams.end()) {
      errMsg = "Duplicate query parameter: " + k;
      return false;
    }
    outParams.emplace(std::move(k), std::move(v));
    if (amp == std::string_view::npos)
      break;
    pos = amp + 1;
  }
  return true;
}

inline int countBoardHoles20(const uint16_t rows[BOARD_ROWS]) noexcept {
  uint32_t covered = 0U;
  int holes = 0;
  for (int r = 0; r < BOARD_ROWS; ++r) {
    const uint32_t row = static_cast<uint32_t>(rows[r]) & FULL_ROW_MASK;
    holes += __builtin_popcount((~row) & covered);
    covered |= row;
  }
  return holes;
}

inline int boardMaxHeight20(const uint16_t rows[BOARD_ROWS]) noexcept {
  for (int r = 0; r < BOARD_ROWS; ++r) {
    if ((rows[r] & FULL_ROW_MASK) != 0U) {
      return BOARD_ROWS - r;
    }
  }
  return 0;
}

inline double parseMarginParamKey(const std::map<std::string, std::string> &params, const char *key,
                                  double fallback, bool &ok) {
  ok = true;
  auto it = params.find(key);
  if (it == params.end())
    return fallback;
  const std::string &s = it->second;
  if (s.empty() || std::isspace(static_cast<unsigned char>(s[0]))) {
    ok = false;
    return fallback;
  }
  if (s == "inf")
    return std::numeric_limits<double>::infinity();
  char *endPtr = nullptr;
  const double v = std::strtod(s.c_str(), &endPtr);
  if (endPtr != s.c_str() + s.size() || !std::isfinite(v) || v < 0.0) {
    ok = false;
    return fallback;
  }
  return v;
}

inline double parseMarginParam(const std::map<std::string, std::string> &params, double fallback,
                               bool &ok) {
  return parseMarginParamKey(params, "margin", fallback, ok);
}

template <typename IntT> inline bool parseQueryIntStrict(std::string_view s, IntT &out) {
  if (s.empty())
    return false;
  if constexpr (std::is_unsigned_v<IntT>) {
    if (s[0] == '-')
      return false;
  }
  IntT val = 0;
  const auto res = std::from_chars(s.data(), s.data() + s.size(), val);
  if (res.ec != std::errc() || res.ptr != s.data() + s.size())
    return false;
  out = val;
  return true;
}

inline bool rejectUnknownParams(const std::map<std::string, std::string> &params,
                                std::initializer_list<const char *> allowed, std::string &badKey) {
  for (const auto &kv : params) {
    bool found = false;
    for (const char *a : allowed) {
      if (kv.first == a) {
        found = true;
        break;
      }
    }
    if (!found) {
      badKey = kv.first;
      return false;
    }
  }
  return true;
}

inline int parsePlyParam(const std::map<std::string, std::string> &params, int fallback, bool &ok) {
  ok = true;
  auto it = params.find("ply");
  if (it == params.end())
    return fallback;
  if (it->second == "1")
    return 1;
  if (it->second == "2")
    return 2;
  if (it->second == "3")
    return 3;
  ok = false;
  return fallback;
}

inline int parseOptionalIntRange(const std::map<std::string, std::string> &params, const char *key,
                                 int lo, int hi, int fallback, bool &ok) {
  ok = true;
  auto it = params.find(key);
  if (it == params.end())
    return fallback;
  int v = fallback;
  if (!parseQueryIntStrict(it->second, v) || v < lo || v > hi) {
    ok = false;
    return fallback;
  }
  return v;
}

inline void appendFloatArrayOrNull(std::string &json, const float *vals, bool present) {
  if (!present) {
    json += "null";
    return;
  }
  json.push_back('[');
  for (int i = 0; i < NUM_PIECES; ++i) {
    if (i > 0)
      json.push_back(',');
    json += fmtDouble(vals[i]);
  }
  json.push_back(']');
}

struct Eval2PlyMoveInfo {
  double score = 0.0;
  bool hasMove = false;
  int rot = 0;
  int x = 0;
  int y = 0;
  char tuckInput = '.';
  uint8_t lc = 0;
};

inline void appendPlacementCellsJson(std::string &json, int pieceIdx, int rot, int x, int y) {
  json += "[";
  const int xIdx = x + detail::PIECE_MASK_X_OFFSET;
  if (pieceIdx >= 0 && pieceIdx < NUM_PIECES && rot >= 0 && rot < 4 && xIdx >= 0 && xIdx < 16) {
    const uint64_t pieceMask = detail::PIECE_MASK_64.mask[pieceIdx][rot][xIdx];
    bool firstCell = true;
    for (int dr = 0; dr < 4; ++dr) {
      const int r = y + dr;
      if (r < 0 || r >= BOARD_ROWS)
        continue;
      const uint16_t rowBits = static_cast<uint16_t>((pieceMask >> (dr * 16)) & FULL_ROW_MASK);
      for (int c = 0; c < BOARD_WIDTH; ++c) {
        if ((rowBits >> (9 - c)) & 1U) {
          if (!firstCell)
            json.push_back(',');
          firstCell = false;
          json += "[" + std::to_string(r) + "," + std::to_string(c) + "]";
        }
      }
    }
  }
  json += "]";
}

// Evaluates 2-ply eval.cpp score and best implied 2nd placement for an after-board + nextPiece.
inline Eval2PlyMoveInfo eval2PlyForAfterBoard(const GameState &parentGs, const Board20 &afterBoard,
                                              int linesCleared, int nextPieceIdx,
                                              const InspectorContext &ctx,
                                              std::vector<LockPlacement> &m2Buf) {
  Eval2PlyMoveInfo out{};
  const EvalContext ctx1 = getEvalContext(parentGs, ctx.bc.lookup, false, ctx.aggro);
  const float r1 = getLineClearFactor(linesCleared, ctx1.weights, ctx1.shouldRewardLineClears,
                                      parentGs.lines, ctx1.lineoutAt29);
  GameState after1 = board20ToGameState(afterBoard, parentGs.level, parentGs.lines + linesCleared,
                                        ctx.bc, ctx.aggro);
  const EvalContext ctx2 = getEvalContext(after1, ctx.bc.lookup, false, ctx.aggro);
  m2Buf.clear();
  fastMoveSearch(after1, &PIECE_LIST[nextPieceIdx], ctx2.pieceRangeContext.inputFrameTimeline,
                 m2Buf);
  if (m2Buf.empty()) {
    out.score = static_cast<double>(-1e6f + r1);
    return out;
  }
  float best = FLOAT_MIN;
  bool found = false;
  for (const LockPlacement &p2 : m2Buf) {
    GameState after2 = advanceGameState(after1, p2, &ctx2);
    const int lc2 = after2.lines - after1.lines;
    after2.level = parentGs.level;
    const float sc = r1 + fastEval(after1, after2, p2, &ctx2, nullptr);
    if (!found || sc > best) {
      found = true;
      best = sc;
      out.hasMove = true;
      out.rot = p2.rotationIndex;
      out.x = p2.x;
      out.y = p2.y;
      out.tuckInput = p2.tuckInput;
      out.lc = static_cast<uint8_t>(std::max(0, lc2));
    }
  }
  out.score = static_cast<double>(best);
  return out;
}

inline void appendRegimeFhFieldsJson(std::string &json, const InspectorRegimeView &r,
                                     int effectiveFhMin = 0) {
  json += ",\"fhLoaded\":";
  json += (r.hasFhTb() ? "true" : "false");
  if (r.hasFhTb()) {
    json += ",\"fhBoardCount\":" + std::to_string(r.fhTb->size());
    json += ",\"fhMinLines\":"
            + std::to_string(effectiveFhMin > 0 ? effectiveFhMin : r.fhTb->minLines());
    json += ",\"fhRawMinLines\":" + std::to_string(r.fhTb->minLines());
    json += ",\"fhMaxLines\":" + std::to_string(r.fhTb->maxLines());
    json += ",\"fhTerminalLines\":" + std::to_string(r.fhTb->terminalLines());
    json += ",\"fhSlices\":" + std::to_string(r.fhTb->numSlices());
  } else {
    json += ",\"fhBoardCount\":0,\"fhMinLines\":0,\"fhRawMinLines\":0,\"fhMaxLines\":0,"
            "\"fhTerminalLines\":0,\"fhSlices\":0";
  }
  const TinyDasNet *effFhNn = r.effectiveFhNn();
  json += ",\"fhNnLoaded\":";
  json += (r.hasFhNn() ? "true" : "false");
  json += ",\"fhNnHorizon\":";
  json += ((effFhNn != nullptr && effFhNn->isFiniteHorizon()) ? "true" : "false");
}

inline void appendRegimeSummaryJson(std::string &json, const InspectorRegimeView &r,
                                    int effectiveFhMin = 0) {
  json += "{\"tbLoaded\":";
  json += (r.hasTb() ? "true" : "false");
  json += ",\"isRt\":";
  json += (r.useRtPath() ? "true" : "false");
  json += ",\"dasBuckets\":" + std::to_string(r.numDasBuckets());
  json += ",\"boardCount\":" + std::to_string(r.boardCount());
  json += ",\"gamma\":" + fmtDouble(r.gamma());
  json += ",\"discountMode\":\"" + std::string(discountModeName(r.discountMode())) + "\"";
  json += ",\"emptyBoardValue\":"
          + (r.hasStatTb() && r.emptyBoardValue() >= 0.0 ? fmtDouble(r.emptyBoardValue()) : "null");
  json += ",\"bellmanResidual\":" + (r.hasStatTb() ? fmtSci(r.bellmanResidual()) : "null");
  json += ",\"nnLoaded\":";
  json += (r.hasNn() ? "true" : "false");
  if (r.hasNn()) {
    json += ",\"nnHidden\":[" + std::to_string(r.nn->h1) + "," + std::to_string(r.nn->h2) + "]";
    json += ",\"nnOutDim\":" + std::to_string(r.nn->outDim);
    json += ",\"nnParamCount\":" + std::to_string(r.nn->params.size());
  } else {
    json += ",\"nnHidden\":null,\"nnOutDim\":0,\"nnParamCount\":0";
  }
  appendRegimeFhFieldsJson(json, r, effectiveFhMin);
  json += "}";
}

inline HttpRouteResult handlePing(const std::map<std::string, std::string> &params,
                                  const InspectorContext &ctx) {
  if (!params.empty())
    return jsonError(400, "/ping does not accept query parameters");
  const InspectorRegimeView prim = ctx.primaryRegime();
  std::string json = "{\"ok\":true";
  json += ",\"level\":" + std::to_string(ctx.activeLevel());
  json += ",\"inputSpeed\":\"" + std::string(inputSpeedName(ctx.inputSpeed)) + "\"";
  json += ",\"gamma\":" + fmtDouble(ctx.activeGamma());
  json += ",\"discountMode\":\"" + std::string(discountModeName(ctx.activeDiscountMode())) + "\"";
  json += ",\"rngMode\":\"" + std::string(rngModeName(ctx.activeRngMode())) + "\"";
  json += ",\"dualRegime\":";
  json += (ctx.dualRegime ? "true" : "false");
  json += ",\"transBlendStart\":" + std::to_string(ctx.transBlendStart);
  json += ",\"transBlendMode\":\"" + std::string(transBlendModeName(ctx.transBlendMode)) + "\"";
  json += ",\"hasFh\":";
  json += (ctx.anyFhLoaded() ? "true" : "false");
  json += ",\"fhMinLine\":" + std::to_string(ctx.fhMinLine);
  json += ",\"defaultMarginFh\":";
  json += std::isinf(ctx.defaultMarginFh) ? "\"inf\"" : fmtDouble(ctx.defaultMarginFh);
  json += ",\"isRt\":";
  json += (ctx.anyRtLoaded() ? "true" : "false");
  json += ",\"dasBuckets\":" + std::to_string(prim.numDasBuckets());
  json += ",\"defaultRt\":" + std::to_string(ctx.configuredRtFrames());
  json += ",\"defaultMargin\":" + fmtDouble(ctx.effectiveDefaultMargin());
  json += ",\"defaultPly\":" + std::to_string(ctx.effectiveDefaultPly());
  json += ",\"tbLoaded\":";
  json += (prim.hasTb() ? "true" : "false");
  json += ",\"configuredTbPath\":\"" + jsonEscape(ctx.configuredTbPath) + "\"";
  json += ",\"configuredFhTbPath\":\"" + jsonEscape(ctx.configuredFhTbPath) + "\"";
  json += ",\"configuredFhNnPath\":\"" + jsonEscape(ctx.configuredFhNnPath) + "\"";
  json += ",\"boardCount\":" + std::to_string(prim.boardCount());
  json += ",\"emptyBoardValue\":"
          + (prim.hasStatTb() && prim.emptyBoardValue() >= 0.0 ? fmtDouble(prim.emptyBoardValue())
                                                               : "null");
  json += ",\"bellmanResidual\":" + (prim.hasStatTb() ? fmtSci(prim.bellmanResidual()) : "null");
  appendRegimeFhFieldsJson(json, prim, ctx.effectiveFhMinLine(prim));
  const TinyDasNet *dispNn = prim.hasNn() ? prim.nn : (prim.hasFhNn() ? prim.nnFh : nullptr);
  const std::string &dispNnPath =
      (!ctx.configuredNnPath.empty()) ? ctx.configuredNnPath : ctx.configuredFhNnPath;
  json += ",\"nnLoaded\":";
  json += (dispNn != nullptr ? "true" : "false");
  json += ",\"configuredNnPath\":\"" + jsonEscape(dispNnPath) + "\"";
  if (dispNn != nullptr) {
    json += ",\"nnHidden\":[" + std::to_string(dispNn->h1) + "," + std::to_string(dispNn->h2) + "]";
    json += ",\"nnOutDim\":" + std::to_string(dispNn->outDim);
    json += ",\"nnParamCount\":" + std::to_string(dispNn->params.size());
  } else {
    json += ",\"nnHidden\":null,\"nnOutDim\":0,\"nnParamCount\":0";
  }
  if (ctx.dualRegime) {
    json += ",\"l18\":";
    appendRegimeSummaryJson(json, prim, ctx.effectiveFhMinLine(prim));
    json += ",\"l19\":";
    appendRegimeSummaryJson(json, ctx.l19Regime(), ctx.effectiveFhMinLine(ctx.l19Regime()));
  }
  json += ",\"defaultPlayMode\":\"" + std::string(playModeName(ctx.defaultPlayMode)) + "\"";
  json += ",\"nbLoaded\":";
  json += (ctx.isNbLoaded() ? "true" : "false");
  json += ",\"nnbLoaded\":";
  json += (ctx.isNnbLoaded() ? "true" : "false");
  json += ",\"nnb\":{\"tbLoaded\":";
  json += (ctx.isNnbTbLoaded() ? "true" : "false");
  json += ",\"nnLoaded\":";
  json += (ctx.isNnbNnLoaded() ? "true" : "false");
  json += ",\"level\":" + std::to_string(ctx.activeNnbLevel());
  json += ",\"gamma\":" + fmtDouble(ctx.activeNnbGamma());
  json +=
      ",\"discountMode\":\"" + std::string(discountModeName(ctx.activeNnbDiscountMode())) + "\"";
  json += ",\"rngMode\":\"" + std::string(rngModeName(ctx.activeNnbRngMode())) + "\"";
  json += ",\"boardCount\":" + std::to_string(ctx.isNnbTbLoaded() ? ctx.nnbTb.size() : 0ULL);
  json += ",\"emptyBoardValue\":"
          + ((ctx.isNnbTbLoaded() && ctx.nnbTb.emptyBoardValue() >= 0.0)
                 ? fmtDouble(ctx.nnbTb.emptyBoardValue())
                 : "null");
  json += ",\"bellmanResidual\":"
          + (ctx.isNnbTbLoaded() ? fmtSci(ctx.nnbTb.bellmanResidual()) : "null");
  json += ",\"defaultMargin\":";
  json += std::isinf(ctx.defaultNnbMargin) ? "\"inf\"" : fmtDouble(ctx.defaultNnbMargin);
  json += ",\"allOutPly2TopK\":" + std::to_string(ctx.nnbAllOutPly2TopK);
  json += ",\"allOutPly3BeamK1\":" + std::to_string(ctx.nnbAllOutPly3BeamK1);
  json += ",\"allOutPly3BeamK2\":" + std::to_string(ctx.nnbAllOutPly3BeamK2);
  json += ",\"configuredTbPath\":\"" + jsonEscape(ctx.configuredNnbTbPath) + "\"";
  json += ",\"configuredNnPath\":\"" + jsonEscape(ctx.configuredNnbNnPath) + "\"";
  if (ctx.isNnbNnLoaded()) {
    json +=
        ",\"nnHidden\":[" + std::to_string(ctx.nnbNn.h1) + "," + std::to_string(ctx.nnbNn.h2) + "]";
    json += ",\"nnInDim\":" + std::to_string(ctx.nnbNn.inDim);
    json += ",\"nnFeatureVersion\":" + std::to_string(ctx.nnbNn.featureVersion);
    json += ",\"nnOutDim\":" + std::to_string(ctx.nnbNn.outDim);
    json += ",\"nnParamCount\":" + std::to_string(ctx.nnbNn.params.size());
  } else {
    json += ",\"nnHidden\":null,\"nnInDim\":0,\"nnFeatureVersion\":0,\"nnOutDim\":0,"
            "\"nnParamCount\":0";
  }
  json += "}}";
  return {200, "application/json; charset=utf-8", std::move(json)};
}

inline HttpRouteResult handleReload(const std::map<std::string, std::string> &params,
                                    InspectorContext &ctx) {
  if (!params.empty())
    return jsonError(400, "/reload does not accept query parameters");
  if (!ctx.isNbConfigured() && !ctx.isNnbConfigured()) {
    return jsonError(400, "No TB or NNUE path was configured at server startup");
  }
  std::string err;
  if (!ctx.reloadConfigured(&err)) {
    return jsonError(500, err);
  }
  return handlePing(params, ctx);
}

inline bool parsePlayModeParam(const std::map<std::string, std::string> &params, PlayMode fallback,
                               PlayMode &out) {
  auto it = params.find("playMode");
  if (it == params.end()) {
    out = fallback;
    return true;
  }
  return parsePlayMode(it->second, out);
}

struct NnbQueryParams {
  int level = 19;
  double margin = 0.15;
  int allOutPly2TopK = 0;
  int allOutPly3BeamK1 = 0;
  int allOutPly3BeamK2 = 0;
};

inline bool parseNnbQueryParams(const std::map<std::string, std::string> &params,
                                const InspectorContext &ctx, NnbQueryParams &out,
                                HttpRouteResult &errOut) {
  bool ok = true;
  out.level = parseOptionalIntRange(params, "level", 18, 29, ctx.activeNnbLevel(), ok);
  if (!ok) {
    errOut = jsonError(400, "Invalid 'level' (expected 18..29)");
    return false;
  }
  out.margin = parseMarginParam(params, ctx.defaultNnbMargin, ok);
  if (!ok) {
    errOut = jsonError(400, "Invalid 'margin'");
    return false;
  }
  out.allOutPly2TopK = ctx.nnbAllOutPly2TopK;
  auto p2It = params.find("allOutPly2TopK");
  if (p2It != params.end()) {
    if (!cli::parseAllOutPly2TopK(p2It->second, ALL_OUT_PLY2_ALL_MOVES, out.allOutPly2TopK)) {
      errOut = jsonError(400, "Invalid 'allOutPly2TopK' (expected non-negative int or 'all')");
      return false;
    }
  }
  out.allOutPly3BeamK1 = ctx.nnbAllOutPly3BeamK1;
  out.allOutPly3BeamK2 = ctx.nnbAllOutPly3BeamK2;
  auto p3It = params.find("allOutPly3Beam");
  if (p3It != params.end()) {
    if (!cli::parsePly3Beam(p3It->second, MAX_PLY3_BEAM_K1, MAX_PLY3_BEAM_K2, out.allOutPly3BeamK1,
                            out.allOutPly3BeamK2)) {
      errOut = jsonError(400, "Invalid 'allOutPly3Beam' (expected 0x0 or K1xK2)");
      return false;
    }
  }
  if (out.allOutPly3BeamK1 > 0 && out.allOutPly2TopK < out.allOutPly3BeamK1) {
    errOut = jsonError(400, "'allOutPly3Beam' requires 'allOutPly2TopK' >= K1");
    return false;
  }
  return true;
}

inline bool validateOptionalNnbNextParam(const std::map<std::string, std::string> &params,
                                         HttpRouteResult &errOut) {
  auto nIt = params.find("next");
  if (nIt != params.end() && !nIt->second.empty() && nIt->second != "-1") {
    int dummyNext = -1;
    if (!parsePieceStrict(nIt->second, dummyNext)) {
      errOut = jsonError(400, "Invalid 'next' piece");
      return false;
    }
  }
  return true;
}

inline bool validatePlayModeParamExclusivity(const std::map<std::string, std::string> &params,
                                             PlayMode playMode, HttpRouteResult &errOut) {
  if (playMode == PlayMode::NoNextBox) {
    for (const char *k : {"marginFh", "ply", "das", "rt"}) {
      if (params.find(k) != params.end()) {
        errOut = jsonError(400, std::string("'") + k + "' is only supported for playMode=nb");
        return false;
      }
    }
    return true;
  }
  for (const char *k : {"allOutPly2TopK", "allOutPly3Beam"}) {
    if (params.find(k) != params.end()) {
      errOut = jsonError(400, std::string("'") + k + "' requires playMode=nnb");
      return false;
    }
  }
  return true;
}

struct CommonQueryParams {
  int level = 19;
  InspectorRegimeView reg{};
  bool useRt = false;
  double margin = 0.25;
  double marginFh = 0.04;
  int ply = 2;
  int das = DAS_CHARGE_MAX;
  int rt = 0;
};

inline bool parseCommonQueryParams(const std::map<std::string, std::string> &params,
                                   const InspectorContext &ctx, CommonQueryParams &out,
                                   HttpRouteResult &errOut) {
  bool ok = true;
  out.level = parseOptionalIntRange(params, "level", 18, 29, ctx.activeLevel(), ok);
  if (!ok) {
    errOut = jsonError(400, "Invalid 'level' (expected 18..29)");
    return false;
  }
  out.reg = ctx.regimeForLevel(out.level);
  out.useRt = out.reg.useRtPath();

  out.margin = parseMarginParam(params, ctx.effectiveDefaultMargin(), ok);
  if (!ok) {
    errOut = jsonError(400, "Invalid 'margin'");
    return false;
  }
  out.marginFh = parseMarginParamKey(params, "marginFh", ctx.defaultMarginFh, ok);
  if (!ok) {
    errOut = jsonError(400, "Invalid 'marginFh'");
    return false;
  }
  out.ply = parsePlyParam(params, ctx.effectiveDefaultPly(), ok);
  if (!ok) {
    errOut = jsonError(400, "Invalid 'ply' (expected 1, 2, or 3)");
    return false;
  }
  out.das = parseOptionalIntRange(params, "das", 0, DAS_CHARGE_MAX, DAS_CHARGE_MAX, ok);
  if (!ok) {
    errOut = jsonError(400, "Invalid 'das' (expected 0..16)");
    return false;
  }
  const int defaultRt = out.useRt ? ctx.configuredRtFrames() : 0;
  out.rt = parseOptionalIntRange(params, "rt", 0, 60, defaultRt, ok);
  if (!ok || (out.useRt && out.rt != 0 && out.rt != defaultRt) || (!out.useRt && out.rt != 0)) {
    errOut = jsonError(400, "Invalid 'rt' for active tablebase");
    return false;
  }
  return true;
}

inline void appendPieceSummaryEntryJson(std::string &json, int c, bool found, bool chosenInTb,
                                        bool diffEval, bool diffNn, bool hasScore, double score) {
  json += "{\"piece\":" + std::to_string(c);
  json += ",\"pieceChar\":\"";
  json.push_back(PIECE_CHARS[c]);
  json += "\",\"found\":";
  json += (found ? "true" : "false");
  json += ",\"chosenInTb\":";
  json += (chosenInTb ? "true" : "false");
  json += ",\"diffEval\":";
  json += (diffEval ? "true" : "false");
  json += ",\"diffNn\":";
  json += (diffNn ? "true" : "false");
  json += ",\"hybridScore\":" + (hasScore ? fmtDouble(score) : "null");
  json += "}";
}

inline void appendPly2MoveJson(std::string &json, int nextPiece, const CompactPlacement &p2,
                               uint8_t lc2, bool inTb2, char tuckInput) {
  json += "{\"rot\":" + std::to_string(p2.rot);
  json += ",\"x\":" + std::to_string(p2.x);
  json += ",\"y\":" + std::to_string(p2.y);
  json += ",\"tuckInput\":\"";
  json.push_back(tuckInput);
  json += "\",\"lc\":" + std::to_string(lc2);
  json += ",\"inTb\":";
  json += (inTb2 ? "true" : "false");
  json += ",\"cells\":";
  appendPlacementCellsJson(json, nextPiece, p2.rot, p2.x, p2.y);
  json += "}";
}

inline void appendEvalPly2MoveJson(std::string &json, int nextPiece,
                                   const Eval2PlyMoveInfo &evalInfo) {
  json += "{\"rot\":" + std::to_string(evalInfo.rot);
  json += ",\"x\":" + std::to_string(evalInfo.x);
  json += ",\"y\":" + std::to_string(evalInfo.y);
  json += ",\"tuckInput\":\"";
  json.push_back(evalInfo.tuckInput);
  json += "\",\"lc\":" + std::to_string(evalInfo.lc);
  json += ",\"cells\":";
  appendPlacementCellsJson(json, nextPiece, evalInfo.rot, evalInfo.x, evalInfo.y);
  json += "}";
}

struct MoveJsonFields {
  int index = 0;
  int curPiece = 0;
  int nextPiece = 0;
  int rot = 0;
  int x = 0;
  int y = 0;
  char tuckInput = '.';
  bool includeAfterDas = false;
  int afterDas = 0;
  uint8_t lc = 0;
  const uint16_t *afterRows = nullptr;
  bool fitsKey = false;
  bool inTb = false;
  bool ply2ReenteredTb = false;
  bool includePly2Move = false;
  CompactPlacement p2{};
  uint8_t lc2 = 0;
  bool inTb2 = false;
  char p2TuckInput = '.';
  bool includeEvalPly2 = false;
  const Eval2PlyMoveInfo *evalInfo = nullptr;
  double tbQ = 0.0;
  double hybridQ = 0.0;
  bool includeNn = false;
  bool includeNn2 = true;
  double nnQ1 = 0.0;
  double nnQ2 = 0.0;
  bool includeEvalQ = false;
  double evalQ = 0.0;
  bool isHybridBest = false;
  bool isNnBest = false;
  bool isEvalBest = false;
};

inline void appendMoveEntryJson(std::string &json, const MoveJsonFields &f) {
  json += "{\"index\":" + std::to_string(f.index);
  json += ",\"rot\":" + std::to_string(f.rot);
  json += ",\"x\":" + std::to_string(f.x);
  json += ",\"y\":" + std::to_string(f.y);
  json += ",\"tuckInput\":\"";
  json.push_back(f.tuckInput);
  json += "\"";
  if (f.includeAfterDas) {
    json += ",\"afterDas\":" + std::to_string(f.afterDas);
  }
  json += ",\"linesCleared\":" + std::to_string(f.lc);
  json += ",\"cells\":";
  appendPlacementCellsJson(json, f.curPiece, f.rot, f.x, f.y);
  json += ",\"afterBoard\":\"" + formatBoard200(f.afterRows) + "\"";
  json += ",\"afterFitsKey\":";
  json += (f.fitsKey ? "true" : "false");
  json += ",\"afterInTb\":";
  json += (f.inTb ? "true" : "false");
  json += ",\"ply2ReenteredTb\":";
  json += (f.ply2ReenteredTb ? "true" : "false");
  json += ",\"ply2Move\":";
  if (f.includePly2Move) {
    appendPly2MoveJson(json, f.nextPiece, f.p2, f.lc2, f.inTb2, f.p2TuckInput);
  } else {
    json += "null";
  }
  json += ",\"evalPly2Move\":";
  if (f.includeEvalPly2 && f.evalInfo != nullptr) {
    appendEvalPly2MoveJson(json, f.nextPiece, *f.evalInfo);
  } else {
    json += "null";
  }
  json += ",\"afterHoles\":" + std::to_string(countBoardHoles20(f.afterRows));
  json += ",\"afterMaxHeight\":" + std::to_string(boardMaxHeight20(f.afterRows));
  json += ",\"tbQ\":" + (f.inTb ? fmtDouble(f.tbQ) : "null");
  json += ",\"hybridQ\":" + fmtDouble(f.hybridQ);
  json += ",\"nnQ1\":" + (f.includeNn ? fmtDouble(f.nnQ1) : "null");
  json += ",\"nnQ2\":" + ((f.includeNn && f.includeNn2) ? fmtDouble(f.nnQ2) : "null");
  json += ",\"evalQ\":" + (f.includeEvalQ ? fmtDouble(f.evalQ) : "null");
  json += ",\"isHybridBest\":";
  json += (f.isHybridBest ? "true" : "false");
  json += ",\"isNnBest\":";
  json += (f.isNnBest ? "true" : "false");
  json += ",\"isEvalBest\":";
  json += (f.isEvalBest ? "true" : "false");
  json += "}";
}

inline HttpRouteResult buildStepDisagreementResponse(bool found, int stepsTaken,
                                                     const Board20 &board, int curP, int nextP,
                                                     bool includeDas, int curDas, uint64_t nextSeed,
                                                     PlayMode playMode = PlayMode::NextBox) {
  std::string json = "{\"found\":";
  json += (found ? "true" : "false");
  json += ",\"playMode\":\"" + std::string(playModeName(playMode)) + "\"";
  json += ",\"stepsTaken\":" + std::to_string(stepsTaken);
  json += ",\"board\":\"" + formatBoard200(board.rows()) + "\"";
  json += ",\"piece\":" + std::to_string(curP);
  json += ",\"next\":" + std::to_string(nextP);
  if (includeDas) {
    json += ",\"das\":" + std::to_string(curDas);
  }
  json += ",\"nextSeed\":" + std::to_string(nextSeed);
  json += "}";
  return {200, "application/json; charset=utf-8", std::move(json)};
}

inline TbNnPrecomputeResult
chooseFhNnOnlyRtMove(const GameState &state, int curPieceIdx, int nextPieceIdx,
                     const MappedFhDasTablebase *fhTb, const TinyDasNet *nn, double statEmptyVal,
                     const DasRtMoveTables &tables, RtDecisionWorkspace &ws,
                     const TbNnPrecomputeOptions &opts, const BackendContexts &bc,
                     const MappedFhDasTablebase *terminalTb = nullptr) {
  TbNnPrecomputeResult res{};
  if (curPieceIdx < 0
      || curPieceIdx >= NUM_PIECES
      || nextPieceIdx < 0
      || nextPieceIdx >= NUM_PIECES
      || opts.dasCharge < 0
      || fhTb == nullptr
      || !fhTb->isLoaded()
      || nn == nullptr
      || !nn->isLoaded()) {
    return res;
  }
  const int curLines = state.lines;
  const int K = fhTb->numDasBuckets();
  if (!isValidDasBucketCount(K) || !nnSupportsDasBuckets(*nn, K)) {
    return res;
  }
  const int startDas = std::clamp(opts.dasCharge, 0, DAS_CHARGE_MAX);
  const Board20 board20 = gameStateToBoard20(state);
  const bool zeroRt = (opts.reactionTime <= 0);
  ws.search(tables, board20, curPieceIdx, &startDas, 1, /*forceZeroRt=*/zeroRt);
  const int nCells = ws.numCells();
  if (nCells == 0 || nCells > DAS_MAX_LOCK_MOVES) {
    return res;
  }

  detail::RtEvalScratch &scratch = ws.getOrCreateAuxScratch<detail::RtEvalScratch>();
  detail::buildRtCellGeom(board20, curPieceIdx, K, zeroRt, ws, scratch.cells);
  detail::FhRuntimeNnScaler<MappedFhDasTablebase> sc;
  sc.init(fhTb, terminalTb, nn, K, opts.rngMode, statEmptyVal, opts.outMargin, curLines);
  if (!(sc.nnUnitScale > 0.0)) {
    return res;
  }

  const int vpb = NUM_PIECES * K;
  const int nLo = zeroRt ? nextPieceIdx : 0;
  const int nHi = zeroRt ? nextPieceIdx : (NUM_PIECES - 1);
  DasMoveList pl2;
  bool inTbFalse[DAS_MAX_LOCK_MOVES];
  std::fill_n(inTbFalse, nCells, false);

  for (int i = 0; i < nCells; ++i) {
    const detail::RtCellGeom &u = scratch.cells[i];
    const double rew = fhRewardAtLines18Start(curLines, u.lc);
    const int nl = curLines + static_cast<int>(u.lc);
    double *qc = ws.q(i);
    for (int o = 0; o < vpb; ++o) {
      qc[o] = rew;
    }
    if (sc.isPastHorizon(nl)) {
      continue;
    }
    const Board20 bAfter = Board20::fromRows(u.afterRows);
    float nnRaw[MAX_RT_VALUES_PER_BOARD] = {};
    if (opts.outCfg.ply <= 1) {
      evalNnRtRow(*nn, u.afterRows, K, nnRaw, sc.horizonAt(nl));
    }
    for (int n = nLo; n <= nHi; ++n) {
      const bool canSpawn1 =
          (opts.outCfg.ply > 1) || !collides20(bAfter, n, SPAWN_COL, PIECES_20[n].initialY, 0);
      for (int kb = 0; kb < K; ++kb) {
        if (((u.bucketMask >> kb) & 1U) == 0U)
          continue;
        const int o = rtValueIndex(n, kb, K);
        double cont = 0.0;
        if (opts.outCfg.ply >= 2) {
          cont = detail::bestReplyNn2PlyFhRt20(bAfter, n, kb, K, nl, tables, *nn, sc, opts.rngMode,
                                               pl2);
        } else if (canSpawn1) {
          cont = sc.toPtsAllOut(nl, static_cast<double>(nnRaw[o]));
        }
        qc[o] = rew + cont;
      }
    }
  }
  return detail::finalizeRtMoveChoice(state, curPieceIdx, nextPieceIdx, K, zeroRt, ws,
                                      scratch.cells, inTbFalse, nullptr, true, false, opts, bc);
}

inline RtEvalRegime<MappedDasRtTablebase> makeRtEvalRegime(const InspectorRegimeView &r,
                                                           const DasRtMoveTables *contTables,
                                                           bool includeTb = true) noexcept {
  return {(includeTb && r.hasRtTb()) ? r.rtTb : nullptr, r.hasNn() ? r.nn : nullptr, contTables,
          r.gamma(), r.discountMode()};
}

inline bool hasInspectorNnForRtRoute(const InspectorContext::UnifiedRoute &route,
                                     const InspectorRegimeView &reg,
                                     const InspectorRegimeView &reg19) noexcept {
  if (route.isFh()) {
    const TinyDasNet *effFhNn = reg.effectiveFhNn();
    return effFhNn != nullptr && nnSupportsDasBuckets(*effFhNn, route.dasBuckets);
  }
  if (route.isBlend()) {
    return reg.hasNn() && reg19.hasNn();
  }
  return reg.hasNn();
}

// Shared NN-only RT move comparison helper for /state-info and /step-disagreement so both
// endpoints evaluate FH, transition-blended, and stationary RT regimes identically.
inline TbNnPrecomputeResult
chooseInspectorNnOnlyRtMove(const GameState &gs, int curPieceIdx, int nextPieceIdx,
                            const InspectorContext::UnifiedRoute &route,
                            const InspectorRegimeView &reg, const InspectorRegimeView &reg19,
                            RtDecisionWorkspace &ws, const TbNnPrecomputeOptions &nnOpts,
                            const InspectorContext &ctx) {
  if (route.moveTables == nullptr) {
    return {};
  }
  if (route.isFh()) {
    const TinyDasNet *effFhNn = reg.effectiveFhNn();
    if (effFhNn == nullptr || !nnSupportsDasBuckets(*effFhNn, route.dasBuckets)) {
      return {};
    }
    return chooseFhNnOnlyRtMove(gs, curPieceIdx, nextPieceIdx, reg.fhTb, effFhNn,
                                reg.emptyBoardValue(), *route.moveTables, ws, nnOpts, ctx.bc,
                                route.terminalFhTb);
  }
  if (route.isBlend()) {
    if (route.l19MoveTables == nullptr || !reg.hasNn() || !reg19.hasNn()) {
      return {};
    }
    return chooseTbNnRtBlendedMove(
        gs, curPieceIdx, nextPieceIdx, makeRtEvalRegime(reg, route.moveTables, false),
        makeRtEvalRegime(reg19, route.l19MoveTables, false), route.blendAlpha, *route.moveTables,
        ws, nnOpts, ctx.bc, ctx.transBlendMode);
  }
  if (!reg.hasNn()) {
    return {};
  }
  return chooseTbNnRtMove(gs, curPieceIdx, nextPieceIdx,
                          static_cast<const MappedDasRtTablebase *>(nullptr), reg.nn,
                          *route.moveTables, ws, nnOpts, ctx.bc);
}

inline HttpRouteResult handleStateInfoNnb(const std::map<std::string, std::string> &params,
                                          const uint16_t rows[BOARD_ROWS],
                                          const InspectorContext &ctx) {
  NnbQueryParams q;
  HttpRouteResult errRes;
  if (!parseNnbQueryParams(params, ctx, q, errRes)) {
    return errRes;
  }
  bool ok = true;
  const int wantSummary = parseOptionalIntRange(params, "summary", 0, 1, 1, ok);
  if (!ok) {
    return jsonError(400, "Invalid 'summary' (expected 0 or 1)");
  }
  const int defaultLines = (q.level >= 19) ? UNIFIED_L18_TRANSITION_LINES : 0;
  const int reqLines = parseOptionalIntRange(params, "lines", 0, 999, defaultLines, ok);
  if (!ok) {
    return jsonError(400, "Invalid 'lines' (expected 0..999)");
  }

  const InspectorContext::UnifiedModels uModels = ctx.unifiedModels();
  const RngMode rngMode = ctx.activeNnbRngMode();
  const UnifiedEngineConfig uCfg = ctx.makeUnifiedNnbConfig(q.margin, rngMode, q.allOutPly2TopK,
                                                            q.allOutPly3BeamK1, q.allOutPly3BeamK2);
  const InspectorContext::UnifiedRoute route =
      resolveUnifiedRoute(q.level, reqLines, uModels, uCfg);

  const Board20 board = Board20::fromRows(rows);
  BoardKey key{};
  const bool fitsKey = encodeBoardKey(rows, key, board.topNonEmptyRow);

  float tbRow[NUM_PIECES] = {};
  const bool inTb = ctx.isNnbTbLoaded() && fitsKey && ctx.nnbTb.lookupPiece(key, tbRow);
  float nnRow[NUM_PIECES] = {};
  const bool hasDisplayNn = ctx.isNnbNnLoaded();
  if (hasDisplayNn) {
    ctx.nnbNn.evalNnbAll(rows, nnRow);
  }

  const double eTb = inTb ? expectedValueFromRow(tbRow, rngMode) : 0.0;
  const double eNn = hasDisplayNn ? expectedValueFromRow(nnRow, rngMode) : 0.0;

  std::string json = "{\"board\":\"" + formatBoard200(rows) + "\"";
  json += ",\"playMode\":\"nnb\"";
  json += ",\"valueSemantics\":\"post_lock_v_prev\"";
  json += ",\"level\":" + std::to_string(q.level);
  json += ",\"activeRegime\":\"" + std::string(route.regimeLabel(q.level)) + "\"";
  json += ",\"transBlendAlpha\":0";
  json += ",\"isFh\":false,\"valueUnits\":\"norm_tetris\",\"fhTerminalLines\":0";
  json += ",\"isRt\":false,\"das\":16,\"dasBucket\":0,\"dasBuckets\":1";
  json += ",\"fitsKey\":";
  json += (fitsKey ? "true" : "false");
  json += ",\"inTablebase\":";
  json += (inTb ? "true" : "false");
  json += ",\"holes\":" + std::to_string(countBoardHoles20(rows));
  json += ",\"maxHeight\":" + std::to_string(boardMaxHeight20(rows));
  json += ",\"tbValues\":";
  appendFloatArrayOrNull(json, tbRow, inTb);
  json += ",\"nnValues\":";
  appendFloatArrayOrNull(json, nnRow, hasDisplayNn);
  json += ",\"expectedTb\":" + (inTb ? fmtDouble(eTb) : "null");
  json += ",\"expectedNn\":" + (hasDisplayNn ? fmtDouble(eNn) : "null");
  json += ",\"expectedErr\":" + ((inTb && hasDisplayNn) ? fmtDouble(eNn - eTb) : "null");

  if (wantSummary != 0) {
    const int gravity = getGravity20(q.level);
    const double gamma = ctx.activeNnbGamma();
    const DiscountMode discountMode = ctx.activeNnbDiscountMode();
    const GameState gs = board20ToGameState(board, q.level, reqLines, ctx.bc, ctx.aggro);
    PlacementList pl;
    std::vector<LockPlacement> evalBuf;
    // Cap unbacked 3-ply beam when no NNB TB is loaded so the 7-piece summary never stalls the
    // single-threaded server; compare against 1-ply NN-only (matching handleMovesNnb's isNnBest).
    UnifiedEngineConfig summaryCfg = uCfg;
    if (!ctx.isNnbTbLoaded()) {
      summaryCfg.nnbAllOutPly3BeamK1 = 0;
      summaryCfg.nnbAllOutPly3BeamK2 = 0;
    }
    const HybridNnbOptions20 nn1PlyOpts{};
    const bool hybMatchesNn1Ply = (!ctx.isNnbTbLoaded() && summaryCfg.nnbAllOutPly2TopK == 0);

    json += ",\"pieceSummary\":[";
    for (int c = 0; c < NUM_PIECES; ++c) {
      if (c > 0)
        json.push_back(',');
      const UnifiedMoveResult hybUm =
          chooseUnifiedDasMoveBoard20(board, q.level, reqLines, c, uModels, summaryCfg, pl);
      const TbNnPrecomputeResult &hyb = hybUm.move;
      bool diffNn = false;
      if (hasDisplayNn && !hybMatchesNn1Ply) {
        const HybridNnbChoice20 nnOnly = chooseHybridNnbMove20(
            board, c, gravity, gamma, discountMode, nullptr, &ctx.nnbNn, q.margin, pl, nn1PlyOpts);
        diffNn = hyb.hasMove
                 && nnOnly.hasMove
                 && (hyb.rot != static_cast<int>(nnOnly.move.rot)
                     || hyb.x != static_cast<int>(nnOnly.move.x)
                     || hyb.y != static_cast<int>(nnOnly.move.y));
      }
      const Eval1PlyResult ev =
          chooseEval1PlyMove10Hz(gs, c, ctx.bc, ctx.aggro, /*stationaryLevel=*/true, evalBuf);

      const bool diffEval = hyb.hasMove
                            && ev.hasMove
                            && (hyb.rot != ev.bestMove.rotationIndex
                                || hyb.x != ev.bestMove.x
                                || hyb.y != ev.bestMove.y);

      appendPieceSummaryEntryJson(json, c, hyb.hasMove, hyb.chosenInTb, diffEval, diffNn,
                                  hyb.hasMove, hyb.chosenScore);
    }
    json += "]";
  }

  json += "}";
  return {200, "application/json; charset=utf-8", std::move(json)};
}

inline HttpRouteResult handleStateInfo(const std::map<std::string, std::string> &params,
                                       const InspectorContext &ctx) {
  std::string badKey;
  if (!rejectUnknownParams(params,
                           {"board", "next", "margin", "marginFh", "ply", "level", "lines", "das",
                            "rt", "summary", "playMode", "allOutPly2TopK", "allOutPly3Beam"},
                           badKey)) {
    return jsonError(400, "Unknown query parameter: " + badKey);
  }
  PlayMode playMode = ctx.defaultPlayMode;
  if (!parsePlayModeParam(params, ctx.defaultPlayMode, playMode)) {
    return jsonError(400, "Invalid 'playMode' (expected nb or nnb)");
  }
  HttpRouteResult errRes;
  if (!validatePlayModeParamExclusivity(params, playMode, errRes)) {
    return errRes;
  }
  auto bIt = params.find("board");
  if (bIt == params.end())
    return jsonError(400, "Missing 'board' parameter");
  uint16_t rows[BOARD_ROWS];
  if (!parseBoard200Strict(bIt->second, rows)) {
    return jsonError(400, "Invalid 'board' (expected 200 chars of 0/1 or 'empty')");
  }
  if (playMode == PlayMode::NoNextBox) {
    if (!validateOptionalNnbNextParam(params, errRes)) {
      return errRes;
    }
    return handleStateInfoNnb(params, rows, ctx);
  }
  int nextPiece = -1;
  auto nIt = params.find("next");
  if (nIt != params.end()) {
    if (!parsePieceStrict(nIt->second, nextPiece)) {
      return jsonError(400, "Invalid 'next' piece");
    }
  }
  CommonQueryParams q;
  if (!parseCommonQueryParams(params, ctx, q, errRes)) {
    return errRes;
  }
  bool ok = true;
  const int wantSummary = parseOptionalIntRange(params, "summary", 0, 1, 1, ok);
  if (!ok)
    return jsonError(400, "Invalid 'summary' (expected 0 or 1)");

  const InspectorRegimeView &reg = q.reg;
  const bool useRt = q.useRt;
  const int reqLevel = q.level;
  const int defaultLines = (reqLevel >= 19) ? UNIFIED_L18_TRANSITION_LINES : 0;
  const int reqLines = parseOptionalIntRange(params, "lines", 0, 999, defaultLines, ok);
  if (!ok)
    return jsonError(400, "Invalid 'lines' (expected 0..999)");
  const int reqDas = q.das;
  const int reqRt = q.rt;
  const double margin = q.margin;
  const int ply = q.ply;

  const InspectorContext::UnifiedModels uModels = ctx.unifiedModels();
  const UnifiedEngineConfig uCfg = ctx.makeUnifiedConfig(reqDas, reqRt, margin, q.marginFh, ply,
                                                         reg.rngMode(), /*stationaryAfter=*/true,
                                                         /*capUnbacked=*/true);
  const InspectorContext::UnifiedRoute route =
      resolveUnifiedRoute(reqLevel, reqLines, uModels, uCfg);
  const bool useFh = route.isFh();
  const bool useBlend = route.isBlend();
  const double blendAlpha = route.blendAlpha;
  const InspectorRegimeView reg19 = ctx.l19Regime();
  const TinyDasNet *effFhNn = useFh ? reg.effectiveFhNn() : nullptr;
  const MappedFhDasTablebase *termFhPtr = route.terminalFhTb;
  const double effFhMargin = route.effectiveMargin;

  const Board20 board = Board20::fromRows(rows);
  BoardKey key{};
  const bool fitsKey = encodeBoardKey(rows, key, board.topNonEmptyRow);
  const int K = route.dasBuckets;
  const int dasBucket = useRt ? dasChargeToBucket(reqDas, K) : 0;
  const RngMode rngMode = reg.rngMode();

  detail::FhRuntimeNnScaler<MappedFhDasTablebase> fhSc;
  if (useFh && effFhNn != nullptr) {
    fhSc.init(reg.fhTb, termFhPtr, effFhNn, K, rngMode, reg.emptyBoardValue(), effFhMargin,
              reqLines);
  }

  float tbRow[NUM_PIECES] = {};
  bool inTb = false;
  if (useFh) {
    if (fitsKey) {
      float rtRaw[MAX_RT_VALUES_PER_BOARD] = {};
      if (reg.fhTb->lookupSlice(reqLines, key, rtRaw)) {
        inTb = true;
        for (int c = 0; c < NUM_PIECES; ++c) {
          tbRow[c] = rtRaw[rtValueIndex(c, dasBucket, K)];
        }
      }
    }
  } else if (useRt && reg.hasRtTb() && fitsKey) {
    float rtRaw[MAX_RT_VALUES_PER_BOARD] = {};
    if (reg.rtTb->lookup(key, rtRaw)) {
      if (useBlend) {
        float rtRaw19[MAX_RT_VALUES_PER_BOARD] = {};
        if (reg19.hasRtTb() && reg19.rtTb->lookup(key, rtRaw19)) {
          inTb = true;
          const double wA = 1.0 - blendAlpha;
          for (int c = 0; c < NUM_PIECES; ++c) {
            const int o = rtValueIndex(c, dasBucket, K);
            tbRow[c] = static_cast<float>(wA * static_cast<double>(rtRaw[o])
                                          + blendAlpha * static_cast<double>(rtRaw19[o]));
          }
        }
      } else {
        inTb = true;
        for (int c = 0; c < NUM_PIECES; ++c) {
          tbRow[c] = rtRaw[rtValueIndex(c, dasBucket, K)];
        }
      }
    }
  } else if (!useRt && reg.hasV3Tb() && fitsKey && reg.tb->lookup(key, tbRow)) {
    inTb = true;
  }

  float nnRow[NUM_PIECES] = {};
  const bool hasDisplayNn =
      useFh ? (effFhNn != nullptr && nnSupportsDasBuckets(*effFhNn, K) && fhSc.nnUnitScale > 0.0)
            : (useBlend ? (reg.hasNn() && reg19.hasNn()) : reg.hasNn());
  if (hasDisplayNn) {
    if (useFh) {
      float nnRaw[MAX_RT_VALUES_PER_BOARD] = {};
      evalNnRtRow(*effFhNn, rows, K, nnRaw, fhSc.horizonAt(reqLines));
      for (int c = 0; c < NUM_PIECES; ++c) {
        nnRow[c] = static_cast<float>(
            fhSc.toPtsAllOut(reqLines, static_cast<double>(nnRaw[rtValueIndex(c, dasBucket, K)])));
      }
    } else if (useRt) {
      float nnRaw[MAX_RT_VALUES_PER_BOARD] = {};
      evalNnRtRow(*reg.nn, rows, K, nnRaw);
      if (useBlend) {
        float nnRaw19[MAX_RT_VALUES_PER_BOARD] = {};
        evalNnRtRow(*reg19.nn, rows, K, nnRaw19);
        const double wA = 1.0 - blendAlpha;
        for (int c = 0; c < NUM_PIECES; ++c) {
          const int o = rtValueIndex(c, dasBucket, K);
          nnRow[c] = static_cast<float>(wA * static_cast<double>(nnRaw[o])
                                        + blendAlpha * static_cast<double>(nnRaw19[o]));
        }
      } else {
        for (int c = 0; c < NUM_PIECES; ++c) {
          nnRow[c] = nnRaw[rtValueIndex(c, dasBucket, K)];
        }
      }
    } else {
      reg.nn->evalAll(rows, nnRow);
    }
  }

  const double eTb = inTb ? expectedValueFromRow(tbRow, rngMode) : 0.0;
  const double eNn = hasDisplayNn ? expectedValueFromRow(nnRow, rngMode) : 0.0;

  std::string json = "{\"board\":\"" + formatBoard200(rows) + "\"";
  json += ",\"playMode\":\"nb\"";
  json += ",\"inputSpeed\":\"" + std::string(inputSpeedName(ctx.inputSpeed)) + "\"";
  json += ",\"valueSemantics\":\"pre_move_v_cur\"";
  json += ",\"level\":" + std::to_string(reqLevel);
  json += ",\"activeRegime\":\"" + std::string(route.regimeLabel(reqLevel)) + "\"";
  json += ",\"transBlendAlpha\":" + fmtDouble(blendAlpha);
  json += ",\"isFh\":";
  json += (useFh ? "true" : "false");
  json += ",\"valueUnits\":\"";
  json += (useFh ? "nes_points" : "norm_tetris");
  json += "\",\"fhTerminalLines\":" + std::to_string(useFh ? reg.fhTb->terminalLines() : 0);
  json += ",\"isRt\":";
  json += (useRt ? "true" : "false");
  json += ",\"das\":" + std::to_string(reqDas);
  json += ",\"dasBucket\":" + std::to_string(dasBucket);
  json += ",\"dasBuckets\":" + std::to_string(K);
  json += ",\"fitsKey\":";
  json += (fitsKey ? "true" : "false");
  json += ",\"inTablebase\":";
  json += (inTb ? "true" : "false");
  json += ",\"holes\":" + std::to_string(countBoardHoles20(rows));
  json += ",\"maxHeight\":" + std::to_string(boardMaxHeight20(rows));
  json += ",\"tbValues\":";
  appendFloatArrayOrNull(json, tbRow, inTb);
  json += ",\"nnValues\":";
  appendFloatArrayOrNull(json, nnRow, hasDisplayNn);
  json += ",\"expectedTb\":" + (inTb ? fmtDouble(eTb) : "null");
  json += ",\"expectedNn\":" + (hasDisplayNn ? fmtDouble(eNn) : "null");
  json += ",\"expectedErr\":" + ((inTb && hasDisplayNn) ? fmtDouble(eNn - eTb) : "null");

  // If nextPiece is provided and summary=1, report per-current-piece top-move agreement summary.
  if (nextPiece >= 0 && wantSummary != 0) {
    const int gravity = getGravity20(reqLevel);
    const double gamma = reg.gamma();
    const DiscountMode discountMode = reg.discountMode();
    const GameState gs = board20ToGameState(board, reqLevel, reqLines, ctx.bc, ctx.aggro);
    std::vector<LockPlacement> m1, m2;
    const NnSearchConfig20 outCfg{ply, NN_DEFAULT_3PLY_TOPK, OutPly3Trigger::AllOut};

    json += ",\"pieceSummary\":[";
    if (useRt) {
      RtDecisionWorkspace &ws = ctx.workspace();
      TbNnPrecomputeOptions nnOpts;
      nnOpts.dasCharge = reqDas;
      nnOpts.reactionTime = reqRt;
      nnOpts.gamma = gamma;
      nnOpts.discountMode = discountMode;
      nnOpts.outMargin = effFhMargin;
      nnOpts.outCfg = outCfg;
      // Cap NN-only RT comparisons at 2-ply so summary=1 never triggers un-prescreened 3-ply
      // across all 7 pieces on the single-threaded inspector server.
      nnOpts.outCfg.ply = std::min(ply, 2);
      nnOpts.rngMode = rngMode;
      nnOpts.aggro = ctx.aggro;
      nnOpts.stationaryLevel = true;

      for (int c = 0; c < NUM_PIECES; ++c) {
        if (c > 0)
          json.push_back(',');
        const UnifiedMoveResult hybUm =
            chooseUnifiedDasMove(gs, c, nextPiece, uModels, uCfg, &ws, ctx.bc);
        const TbNnPrecomputeResult &hyb = hybUm.move;
        const TbNnPrecomputeResult nnOnly =
            chooseInspectorNnOnlyRtMove(gs, c, nextPiece, route, reg, reg19, ws, nnOpts, ctx);
        const Eval2PlyResult ev =
            chooseEval2PlyMove(gs, c, nextPiece, ctx.bc, ctx.aggro, true, m1, m2);

        const bool diffEval = hyb.hasMove
                              && ev.hasMove
                              && (hyb.rot != ev.bestMove.rotationIndex
                                  || hyb.x != ev.bestMove.x
                                  || hyb.y != ev.bestMove.y);
        const bool diffNn = hyb.hasMove
                            && nnOnly.hasMove
                            && (hyb.rot != nnOnly.rot || hyb.x != nnOnly.x || hyb.y != nnOnly.y);

        appendPieceSummaryEntryJson(json, c, hyb.hasMove, hyb.chosenInTb, diffEval, diffNn, false,
                                    0.0);
      }
    } else {
      for (int c = 0; c < NUM_PIECES; ++c) {
        if (c > 0)
          json.push_back(',');
        const HybridMoveChoice20 hyb = chooseHybridMove20(
            board, c, nextPiece, gravity, gamma, reg.hasV3Tb() ? reg.tb : nullptr,
            reg.hasNn() ? reg.nn : nullptr, margin, rngMode, outCfg, discountMode, ctx.inputSpeed);
        const HybridMoveChoice20 nnOnly =
            reg.hasNn()
                ? chooseHybridMove20(board, c, nextPiece, gravity, gamma,
                                     static_cast<const MappedDasTablebase *>(nullptr), reg.nn,
                                     margin, rngMode, outCfg, discountMode, ctx.inputSpeed)
                : HybridMoveChoice20{};
        const Eval2PlyResult ev =
            chooseEval2PlyMove(gs, c, nextPiece, ctx.bc, ctx.aggro, true, m1, m2);

        const bool diffEval = hyb.found
                              && ev.hasMove
                              && (hyb.placement.rot != ev.bestMove.rotationIndex
                                  || hyb.placement.x != ev.bestMove.x
                                  || hyb.placement.y != ev.bestMove.y);
        const bool diffNn = hyb.found
                            && nnOnly.found
                            && (hyb.placement.rot != nnOnly.placement.rot
                                || hyb.placement.x != nnOnly.placement.x
                                || hyb.placement.y != nnOnly.placement.y);

        appendPieceSummaryEntryJson(json, c, hyb.found, hyb.chosenInTb, diffEval, diffNn, hyb.found,
                                    hyb.score);
      }
    }
    json += "]";
  }

  json += "}";
  return {200, "application/json; charset=utf-8", std::move(json)};
}

inline HttpRouteResult handleMovesRt(const Board20 &board, const uint16_t rows[BOARD_ROWS],
                                     int curPiece, int nextPiece, int reqLevel, int reqLines,
                                     int reqDas, int reqRt, double margin, double marginFh, int ply,
                                     bool fast, const InspectorRegimeView &reg,
                                     const InspectorContext &ctx) {
  const InspectorContext::UnifiedModels uModels = ctx.unifiedModels();
  const UnifiedEngineConfig uCfg = ctx.makeUnifiedConfig(
      reqDas, reqRt, margin, marginFh, ply, reg.rngMode(), /*stationaryAfter=*/!ctx.dualRegime,
      /*capUnbacked=*/true);
  const InspectorContext::UnifiedRoute route =
      resolveUnifiedRoute(reqLevel, reqLines, uModels, uCfg);
  const DasRtMoveTables *tables = route.moveTables;
  if (tables == nullptr) {
    return jsonError(500, "RT move tables unavailable for requested level");
  }
  const bool useFh = route.isFh();
  const bool useBlend = route.isBlend();
  const double blendAlpha = route.blendAlpha;
  const InspectorRegimeView reg19 = ctx.l19Regime();
  const DasRtMoveTables *l19Tables = route.l19MoveTables;
  if (useBlend && l19Tables == nullptr) {
    return jsonError(500, "Level 19 RT move tables unavailable for transition blend");
  }
  const TinyDasNet *effFhNn = useFh ? reg.effectiveFhNn() : nullptr;
  const MappedFhDasTablebase *termFhPtr = route.terminalFhTb;
  const double effFhMargin = route.effectiveMargin;

  // Match the exact DAS bucket stride K resolved for this route.
  const int K = route.dasBuckets;
  const double gamma = reg.gamma();
  const DiscountMode discountMode = reg.discountMode();
  const StepDiscountTable20 disc = StepDiscountTable20::make(gamma, discountMode);
  const StepDiscountTable20 disc19 =
      useBlend ? StepDiscountTable20::make(reg19.gamma(), reg19.discountMode()) : disc;
  const RngMode rngMode = reg.rngMode();
  const GameState parentGs = board20ToGameState(board, reqLevel, reqLines, ctx.bc, ctx.aggro);

  RtDecisionWorkspace &ws = ctx.workspace();
  const UnifiedMoveResult hybUm =
      chooseUnifiedDasMove(parentGs, curPiece, nextPiece, uModels, uCfg, &ws, ctx.bc);
  const TbNnPrecomputeResult &hybBest = hybUm.move;

  const int nCells = hybBest.hasMove ? ws.numCells() : 0;

  // The ply-1 RT search (single-regime or blended) leaves `ws` populated with cells and Q values,
  // so we recover the committed reaction-time phantom (or early-lock status) and all per-next-piece
  // adjustment targets directly from `ws` with zero extra search work.
  bool hybHasPhantom = false;
  bool hybEarlyLock = false;
  DasStartState hybPhantom{};
  struct AdjBranch {
    int cellIdx = -1;
    uint8_t nextMask = 0U;
  };
  std::vector<AdjBranch> adjBranches;
  if (hybBest.hasMove && reqRt > 0) {
    const auto transProb = detail::buildTransitionProbMatrix(rngMode);
    const RtDecisionWorkspace::Choice ch =
        ws.chooseActionRuntime(0, K, transProb[static_cast<size_t>(curPiece)]);
    if (ch.any) {
      if (ch.isEarly) {
        hybEarlyLock = true;
      } else if (ch.index >= 0 && ch.index < ws.result(0).numAdjStates) {
        hybPhantom = ws.result(0).adjStates[ch.index];
        hybHasPhantom = true;
        for (int n = 0; n < NUM_PIECES; ++n) {
          const int cid = ch.cellForNext[n];
          if (cid < 0 || cid >= nCells)
            continue;
          bool merged = false;
          for (AdjBranch &br : adjBranches) {
            if (br.cellIdx == cid) {
              br.nextMask = static_cast<uint8_t>(br.nextMask | (1U << n));
              merged = true;
              break;
            }
          }
          if (!merged) {
            adjBranches.push_back({cid, static_cast<uint8_t>(1U << n)});
          }
        }
      }
    }
  }

  BoardKey curBoardKey{};
  const bool curFitsKey = encodeBoardKey(rows, curBoardKey, board.topNonEmptyRow);
  bool curInTb = false;
  if (useFh) {
    curInTb = curFitsKey && reg.fhTb->contains(curBoardKey);
  } else if (reg.hasRtTb() && curFitsKey) {
    const bool in18 = (reg.rtTb->findIndex(curBoardKey) != MappedDasRtTablebase::NOT_FOUND);
    if (useBlend) {
      curInTb = in18
                && reg19.hasRtTb()
                && (reg19.rtTb->findIndex(curBoardKey) != MappedDasRtTablebase::NOT_FOUND);
    } else {
      curInTb = in18;
    }
  }

  // Recover each reachable cell's best ending DAS charge from ws.result(0).
  std::vector<int> cellBestDas(static_cast<size_t>(nCells), 0);
  if (nCells > 0) {
    const DasRtSearchResult &sr = ws.result(0);
    for (int e = 0; e < sr.numEarlyMoves; ++e) {
      const int cl = ws.localCellOf(0, sr.earlyMoves[e].cellIdx);
      if (cl >= 0 && cl < nCells) {
        cellBestDas[static_cast<size_t>(cl)] = std::max(
            cellBestDas[static_cast<size_t>(cl)], static_cast<int>(sr.earlyMoves[e].dasAfter));
      }
    }
    const int totalAdj = sr.adjMoveOffset[sr.numAdjStates];
    for (int e = 0; e < totalAdj; ++e) {
      const int cl = ws.localCellOf(0, sr.adjEdges[e].cellIdx);
      if (cl >= 0 && cl < nCells) {
        cellBestDas[static_cast<size_t>(cl)] = std::max(cellBestDas[static_cast<size_t>(cl)],
                                                        static_cast<int>(sr.adjEdges[e].dasAfter));
      }
    }
  }

  struct RtMoveView {
    int rot = 0;
    int x = 0;
    int y = 0;
    int afterDas = 0;
    uint8_t lc = 0;
    uint16_t afterRows[BOARD_ROWS] = {};
    bool fitsKey = false;
    bool inTb18 = false;
    bool inTb19 = false;
    bool inTb = false;
    bool isHybBest = false;
    bool ply2ReenteredTb = false;
    bool hasPly2Preview = false;
    CompactPlacement ply2Move{};
    uint8_t ply2Lc = 0;
    bool ply2InTb = false;
    double tbQ = 0.0;
    double hybridQ = 0.0;
    double nnQ1 = 0.0;
    double nnQ2 = 0.0;
    detail::Ply2HybridEval20 ply2{};
    detail::Ply2HybridEval20 ply2L19{};
    Eval2PlyMoveInfo evalInfo{};
  };

  detail::FhRuntimeNnScaler<MappedFhDasTablebase> fhSc;
  if (useFh && !fast) {
    fhSc.init(reg.fhTb, termFhPtr, effFhNn, K, rngMode, reg.emptyBoardValue(), effFhMargin,
              reqLines);
  }

  std::vector<RtMoveView> views(static_cast<size_t>(nCells));
  bool anyInTb18 = false;
  bool anyInTb19 = false;
  bool anyInTb = false;
  for (int i = 0; i < nCells; ++i) {
    auto &mv = views[static_cast<size_t>(i)];
    const RtDecisionWorkspace::Cell &cl = ws.cell(i);
    mv.rot = static_cast<int>(cl.rot);
    mv.x = static_cast<int>(cl.x);
    mv.y = static_cast<int>(cl.y);
    mv.isHybBest =
        hybBest.hasMove && mv.rot == hybBest.rot && mv.x == hybBest.x && mv.y == hybBest.y;
    mv.afterDas = mv.isHybBest ? hybBest.dasChargeAfter : cellBestDas[static_cast<size_t>(i)];
    mv.lc = applyPlacement20(board, curPiece, mv.rot, mv.x, mv.y, mv.afterRows);
    const int kb = dasChargeToBucket(mv.afterDas, K);
    if (fast) {
      // Autoplay only consumes the winning move's chosenInTb flag, avoiding redundant mmap lookups.
      mv.inTb = mv.isHybBest ? hybBest.chosenInTb : false;
      if (mv.inTb) {
        anyInTb = true;
      }
    } else {
      const int sr =
          (mv.lc == 0) ? std::max(0, std::min(static_cast<int>(board.topNonEmptyRow), mv.y)) : 0;
      BoardKey ak{};
      mv.fitsKey = encodeBoardKey(mv.afterRows, ak, sr);
      if (useFh) {
        const int nl = reqLines + static_cast<int>(mv.lc);
        float tbRow[MAX_RT_VALUES_PER_BOARD] = {};
        bool exactTerm = false;
        if (fhSc.lookupExact(nl, mv.fitsKey, ak, tbRow, exactTerm)) {
          mv.inTb18 = true;
          mv.inTb = true;
          anyInTb18 = true;
          anyInTb = true;
          const double cont =
              exactTerm ? 0.0 : static_cast<double>(tbRow[rtValueIndex(nextPiece, kb, K)]);
          mv.tbQ = fhRewardAtLines18Start(reqLines, mv.lc) + cont;
        }
      } else {
        const double rew = REWARD_NORM_TETRIS[mv.lc];
        double q18 = 0.0;
        if (reg.hasRtTb() && mv.fitsKey) {
          float tbRow[MAX_RT_VALUES_PER_BOARD] = {};
          if (reg.rtTb->lookup(ak, tbRow)) {
            mv.inTb18 = true;
            anyInTb18 = true;
            q18 = rew + disc.f[mv.lc] * static_cast<double>(tbRow[rtValueIndex(nextPiece, kb, K)]);
          }
        }
        if (useBlend) {
          double q19 = 0.0;
          if (reg19.hasRtTb() && mv.fitsKey) {
            float tbRow19[MAX_RT_VALUES_PER_BOARD] = {};
            if (reg19.rtTb->lookup(ak, tbRow19)) {
              mv.inTb19 = true;
              anyInTb19 = true;
              q19 =
                  rew
                  + disc19.f[mv.lc] * static_cast<double>(tbRow19[rtValueIndex(nextPiece, kb, K)]);
            }
          }
          if (mv.inTb18 && mv.inTb19) {
            mv.inTb = true;
            anyInTb = true;
            mv.tbQ = (1.0 - blendAlpha) * q18 + blendAlpha * q19;
          }
        } else if (mv.inTb18) {
          mv.inTb = true;
          anyInTb = true;
          mv.tbQ = q18;
        }
      }
    }
    mv.hybridQ = ws.q(i)[rtValueIndex(nextPiece, kb, K)];
  }

  bool anyTbGrounded18 = anyInTb18;
  bool anyTbGrounded19 = anyInTb19;
  if (!fast && ply >= 2 && nCells > 0) {
    DasMoveList pl2;
    for (int i = 0; i < nCells; ++i) {
      auto &mv = views[static_cast<size_t>(i)];
      const int kb = dasChargeToBucket(mv.afterDas, K);
      const bool need18 = !mv.inTb18;
      const bool need19 = useBlend && !mv.inTb19;
      if (!need18 && !need19) {
        continue;
      }
      const Board20 bAfter = Board20::fromRows(mv.afterRows);
      if (need18) {
        detail::Ply2HybridEval20 p2Arr[MAX_DAS_BUCKETS];
        if (useFh) {
          const int nl = reqLines + static_cast<int>(mv.lc);
          detail::bestReplyHybrid2PlyFhRtMultiBucket20(
              bAfter, nextPiece, static_cast<uint8_t>(1U << kb), K, nl, *tables, effFhNn, fhSc,
              rngMode, pl2, anyTbGrounded18, p2Arr);
        } else {
          detail::bestReplyHybrid2PlyRtMultiBucket20(
              bAfter, nextPiece, static_cast<uint8_t>(1U << kb), K, *tables, disc,
              reg.hasRtTb() ? reg.rtTb : nullptr, reg.hasNn() ? reg.nn : nullptr, margin, rngMode,
              pl2, anyTbGrounded18, p2Arr);
        }
        mv.ply2 = p2Arr[kb];
        if (mv.ply2.anyInTb) {
          anyTbGrounded18 = true;
        }
      }
      if (need19) {
        detail::Ply2HybridEval20 p2Arr19[MAX_DAS_BUCKETS];
        detail::bestReplyHybrid2PlyRtMultiBucket20(
            bAfter, nextPiece, static_cast<uint8_t>(1U << kb), K, *l19Tables, disc19,
            reg19.hasRtTb() ? reg19.rtTb : nullptr, reg19.hasNn() ? reg19.nn : nullptr, margin,
            rngMode, pl2, anyTbGrounded19, p2Arr19);
        mv.ply2L19 = p2Arr19[kb];
        if (mv.ply2L19.anyInTb) {
          anyTbGrounded19 = true;
        }
      }
    }
  }

  std::vector<LockPlacement> m2Buf;
  if (!fast)
    m2Buf.reserve(64);
  DasMoveList nnPl2;
  const bool includeMoveNn =
      !fast
      && (useFh
              ? (effFhNn != nullptr && nnSupportsDasBuckets(*effFhNn, K) && fhSc.nnUnitScale > 0.0)
              : (useBlend ? (reg.hasNn() && reg19.hasNn()) : reg.hasNn()));
  int bestNnIdx = -1, bestEvalIdx = -1;
  double bestNnQ = -std::numeric_limits<double>::infinity();
  double bestEvalQ = -std::numeric_limits<double>::infinity();

  for (int i = 0; i < nCells; ++i) {
    auto &mv = views[static_cast<size_t>(i)];
    const int kb = dasChargeToBucket(mv.afterDas, K);
    const double rew = REWARD_NORM_TETRIS[mv.lc];
    if (!mv.inTb && !fast && ply >= 2) {
      if (useBlend) {
        const bool re18 = mv.inTb18 || (anyTbGrounded18 && mv.ply2.bestGroundedFromTb);
        const bool re19 = mv.inTb19 || (anyTbGrounded19 && mv.ply2L19.bestGroundedFromTb);
        mv.ply2ReenteredTb = re18 && re19;
        // Preview the ply-2 reply from whichever regime stepped out of TB (or the dominant blend
        // side when both stepped out).
        const bool showL19 = mv.inTb18 ? true : (mv.inTb19 ? false : (blendAlpha >= 0.5));
        const detail::Ply2HybridEval20 &src = showL19 ? mv.ply2L19 : mv.ply2;
        const bool srcGrounded = showL19 ? anyTbGrounded19 : anyTbGrounded18;
        if (src.hasMove) {
          mv.hasPly2Preview = true;
          mv.ply2Move = srcGrounded ? src.bestGroundedMove : src.bestAllOutMove;
          mv.ply2Lc = srcGrounded ? src.bestGroundedLc : src.bestAllOutLc;
          mv.ply2InTb = srcGrounded && src.bestGroundedFromTb;
        }
      } else {
        mv.ply2ReenteredTb = anyTbGrounded18 && mv.ply2.bestGroundedFromTb;
        if (mv.ply2.hasMove) {
          mv.hasPly2Preview = true;
          mv.ply2Move = anyTbGrounded18 ? mv.ply2.bestGroundedMove : mv.ply2.bestAllOutMove;
          mv.ply2Lc = anyTbGrounded18 ? mv.ply2.bestGroundedLc : mv.ply2.bestAllOutLc;
          mv.ply2InTb = anyTbGrounded18 && mv.ply2.bestGroundedFromTb;
        }
      }
    }
    if (includeMoveNn) {
      const Board20 bAfter = Board20::fromRows(mv.afterRows);
      const bool canSpawn =
          !collides20(bAfter, nextPiece, SPAWN_COL, PIECES_20[nextPiece].initialY, 0);
      if (useFh) {
        const double fhRew = fhRewardAtLines18Start(reqLines, mv.lc);
        const int nl = reqLines + static_cast<int>(mv.lc);
        const double nn1Pts =
            (!fhSc.isPastHorizon(nl) && canSpawn)
                ? fhSc.toPtsAllOut(
                      nl, static_cast<double>(evalNnPieceBucket(*effFhNn, mv.afterRows, nextPiece,
                                                                kb, K, fhSc.horizonAt(nl))))
                : 0.0;
        const double nn2Pts =
            fhSc.isPastHorizon(nl)
                ? 0.0
                : detail::bestReplyNn2PlyFhRt20(bAfter, nextPiece, kb, K, nl, *tables, *effFhNn,
                                                fhSc, rngMode, nnPl2);
        mv.nnQ1 = fhRew + nn1Pts;
        mv.nnQ2 = fhRew + nn2Pts;
      } else {
        const double nn1A = canSpawn ? std::max(0.0, static_cast<double>(evalNnPieceBucket(
                                                         *reg.nn, mv.afterRows, nextPiece, kb, K)))
                                     : 0.0;
        const double nnQ1A = rew + disc.f[mv.lc] * nn1A;
        const double nnQ2A = rew
                             + disc.f[mv.lc]
                                   * detail::bestReplyNn2PlyRt20(bAfter, nextPiece, kb, K, *tables,
                                                                 disc, *reg.nn, rngMode, nnPl2);
        if (useBlend) {
          const double nn1B = canSpawn
                                  ? std::max(0.0, static_cast<double>(evalNnPieceBucket(
                                                      *reg19.nn, mv.afterRows, nextPiece, kb, K)))
                                  : 0.0;
          const double nnQ1B = rew + disc19.f[mv.lc] * nn1B;
          const double nnQ2B =
              rew
              + disc19.f[mv.lc]
                    * detail::bestReplyNn2PlyRt20(bAfter, nextPiece, kb, K, *l19Tables, disc19,
                                                  *reg19.nn, rngMode, nnPl2);
          const double wA = 1.0 - blendAlpha;
          mv.nnQ1 = wA * nnQ1A + blendAlpha * nnQ1B;
          mv.nnQ2 = wA * nnQ2A + blendAlpha * nnQ2B;
        } else {
          mv.nnQ1 = nnQ1A;
          mv.nnQ2 = nnQ2A;
        }
      }
      const double chosenNnQ = (ply >= 2) ? mv.nnQ2 : mv.nnQ1;
      if (bestNnIdx < 0 || chosenNnQ > bestNnQ) {
        bestNnQ = chosenNnQ;
        bestNnIdx = i;
      }
    }
    if (!fast) {
      mv.evalInfo = eval2PlyForAfterBoard(parentGs, Board20::fromRows(mv.afterRows), mv.lc,
                                          nextPiece, ctx, m2Buf);
      if (bestEvalIdx < 0 || mv.evalInfo.score > bestEvalQ) {
        bestEvalQ = mv.evalInfo.score;
        bestEvalIdx = i;
      }
    }
  }

  std::string json;
  json.reserve(640 + static_cast<size_t>(nCells) * 440);
  json += "{\"board\":\"" + formatBoard200(rows) + "\"";
  json += ",\"playMode\":\"nb\"";
  json += ",\"inputSpeed\":\"" + std::string(inputSpeedName(ctx.inputSpeed)) + "\"";
  json += ",\"piece\":" + std::to_string(curPiece);
  json += ",\"pieceChar\":\"";
  json.push_back(PIECE_CHARS[curPiece]);
  json += "\",\"next\":" + std::to_string(nextPiece);
  json += ",\"nextChar\":\"";
  json.push_back(PIECE_CHARS[nextPiece]);
  json += "\",\"level\":" + std::to_string(reqLevel);
  json += ",\"activeRegime\":\"" + std::string(route.regimeLabel(reqLevel)) + "\"";
  json += ",\"transBlendAlpha\":" + fmtDouble(blendAlpha);
  json += ",\"isFh\":";
  json += (useFh ? "true" : "false");
  json += ",\"valueUnits\":\"";
  json += (useFh ? "nes_points" : "norm_tetris");
  json += "\",\"fhTerminalLines\":" + std::to_string(useFh ? reg.fhTb->terminalLines() : 0);
  json += ",\"isRt\":true";
  json += ",\"rt\":" + std::to_string(reqRt);
  json += ",\"das\":" + std::to_string(reqDas);
  json += ",\"dasBucket\":" + std::to_string(dasChargeToBucket(reqDas, K));
  json += ",\"dasBuckets\":" + std::to_string(K);
  json += ",\"hybChosenInTb\":";
  json += (hybBest.chosenInTb ? "true" : "false");
  json += ",\"hybUsedAllOut\":";
  json += (hybBest.usedAllOutFallback ? "true" : "false");
  json += ",\"hybUsedPly3\":";
  json += (hybBest.usedPly3 ? "true" : "false");
  json += ",\"hybDasAfter\":" + std::to_string(hybBest.hasMove ? hybBest.dasChargeAfter : reqDas);
  json += ",\"hybEarlyLock\":";
  json += (hybEarlyLock ? "true" : "false");
  json += ",\"hybPhantom\":";
  if (hybHasPhantom) {
    const bool adjusted = (static_cast<int>(hybPhantom.rot) != hybBest.rot
                           || static_cast<int>(hybPhantom.x) != hybBest.x);
    json += "{\"rot\":" + std::to_string(hybPhantom.rot);
    json += ",\"x\":" + std::to_string(hybPhantom.x);
    json += ",\"y\":" + std::to_string(hybPhantom.y);
    json += ",\"frame\":" + std::to_string(hybPhantom.frame);
    json += ",\"das\":" + std::to_string(hybPhantom.dasCharge);
    json += ",\"adjusted\":";
    json += (adjusted ? "true" : "false");
    json += ",\"cells\":";
    appendPlacementCellsJson(json, curPiece, static_cast<int>(hybPhantom.rot),
                             static_cast<int>(hybPhantom.x), static_cast<int>(hybPhantom.y));
    json += "}";
  } else {
    json += "null";
  }
  json += ",\"hybAdjTargets\":[";
  for (size_t bi = 0; bi < adjBranches.size(); ++bi) {
    if (bi > 0)
      json.push_back(',');
    const AdjBranch &br = adjBranches[bi];
    const RtDecisionWorkspace::Cell &cl = ws.cell(br.cellIdx);
    const bool isActual = ((br.nextMask >> nextPiece) & 1U) != 0U;
    json += "{\"rot\":" + std::to_string(cl.rot);
    json += ",\"x\":" + std::to_string(cl.x);
    json += ",\"y\":" + std::to_string(cl.y);
    json += ",\"isActualNext\":";
    json += (isActual ? "true" : "false");
    json += ",\"nextPieces\":[";
    bool firstN = true;
    for (int n = 0; n < NUM_PIECES; ++n) {
      if (((br.nextMask >> n) & 1U) == 0U)
        continue;
      if (!firstN)
        json.push_back(',');
      firstN = false;
      json.push_back('"');
      json.push_back(PIECE_CHARS[n]);
      json.push_back('"');
    }
    json += "],\"cells\":";
    appendPlacementCellsJson(json, curPiece, static_cast<int>(cl.rot), static_cast<int>(cl.x),
                             static_cast<int>(cl.y));
    json += "}";
  }
  json += "]";
  json += ",\"boardMaxHeight\":" + std::to_string(boardMaxHeight20(rows));
  json += ",\"boardHoles\":" + std::to_string(countBoardHoles20(rows));
  json += ",\"boardFitsKey\":";
  json += (curFitsKey ? "true" : "false");
  json += ",\"boardInTb\":";
  json += (curInTb ? "true" : "false");
  json += ",\"anyInTb\":";
  json += (anyInTb ? "true" : "false");
  json += ",\"moves\":[";

  for (int i = 0; i < nCells; ++i) {
    if (i > 0)
      json.push_back(',');
    const auto &mv = views[static_cast<size_t>(i)];
    MoveJsonFields f;
    f.index = i;
    f.curPiece = curPiece;
    f.nextPiece = nextPiece;
    f.rot = mv.rot;
    f.x = mv.x;
    f.y = mv.y;
    f.tuckInput = '.';
    f.includeAfterDas = true;
    f.afterDas = mv.afterDas;
    f.lc = mv.lc;
    f.afterRows = mv.afterRows;
    f.fitsKey = mv.fitsKey;
    f.inTb = mv.inTb;
    f.ply2ReenteredTb = mv.ply2ReenteredTb;
    f.includePly2Move = mv.hasPly2Preview;
    if (f.includePly2Move) {
      f.p2 = mv.ply2Move;
      f.lc2 = mv.ply2Lc;
      f.inTb2 = mv.ply2InTb;
      f.p2TuckInput = '.';
    }
    f.includeEvalPly2 = (!fast && mv.evalInfo.hasMove);
    f.evalInfo = &mv.evalInfo;
    f.tbQ = mv.tbQ;
    f.hybridQ = mv.hybridQ;
    f.includeNn = includeMoveNn;
    f.nnQ1 = mv.nnQ1;
    f.nnQ2 = mv.nnQ2;
    f.includeEvalQ = !fast;
    f.evalQ = mv.evalInfo.score;
    f.isHybridBest = mv.isHybBest;
    f.isNnBest = (!fast && i == bestNnIdx);
    f.isEvalBest = (!fast && i == bestEvalIdx);
    appendMoveEntryJson(json, f);
  }
  json += "]}";
  return {200, "application/json; charset=utf-8", std::move(json)};
}

inline HttpRouteResult handleMovesNnb(const std::map<std::string, std::string> &params,
                                      const Board20 &board, const uint16_t rows[BOARD_ROWS],
                                      int curPiece, const InspectorContext &ctx) {
  NnbQueryParams q;
  HttpRouteResult errRes;
  if (!parseNnbQueryParams(params, ctx, q, errRes)) {
    return errRes;
  }
  bool ok = true;
  const int defaultLines = (q.level >= 19) ? UNIFIED_L18_TRANSITION_LINES : 0;
  const int reqLines = parseOptionalIntRange(params, "lines", 0, 999, defaultLines, ok);
  if (!ok)
    return jsonError(400, "Invalid 'lines' (expected 0..999)");
  const int fastFlag = parseOptionalIntRange(params, "fast", 0, 1, 0, ok);
  if (!ok)
    return jsonError(400, "Invalid 'fast' (expected 0 or 1)");
  const bool fast = (fastFlag != 0);

  const InspectorContext::UnifiedModels uModels = ctx.unifiedModels();
  const RngMode rngMode = ctx.activeNnbRngMode();
  const UnifiedEngineConfig uCfg = ctx.makeUnifiedNnbConfig(q.margin, rngMode, q.allOutPly2TopK,
                                                            q.allOutPly3BeamK1, q.allOutPly3BeamK2);
  const InspectorContext::UnifiedRoute route =
      resolveUnifiedRoute(q.level, reqLines, uModels, uCfg);

  PlacementList pl;
  std::vector<ScoredNnbMove20> scored;
  const UnifiedMoveResult hybUm =
      chooseUnifiedDasMoveBoard20(board, q.level, reqLines, curPiece, uModels, uCfg, pl, &scored);
  if (hybUm.error != nullptr) {
    return jsonError(500, hybUm.error);
  }
  const TbNnPrecomputeResult &hybBest = hybUm.move;

  const int gravity = getGravity20(q.level);
  const double gamma = ctx.activeNnbGamma();
  const DiscountMode discountMode = ctx.activeNnbDiscountMode();
  const StepDiscountTable20 disc = StepDiscountTable20::make(gamma, discountMode);

  BoardKey curBoardKey{};
  const bool curFitsKey = encodeBoardKey(rows, curBoardKey, board.topNonEmptyRow);
  uint64_t curTbIdx = 0;
  const bool curInTb =
      ctx.isNnbTbLoaded() && curFitsKey && ctx.nnbTb.findIndex(curBoardKey, curTbIdx);

  std::vector<std::pair<float, LockPlacement>> evalScored;
  std::vector<LockPlacement> evalBuf;
  if (!fast) {
    const GameState parentGs = board20ToGameState(board, q.level, reqLines, ctx.bc, ctx.aggro);
    (void)chooseEval1PlyMove10Hz(parentGs, curPiece, ctx.bc, ctx.aggro, /*stationaryLevel=*/true,
                                 evalBuf, &evalScored);
  }

  struct NnbMoveView {
    uint16_t afterRows[BOARD_ROWS] = {};
    double nnQ1 = 0.0;
    double evalQ = 0.0;
    bool hasEvalQ = false;
    bool isHybBest = false;
  };
  const int nMoves = static_cast<int>(scored.size());
  std::vector<NnbMoveView> views(static_cast<size_t>(nMoves));
  int bestNnIdx = -1;
  int bestEvalIdx = -1;
  double bestNnQ = -std::numeric_limits<double>::infinity();
  double bestEvalQ = -std::numeric_limits<double>::infinity();
  const bool hasNn = ctx.isNnbNnLoaded();

  for (int i = 0; i < nMoves; ++i) {
    const ScoredNnbMove20 &s = scored[static_cast<size_t>(i)];
    auto &mv = views[static_cast<size_t>(i)];
    (void)applyPlacement20(board, curPiece, s.move.rot, s.move.x, s.move.y, mv.afterRows);
    mv.isHybBest = hybBest.hasMove
                   && static_cast<int>(s.move.rot) == hybBest.rot
                   && static_cast<int>(s.move.x) == hybBest.x
                   && static_cast<int>(s.move.y) == hybBest.y
                   && s.move.tuckInput == hybBest.tuckInput;
    if (!fast) {
      if (hasNn) {
        if (!s.inTb) {
          // chooseHybridNnbMove20 already computed qAllOut = rew + dFac * evalContinuationRaw(...).
          mv.nnQ1 = s.qAllOut;
        } else {
          const double rew = REWARD_NORM_TETRIS[s.linesCleared];
          const double dFac = disc.f[s.linesCleared];
          mv.nnQ1 = rew
                    + ((dFac != 0.0)
                           ? (dFac * ctx.nnbNn.evalContinuationRaw(mv.afterRows, curPiece, gravity))
                           : 0.0);
        }
        if (bestNnIdx < 0 || mv.nnQ1 > bestNnQ) {
          bestNnQ = mv.nnQ1;
          bestNnIdx = i;
        }
      }
      for (const auto &ep : evalScored) {
        if (ep.second.rotationIndex == static_cast<int>(s.move.rot)
            && ep.second.x == static_cast<int>(s.move.x)
            && ep.second.y == static_cast<int>(s.move.y)) {
          if (!mv.hasEvalQ || static_cast<double>(ep.first) > mv.evalQ) {
            mv.evalQ = static_cast<double>(ep.first);
            mv.hasEvalQ = true;
          }
        }
      }
      if (mv.hasEvalQ && (bestEvalIdx < 0 || mv.evalQ > bestEvalQ)) {
        bestEvalQ = mv.evalQ;
        bestEvalIdx = i;
      }
    }
  }

  std::string json;
  json.reserve(640 + static_cast<size_t>(nMoves) * 420);
  json += "{\"board\":\"" + formatBoard200(rows) + "\"";
  json += ",\"playMode\":\"nnb\"";
  json += ",\"piece\":" + std::to_string(curPiece);
  json += ",\"pieceChar\":\"";
  json.push_back(PIECE_CHARS[curPiece]);
  json += "\",\"next\":-1,\"nextChar\":null";
  json += ",\"level\":" + std::to_string(q.level);
  json += ",\"activeRegime\":\"" + std::string(route.regimeLabel(q.level)) + "\"";
  json += ",\"transBlendAlpha\":0";
  json += ",\"isFh\":false,\"valueUnits\":\"norm_tetris\",\"fhTerminalLines\":0";
  json += ",\"isRt\":false,\"rt\":0,\"das\":16";
  json += ",\"outMargin\":";
  json += std::isinf(q.margin) ? "\"inf\"" : fmtDouble(q.margin);
  json += ",\"allOutPly2TopK\":" + std::to_string(q.allOutPly2TopK);
  json += ",\"allOutPly3BeamK1\":" + std::to_string(q.allOutPly3BeamK1);
  json += ",\"allOutPly3BeamK2\":" + std::to_string(q.allOutPly3BeamK2);
  json += ",\"anyInTb\":";
  json += (hybBest.anyPly1InTb ? "true" : "false");
  json += ",\"hybChosenInTb\":";
  json += (hybBest.chosenInTb ? "true" : "false");
  json += ",\"hybUsedAllOut\":";
  json += (hybBest.usedAllOutFallback ? "true" : "false");
  json += ",\"allOut\":";
  json += (hybBest.usedAllOutFallback ? "true" : "false");
  json += ",\"usedPly2\":";
  json += (hybBest.usedPly2 ? "true" : "false");
  json += ",\"ply2HasTbBranch\":";
  json += (hybBest.ply2HasTbBranch ? "true" : "false");
  json += ",\"usedPly3\":";
  json += (hybBest.usedPly3 ? "true" : "false");
  json += ",\"hybUsedPly3\":";
  json += (hybBest.usedPly3 ? "true" : "false");
  json += ",\"ply3HasTbBranch\":";
  json += (hybBest.ply3HasTbBranch ? "true" : "false");
  json += ",\"chosenScore\":" + (hybBest.hasMove ? fmtDouble(hybBest.chosenScore) : "null");
  json += ",\"boardMaxHeight\":" + std::to_string(boardMaxHeight20(rows));
  json += ",\"boardHoles\":" + std::to_string(countBoardHoles20(rows));
  json += ",\"boardFitsKey\":";
  json += (curFitsKey ? "true" : "false");
  json += ",\"boardInTb\":";
  json += (curInTb ? "true" : "false");
  json += ",\"moves\":[";

  for (int i = 0; i < nMoves; ++i) {
    if (i > 0)
      json.push_back(',');
    const ScoredNnbMove20 &s = scored[static_cast<size_t>(i)];
    const auto &mv = views[static_cast<size_t>(i)];
    MoveJsonFields f;
    f.index = i;
    f.curPiece = curPiece;
    f.nextPiece = -1;
    f.rot = static_cast<int>(s.move.rot);
    f.x = static_cast<int>(s.move.x);
    f.y = static_cast<int>(s.move.y);
    f.tuckInput = s.move.tuckInput;
    f.includeAfterDas = false;
    f.lc = s.linesCleared;
    f.afterRows = mv.afterRows;
    f.fitsKey = s.fitsKey;
    f.inTb = s.inTb;
    f.ply2ReenteredTb = mv.isHybBest && hybBest.ply2HasTbBranch;
    f.includePly2Move = false;
    f.includeEvalPly2 = false;
    f.tbQ = s.inTb ? s.qGrounded : 0.0;
    if (hybBest.usedAllOutFallback) {
      f.hybridQ = mv.isHybBest ? hybBest.chosenScore : s.qAllOut;
    } else {
      f.hybridQ = s.qGrounded;
    }
    f.includeNn = (!fast && hasNn);
    f.includeNn2 = false;
    f.nnQ1 = mv.nnQ1;
    f.includeEvalQ = (!fast && mv.hasEvalQ);
    f.evalQ = mv.evalQ;
    f.isHybridBest = mv.isHybBest;
    f.isNnBest = (!fast && i == bestNnIdx);
    f.isEvalBest = (!fast && i == bestEvalIdx);
    appendMoveEntryJson(json, f);
  }
  json += "]}";
  return {200, "application/json; charset=utf-8", std::move(json)};
}

inline HttpRouteResult handleMoves(const std::map<std::string, std::string> &params,
                                   const InspectorContext &ctx) {
  std::string badKey;
  if (!rejectUnknownParams(params,
                           {"board", "piece", "next", "margin", "marginFh", "ply", "level", "lines",
                            "das", "rt", "fast", "playMode", "allOutPly2TopK", "allOutPly3Beam"},
                           badKey)) {
    return jsonError(400, "Unknown query parameter: " + badKey);
  }
  PlayMode playMode = ctx.defaultPlayMode;
  if (!parsePlayModeParam(params, ctx.defaultPlayMode, playMode)) {
    return jsonError(400, "Invalid 'playMode' (expected nb or nnb)");
  }
  HttpRouteResult errRes;
  if (!validatePlayModeParamExclusivity(params, playMode, errRes)) {
    return errRes;
  }
  auto bIt = params.find("board");
  auto pIt = params.find("piece");
  auto nIt = params.find("next");
  if (bIt == params.end() || pIt == params.end()) {
    return jsonError(400, "Missing required 'board' and/or 'piece' parameter");
  }
  uint16_t rows[BOARD_ROWS];
  int curPiece = -1, nextPiece = -1;
  if (!parseBoard200Strict(bIt->second, rows))
    return jsonError(400, "Invalid 'board'");
  if (!parsePieceStrict(pIt->second, curPiece))
    return jsonError(400, "Invalid 'piece'");

  const Board20 board = Board20::fromRows(rows);
  if (playMode == PlayMode::NoNextBox) {
    if (!validateOptionalNnbNextParam(params, errRes)) {
      return errRes;
    }
    return handleMovesNnb(params, board, rows, curPiece, ctx);
  }
  if (nIt == params.end()) {
    return jsonError(400, "Missing required 'next' parameter for playMode=nb");
  }
  if (!parsePieceStrict(nIt->second, nextPiece))
    return jsonError(400, "Invalid 'next'");

  CommonQueryParams q;
  if (!parseCommonQueryParams(params, ctx, q, errRes)) {
    return errRes;
  }
  bool ok = true;
  const int defaultLines = (q.level >= 19) ? UNIFIED_L18_TRANSITION_LINES : 0;
  const int reqLines = parseOptionalIntRange(params, "lines", 0, 999, defaultLines, ok);
  if (!ok)
    return jsonError(400, "Invalid 'lines' (expected 0..999)");
  const int fastFlag = parseOptionalIntRange(params, "fast", 0, 1, 0, ok);
  if (!ok)
    return jsonError(400, "Invalid 'fast' (expected 0 or 1)");

  const bool fast = (fastFlag != 0);
  const InspectorRegimeView &reg = q.reg;
  const int reqLevel = q.level;
  const double margin = q.margin;
  const int ply = q.ply;

  if (q.useRt) {
    return handleMovesRt(board, rows, curPiece, nextPiece, reqLevel, reqLines, q.das, q.rt, margin,
                         q.marginFh, ply, fast, reg, ctx);
  }

  const int gravity = getGravity20(reqLevel);
  const double gamma = reg.gamma();
  const DiscountMode discountMode = reg.discountMode();
  const StepDiscountTable20 disc = StepDiscountTable20::make(gamma, discountMode);
  const RngMode rngMode = reg.rngMode();
  const GameState parentGs = board20ToGameState(board, reqLevel, reqLines, ctx.bc, ctx.aggro);

  PlacementList pl;
  findPlacements(board, curPiece, gravity, pl, ctx.inputSpeed);

  const NnSearchConfig20 outCfg{ply, NN_DEFAULT_3PLY_TOPK, OutPly3Trigger::AllOut};
  const HybridMoveChoice20 hybBest = chooseHybridMove20(
      board, curPiece, nextPiece, gravity, gamma, reg.hasV3Tb() ? reg.tb : nullptr,
      reg.hasNn() ? reg.nn : nullptr, margin, rngMode, outCfg, discountMode, ctx.inputSpeed);

  struct MoveView {
    CompactPlacement p;
    uint8_t lc;
    uint16_t afterRows[BOARD_ROWS];
    bool fitsKey;
    bool inTb;
    bool ply2ReenteredTb;
    float tbVal;
    detail::Ply2HybridEval20 ply2;
    double tbQ;
    double hybridQ;
    double nnQ1;
    double nnQ2;
    Eval2PlyMoveInfo evalInfo;
  };
  std::vector<MoveView> views(static_cast<size_t>(pl.count));
  bool anyInTb = false;
  for (int i = 0; i < pl.count; ++i) {
    auto &mv = views[static_cast<size_t>(i)];
    mv.p = pl.data[i];
    mv.lc = applyPlacement20(board, curPiece, mv.p.rot, mv.p.x, mv.p.y, mv.afterRows);
    const int sr = (mv.lc == 0) ? std::max(0, std::min(static_cast<int>(board.topNonEmptyRow),
                                                       static_cast<int>(mv.p.y)))
                                : 0;
    BoardKey ak{};
    mv.fitsKey = encodeBoardKey(mv.afterRows, ak, sr);
    mv.inTb = false;
    mv.ply2ReenteredTb = false;
    mv.tbVal = 0.0f;
    if (reg.hasV3Tb() && mv.fitsKey && reg.tb->lookupPiece(ak, nextPiece, mv.tbVal)) {
      mv.inTb = true;
      anyInTb = true;
    }
  }

  bool anyTbGrounded = anyInTb;
  if (!fast && ply >= 2) {
    PlacementList pl2;
    for (int i = 0; i < pl.count; ++i) {
      auto &mv = views[static_cast<size_t>(i)];
      if (!mv.inTb) {
        mv.ply2 = detail::bestReplyHybrid2Ply20(
            mv.afterRows, nextPiece, gravity, gamma, reg.hasV3Tb() ? reg.tb : nullptr,
            reg.hasNn() ? reg.nn : nullptr, margin, rngMode, pl2, discountMode,
            /*alreadyGrounded=*/false, ctx.inputSpeed);
        if (mv.ply2.anyInTb) {
          anyTbGrounded = true;
        }
      }
    }
  }

  std::vector<LockPlacement> m2Buf;
  if (!fast)
    m2Buf.reserve(64);
  int bestNnIdx = -1, bestEvalIdx = -1;
  double bestNnQ = -std::numeric_limits<double>::infinity();
  double bestEvalQ = -std::numeric_limits<double>::infinity();

  for (int i = 0; i < pl.count; ++i) {
    auto &mv = views[static_cast<size_t>(i)];
    const double rew = REWARD_NORM_TETRIS[mv.lc];
    const double dFac = disc.f[mv.lc];
    mv.tbQ = mv.inTb ? (rew + dFac * static_cast<double>(mv.tbVal)) : rew;
    if (!fast) {
      mv.nnQ1 = reg.hasNn() ? scoreMoveNn1Ply20(mv.afterRows, mv.lc, nextPiece, gravity, gamma,
                                                *reg.nn, discountMode, ctx.inputSpeed)
                            : 0.0;
      mv.nnQ2 = reg.hasNn() ? scoreMoveNn2Ply20(mv.afterRows, mv.lc, nextPiece, gravity, gamma,
                                                *reg.nn, rngMode, discountMode, ctx.inputSpeed)
                            : 0.0;
      const double chosenNnQ = (ply >= 2) ? mv.nnQ2 : mv.nnQ1;
      if (mv.inTb) {
        mv.hybridQ = mv.tbQ;
      } else if (ply >= 2) {
        mv.hybridQ = rew + dFac * (anyTbGrounded ? mv.ply2.bestIfTbGrounded : mv.ply2.bestIfAllOut);
        mv.ply2ReenteredTb = anyTbGrounded && mv.ply2.bestGroundedFromTb;
      } else if (reg.hasNn()) {
        if (anyInTb) {
          if (std::isfinite(margin)) {
            const double estCont = std::max(0.0, (chosenNnQ - rew) / std::max(1e-12, dFac));
            mv.hybridQ = rew + dFac * std::max(0.0, estCont - std::max(0.0, margin));
          } else {
            mv.hybridQ = rew;
          }
        } else {
          mv.hybridQ = chosenNnQ;
        }
      } else {
        mv.hybridQ = rew;
      }

      mv.evalInfo = eval2PlyForAfterBoard(parentGs, Board20::fromRows(mv.afterRows), mv.lc,
                                          nextPiece, ctx, m2Buf);
      if (bestEvalIdx < 0 || mv.evalInfo.score > bestEvalQ) {
        bestEvalQ = mv.evalInfo.score;
        bestEvalIdx = i;
      }
      if (reg.hasNn() && (bestNnIdx < 0 || chosenNnQ > bestNnQ)) {
        bestNnQ = chosenNnQ;
        bestNnIdx = i;
      }
    } else {
      mv.nnQ1 = 0.0;
      mv.nnQ2 = 0.0;
      mv.hybridQ = mv.inTb ? mv.tbQ : rew;
    }
  }

  std::string json;
  json.reserve(512 + static_cast<size_t>(pl.count) * 420);
  json += "{\"board\":\"" + formatBoard200(rows) + "\"";
  json += ",\"playMode\":\"nb\"";
  json += ",\"inputSpeed\":\"" + std::string(inputSpeedName(ctx.inputSpeed)) + "\"";
  json += ",\"piece\":" + std::to_string(curPiece);
  json += ",\"pieceChar\":\"";
  json.push_back(PIECE_CHARS[curPiece]);
  json += "\",\"next\":" + std::to_string(nextPiece);
  json += ",\"nextChar\":\"";
  json.push_back(PIECE_CHARS[nextPiece]);
  json += "\",\"level\":" + std::to_string(reqLevel);
  json += ",\"activeRegime\":\"" + std::string((reqLevel >= 19) ? "L19+" : "L18") + "\"";
  json += ",\"transBlendAlpha\":0";
  json += ",\"isFh\":false,\"valueUnits\":\"norm_tetris\",\"fhTerminalLines\":0";
  json += ",\"isRt\":false,\"rt\":0,\"das\":16";
  json += ",\"anyInTb\":";
  json += (anyInTb ? "true" : "false");
  json += ",\"moves\":[";

  for (int i = 0; i < pl.count; ++i) {
    if (i > 0)
      json.push_back(',');
    const auto &mv = views[static_cast<size_t>(i)];
    const bool isHybBest = hybBest.found
                           && mv.p.rot == hybBest.placement.rot
                           && mv.p.x == hybBest.placement.x
                           && mv.p.y == hybBest.placement.y;
    MoveJsonFields f;
    f.index = i;
    f.curPiece = curPiece;
    f.nextPiece = nextPiece;
    f.rot = mv.p.rot;
    f.x = mv.p.x;
    f.y = mv.p.y;
    f.tuckInput = mv.p.tuckInput;
    f.includeAfterDas = false;
    f.lc = mv.lc;
    f.afterRows = mv.afterRows;
    f.fitsKey = mv.fitsKey;
    f.inTb = mv.inTb;
    f.ply2ReenteredTb = mv.ply2ReenteredTb;
    f.includePly2Move = (!fast && !mv.inTb && ply >= 2 && mv.ply2.hasMove);
    if (f.includePly2Move) {
      f.p2 = anyTbGrounded ? mv.ply2.bestGroundedMove : mv.ply2.bestAllOutMove;
      f.lc2 = anyTbGrounded ? mv.ply2.bestGroundedLc : mv.ply2.bestAllOutLc;
      f.inTb2 = anyTbGrounded && mv.ply2.bestGroundedFromTb;
      f.p2TuckInput = f.p2.tuckInput;
    }
    f.includeEvalPly2 = (!fast && mv.evalInfo.hasMove);
    f.evalInfo = &mv.evalInfo;
    f.tbQ = mv.tbQ;
    f.hybridQ = mv.hybridQ;
    f.includeNn = (!fast && reg.hasNn());
    f.nnQ1 = mv.nnQ1;
    f.nnQ2 = mv.nnQ2;
    f.includeEvalQ = !fast;
    f.evalQ = mv.evalInfo.score;
    f.isHybridBest = isHybBest;
    f.isNnBest = (!fast && i == bestNnIdx);
    f.isEvalBest = (!fast && i == bestEvalIdx);
    appendMoveEntryJson(json, f);
  }
  json += "]}";
  return {200, "application/json; charset=utf-8", std::move(json)};
}

inline HttpRouteResult handleStepDisagreementNnb(const std::map<std::string, std::string> &params,
                                                 const uint16_t rows[BOARD_ROWS], int curP,
                                                 const InspectorContext &ctx) {
  NnbQueryParams q;
  HttpRouteResult errRes;
  if (!parseNnbQueryParams(params, ctx, q, errRes)) {
    return errRes;
  }
  std::string mode = "tb-vs-eval";
  auto mIt = params.find("mode");
  if (mIt != params.end()) {
    if (mIt->second != "tb-vs-eval" && mIt->second != "tb-vs-nn" && mIt->second != "nn-vs-eval") {
      return jsonError(400, "Invalid 'mode' (expected tb-vs-eval, tb-vs-nn, or nn-vs-eval)");
    }
    mode = mIt->second;
  }
  if ((mode == "tb-vs-nn" || mode == "nn-vs-eval") && !ctx.isNnbNnLoaded()) {
    return jsonError(400, "Requested mode requires a loaded NNB NNUE model");
  }
  bool linesOk = true;
  const int defaultStartLines = (q.level >= 19) ? UNIFIED_L18_TRANSITION_LINES : 0;
  const int startLines = parseOptionalIntRange(params, "lines", 0, 999, defaultStartLines, linesOk);
  if (!linesOk) {
    return jsonError(400, "Invalid 'lines' (expected 0..999)");
  }
  uint64_t seed = 30000000ULL;
  auto sIt = params.find("seed");
  if (sIt != params.end()) {
    if (!parseQueryIntStrict(sIt->second, seed)) {
      return jsonError(400, "Invalid 'seed'");
    }
  }
  int maxSteps = 200;
  auto msIt = params.find("maxSteps");
  if (msIt != params.end()) {
    if (!parseQueryIntStrict(msIt->second, maxSteps) || maxSteps < 1 || maxSteps > 1000) {
      return jsonError(400, "Invalid 'maxSteps' (expected 1..1000)");
    }
  }

  const InspectorContext::UnifiedModels uModels = ctx.unifiedModels();
  const RngMode rngMode = ctx.activeNnbRngMode();
  UnifiedEngineConfig uCfg = ctx.makeUnifiedNnbConfig(q.margin, rngMode, q.allOutPly2TopK,
                                                      q.allOutPly3BeamK1, q.allOutPly3BeamK2);
  // Cap unbacked 3-ply beam when no NNB TB is loaded so the multi-step disagreement loop never
  // stalls the single-threaded server; compare against 1-ply NN-only (matching handleMovesNnb).
  if (!ctx.isNnbTbLoaded()) {
    uCfg.nnbAllOutPly3BeamK1 = 0;
    uCfg.nnbAllOutPly3BeamK2 = 0;
  }
  const int gravity = getGravity20(q.level);
  const double gamma = ctx.activeNnbGamma();
  const DiscountMode discountMode = ctx.activeNnbDiscountMode();
  const HybridNnbOptions20 nn1PlyOpts{};
  const bool hybMatchesNn1Ply = (!ctx.isNnbTbLoaded() && uCfg.nnbAllOutPly2TopK == 0);

  Board20 board = Board20::fromRows(rows);
  Rng rng(seed);
  PlacementList pl;
  std::vector<LockPlacement> evalBuf;

  for (int step = 0; step < maxSteps; ++step) {
    const UnifiedMoveResult hybUm =
        chooseUnifiedDasMoveBoard20(board, q.level, startLines, curP, uModels, uCfg, pl);
    const TbNnPrecomputeResult &hyb = hybUm.move;
    if (!hyb.hasMove) {
      board = Board20::empty();
      curP = rng.sampleOpeningPiece(rngMode);
      continue;
    }

    if (step > 0) {
      bool disagree = false;
      if (mode == "tb-vs-eval") {
        const GameState gs = board20ToGameState(board, q.level, startLines, ctx.bc, ctx.aggro);
        const Eval1PlyResult ev =
            chooseEval1PlyMove10Hz(gs, curP, ctx.bc, ctx.aggro, /*stationaryLevel=*/true, evalBuf);
        disagree = ev.hasMove
                   && (hyb.rot != ev.bestMove.rotationIndex
                       || hyb.x != ev.bestMove.x
                       || hyb.y != ev.bestMove.y);
      } else if (mode == "tb-vs-nn") {
        if (!hybMatchesNn1Ply) {
          const HybridNnbChoice20 nnOnly =
              chooseHybridNnbMove20(board, curP, gravity, gamma, discountMode, nullptr, &ctx.nnbNn,
                                    q.margin, pl, nn1PlyOpts);
          disagree = nnOnly.hasMove
                     && (hyb.rot != static_cast<int>(nnOnly.move.rot)
                         || hyb.x != static_cast<int>(nnOnly.move.x)
                         || hyb.y != static_cast<int>(nnOnly.move.y));
        }
      } else if (mode == "nn-vs-eval") {
        const GameState gs = board20ToGameState(board, q.level, startLines, ctx.bc, ctx.aggro);
        const Eval1PlyResult ev =
            chooseEval1PlyMove10Hz(gs, curP, ctx.bc, ctx.aggro, /*stationaryLevel=*/true, evalBuf);
        if (hybMatchesNn1Ply) {
          disagree = ev.hasMove
                     && (hyb.rot != ev.bestMove.rotationIndex
                         || hyb.x != ev.bestMove.x
                         || hyb.y != ev.bestMove.y);
        } else {
          const HybridNnbChoice20 nnOnly =
              chooseHybridNnbMove20(board, curP, gravity, gamma, discountMode, nullptr, &ctx.nnbNn,
                                    q.margin, pl, nn1PlyOpts);
          disagree = nnOnly.hasMove
                     && ev.hasMove
                     && (static_cast<int>(nnOnly.move.rot) != ev.bestMove.rotationIndex
                         || static_cast<int>(nnOnly.move.x) != ev.bestMove.x
                         || static_cast<int>(nnOnly.move.y) != ev.bestMove.y);
        }
      }
      if (disagree) {
        return buildStepDisagreementResponse(true, step, board, curP, -1, false, DAS_CHARGE_MAX,
                                             rng.nextU64() & 0xFFFFFFFFULL, PlayMode::NoNextBox);
      }
    }

    board = hyb.afterBoard;
    curP = rng.sampleNextPiece(rngMode, curP);
  }

  return buildStepDisagreementResponse(false, maxSteps, board, curP, -1, false, DAS_CHARGE_MAX,
                                       rng.nextU64() & 0xFFFFFFFFULL, PlayMode::NoNextBox);
}

// Steps forward from (board, piece[, next]) under the Hybrid TB+NNUE policy until finding a
// disagreement between TB+NNUE vs eval.cpp, TB+NNUE vs NN-only, or NN-only vs eval.cpp.
inline HttpRouteResult handleStepDisagreement(const std::map<std::string, std::string> &params,
                                              const InspectorContext &ctx) {
  std::string badKey;
  if (!rejectUnknownParams(params,
                           {"board", "piece", "next", "mode", "seed", "maxSteps", "margin",
                            "marginFh", "ply", "level", "lines", "das", "rt", "playMode",
                            "allOutPly2TopK", "allOutPly3Beam"},
                           badKey)) {
    return jsonError(400, "Unknown query parameter: " + badKey);
  }
  PlayMode playMode = ctx.defaultPlayMode;
  if (!parsePlayModeParam(params, ctx.defaultPlayMode, playMode)) {
    return jsonError(400, "Invalid 'playMode' (expected nb or nnb)");
  }
  HttpRouteResult errRes;
  if (!validatePlayModeParamExclusivity(params, playMode, errRes)) {
    return errRes;
  }
  auto bIt = params.find("board");
  auto pIt = params.find("piece");
  auto nIt = params.find("next");
  if (bIt == params.end() || pIt == params.end()) {
    return jsonError(400, "Missing required 'board' and/or 'piece' parameter");
  }
  uint16_t rows[BOARD_ROWS];
  int curP = -1, nextP = -1;
  if (!parseBoard200Strict(bIt->second, rows))
    return jsonError(400, "Invalid 'board'");
  if (!parsePieceStrict(pIt->second, curP))
    return jsonError(400, "Invalid 'piece'");
  if (playMode == PlayMode::NoNextBox) {
    if (!validateOptionalNnbNextParam(params, errRes)) {
      return errRes;
    }
    return handleStepDisagreementNnb(params, rows, curP, ctx);
  }
  if (nIt == params.end()) {
    return jsonError(400, "Missing required 'next' parameter for playMode=nb");
  }
  if (!parsePieceStrict(nIt->second, nextP))
    return jsonError(400, "Invalid 'next'");

  CommonQueryParams q;
  if (!parseCommonQueryParams(params, ctx, q, errRes)) {
    return errRes;
  }
  const InspectorRegimeView &reg = q.reg;
  const bool useRt = q.useRt;
  const int reqLevel = q.level;
  const double margin = q.margin;
  const int ply = q.ply;
  int curDas = q.das;

  std::string mode = "tb-vs-eval";
  auto mIt = params.find("mode");
  if (mIt != params.end()) {
    if (mIt->second != "tb-vs-eval" && mIt->second != "tb-vs-nn" && mIt->second != "nn-vs-eval") {
      return jsonError(400, "Invalid 'mode' (expected tb-vs-eval, tb-vs-nn, or nn-vs-eval)");
    }
    mode = mIt->second;
  }
  bool linesOk = true;
  const int defaultStartLines = (reqLevel >= 19) ? UNIFIED_L18_TRANSITION_LINES : 0;
  const int startLines = parseOptionalIntRange(params, "lines", 0, 999, defaultStartLines, linesOk);
  if (!linesOk) {
    return jsonError(400, "Invalid 'lines' (expected 0..999)");
  }
  const InspectorContext::UnifiedModels uModels = ctx.unifiedModels();
  UnifiedEngineConfig uCfg = ctx.makeUnifiedConfig(q.das, q.rt, margin, q.marginFh, ply,
                                                   reg.rngMode(), /*stationaryAfter=*/true,
                                                   /*capUnbacked=*/true);
  const InspectorContext::UnifiedRoute stepRoute =
      resolveUnifiedRoute(reqLevel, startLines, uModels, uCfg);
  const InspectorRegimeView reg19 = ctx.l19Regime();
  const bool hasStepNn = useRt ? hasInspectorNnForRtRoute(stepRoute, reg, reg19) : reg.hasNn();
  if ((mode == "tb-vs-nn" || mode == "nn-vs-eval") && !hasStepNn) {
    return jsonError(400, "Requested mode requires a loaded NNUE model");
  }

  uint64_t seed = 30000000ULL;
  auto sIt = params.find("seed");
  if (sIt != params.end()) {
    if (!parseQueryIntStrict(sIt->second, seed)) {
      return jsonError(400, "Invalid 'seed'");
    }
  }
  int maxSteps = 200;
  auto msIt = params.find("maxSteps");
  if (msIt != params.end()) {
    if (!parseQueryIntStrict(msIt->second, maxSteps) || maxSteps < 1 || maxSteps > 1000) {
      return jsonError(400, "Invalid 'maxSteps' (expected 1..1000)");
    }
  }

  const int gravity = getGravity20(reqLevel);
  const double gamma = reg.gamma();
  const DiscountMode discountMode = reg.discountMode();
  const RngMode rngMode = reg.rngMode();
  const NnSearchConfig20 outCfg{ply, NN_DEFAULT_3PLY_TOPK, OutPly3Trigger::AllOut};
  if (useRt && stepRoute.moveTables == nullptr) {
    return jsonError(500, "RT move tables unavailable for requested level");
  }
  if (stepRoute.isBlend() && stepRoute.l19MoveTables == nullptr) {
    return jsonError(500, "Level 19 RT move tables unavailable for transition blend");
  }
  // Cap NN-only RT comparisons at 2-ply so disagreement search stays responsive.
  TbNnPrecomputeOptions rtNnOpts;
  rtNnOpts.reactionTime = q.rt;
  rtNnOpts.gamma = gamma;
  rtNnOpts.discountMode = discountMode;
  rtNnOpts.outMargin = stepRoute.effectiveMargin;
  rtNnOpts.outCfg = outCfg;
  rtNnOpts.outCfg.ply = std::min(ply, 2);
  rtNnOpts.rngMode = rngMode;
  rtNnOpts.aggro = ctx.aggro;
  rtNnOpts.stationaryLevel = true;

  Board20 board = Board20::fromRows(rows);
  Rng rng(seed);
  std::vector<LockPlacement> m1, m2;

  struct SimpleMove {
    bool found = false;
    int rot = 0;
    int x = 0;
    int y = 0;
    Board20 afterBoard = Board20::empty();
    int dasAfter = DAS_CHARGE_MAX;
  };
  auto runPolicy = [&](const Board20 &b, int cp, int np, int dasIn, bool allowTb) -> SimpleMove {
    SimpleMove out;
    if (useRt) {
      RtDecisionWorkspace &ws = ctx.workspace();
      const GameState gs = board20ToGameState(b, reqLevel, startLines, ctx.bc, ctx.aggro);
      TbNnPrecomputeResult r{};
      if (allowTb) {
        uCfg.dasCharge = dasIn;
        r = chooseUnifiedDasMove(gs, cp, np, uModels, uCfg, &ws, ctx.bc).move;
      } else {
        TbNnPrecomputeOptions o = rtNnOpts;
        o.dasCharge = dasIn;
        r = chooseInspectorNnOnlyRtMove(gs, cp, np, stepRoute, reg, reg19, ws, o, ctx);
      }
      if (r.hasMove) {
        out.found = true;
        out.rot = r.rot;
        out.x = r.x;
        out.y = r.y;
        out.afterBoard = r.afterBoard;
        out.dasAfter = r.dasChargeAfter;
      }
      return out;
    }
    const HybridMoveChoice20 h = chooseHybridMove20(
        b, cp, np, gravity, gamma, (allowTb && reg.hasV3Tb()) ? reg.tb : nullptr,
        reg.hasNn() ? reg.nn : nullptr, margin, rngMode, outCfg, discountMode, ctx.inputSpeed);
    if (h.found) {
      out.found = true;
      out.rot = h.placement.rot;
      out.x = h.placement.x;
      out.y = h.placement.y;
      out.afterBoard = Board20::fromRows(h.afterRows);
      out.dasAfter = DAS_CHARGE_MAX;
    }
    return out;
  };

  for (int step = 0; step < maxSteps; ++step) {
    const SimpleMove hyb = runPolicy(board, curP, nextP, curDas, true);
    if (!hyb.found) {
      // Restart from empty board on top-out so stepping keeps searching smoothly.
      board = Board20::empty();
      curDas = useRt ? 0 : DAS_CHARGE_MAX;
      curP = rng.sampleOpeningPiece(rngMode);
      nextP = rng.sampleNextPiece(rngMode, curP);
      continue;
    }

    if (step > 0) {
      bool disagree = false;
      if (mode == "tb-vs-eval") {
        const GameState gs = board20ToGameState(board, reqLevel, startLines, ctx.bc, ctx.aggro);
        const Eval2PlyResult ev =
            chooseEval2PlyMove(gs, curP, nextP, ctx.bc, ctx.aggro, true, m1, m2);
        disagree = ev.hasMove
                   && (hyb.rot != ev.bestMove.rotationIndex
                       || hyb.x != ev.bestMove.x
                       || hyb.y != ev.bestMove.y);
      } else if (mode == "tb-vs-nn" && hasStepNn) {
        const SimpleMove nnOnly = runPolicy(board, curP, nextP, curDas, false);
        disagree =
            nnOnly.found && (hyb.rot != nnOnly.rot || hyb.x != nnOnly.x || hyb.y != nnOnly.y);
      } else if (mode == "nn-vs-eval" && hasStepNn) {
        const SimpleMove nnOnly = runPolicy(board, curP, nextP, curDas, false);
        const GameState gs = board20ToGameState(board, reqLevel, startLines, ctx.bc, ctx.aggro);
        const Eval2PlyResult ev =
            chooseEval2PlyMove(gs, curP, nextP, ctx.bc, ctx.aggro, true, m1, m2);
        disagree = nnOnly.found
                   && ev.hasMove
                   && (nnOnly.rot != ev.bestMove.rotationIndex
                       || nnOnly.x != ev.bestMove.x
                       || nnOnly.y != ev.bestMove.y);
      }
      if (disagree) {
        return buildStepDisagreementResponse(true, step, board, curP, nextP, useRt, curDas,
                                             rng.nextU64() & 0xFFFFFFFFULL);
      }
    }

    board = hyb.afterBoard;
    curDas = hyb.dasAfter;
    curP = nextP;
    nextP = rng.sampleNextPiece(rngMode, curP);
  }

  return buildStepDisagreementResponse(false, maxSteps, board, curP, nextP, useRt, curDas,
                                       rng.nextU64() & 0xFFFFFFFFULL);
}

inline HttpRouteResult handleApiRequest(std::string_view path, std::string_view query,
                                        InspectorContext &ctx) {
  std::map<std::string, std::string> params;
  std::string err;
  if (!parseQueryStrict(query, params, err)) {
    return jsonError(400, err);
  }
  if (path == "/ping")
    return handlePing(params, ctx);
  if (path == "/reload")
    return handleReload(params, ctx);
  if (path == "/state-info")
    return handleStateInfo(params, ctx);
  if (path == "/moves")
    return handleMoves(params, ctx);
  if (path == "/step-disagreement")
    return handleStepDisagreement(params, ctx);
  return jsonError(404, "Unknown route");
}

} // namespace inspector
} // namespace das

#endif // DAS_TABLEBASE_INSPECTOR_ROUTES_HPP
