#ifndef DAS_TABLEBASE_RT_MACRO_GRAPH_HPP
#define DAS_TABLEBASE_RT_MACRO_GRAPH_HPP

// Policy-Closed MDP Macro-Transition Graph (SRMAC003) & Additive Stratified Rollout Layers
// (SRMRO003) for 2-bucket (K = 2) 18-frame Reaction-Time Next-Box tablebases.
//
// Strictly NN-free: holds only wire formats, validators, and Bellman endpoint-mean evaluation.
// NN-guided discovery and live 18f RT rollout execution live in rt_macro_rollout.hpp.

#include "nb_macro_graph.hpp"
#include "solver_rt_20row.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <type_traits>
#include <vector>

namespace das::rt_macro {

inline constexpr char RT_MACRO_GRAPH_MAGIC[8] = {'S', 'R', 'M', 'A', 'C', '0', '0', '3'};
inline constexpr char RT_MACRO_ROLLOUT_MAGIC[8] = {'S', 'R', 'M', 'R', 'O', '0', '0', '3'};

inline constexpr uint32_t RT_MACRO_GRAPH_FLAG_DUAL_OPT2 = 1U << 0;
inline constexpr uint32_t RT_MACRO_GRAPH_FLAG_STRIDED_PROBE = 1U << 1;
inline constexpr uint32_t RT_MACRO_GRAPH_FLAGS_MASK =
    RT_MACRO_GRAPH_FLAG_DUAL_OPT2 | RT_MACRO_GRAPH_FLAG_STRIDED_PROBE;

inline constexpr uint8_t RT_MACRO_ACTION_ALLOUT = 1U << 0;
inline constexpr uint8_t RT_MACRO_ACTION_EARLY = 1U << 1;
inline constexpr uint8_t RT_MACRO_ACTION_FLAGS_MASK =
    RT_MACRO_ACTION_ALLOUT | RT_MACRO_ACTION_EARLY;

inline constexpr uint32_t RT_MACRO_ROLLOUT_FLAG_COMPLETE = 1U << 0;
inline constexpr uint32_t RT_MACRO_ROLLOUT_FLAGS_MASK = RT_MACRO_ROLLOUT_FLAG_COMPLETE;

inline constexpr uint16_t RT_MACRO_REWARD_MASK = 0x7FFFU;
inline constexpr uint16_t RT_MACRO_BUCKET_BIT = 0x8000U;
inline constexpr int RT_MACRO_VPB = NUM_PIECES * 2; // K = 2 locked (14 values/board)

enum class RtWalkerMode : uint32_t {
  Ply1Rt = 0U,      // 1-ply RT phantom/early selection via guideNn
  Ply2PostAdj = 1U, // 1-ply-pre phantom selection + 2-ply post-reveal adjustment inside Edges(phi*)
};

inline bool isValidRtWalkerMode(uint32_t m) noexcept {
  return m == static_cast<uint32_t>(RtWalkerMode::Ply1Rt)
         || m == static_cast<uint32_t>(RtWalkerMode::Ply2PostAdj);
}

inline const char *rtWalkerModeName(RtWalkerMode m) noexcept {
  switch (m) {
  case RtWalkerMode::Ply1Rt:
    return "ply1-rt";
  case RtWalkerMode::Ply2PostAdj:
    return "ply2-adj";
  }
  return "unknown";
}

struct RtMacroGraphHeader {
  char magic[8];
  uint32_t level;
  uint32_t numDasBuckets;
  uint32_t rngMode;
  uint32_t discountMode;
  uint32_t reactionTimeFrames;
  uint32_t moveFlags;
  uint32_t dpadGapFrames;
  uint32_t rotGapFrames;
  uint32_t quicktapDelayFrames;
  uint32_t flags;
  double gamma;
  uint64_t numCoreBoards;
  uint64_t numActions;
  uint64_t numAllOutActions;
  uint64_t numSlots;
  uint64_t numMacroNodes;
  uint64_t coreStateHash64;
  uint64_t guideNnHash64;
  uint64_t graphHash64;
};
static_assert(sizeof(RtMacroGraphHeader) == 120, "RtMacroGraphHeader must be 120 bytes");
static_assert(std::is_trivially_copyable_v<RtMacroGraphHeader>);

// One canonical guide-selected RT action (early lock or phantom) for core state (boardId, c, d).
struct RtMacroAction {
  uint32_t slotBegin; // Start index in RtMacroGraph::slots
  uint8_t cd;         // c * K + d in [0..7*K-1], strictly ascending per board
  uint8_t slotCount;  // Number of macro slots in [1..7]
  uint8_t flags;      // bit 0 = RT_MACRO_ACTION_ALLOUT, bit 1 = RT_MACRO_ACTION_EARLY
  uint8_t reserved;   // 0
  uint16_t actionIdx; // Index into earlyMoves (if isEarly) or adjStates (if phantom)
  uint16_t reserved2; // 0

  constexpr bool isAllOut() const noexcept { return (flags & RT_MACRO_ACTION_ALLOUT) != 0U; }
  constexpr bool isEarly() const noexcept { return (flags & RT_MACRO_ACTION_EARLY) != 0U; }
  constexpr int curPiece(int K) const noexcept { return static_cast<int>(cd) / K; }
  constexpr int dasBucket(int K) const noexcept { return static_cast<int>(cd) % K; }
};
static_assert(sizeof(RtMacroAction) == 12, "RtMacroAction must be 12 bytes");
static_assert(std::is_trivially_copyable_v<RtMacroAction>);

// One out-of-core double-miss next-piece outcome inside an RtMacroAction.
struct RtMacroSlot {
  uint32_t macroId; // Index into RtMacroGraph::macroNodes
  uint8_t nextP;    // Next piece in [0..6], strictly ascending within action
  uint8_t lc1;      // Lines cleared by curP on this lock in [0..4]
  uint8_t kb1;      // Ending DAS bucket of curP in [0..K-1]
  uint8_t flags;    // Reserved (0)
};
static_assert(sizeof(RtMacroSlot) == 8, "RtMacroSlot must be 8 bytes");
static_assert(std::is_trivially_copyable_v<RtMacroSlot>);

// Lossless post-lock-1 18f RT macro-node: board b1 after curP locks, with nextP now spawning as
// curPiece at starting DAS bucket dasBucket (before n2 is revealed at reactionTime).
struct RtMacroNode {
  RawBoard25 board;
  uint8_t curPiece;
  uint8_t dasBucket;
  uint8_t reserved;

  bool operator==(const RtMacroNode &o) const noexcept {
    return curPiece == o.curPiece && dasBucket == o.dasBucket && board == o.board;
  }
  bool operator<(const RtMacroNode &o) const noexcept {
    if (board < o.board) {
      return true;
    }
    if (o.board < board) {
      return false;
    }
    if (curPiece != o.curPiece) {
      return curPiece < o.curPiece;
    }
    return dasBucket < o.dasBucket;
  }
};
static_assert(sizeof(RtMacroNode) == 28, "RtMacroNode must be 28 bytes");
static_assert(std::is_trivially_copyable_v<RtMacroNode>);

inline uint64_t hashRtMacroNode(const RtMacroNode &n) noexcept {
  uint64_t h = hashRawBoard25(n.board);
  const uint64_t tag =
      (static_cast<uint64_t>(n.curPiece) << 8) | static_cast<uint64_t>(n.dasBucket);
  return macro::hashMix64(h, tag);
}

struct RtMacroRolloutHeader {
  char magic[8];
  uint32_t level;
  uint32_t numDasBuckets;
  uint32_t rngMode;
  uint32_t discountMode;
  uint32_t reactionTimeFrames;
  uint32_t moveFlags;
  uint32_t dpadGapFrames;
  uint32_t rotGapFrames;
  uint32_t quicktapDelayFrames;
  uint32_t hMax;
  uint32_t walkerMode;
  uint32_t flags;
  double gamma;
  uint64_t graphHash64;
  uint64_t guideNnHash64;
  uint64_t numCoreBoards;
  uint64_t numMacroNodes;
  uint64_t completedNodes;
  uint64_t passSeed;
  uint64_t reenteredCount;
  uint64_t diedCount;
  uint64_t timeoutCount;
};
static_assert(sizeof(RtMacroRolloutHeader) == 136, "RtMacroRolloutHeader must be 136 bytes");
static_assert(std::is_trivially_copyable_v<RtMacroRolloutHeader>);

// 12-byte rollout endpoint for one (macroId, n2) branch. Packs K=2 reentryDasBucket into bit 15
// of rawNormReward60Packed (bits 0..14 hold up to 32,767 = 546 Tetrises, well above hMax=100's
// maximum of ~900).
struct RtMacroEndpoint12 {
  uint32_t reentryBoardId;
  float statDiscReward;
  uint16_t rawNormReward60Packed;
  uint16_t metaPacked; // bits 0..2: reentryCurPiece, 3..8: dLines, 9..15: dPieces

  constexpr bool isReentered() const noexcept { return reentryBoardId != macro::MACRO_DEAD_ID; }
  constexpr uint16_t rawNormReward60() const noexcept {
    return static_cast<uint16_t>(rawNormReward60Packed & RT_MACRO_REWARD_MASK);
  }
  constexpr int reentryDasBucket() const noexcept {
    return static_cast<int>((rawNormReward60Packed & RT_MACRO_BUCKET_BIT) != 0U ? 1 : 0);
  }
  constexpr int reentryCurPiece() const noexcept { return static_cast<int>(metaPacked & 0x7U); }
  constexpr uint8_t dLines() const noexcept {
    return static_cast<uint8_t>((metaPacked >> 3) & 0x3FU);
  }
  constexpr uint8_t dPieces() const noexcept {
    return static_cast<uint8_t>((metaPacked >> 9) & 0x7FU);
  }

  static constexpr uint16_t packRewardBucket(uint32_t rawRew60, int reentryDasBucket) noexcept {
    assert(reentryDasBucket == 0 || reentryDasBucket == 1);
    const uint16_t clamped =
        static_cast<uint16_t>(rawRew60 > RT_MACRO_REWARD_MASK ? RT_MACRO_REWARD_MASK : rawRew60);
    return static_cast<uint16_t>(clamped | (reentryDasBucket != 0 ? RT_MACRO_BUCKET_BIT : 0U));
  }

  static constexpr uint16_t packMeta(int reentryCurPiece, uint8_t dLines,
                                     uint8_t dPieces) noexcept {
    return macro::MacroEndpoint12::packMeta(reentryCurPiece, dLines, dPieces);
  }
};
static_assert(sizeof(RtMacroEndpoint12) == 12, "RtMacroEndpoint12 must be 12 bytes");
static_assert(std::is_trivially_copyable_v<RtMacroEndpoint12>);

inline void fillRtMoveHeaderFields(RtMacroGraphHeader &hdr, const MoveSearchConfig &cfg) noexcept {
  hdr.reactionTimeFrames = static_cast<uint32_t>(cfg.reactionTime);
  hdr.moveFlags = moveConfigToTbV4Flags(cfg);
  hdr.dpadGapFrames = static_cast<uint32_t>(cfg.dpadGapFrames);
  hdr.rotGapFrames = static_cast<uint32_t>(cfg.rotGapFrames);
  hdr.quicktapDelayFrames = static_cast<uint32_t>(cfg.quicktapDelayFrames);
}

inline void fillRtMoveHeaderFields(RtMacroRolloutHeader &hdr,
                                   const MoveSearchConfig &cfg) noexcept {
  hdr.reactionTimeFrames = static_cast<uint32_t>(cfg.reactionTime);
  hdr.moveFlags = moveConfigToTbV4Flags(cfg);
  hdr.dpadGapFrames = static_cast<uint32_t>(cfg.dpadGapFrames);
  hdr.rotGapFrames = static_cast<uint32_t>(cfg.rotGapFrames);
  hdr.quicktapDelayFrames = static_cast<uint32_t>(cfg.quicktapDelayFrames);
}

template <typename HdrT>
inline MoveSearchConfig moveConfigFromRtMacroHeader(const HdrT &hdr) noexcept {
  MoveSearchConfig cfg;
  cfg.gravity = getGravity20(static_cast<int>(hdr.level));
  cfg.reactionTime = static_cast<int>(hdr.reactionTimeFrames);
  cfg.dpadGapFrames = static_cast<int>(hdr.dpadGapFrames);
  cfg.rotGapFrames = static_cast<int>(hdr.rotGapFrames);
  cfg.quicktapDelayFrames = static_cast<int>(hdr.quicktapDelayFrames);
  cfg.enableSlowTaps = (hdr.moveFlags & TB_V4_MOVE_SLOW_TAPS) != 0U;
  cfg.enablePoleVaults = (hdr.moveFlags & TB_V4_MOVE_POLE_VAULTS) != 0U;
  cfg.enableQuicktaps = (hdr.moveFlags & TB_V4_MOVE_QUICKTAPS) != 0U;
  cfg.enableTucks = (hdr.moveFlags & TB_V4_MOVE_TUCKS) != 0U;
  return cfg;
}

template <typename HdrA, typename HdrB>
inline bool rtMacroMoveRulesMatch(const HdrA &a, const HdrB &b) noexcept {
  return a.reactionTimeFrames == b.reactionTimeFrames
         && a.moveFlags == b.moveFlags
         && a.dpadGapFrames == b.dpadGapFrames
         && a.rotGapFrames == b.rotGapFrames
         && a.quicktapDelayFrames == b.quicktapDelayFrames;
}

struct RtMacroGraph {
  RtMacroGraphHeader header{};
  std::vector<uint32_t> rowPtr;        // size = numCoreBoards + 1
  std::vector<RtMacroAction> actions;  // size = numActions
  std::vector<RtMacroSlot> slots;      // size = numSlots
  std::vector<RtMacroNode> macroNodes; // size = numMacroNodes (may be released after nodeCurPiece)
  std::vector<uint8_t> nodeCurPiece;   // size = numMacroNodes (1 B/node, retained for solver/MC)

  bool isLoaded() const noexcept {
    return std::memcmp(header.magic, RT_MACRO_GRAPH_MAGIC, sizeof(RT_MACRO_GRAPH_MAGIC)) == 0
           && rowPtr.size() == header.numCoreBoards + 1ULL
           && actions.size() == header.numActions
           && slots.size() == header.numSlots
           && nodeCurPiece.size() == header.numMacroNodes;
  }
  bool isStridedProbe() const noexcept {
    return (header.flags & RT_MACRO_GRAPH_FLAG_STRIDED_PROBE) != 0U;
  }
  bool hasDualOpt2() const noexcept { return (header.flags & RT_MACRO_GRAPH_FLAG_DUAL_OPT2) != 0U; }
  size_t numCoreBoards() const noexcept { return static_cast<size_t>(header.numCoreBoards); }
  size_t numActions() const noexcept { return actions.size(); }
  size_t numSlots() const noexcept { return slots.size(); }
  size_t numMacroNodes() const noexcept { return static_cast<size_t>(header.numMacroNodes); }

  void populateNodeCurPiece() {
    nodeCurPiece.resize(macroNodes.size());
    for (size_t i = 0; i < macroNodes.size(); ++i) {
      nodeCurPiece[i] = macroNodes[i].curPiece;
    }
  }
  void releaseMacroNodes() noexcept { std::vector<RtMacroNode>().swap(macroNodes); }
  void releaseTopology() noexcept {
    std::vector<uint32_t>().swap(rowPtr);
    std::vector<RtMacroAction>().swap(actions);
    std::vector<RtMacroSlot>().swap(slots);
  }

  // Linear scan over a board's sorted CSR action slice (at most 7*K = 14 entries).
  uint32_t findActionIndex(uint32_t boardId, uint8_t cd) const noexcept {
    assert(static_cast<size_t>(boardId) + 1 < rowPtr.size());
    const uint32_t begin = rowPtr[boardId];
    const uint32_t end = rowPtr[boardId + 1];
    for (uint32_t idx = begin; idx < end; ++idx) {
      const uint8_t ecd = actions[idx].cd;
      if (ecd == cd) {
        return idx;
      }
      if (ecd > cd) {
        return INVALID_BOARD_ID;
      }
    }
    return INVALID_BOARD_ID;
  }
};

struct RtMacroRolloutLayer {
  RtMacroRolloutHeader header{};
  std::vector<RtMacroEndpoint12> endpoints; // size = numMacroNodes * NUM_PIECES (7 n2 branches)

  bool isLoaded() const noexcept {
    return std::memcmp(header.magic, RT_MACRO_ROLLOUT_MAGIC, sizeof(RT_MACRO_ROLLOUT_MAGIC)) == 0
           && header.numMacroNodes < static_cast<uint64_t>(INVALID_BOARD_ID)
           && endpoints.size() == header.numMacroNodes * static_cast<uint64_t>(NUM_PIECES);
  }
  bool isComplete() const noexcept {
    return isLoaded()
           && (header.flags & RT_MACRO_ROLLOUT_FLAG_COMPLETE) != 0U
           && header.completedNodes == header.numMacroNodes;
  }
  RtWalkerMode walkerMode() const noexcept { return static_cast<RtWalkerMode>(header.walkerMode); }
  const RtMacroEndpoint12 &at(uint32_t macroId, int n2) const noexcept {
    assert(static_cast<uint64_t>(macroId) < header.numMacroNodes);
    assert(n2 >= 0 && n2 < NUM_PIECES);
    return endpoints[static_cast<size_t>(macroId) * NUM_PIECES + static_cast<size_t>(n2)];
  }
};

inline bool peekRtMacroRolloutHeader(const std::string &path, RtMacroRolloutHeader &hdrOut,
                                     std::string *errOut = nullptr) {
  std::ifstream in(path, std::ios::binary);
  if (!in.is_open()) {
    if (errOut) {
      *errOut = "Cannot open SRMRO003 file: " + path;
    }
    return false;
  }
  if (!macro::readAllBinary(in, &hdrOut, sizeof(hdrOut))
      || std::memcmp(hdrOut.magic, RT_MACRO_ROLLOUT_MAGIC, sizeof(RT_MACRO_ROLLOUT_MAGIC)) != 0) {
    if (errOut) {
      *errOut = "Invalid or truncated SRMRO003 header: " + path;
    }
    return false;
  }
  return true;
}

inline uint64_t computeRtMacroGraphHash64(const RtMacroGraphHeader &hdr,
                                          const std::vector<uint32_t> &rowPtr,
                                          const std::vector<RtMacroAction> &actions,
                                          const std::vector<RtMacroSlot> &slots,
                                          const std::vector<RtMacroNode> &macroNodes) noexcept {
  uint64_t gammaBits = 0;
  std::memcpy(&gammaBits, &hdr.gamma, sizeof(gammaBits));
  uint64_t h = 0xCBF29CE484222325ULL;
  h = macro::hashMix64(h, hdr.coreStateHash64);
  h = macro::hashMix64(h, hdr.guideNnHash64);
  h = macro::hashMix64(h, static_cast<uint64_t>(hdr.level));
  h = macro::hashMix64(h, static_cast<uint64_t>(hdr.numDasBuckets));
  h = macro::hashMix64(h, static_cast<uint64_t>(hdr.rngMode));
  h = macro::hashMix64(h, static_cast<uint64_t>(hdr.discountMode));
  h = macro::hashMix64(h, static_cast<uint64_t>(hdr.reactionTimeFrames));
  h = macro::hashMix64(h, static_cast<uint64_t>(hdr.moveFlags));
  h = macro::hashMix64(h, static_cast<uint64_t>(hdr.dpadGapFrames));
  h = macro::hashMix64(h, static_cast<uint64_t>(hdr.rotGapFrames));
  h = macro::hashMix64(h, static_cast<uint64_t>(hdr.quicktapDelayFrames));
  h = macro::hashMix64(h, static_cast<uint64_t>(hdr.flags));
  h = macro::hashMix64(h, gammaBits);
  h = macro::hashMix64(h, hdr.numCoreBoards);
  h = macro::hashMix64(h, hdr.numActions);
  h = macro::hashMix64(h, hdr.numAllOutActions);
  h = macro::hashMix64(h, hdr.numSlots);
  h = macro::hashMix64(h, hdr.numMacroNodes);
  if (!rowPtr.empty()) {
    h = macro::hashBytes64(rowPtr.data(), rowPtr.size() * sizeof(uint32_t), h);
  }
  if (!actions.empty()) {
    h = macro::hashBytes64(actions.data(), actions.size() * sizeof(RtMacroAction), h);
  }
  if (!slots.empty()) {
    h = macro::hashBytes64(slots.data(), slots.size() * sizeof(RtMacroSlot), h);
  }
  if (!macroNodes.empty()) {
    h = macro::hashBytes64(macroNodes.data(), macroNodes.size() * sizeof(RtMacroNode), h);
  }
  return detail::splitmix64Mix(h);
}

inline bool saveRtMacroGraph(const std::string &path, const RtMacroGraph &graph,
                             std::string *errOut) {
  if (graph.rowPtr.size() != graph.header.numCoreBoards + 1ULL
      || graph.actions.size() != graph.header.numActions
      || graph.slots.size() != graph.header.numSlots
      || graph.macroNodes.size() != graph.header.numMacroNodes) {
    if (errOut) {
      *errOut = "RtMacroGraph vector sizes do not match header counts";
    }
    return false;
  }
  RtMacroGraphHeader hdr = graph.header;
  std::memcpy(hdr.magic, RT_MACRO_GRAPH_MAGIC, sizeof(RT_MACRO_GRAPH_MAGIC));
  hdr.graphHash64 =
      computeRtMacroGraphHash64(hdr, graph.rowPtr, graph.actions, graph.slots, graph.macroNodes);

  return detail::writeFileAtomically(
      path,
      [&](std::ofstream &out, const std::string &tmpPath, std::string *writeErr) -> bool {
        const bool ok = macro::writeAllBinary(out, &hdr, sizeof(hdr))
                        && macro::writeAllBinary(out, graph.rowPtr.data(),
                                                 graph.rowPtr.size() * sizeof(uint32_t))
                        && macro::writeAllBinary(out, graph.actions.data(),
                                                 graph.actions.size() * sizeof(RtMacroAction))
                        && macro::writeAllBinary(out, graph.slots.data(),
                                                 graph.slots.size() * sizeof(RtMacroSlot))
                        && macro::writeAllBinary(out, graph.macroNodes.data(),
                                                 graph.macroNodes.size() * sizeof(RtMacroNode));
        if (!ok && writeErr) {
          *writeErr = "Failed writing SRMAC003 payload to " + tmpPath;
        }
        return ok;
      },
      "SRMAC003", errOut);
}

inline bool loadRtMacroGraph(const std::string &path, RtMacroGraph &out, std::string *errOut) {
  out = RtMacroGraph{};
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in.is_open()) {
    if (errOut) {
      *errOut = "Cannot open SRMAC003 file: " + path;
    }
    return false;
  }
  const std::streamoff fileSizeOff = in.tellg();
  if (fileSizeOff < static_cast<std::streamoff>(sizeof(RtMacroGraphHeader))) {
    if (errOut) {
      *errOut = "SRMAC003 file is truncated (< header size): " + path;
    }
    return false;
  }
  const uint64_t fileSize = static_cast<uint64_t>(fileSizeOff);
  in.seekg(0, std::ios::beg);

  RtMacroGraphHeader hdr{};
  if (!macro::readAllBinary(in, &hdr, sizeof(hdr))) {
    if (errOut) {
      *errOut = "Failed reading SRMAC003 header: " + path;
    }
    return false;
  }
  if (std::memcmp(hdr.magic, RT_MACRO_GRAPH_MAGIC, sizeof(RT_MACRO_GRAPH_MAGIC)) != 0) {
    if (errOut) {
      *errOut = "Invalid SRMAC003 magic in " + path;
    }
    return false;
  }
  if (hdr.level != 18U && hdr.level != 19U && hdr.level != 29U) {
    if (errOut) {
      *errOut = "Unsupported level in SRMAC003 header";
    }
    return false;
  }
  if (hdr.numDasBuckets != 2U) {
    if (errOut) {
      *errOut = "SRMAC003 requires K=2 DAS buckets";
    }
    return false;
  }
  if (hdr.rngMode > 1U || hdr.discountMode > 1U) {
    if (errOut) {
      *errOut = "Invalid rngMode/discountMode in SRMAC003 header";
    }
    return false;
  }
  if (!std::isfinite(hdr.gamma) || hdr.gamma <= 0.0 || hdr.gamma > 1.0) {
    if (errOut) {
      *errOut = "Invalid gamma in SRMAC003 header";
    }
    return false;
  }
  if ((hdr.flags & ~RT_MACRO_GRAPH_FLAGS_MASK) != 0U) {
    if (errOut) {
      *errOut = "Unknown flags in SRMAC003 header";
    }
    return false;
  }
  if (hdr.numAllOutActions > hdr.numActions) {
    if (errOut) {
      *errOut = "SRMAC003 numAllOutActions > numActions";
    }
    return false;
  }
  if ((hdr.flags & RT_MACRO_GRAPH_FLAG_DUAL_OPT2) == 0U && hdr.numAllOutActions != hdr.numActions) {
    if (errOut) {
      *errOut = "SRMAC003 non-dual graph has non-allOut actions";
    }
    return false;
  }
  if (!moveConfigFromRtMacroHeader(hdr).isValid()) {
    if (errOut) {
      *errOut = "Invalid move search config in SRMAC003 header";
    }
    return false;
  }
  if (hdr.numCoreBoards >= static_cast<uint64_t>(INVALID_BOARD_ID)
      || hdr.numActions >= static_cast<uint64_t>(INVALID_BOARD_ID)
      || hdr.numSlots >= static_cast<uint64_t>(INVALID_BOARD_ID)
      || hdr.numMacroNodes >= static_cast<uint64_t>(INVALID_BOARD_ID)) {
    if (errOut) {
      *errOut = "SRMAC003 counts exceed 32-bit CSR limits";
    }
    return false;
  }

  const uint64_t rowPtrBytes = (hdr.numCoreBoards + 1ULL) * sizeof(uint32_t);
  const uint64_t actionsBytes = hdr.numActions * sizeof(RtMacroAction);
  const uint64_t slotsBytes = hdr.numSlots * sizeof(RtMacroSlot);
  const uint64_t nodesBytes = hdr.numMacroNodes * sizeof(RtMacroNode);
  const uint64_t expectedSize =
      sizeof(RtMacroGraphHeader) + rowPtrBytes + actionsBytes + slotsBytes + nodesBytes;
  if (fileSize != expectedSize) {
    if (errOut) {
      *errOut = "SRMAC003 file size mismatch (expected "
                + std::to_string(expectedSize)
                + ", got "
                + std::to_string(fileSize)
                + ")";
    }
    return false;
  }

  out.header = hdr;
  out.rowPtr.resize(static_cast<size_t>(hdr.numCoreBoards + 1ULL));
  out.actions.resize(static_cast<size_t>(hdr.numActions));
  out.slots.resize(static_cast<size_t>(hdr.numSlots));
  out.macroNodes.resize(static_cast<size_t>(hdr.numMacroNodes));

  if (!macro::readAllBinary(in, out.rowPtr.data(), static_cast<size_t>(rowPtrBytes))
      || !macro::readAllBinary(in, out.actions.data(), static_cast<size_t>(actionsBytes))
      || !macro::readAllBinary(in, out.slots.data(), static_cast<size_t>(slotsBytes))
      || !macro::readAllBinary(in, out.macroNodes.data(), static_cast<size_t>(nodesBytes))) {
    out = RtMacroGraph{};
    if (errOut) {
      *errOut = "Failed reading SRMAC003 payload: " + path;
    }
    return false;
  }

  for (size_t i = 0; i < out.macroNodes.size(); ++i) {
    const RtMacroNode &nd = out.macroNodes[i];
    if (!isValidRawBoard25(nd.board)
        || nd.curPiece >= static_cast<uint8_t>(NUM_PIECES)
        || nd.dasBucket >= static_cast<uint8_t>(hdr.numDasBuckets)
        || nd.reserved != 0U) {
      out = RtMacroGraph{};
      if (errOut) {
        *errOut = "Invalid RtMacroNode at index " + std::to_string(i);
      }
      return false;
    }
    if (i > 0 && !(out.macroNodes[i - 1] < nd)) {
      out = RtMacroGraph{};
      if (errOut) {
        *errOut = "SRMAC003 macroNodes are not strictly sorted ascending";
      }
      return false;
    }
  }

  if (out.rowPtr[0] != 0U || out.rowPtr.back() != static_cast<uint32_t>(hdr.numActions)) {
    out = RtMacroGraph{};
    if (errOut) {
      *errOut = "Corrupt SRMAC003 rowPtr endpoints";
    }
    return false;
  }
  const int vpb = NUM_PIECES * static_cast<int>(hdr.numDasBuckets);
  uint64_t allOutCount = 0;
  for (uint64_t b = 0; b < hdr.numCoreBoards; ++b) {
    const uint32_t beg = out.rowPtr[static_cast<size_t>(b)];
    const uint32_t end = out.rowPtr[static_cast<size_t>(b + 1)];
    if (beg > end || end > hdr.numActions) {
      out = RtMacroGraph{};
      if (errOut) {
        *errOut = "Non-monotonic SRMAC003 rowPtr";
      }
      return false;
    }
    for (uint32_t a = beg; a < end; ++a) {
      const RtMacroAction &act = out.actions[a];
      if (act.cd >= static_cast<uint8_t>(vpb)
          || act.slotCount == 0U
          || act.slotCount > static_cast<uint8_t>(NUM_PIECES)
          || (act.flags & ~RT_MACRO_ACTION_FLAGS_MASK) != 0U
          || act.reserved != 0U
          || act.reserved2 != 0U
          || static_cast<uint64_t>(act.slotBegin) + static_cast<uint64_t>(act.slotCount)
                 > hdr.numSlots) {
        out = RtMacroGraph{};
        if (errOut) {
          *errOut = "Corrupt RtMacroAction at index " + std::to_string(a);
        }
        return false;
      }
      if (a > beg && act.cd <= out.actions[a - 1].cd) {
        out = RtMacroGraph{};
        if (errOut) {
          *errOut = "SRMAC003 actions not strictly sorted by cd";
        }
        return false;
      }
      if (act.isAllOut()) {
        ++allOutCount;
      }
      for (uint8_t si = 0; si < act.slotCount; ++si) {
        const RtMacroSlot &sl = out.slots[act.slotBegin + si];
        if (sl.macroId >= hdr.numMacroNodes
            || sl.nextP >= static_cast<uint8_t>(NUM_PIECES)
            || sl.lc1 > 4U
            || sl.kb1 >= static_cast<uint8_t>(hdr.numDasBuckets)
            || sl.flags != 0U) {
          out = RtMacroGraph{};
          if (errOut) {
            *errOut = "Corrupt RtMacroSlot at index " + std::to_string(act.slotBegin + si);
          }
          return false;
        }
        const RtMacroNode &nd = out.macroNodes[sl.macroId];
        if (nd.curPiece != sl.nextP || nd.dasBucket != sl.kb1) {
          out = RtMacroGraph{};
          if (errOut) {
            *errOut = "SRMAC003 slot (nextP, kb1) mismatches target RtMacroNode";
          }
          return false;
        }
        if (si > 0 && sl.nextP <= out.slots[act.slotBegin + si - 1].nextP) {
          out = RtMacroGraph{};
          if (errOut) {
            *errOut = "SRMAC003 action slots not strictly sorted by nextP";
          }
          return false;
        }
      }
    }
  }
  if (allOutCount != hdr.numAllOutActions) {
    out = RtMacroGraph{};
    if (errOut) {
      *errOut = "SRMAC003 numAllOutActions header mismatch";
    }
    return false;
  }
  const uint64_t calcHash =
      computeRtMacroGraphHash64(hdr, out.rowPtr, out.actions, out.slots, out.macroNodes);
  if (calcHash != hdr.graphHash64) {
    out = RtMacroGraph{};
    if (errOut) {
      *errOut = "SRMAC003 graphHash64 checksum mismatch";
    }
    return false;
  }
  out.populateNodeCurPiece();
  return true;
}

inline bool saveRtMacroRolloutLayer(const std::string &path, const RtMacroRolloutLayer &layer,
                                    std::string *errOut) {
  if (layer.header.numMacroNodes >= static_cast<uint64_t>(INVALID_BOARD_ID)
      || layer.endpoints.size() != layer.header.numMacroNodes * static_cast<uint64_t>(NUM_PIECES)) {
    if (errOut) {
      *errOut = "RtMacroRolloutLayer endpoints size mismatch";
    }
    return false;
  }
  RtMacroRolloutHeader hdr = layer.header;
  std::memcpy(hdr.magic, RT_MACRO_ROLLOUT_MAGIC, sizeof(RT_MACRO_ROLLOUT_MAGIC));
  return detail::writeFileAtomically(
      path,
      [&](std::ofstream &out, const std::string &tmpPath, std::string *writeErr) -> bool {
        const bool ok =
            macro::writeAllBinary(out, &hdr, sizeof(hdr))
            && macro::writeAllBinary(out, layer.endpoints.data(),
                                     layer.endpoints.size() * sizeof(RtMacroEndpoint12));
        if (!ok && writeErr) {
          *writeErr = "Failed writing SRMRO003 payload to " + tmpPath;
        }
        return ok;
      },
      "SRMRO003", errOut);
}

inline bool loadRtMacroRolloutLayer(const std::string &path, RtMacroRolloutLayer &out,
                                    std::string *errOut, bool allowIncomplete = false) {
  out = RtMacroRolloutLayer{};
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in.is_open()) {
    if (errOut) {
      *errOut = "Cannot open SRMRO003 file: " + path;
    }
    return false;
  }
  const std::streamoff fileSizeOff = in.tellg();
  if (fileSizeOff < static_cast<std::streamoff>(sizeof(RtMacroRolloutHeader))) {
    if (errOut) {
      *errOut = "SRMRO003 file is truncated (< header size): " + path;
    }
    return false;
  }
  const uint64_t fileSize = static_cast<uint64_t>(fileSizeOff);
  in.seekg(0, std::ios::beg);

  RtMacroRolloutHeader hdr{};
  if (!macro::readAllBinary(in, &hdr, sizeof(hdr))) {
    if (errOut) {
      *errOut = "Failed reading SRMRO003 header: " + path;
    }
    return false;
  }
  if (std::memcmp(hdr.magic, RT_MACRO_ROLLOUT_MAGIC, sizeof(RT_MACRO_ROLLOUT_MAGIC)) != 0) {
    if (errOut) {
      *errOut = "Invalid SRMRO003 magic in " + path;
    }
    return false;
  }
  if (hdr.level != 18U && hdr.level != 19U && hdr.level != 29U) {
    if (errOut) {
      *errOut = "Unsupported level in SRMRO003 header";
    }
    return false;
  }
  if (hdr.numDasBuckets != 2U || hdr.rngMode > 1U || hdr.discountMode > 1U) {
    if (errOut) {
      *errOut = "Invalid K/rngMode/discountMode in SRMRO003 header";
    }
    return false;
  }
  if (!moveConfigFromRtMacroHeader(hdr).isValid()) {
    if (errOut) {
      *errOut = "Invalid move search config in SRMRO003 header";
    }
    return false;
  }
  if (!std::isfinite(hdr.gamma) || hdr.gamma <= 0.0 || hdr.gamma > 1.0) {
    if (errOut) {
      *errOut = "Invalid gamma in SRMRO003 header";
    }
    return false;
  }
  if (hdr.hMax == 0U || hdr.hMax > static_cast<uint32_t>(macro::MACRO_MAX_HMAX)) {
    if (errOut) {
      *errOut = "Invalid hMax in SRMRO003 header";
    }
    return false;
  }
  if (!isValidRtWalkerMode(hdr.walkerMode) || (hdr.flags & ~RT_MACRO_ROLLOUT_FLAGS_MASK) != 0U) {
    if (errOut) {
      *errOut = "Invalid walkerMode or flags in SRMRO003 header";
    }
    return false;
  }
  if (hdr.numCoreBoards >= static_cast<uint64_t>(INVALID_BOARD_ID)
      || hdr.numMacroNodes >= static_cast<uint64_t>(INVALID_BOARD_ID)) {
    if (errOut) {
      *errOut = "SRMRO003 numCoreBoards/numMacroNodes exceeds 32-bit bounds";
    }
    return false;
  }
  if (hdr.completedNodes > hdr.numMacroNodes) {
    if (errOut) {
      *errOut = "SRMRO003 completedNodes > numMacroNodes";
    }
    return false;
  }
  const bool markedComplete = (hdr.flags & RT_MACRO_ROLLOUT_FLAG_COMPLETE) != 0U;
  if (markedComplete && hdr.completedNodes != hdr.numMacroNodes) {
    if (errOut) {
      *errOut = "SRMRO003 marked COMPLETE with completedNodes < numMacroNodes";
    }
    return false;
  }
  if (!allowIncomplete && (!markedComplete || hdr.completedNodes != hdr.numMacroNodes)) {
    if (errOut) {
      *errOut = "SRMRO003 rollout layer is incomplete (resume with --mode=rollout first): " + path;
    }
    return false;
  }
  const uint64_t expectedCompletedEp = hdr.completedNodes * static_cast<uint64_t>(NUM_PIECES);
  if (hdr.reenteredCount > expectedCompletedEp
      || hdr.diedCount > expectedCompletedEp - hdr.reenteredCount
      || hdr.reenteredCount + hdr.diedCount + hdr.timeoutCount != expectedCompletedEp) {
    if (errOut) {
      *errOut = "SRMRO003 outcome counts do not sum to completedNodes * 7";
    }
    return false;
  }

  const uint64_t expectedEp = hdr.numMacroNodes * static_cast<uint64_t>(NUM_PIECES);
  const uint64_t expectedBytes =
      sizeof(RtMacroRolloutHeader) + expectedEp * sizeof(RtMacroEndpoint12);
  if (fileSize != expectedBytes) {
    if (errOut) {
      *errOut = "SRMRO003 file size mismatch";
    }
    return false;
  }

  out.header = hdr;
  out.endpoints.resize(static_cast<size_t>(expectedEp));
  if (!macro::readAllBinary(in, out.endpoints.data(),
                            static_cast<size_t>(expectedEp * sizeof(RtMacroEndpoint12)))) {
    out = RtMacroRolloutLayer{};
    if (errOut) {
      *errOut = "Failed reading SRMRO003 endpoints: " + path;
    }
    return false;
  }

  const size_t checkEp = static_cast<size_t>(expectedCompletedEp);
  uint64_t actualReentered = 0ULL;
  for (size_t i = 0; i < checkEp; ++i) {
    const RtMacroEndpoint12 &ep = out.endpoints[i];
    if (!std::isfinite(ep.statDiscReward) || ep.statDiscReward < 0.0f) {
      out = RtMacroRolloutLayer{};
      if (errOut) {
        *errOut = "Non-finite or negative statDiscReward in SRMRO003";
      }
      return false;
    }
    if (ep.dPieces() > hdr.hMax) {
      out = RtMacroRolloutLayer{};
      if (errOut) {
        *errOut = "SRMRO003 endpoint dPieces exceeds hMax";
      }
      return false;
    }
    if (ep.isReentered()) {
      ++actualReentered;
      if (ep.reentryBoardId >= hdr.numCoreBoards
          || ep.reentryCurPiece() >= NUM_PIECES
          || ep.reentryDasBucket() >= static_cast<int>(hdr.numDasBuckets)
          || ep.dPieces() == 0U) {
        out = RtMacroRolloutLayer{};
        if (errOut) {
          *errOut = "Out-of-range or zero-step reentry target in SRMRO003";
        }
        return false;
      }
    }
  }
  if (actualReentered != hdr.reenteredCount) {
    out = RtMacroRolloutLayer{};
    if (errOut) {
      *errOut = "SRMRO003 reenteredCount header disagrees with endpoint payload";
    }
    return false;
  }
  return true;
}

inline bool validateRtRolloutHeaderMatchesGraph(const RtMacroRolloutHeader &lh,
                                                const RtMacroGraphHeader &gh, std::string *errOut) {
  if ((lh.flags & RT_MACRO_ROLLOUT_FLAG_COMPLETE) == 0U || lh.completedNodes != lh.numMacroNodes) {
    if (errOut) {
      *errOut = "SRMRO003 rollout layer is not complete";
    }
    return false;
  }
  if (lh.graphHash64 != gh.graphHash64
      || lh.numCoreBoards != gh.numCoreBoards
      || lh.numMacroNodes != gh.numMacroNodes
      || lh.level != gh.level
      || lh.numDasBuckets != gh.numDasBuckets
      || lh.rngMode != gh.rngMode
      || lh.discountMode != gh.discountMode
      || std::abs(lh.gamma - gh.gamma) > 1e-12
      || !rtMacroMoveRulesMatch(lh, gh)) {
    if (errOut) {
      *errOut = "SRMRO003 rollout layer metadata/graphHash64 does not match SRMAC003 graph";
    }
    return false;
  }
  return true;
}

inline bool validateRtRolloutPolicyParity(const RtMacroRolloutHeader &a,
                                          const RtMacroRolloutHeader &b, std::string *errOut) {
  if (a.walkerMode != b.walkerMode || a.hMax != b.hMax || a.guideNnHash64 != b.guideNnHash64) {
    if (errOut) {
      *errOut = "SRMRO003 rollout layers disagree on walkerMode, hMax, or guideNnHash64";
    }
    return false;
  }
  return true;
}

inline bool validateRtRolloutFileHeader(const std::string &path, RtMacroRolloutHeader &hdrOut,
                                        std::string *errOut, bool allowIncomplete = false) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in.is_open()) {
    if (errOut) {
      *errOut = "Cannot open SRMRO003 file: " + path;
    }
    return false;
  }
  const std::streamoff fileSizeOff = in.tellg();
  if (fileSizeOff < static_cast<std::streamoff>(sizeof(RtMacroRolloutHeader))) {
    if (errOut) {
      *errOut = "SRMRO003 file is truncated (< header size): " + path;
    }
    return false;
  }
  const uint64_t fileSize = static_cast<uint64_t>(fileSizeOff);
  in.seekg(0, std::ios::beg);
  if (!macro::readAllBinary(in, &hdrOut, sizeof(hdrOut))
      || std::memcmp(hdrOut.magic, RT_MACRO_ROLLOUT_MAGIC, sizeof(RT_MACRO_ROLLOUT_MAGIC)) != 0) {
    if (errOut) {
      *errOut = "Invalid SRMRO003 magic in " + path;
    }
    return false;
  }
  if (hdrOut.level != 18U && hdrOut.level != 19U && hdrOut.level != 29U) {
    if (errOut) {
      *errOut = "Unsupported level in SRMRO003 header";
    }
    return false;
  }
  if (hdrOut.numDasBuckets != 2U || hdrOut.rngMode > 1U || hdrOut.discountMode > 1U) {
    if (errOut) {
      *errOut = "Invalid K/rngMode/discountMode in SRMRO003 header";
    }
    return false;
  }
  if (!moveConfigFromRtMacroHeader(hdrOut).isValid()
      || !std::isfinite(hdrOut.gamma)
      || hdrOut.gamma <= 0.0
      || hdrOut.gamma > 1.0
      || hdrOut.hMax == 0U
      || hdrOut.hMax > static_cast<uint32_t>(macro::MACRO_MAX_HMAX)
      || hdrOut.walkerMode > static_cast<uint32_t>(RtWalkerMode::Ply2PostAdj)
      || hdrOut.numMacroNodes >= static_cast<uint64_t>(INVALID_BOARD_ID)
      || hdrOut.completedNodes > hdrOut.numMacroNodes) {
    if (errOut) {
      *errOut = "Invalid metadata or counts in SRMRO003 header: " + path;
    }
    return false;
  }
  const bool completeFlag = (hdrOut.flags & RT_MACRO_ROLLOUT_FLAG_COMPLETE) != 0U;
  if (!allowIncomplete && (!completeFlag || hdrOut.completedNodes != hdrOut.numMacroNodes)) {
    if (errOut) {
      *errOut = "SRMRO003 file is incomplete ("
                + std::to_string(hdrOut.completedNodes)
                + "/"
                + std::to_string(hdrOut.numMacroNodes)
                + "): "
                + path;
    }
    return false;
  }
  if (completeFlag && hdrOut.completedNodes != hdrOut.numMacroNodes) {
    if (errOut) {
      *errOut = "SRMRO003 COMPLETE flag set but completedNodes != numMacroNodes: " + path;
    }
    return false;
  }
  const uint64_t expectedEp = hdrOut.completedNodes * static_cast<uint64_t>(NUM_PIECES);
  if (hdrOut.reenteredCount + hdrOut.diedCount + hdrOut.timeoutCount != expectedEp) {
    if (errOut) {
      *errOut = "SRMRO003 outcome counts do not sum to completedNodes * 7: " + path;
    }
    return false;
  }
  const uint64_t expectedSize =
      sizeof(RtMacroRolloutHeader)
      + hdrOut.numMacroNodes * static_cast<uint64_t>(NUM_PIECES) * sizeof(RtMacroEndpoint12);
  if (fileSize != expectedSize) {
    if (errOut) {
      *errOut = "SRMRO003 file size mismatch in " + path;
    }
    return false;
  }
  return true;
}

// Streaming low-RAM validator for resuming a partial SRMRO003 without allocating numNodes * 84 B.
inline bool validateRtRolloutFileStreaming(const std::string &path, RtMacroRolloutHeader &hdrOut,
                                           std::string *errOut, bool allowIncomplete = true) {
  if (!validateRtRolloutFileHeader(path, hdrOut, errOut, allowIncomplete)) {
    return false;
  }
  std::ifstream in(path, std::ios::binary);
  if (!in.is_open()) {
    if (errOut) {
      *errOut = "Cannot reopen SRMRO003 file: " + path;
    }
    return false;
  }
  in.seekg(static_cast<std::streamoff>(sizeof(RtMacroRolloutHeader)), std::ios::beg);
  constexpr uint64_t CHUNK_NODES = 65536ULL;
  std::vector<RtMacroEndpoint12> buf(static_cast<size_t>(CHUNK_NODES) * NUM_PIECES);
  uint64_t actualReentered = 0;
  for (uint64_t n0 = 0; n0 < hdrOut.completedNodes; n0 += CHUNK_NODES) {
    const uint64_t cntNodes = std::min(CHUNK_NODES, hdrOut.completedNodes - n0);
    const size_t cntEp = static_cast<size_t>(cntNodes) * NUM_PIECES;
    if (!macro::readAllBinary(in, buf.data(), cntEp * sizeof(RtMacroEndpoint12))) {
      if (errOut) {
        *errOut = "Failed streaming SRMRO003 payload: " + path;
      }
      return false;
    }
    for (size_t i = 0; i < cntEp; ++i) {
      const RtMacroEndpoint12 &ep = buf[i];
      if (!std::isfinite(ep.statDiscReward)
          || ep.statDiscReward < 0.0f
          || ep.dPieces() > hdrOut.hMax) {
        if (errOut) {
          *errOut = "Invalid endpoint value or dPieces in SRMRO003: " + path;
        }
        return false;
      }
      if (ep.isReentered()) {
        ++actualReentered;
        if (ep.reentryBoardId >= hdrOut.numCoreBoards
            || ep.reentryCurPiece() >= NUM_PIECES
            || ep.reentryDasBucket() >= static_cast<int>(hdrOut.numDasBuckets)
            || ep.dPieces() == 0U) {
          if (errOut) {
            *errOut = "Out-of-range or zero-step reentry target in SRMRO003: " + path;
          }
          return false;
        }
      }
    }
  }
  if (actualReentered != hdrOut.reenteredCount) {
    if (errOut) {
      *errOut = "SRMRO003 reenteredCount disagrees with streamed payload: " + path;
    }
    return false;
  }
  return true;
}

// Streams ONLY the requested sorted `activeIds` subset from an SRMRO003 file for low-RAM Double-Q.
inline bool loadRtMacroRolloutActiveSubset(const std::string &path,
                                           const RtMacroGraphHeader &graphHdr,
                                           const RtMacroRolloutHeader &refPolicyHdr,
                                           const std::vector<uint32_t> &activeIds,
                                           std::vector<RtMacroEndpoint12> &subsetOut,
                                           std::string *errOut) {
  RtMacroRolloutHeader hdr{};
  if (!validateRtRolloutFileHeader(path, hdr, errOut, /*allowIncomplete=*/false)
      || !validateRtRolloutHeaderMatchesGraph(hdr, graphHdr, errOut)
      || !validateRtRolloutPolicyParity(hdr, refPolicyHdr, errOut)) {
    return false;
  }
  subsetOut.resize(activeIds.size() * NUM_PIECES);
  if (activeIds.empty()) {
    return true;
  }
  std::ifstream in(path, std::ios::binary);
  if (!in.is_open()) {
    if (errOut) {
      *errOut = "Cannot open SRMRO003 file: " + path;
    }
    return false;
  }
  constexpr size_t NODE_BYTES = static_cast<size_t>(NUM_PIECES) * sizeof(RtMacroEndpoint12);
  // Coalesce contiguous runs of activeIds for sequential disk reads.
  size_t i = 0;
  while (i < activeIds.size()) {
    const uint32_t startId = activeIds[i];
    size_t j = i + 1;
    while (j < activeIds.size() && activeIds[j] == startId + static_cast<uint32_t>(j - i)) {
      ++j;
    }
    const size_t runLen = j - i;
    const std::streamoff off = static_cast<std::streamoff>(
        sizeof(RtMacroRolloutHeader) + static_cast<uint64_t>(startId) * NODE_BYTES);
    in.seekg(off, std::ios::beg);
    RtMacroEndpoint12 *dst = &subsetOut[i * NUM_PIECES];
    if (!macro::readAllBinary(in, dst, runLen * NODE_BYTES)) {
      subsetOut.clear();
      if (errOut) {
        *errOut = "Failed reading active SRMRO003 endpoints from " + path;
      }
      return false;
    }
    for (size_t k = 0; k < runLen * NUM_PIECES; ++k) {
      const RtMacroEndpoint12 &ep = dst[k];
      if (!std::isfinite(ep.statDiscReward)
          || ep.statDiscReward < 0.0f
          || ep.dPieces() > hdr.hMax) {
        subsetOut.clear();
        if (errOut) {
          *errOut = "Corrupt active endpoint in SRMRO003: " + path;
        }
        return false;
      }
      if (ep.isReentered()
          && (ep.reentryBoardId >= hdr.numCoreBoards
              || ep.reentryCurPiece() >= NUM_PIECES
              || ep.reentryDasBucket() >= static_cast<int>(hdr.numDasBuckets)
              || ep.dPieces() == 0U)) {
        subsetOut.clear();
        if (errOut) {
          *errOut = "Out-of-range active reentry target in SRMRO003: " + path;
        }
        return false;
      }
    }
    i = j;
  }
  return true;
}

inline bool validateRtRolloutLayerMatchesGraph(const RtMacroRolloutLayer &layer,
                                               const RtMacroGraph &graph, std::string *errOut) {
  if (!layer.isComplete()) {
    if (errOut) {
      *errOut = "SRMRO003 rollout layer is not complete";
    }
    return false;
  }
  return validateRtRolloutHeaderMatchesGraph(layer.header, graph.header, errOut);
}

// Precomputed cumulative stationary discount powers for (dLines in [0..63], dPieces in [0..127]).
struct RtMacroDiscPowers {
  std::array<double, 64> linePow{};
  std::array<double, 128> piecePow{};

  static RtMacroDiscPowers make(double gamma, DiscountMode mode) noexcept {
    RtMacroDiscPowers p{};
    p.linePow[0] = 1.0;
    p.piecePow[0] = 1.0;
    if (mode == DiscountMode::PerLine) {
      for (size_t i = 1; i < p.linePow.size(); ++i) {
        p.linePow[i] = p.linePow[i - 1] * gamma;
      }
      for (size_t i = 1; i < p.piecePow.size(); ++i) {
        p.piecePow[i] = p.piecePow[i - 1] * PER_LINE_STEP_TIEBREAK;
      }
    } else {
      for (size_t i = 1; i < p.linePow.size(); ++i) {
        p.linePow[i] = 1.0;
      }
      for (size_t i = 1; i < p.piecePow.size(); ++i) {
        p.piecePow[i] = p.piecePow[i - 1] * gamma;
      }
    }
    return p;
  }

  double factor(uint8_t dLines, uint8_t dPieces) const noexcept {
    const size_t dl = std::min<size_t>(dLines, linePow.size() - 1);
    const size_t dp = std::min<size_t>(dPieces, piecePow.size() - 1);
    return linePow[dl] * piecePow[dp];
  }
};

// Computes E[V_macro(macroId)] across all loaded rollout layers and all 7 stratified n2 branches
// weighted by exact P(n2 | nodeCurPiece[macroId]). Uses dynamic atomic chunking and contiguous
// per-layer scans with software prefetching on vCur to eliminate sorted-order stragglers.
inline void computeRtMacroEndpointMeans(const std::vector<const RtMacroRolloutLayer *> &layers,
                                        const std::vector<uint8_t> &nodeCurPiece, int K,
                                        const double *__restrict__ vCur,
                                        const detail::TransitionProbMatrix &transProb,
                                        const RtMacroDiscPowers &discPow,
                                        detail::PersistentWorkerPool &pool,
                                        size_t /*minParallelItems*/, std::vector<double> &vMacroOut,
                                        const std::vector<uint32_t> *activeIds = nullptr) {
  const size_t numNodes = nodeCurPiece.size();
  const size_t numLayers = layers.size();
  const size_t vpb = static_cast<size_t>(NUM_PIECES * K);
  if (vMacroOut.size() != numNodes) {
    vMacroOut.assign(numNodes, 0.0);
  }
  if (numNodes == 0 || numLayers == 0) {
    return;
  }
  const double invL = 1.0 / static_cast<double>(numLayers);
  const size_t workCount = (activeIds != nullptr) ? activeIds->size() : numNodes;
  if (workCount == 0) {
    return;
  }

  const RtMacroEndpoint12 *layerPtrs[macro::MACRO_MAX_ROLLOUT_LAYERS];
  assert(numLayers <= macro::MACRO_MAX_ROLLOUT_LAYERS);
  for (size_t l = 0; l < numLayers; ++l) {
    layerPtrs[l] = layers[l]->endpoints.data();
  }

  constexpr size_t CHUNK = 2048U;
  std::atomic<size_t> nextIdx{0};
  pool.run([&](int /*tid*/) {
    while (true) {
      const size_t beg = nextIdx.fetch_add(CHUNK, std::memory_order_relaxed);
      if (beg >= workCount) {
        break;
      }
      const size_t end = std::min(workCount, beg + CHUNK);
      for (size_t idx = beg; idx < end; ++idx) {
        const uint32_t mid =
            (activeIds != nullptr) ? (*activeIds)[idx] : static_cast<uint32_t>(idx);
        const int curP = static_cast<int>(nodeCurPiece[mid]);
        const auto &probs = transProb[static_cast<size_t>(curP)];
        const size_t baseOff = static_cast<size_t>(mid) * NUM_PIECES;

        // Software prefetch the next macro-node's layer-0 reentry targets one step ahead.
        if (idx + 1 < end) {
          const uint32_t nextMid =
              (activeIds != nullptr) ? (*activeIds)[idx + 1] : static_cast<uint32_t>(idx + 1);
          const RtMacroEndpoint12 *nextEp =
              layerPtrs[0] + static_cast<size_t>(nextMid) * NUM_PIECES;
          for (int n2 = 0; n2 < NUM_PIECES; ++n2) {
            if (nextEp[n2].isReentered()) {
              __builtin_prefetch(vCur + static_cast<size_t>(nextEp[n2].reentryBoardId) * vpb, 0, 1);
            }
          }
        }

        double accN2[NUM_PIECES] = {};
        for (size_t l = 0; l < numLayers; ++l) {
          const RtMacroEndpoint12 *epRow = layerPtrs[l] + baseOff;
          for (int n2 = 0; n2 < NUM_PIECES; ++n2) {
            const RtMacroEndpoint12 &ep = epRow[n2];
            double val = static_cast<double>(ep.statDiscReward);
            if (ep.isReentered()) {
              const size_t vOff = static_cast<size_t>(ep.reentryBoardId) * vpb
                                  + static_cast<size_t>(
                                      rtValueIndex(ep.reentryCurPiece(), ep.reentryDasBucket(), K));
              val += discPow.factor(ep.dLines(), ep.dPieces()) * vCur[vOff];
            }
            accN2[n2] += val;
          }
        }
        double ev = 0.0;
        for (int n2 = 0; n2 < NUM_PIECES; ++n2) {
          ev += probs[static_cast<size_t>(n2)] * (accN2[n2] * invL);
        }
        vMacroOut[mid] = ev;
      }
    }
  });
}

} // namespace das::rt_macro

#endif // DAS_TABLEBASE_RT_MACRO_GRAPH_HPP
