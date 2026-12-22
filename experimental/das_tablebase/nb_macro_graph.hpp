#ifndef DAS_TABLEBASE_NB_MACRO_GRAPH_HPP
#define DAS_TABLEBASE_NB_MACRO_GRAPH_HPP

// Policy-Closed MDP Macro-Transition Graph (SRMAC002) & Additive Rollout Layers (SRMRO002)
// for 20-row Next-Box tablebases.
//
// Strictly NN-free: solver_20row.hpp includes only this header, physically isolating Closed-MDP
// value iteration from NNUE headers. NN-guided discovery and live rollout execution live in
// nb_macro_rollout.hpp.

#include "board_key.hpp"
#include "core_20row.hpp"
#include "tablebase_io_20row.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <type_traits>
#include <vector>

namespace das::macro {

inline constexpr char MACRO_GRAPH_MAGIC[8] = {'S', 'R', 'M', 'A', 'C', '0', '0', '2'};
inline constexpr char MACRO_ROLLOUT_MAGIC[8] = {'S', 'R', 'M', 'R', 'O', '0', '0', '2'};

inline constexpr uint32_t MACRO_DEAD_ID = UINT32_MAX;
inline constexpr uint32_t MACRO_GRAPH_FLAG_DUAL_OPT2 = 1U << 0;
inline constexpr uint32_t MACRO_GRAPH_FLAGS_MASK = MACRO_GRAPH_FLAG_DUAL_OPT2;

inline constexpr uint8_t MACRO_EDGE_FLAG_ALLOUT = 1U << 0;
inline constexpr uint8_t MACRO_EDGE_FLAGS_MASK = MACRO_EDGE_FLAG_ALLOUT;

inline constexpr uint32_t MACRO_ROLLOUT_FLAG_COMPLETE = 1U << 0;
inline constexpr uint32_t MACRO_ROLLOUT_FLAG_FORCE_SNAP = 1U << 1;
inline constexpr uint32_t MACRO_ROLLOUT_FLAGS_MASK =
    MACRO_ROLLOUT_FLAG_COMPLETE | MACRO_ROLLOUT_FLAG_FORCE_SNAP;

inline constexpr int MACRO_MAX_HMAX =
    100; // Guarantees dLines <= 60 <= 63 and dPieces <= 100 <= 127
inline constexpr int MACRO_MAX_BEAM_WIDTH = 16;
inline constexpr int MACRO_MAX_CRISIS_BEAM = 999; // >= MAX_PLACEMENTS expands full 2-ply on crisis
inline constexpr size_t MACRO_MAX_ROLLOUT_LAYERS = 32;
inline constexpr uint8_t MACRO_MAX_PACKED_LINES = 63U;
inline constexpr uint8_t MACRO_MAX_PACKED_PIECES = 127U;

// Exact integer line-clear rewards in 1/60 Tetris-equivalents (NES base points / 20).
inline constexpr uint16_t REWARD_NORM_TETRIS_60[5] = {0U, 2U, 5U, 15U, 60U};

struct MacroGraphHeader {
  char magic[8];
  uint32_t level;
  uint32_t inputSpeed;
  uint32_t rngMode;
  uint32_t discountMode;
  double gamma;
  uint32_t beamWidth;
  uint32_t flags;
  uint64_t numCoreBoards;
  uint64_t numEdges;
  uint64_t numAllOutEdges;
  uint64_t numMacroNodes;
  uint64_t coreStateHash64;
  uint64_t guideNnHash64;
  uint64_t graphHash64;
};
static_assert(sizeof(MacroGraphHeader) == 96, "MacroGraphHeader must be 96 bytes");
static_assert(std::is_trivially_copyable_v<MacroGraphHeader>);

struct MacroEdge {
  uint32_t macroId;
  uint8_t pn;    // curPiece * 7 + nextPiece in [0..48], strictly ascending per board
  uint8_t lc1;   // lines cleared by curPiece in [0..4]
  uint8_t lc2;   // lines cleared by nextPiece in [0..4]
  uint8_t flags; // bit 0 = MACRO_EDGE_FLAG_ALLOUT

  constexpr bool isAllOut() const noexcept { return (flags & MACRO_EDGE_FLAG_ALLOUT) != 0U; }
  constexpr int curPiece() const noexcept { return static_cast<int>(pn / NUM_PIECES); }
  constexpr int nextPiece() const noexcept { return static_cast<int>(pn % NUM_PIECES); }
};
static_assert(sizeof(MacroEdge) == 8, "MacroEdge must be 8 bytes");
static_assert(std::is_trivially_copyable_v<MacroEdge>);

struct MacroRolloutHeader {
  char magic[8];
  uint32_t level;
  uint32_t inputSpeed;
  uint32_t rngMode;
  uint32_t discountMode;
  double gamma;
  uint32_t hMax;
  uint32_t beamWidth;
  uint32_t flags;
  uint16_t crisisBeam; // 0 = disabled (fixed beamWidth); > beamWidth = adaptive crisis beam
  uint16_t crisisMinH; // active when crisisBeam > beamWidth (0..20); 0 when disabled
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
static_assert(sizeof(MacroRolloutHeader) == 120, "MacroRolloutHeader must be 120 bytes");
static_assert(std::is_trivially_copyable_v<MacroRolloutHeader>);

struct MacroRolloutPolicy {
  int beamWidth = 3;
  int crisisBeam = 0; // 0 = fixed beamWidth; > beamWidth (>= MAX_PLACEMENTS = full 2-ply)
  int crisisMinH = 0; // active when crisisBeam > beamWidth (holes > 0 || maxH >= crisisMinH)
  bool forceSnap = false;

  constexpr bool isAdaptive() const noexcept { return crisisBeam > beamWidth; }

  static constexpr MacroRolloutPolicy fixed(int beam, bool snap = false) noexcept {
    return MacroRolloutPolicy{beam, 0, 0, snap};
  }
  static constexpr MacroRolloutPolicy adaptive(int cleanBeam, int cBeam, int minH,
                                               bool snap = false) noexcept {
    return (cBeam > cleanBeam) ? MacroRolloutPolicy{cleanBeam, cBeam, minH, snap}
                               : MacroRolloutPolicy{cleanBeam, 0, 0, snap};
  }
};

struct MacroEndpoint12 {
  uint32_t reentryBoardId;
  float statDiscReward;
  uint16_t rawNormReward60;
  uint16_t metaPacked; // bits 0..2: reentryCurPiece (0..6), 3..8: dLines (0..63), 9..15: dPieces

  constexpr bool isReentered() const noexcept { return reentryBoardId != MACRO_DEAD_ID; }
  constexpr int reentryCurPiece() const noexcept { return static_cast<int>(metaPacked & 0x7U); }
  constexpr uint8_t dLines() const noexcept {
    return static_cast<uint8_t>((metaPacked >> 3) & 0x3FU);
  }
  constexpr uint8_t dPieces() const noexcept {
    return static_cast<uint8_t>((metaPacked >> 9) & 0x7FU);
  }

  static constexpr uint16_t packMeta(int reentryCurPiece, uint8_t dLines,
                                     uint8_t dPieces) noexcept {
    assert(reentryCurPiece >= 0 && reentryCurPiece < NUM_PIECES);
    assert(dLines <= MACRO_MAX_PACKED_LINES);
    assert(dPieces <= MACRO_MAX_PACKED_PIECES);
    return static_cast<uint16_t>((static_cast<uint32_t>(reentryCurPiece) & 0x7U)
                                 | ((static_cast<uint32_t>(dLines) & 0x3FU) << 3)
                                 | ((static_cast<uint32_t>(dPieces) & 0x7FU) << 9));
  }
};
static_assert(sizeof(MacroEndpoint12) == 12, "MacroEndpoint12 must be 12 bytes");
static_assert(std::is_trivially_copyable_v<MacroEndpoint12>);

// 64-bit deterministic hash helper (FNV-1a mixed via splitmix64).
inline uint64_t hashMix64(uint64_t acc, uint64_t val) noexcept {
  acc ^= detail::splitmix64Mix(val);
  acc *= 0x100000001B3ULL;
  return acc;
}

inline uint64_t hashBytes64(const void *data, size_t nBytes,
                            uint64_t seed = 0xCBF29CE484222325ULL) noexcept {
  const auto *p = static_cast<const uint8_t *>(data);
  uint64_t h = seed;
  size_t i = 0;
  while (i + 8 <= nBytes) {
    uint64_t w = 0;
    std::memcpy(&w, p + i, 8);
    h = hashMix64(h, w);
    i += 8;
  }
  if (i < nBytes) {
    uint64_t tail = 0;
    std::memcpy(&tail, p + i, nBytes - i);
    h = hashMix64(h, tail ^ (static_cast<uint64_t>(nBytes - i) << 56));
  }
  return detail::splitmix64Mix(h ^ static_cast<uint64_t>(nBytes));
}

inline uint64_t computeCoreKeysHash64(const std::vector<BoardKey> &sortedCoreKeys) noexcept {
  uint64_t h = 0xCBF29CE484222325ULL;
  h = hashMix64(h, static_cast<uint64_t>(sortedCoreKeys.size()));
  for (const BoardKey &k : sortedCoreKeys) {
    h = hashMix64(h, k.lo);
    h = hashMix64(h, k.hi);
  }
  return detail::splitmix64Mix(h);
}

inline uint64_t computeFileHash64(const std::string &path, std::string *errOut = nullptr) {
  std::ifstream in(path, std::ios::binary);
  if (!in.is_open()) {
    if (errOut) {
      *errOut = "Cannot open file for hashing: " + path;
    }
    return 0ULL;
  }
  uint64_t h = 0xCBF29CE484222325ULL;
  std::vector<uint8_t> buf(1U << 20);
  uint64_t total = 0;
  while (in) {
    in.read(reinterpret_cast<char *>(buf.data()), static_cast<std::streamsize>(buf.size()));
    const std::streamsize got = in.gcount();
    if (got > 0) {
      h = hashBytes64(buf.data(), static_cast<size_t>(got), h);
      total += static_cast<uint64_t>(got);
    }
  }
  if (in.bad()) {
    if (errOut) {
      *errOut = "I/O error while hashing file: " + path;
    }
    return 0ULL;
  }
  return detail::splitmix64Mix(h ^ total);
}

struct MacroGraph {
  MacroGraphHeader header{};
  std::vector<uint32_t> rowPtr;
  std::vector<MacroEdge> edges;
  std::vector<RawBoard25> macroBoards; // Lossless 200-bit boards; may be released when unused

  bool isLoaded() const noexcept {
    return std::memcmp(header.magic, MACRO_GRAPH_MAGIC, sizeof(MACRO_GRAPH_MAGIC)) == 0
           && rowPtr.size() == header.numCoreBoards + 1ULL
           && edges.size() == header.numEdges;
  }
  size_t numCoreBoards() const noexcept { return static_cast<size_t>(header.numCoreBoards); }
  size_t numEdges() const noexcept { return edges.size(); }
  size_t numMacroNodes() const noexcept { return static_cast<size_t>(header.numMacroNodes); }

  void releaseMacroBoards() noexcept { std::vector<RawBoard25>().swap(macroBoards); }
  void releaseEdges() noexcept {
    std::vector<uint32_t>().swap(rowPtr);
    std::vector<MacroEdge>().swap(edges);
  }

  // Linear scan with early exit over a board's sorted CSR slice (at most 49 edges).
  // Returns edge index in [0..numEdges-1], or INVALID_BOARD_ID if absent.
  uint32_t findEdgeIndex(uint32_t boardId, uint8_t pn) const noexcept {
    assert(static_cast<size_t>(boardId) + 1 < rowPtr.size());
    const uint32_t begin = rowPtr[boardId];
    const uint32_t end = rowPtr[boardId + 1];
    for (uint32_t idx = begin; idx < end; ++idx) {
      const uint8_t epn = edges[idx].pn;
      if (epn == pn) {
        return idx;
      }
      if (epn > pn) {
        return INVALID_BOARD_ID;
      }
    }
    return INVALID_BOARD_ID;
  }
};

struct MacroRolloutLayer {
  MacroRolloutHeader header{};
  std::vector<MacroEndpoint12> endpoints; // size = numMacroNodes * NUM_PIECES

  bool isLoaded() const noexcept {
    return std::memcmp(header.magic, MACRO_ROLLOUT_MAGIC, sizeof(MACRO_ROLLOUT_MAGIC)) == 0
           && endpoints.size() == header.numMacroNodes * static_cast<uint64_t>(NUM_PIECES);
  }
  bool isComplete() const noexcept {
    return isLoaded()
           && (header.flags & MACRO_ROLLOUT_FLAG_COMPLETE) != 0U
           && header.completedNodes == header.numMacroNodes;
  }
  bool forceSnap() const noexcept { return (header.flags & MACRO_ROLLOUT_FLAG_FORCE_SNAP) != 0U; }
  MacroRolloutPolicy policy() const noexcept {
    return MacroRolloutPolicy::adaptive(static_cast<int>(header.beamWidth),
                                        static_cast<int>(header.crisisBeam),
                                        static_cast<int>(header.crisisMinH), forceSnap());
  }
  const MacroEndpoint12 &at(uint32_t macroId, int n2) const noexcept {
    assert(static_cast<uint64_t>(macroId) < header.numMacroNodes);
    assert(n2 >= 0 && n2 < NUM_PIECES);
    return endpoints[static_cast<size_t>(macroId) * NUM_PIECES + static_cast<size_t>(n2)];
  }
};

inline bool validateSortedRawBoards25(const std::vector<RawBoard25> &boards, std::string *errOut) {
  for (size_t i = 0; i < boards.size(); ++i) {
    if (!isValidRawBoard25(boards[i])) {
      if (errOut) {
        *errOut = "Invalid RawBoard25 (full uncleared row) at index " + std::to_string(i);
      }
      return false;
    }
    if (i > 0 && !(boards[i - 1] < boards[i])) {
      if (errOut) {
        *errOut = "SRMAC002 macroBoards are not strictly sorted ascending";
      }
      return false;
    }
  }
  return true;
}

inline uint64_t computeMacroGraphHash64(const MacroGraphHeader &hdr,
                                        const std::vector<uint32_t> &rowPtr,
                                        const std::vector<MacroEdge> &edges,
                                        const std::vector<RawBoard25> &macroBoards) noexcept {
  uint64_t gammaBits = 0;
  std::memcpy(&gammaBits, &hdr.gamma, sizeof(gammaBits));
  uint64_t h = 0xCBF29CE484222325ULL;
  h = hashMix64(h, hdr.coreStateHash64);
  h = hashMix64(h, hdr.guideNnHash64);
  h = hashMix64(h, static_cast<uint64_t>(hdr.level));
  h = hashMix64(h, static_cast<uint64_t>(hdr.inputSpeed));
  h = hashMix64(h, static_cast<uint64_t>(hdr.rngMode));
  h = hashMix64(h, static_cast<uint64_t>(hdr.discountMode));
  h = hashMix64(h, gammaBits);
  h = hashMix64(h, static_cast<uint64_t>(hdr.beamWidth));
  h = hashMix64(h, static_cast<uint64_t>(hdr.flags));
  h = hashMix64(h, hdr.numCoreBoards);
  h = hashMix64(h, hdr.numEdges);
  h = hashMix64(h, hdr.numAllOutEdges);
  h = hashMix64(h, hdr.numMacroNodes);
  if (!rowPtr.empty()) {
    h = hashBytes64(rowPtr.data(), rowPtr.size() * sizeof(uint32_t), h);
  }
  if (!edges.empty()) {
    h = hashBytes64(edges.data(), edges.size() * sizeof(MacroEdge), h);
  }
  if (!macroBoards.empty()) {
    h = hashBytes64(macroBoards.data(), macroBoards.size() * sizeof(RawBoard25), h);
  }
  return detail::splitmix64Mix(h);
}

inline bool writeAllBinary(std::ofstream &out, const void *data, size_t nBytes) {
  if (nBytes == 0) {
    return true;
  }
  const auto *ptr = static_cast<const char *>(data);
  constexpr size_t CHUNK = 64ULL << 20;
  size_t done = 0;
  while (done < nBytes) {
    const size_t step = std::min(CHUNK, nBytes - done);
    out.write(ptr + done, static_cast<std::streamsize>(step));
    if (!out.good()) {
      return false;
    }
    done += step;
  }
  return true;
}

inline bool readAllBinary(std::ifstream &in, void *data, size_t nBytes) {
  if (nBytes == 0) {
    return true;
  }
  auto *ptr = static_cast<char *>(data);
  constexpr size_t CHUNK = 64ULL << 20;
  size_t done = 0;
  while (done < nBytes) {
    const size_t step = std::min(CHUNK, nBytes - done);
    in.read(ptr + done, static_cast<std::streamsize>(step));
    if (!in.good() || static_cast<size_t>(in.gcount()) != step) {
      return false;
    }
    done += step;
  }
  return true;
}

inline bool saveMacroGraph(const std::string &path, const MacroGraph &graph, std::string *errOut) {
  if (graph.rowPtr.size() != graph.header.numCoreBoards + 1ULL) {
    if (errOut) {
      *errOut = "MacroGraph rowPtr size mismatch";
    }
    return false;
  }
  if (graph.edges.size() != graph.header.numEdges
      || graph.macroBoards.size() != graph.header.numMacroNodes) {
    if (errOut) {
      *errOut = "MacroGraph vector sizes do not match header counts";
    }
    return false;
  }
  MacroGraphHeader hdr = graph.header;
  std::memcpy(hdr.magic, MACRO_GRAPH_MAGIC, sizeof(MACRO_GRAPH_MAGIC));
  hdr.graphHash64 = computeMacroGraphHash64(hdr, graph.rowPtr, graph.edges, graph.macroBoards);

  return detail::writeFileAtomically(
      path,
      [&](std::ofstream &out, const std::string &tmpPath, std::string *writeErr) -> bool {
        const bool ok =
            writeAllBinary(out, &hdr, sizeof(hdr))
            && writeAllBinary(out, graph.rowPtr.data(), graph.rowPtr.size() * sizeof(uint32_t))
            && writeAllBinary(out, graph.edges.data(), graph.edges.size() * sizeof(MacroEdge))
            && writeAllBinary(out, graph.macroBoards.data(),
                              graph.macroBoards.size() * sizeof(RawBoard25));
        if (!ok && writeErr) {
          *writeErr = "Failed writing SRMAC002 payload to " + tmpPath;
        }
        return ok;
      },
      "SRMAC002", errOut);
}

inline bool loadMacroGraph(const std::string &path, MacroGraph &out, std::string *errOut) {
  out = MacroGraph{};
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in.is_open()) {
    if (errOut) {
      *errOut = "Cannot open SRMAC002 file: " + path;
    }
    return false;
  }
  const std::streamoff fileSizeOff = in.tellg();
  if (fileSizeOff < static_cast<std::streamoff>(sizeof(MacroGraphHeader))) {
    if (errOut) {
      *errOut = "SRMAC002 file is truncated (< header size): " + path;
    }
    return false;
  }
  const uint64_t fileSize = static_cast<uint64_t>(fileSizeOff);
  in.seekg(0, std::ios::beg);

  MacroGraphHeader hdr{};
  if (!readAllBinary(in, &hdr, sizeof(hdr))) {
    if (errOut) {
      *errOut = "Failed reading SRMAC002 header: " + path;
    }
    return false;
  }
  if (std::memcmp(hdr.magic, MACRO_GRAPH_MAGIC, sizeof(MACRO_GRAPH_MAGIC)) != 0) {
    if (errOut) {
      *errOut = "Invalid SRMAC002 magic in " + path;
    }
    return false;
  }
  if (hdr.level != 18U && hdr.level != 19U && hdr.level != 29U) {
    if (errOut) {
      *errOut = "Unsupported level in SRMAC002 header";
    }
    return false;
  }
  if (hdr.inputSpeed > 1U || hdr.rngMode > 1U || hdr.discountMode > 1U) {
    if (errOut) {
      *errOut = "Invalid inputSpeed/rngMode/discountMode in SRMAC002 header";
    }
    return false;
  }
  if (!std::isfinite(hdr.gamma) || hdr.gamma <= 0.0 || hdr.gamma > 1.0) {
    if (errOut) {
      *errOut = "Invalid gamma in SRMAC002 header";
    }
    return false;
  }
  if (hdr.beamWidth == 0U || hdr.beamWidth > static_cast<uint32_t>(MACRO_MAX_BEAM_WIDTH)) {
    if (errOut) {
      *errOut = "Invalid beamWidth in SRMAC002 header";
    }
    return false;
  }
  if ((hdr.flags & ~MACRO_GRAPH_FLAGS_MASK) != 0U) {
    if (errOut) {
      *errOut = "Unknown flags in SRMAC002 header";
    }
    return false;
  }
  if (hdr.numEdges > static_cast<uint64_t>(UINT32_MAX)
      || hdr.numAllOutEdges > hdr.numEdges
      || hdr.numMacroNodes > static_cast<uint64_t>(UINT32_MAX)
      || hdr.numCoreBoards >= static_cast<uint64_t>(UINT32_MAX)) {
    if (errOut) {
      *errOut = "SRMAC002 counts exceed 32-bit index bounds";
    }
    return false;
  }

  const uint64_t rowPtrCount = hdr.numCoreBoards + 1ULL;
  if (rowPtrCount > (UINT64_MAX - sizeof(MacroGraphHeader)) / sizeof(uint32_t)) {
    if (errOut) {
      *errOut = "SRMAC002 rowPtr size overflow";
    }
    return false;
  }
  const uint64_t rowPtrBytes = rowPtrCount * sizeof(uint32_t);
  if (hdr.numEdges > (UINT64_MAX - sizeof(MacroGraphHeader) - rowPtrBytes) / sizeof(MacroEdge)) {
    if (errOut) {
      *errOut = "SRMAC002 edges size overflow";
    }
    return false;
  }
  const uint64_t edgesBytes = hdr.numEdges * sizeof(MacroEdge);
  if (hdr.numMacroNodes
      > (UINT64_MAX - sizeof(MacroGraphHeader) - rowPtrBytes - edgesBytes) / sizeof(RawBoard25)) {
    if (errOut) {
      *errOut = "SRMAC002 macroBoards size overflow";
    }
    return false;
  }
  const uint64_t boardsBytes = hdr.numMacroNodes * sizeof(RawBoard25);
  const uint64_t expectedSize = sizeof(MacroGraphHeader) + rowPtrBytes + edgesBytes + boardsBytes;
  if (fileSize != expectedSize) {
    if (errOut) {
      *errOut = "SRMAC002 file size mismatch (expected "
                + std::to_string(expectedSize)
                + ", got "
                + std::to_string(fileSize)
                + "): "
                + path;
    }
    return false;
  }

  out.header = hdr;
  out.rowPtr.resize(static_cast<size_t>(rowPtrCount));
  out.edges.resize(static_cast<size_t>(hdr.numEdges));
  out.macroBoards.resize(static_cast<size_t>(hdr.numMacroNodes));
  if (!readAllBinary(in, out.rowPtr.data(), static_cast<size_t>(rowPtrBytes))
      || !readAllBinary(in, out.edges.data(), static_cast<size_t>(edgesBytes))
      || !readAllBinary(in, out.macroBoards.data(), static_cast<size_t>(boardsBytes))) {
    out = MacroGraph{};
    if (errOut) {
      *errOut = "Failed reading SRMAC002 payload: " + path;
    }
    return false;
  }

  if (out.rowPtr.front() != 0U || out.rowPtr.back() != static_cast<uint32_t>(hdr.numEdges)) {
    out = MacroGraph{};
    if (errOut) {
      *errOut = "Corrupted SRMAC002 CSR rowPtr endpoints";
    }
    return false;
  }
  uint64_t allOutCount = 0;
  for (size_t b = 0; b < static_cast<size_t>(hdr.numCoreBoards); ++b) {
    const uint32_t lo = out.rowPtr[b];
    const uint32_t hi = out.rowPtr[b + 1];
    if (lo > hi || hi > static_cast<uint32_t>(hdr.numEdges)) {
      out = MacroGraph{};
      if (errOut) {
        *errOut = "Non-monotonic SRMAC002 CSR rowPtr";
      }
      return false;
    }
    int prevPn = -1;
    for (uint32_t idx = lo; idx < hi; ++idx) {
      const MacroEdge &e = out.edges[idx];
      if (e.macroId >= hdr.numMacroNodes
          || e.pn >= static_cast<uint8_t>(NUM_PIECES * NUM_PIECES)
          || static_cast<int>(e.pn) <= prevPn
          || e.lc1 > 4U
          || e.lc2 > 4U
          || (e.flags & ~MACRO_EDGE_FLAGS_MASK) != 0U) {
        out = MacroGraph{};
        if (errOut) {
          *errOut = "Invalid or unsorted MacroEdge in SRMAC002";
        }
        return false;
      }
      prevPn = static_cast<int>(e.pn);
      if (e.isAllOut()) {
        ++allOutCount;
      }
    }
  }
  if (allOutCount != hdr.numAllOutEdges) {
    out = MacroGraph{};
    if (errOut) {
      *errOut = "SRMAC002 numAllOutEdges header mismatch";
    }
    return false;
  }
  if (!validateSortedRawBoards25(out.macroBoards, errOut)) {
    out = MacroGraph{};
    return false;
  }
  const uint64_t computedHash =
      computeMacroGraphHash64(out.header, out.rowPtr, out.edges, out.macroBoards);
  if (computedHash != hdr.graphHash64) {
    out = MacroGraph{};
    if (errOut) {
      *errOut = "SRMAC002 graphHash64 integrity mismatch";
    }
    return false;
  }
  return true;
}

inline bool saveMacroRollout(const std::string &path, const MacroRolloutLayer &layer,
                             std::string *errOut) {
  if (layer.endpoints.size() != layer.header.numMacroNodes * static_cast<uint64_t>(NUM_PIECES)) {
    if (errOut) {
      *errOut = "MacroRolloutLayer endpoints size mismatch";
    }
    return false;
  }
  MacroRolloutHeader hdr = layer.header;
  std::memcpy(hdr.magic, MACRO_ROLLOUT_MAGIC, sizeof(MACRO_ROLLOUT_MAGIC));
  if (hdr.crisisBeam <= hdr.beamWidth) {
    hdr.crisisBeam = 0U;
    hdr.crisisMinH = 0U;
  }

  return detail::writeFileAtomically(
      path,
      [&](std::ofstream &out, const std::string &tmpPath, std::string *writeErr) -> bool {
        const bool ok = writeAllBinary(out, &hdr, sizeof(hdr))
                        && writeAllBinary(out, layer.endpoints.data(),
                                          layer.endpoints.size() * sizeof(MacroEndpoint12));
        if (!ok && writeErr) {
          *writeErr = "Failed writing SRMRO002 payload to " + tmpPath;
        }
        return ok;
      },
      "SRMRO002", errOut);
}

inline bool loadMacroRollout(const std::string &path, MacroRolloutLayer &out, std::string *errOut,
                             bool allowPartial = false) {
  out = MacroRolloutLayer{};
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in.is_open()) {
    if (errOut) {
      *errOut = "Cannot open SRMRO002 file: " + path;
    }
    return false;
  }
  const std::streamoff fileSizeOff = in.tellg();
  if (fileSizeOff < static_cast<std::streamoff>(sizeof(MacroRolloutHeader))) {
    if (errOut) {
      *errOut = "SRMRO002 file is truncated (< header size): " + path;
    }
    return false;
  }
  const uint64_t fileSize = static_cast<uint64_t>(fileSizeOff);
  in.seekg(0, std::ios::beg);

  MacroRolloutHeader hdr{};
  if (!readAllBinary(in, &hdr, sizeof(hdr))) {
    if (errOut) {
      *errOut = "Failed reading SRMRO002 header: " + path;
    }
    return false;
  }
  if (std::memcmp(hdr.magic, MACRO_ROLLOUT_MAGIC, sizeof(MACRO_ROLLOUT_MAGIC)) != 0) {
    if (errOut) {
      *errOut = "Invalid SRMRO002 magic in " + path;
    }
    return false;
  }
  if (hdr.level != 18U && hdr.level != 19U && hdr.level != 29U) {
    if (errOut) {
      *errOut = "Unsupported level in SRMRO002 header";
    }
    return false;
  }
  if (hdr.inputSpeed > 1U || hdr.rngMode > 1U || hdr.discountMode > 1U) {
    if (errOut) {
      *errOut = "Invalid inputSpeed/rngMode/discountMode in SRMRO002 header";
    }
    return false;
  }
  if (!std::isfinite(hdr.gamma) || hdr.gamma <= 0.0 || hdr.gamma > 1.0) {
    if (errOut) {
      *errOut = "Invalid gamma in SRMRO002 header";
    }
    return false;
  }
  if (hdr.hMax == 0U
      || hdr.hMax > static_cast<uint32_t>(MACRO_MAX_HMAX)
      || hdr.beamWidth == 0U
      || hdr.beamWidth > static_cast<uint32_t>(MACRO_MAX_BEAM_WIDTH)) {
    if (errOut) {
      *errOut = "Invalid hMax or beamWidth in SRMRO002 header";
    }
    return false;
  }
  if ((hdr.flags & ~MACRO_ROLLOUT_FLAGS_MASK) != 0U) {
    if (errOut) {
      *errOut = "Unknown flags in SRMRO002 header";
    }
    return false;
  }
  const bool validCrisis = (hdr.crisisBeam == 0U && hdr.crisisMinH == 0U)
                           || (hdr.crisisBeam > hdr.beamWidth
                               && hdr.crisisBeam <= static_cast<uint32_t>(MACRO_MAX_CRISIS_BEAM)
                               && hdr.crisisMinH <= static_cast<uint32_t>(BOARD_ROWS));
  if (!validCrisis) {
    if (errOut) {
      *errOut = "Invalid crisisBeam/crisisMinH in SRMRO002 header";
    }
    return false;
  }
  if (hdr.completedNodes > hdr.numMacroNodes) {
    if (errOut) {
      *errOut = "Invalid completedNodes > numMacroNodes in SRMRO002 header";
    }
    return false;
  }
  if (!allowPartial) {
    if ((hdr.flags & MACRO_ROLLOUT_FLAG_COMPLETE) == 0U
        || hdr.completedNodes != hdr.numMacroNodes) {
      if (errOut) {
        *errOut = "SRMRO002 file is incomplete (partial checkpoint): " + path;
      }
      return false;
    }
  }
  if (hdr.numMacroNodes > (UINT64_MAX - sizeof(MacroRolloutHeader))
                              / (static_cast<uint64_t>(NUM_PIECES) * sizeof(MacroEndpoint12))) {
    if (errOut) {
      *errOut = "SRMRO002 endpoints size overflow";
    }
    return false;
  }
  const uint64_t expectedCompletedEp = hdr.completedNodes * static_cast<uint64_t>(NUM_PIECES);
  if (hdr.reenteredCount > expectedCompletedEp
      || hdr.diedCount > expectedCompletedEp - hdr.reenteredCount
      || hdr.timeoutCount != expectedCompletedEp - hdr.reenteredCount - hdr.diedCount) {
    if (errOut) {
      *errOut = "SRMRO002 outcome counts do not sum to completedNodes * 7";
    }
    return false;
  }

  const uint64_t numEndpoints = hdr.numMacroNodes * static_cast<uint64_t>(NUM_PIECES);
  const uint64_t payloadBytes = numEndpoints * sizeof(MacroEndpoint12);
  if (fileSize != sizeof(MacroRolloutHeader) + payloadBytes) {
    if (errOut) {
      *errOut = "SRMRO002 file size mismatch: " + path;
    }
    return false;
  }

  out.header = hdr;
  out.endpoints.resize(static_cast<size_t>(numEndpoints));
  if (!readAllBinary(in, out.endpoints.data(), static_cast<size_t>(payloadBytes))) {
    out = MacroRolloutLayer{};
    if (errOut) {
      *errOut = "Failed reading SRMRO002 payload: " + path;
    }
    return false;
  }

  const size_t validEndpoints = static_cast<size_t>(expectedCompletedEp);
  uint64_t actualReentered = 0;
  for (size_t i = 0; i < validEndpoints; ++i) {
    const MacroEndpoint12 &ep = out.endpoints[i];
    if (ep.reentryBoardId != MACRO_DEAD_ID && ep.reentryBoardId >= hdr.numCoreBoards) {
      out = MacroRolloutLayer{};
      if (errOut) {
        *errOut = "SRMRO002 reentryBoardId out of core board range";
      }
      return false;
    }
    if (!std::isfinite(ep.statDiscReward) || ep.statDiscReward < 0.0f) {
      out = MacroRolloutLayer{};
      if (errOut) {
        *errOut = "SRMRO002 contains negative or non-finite statDiscReward";
      }
      return false;
    }
    if (ep.dPieces() > hdr.hMax) {
      out = MacroRolloutLayer{};
      if (errOut) {
        *errOut = "SRMRO002 endpoint dPieces exceeds header hMax";
      }
      return false;
    }
    if (ep.isReentered()) {
      if (ep.reentryCurPiece() >= NUM_PIECES || ep.dPieces() == 0U) {
        out = MacroRolloutLayer{};
        if (errOut) {
          *errOut = "SRMRO002 re-entered endpoint has invalid reentryCurPiece or dPieces == 0";
        }
        return false;
      }
      ++actualReentered;
    }
  }
  if (actualReentered != hdr.reenteredCount) {
    out = MacroRolloutLayer{};
    if (errOut) {
      *errOut = "SRMRO002 reenteredCount does not match endpoint records";
    }
    return false;
  }
  return true;
}

inline bool validateRolloutMatchesGraph(const MacroGraph &graph, const MacroRolloutLayer &layer,
                                        int expectedLevel, InputSpeed expectedSpeed,
                                        RngMode expectedRng, double expectedGamma,
                                        DiscountMode expectedDiscMode, std::string *errOut,
                                        bool allowGammaOverride = false) {
  const auto &gh = graph.header;
  const auto &rh = layer.header;
  if (!graph.isLoaded() || !layer.isLoaded()) {
    if (errOut) {
      *errOut = "MacroGraph or MacroRolloutLayer is not loaded";
    }
    return false;
  }
  if (static_cast<int>(gh.level) != expectedLevel
      || static_cast<InputSpeed>(gh.inputSpeed) != expectedSpeed
      || static_cast<RngMode>(gh.rngMode) != expectedRng) {
    if (errOut) {
      *errOut = "SRMAC002 level/inputSpeed/rngMode do not match expected parameters";
    }
    return false;
  }
  if (rh.graphHash64 != gh.graphHash64
      || rh.numCoreBoards != gh.numCoreBoards
      || rh.numMacroNodes != gh.numMacroNodes) {
    if (errOut) {
      *errOut = "SRMRO002 graphHash64/counts do not match SRMAC002";
    }
    return false;
  }
  if (static_cast<int>(rh.level) != expectedLevel
      || static_cast<InputSpeed>(rh.inputSpeed) != expectedSpeed
      || static_cast<RngMode>(rh.rngMode) != expectedRng) {
    if (errOut) {
      *errOut = "SRMRO002 level/inputSpeed/rngMode do not match expected parameters";
    }
    return false;
  }
  if (static_cast<DiscountMode>(rh.discountMode) != expectedDiscMode) {
    if (errOut) {
      *errOut = "SRMRO002 discountMode does not match expected parameters";
    }
    return false;
  }
  if (allowGammaOverride) {
    if (expectedDiscMode != DiscountMode::PerLine) {
      if (errOut) {
        *errOut = "SRMRO002 gamma override is only supported in PerLine discount mode";
      }
      return false;
    }
    if (!std::isfinite(rh.gamma)
        || rh.gamma <= 0.0
        || rh.gamma >= 1.0
        || !std::isfinite(expectedGamma)
        || expectedGamma <= 0.0
        || expectedGamma >= 1.0) {
      if (errOut) {
        *errOut = "SRMRO002 gamma override requires both rollout and target gamma in (0, 1)";
      }
      return false;
    }
  } else if (std::abs(rh.gamma - expectedGamma) > 1e-9) {
    if (errOut) {
      *errOut = "SRMRO002 gamma/discountMode do not match expected parameters";
    }
    return false;
  }
  return true;
}

inline bool validateRolloutLayerConsistency(const MacroRolloutLayer &ref,
                                            const MacroRolloutLayer &cand, std::string *errOut) {
  const auto &a = ref.header;
  const auto &b = cand.header;
  if (a.discountMode != b.discountMode
      || std::abs(a.gamma - b.gamma) > 1e-9
      || a.hMax != b.hMax
      || a.beamWidth != b.beamWidth
      || a.crisisBeam != b.crisisBeam
      || a.crisisMinH != b.crisisMinH
      || ((a.flags & MACRO_ROLLOUT_FLAG_FORCE_SNAP) != (b.flags & MACRO_ROLLOUT_FLAG_FORCE_SNAP))
      || a.guideNnHash64 != b.guideNnHash64) {
    if (errOut) {
      *errOut = "SRMRO002 layers have mismatched rollout policy/gamma parameters "
                "(gamma/discountMode/hMax/beamWidth/crisisBeam/crisisMinH/forceSnap/guideNnHash64)";
    }
    return false;
  }
  return true;
}

// Precomputed exact step discount powers so inner solver loops avoid std::pow().
struct MacroDiscountPowers {
  double powPiece[MACRO_MAX_PACKED_PIECES + 1] = {};
  double powLine[MACRO_MAX_PACKED_LINES + 1] = {};
  double rewardLogGammaRatio = 1.0;

  static MacroDiscountPowers make(double gamma, DiscountMode mode) noexcept {
    MacroDiscountPowers p{};
    p.powPiece[0] = 1.0;
    p.powLine[0] = 1.0;
    p.rewardLogGammaRatio = 1.0;
    const double pieceBase = (mode == DiscountMode::PerLine) ? PER_LINE_STEP_TIEBREAK : gamma;
    const double lineBase = (mode == DiscountMode::PerLine) ? gamma : 1.0;
    for (int i = 1; i <= MACRO_MAX_PACKED_PIECES; ++i) {
      p.powPiece[i] = p.powPiece[i - 1] * pieceBase;
    }
    for (int i = 1; i <= MACRO_MAX_PACKED_LINES; ++i) {
      p.powLine[i] = p.powLine[i - 1] * lineBase;
    }
    return p;
  }

  static MacroDiscountPowers makeWithRolloutGamma(double solveGamma, double rolloutGamma,
                                                  DiscountMode mode) noexcept {
    MacroDiscountPowers p = make(solveGamma, mode);
    if (mode == DiscountMode::PerLine
        && std::abs(solveGamma - rolloutGamma) > 1e-12
        && solveGamma > 0.0
        && solveGamma < 1.0
        && rolloutGamma > 0.0
        && rolloutGamma < 1.0) {
      p.rewardLogGammaRatio = std::log(solveGamma) / std::log(rolloutGamma);
    }
    return p;
  }

  double stepDisc(uint8_t dLines, uint8_t dPieces) const noexcept {
    return powPiece[dPieces] * powLine[dLines];
  }

  // Returns the rollout's intermediate discounted reward under the target gamma.
  // Bit-identical to statDiscReward when rewardLogGammaRatio == 1.0; otherwise re-discounts
  // from (rawNormReward60 / 60, statDiscReward) by matching the reward-weighted clear depth.
  double evalEndpointReward(const MacroEndpoint12 &ep) const noexcept {
    const double disc = static_cast<double>(ep.statDiscReward);
    if (rewardLogGammaRatio == 1.0 || disc <= 0.0) {
      return disc;
    }
    const double raw = static_cast<double>(ep.rawNormReward60) / 60.0;
    if (raw <= 0.0) {
      return disc;
    }
    if (disc >= raw) {
      return raw;
    }
    return raw * std::pow(disc / raw, rewardLogGammaRatio);
  }
};

// Deterministic per-(passSeed, macroId, n2) RNG seed so 1T == MT and resumed == uninterrupted.
inline uint64_t macroRolloutEpisodeSeed(uint64_t passSeed, uint64_t macroId, int n2) noexcept {
  const uint64_t idx = macroId * static_cast<uint64_t>(NUM_PIECES) + static_cast<uint64_t>(n2);
  return detail::splitmix64Mix(passSeed ^ detail::splitmix64Mix(idx + 0x9E3779B97F4A7C15ULL));
}

// Shared exact stationary Q-value evaluation for a single MacroEdge given precomputed
// vMacroEp[macroId * 7 + n2] = mean_k [ R_disc(k) + stepDisc(dL, dP) * V_TB(id, c_re) ].
inline double
evalMacroEdgeFromTable(const MacroEdge &e, int nextPiece, const double *vMacroEp,
                       const std::array<std::array<double, NUM_PIECES>, NUM_PIECES> &transProb,
                       const StepDiscountTable20 &disc, double macroMargin) noexcept {
  const double *epRow = &vMacroEp[static_cast<size_t>(e.macroId) * NUM_PIECES];
  const auto &probs = transProb[static_cast<size_t>(nextPiece)];
  double expB2 = 0.0;
  for (int n2 = 0; n2 < NUM_PIECES; ++n2) {
    expB2 += probs[static_cast<size_t>(n2)] * epRow[n2];
  }
  const double contB2 = std::max(0.0, expB2 - macroMargin);
  return REWARD_NORM_TETRIS[e.lc1]
         + disc.f[e.lc1] * (REWARD_NORM_TETRIS[e.lc2] + disc.f[e.lc2] * contB2);
}

// On-the-fly exact stationary Q-value evaluation for a single MacroEdge (avoids full vMacroEp
// allocation & scan inside small Monte Carlo / verify runs).
inline double
evalMacroEdgeOnTheFly(const MacroEdge &e, int nextPiece,
                      const std::vector<const MacroRolloutLayer *> &layers,
                      const MappedDasTablebase &tb, const MacroDiscountPowers &discPow,
                      const std::array<std::array<double, NUM_PIECES>, NUM_PIECES> &transProb,
                      const StepDiscountTable20 &disc, double macroMargin) noexcept {
  const size_t numLayers = layers.size();
  const double invK = 1.0 / static_cast<double>(numLayers);
  const auto &probs = transProb[static_cast<size_t>(nextPiece)];
  const size_t baseEp = static_cast<size_t>(e.macroId) * static_cast<size_t>(NUM_PIECES);
  double expB2 = 0.0;
  float rowF[NUM_PIECES];
  for (int n2 = 0; n2 < NUM_PIECES; ++n2) {
    const size_t epIdx = baseEp + static_cast<size_t>(n2);
    double sum = 0.0;
    for (size_t k = 0; k < numLayers; ++k) {
      const MacroEndpoint12 &ep = layers[k]->endpoints[epIdx];
      double val = discPow.evalEndpointReward(ep);
      if (ep.isReentered()) {
        tb.copyValuesAt(ep.reentryBoardId, rowF);
        val += discPow.stepDisc(ep.dLines(), ep.dPieces())
               * static_cast<double>(rowF[ep.reentryCurPiece()]);
      }
      sum += val;
    }
    expB2 += probs[static_cast<size_t>(n2)] * (sum * invK);
  }
  const double contB2 = std::max(0.0, expB2 - macroMargin);
  return REWARD_NORM_TETRIS[e.lc1]
         + disc.f[e.lc1] * (REWARD_NORM_TETRIS[e.lc2] + disc.f[e.lc2] * contB2);
}

// Computes vMacroEp[macroId * 7 + n2] across all loaded rollout layers for the current vCur.
// When `activeMacroIds` is non-null, refreshes only the listed macroIds (5x-30x faster for Opt 1
// outer sweeps and frozen-policy inner/Double-Q sweeps while remaining bit-identical).
inline void computeMacroEndpointMeans(const std::vector<const MacroRolloutLayer *> &layers,
                                      size_t numMacroNodes, const double *vCurPtr,
                                      const MacroDiscountPowers &discPow,
                                      detail::PersistentWorkerPool &pool, size_t minParallelNodes,
                                      std::vector<double> &vMacroEp,
                                      const std::vector<uint32_t> *activeMacroIds = nullptr) {
  if (vMacroEp.size() != numMacroNodes * static_cast<size_t>(NUM_PIECES)) {
    vMacroEp.assign(numMacroNodes * static_cast<size_t>(NUM_PIECES), 0.0);
  }
  if (numMacroNodes == 0 || layers.empty()) {
    return;
  }
  const size_t numLayers = std::min(layers.size(), MACRO_MAX_ROLLOUT_LAYERS);
  assert(layers.size() <= MACRO_MAX_ROLLOUT_LAYERS);
  const MacroEndpoint12 *epPtrs[MACRO_MAX_ROLLOUT_LAYERS];
  for (size_t k = 0; k < numLayers; ++k) {
    epPtrs[k] = layers[k]->endpoints.data();
  }
  const double invK = 1.0 / static_cast<double>(numLayers);
  const size_t workCount = (activeMacroIds != nullptr) ? activeMacroIds->size() : numMacroNodes;
  if (workCount == 0) {
    return;
  }
  const uint32_t *activeData = (activeMacroIds != nullptr) ? activeMacroIds->data() : nullptr;

  pool.runSubrange(0, workCount, minParallelNodes, [&](int /*tid*/, size_t b0, size_t b1) {
    constexpr size_t PF_DIST = 4;
    for (size_t idx = b0; idx < b1; ++idx) {
      if (idx + PF_DIST < b1) {
        const size_t pfMid = (activeData != nullptr)
                                 ? static_cast<size_t>(activeData[idx + PF_DIST])
                                 : (idx + PF_DIST);
        const size_t pfEp = pfMid * static_cast<size_t>(NUM_PIECES);
        const uint32_t pfBoard = epPtrs[0][pfEp].reentryBoardId;
        if (pfBoard != MACRO_DEAD_ID) {
          __builtin_prefetch(
              &vCurPtr[static_cast<size_t>(pfBoard) * static_cast<size_t>(NUM_PIECES)], 0, 1);
        }
      }
      const size_t mid = (activeData != nullptr) ? static_cast<size_t>(activeData[idx]) : idx;
      const size_t baseEp = mid * static_cast<size_t>(NUM_PIECES);
      double *dst = &vMacroEp[baseEp];
      for (int n2 = 0; n2 < NUM_PIECES; ++n2) {
        const size_t epIdx = baseEp + static_cast<size_t>(n2);
        double sum = 0.0;
        for (size_t k = 0; k < numLayers; ++k) {
          const MacroEndpoint12 &ep = epPtrs[k][epIdx];
          double val = discPow.evalEndpointReward(ep);
          if (ep.isReentered()) {
            const double vRe =
                vCurPtr[static_cast<size_t>(ep.reentryBoardId) * static_cast<size_t>(NUM_PIECES)
                        + static_cast<size_t>(ep.reentryCurPiece())];
            val += discPow.stepDisc(ep.dLines(), ep.dPieces()) * vRe;
          }
          sum += val;
        }
        dst[n2] = sum * invK;
      }
    }
  });
}

} // namespace das::macro

#endif // DAS_TABLEBASE_NB_MACRO_GRAPH_HPP
