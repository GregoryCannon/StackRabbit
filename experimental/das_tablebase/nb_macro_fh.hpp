#ifndef DAS_TABLEBASE_NB_MACRO_FH_HPP
#define DAS_TABLEBASE_NB_MACRO_FH_HPP

// Exact undiscounted Full-Game Finite-Horizon (L = 229 -> 0) Policy-Closed MDP library for
// 0-frame Next-Box Level 19->29 play (SRMFH001).
//
// Reuses an existing SRMAC002 macro-graph and additive SRMRO002 rollout layers with ZERO neural
// network value reads inside the Bellman equation. Precomputes the exact 0-frame ply-1 and ply-2
// OUT->TB2 core transition CSR graph once in RAM (including !fitsKey ply-1 overhangs via
// canPly2ReachFitsKey and out-of-core terminal crossings), then solves all 230 line slices backward
// via 1-pass reverse-cellCount DAG dynamic programming (with automatic exact Value Iteration
// fallback for synthetic cyclic graphs) and optional streaming SRMFH001 disk output.
//
// File layout (SRMFH001):
//   [0 .. 128)                                          MacroFhHeader (128 bytes)
//   [128 .. 128 + numSlices * 32)                       MacroFhSliceMeta[numSlices] (L ascending)
//   [keysOffset .. keysOffset + numBoards * 16)         BoardKey[numBoards] (strictly ascending)
//   [payloadOffset .. EOF)                              uint16_t[numSlices][numBoards * 7]
//                                                       linear-quantized as q * meta[s].scale.

#include "core_20row.hpp"
#include "nb_macro_graph.hpp"
#include "nb_macro_rollout.hpp"
#include "nnue_20row.hpp"
#include "solver_20row.hpp"
#include "tablebase_io_20row.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace das::macro {

inline constexpr char MACRO_FH_MAGIC[8] = {'S', 'R', 'M', 'F', 'H', '0', '0', '1'};
inline constexpr uint32_t MACRO_FH_VERSION = 1U;
inline constexpr int MACRO_FH_FULL19_TERMINAL_LINES = 230;
// Single-gravity (GRAVITY_L19) cap: lines >= 230 enter Level 29 killscreen gravity.
inline constexpr int MACRO_FH_MAX_TERMINAL_LINES = MACRO_FH_FULL19_TERMINAL_LINES;
inline constexpr double MACRO_FH_QUANT_MAX = 65535.0;
inline constexpr double MACRO_FH_MARGIN_HORIZON_LINES = 36.8; // 9.20 Tetrises (stationary eq.)
inline constexpr uint32_t MACRO_FH_MAX_CORE_BOARDS = (1U << 26) - 1U; // 26-bit childId2 in Tb2Edge
inline constexpr size_t MACRO_FH_VAL_RING_BUDGET_BYTES = size_t{768} << 20;

// Exact NTSC Level 19 start (full19) level progression:
//   L in [0..139]  -> Level 19 (20x multiplier)
//   L in [140..149] -> Level 20 (21x) ... L in [220..229] -> Level 28 (29x)
//   L >= 230        -> Level 29+ (30x on the clearing move crossing 230, then terminal 0.0).
inline constexpr int full19LevelAtLines(int lines) noexcept {
  if (lines < 140) {
    return 19;
  }
  return 19 + (lines - 130) / 10;
}

inline constexpr int full19LevelAfterClear(int lines, int lc) noexcept {
  return getLevelAfterLineClears20(full19LevelAtLines(lines), lines, lc);
}

inline constexpr double full19ClearScore(int lines, int lc) noexcept {
  if (lc <= 0 || lc > 4) {
    return 0.0;
  }
  return static_cast<double>(nesRawScore(lc, full19LevelAfterClear(lines, lc)));
}

// Exact upper bound on remaining full19 NES points achievable from line `lines` to `terminalLines`
// via optimal pure-Tetris clears (including up to +3 overshoot lines at the terminal crossing).
inline double full19TheoreticalMaxScore(int lines, int terminalLines) noexcept {
  if (lines < 0
      || lines >= terminalLines
      || terminalLines <= 0
      || terminalLines > MACRO_FH_MAX_TERMINAL_LINES) {
    return 0.0;
  }
  double dp[MACRO_FH_MAX_TERMINAL_LINES + 1] = {};
  for (int l = terminalLines - 1; l >= lines; --l) {
    double best = 0.0;
    for (int lc = 1; lc <= 4; ++lc) {
      const double pts = full19ClearScore(l, lc);
      const double cont = (l + lc < terminalLines) ? dp[l + lc - lines] : 0.0;
      if (pts + cont > best) {
        best = pts + cont;
      }
    }
    dp[l - lines] = best;
  }
  return dp[0];
}

// Horizon-scaled NES-point macro margin corresponding to `macroMarginTeq` Tetrises at current
// level, tapering smoothly with remaining lines inside the final ~36.8 lines.
inline double full19MacroMarginPts(double macroMarginTeq, int linesPost2,
                                   int terminalLines) noexcept {
  if (!(macroMarginTeq > 0.0) || linesPost2 < 0 || linesPost2 >= terminalLines) {
    return 0.0;
  }
  const int lvl = full19LevelAtLines(linesPost2);
  const double horizonFrac = std::min(1.0, static_cast<double>(terminalLines - linesPost2)
                                               / MACRO_FH_MARGIN_HORIZON_LINES);
  return macroMarginTeq * 1200.0 * static_cast<double>(lvl + 1) * horizonFrac;
}

inline std::array<double, 128> makePerPieceTiebreakPowers() noexcept {
  std::array<double, 128> p{};
  p[0] = 1.0;
  for (size_t i = 1; i < p.size(); ++i) {
    p[i] = p[i - 1] * PER_LINE_STEP_TIEBREAK;
  }
  return p;
}

// Finite-horizon valuation of one SRMRO002 macro endpoint starting at line `linesPost2`
// (< terminalLines). Intra-level clear rewards are exact; cross-level clear rewards conservatively
// multiply by `full19LevelAtLines(linesPost2) + 1`. When a rollout crosses `terminalLines`,
// applies a linear pro-rata approximation `(terminalLines - linesPost2) / dLines` with 0.0
// continuation.
template <typename LookupContFn>
inline double evalMacroFhEndpoint(const MacroEndpoint12 &ep, int linesPost2, int terminalLines,
                                  const std::array<double, 128> &tbPow,
                                  LookupContFn &&lookupCont) noexcept {
  if (linesPost2 < 0 || linesPost2 >= terminalLines) {
    return 0.0;
  }
  const int dLines = static_cast<int>(ep.dLines());
  const int dPieces = static_cast<int>(ep.dPieces());
  const int lvlStart = full19LevelAtLines(linesPost2);
  const double rawBasePts =
      static_cast<double>(ep.rawNormReward60) * 20.0 * static_cast<double>(lvlStart + 1);
  if (linesPost2 + dLines >= terminalLines) {
    if (dLines <= 0) {
      return 0.0;
    }
    const int rem = terminalLines - linesPost2;
    return rawBasePts * (static_cast<double>(rem) / static_cast<double>(dLines));
  }
  double cont = 0.0;
  if (ep.isReentered()) {
    const double tb = (dPieces < 128) ? tbPow[static_cast<size_t>(dPieces)] : tbPow.back();
    cont = tb * lookupCont(ep.reentryBoardId, ep.reentryCurPiece(), linesPost2 + dLines);
  }
  return rawBasePts + cont;
}

inline int boardFilledCells20(const Board20 &b) noexcept {
  int cells = 0;
  for (int r = b.topNonEmptyRow; r < BOARD_ROWS; ++r) {
    cells += __builtin_popcount(static_cast<unsigned>(b.rows()[r]));
  }
  return cells;
}

// ============================================================================
// Lightweight Header Peeks for Deferred Loading (Fail-Fast CLI Validation)
// ============================================================================

inline bool peekMacroGraphHeader(const std::string &path, MacroGraphHeader &hdrOut,
                                 std::string *errOut = nullptr) {
  std::ifstream in(path, std::ios::binary);
  if (!in.is_open()) {
    if (errOut != nullptr) {
      *errOut = "Cannot open SRMAC002 file: " + path;
    }
    return false;
  }
  in.read(reinterpret_cast<char *>(&hdrOut), sizeof(MacroGraphHeader));
  if (!in.good() || std::memcmp(hdrOut.magic, MACRO_GRAPH_MAGIC, sizeof(MACRO_GRAPH_MAGIC)) != 0) {
    if (errOut != nullptr) {
      *errOut = "Invalid or truncated SRMAC002 header: " + path;
    }
    return false;
  }
  return true;
}

inline bool peekMacroRolloutHeader(const std::string &path, MacroRolloutHeader &hdrOut,
                                   std::string *errOut = nullptr) {
  std::ifstream in(path, std::ios::binary);
  if (!in.is_open()) {
    if (errOut != nullptr) {
      *errOut = "Cannot open SRMRO002 file: " + path;
    }
    return false;
  }
  in.read(reinterpret_cast<char *>(&hdrOut), sizeof(MacroRolloutHeader));
  if (!in.good()
      || std::memcmp(hdrOut.magic, MACRO_ROLLOUT_MAGIC, sizeof(MACRO_ROLLOUT_MAGIC)) != 0) {
    if (errOut != nullptr) {
      *errOut = "Invalid or truncated SRMRO002 header: " + path;
    }
    return false;
  }
  return true;
}

// ============================================================================
// SRMFH001 Binary Format (Header + Slice Metadata + Mapped/Indexed Loader)
// ============================================================================

struct MacroFhHeader {
  char magic[8];          // "SRMFH001"
  uint32_t version;       // 1
  uint32_t level;         // 19 (full19 start level)
  uint32_t inputSpeed;    // das::InputSpeed
  uint32_t rngMode;       // das::RngMode
  uint32_t minLines;      // 0
  uint32_t maxLines;      // terminalLines - 1 (229)
  uint32_t terminalLines; // 230
  uint32_t numSlices;     // maxLines - minLines + 1 (230)
  uint32_t allOutOnly;    // 1 = Opt 1, 0 = Opt 2
  uint32_t numRolloutLayers;
  uint32_t reserved0;
  uint32_t reserved1;
  uint64_t numBoards;
  uint64_t coreStateHash64;
  uint64_t graphHash64;
  uint64_t rolloutsHash64;
  double macroMarginTeq;
  uint64_t keysOffset;
  uint64_t payloadOffset;
  uint64_t reserved2;
  uint64_t reserved3;
};
static_assert(sizeof(MacroFhHeader) == 128, "MacroFhHeader must be 128 bytes");

struct MacroFhSliceMeta {
  uint32_t lineCount;
  uint32_t reserved0;
  float scale;
  float maxValue;
  double emptyBoardValue;
  double residual;
};
static_assert(sizeof(MacroFhSliceMeta) == 32, "MacroFhSliceMeta must be 32 bytes");

inline bool validateMacroFhHeader(const MacroFhHeader &hdr, uint64_t fileBytes,
                                  std::string *errOut = nullptr) {
  auto fail = [&](const std::string &msg) {
    if (errOut != nullptr) {
      *errOut = msg;
    }
    return false;
  };
  if (std::memcmp(hdr.magic, MACRO_FH_MAGIC, sizeof(MACRO_FH_MAGIC)) != 0) {
    return fail("Invalid SRMFH001 magic");
  }
  if (hdr.version != MACRO_FH_VERSION) {
    return fail("Unsupported SRMFH001 version " + std::to_string(hdr.version));
  }
  if (hdr.level != 19U) {
    return fail("Unsupported SRMFH001 level (expected 19)");
  }
  if (hdr.inputSpeed > static_cast<uint32_t>(InputSpeed::Hz30)
      || hdr.rngMode > static_cast<uint32_t>(RngMode::Nes)) {
    return fail("Invalid inputSpeed or rngMode in SRMFH001");
  }
  if (hdr.terminalLines == 0U
      || hdr.terminalLines > static_cast<uint32_t>(MACRO_FH_MAX_TERMINAL_LINES)
      || hdr.minLines != 0U
      || hdr.maxLines != hdr.terminalLines - 1U) {
    return fail("Invalid line bounds in SRMFH001 (requires full [0..terminalLines-1] coverage)");
  }
  if (hdr.numSlices != hdr.terminalLines) {
    return fail("SRMFH001 numSlices mismatch");
  }
  if (hdr.allOutOnly > 1U
      || hdr.numRolloutLayers == 0U
      || hdr.numRolloutLayers > static_cast<uint32_t>(MACRO_MAX_ROLLOUT_LAYERS)
      || hdr.reserved0 != 0U
      || hdr.reserved1 != 0U
      || hdr.reserved2 != 0ULL
      || hdr.reserved3 != 0ULL) {
    return fail("Invalid flags, layer count, or non-zero reserved field in SRMFH001");
  }
  if (hdr.numBoards == 0ULL || hdr.numBoards > static_cast<uint64_t>(MACRO_FH_MAX_CORE_BOARDS)) {
    return fail("Invalid numBoards in SRMFH001");
  }
  if (!std::isfinite(hdr.macroMarginTeq) || hdr.macroMarginTeq < 0.0) {
    return fail("Invalid macroMarginTeq in SRMFH001");
  }
  const uint64_t expectedKeysOff =
      sizeof(MacroFhHeader) + static_cast<uint64_t>(hdr.numSlices) * sizeof(MacroFhSliceMeta);
  const uint64_t keysBytes = hdr.numBoards * sizeof(BoardKey);
  const uint64_t expectedPayloadOff = expectedKeysOff + keysBytes;
  if (hdr.keysOffset != expectedKeysOff || hdr.payloadOffset != expectedPayloadOff) {
    return fail("Unexpected region offsets in SRMFH001");
  }
  const uint64_t sliceElems = hdr.numBoards * static_cast<uint64_t>(STATES_PER_BOARD);
  if (sliceElems / static_cast<uint64_t>(STATES_PER_BOARD) != hdr.numBoards) {
    return fail("Overflow computing SRMFH001 slice elements");
  }
  const uint64_t payloadBytes =
      static_cast<uint64_t>(hdr.numSlices) * sliceElems * sizeof(uint16_t);
  const uint64_t expectedFileBytes = expectedPayloadOff + payloadBytes;
  if (fileBytes != expectedFileBytes) {
    return fail("SRMFH001 file size mismatch (got "
                + std::to_string(fileBytes)
                + ", expected "
                + std::to_string(expectedFileBytes)
                + ")");
  }
  return true;
}

inline uint64_t computeRolloutLayersHash64(const std::vector<const MacroRolloutLayer *> &layers) {
  uint64_t h = 0x517CC1B727220A95ULL;
  h = hashMix64(h, static_cast<uint64_t>(layers.size()));
  for (const auto *layer : layers) {
    const auto &hdr = layer->header;
    uint64_t gammaBits = 0ULL;
    std::memcpy(&gammaBits, &hdr.gamma, sizeof(gammaBits));
    h = hashMix64(h, hdr.graphHash64);
    h = hashMix64(h, hdr.guideNnHash64);
    h = hashMix64(h, hdr.passSeed);
    h = hashMix64(h, (static_cast<uint64_t>(hdr.hMax) << 32U) | hdr.beamWidth);
    h = hashMix64(h, (static_cast<uint64_t>(hdr.crisisBeam) << 32U) | hdr.crisisMinH);
    h = hashMix64(h, (static_cast<uint64_t>(hdr.flags) << 32U) | hdr.discountMode);
    h = hashMix64(h, gammaBits);
    h = hashMix64(h, hdr.reenteredCount);
    h = hashMix64(h, hdr.diedCount);
    h = hashMix64(h, hdr.timeoutCount);
  }
  return detail::splitmix64Mix(h);
}

// Read-only memory-mapped SRMFH001 multi-slice tablebase with zero-copy FlatBoardIndex + Bloom.
class IndexedMacroFhTablebase {
public:
  IndexedMacroFhTablebase() = default;
  ~IndexedMacroFhTablebase() { close(); }

  IndexedMacroFhTablebase(const IndexedMacroFhTablebase &) = delete;
  IndexedMacroFhTablebase &operator=(const IndexedMacroFhTablebase &) = delete;

  void close() noexcept {
#ifndef _WIN32
    if (mapped_ != nullptr && mapped_ != MAP_FAILED) {
      ::munmap(mapped_, mappedBytes_);
    }
    mapped_ = nullptr;
    mappedBytes_ = 0;
#endif
    ownedBuf_.clear();
    slicesMeta_.clear();
    coreIndex_ = FlatBoardIndex{};
    header_ = MacroFhHeader{};
    keysPtr_ = nullptr;
    payloadPtr_ = nullptr;
    sliceStride_ = 0;
    loaded_ = false;
  }

  bool open(const std::string &path, std::string *errOut = nullptr, bool buildBloom = true) {
    close();
    auto fail = [&](const std::string &msg) {
      close();
      if (errOut != nullptr) {
        *errOut = msg;
      }
      return false;
    };

    std::error_code ec;
    const uint64_t fileBytes = std::filesystem::file_size(path, ec);
    if (ec || fileBytes < sizeof(MacroFhHeader)) {
      return fail("Cannot stat SRMFH001 or truncated header: " + path);
    }

    const uint8_t *base = nullptr;
#ifndef _WIN32
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
      return fail("Failed to open SRMFH001: " + path);
    }
    void *mem = ::mmap(nullptr, static_cast<size_t>(fileBytes), PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (mem == MAP_FAILED) {
      return fail("mmap failed on SRMFH001: " + path);
    }
    mapped_ = mem;
    mappedBytes_ = static_cast<size_t>(fileBytes);
    base = static_cast<const uint8_t *>(mem);
#else
    std::ifstream in(path, std::ios::binary);
    if (!in) {
      return fail("Failed to open SRMFH001: " + path);
    }
    ownedBuf_.resize(static_cast<size_t>(fileBytes));
    in.read(reinterpret_cast<char *>(ownedBuf_.data()), static_cast<std::streamsize>(fileBytes));
    if (!in.good()) {
      return fail("Failed reading SRMFH001: " + path);
    }
    base = ownedBuf_.data();
#endif

    std::memcpy(&header_, base, sizeof(MacroFhHeader));
    if (!validateMacroFhHeader(header_, fileBytes, errOut)) {
      close();
      return false;
    }

    slicesMeta_.resize(header_.numSlices);
    std::memcpy(slicesMeta_.data(), base + sizeof(MacroFhHeader),
                static_cast<size_t>(header_.numSlices) * sizeof(MacroFhSliceMeta));
    for (uint32_t s = 0; s < header_.numSlices; ++s) {
      const auto &m = slicesMeta_[s];
      if (m.lineCount != header_.minLines + s
          || m.reserved0 != 0U
          || !std::isfinite(m.scale)
          || m.scale < 0.0f
          || !std::isfinite(m.maxValue)
          || m.maxValue < 0.0f
          || !std::isfinite(m.emptyBoardValue)
          || m.emptyBoardValue < 0.0
          || !std::isfinite(m.residual)
          || m.residual < 0.0) {
        return fail("Corrupt slice metadata in SRMFH001 at slice " + std::to_string(s));
      }
    }

    keysPtr_ = reinterpret_cast<const BoardKey *>(base + header_.keysOffset);
    payloadPtr_ = reinterpret_cast<const uint16_t *>(base + header_.payloadOffset);

    // Zero-copy validation of strictly sorted keys + hash + FlatBoardIndex build.
    const size_t nBoards = static_cast<size_t>(header_.numBoards);
    uint64_t h = 0xCBF29CE484222325ULL;
    h = hashMix64(h, static_cast<uint64_t>(nBoards));
    for (size_t i = 0; i < nBoards; ++i) {
      if (i > 0 && !(keysPtr_[i - 1] < keysPtr_[i])) {
        return fail("SRMFH001 keys are not strictly ascending");
      }
      h = hashMix64(h, keysPtr_[i].lo);
      h = hashMix64(h, keysPtr_[i].hi);
    }
    if (detail::splitmix64Mix(h) != header_.coreStateHash64) {
      return fail("SRMFH001 coreStateHash64 mismatch");
    }
    if (!coreIndex_.buildFromAccessor(
            nBoards, [&](size_t i) noexcept -> BoardKey { return keysPtr_[i]; }, errOut,
            buildBloom)) {
      close();
      return false;
    }
#ifndef _WIN32
    // Random-access hint for multi-threaded probe workloads (avoids kernel read-ahead thrashing).
    (void)::madvise(mapped_, mappedBytes_, MADV_RANDOM);
#endif
    sliceStride_ = nBoards * STATES_PER_BOARD;
    loaded_ = true;
    return true;
  }

  bool isLoaded() const noexcept { return loaded_; }
  const MacroFhHeader &header() const noexcept { return header_; }
  const FlatBoardIndex &index() const noexcept { return coreIndex_; }
  const BoardKey *keys() const noexcept { return keysPtr_; }
  size_t numBoards() const noexcept { return static_cast<size_t>(header_.numBoards); }
  int minLines() const noexcept { return static_cast<int>(header_.minLines); }
  int maxLines() const noexcept { return static_cast<int>(header_.maxLines); }
  int terminalLines() const noexcept { return static_cast<int>(header_.terminalLines); }
  InputSpeed inputSpeed() const noexcept { return static_cast<InputSpeed>(header_.inputSpeed); }
  RngMode rngMode() const noexcept { return static_cast<RngMode>(header_.rngMode); }

  double emptyBoardValue(int lines) const noexcept {
    if (!loaded_ || lines < minLines() || lines > maxLines()) {
      return 0.0;
    }
    return slicesMeta_[static_cast<size_t>(lines - minLines())].emptyBoardValue;
  }

  double lookupPiece(uint32_t boardId, int piece, int lines) const noexcept {
    if (!loaded_
        || lines < minLines()
        || lines > maxLines()
        || boardId >= header_.numBoards
        || piece < 0
        || piece >= NUM_PIECES) {
      return 0.0;
    }
    const size_t s = static_cast<size_t>(lines - minLines());
    const float sc = slicesMeta_[s].scale;
    const uint16_t q = payloadPtr_[s * sliceStride_
                                   + static_cast<size_t>(boardId) * STATES_PER_BOARD
                                   + static_cast<size_t>(piece)];
    return static_cast<double>(q) * static_cast<double>(sc);
  }

  void lookupRow(uint32_t boardId, int lines, double outRow[NUM_PIECES]) const noexcept {
    if (!loaded_ || lines < minLines() || lines > maxLines() || boardId >= header_.numBoards) {
      for (int p = 0; p < NUM_PIECES; ++p) {
        outRow[p] = 0.0;
      }
      return;
    }
    const size_t s = static_cast<size_t>(lines - minLines());
    const double sc = static_cast<double>(slicesMeta_[s].scale);
    const uint16_t *row =
        payloadPtr_ + s * sliceStride_ + static_cast<size_t>(boardId) * STATES_PER_BOARD;
    for (int p = 0; p < NUM_PIECES; ++p) {
      outRow[p] = static_cast<double>(row[p]) * sc;
    }
  }

  bool lookupByKey(const BoardKey &key, int piece, int lines, double &valOut) const noexcept {
    const uint32_t id = coreIndex_.findFiltered(key);
    if (id == INVALID_BOARD_ID) {
      return false;
    }
    valOut = lookupPiece(id, piece, lines);
    return true;
  }

  const MacroFhSliceMeta &sliceMeta(int lines) const noexcept {
    return slicesMeta_[static_cast<size_t>(lines - minLines())];
  }

private:
  bool loaded_ = false;
  MacroFhHeader header_{};
  std::vector<MacroFhSliceMeta> slicesMeta_;
  FlatBoardIndex coreIndex_;
  const BoardKey *keysPtr_ = nullptr;
  const uint16_t *payloadPtr_ = nullptr;
  size_t sliceStride_ = 0;
#ifndef _WIN32
  void *mapped_ = nullptr;
  size_t mappedBytes_ = 0;
#endif
  std::vector<uint8_t> ownedBuf_;
};

// ============================================================================
// Precomputed Exact 0-Frame Core Transition Graph (Ply-1 + Ply-2 OUT->TB2 CSR)
// ============================================================================

struct CoreTransitionGraph20 {
  uint32_t numBoards = 0;

  // Ply-1 in-core edges indexed by [b * 7 + curP].
  // Packed uint32_t: (childId1 << 4) | (lc1 & 0xF).
  std::vector<uint32_t> ply1RowPtr;
  std::vector<uint32_t> ply1Edges;

  // Maximum line clear (0..4) among out-of-core ply-1 moves for [b * 7 + curP].
  std::vector<uint8_t> maxOutLc1;

  // Compact Ply-2 OUT->TB2 edges: per-board start offset + 49 uint16_t per-(curP, nextP) counts.
  // Packed uint32_t: (childId2 << 6) | ((lc1 & 0x7) << 3) | (lc2 & 0x7).
  std::vector<uint64_t> tb2BoardStart;
  std::vector<uint16_t> tb2PnCount;
  std::vector<uint32_t> tb2Edges;

  // For [b * 49 + curP * 7 + nextP], packed 5 x 3-bit fields: bits [3*lc1 .. 3*lc1 + 2] hold the
  // max lc2 (0..4) among out-of-core ply-2 moves following an out-of-core ply-1 move with `lc1`.
  std::vector<uint16_t> maxOutPly2ByLc1;

  static constexpr uint32_t packPly1(uint32_t cid1, uint8_t lc1) noexcept {
    return (cid1 << 4U) | (static_cast<uint32_t>(lc1) & 0xFU);
  }
  static constexpr uint32_t unpackPly1Child(uint32_t e) noexcept { return e >> 4U; }
  static constexpr uint8_t unpackPly1Lc(uint32_t e) noexcept {
    return static_cast<uint8_t>(e & 0xFU);
  }

  static constexpr uint32_t packTb2(uint32_t cid2, uint8_t lc1, uint8_t lc2) noexcept {
    return (cid2 << 6U)
           | ((static_cast<uint32_t>(lc1) & 0x7U) << 3U)
           | (static_cast<uint32_t>(lc2) & 0x7U);
  }
  static constexpr uint32_t unpackTb2Child(uint32_t e) noexcept { return e >> 6U; }
  static constexpr uint8_t unpackTb2Lc1(uint32_t e) noexcept {
    return static_cast<uint8_t>((e >> 3U) & 0x7U);
  }
  static constexpr uint8_t unpackTb2Lc2(uint32_t e) noexcept {
    return static_cast<uint8_t>(e & 0x7U);
  }

  static constexpr uint16_t updateOutPly2Mask(uint16_t mask, uint8_t lc1, uint8_t lc2) noexcept {
    if (lc1 > 4U || lc2 == 0U || lc2 > 4U) {
      return mask;
    }
    const unsigned shift = static_cast<unsigned>(lc1) * 3U;
    const uint8_t cur = static_cast<uint8_t>((mask >> shift) & 0x7U);
    if (lc2 > cur) {
      mask =
          static_cast<uint16_t>((mask & ~(0x7U << shift)) | (static_cast<uint32_t>(lc2) << shift));
    }
    return mask;
  }
  static constexpr uint8_t getOutPly2MaxLc2(uint16_t mask, uint8_t lc1) noexcept {
    return static_cast<uint8_t>((mask >> (static_cast<unsigned>(lc1) * 3U)) & 0x7U);
  }
};

// Builds exact deduplicated Ply-1 + Ply-2 OUT->TB2 CSR transition graph plus out-of-core terminal
// clear envelopes for all boards in `coreKeys` (including !fitsKey ply-1 overhangs).
// Deterministic 1T == MT; phased CSR assembly minimizes peak RAM.
inline bool buildCoreTransitionGraph20(const std::vector<BoardKey> &coreKeys,
                                       const FlatBoardIndex &coreIndex, int gravity,
                                       InputSpeed inputSpeed, int numThreads,
                                       CoreTransitionGraph20 &out, std::string *errOut = nullptr,
                                       bool verbose = true) {
  out = CoreTransitionGraph20{};
  if (coreKeys.empty() || coreKeys.size() > static_cast<size_t>(MACRO_FH_MAX_CORE_BOARDS)) {
    if (errOut != nullptr) {
      *errOut = "Invalid coreKeys size for CoreTransitionGraph20";
    }
    return false;
  }
  const size_t nBoards = coreKeys.size();
  out.numBoards = static_cast<uint32_t>(nBoards);
  const int threads = std::max(1, numThreads);
  const auto t0 = std::chrono::steady_clock::now();

  constexpr size_t CHUNK_BOARDS = 2048;
  const size_t numChunks = (nBoards + CHUNK_BOARDS - 1) / CHUNK_BOARDS;

  struct alignas(128) ChunkOut {
    std::vector<uint32_t> ply1Counts; // boardsInChunk * 7
    std::vector<uint32_t> ply1Edges;
    std::vector<uint8_t> maxOutLc1;  // boardsInChunk * 7
    std::vector<uint16_t> tb2Counts; // boardsInChunk * 49
    std::vector<uint32_t> tb2Edges;
    std::vector<uint16_t> maxOutPly2; // boardsInChunk * 49
    bool tb2Overflow = false;
  };
  std::vector<ChunkOut> chunks(numChunks);

  std::atomic<size_t> nextChunk{0};
  std::atomic<size_t> doneBoards{0};
  std::atomic<size_t> nextLogPct{10};

  std::vector<std::thread> workers;
  workers.reserve(static_cast<size_t>(threads));
  for (int t = 0; t < threads; ++t) {
    workers.emplace_back([&]() {
      PlacementList pl1;
      PlacementList pl2;
      std::vector<uint32_t> p1Buf;
      std::vector<uint32_t> tb2Buf[NUM_PIECES];
      p1Buf.reserve(64);
      for (int n = 0; n < NUM_PIECES; ++n) {
        tb2Buf[n].reserve(64);
      }
      uint16_t rows1[BOARD_ROWS];
      uint16_t scratchRows2[BOARD_ROWS];

      for (;;) {
        const size_t ci = nextChunk.fetch_add(1, std::memory_order_relaxed);
        if (ci >= numChunks) {
          break;
        }
        const size_t bBegin = ci * CHUNK_BOARDS;
        const size_t bEnd = std::min(nBoards, bBegin + CHUNK_BOARDS);
        const size_t bCnt = bEnd - bBegin;

        auto &co = chunks[ci];
        co.ply1Counts.assign(bCnt * NUM_PIECES, 0U);
        co.maxOutLc1.assign(bCnt * NUM_PIECES, 0U);
        co.tb2Counts.assign(bCnt * 49U, 0U);
        co.maxOutPly2.assign(bCnt * 49U, 0U);
        co.ply1Edges.reserve(bCnt * 128U);
        co.tb2Edges.reserve(bCnt * 512U);

        for (size_t b = bBegin; b < bEnd; ++b) {
          const size_t lb = b - bBegin;
          const Board20 board = Board20::fromKey(coreKeys[b]);
          const TuckSetupInfo t1 = computeTuckSetupInfo(board);

          for (int curP = 0; curP < NUM_PIECES; ++curP) {
            findPlacements(board, t1, curP, gravity, pl1, inputSpeed);
            p1Buf.clear();
            uint8_t curMaxOutLc1 = 0U;
            uint16_t outPly2Mask[NUM_PIECES] = {};
            for (int n = 0; n < NUM_PIECES; ++n) {
              tb2Buf[n].clear();
            }

            for (int i = 0; i < pl1.count; ++i) {
              const CompactPlacement &m1 = pl1.data[i];
              const uint8_t lc1 = applyPlacement20(board, curP, m1.rot, m1.x, m1.y, rows1);
              const int startRow =
                  (lc1 == 0) ? std::max(0, std::min(static_cast<int>(board.topNonEmptyRow),
                                                    static_cast<int>(m1.y)))
                             : 0;
              BoardKey k1{};
              uint32_t cid1 = INVALID_BOARD_ID;
              if (encodeBoardKey(rows1, k1, startRow)) {
                cid1 = coreIndex.findFiltered(k1);
              }
              if (cid1 != INVALID_BOARD_ID) {
                p1Buf.push_back(CoreTransitionGraph20::packPly1(cid1, lc1));
                continue;
              }

              if (lc1 > curMaxOutLc1) {
                curMaxOutLc1 = lc1;
              }

              // Out-of-core ply-1 child (fitsKey OR !fitsKey): expand ply-2 OUT->TB2 + terminal
              // clear envelope.
              const Board20 b1 = Board20::fromRows(rows1);
              const TuckSetupInfo t2 = computeTuckSetupInfo(b1);
              if (detail::canPly2ReachFitsKey(b1)) {
                detail::BoardSurfHoles20 b1Surf{};
                b1Surf.initFromBoard(b1);
                for (int nextP = 0; nextP < NUM_PIECES; ++nextP) {
                  findPlacements(b1, t2, nextP, gravity, pl2, inputSpeed);
                  auto &dst = tb2Buf[nextP];
                  uint16_t &mask = outPly2Mask[nextP];
                  detail::forEachBloomFilteredPlacement20(
                      b1, b1Surf, nextP, pl2, coreIndex, scratchRows2,
                      [&](uint8_t lc2, uint32_t cid2) noexcept {
                        dst.push_back(CoreTransitionGraph20::packTb2(cid2, lc1, lc2));
                      },
                      [&](uint8_t lc2) noexcept {
                        if (lc2 > 0U) {
                          mask = CoreTransitionGraph20::updateOutPly2Mask(mask, lc1, lc2);
                        }
                      },
                      []() noexcept {});
                }
              } else {
                // Cannot reach fitsKey on ply-2, but can still clear lines to cross killscreen.
                for (int nextP = 0; nextP < NUM_PIECES; ++nextP) {
                  findPlacements(b1, t2, nextP, gravity, pl2, inputSpeed);
                  uint16_t &mask = outPly2Mask[nextP];
                  for (int j = 0; j < pl2.count; ++j) {
                    const CompactPlacement &m2 = pl2.data[j];
                    const uint8_t lc2 =
                        applyPlacement20(b1, nextP, m2.rot, m2.x, m2.y, scratchRows2);
                    if (lc2 > 0U) {
                      mask = CoreTransitionGraph20::updateOutPly2Mask(mask, lc1, lc2);
                    }
                  }
                }
              }
            }

            std::sort(p1Buf.begin(), p1Buf.end());
            p1Buf.erase(std::unique(p1Buf.begin(), p1Buf.end()), p1Buf.end());
            const size_t bp = lb * NUM_PIECES + static_cast<size_t>(curP);
            co.ply1Counts[bp] = static_cast<uint32_t>(p1Buf.size());
            co.maxOutLc1[bp] = curMaxOutLc1;
            co.ply1Edges.insert(co.ply1Edges.end(), p1Buf.begin(), p1Buf.end());

            for (int nextP = 0; nextP < NUM_PIECES; ++nextP) {
              auto &dst = tb2Buf[nextP];
              std::sort(dst.begin(), dst.end());
              dst.erase(std::unique(dst.begin(), dst.end()), dst.end());
              const size_t pn = static_cast<size_t>(curP * NUM_PIECES + nextP);
              if (dst.size() > static_cast<size_t>(std::numeric_limits<uint16_t>::max())) {
                co.tb2Overflow = true;
              }
              co.tb2Counts[lb * 49U + pn] = static_cast<uint16_t>(dst.size());
              co.maxOutPly2[lb * 49U + pn] = outPly2Mask[nextP];
              co.tb2Edges.insert(co.tb2Edges.end(), dst.begin(), dst.end());
            }
          }
        }
        co.ply1Edges.shrink_to_fit();
        co.tb2Edges.shrink_to_fit();

        const size_t done = doneBoards.fetch_add(bCnt, std::memory_order_relaxed) + bCnt;
        if (verbose) {
          const size_t pct = (done * 100U) / nBoards;
          size_t expected = nextLogPct.load(std::memory_order_relaxed);
          while (pct >= expected && expected <= 90U) {
            if (nextLogPct.compare_exchange_weak(expected, expected + 10U,
                                                 std::memory_order_relaxed)) {
              const double sec =
                  std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
              const double eta =
                  (done > 0) ? sec * (static_cast<double>(nBoards - done) / done) : 0.0;
              printf("  [core-graph] %zu/%zu (%zu%%) -- %.1fs elapsed, ETA %.1fm\n", done, nBoards,
                     pct, sec, eta / 60.0);
              fflush(stdout);
              break;
            }
          }
        }
      }
    });
  }
  for (auto &w : workers) {
    w.join();
  }

  for (size_t ci = 0; ci < numChunks; ++ci) {
    if (chunks[ci].tb2Overflow) {
      if (errOut != nullptr) {
        *errOut = "tb2 per-(board, curP, nextP) edge count exceeded uint16_t limit";
      }
      return false;
    }
  }

  // Phase 1: Assemble ply-1 CSR + maxOutLc1, then release all chunk ply-1 buffers immediately.
  out.ply1RowPtr.resize(nBoards * NUM_PIECES + 1U, 0U);
  out.maxOutLc1.resize(nBoards * NUM_PIECES, 0U);
  uint64_t totalPly1 = 0;
  for (size_t ci = 0; ci < numChunks; ++ci) {
    const size_t bBegin = ci * CHUNK_BOARDS;
    const size_t bEnd = std::min(nBoards, bBegin + CHUNK_BOARDS);
    const size_t bCnt = bEnd - bBegin;
    const auto &co = chunks[ci];
    for (size_t i = 0; i < bCnt * NUM_PIECES; ++i) {
      totalPly1 += co.ply1Counts[i];
      if (totalPly1 > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        if (errOut != nullptr) {
          *errOut = "ply1Edges exceeds uint32_t CSR limit";
        }
        return false;
      }
      out.ply1RowPtr[bBegin * NUM_PIECES + i + 1U] = static_cast<uint32_t>(totalPly1);
    }
    std::memcpy(out.maxOutLc1.data() + bBegin * NUM_PIECES, co.maxOutLc1.data(),
                bCnt * NUM_PIECES * sizeof(uint8_t));
  }
  out.ply1Edges.resize(static_cast<size_t>(totalPly1));
  uint64_t p1Off = 0;
  for (size_t ci = 0; ci < numChunks; ++ci) {
    auto &co = chunks[ci];
    if (!co.ply1Edges.empty()) {
      std::memcpy(out.ply1Edges.data() + p1Off, co.ply1Edges.data(),
                  co.ply1Edges.size() * sizeof(uint32_t));
      p1Off += co.ply1Edges.size();
    }
    std::vector<uint32_t>().swap(co.ply1Counts);
    std::vector<uint32_t>().swap(co.ply1Edges);
    std::vector<uint8_t>().swap(co.maxOutLc1);
  }

  // Phase 2: Assemble compact ply-2 CSR + maxOutPly2ByLc1, releasing chunks as we copy.
  out.tb2BoardStart.resize(nBoards + 1U, 0ULL);
  out.tb2PnCount.resize(nBoards * 49U, 0U);
  out.maxOutPly2ByLc1.resize(nBoards * 49U, 0U);
  uint64_t totalTb2 = 0;
  for (size_t ci = 0; ci < numChunks; ++ci) {
    const size_t bBegin = ci * CHUNK_BOARDS;
    const size_t bEnd = std::min(nBoards, bBegin + CHUNK_BOARDS);
    const size_t bCnt = bEnd - bBegin;
    auto &co = chunks[ci];
    for (size_t lb = 0; lb < bCnt; ++lb) {
      for (size_t pn = 0; pn < 49U; ++pn) {
        totalTb2 += co.tb2Counts[lb * 49U + pn];
      }
      out.tb2BoardStart[bBegin + lb + 1U] = totalTb2;
    }
    std::memcpy(out.tb2PnCount.data() + bBegin * 49U, co.tb2Counts.data(),
                bCnt * 49U * sizeof(uint16_t));
    std::memcpy(out.maxOutPly2ByLc1.data() + bBegin * 49U, co.maxOutPly2.data(),
                bCnt * 49U * sizeof(uint16_t));
    std::vector<uint16_t>().swap(co.tb2Counts);
    std::vector<uint16_t>().swap(co.maxOutPly2);
  }
  out.tb2Edges.resize(static_cast<size_t>(totalTb2));
  uint64_t tb2Off = 0;
  for (size_t ci = 0; ci < numChunks; ++ci) {
    auto &co = chunks[ci];
    if (!co.tb2Edges.empty()) {
      std::memcpy(out.tb2Edges.data() + tb2Off, co.tb2Edges.data(),
                  co.tb2Edges.size() * sizeof(uint32_t));
      tb2Off += co.tb2Edges.size();
    }
    std::vector<uint32_t>().swap(co.tb2Edges);
  }

  if (verbose) {
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const double ply1Mb = static_cast<double>(out.ply1Edges.size() * sizeof(uint32_t)
                                              + out.ply1RowPtr.size() * sizeof(uint32_t)
                                              + out.maxOutLc1.size() * sizeof(uint8_t))
                          / (1024.0 * 1024.0);
    const double tb2Mb = static_cast<double>(out.tb2Edges.size() * sizeof(uint32_t)
                                             + out.tb2BoardStart.size() * sizeof(uint64_t)
                                             + out.tb2PnCount.size() * sizeof(uint16_t)
                                             + out.maxOutPly2ByLc1.size() * sizeof(uint16_t))
                         / (1024.0 * 1024.0);
    printf("DONE core transition graph: boards=%zu | ply1=%llu (%.1f MB) | tb2=%llu (%.1f MB) | "
           "%.1fs\n",
           nBoards, static_cast<unsigned long long>(totalPly1), ply1Mb,
           static_cast<unsigned long long>(totalTb2), tb2Mb, sec);
    fflush(stdout);
  }
  return true;
}

// ============================================================================
// Exact Backward-Induction Closed-MDP Finite-Horizon Solver (L = terminal-1 -> 0)
// ============================================================================

struct MacroFhSolveConfig {
  int level = 19;
  int terminalLines = MACRO_FH_FULL19_TERMINAL_LINES; // 230
  InputSpeed inputSpeed = InputSpeed::Hz30;
  RngMode rngMode = RngMode::Nes;
  bool allOutOnly = false; // false = Opt 2 (TB-competitive), true = Opt 1 (allOut-only)
  double macroMarginTeq = 0.05;
  double sliceTolPts = 1e-2; // VI fallback intra-slice convergence tolerance in NES points
  int maxIntraIters = 100;   // VI fallback iteration cap
  int numThreads = 1;
  bool verbose = true;
};

struct MacroFhSolveResult {
  bool ok = false;
  std::string error;
  MacroFhHeader header{};
  std::vector<MacroFhSliceMeta> slicesMeta;
  // Populated when `streamOutPath` is empty; left empty when streaming directly to disk.
  std::vector<uint16_t> quantizedPayloads;
  bool usedExactCellDag = false;
  double solveSec = 0.0;
};

// Solves all slices L = terminalLines - 1 -> 0 backward.
// If `streamOutPath` is non-empty, streams each quantized slice directly to an atomic temp file
// (eliminating the full numSlices * numBoards * 7 * 2B heap allocation) and renames on success.
inline MacroFhSolveResult
solveMacroFh20(const std::vector<BoardKey> &coreKeys, const CoreTransitionGraph20 &coreGraph,
               const MacroGraph &macroGraph, const std::vector<const MacroRolloutLayer *> &layers,
               const MacroFhSolveConfig &cfg, const std::string &streamOutPath = "") {
  MacroFhSolveResult res{};
  const auto t0 = std::chrono::steady_clock::now();

  if (coreKeys.empty()
      || coreKeys.size() > static_cast<size_t>(MACRO_FH_MAX_CORE_BOARDS)
      || !macroGraph.isLoaded()
      || coreKeys.size() != coreGraph.numBoards
      || coreKeys.size() != macroGraph.header.numCoreBoards) {
    res.error = "Invalid coreKeys, unloaded macroGraph, or board count mismatch";
    return res;
  }
  const size_t nBoards = coreKeys.size();
  if (coreGraph.ply1RowPtr.size() != nBoards * NUM_PIECES + 1U
      || coreGraph.maxOutLc1.size() != nBoards * NUM_PIECES
      || coreGraph.tb2BoardStart.size() != nBoards + 1U
      || coreGraph.tb2PnCount.size() != nBoards * 49U
      || coreGraph.maxOutPly2ByLc1.size() != nBoards * 49U) {
    res.error = "CoreTransitionGraph20 CSR arrays have inconsistent sizes";
    return res;
  }
  const uint64_t coreHash = computeCoreKeysHash64(coreKeys);
  if (coreHash != macroGraph.header.coreStateHash64) {
    res.error = "coreKeys hash does not match SRMAC002 coreStateHash64";
    return res;
  }
  if (cfg.level != 19
      || cfg.terminalLines <= 0
      || cfg.terminalLines > MACRO_FH_MAX_TERMINAL_LINES) {
    res.error = "Invalid level or terminalLines (expected level=19, terminalLines in 1..230)";
    return res;
  }
  if (macroGraph.header.level != static_cast<uint32_t>(cfg.level)
      || macroGraph.header.inputSpeed != static_cast<uint32_t>(cfg.inputSpeed)
      || macroGraph.header.rngMode != static_cast<uint32_t>(cfg.rngMode)) {
    res.error = "SRMAC002 level/inputSpeed/rngMode does not match MacroFhSolveConfig";
    return res;
  }
  if (!cfg.allOutOnly && (macroGraph.header.flags & MACRO_GRAPH_FLAG_DUAL_OPT2) == 0U) {
    res.error = "Opt 2 solve (allOutOnly=false) requires SRMAC002 with MACRO_GRAPH_FLAG_DUAL_OPT2";
    return res;
  }
  if (!std::isfinite(cfg.macroMarginTeq)
      || cfg.macroMarginTeq < 0.0
      || !std::isfinite(cfg.sliceTolPts)
      || !(cfg.sliceTolPts > 0.0)
      || cfg.maxIntraIters <= 0) {
    res.error = "Invalid macroMarginTeq, sliceTolPts, or maxIntraIters";
    return res;
  }
  if (layers.empty() || layers.size() > static_cast<size_t>(MACRO_MAX_ROLLOUT_LAYERS)) {
    res.error = "Invalid number of rollout layers for FH solve";
    return res;
  }
  std::unordered_set<uint64_t> seenSeeds;
  for (size_t i = 0; i < layers.size(); ++i) {
    const auto *layer = layers[i];
    if (layer == nullptr
        || !layer->isComplete()
        || layer->header.graphHash64 != macroGraph.header.graphHash64
        || layer->header.numMacroNodes != macroGraph.header.numMacroNodes
        || layer->header.numCoreBoards != macroGraph.header.numCoreBoards) {
      res.error = "Rollout layer incomplete or graphHash64/counts mismatch";
      return res;
    }
    if (!seenSeeds.insert(layer->header.passSeed).second) {
      res.error = "Duplicate passSeed across rollout layers";
      return res;
    }
    if (i > 0) {
      std::string cErr;
      if (!validateRolloutLayerConsistency(*layers[0], *layer, &cErr)) {
        res.error = cErr;
        return res;
      }
      if (layers[0]->header.discountMode != layer->header.discountMode
          || std::abs(layers[0]->header.gamma - layer->header.gamma) > 1e-12) {
        res.error = "Mismatched gamma/discountMode across rollout layers";
        return res;
      }
    }
  }

  const size_t nStates = nBoards * STATES_PER_BOARD;
  const size_t nMacroNodes = static_cast<size_t>(macroGraph.header.numMacroNodes);
  const int nSlices = cfg.terminalLines;
  const int threads = std::max(1, cfg.numThreads);
  const auto transProb = detail::buildTransitionProbMatrix(cfg.rngMode);
  const auto tbPow = makePerPieceTiebreakPowers();
  const double invLayers = 1.0 / static_cast<double>(layers.size());

  std::array<double, NUM_PIECES> piOpening{};
  for (int p = 0; p < NUM_PIECES; ++p) {
    piOpening[static_cast<size_t>(p)] = openingPieceProb(cfg.rngMode, p);
  }

  size_t emptyBoardIdx = nBoards;
  {
    auto it = std::lower_bound(coreKeys.begin(), coreKeys.end(), EMPTY_BOARD_KEY);
    if (it != coreKeys.end() && *it == EMPTY_BOARD_KEY) {
      emptyBoardIdx = static_cast<size_t>(it - coreKeys.begin());
    }
  }

  // Compute exact board filled cell counts (201 buckets, 0..200) and check if the intra-slice
  // lc == 0 subgraph is a strict increasing-cell DAG (true for all real Tetris placements, even
  // clipped row-0 locks that add only +2 or +3 visible cells).
  constexpr int NUM_CELL_BUCKETS = BOARD_ROWS * BOARD_WIDTH + 1; // 201 buckets (0..200)
  std::vector<uint8_t> boardBucket(nBoards, 0U);
  std::array<std::vector<uint32_t>, NUM_CELL_BUCKETS> bucketBoards;
  for (size_t b = 0; b < nBoards; ++b) {
    const int cells = boardFilledCells20(Board20::fromKey(coreKeys[b]));
    const int bk = std::clamp(cells, 0, NUM_CELL_BUCKETS - 1);
    boardBucket[b] = static_cast<uint8_t>(bk);
    bucketBoards[static_cast<size_t>(bk)].push_back(static_cast<uint32_t>(b));
  }

  // Scan active macro edges and rollout endpoints once to determine:
  //   1. `lcGt0NodeMap[macroId]` (compact ID for macro nodes used by lc1 + lc2 > 0 edges)
  //   2. `activeZeroLcNodes` (used only if VI fallback is needed)
  //   3. Exact `maxLc12`, `maxDLines`, `maxSpan`, and `isStrictCellDag`.
  constexpr uint32_t UNUSED_NODE = std::numeric_limits<uint32_t>::max();
  std::vector<uint32_t> lcGt0NodeMap(nMacroNodes, UNUSED_NODE);
  std::vector<uint32_t> lcGt0Nodes;
  std::vector<uint8_t> nodeUsedZeroLc(nMacroNodes, 0U);
  std::vector<uint8_t> nodeMaxParentBucketZero(nMacroNodes, 0U);
  int maxLc12 = 1;
  bool isStrictCellDag = true;

  for (size_t b = 0; b < nBoards; ++b) {
    const uint8_t bBk = boardBucket[b];
    // Verify ply-1 lc1 == 0 edges strictly increase cell bucket.
    for (int curP = 0; curP < NUM_PIECES; ++curP) {
      const uint32_t pBeg = coreGraph.ply1RowPtr[b * NUM_PIECES + static_cast<size_t>(curP)];
      const uint32_t pEnd = coreGraph.ply1RowPtr[b * NUM_PIECES + static_cast<size_t>(curP) + 1U];
      for (uint32_t ei = pBeg; ei < pEnd; ++ei) {
        const uint32_t e = coreGraph.ply1Edges[ei];
        if (CoreTransitionGraph20::unpackPly1Lc(e) == 0U) {
          const uint32_t cid1 = CoreTransitionGraph20::unpackPly1Child(e);
          if (boardBucket[cid1] <= bBk) {
            isStrictCellDag = false;
          }
        }
      }
    }
    // Verify ply-2 lc1 == lc2 == 0 edges strictly increase cell bucket.
    const uint64_t tBegB = coreGraph.tb2BoardStart[b];
    const uint64_t tEndB = coreGraph.tb2BoardStart[b + 1U];
    for (uint64_t ei = tBegB; ei < tEndB; ++ei) {
      const uint32_t e = coreGraph.tb2Edges[ei];
      if (CoreTransitionGraph20::unpackTb2Lc1(e) == 0U
          && CoreTransitionGraph20::unpackTb2Lc2(e) == 0U) {
        const uint32_t cid2 = CoreTransitionGraph20::unpackTb2Child(e);
        if (boardBucket[cid2] <= bBk) {
          isStrictCellDag = false;
        }
      }
    }
    // Scan active macro edges.
    const uint32_t mBeg = macroGraph.rowPtr[b];
    const uint32_t mEnd = macroGraph.rowPtr[b + 1U];
    for (uint32_t ei = mBeg; ei < mEnd; ++ei) {
      const MacroEdge &me = macroGraph.edges[ei];
      if (cfg.allOutOnly && !me.isAllOut()) {
        continue;
      }
      const int lc12 = static_cast<int>(me.lc1) + static_cast<int>(me.lc2);
      if (lc12 > maxLc12) {
        maxLc12 = lc12;
      }
      if (lc12 > 0) {
        if (lcGt0NodeMap[me.macroId] == UNUSED_NODE) {
          lcGt0NodeMap[me.macroId] = static_cast<uint32_t>(lcGt0Nodes.size());
          lcGt0Nodes.push_back(me.macroId);
        }
      } else {
        if (nodeUsedZeroLc[me.macroId] == 0U || bBk > nodeMaxParentBucketZero[me.macroId]) {
          nodeMaxParentBucketZero[me.macroId] = bBk;
        }
        nodeUsedZeroLc[me.macroId] = 1U;
      }
    }
  }

  std::vector<uint32_t> activeZeroLcNodes;
  int maxDLines = 0;
  for (size_t m = 0; m < nMacroNodes; ++m) {
    const bool usedGt0 = (lcGt0NodeMap[m] != UNUSED_NODE);
    const bool usedZero = (nodeUsedZeroLc[m] != 0U);
    if (!usedGt0 && !usedZero) {
      continue;
    }
    if (usedZero) {
      activeZeroLcNodes.push_back(static_cast<uint32_t>(m));
    }
    const uint8_t maxParBk = nodeMaxParentBucketZero[m];
    for (const auto *layer : layers) {
      for (int n2 = 0; n2 < NUM_PIECES; ++n2) {
        const MacroEndpoint12 &ep = layer->at(static_cast<uint32_t>(m), n2);
        const int dL = static_cast<int>(ep.dLines());
        if (dL > maxDLines) {
          maxDLines = dL;
        }
        if (usedZero && dL == 0 && ep.isReentered()) {
          if (ep.reentryBoardId >= nBoards || boardBucket[ep.reentryBoardId] <= maxParBk) {
            isStrictCellDag = false;
          }
        }
      }
    }
  }
  std::vector<uint8_t>().swap(nodeUsedZeroLc);
  std::vector<uint8_t>().swap(nodeMaxParentBucketZero);
  std::vector<uint8_t>().swap(boardBucket);
  res.usedExactCellDag = isStrictCellDag;

  // Decide whether to allocate the compact macro-value ring for lc1 + lc2 > 0 edges (caches
  // E_k[evalMacroFhEndpoint] once per slice per lc > 0 macro node, eliminating 20x-80x gathers).
  const int macroRingSize = maxLc12 + 1;
  const size_t macroRingElems = lcGt0Nodes.size() * NUM_PIECES;
  const size_t macroRingBytes = static_cast<size_t>(macroRingSize) * macroRingElems * sizeof(float);
  const bool useMacroValRing =
      !lcGt0Nodes.empty() && macroRingBytes <= MACRO_FH_VAL_RING_BUDGET_BYTES;

  // Dynamic exact ring buffer size: guarantees zero slice wraparound for any dLines in [0..63]
  // and any lc1 + lc2 in [0..8].
  const int rawMaxSpan =
      useMacroValRing ? std::max(8, maxDLines) : std::max(8, maxLc12 + maxDLines);
  const int maxSpan = std::min(nSlices, rawMaxSpan);
  const int ringSize = std::min(nSlices, maxSpan + 1);

  std::vector<std::vector<float>> ringSlices(static_cast<size_t>(ringSize));
  for (int r = 0; r < ringSize; ++r) {
    ringSlices[static_cast<size_t>(r)].assign(nStates, 0.0f);
  }
  std::array<const float *, MACRO_FH_MAX_TERMINAL_LINES> slicePtr{};

  std::vector<std::vector<float>> macroValRing;
  std::array<const float *, MACRO_FH_MAX_TERMINAL_LINES> macroSlicePtr{};
  if (useMacroValRing) {
    macroValRing.resize(static_cast<size_t>(macroRingSize));
    for (int r = 0; r < macroRingSize; ++r) {
      macroValRing[static_cast<size_t>(r)].assign(macroRingElems, 0.0f);
    }
  } else {
    std::vector<uint32_t>().swap(lcGt0NodeMap);
    std::vector<uint32_t>().swap(lcGt0Nodes);
  }

  // Prepare header & optional atomic streaming writer.
  std::memcpy(res.header.magic, MACRO_FH_MAGIC, sizeof(MACRO_FH_MAGIC));
  res.header.version = MACRO_FH_VERSION;
  res.header.level = static_cast<uint32_t>(cfg.level);
  res.header.inputSpeed = static_cast<uint32_t>(cfg.inputSpeed);
  res.header.rngMode = static_cast<uint32_t>(cfg.rngMode);
  res.header.minLines = 0U;
  res.header.maxLines = static_cast<uint32_t>(nSlices - 1);
  res.header.terminalLines = static_cast<uint32_t>(nSlices);
  res.header.numSlices = static_cast<uint32_t>(nSlices);
  res.header.allOutOnly = cfg.allOutOnly ? 1U : 0U;
  res.header.numRolloutLayers = static_cast<uint32_t>(layers.size());
  res.header.reserved0 = 0U;
  res.header.reserved1 = 0U;
  res.header.numBoards = static_cast<uint64_t>(nBoards);
  res.header.coreStateHash64 = coreHash;
  res.header.graphHash64 = macroGraph.header.graphHash64;
  res.header.rolloutsHash64 = computeRolloutLayersHash64(layers);
  res.header.macroMarginTeq = cfg.macroMarginTeq;
  res.header.keysOffset =
      sizeof(MacroFhHeader) + static_cast<uint64_t>(nSlices) * sizeof(MacroFhSliceMeta);
  res.header.payloadOffset =
      res.header.keysOffset + static_cast<uint64_t>(nBoards) * sizeof(BoardKey);
  res.header.reserved2 = 0ULL;
  res.header.reserved3 = 0ULL;

  res.slicesMeta.resize(static_cast<size_t>(nSlices));

  const bool streaming = !streamOutPath.empty();
  std::string streamTmpPath;
  std::ofstream streamOut;
  std::vector<uint16_t> streamSliceBuf;
  auto abortStream = [&](const std::string &msg) -> MacroFhSolveResult {
    if (streamOut.is_open()) {
      streamOut.close();
    }
    if (!streamTmpPath.empty()) {
      std::error_code ec;
      std::filesystem::remove(streamTmpPath, ec);
    }
    res.error = msg;
    return res;
  };

  if (streaming) {
    const std::filesystem::path targetPath(streamOutPath);
    if (targetPath.has_parent_path()) {
      std::error_code ec;
      std::filesystem::create_directories(targetPath.parent_path(), ec);
    }
    const auto nowTicks = static_cast<unsigned long long>(
        std::chrono::steady_clock::now().time_since_epoch().count());
#ifndef _WIN32
    const unsigned long long pidTag = static_cast<unsigned long long>(::getpid());
#else
    const unsigned long long pidTag = 0ULL;
#endif
    streamTmpPath =
        streamOutPath + ".tmp." + std::to_string(pidTag) + "." + std::to_string(nowTicks);
    streamOut.open(streamTmpPath, std::ios::binary | std::ios::trunc);
    if (!streamOut.is_open()) {
      return abortStream("Failed to open streaming temp SRMFH001: " + streamTmpPath);
    }
    // Write placeholder header + meta + final coreKeys upfront so payload offsets exist cleanly.
    if (!writeAllBinary(streamOut, &res.header, sizeof(MacroFhHeader))
        || !writeAllBinary(streamOut, res.slicesMeta.data(),
                           res.slicesMeta.size() * sizeof(MacroFhSliceMeta))
        || !writeAllBinary(streamOut, coreKeys.data(), coreKeys.size() * sizeof(BoardKey))) {
      return abortStream("Failed writing header/keys to streaming SRMFH001: " + streamTmpPath);
    }
    streamSliceBuf.resize(nStates, 0U);
  } else {
    res.quantizedPayloads.resize(static_cast<size_t>(nSlices) * nStates, 0U);
  }

  // Per-slice working arrays (VI arrays allocated ONLY if !isStrictCellDag).
  std::vector<double> vCur(nStates, 0.0);
  std::vector<double> vNext;
  std::vector<double> bestFixedQ;
  std::vector<float> macroFrozenZero;
  std::vector<float> macroCurZero;
  struct alignas(128) AlignedDouble {
    double v = 0.0;
  };
  std::vector<AlignedDouble> threadScratch(static_cast<size_t>(threads));
  if (!isStrictCellDag) {
    vNext.assign(nStates, 0.0);
    bestFixedQ.assign(nBoards * 49U, 0.0);
    macroFrozenZero.assign(nMacroNodes * NUM_PIECES, 0.0f);
    macroCurZero.assign(nMacroNodes * NUM_PIECES, 0.0f);
  }

  if (cfg.verbose) {
    printf("  [FH-init] solver=%s | ringSlices=%d (maxSpan=%d) | macroValRing=%s (nodes=%zu, %.1f "
           "MB) | io=%s\n",
           isStrictCellDag ? "1-pass-cellDAG" : "VI-fallback", ringSize, maxSpan,
           useMacroValRing ? "ON" : "OFF", lcGt0Nodes.size(),
           useMacroValRing ? (static_cast<double>(macroRingBytes) / (1024.0 * 1024.0)) : 0.0,
           streaming ? "streaming" : "in-memory");
    fflush(stdout);
  }

  detail::PersistentWorkerPool pool(threads);

  for (int L = nSlices - 1; L >= 0; --L) {
    const double marginZeroPts = full19MacroMarginPts(cfg.macroMarginTeq, L, nSlices);

    auto lookupFrozenRing = [&](uint32_t cid, int p, int targetL) noexcept -> double {
      if (targetL >= nSlices) {
        return 0.0;
      }
      assert(targetL > L && targetL - L <= maxSpan);
      const float *sl = slicePtr[static_cast<size_t>(targetL)];
      assert(sl != nullptr);
      return static_cast<double>(
          sl[static_cast<size_t>(cid) * STATES_PER_BOARD + static_cast<size_t>(p)]);
    };

    auto lookupAtOrAfterL = [&](uint32_t cid, int p, int targetL) noexcept -> double {
      if (targetL >= nSlices) {
        return 0.0;
      }
      if (targetL == L) {
        return vCur[static_cast<size_t>(cid) * STATES_PER_BOARD + static_cast<size_t>(p)];
      }
      return lookupFrozenRing(cid, p, targetL);
    };

    // Helper: evaluate one board `b` completely for slice `L` in the 1-pass reverse-cellCount DAG.
    auto evalBoardExactDag = [&](size_t b) noexcept {
      double bestPn[49];
      bool hasCorePn[49];
      for (int pn = 0; pn < 49; ++pn) {
        bestPn[pn] = 0.0;
        hasCorePn[pn] = false;
      }

      // 1. Ply-1 in-core moves + out-of-core terminal crossings.
      for (int curP = 0; curP < NUM_PIECES; ++curP) {
        const size_t bp = b * NUM_PIECES + static_cast<size_t>(curP);
        const uint32_t pBeg = coreGraph.ply1RowPtr[bp];
        const uint32_t pEnd = coreGraph.ply1RowPtr[bp + 1U];
        if (pBeg < pEnd) {
          for (int nextP = 0; nextP < NUM_PIECES; ++nextP) {
            hasCorePn[curP * NUM_PIECES + nextP] = true;
          }
          for (uint32_t ei = pBeg; ei < pEnd; ++ei) {
            const uint32_t e = coreGraph.ply1Edges[ei];
            const uint8_t lc1 = CoreTransitionGraph20::unpackPly1Lc(e);
            const uint32_t cid1 = CoreTransitionGraph20::unpackPly1Child(e);
            const double r1 = full19ClearScore(L, lc1);
            const int l1 = L + static_cast<int>(lc1);
            if (lc1 == 0U) {
              const double *cRow = vCur.data() + static_cast<size_t>(cid1) * STATES_PER_BOARD;
              for (int nextP = 0; nextP < NUM_PIECES; ++nextP) {
                const double q = PER_LINE_STEP_TIEBREAK * cRow[nextP];
                const size_t pn = static_cast<size_t>(curP * NUM_PIECES + nextP);
                if (q > bestPn[pn]) {
                  bestPn[pn] = q;
                }
              }
            } else if (l1 >= nSlices) {
              for (int nextP = 0; nextP < NUM_PIECES; ++nextP) {
                const size_t pn = static_cast<size_t>(curP * NUM_PIECES + nextP);
                if (r1 > bestPn[pn]) {
                  bestPn[pn] = r1;
                }
              }
            } else {
              const float *sl = slicePtr[static_cast<size_t>(l1)];
              assert(sl != nullptr);
              const float *cRow = sl + static_cast<size_t>(cid1) * STATES_PER_BOARD;
              for (int nextP = 0; nextP < NUM_PIECES; ++nextP) {
                const double q = r1 + PER_LINE_STEP_TIEBREAK * static_cast<double>(cRow[nextP]);
                const size_t pn = static_cast<size_t>(curP * NUM_PIECES + nextP);
                if (q > bestPn[pn]) {
                  bestPn[pn] = q;
                }
              }
            }
          }
        }
        // Out-of-core ply-1 terminal crossing (exact parity with chooseClosedMdpFhCoreAction20).
        const uint8_t mOut1 = coreGraph.maxOutLc1[bp];
        if (mOut1 > 0U && L + static_cast<int>(mOut1) >= nSlices) {
          const double r1 = full19ClearScore(L, mOut1);
          for (int nextP = 0; nextP < NUM_PIECES; ++nextP) {
            const size_t pn = static_cast<size_t>(curP * NUM_PIECES + nextP);
            if (r1 > bestPn[pn]) {
              bestPn[pn] = r1;
            }
          }
        }
      }

      // 2. Ply-2 OUT->TB2 moves + out-of-core ply-2 terminal crossings.
      uint64_t tCur = coreGraph.tb2BoardStart[b];
      const uint16_t *pnCounts = coreGraph.tb2PnCount.data() + b * 49U;
      const uint16_t *outPly2Masks = coreGraph.maxOutPly2ByLc1.data() + b * 49U;
      for (int curP = 0; curP < NUM_PIECES; ++curP) {
        for (int nextP = 0; nextP < NUM_PIECES; ++nextP) {
          const size_t pn = static_cast<size_t>(curP * NUM_PIECES + nextP);
          const uint16_t cnt = pnCounts[pn];
          double best = bestPn[pn];
          if (cnt > 0U) {
            hasCorePn[pn] = true;
            const uint64_t tEnd = tCur + static_cast<uint64_t>(cnt);
            for (uint64_t ei = tCur; ei < tEnd; ++ei) {
              const uint32_t e = coreGraph.tb2Edges[ei];
              const uint8_t lc1 = CoreTransitionGraph20::unpackTb2Lc1(e);
              const uint8_t lc2 = CoreTransitionGraph20::unpackTb2Lc2(e);
              const uint32_t cid2 = CoreTransitionGraph20::unpackTb2Child(e);
              const double r1 = full19ClearScore(L, lc1);
              const int l1 = L + static_cast<int>(lc1);
              double q = r1;
              if (l1 < nSlices) {
                const double r2 = full19ClearScore(l1, lc2);
                const int l2 = l1 + static_cast<int>(lc2);
                double expCont = 0.0;
                if (l2 < nSlices) {
                  if (l2 == L) {
                    const double *cRow = vCur.data() + static_cast<size_t>(cid2) * STATES_PER_BOARD;
                    for (int n2 = 0; n2 < NUM_PIECES; ++n2) {
                      expCont +=
                          transProb[static_cast<size_t>(nextP)][static_cast<size_t>(n2)] * cRow[n2];
                    }
                  } else {
                    const float *sl = slicePtr[static_cast<size_t>(l2)];
                    assert(sl != nullptr);
                    const float *cRow = sl + static_cast<size_t>(cid2) * STATES_PER_BOARD;
                    for (int n2 = 0; n2 < NUM_PIECES; ++n2) {
                      expCont += transProb[static_cast<size_t>(nextP)][static_cast<size_t>(n2)]
                                 * static_cast<double>(cRow[n2]);
                    }
                  }
                }
                q += PER_LINE_STEP_TIEBREAK * (r2 + PER_LINE_STEP_TIEBREAK * expCont);
              }
              if (q > best) {
                best = q;
              }
            }
            tCur = tEnd;
          }
          // Out-of-core ply-2 terminal crossing (only possible within last 8 lines).
          if (L + 8 >= nSlices) {
            const uint16_t mask = outPly2Masks[pn];
            if (mask != 0U) {
              for (uint8_t lc1 = 0U; lc1 <= 4U; ++lc1) {
                const int l1 = L + static_cast<int>(lc1);
                if (l1 >= nSlices) {
                  break;
                }
                const uint8_t lc2 = CoreTransitionGraph20::getOutPly2MaxLc2(mask, lc1);
                if (lc2 > 0U && l1 + static_cast<int>(lc2) >= nSlices) {
                  const double q =
                      full19ClearScore(L, lc1) + PER_LINE_STEP_TIEBREAK * full19ClearScore(l1, lc2);
                  if (q > best) {
                    best = q;
                  }
                }
              }
            }
          }
          bestPn[pn] = best;
        }
      }

      // 3. Macro edges (both lc1 + lc2 > 0 and lc1 == lc2 == 0).
      const uint32_t mBeg = macroGraph.rowPtr[b];
      const uint32_t mEnd = macroGraph.rowPtr[b + 1U];
      for (uint32_t ei = mBeg; ei < mEnd; ++ei) {
        const MacroEdge &me = macroGraph.edges[ei];
        if (cfg.allOutOnly && (!me.isAllOut() || hasCorePn[me.pn])) {
          continue;
        }
        const int nextP = me.nextPiece();
        const double r1 = full19ClearScore(L, me.lc1);
        const int l1 = L + static_cast<int>(me.lc1);
        double q = r1;
        if (l1 < nSlices) {
          const double r2 = full19ClearScore(l1, me.lc2);
          const int l2 = l1 + static_cast<int>(me.lc2);
          double macroCont = 0.0;
          if (l2 < nSlices) {
            double expM = 0.0;
            if (l2 > L && useMacroValRing) {
              const float *mSlice = macroSlicePtr[static_cast<size_t>(l2)];
              assert(mSlice != nullptr);
              const uint32_t compactId = lcGt0NodeMap[me.macroId];
              assert(compactId != UNUSED_NODE);
              const float *mRow = mSlice + static_cast<size_t>(compactId) * NUM_PIECES;
              for (int n2 = 0; n2 < NUM_PIECES; ++n2) {
                expM += transProb[static_cast<size_t>(nextP)][static_cast<size_t>(n2)]
                        * static_cast<double>(mRow[n2]);
              }
            } else {
              for (int n2 = 0; n2 < NUM_PIECES; ++n2) {
                double sumK = 0.0;
                for (const auto *layer : layers) {
                  sumK += evalMacroFhEndpoint(layer->at(me.macroId, n2), l2, nSlices, tbPow,
                                              lookupAtOrAfterL);
                }
                expM += transProb[static_cast<size_t>(nextP)][static_cast<size_t>(n2)]
                        * (sumK * invLayers);
              }
            }
            const double mPts =
                (l2 == L) ? marginZeroPts : full19MacroMarginPts(cfg.macroMarginTeq, l2, nSlices);
            macroCont = std::max(0.0, expM - mPts);
          }
          q += PER_LINE_STEP_TIEBREAK * (r2 + PER_LINE_STEP_TIEBREAK * macroCont);
        }
        if (q > bestPn[me.pn]) {
          bestPn[me.pn] = q;
        }
      }

      // Average over nextP ~ P(nextP | curP) directly into vCur[b].
      double *vDst = vCur.data() + b * STATES_PER_BOARD;
      for (int curP = 0; curP < NUM_PIECES; ++curP) {
        double vNew = 0.0;
        for (int nextP = 0; nextP < NUM_PIECES; ++nextP) {
          vNew += transProb[static_cast<size_t>(curP)][static_cast<size_t>(nextP)]
                  * bestPn[static_cast<size_t>(curP * NUM_PIECES + nextP)];
        }
        vDst[curP] = vNew;
      }
    };

    double lastDiff = 0.0;
    if (isStrictCellDag) {
      // Exact 1-pass reverse-cellCount DAG DP: every lc == 0 child lives in a strictly higher
      // bucket, so all boards within bucket `bk` are mutually independent!
      for (int bk = NUM_CELL_BUCKETS - 1; bk >= 0; --bk) {
        const auto &bList = bucketBoards[static_cast<size_t>(bk)];
        const size_t cnt = bList.size();
        if (cnt == 0U) {
          continue;
        }
        if (threads <= 1 || cnt < 256U) {
          for (size_t i = 0; i < cnt; ++i) {
            evalBoardExactDag(static_cast<size_t>(bList[i]));
          }
        } else {
          pool.run([&](int tid) {
            const size_t iBeg = (cnt * static_cast<size_t>(tid)) / static_cast<size_t>(threads);
            const size_t iEnd = (cnt * static_cast<size_t>(tid + 1)) / static_cast<size_t>(threads);
            for (size_t i = iBeg; i < iEnd; ++i) {
              evalBoardExactDag(static_cast<size_t>(bList[i]));
            }
          });
        }
      }
    } else {
      // Fallback exact Value Iteration (only triggered on synthetic graphs with non-monotonic
      // dLines == 0 macro edges).
      pool.run([&](int tid) {
        const size_t bBeg = (nBoards * static_cast<size_t>(tid)) / static_cast<size_t>(threads);
        const size_t bEnd = (nBoards * static_cast<size_t>(tid + 1)) / static_cast<size_t>(threads);
        for (size_t b = bBeg; b < bEnd; ++b) {
          double *bfRow = bestFixedQ.data() + b * 49U;
          bool hasCorePn[49];
          for (int pn = 0; pn < 49; ++pn) {
            bfRow[pn] = 0.0;
            hasCorePn[pn] = false;
          }

          for (int curP = 0; curP < NUM_PIECES; ++curP) {
            const size_t bp = b * NUM_PIECES + static_cast<size_t>(curP);
            const uint32_t pBeg = coreGraph.ply1RowPtr[bp];
            const uint32_t pEnd = coreGraph.ply1RowPtr[bp + 1U];
            if (pBeg < pEnd) {
              for (int nextP = 0; nextP < NUM_PIECES; ++nextP) {
                hasCorePn[curP * NUM_PIECES + nextP] = true;
              }
            }
            for (uint32_t ei = pBeg; ei < pEnd; ++ei) {
              const uint32_t e = coreGraph.ply1Edges[ei];
              const uint8_t lc1 = CoreTransitionGraph20::unpackPly1Lc(e);
              if (lc1 == 0U) {
                continue;
              }
              const uint32_t cid1 = CoreTransitionGraph20::unpackPly1Child(e);
              const double r1 = full19ClearScore(L, lc1);
              const int l1 = L + static_cast<int>(lc1);
              for (int nextP = 0; nextP < NUM_PIECES; ++nextP) {
                const double q = r1 + PER_LINE_STEP_TIEBREAK * lookupFrozenRing(cid1, nextP, l1);
                const size_t pn = static_cast<size_t>(curP * NUM_PIECES + nextP);
                if (q > bfRow[pn]) {
                  bfRow[pn] = q;
                }
              }
            }
            const uint8_t mOut1 = coreGraph.maxOutLc1[bp];
            if (mOut1 > 0U && L + static_cast<int>(mOut1) >= nSlices) {
              const double r1 = full19ClearScore(L, mOut1);
              for (int nextP = 0; nextP < NUM_PIECES; ++nextP) {
                const size_t pn = static_cast<size_t>(curP * NUM_PIECES + nextP);
                if (r1 > bfRow[pn]) {
                  bfRow[pn] = r1;
                }
              }
            }
          }

          uint64_t tCur = coreGraph.tb2BoardStart[b];
          const uint16_t *pnCounts = coreGraph.tb2PnCount.data() + b * 49U;
          const uint16_t *outPly2Masks = coreGraph.maxOutPly2ByLc1.data() + b * 49U;
          for (int curP = 0; curP < NUM_PIECES; ++curP) {
            for (int nextP = 0; nextP < NUM_PIECES; ++nextP) {
              const size_t pn = static_cast<size_t>(curP * NUM_PIECES + nextP);
              const uint16_t cnt = pnCounts[pn];
              double best = bfRow[pn];
              if (cnt > 0U) {
                hasCorePn[pn] = true;
                const uint64_t tEnd = tCur + static_cast<uint64_t>(cnt);
                for (uint64_t ei = tCur; ei < tEnd; ++ei) {
                  const uint32_t e = coreGraph.tb2Edges[ei];
                  const uint8_t lc1 = CoreTransitionGraph20::unpackTb2Lc1(e);
                  const uint8_t lc2 = CoreTransitionGraph20::unpackTb2Lc2(e);
                  if (lc1 == 0U && lc2 == 0U) {
                    continue;
                  }
                  const uint32_t cid2 = CoreTransitionGraph20::unpackTb2Child(e);
                  const double r1 = full19ClearScore(L, lc1);
                  const int l1 = L + static_cast<int>(lc1);
                  double q = r1;
                  if (l1 < nSlices) {
                    const double r2 = full19ClearScore(l1, lc2);
                    const int l2 = l1 + static_cast<int>(lc2);
                    double expCont = 0.0;
                    if (l2 < nSlices) {
                      for (int n2 = 0; n2 < NUM_PIECES; ++n2) {
                        expCont += transProb[static_cast<size_t>(nextP)][static_cast<size_t>(n2)]
                                   * lookupFrozenRing(cid2, n2, l2);
                      }
                    }
                    q += PER_LINE_STEP_TIEBREAK * (r2 + PER_LINE_STEP_TIEBREAK * expCont);
                  }
                  if (q > best) {
                    best = q;
                  }
                }
                tCur = tEnd;
              }
              if (L + 8 >= nSlices) {
                const uint16_t mask = outPly2Masks[pn];
                if (mask != 0U) {
                  for (uint8_t lc1 = 0U; lc1 <= 4U; ++lc1) {
                    const int l1 = L + static_cast<int>(lc1);
                    if (l1 >= nSlices) {
                      break;
                    }
                    const uint8_t lc2 = CoreTransitionGraph20::getOutPly2MaxLc2(mask, lc1);
                    if (lc2 > 0U && l1 + static_cast<int>(lc2) >= nSlices) {
                      const double q = full19ClearScore(L, lc1)
                                       + PER_LINE_STEP_TIEBREAK * full19ClearScore(l1, lc2);
                      if (q > best) {
                        best = q;
                      }
                    }
                  }
                }
              }
              bfRow[pn] = best;
            }
          }

          const uint32_t mBeg = macroGraph.rowPtr[b];
          const uint32_t mEnd = macroGraph.rowPtr[b + 1U];
          for (uint32_t ei = mBeg; ei < mEnd; ++ei) {
            const MacroEdge &me = macroGraph.edges[ei];
            if (cfg.allOutOnly && (!me.isAllOut() || hasCorePn[me.pn])) {
              continue;
            }
            if (me.lc1 == 0U && me.lc2 == 0U) {
              continue;
            }
            const int nextP = me.nextPiece();
            const double r1 = full19ClearScore(L, me.lc1);
            const int l1 = L + static_cast<int>(me.lc1);
            double q = r1;
            if (l1 < nSlices) {
              const double r2 = full19ClearScore(l1, me.lc2);
              const int l2 = l1 + static_cast<int>(me.lc2);
              double macroCont = 0.0;
              if (l2 < nSlices) {
                double expM = 0.0;
                if (useMacroValRing) {
                  const float *mSlice = macroSlicePtr[static_cast<size_t>(l2)];
                  const uint32_t compactId = lcGt0NodeMap[me.macroId];
                  const float *mRow = mSlice + static_cast<size_t>(compactId) * NUM_PIECES;
                  for (int n2 = 0; n2 < NUM_PIECES; ++n2) {
                    expM += transProb[static_cast<size_t>(nextP)][static_cast<size_t>(n2)]
                            * static_cast<double>(mRow[n2]);
                  }
                } else {
                  for (int n2 = 0; n2 < NUM_PIECES; ++n2) {
                    double sumK = 0.0;
                    for (const auto *layer : layers) {
                      sumK += evalMacroFhEndpoint(layer->at(me.macroId, n2), l2, nSlices, tbPow,
                                                  lookupFrozenRing);
                    }
                    expM += transProb[static_cast<size_t>(nextP)][static_cast<size_t>(n2)]
                            * (sumK * invLayers);
                  }
                }
                const double mPts = full19MacroMarginPts(cfg.macroMarginTeq, l2, nSlices);
                macroCont = std::max(0.0, expM - mPts);
              }
              q += PER_LINE_STEP_TIEBREAK * (r2 + PER_LINE_STEP_TIEBREAK * macroCont);
            }
            if (q > bfRow[me.pn]) {
              bfRow[me.pn] = q;
            }
          }
        }
      });

      const size_t nZeroNodes = activeZeroLcNodes.size();
      pool.run([&](int tid) {
        const size_t Beg = (nZeroNodes * static_cast<size_t>(tid)) / static_cast<size_t>(threads);
        const size_t End =
            (nZeroNodes * static_cast<size_t>(tid + 1)) / static_cast<size_t>(threads);
        for (size_t idx = Beg; idx < End; ++idx) {
          const uint32_t mId = activeZeroLcNodes[idx];
          const size_t base = static_cast<size_t>(mId) * NUM_PIECES;
          for (int n2 = 0; n2 < NUM_PIECES; ++n2) {
            double sumK = 0.0;
            for (const auto *layer : layers) {
              sumK += evalMacroFhEndpoint(layer->at(mId, n2), L, nSlices, tbPow,
                                          [&](uint32_t cid, int p, int targetL) noexcept -> double {
                                            if (targetL == L) {
                                              return 0.0;
                                            }
                                            return lookupFrozenRing(cid, p, targetL);
                                          });
            }
            macroFrozenZero[base + static_cast<size_t>(n2)] = static_cast<float>(sumK * invLayers);
          }
        }
      });

      if (L == nSlices - 1) {
        std::fill(vCur.begin(), vCur.end(), 0.0);
      }
      lastDiff = std::numeric_limits<double>::infinity();
      for (int iter = 0; iter < cfg.maxIntraIters; ++iter) {
        pool.run([&](int tid) {
          const size_t Beg = (nZeroNodes * static_cast<size_t>(tid)) / static_cast<size_t>(threads);
          const size_t End =
              (nZeroNodes * static_cast<size_t>(tid + 1)) / static_cast<size_t>(threads);
          for (size_t idx = Beg; idx < End; ++idx) {
            const uint32_t mId = activeZeroLcNodes[idx];
            const size_t base = static_cast<size_t>(mId) * NUM_PIECES;
            for (int n2 = 0; n2 < NUM_PIECES; ++n2) {
              double zeroCont = 0.0;
              for (const auto *layer : layers) {
                const MacroEndpoint12 &ep = layer->at(mId, n2);
                if (ep.dLines() == 0U && ep.isReentered()) {
                  const int dP = static_cast<int>(ep.dPieces());
                  const double tb = (dP < 128) ? tbPow[static_cast<size_t>(dP)] : tbPow.back();
                  zeroCont += tb
                              * vCur[static_cast<size_t>(ep.reentryBoardId) * STATES_PER_BOARD
                                     + static_cast<size_t>(ep.reentryCurPiece())];
                }
              }
              macroCurZero[base + static_cast<size_t>(n2)] =
                  macroFrozenZero[base + static_cast<size_t>(n2)]
                  + static_cast<float>(zeroCont * invLayers);
            }
          }
        });

        pool.run([&](int tid) {
          const size_t bBeg = (nBoards * static_cast<size_t>(tid)) / static_cast<size_t>(threads);
          const size_t bEnd =
              (nBoards * static_cast<size_t>(tid + 1)) / static_cast<size_t>(threads);
          double localMaxDiff = 0.0;
          for (size_t b = bBeg; b < bEnd; ++b) {
            double bestPn[49];
            bool hasCorePn[49];
            std::memcpy(bestPn, bestFixedQ.data() + b * 49U, sizeof(bestPn));
            for (int pn = 0; pn < 49; ++pn) {
              hasCorePn[pn] = false;
            }
            for (int curP = 0; curP < NUM_PIECES; ++curP) {
              const uint32_t pBeg =
                  coreGraph.ply1RowPtr[b * NUM_PIECES + static_cast<size_t>(curP)];
              const uint32_t pEnd =
                  coreGraph.ply1RowPtr[b * NUM_PIECES + static_cast<size_t>(curP) + 1U];
              if (pBeg < pEnd) {
                for (int nextP = 0; nextP < NUM_PIECES; ++nextP) {
                  hasCorePn[curP * NUM_PIECES + nextP] = true;
                }
              }
              for (uint32_t ei = pBeg; ei < pEnd; ++ei) {
                const uint32_t e = coreGraph.ply1Edges[ei];
                if (CoreTransitionGraph20::unpackPly1Lc(e) != 0U) {
                  continue;
                }
                const uint32_t cid1 = CoreTransitionGraph20::unpackPly1Child(e);
                const double *cRow = vCur.data() + static_cast<size_t>(cid1) * STATES_PER_BOARD;
                for (int nextP = 0; nextP < NUM_PIECES; ++nextP) {
                  const double q = PER_LINE_STEP_TIEBREAK * cRow[nextP];
                  const size_t pn = static_cast<size_t>(curP * NUM_PIECES + nextP);
                  if (q > bestPn[pn]) {
                    bestPn[pn] = q;
                  }
                }
              }
            }
            uint64_t tCur = coreGraph.tb2BoardStart[b];
            const uint16_t *pnCounts = coreGraph.tb2PnCount.data() + b * 49U;
            for (int curP = 0; curP < NUM_PIECES; ++curP) {
              for (int nextP = 0; nextP < NUM_PIECES; ++nextP) {
                const size_t pn = static_cast<size_t>(curP * NUM_PIECES + nextP);
                const uint16_t cnt = pnCounts[pn];
                if (cnt == 0U) {
                  continue;
                }
                hasCorePn[pn] = true;
                const uint64_t tEnd = tCur + static_cast<uint64_t>(cnt);
                double best = bestPn[pn];
                for (uint64_t ei = tCur; ei < tEnd; ++ei) {
                  const uint32_t e = coreGraph.tb2Edges[ei];
                  if (CoreTransitionGraph20::unpackTb2Lc1(e) != 0U
                      || CoreTransitionGraph20::unpackTb2Lc2(e) != 0U) {
                    continue;
                  }
                  const uint32_t cid2 = CoreTransitionGraph20::unpackTb2Child(e);
                  const double *cRow = vCur.data() + static_cast<size_t>(cid2) * STATES_PER_BOARD;
                  double expCont = 0.0;
                  for (int n2 = 0; n2 < NUM_PIECES; ++n2) {
                    expCont +=
                        transProb[static_cast<size_t>(nextP)][static_cast<size_t>(n2)] * cRow[n2];
                  }
                  const double q = tbPow[2] * expCont;
                  if (q > best) {
                    best = q;
                  }
                }
                bestPn[pn] = best;
                tCur = tEnd;
              }
            }
            const uint32_t mBeg = macroGraph.rowPtr[b];
            const uint32_t mEnd = macroGraph.rowPtr[b + 1U];
            for (uint32_t ei = mBeg; ei < mEnd; ++ei) {
              const MacroEdge &me = macroGraph.edges[ei];
              if (cfg.allOutOnly && (!me.isAllOut() || hasCorePn[me.pn])) {
                continue;
              }
              if (me.lc1 != 0U || me.lc2 != 0U) {
                continue;
              }
              const int nextP = me.nextPiece();
              const float *mRow =
                  macroCurZero.data() + static_cast<size_t>(me.macroId) * NUM_PIECES;
              double expM = 0.0;
              for (int n2 = 0; n2 < NUM_PIECES; ++n2) {
                expM += transProb[static_cast<size_t>(nextP)][static_cast<size_t>(n2)]
                        * static_cast<double>(mRow[n2]);
              }
              const double q = tbPow[2] * std::max(0.0, expM - marginZeroPts);
              if (q > bestPn[me.pn]) {
                bestPn[me.pn] = q;
              }
            }
            for (int curP = 0; curP < NUM_PIECES; ++curP) {
              double vNew = 0.0;
              for (int nextP = 0; nextP < NUM_PIECES; ++nextP) {
                vNew += transProb[static_cast<size_t>(curP)][static_cast<size_t>(nextP)]
                        * bestPn[static_cast<size_t>(curP * NUM_PIECES + nextP)];
              }
              const size_t sIdx = b * STATES_PER_BOARD + static_cast<size_t>(curP);
              const double diff = std::abs(vNew - vCur[sIdx]);
              if (diff > localMaxDiff) {
                localMaxDiff = diff;
              }
              vNext[sIdx] = vNew;
            }
          }
          threadScratch[static_cast<size_t>(tid)].v = localMaxDiff;
        });

        lastDiff = 0.0;
        for (int t = 0; t < threads; ++t) {
          if (threadScratch[static_cast<size_t>(t)].v > lastDiff) {
            lastDiff = threadScratch[static_cast<size_t>(t)].v;
          }
        }
        vCur.swap(vNext);
        if (lastDiff <= cfg.sliceTolPts) {
          break;
        }
      }
    }

    // Parallel ring-buffer copy + maxV reduction + uint16 quantization.
    const int ringSlot = L % ringSize;
    if (L + ringSize < nSlices) {
      slicePtr[static_cast<size_t>(L + ringSize)] = nullptr;
    }
    float *ringDst = ringSlices[static_cast<size_t>(ringSlot)].data();
    pool.run([&](int tid) {
      const size_t iBeg = (nStates * static_cast<size_t>(tid)) / static_cast<size_t>(threads);
      const size_t iEnd = (nStates * static_cast<size_t>(tid + 1)) / static_cast<size_t>(threads);
      double localMax = 0.0;
      for (size_t i = iBeg; i < iEnd; ++i) {
        const double v = std::isfinite(vCur[i]) ? std::max(0.0, vCur[i]) : 0.0;
        ringDst[i] = static_cast<float>(v);
        if (v > localMax) {
          localMax = v;
        }
      }
      threadScratch[static_cast<size_t>(tid)].v = localMax;
    });
    double maxV = 0.0;
    for (int t = 0; t < threads; ++t) {
      if (threadScratch[static_cast<size_t>(t)].v > maxV) {
        maxV = threadScratch[static_cast<size_t>(t)].v;
      }
    }
    slicePtr[static_cast<size_t>(L)] = ringDst;

    // Precompute macroValRing[L] once per slice for all lc1 + lc2 > 0 macro nodes (consumed by
    // upcoming slices L' in [L - maxLc12 .. L - 1]).
    if (useMacroValRing && L > 0) {
      const int mSlot = L % macroRingSize;
      if (L + macroRingSize < nSlices) {
        macroSlicePtr[static_cast<size_t>(L + macroRingSize)] = nullptr;
      }
      float *mDst = macroValRing[static_cast<size_t>(mSlot)].data();
      const size_t nGt0 = lcGt0Nodes.size();
      auto lookupRingAtOrAfterL = [&](uint32_t cid, int p, int targetL) noexcept -> double {
        if (targetL >= nSlices) {
          return 0.0;
        }
        assert(targetL >= L && targetL - L <= maxSpan);
        const float *sl = slicePtr[static_cast<size_t>(targetL)];
        assert(sl != nullptr);
        return static_cast<double>(
            sl[static_cast<size_t>(cid) * STATES_PER_BOARD + static_cast<size_t>(p)]);
      };
      pool.run([&](int tid) {
        const size_t Beg = (nGt0 * static_cast<size_t>(tid)) / static_cast<size_t>(threads);
        const size_t End = (nGt0 * static_cast<size_t>(tid + 1)) / static_cast<size_t>(threads);
        for (size_t idx = Beg; idx < End; ++idx) {
          const uint32_t mId = lcGt0Nodes[idx];
          float *dstRow = mDst + idx * NUM_PIECES;
          for (int n2 = 0; n2 < NUM_PIECES; ++n2) {
            double sumK = 0.0;
            for (const auto *layer : layers) {
              sumK +=
                  evalMacroFhEndpoint(layer->at(mId, n2), L, nSlices, tbPow, lookupRingAtOrAfterL);
            }
            dstRow[n2] = static_cast<float>(sumK * invLayers);
          }
        }
      });
      macroSlicePtr[static_cast<size_t>(L)] = mDst;
    }

    const float scale = (maxV > 0.0) ? static_cast<float>(maxV / MACRO_FH_QUANT_MAX) : 0.0f;
    const double invScale = (scale > 0.0f) ? (1.0 / static_cast<double>(scale)) : 0.0;
    uint16_t *qDst = streaming ? streamSliceBuf.data()
                               : (res.quantizedPayloads.data() + static_cast<size_t>(L) * nStates);
    pool.run([&](int tid) {
      const size_t iBeg = (nStates * static_cast<size_t>(tid)) / static_cast<size_t>(threads);
      const size_t iEnd = (nStates * static_cast<size_t>(tid + 1)) / static_cast<size_t>(threads);
      if (scale > 0.0f) {
        for (size_t i = iBeg; i < iEnd; ++i) {
          const double q =
              std::clamp(static_cast<double>(ringDst[i]) * invScale + 0.5, 0.0, MACRO_FH_QUANT_MAX);
          qDst[i] = static_cast<uint16_t>(q);
        }
      } else {
        std::memset(qDst + iBeg, 0, (iEnd - iBeg) * sizeof(uint16_t));
      }
    });

    if (streaming) {
      const uint64_t sliceBytes = static_cast<uint64_t>(nStates) * sizeof(uint16_t);
      const uint64_t off = res.header.payloadOffset + static_cast<uint64_t>(L) * sliceBytes;
      streamOut.seekp(static_cast<std::streamoff>(off));
      if (!streamOut.good() || !writeAllBinary(streamOut, qDst, static_cast<size_t>(sliceBytes))) {
        return abortStream(
            "Write error streaming slice " + std::to_string(L) + " to " + streamTmpPath);
      }
    }

    double emptyVal = 0.0;
    if (emptyBoardIdx < nBoards) {
      for (int p = 0; p < NUM_PIECES; ++p) {
        emptyVal += piOpening[static_cast<size_t>(p)]
                    * vCur[emptyBoardIdx * STATES_PER_BOARD + static_cast<size_t>(p)];
      }
    }

    MacroFhSliceMeta meta{};
    meta.lineCount = static_cast<uint32_t>(L);
    meta.reserved0 = 0U;
    meta.scale = scale;
    meta.maxValue = static_cast<float>(maxV);
    meta.emptyBoardValue = emptyVal;
    meta.residual = lastDiff;
    res.slicesMeta[static_cast<size_t>(L)] = meta;

    if (cfg.verbose && (L == nSlices - 1 || L == 0 || (L % 10 == 0) || L == 225 || L == 228)) {
      const double elapsed =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      const double theoMax = full19TheoreticalMaxScore(L, nSlices);
      printf("  [FH L=%3d] E[V(0)]=%10.1f | maxV=%10.1f (theo=%.0f) | res=%.3e | %.1fs\n", L,
             emptyVal, maxV, theoMax, lastDiff, elapsed);
      fflush(stdout);
    }
  }

  if (streaming) {
    streamOut.seekp(0);
    if (!streamOut.good()
        || !writeAllBinary(streamOut, &res.header, sizeof(MacroFhHeader))
        || !writeAllBinary(streamOut, res.slicesMeta.data(),
                           res.slicesMeta.size() * sizeof(MacroFhSliceMeta))) {
      return abortStream("Failed finalizing header/meta in streaming SRMFH001: " + streamTmpPath);
    }
    streamOut.flush();
    if (!streamOut.good()) {
      return abortStream("Flush error finalizing streaming SRMFH001: " + streamTmpPath);
    }
    streamOut.close();
    if (!streamOut) {
      return abortStream("Close error finalizing streaming SRMFH001: " + streamTmpPath);
    }
    std::error_code ec;
    std::filesystem::rename(streamTmpPath, streamOutPath, ec);
    if (ec) {
      return abortStream(
          "Atomic rename failed for SRMFH001: " + streamOutPath + " (" + ec.message() + ")");
    }
  }

  res.solveSec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  res.ok = true;
  return res;
}

inline bool writeMacroFhTablebase(const std::string &outPath, const MacroFhSolveResult &res,
                                  const std::vector<BoardKey> &coreKeys,
                                  std::string *errOut = nullptr) {
  const uint64_t expectedPayloads =
      static_cast<uint64_t>(res.header.numSlices) * res.header.numBoards * STATES_PER_BOARD;
  if (!res.ok
      || coreKeys.size() != static_cast<size_t>(res.header.numBoards)
      || res.slicesMeta.size() != static_cast<size_t>(res.header.numSlices)
      || res.quantizedPayloads.size() != static_cast<size_t>(expectedPayloads)) {
    if (errOut != nullptr) {
      *errOut = "Invalid MacroFhSolveResult sizes for writeMacroFhTablebase";
    }
    return false;
  }
  return detail::writeFileAtomically(
      outPath,
      [&](std::ofstream &out, const std::string &tmpPath, std::string *err) {
        const bool ok = writeAllBinary(out, &res.header, sizeof(MacroFhHeader))
                        && writeAllBinary(out, res.slicesMeta.data(),
                                          res.slicesMeta.size() * sizeof(MacroFhSliceMeta))
                        && writeAllBinary(out, coreKeys.data(), coreKeys.size() * sizeof(BoardKey))
                        && writeAllBinary(out, res.quantizedPayloads.data(),
                                          res.quantizedPayloads.size() * sizeof(uint16_t));
        if (!ok && err != nullptr) {
          *err = "Write error while saving SRMFH001: " + tmpPath;
        }
        return ok;
      },
      "SRMFH001", errOut);
}

// ============================================================================
// Shared Closed-MDP FH Core Action Selector (Graph-Exact MC & Live Verify)
// ============================================================================

struct ClosedMdpFhCoreChoice {
  enum class Kind : uint8_t {
    None = 0,
    Ply1 = 1,
    Tb2 = 2,
    Macro = 3,
  };
  Kind kind = Kind::None;
  // Valid for Kind::Ply1 and Kind::Tb2 (INVALID_BOARD_ID on out-of-core terminal crossing).
  uint32_t coreChildId = INVALID_BOARD_ID;
  // Valid for Kind::Macro.
  uint32_t macroId = INVALID_BOARD_ID;
  uint8_t lc1 = 0;
  uint8_t lc2 = 0;
  double bestQ = -std::numeric_limits<double>::infinity();
};

// Shared exact core action selector at line count `lines` (< terminalLines).
inline ClosedMdpFhCoreChoice chooseClosedMdpFhCoreAction20(
    uint32_t coreBoardId, const Board20 &b, int curP, int nextP, int lines, int gravity,
    InputSpeed inputSpeed, const IndexedMacroFhTablebase &fhTb, const MacroGraph &macroGraph,
    const std::vector<const MacroRolloutLayer *> &layers,
    const detail::TransitionProbMatrix &transProb, const std::array<double, 128> &tbPow,
    bool allOutOnly, double macroMarginTeq, PlacementList &pl1, PlacementList &pl2) {
  ClosedMdpFhCoreChoice out{};
  const int terminalLines = fhTb.terminalLines();
  if (lines < 0 || lines >= terminalLines) {
    return out;
  }
  const FlatBoardIndex &coreIndex = fhTb.index();
  const TuckSetupInfo t1 = computeTuckSetupInfo(b);
  findPlacements(b, t1, curP, gravity, pl1, inputSpeed);
  if (pl1.count == 0) {
    return out;
  }

  uint16_t rows1[BOARD_ROWS];
  uint16_t scratchRows2[BOARD_ROWS];
  double childRow[NUM_PIECES];
  bool anyCoreHit = false;

  for (int i = 0; i < pl1.count; ++i) {
    const CompactPlacement &m1 = pl1.data[i];
    const uint8_t lc1 = applyPlacement20(b, curP, m1.rot, m1.x, m1.y, rows1);
    const int startRow =
        (lc1 == 0)
            ? std::max(0, std::min(static_cast<int>(b.topNonEmptyRow), static_cast<int>(m1.y)))
            : 0;
    BoardKey k1{};
    uint32_t cid1 = INVALID_BOARD_ID;
    if (encodeBoardKey(rows1, k1, startRow)) {
      cid1 = coreIndex.findFiltered(k1);
    }

    const double r1 = full19ClearScore(lines, lc1);
    const int l1 = lines + static_cast<int>(lc1);
    if (cid1 != INVALID_BOARD_ID) {
      anyCoreHit = true;
      const double cont =
          (l1 < terminalLines) ? (PER_LINE_STEP_TIEBREAK * fhTb.lookupPiece(cid1, nextP, l1)) : 0.0;
      const double q = r1 + cont;
      if (out.kind == ClosedMdpFhCoreChoice::Kind::None || q > out.bestQ) {
        out.kind = ClosedMdpFhCoreChoice::Kind::Ply1;
        out.coreChildId = cid1;
        out.macroId = INVALID_BOARD_ID;
        out.lc1 = lc1;
        out.lc2 = 0;
        out.bestQ = q;
      }
      continue;
    }

    // Out-of-core ply-1 terminal crossing.
    if (l1 >= terminalLines) {
      if (out.kind == ClosedMdpFhCoreChoice::Kind::None || r1 > out.bestQ) {
        out.kind = ClosedMdpFhCoreChoice::Kind::Ply1;
        out.coreChildId = INVALID_BOARD_ID;
        out.macroId = INVALID_BOARD_ID;
        out.lc1 = lc1;
        out.lc2 = 0;
        out.bestQ = r1;
      }
      continue;
    }

    // Out-of-core ply-1 -> check ply-2 OUT->TB2 and out-of-core ply-2 terminal crossings.
    const Board20 b1 = Board20::fromRows(rows1);
    const bool nearTerminal = (l1 + 4 >= terminalLines);
    const bool canFits = detail::canPly2ReachFitsKey(b1);
    if (!canFits && !nearTerminal) {
      continue;
    }
    const TuckSetupInfo t2 = computeTuckSetupInfo(b1);
    findPlacements(b1, t2, nextP, gravity, pl2, inputSpeed);
    if (canFits) {
      detail::BoardSurfHoles20 b1Surf{};
      b1Surf.initFromBoard(b1);
      detail::forEachBloomFilteredPlacement20(
          b1, b1Surf, nextP, pl2, coreIndex, scratchRows2,
          [&](uint8_t lc2, uint32_t cid2) noexcept {
            anyCoreHit = true;
            const double r2 = full19ClearScore(l1, lc2);
            const int l2 = l1 + static_cast<int>(lc2);
            double expCont = 0.0;
            if (l2 < terminalLines) {
              fhTb.lookupRow(cid2, l2, childRow);
              for (int n2 = 0; n2 < NUM_PIECES; ++n2) {
                expCont +=
                    transProb[static_cast<size_t>(nextP)][static_cast<size_t>(n2)] * childRow[n2];
              }
            }
            const double q = r1 + PER_LINE_STEP_TIEBREAK * (r2 + PER_LINE_STEP_TIEBREAK * expCont);
            if (out.kind == ClosedMdpFhCoreChoice::Kind::None || q > out.bestQ) {
              out.kind = ClosedMdpFhCoreChoice::Kind::Tb2;
              out.coreChildId = cid2;
              out.macroId = INVALID_BOARD_ID;
              out.lc1 = lc1;
              out.lc2 = lc2;
              out.bestQ = q;
            }
          },
          [&](uint8_t lc2) noexcept {
            if (lc2 > 0U && l1 + static_cast<int>(lc2) >= terminalLines) {
              const double q = r1 + PER_LINE_STEP_TIEBREAK * full19ClearScore(l1, lc2);
              if (out.kind == ClosedMdpFhCoreChoice::Kind::None || q > out.bestQ) {
                out.kind = ClosedMdpFhCoreChoice::Kind::Tb2;
                out.coreChildId = INVALID_BOARD_ID;
                out.macroId = INVALID_BOARD_ID;
                out.lc1 = lc1;
                out.lc2 = lc2;
                out.bestQ = q;
              }
            }
          },
          []() noexcept {});
    } else {
      for (int j = 0; j < pl2.count; ++j) {
        const CompactPlacement &m2 = pl2.data[j];
        const uint8_t lc2 = applyPlacement20(b1, nextP, m2.rot, m2.x, m2.y, scratchRows2);
        if (lc2 > 0U && l1 + static_cast<int>(lc2) >= terminalLines) {
          const double q = r1 + PER_LINE_STEP_TIEBREAK * full19ClearScore(l1, lc2);
          if (out.kind == ClosedMdpFhCoreChoice::Kind::None || q > out.bestQ) {
            out.kind = ClosedMdpFhCoreChoice::Kind::Tb2;
            out.coreChildId = INVALID_BOARD_ID;
            out.macroId = INVALID_BOARD_ID;
            out.lc1 = lc1;
            out.lc2 = lc2;
            out.bestQ = q;
          }
        }
      }
    }
  }

  // Evaluate at most one macro edge for (coreBoardId, targetPn) using sorted CSR lookup.
  const uint8_t targetPn = static_cast<uint8_t>(curP * NUM_PIECES + nextP);
  const uint32_t ei = macroGraph.findEdgeIndex(coreBoardId, targetPn);
  if (ei != INVALID_BOARD_ID) {
    const MacroEdge &me = macroGraph.edges[ei];
    if (!allOutOnly || (me.isAllOut() && !anyCoreHit)) {
      const double invLayers = 1.0 / static_cast<double>(layers.size());
      auto lookupTb = [&](uint32_t cid, int p, int targetL) noexcept -> double {
        return fhTb.lookupPiece(cid, p, targetL);
      };
      const double r1 = full19ClearScore(lines, me.lc1);
      const int l1 = lines + static_cast<int>(me.lc1);
      double q = r1;
      if (l1 < terminalLines) {
        const double r2 = full19ClearScore(l1, me.lc2);
        const int l2 = l1 + static_cast<int>(me.lc2);
        double macroCont = 0.0;
        if (l2 < terminalLines) {
          double expM = 0.0;
          for (int n2 = 0; n2 < NUM_PIECES; ++n2) {
            double sumK = 0.0;
            for (const auto *layer : layers) {
              sumK += evalMacroFhEndpoint(layer->at(me.macroId, n2), l2, terminalLines, tbPow,
                                          lookupTb);
            }
            expM +=
                transProb[static_cast<size_t>(nextP)][static_cast<size_t>(n2)] * (sumK * invLayers);
          }
          const double mPts = full19MacroMarginPts(macroMarginTeq, l2, terminalLines);
          macroCont = std::max(0.0, expM - mPts);
        }
        q += PER_LINE_STEP_TIEBREAK * (r2 + PER_LINE_STEP_TIEBREAK * macroCont);
      }
      if (out.kind == ClosedMdpFhCoreChoice::Kind::None || q > out.bestQ) {
        out.kind = ClosedMdpFhCoreChoice::Kind::Macro;
        out.coreChildId = INVALID_BOARD_ID;
        out.macroId = me.macroId;
        out.lc1 = me.lc1;
        out.lc2 = me.lc2;
        out.bestQ = q;
      }
    }
  }
  return out;
}

// ============================================================================
// Hybrid 2-Ply & 3-Ply allOut FH Move Selector (Scaled Stationary NN Out-of-TB)
// ============================================================================

struct FhHybridScaleTable {
  static constexpr double KINK_DEFICIT_TEQ = 0.70;
  static constexpr double KINK_MIN_FH_FRAC = 0.25;

  int terminalLines = MACRO_FH_FULL19_TERMINAL_LINES;
  double statEmptyVal = 1.0;
  double kinkStatVal = 0.75;
  std::array<double, MACRO_FH_MAX_TERMINAL_LINES> emptyFhPts{};
  std::array<double, MACRO_FH_MAX_TERMINAL_LINES> localSlopePts{};
  std::array<double, MACRO_FH_MAX_TERMINAL_LINES> crisisSlopePts{};
  std::array<double, MACRO_FH_MAX_TERMINAL_LINES> capPts{};

  static FhHybridScaleTable build(const IndexedMacroFhTablebase &fhTb,
                                  const TinyDasNet &statNn) noexcept {
    FhHybridScaleTable t{};
    t.terminalLines = fhTb.terminalLines();
    t.statEmptyVal = 0.0;
    const Board20 emptyB = Board20::empty();
    float emptyVals[NUM_PIECES];
    statNn.evalAll(emptyB.rows(), emptyVals);
    for (int p = 0; p < NUM_PIECES; ++p) {
      const double vp =
          std::isfinite(emptyVals[p]) ? std::max(0.0, static_cast<double>(emptyVals[p])) : 0.0;
      t.statEmptyVal += openingPieceProb(fhTb.rngMode(), p) * vp;
    }
    if (!(t.statEmptyVal > 0.0)) {
      t.statEmptyVal = 1.0;
    }
    // Two-regime physical conversion from stationary Tetris units (V_stat) to remaining FH NES
    // points (V_FH(b, L)):
    //   1. Healthy/burn band (V_stat >= kinkStatVal): survival ~ 1, so differences from EMPTY are
    //      local Tetris points scaled by 1200 * (lvl(L) + 1) (never multiplied by the full 230L
    //      horizon ratio!).
    //   2. Crisis/survival band (0 <= V_stat < kinkStatVal): scales proportionally to 0.0 as
    //      topout risk dominates.
    const double kinkDelta = std::min(KINK_DEFICIT_TEQ, 0.25 * t.statEmptyVal);
    t.kinkStatVal = t.statEmptyVal - kinkDelta;
    for (int l = 0; l < t.terminalLines; ++l) {
      const double emp = fhTb.emptyBoardValue(l);
      const double ptsTeq = 1200.0 * static_cast<double>(full19LevelAtLines(l) + 1);
      const double kinkFh = std::max(KINK_MIN_FH_FRAC * emp, emp - kinkDelta * ptsTeq);
      t.emptyFhPts[static_cast<size_t>(l)] = emp;
      t.localSlopePts[static_cast<size_t>(l)] =
          (kinkDelta > 0.0) ? ((emp - kinkFh) / kinkDelta) : 0.0;
      t.crisisSlopePts[static_cast<size_t>(l)] =
          (t.kinkStatVal > 0.0) ? (kinkFh / t.kinkStatVal) : 0.0;
      t.capPts[static_cast<size_t>(l)] = full19TheoreticalMaxScore(l, t.terminalLines);
    }
    return t;
  }

  double scaleOutCont(double rawStatNnVal, int lines, double margin,
                      bool applyMargin) const noexcept {
    if (lines < 0 || lines >= terminalLines || !std::isfinite(rawStatNnVal)) {
      return 0.0;
    }
    const double clampedRaw = std::max(0.0, rawStatNnVal);
    const double u = applyMargin ? std::max(0.0, clampedRaw - margin) : clampedRaw;
    const size_t idx = static_cast<size_t>(lines);
    const double pts = (u >= kinkStatVal)
                           ? (emptyFhPts[idx] + (u - statEmptyVal) * localSlopePts[idx])
                           : (u * crisisSlopePts[idx]);
    return std::clamp(pts, 0.0, capPts[idx]);
  }
};

struct HybridFhMoveChoice20 {
  bool found = false;
  CompactPlacement placement{};
  uint8_t linesCleared = 0;
  uint16_t afterRows[BOARD_ROWS] = {};
  bool chosenInTb = false;
  bool anyPly1InTb = false;
  bool usedAllOutFallback = false;
  bool usedPly3 = false;
  double score = 0.0;
};

namespace detail {

inline uint32_t lookupCoreBoardId(const FlatBoardIndex &idx, const uint16_t rows[BOARD_ROWS],
                                  int startRow, bool &fitsOut, BoardKey &keyOut) noexcept {
  fitsOut = encodeBoardKey(rows, keyOut, startRow);
  return fitsOut ? idx.findFiltered(keyOut) : INVALID_BOARD_ID;
}

inline double evalFhStatNnExpected20(const TinyDasNet &nn, const uint16_t rows[BOARD_ROWS],
                                     bool fits, const BoardKey &key, int prevPiece, int gravity,
                                     RngMode rngMode, MacroNnCache *nnCache,
                                     float featBuf[NN_MAX_INPUT_DIM]) noexcept {
  if (nnCache != nullptr) {
    return evalNnExpectedCondFlexible(nn, rows, fits, key, prevPiece, gravity, rngMode, featBuf,
                                      *nnCache);
  }
  return nn.evalNextPieceExpected(rows, rngMode, prevPiece);
}

inline double evalFhBoardContinuation20(const uint16_t rows[BOARD_ROWS], int startRow,
                                        int prevPiece, int lNext, int gravity,
                                        const IndexedMacroFhTablebase &fhTb, const TinyDasNet &nn,
                                        const FhHybridScaleTable &scales, RngMode rngMode,
                                        bool skipTbLookup, MacroNnCache *nnCache,
                                        float featBuf[NN_MAX_INPUT_DIM]) noexcept {
  if (lNext < 0 || lNext >= fhTb.terminalLines()) {
    return 0.0;
  }
  bool fits = false;
  BoardKey k{};
  uint32_t cid = INVALID_BOARD_ID;
  if (!skipTbLookup) {
    cid = lookupCoreBoardId(fhTb.index(), rows, startRow, fits, k);
  } else if (nnCache != nullptr) {
    fits = encodeBoardKey(rows, k, startRow);
  }
  if (cid != INVALID_BOARD_ID) {
    double tbRow[NUM_PIECES];
    fhTb.lookupRow(cid, lNext, tbRow);
    double cont = 0.0;
    for (int n2 = 0; n2 < NUM_PIECES; ++n2) {
      cont += pieceTransitionProb(rngMode, prevPiece, n2) * tbRow[n2];
    }
    return cont;
  }
  const double expStat =
      evalFhStatNnExpected20(nn, rows, fits, k, prevPiece, gravity, rngMode, nnCache, featBuf);
  return scales.scaleOutCont(expStat, lNext, 0.0, /*applyMargin=*/false);
}

inline double bestReplyFhNn2PlyPrepared20(const Board20 &b, const TuckSetupInfo &tuck,
                                          int nextPiece, int lines, int gravity,
                                          const IndexedMacroFhTablebase &fhTb, const TinyDasNet &nn,
                                          const FhHybridScaleTable &scales, RngMode rngMode,
                                          PlacementList &pl, InputSpeed inputSpeed,
                                          MacroNnCache *nnCache,
                                          float featBuf[NN_MAX_INPUT_DIM]) noexcept {
  if (lines < 0 || lines >= fhTb.terminalLines()) {
    return 0.0;
  }
  findPlacements(b, tuck, nextPiece, gravity, pl, inputSpeed);
  if (pl.count == 0) {
    return 0.0;
  }
  double best = -std::numeric_limits<double>::infinity();
  uint16_t nextRows[BOARD_ROWS];
  for (int i = 0; i < pl.count; ++i) {
    const CompactPlacement &p = pl.data[i];
    const uint8_t lc = applyPlacement20(b, nextPiece, p.rot, p.x, p.y, nextRows);
    const double r = full19ClearScore(lines, lc);
    const int lNext = lines + static_cast<int>(lc);
    const int startRow =
        (lc == 0) ? std::max(0, std::min(static_cast<int>(b.topNonEmptyRow), static_cast<int>(p.y)))
                  : 0;
    const double cont =
        evalFhBoardContinuation20(nextRows, startRow, nextPiece, lNext, gravity, fhTb, nn, scales,
                                  rngMode, /*skipTbLookup=*/false, nnCache, featBuf);
    const double sc = r + PER_LINE_STEP_TIEBREAK * cont;
    if (sc > best) {
      best = sc;
    }
  }
  return best;
}

inline double bestReplyFhNn3PlyTopK20(const uint16_t afterRows[BOARD_ROWS], int nextPiece,
                                      int lines, int gravity, const IndexedMacroFhTablebase &fhTb,
                                      const TinyDasNet &nn, const FhHybridScaleTable &scales,
                                      RngMode rngMode, int topK, InputSpeed inputSpeed,
                                      bool skipPly2TbLookup, MacroNnCache *nnCache,
                                      float featBuf[NN_MAX_INPUT_DIM]) noexcept {
  if (lines < 0 || lines >= fhTb.terminalLines()) {
    return 0.0;
  }
  const Board20 b2 = Board20::fromRows(afterRows);
  const TuckSetupInfo t2 = computeTuckSetupInfo(b2);
  PlacementList pl2;
  findPlacements(b2, t2, nextPiece, gravity, pl2, inputSpeed);
  if (pl2.count == 0) {
    return 0.0;
  }
  if (topK <= 0) {
    return bestReplyFhNn2PlyPrepared20(b2, t2, nextPiece, lines, gravity, fhTb, nn, scales, rngMode,
                                       pl2, inputSpeed, nnCache, featBuf);
  }

  struct Ply2Cand {
    double sc;
    int idx;
    uint8_t lc;
    uint16_t rows[BOARD_ROWS];
  };
  Ply2Cand cands[MAX_PLACEMENTS];
  for (int i = 0; i < pl2.count; ++i) {
    const CompactPlacement &p = pl2.data[i];
    cands[i].idx = i;
    cands[i].lc = applyPlacement20(b2, nextPiece, p.rot, p.x, p.y, cands[i].rows);
    const double r2 = full19ClearScore(lines, cands[i].lc);
    const int l2 = lines + static_cast<int>(cands[i].lc);
    const int startRow =
        (cands[i].lc == 0)
            ? std::max(0, std::min(static_cast<int>(b2.topNonEmptyRow), static_cast<int>(p.y)))
            : 0;
    const double cont =
        evalFhBoardContinuation20(cands[i].rows, startRow, nextPiece, l2, gravity, fhTb, nn, scales,
                                  rngMode, skipPly2TbLookup, nnCache, featBuf);
    cands[i].sc = r2 + PER_LINE_STEP_TIEBREAK * cont;
  }

  const int keep = std::min(pl2.count, topK);
  if (keep < pl2.count) {
    std::partial_sort(cands, cands + keep, cands + pl2.count,
                      [](const Ply2Cand &a, const Ply2Cand &b) {
                        return (a.sc != b.sc) ? (a.sc > b.sc) : (a.idx < b.idx);
                      });
  }

  PlacementList pl3;
  double best2 = -std::numeric_limits<double>::infinity();
  for (int k = 0; k < keep; ++k) {
    const double r2 = full19ClearScore(lines, cands[k].lc);
    const int l2 = lines + static_cast<int>(cands[k].lc);
    double expPly3 = 0.0;
    if (l2 < fhTb.terminalLines()) {
      // Hoist Board20 + TuckSetupInfo construction once across all 7 ply-3 pieces.
      const Board20 b3 = Board20::fromRows(cands[k].rows);
      const TuckSetupInfo t3 = computeTuckSetupInfo(b3);
      for (int p3 = 0; p3 < NUM_PIECES; ++p3) {
        const double b3Val = bestReplyFhNn2PlyPrepared20(
            b3, t3, p3, l2, gravity, fhTb, nn, scales, rngMode, pl3, inputSpeed, nnCache, featBuf);
        expPly3 += pieceTransitionProb(rngMode, nextPiece, p3) * b3Val;
      }
    }
    const double sc2 = r2 + PER_LINE_STEP_TIEBREAK * expPly3;
    if (sc2 > best2) {
      best2 = sc2;
    }
  }
  return best2;
}

} // namespace detail

// Exact FH analog of chooseHybridMove20 (2-ply and selective 3-ply allOut), using exact full19
// NES scoring + SRMFH001 lookups + horizon-scaled stationary NN out-of-TB continuations.
// `safetyMargin`: finite >= 0 applies horizon-scaled NN margin against TB-grounded moves; +inf
// forbids non-TB continuations on mixed turns while still crediting immediate ply-2 line clears.
// Optional `nnCache` enables per-thread NN memoization across ply-2/ply-3 evaluations.
inline HybridFhMoveChoice20
chooseHybridFhMove20(const Board20 &board, int curPiece, int nextPiece, int lines, int gravity,
                     const IndexedMacroFhTablebase &fhTb, const TinyDasNet &nn,
                     const FhHybridScaleTable &scales, double safetyMargin, RngMode rngMode,
                     int outPly, int outTopK, InputSpeed inputSpeed,
                     MacroNnCache *nnCache = nullptr) noexcept {
  HybridFhMoveChoice20 out{};
  if (!fhTb.isLoaded()
      || curPiece < 0
      || curPiece >= NUM_PIECES
      || nextPiece < 0
      || nextPiece >= NUM_PIECES) {
    return out;
  }
  const int terminalLines = fhTb.terminalLines();
  if (lines < 0 || lines >= terminalLines) {
    return out;
  }
  PlacementList pl;
  findPlacements(board, curPiece, gravity, pl, inputSpeed);
  if (pl.count == 0) {
    return out;
  }
  const double clampedMargin = std::isfinite(safetyMargin) ? std::max(0.0, safetyMargin) : 0.0;
  const bool allowPartialOut = std::isfinite(safetyMargin);
  float featBuf[NN_MAX_INPUT_DIM];

  struct Ply2Eval {
    bool hasMove = false;
    bool anyInTb = false;
    bool bestGroundedFromTb = false;
    double bestIfTbGrounded = 0.0;
    double bestIfAllOut = 0.0;
  };
  struct CandMeta {
    uint8_t lc = 0;
    uint8_t inTb = 0;
    double tbVal = 0.0;
    uint16_t rows[BOARD_ROWS] = {};
    Ply2Eval ply2{};
  };
  CandMeta metas[MAX_PLACEMENTS];
  bool anyInTb = false;

  for (int i = 0; i < pl.count; ++i) {
    const CompactPlacement &p = pl.data[i];
    auto &cm = metas[i];
    cm.lc = applyPlacement20(board, curPiece, p.rot, p.x, p.y, cm.rows);
    const int l1 = lines + static_cast<int>(cm.lc);
    if (l1 >= terminalLines) {
      cm.inTb = 1;
      cm.tbVal = 0.0;
      anyInTb = true;
      continue;
    }
    const int startRow =
        (cm.lc == 0)
            ? std::max(0, std::min(static_cast<int>(board.topNonEmptyRow), static_cast<int>(p.y)))
            : 0;
    bool fits1 = false;
    BoardKey k1{};
    const uint32_t cid = detail::lookupCoreBoardId(fhTb.index(), cm.rows, startRow, fits1, k1);
    if (cid != INVALID_BOARD_ID) {
      cm.inTb = 1;
      cm.tbVal = fhTb.lookupPiece(cid, nextPiece, l1);
      anyInTb = true;
    }
  }

  // Expand out-of-TB ply-1 moves to ply-2 (checking exact FH TB re-entry first, zero margin).
  bool anyTbGrounded = anyInTb;
  PlacementList pl2;
  uint16_t rows2[BOARD_ROWS];
  double tbRow[NUM_PIECES];

  for (int i = 0; i < pl.count; ++i) {
    auto &cm = metas[i];
    if (cm.inTb) {
      continue;
    }
    const int l1 = lines + static_cast<int>(cm.lc);
    const Board20 b1 = Board20::fromRows(cm.rows);
    findPlacements(b1, nextPiece, gravity, pl2, inputSpeed);
    if (pl2.count == 0) {
      continue;
    }
    cm.ply2.hasMove = true;
    cm.ply2.bestIfTbGrounded = -std::numeric_limits<double>::infinity();
    cm.ply2.bestIfAllOut = -std::numeric_limits<double>::infinity();

    for (int j = 0; j < pl2.count; ++j) {
      const CompactPlacement &p2 = pl2.data[j];
      const uint8_t lc2 = applyPlacement20(b1, nextPiece, p2.rot, p2.x, p2.y, rows2);
      const double r2 = full19ClearScore(l1, lc2);
      const int l2 = l1 + static_cast<int>(lc2);

      bool inTb2 = false;
      bool fits2 = false;
      BoardKey k2{};
      double contTb = 0.0;
      if (l2 >= terminalLines) {
        inTb2 = true;
        contTb = 0.0;
      } else {
        const int sr2 =
            (lc2 == 0)
                ? std::max(0, std::min(static_cast<int>(b1.topNonEmptyRow), static_cast<int>(p2.y)))
                : 0;
        const uint32_t cid2 = detail::lookupCoreBoardId(fhTb.index(), rows2, sr2, fits2, k2);
        if (cid2 != INVALID_BOARD_ID) {
          inTb2 = true;
          fhTb.lookupRow(cid2, l2, tbRow);
          for (int n2 = 0; n2 < NUM_PIECES; ++n2) {
            contTb += pieceTransitionProb(rngMode, nextPiece, n2) * tbRow[n2];
          }
        }
      }

      if (inTb2) {
        cm.ply2.anyInTb = true;
        anyTbGrounded = true;
        const double q2 = r2 + PER_LINE_STEP_TIEBREAK * contTb;
        if (q2 > cm.ply2.bestIfTbGrounded
            || (std::abs(q2 - cm.ply2.bestIfTbGrounded) <= 1e-9 && !cm.ply2.bestGroundedFromTb)) {
          cm.ply2.bestIfTbGrounded = q2;
          cm.ply2.bestGroundedFromTb = true;
        }
        if (q2 > cm.ply2.bestIfAllOut) {
          cm.ply2.bestIfAllOut = q2;
        }
      } else {
        const double expStat = detail::evalFhStatNnExpected20(nn, rows2, fits2, k2, nextPiece,
                                                              gravity, rngMode, nnCache, featBuf);
        const double qAllOut =
            r2 + PER_LINE_STEP_TIEBREAK * scales.scaleOutCont(expStat, l2, 0.0, false);
        if (qAllOut > cm.ply2.bestIfAllOut) {
          cm.ply2.bestIfAllOut = qAllOut;
        }
        const double qGrounded =
            allowPartialOut
                ? (r2
                   + PER_LINE_STEP_TIEBREAK * scales.scaleOutCont(expStat, l2, clampedMargin, true))
                : r2;
        if (qGrounded > cm.ply2.bestIfTbGrounded + 1e-9) {
          cm.ply2.bestIfTbGrounded = qGrounded;
          cm.ply2.bestGroundedFromTb = false;
        }
      }
    }
    if (!std::isfinite(cm.ply2.bestIfTbGrounded)) {
      cm.ply2.bestIfTbGrounded = 0.0;
    }
    if (!std::isfinite(cm.ply2.bestIfAllOut)) {
      cm.ply2.bestIfAllOut = 0.0;
    }
  }

  int bestIdx = 0;
  double bestQ = -std::numeric_limits<double>::infinity();
  bool bestGrounded = false;
  bool bestDirectTb = false;
  constexpr double TIE_EPS = 1e-9;

  for (int i = 0; i < pl.count; ++i) {
    const auto &cm = metas[i];
    const double r1 = full19ClearScore(lines, cm.lc);
    double q = r1;
    bool grounded = false;
    bool directTb = false;
    if (cm.inTb) {
      q += PER_LINE_STEP_TIEBREAK * cm.tbVal;
      grounded = true;
      directTb = true;
    } else {
      q += PER_LINE_STEP_TIEBREAK
           * (anyTbGrounded ? cm.ply2.bestIfTbGrounded : cm.ply2.bestIfAllOut);
      grounded = anyTbGrounded && cm.ply2.bestGroundedFromTb;
    }
    const bool strictlyBetter = (i == 0 || q > bestQ + TIE_EPS);
    const bool tieBetter =
        !strictlyBetter
        && (std::abs(q - bestQ) <= TIE_EPS)
        && ((grounded && !bestGrounded) || (directTb && !bestDirectTb && grounded == bestGrounded));
    if (strictlyBetter || tieBetter) {
      bestIdx = i;
      bestQ = q;
      bestGrounded = grounded;
      bestDirectTb = directTb;
    }
  }

  // Selective 3-ply on allOut turns (exact analog of --out-ply=3 --out-ply3-mode=allout).
  bool usedPly3 = false;
  if (outPly >= 3 && !anyTbGrounded && lines >= 0 && lines < scales.terminalLines) {
    const double bestPly2Q = bestQ;
    const size_t lIdx = static_cast<size_t>(lines);
    const double slackPts =
        NN_3PLY_PRESCREEN_SLACK * std::max(scales.localSlopePts[lIdx], scales.crisisSlopePts[lIdx]);
    int best3Idx = -1;
    double best3Q = -std::numeric_limits<double>::infinity();
    for (int i = 0; i < pl.count; ++i) {
      const auto &cm = metas[i];
      const double r1 = full19ClearScore(lines, cm.lc);
      const int l1 = lines + static_cast<int>(cm.lc);
      const double ply2Q = r1 + PER_LINE_STEP_TIEBREAK * cm.ply2.bestIfAllOut;
      if (ply2Q + slackPts < bestPly2Q) {
        continue;
      }
      double est3 = 0.0;
      if (cm.ply2.hasMove && l1 < terminalLines) {
        usedPly3 = true;
        est3 = detail::bestReplyFhNn3PlyTopK20(cm.rows, nextPiece, l1, gravity, fhTb, nn, scales,
                                               rngMode, outTopK, inputSpeed,
                                               /*skipPly2TbLookup=*/true, nnCache, featBuf);
      }
      const double q = r1 + PER_LINE_STEP_TIEBREAK * est3;
      if (best3Idx < 0 || q > best3Q) {
        best3Idx = i;
        best3Q = q;
      }
    }
    if (best3Idx >= 0) {
      bestIdx = best3Idx;
      bestQ = best3Q;
    }
  }

  out.found = true;
  out.placement = pl.data[bestIdx];
  out.linesCleared = metas[bestIdx].lc;
  std::memcpy(out.afterRows, metas[bestIdx].rows, sizeof(out.afterRows));
  out.chosenInTb = (metas[bestIdx].inTb != 0U);
  out.anyPly1InTb = anyInTb;
  out.usedAllOutFallback = !anyTbGrounded;
  out.usedPly3 = usedPly3;
  out.score = bestQ;
  return out;
}

} // namespace das::macro

#endif // DAS_TABLEBASE_NB_MACRO_FH_HPP
