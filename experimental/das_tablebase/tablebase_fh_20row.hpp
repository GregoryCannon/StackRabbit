#ifndef DAS_TABLEBASE_TABLEBASE_FH_20ROW_HPP
#define DAS_TABLEBASE_TABLEBASE_FH_20ROW_HPP

// Finite-horizon multi-slice V_RT(b, c, d, L) binary tablebase format (SRTBS001) and shared
// exact NTSC 18-start finite-horizon scoring / boundary-scaling helpers.
//
// File layout (SRTBS001):
//   [0 .. 104)                                    TablebaseHeaderFh
//   [dirOffset .. dirOffset + numSlices * 32)     FhSliceMeta[numSlices] (lineCount ascending)
//   [keysOffset .. keysOffset + numBoards * 16)   BoardKey[numBoards] (strictly ascending)
//   Per-slice payloads at meta[s].dataOffset:     uint16_t[numBoards * NUM_PIECES * numDasBuckets]
//                                                 linear-quantized as float(q) * meta[s].scale.

#include "tablebase_io_20row.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace das {

inline constexpr char TABLEBASE_FH_MAGIC[8] = {'S', 'R', 'T', 'B', 'S', '0', '0', '1'};
inline constexpr char TABLEBASE_FH_WIP_MAGIC[8] = {'S', 'R', 'T', 'B', 'S', 'W', 'I', 'P'};

inline constexpr int FH_DEFAULT_TERMINAL_LINES = 230;
inline constexpr int FH_MAX_SUPPORTED_LINES = 500;
inline constexpr double FH_QUANT_MAX = 65535.0;
inline constexpr double FH_FALLBACK_SCORING_EFFICIENCY = 0.85;
inline constexpr size_t FH_NOCACHE_MIN_BOARDS = 250000;
inline constexpr size_t FH_MAX_POSIX_IO_CHUNK = size_t{1} << 30; // 1 GB (< Darwin INT32_MAX)

// Exact NTSC 18-start level at line count L (0..129 -> 18, 130..139 -> 19, ..., 220..229 -> 28,
// 230..239 -> 29, ...). Matches getLevelAfterLineClears20() at every transition.
inline constexpr int fhLevelAtLines18Start(int lines) noexcept {
  return (lines < 130) ? 18 : (19 + (lines - 130) / 10);
}

// Exact NTSC 18-start raw NES points awarded when clearing `lc` lines starting at line count
// `lines`. Increments level before scoring when crossing a level boundary (e.g. 226..229 -> 230+
// scores at level 29 / 30x = 36,000 for a Tetris; 126..129 -> 130+ scores at level 19 / 20x).
inline constexpr double fhRewardAtLines18Start(int lines, int lc) noexcept {
  if (lc <= 0 || lc > 4 || lines < 0) {
    return 0.0;
  }
  const int curLv = fhLevelAtLines18Start(lines);
  const int lvAfter = getLevelAfterLineClears20(curLv, lines, lc);
  return static_cast<double>(nesRawScore(lc, lvAfter));
}

// Exact mathematical supremum of NES points achievable from `lines` before stopping once
// `L >= terminalLines` (solved by 1D dynamic programming over clears lc in 1..4 using a 4-double
// sliding window in registers).
// Examples at terminalLines = 230:
//   L = 229: 36,000 (229 -> 233 Tetris @ 30x)
//   L = 228: 37,160 (228 -> 229 single @ 29x + 229 -> 233 Tetris @ 30x)
//   L = 226: 44,700 (226 -> 229 triple @ 29x + 229 -> 233 Tetris @ 30x)
inline double fhTheoreticalMaxScore(int lines, int terminalLines = FH_DEFAULT_TERMINAL_LINES,
                                    double terminalHandoffMax = 0.0) noexcept {
  if (lines < 0 || terminalLines <= 0) {
    return 0.0;
  }
  const double termBase = std::max(0.0, terminalHandoffMax);
  if (lines >= terminalLines) {
    return termBase;
  }
  if (terminalLines - lines > FH_MAX_SUPPORTED_LINES) {
    return std::numeric_limits<double>::infinity();
  }
  // dp[k] holds optimal score from l + 1 + k (k = 0..3).
  double dp[4] = {termBase, termBase, termBase, termBase};
  double cur = termBase;
  for (int l = terminalLines - 1; l >= lines; --l) {
    double best = 0.0;
    for (int lc = 1; lc <= 4; ++lc) {
      const double cand = fhRewardAtLines18Start(l, lc) + dp[lc - 1];
      if (cand > best) {
        best = cand;
      }
    }
    cur = best;
    dp[3] = dp[2];
    dp[2] = dp[1];
    dp[1] = dp[0];
    dp[0] = best;
  }
  return cur;
}

// Out-of-TB boundary conversion parameters for a single (L, lc) transition:
//   B(b', n, k', L + lc) = min(capPts, u * scalePts)
// where u = max(0, V_nn_stat(b', n, k') - m_stat) is in stationary normalized-Tetris units.
struct FhOutBoundaryScale {
  double scalePts = 0.0; // multiplies stationary margin-adjusted NNUE value u
  double capPts = 0.0;   // physical upper cap (< theoretical max at L')
};

// Computes deterministic out-of-TB boundary scale & physical cap for landing at line `nextLines`
// from slice `curLines` (`lc = nextLines - curLines in 0..4`).
//   - `emptyValAtNext`: exact solved (or refined) E[V(0, full, nextLines)] >= 0.0 for
//     `nextLines < terminalLines` (used for both lc >= 1 and lc == 0 when provided; pass
//     MISSING_BOARD_VALUE if unavailable).
//   - `emptyValAtCurPlus1`: exact solved E[V(0, full, curLines + 1)] (including terminal handoff
//     empty value when curLines + 1 == terminalLines) used as the lc == 0 fallback when
//     `emptyValAtNext` is unavailable (pass MISSING_BOARD_VALUE if unavailable).
inline FhOutBoundaryScale fhComputeOutBoundaryScale(int curLines, int lc, int terminalLines,
                                                    double emptyValAtNext,
                                                    double emptyValAtCurPlus1, double statEmptyVal,
                                                    double statMargin,
                                                    double terminalHandoffMax = 0.0) noexcept {
  FhOutBoundaryScale out{};
  const int nextLines = curLines + lc;
  if (nextLines < 0
      || nextLines >= terminalLines
      || !(statEmptyVal > 0.0)
      || !std::isfinite(statEmptyVal)) {
    return out;
  }
  const double dpNext = fhTheoreticalMaxScore(nextLines, terminalLines, terminalHandoffMax);
  if (!(dpNext > 0.0) || !std::isfinite(dpNext)) {
    return out;
  }
  double estEmpty = 0.0;
  if (emptyValAtNext >= 0.0 && std::isfinite(emptyValAtNext)) {
    estEmpty = emptyValAtNext;
  } else if (lc == 0 && emptyValAtCurPlus1 > 0.0 && std::isfinite(emptyValAtCurPlus1)) {
    const double dpPlus1 = fhTheoreticalMaxScore(curLines + 1, terminalLines, terminalHandoffMax);
    if (dpPlus1 > 0.0 && std::isfinite(dpPlus1)) {
      estEmpty = emptyValAtCurPlus1 * (dpNext / dpPlus1);
    } else {
      estEmpty = FH_FALLBACK_SCORING_EFFICIENCY * dpNext;
    }
  } else {
    estEmpty = FH_FALLBACK_SCORING_EFFICIENCY * dpNext;
  }

  const double m = (std::isfinite(statMargin) && statMargin > 0.0) ? statMargin : 0.0;
  const double marginFrac = std::clamp(1.0 - (m / statEmptyVal), 0.5, 1.0);
  out.scalePts = estEmpty / statEmptyVal;
  out.capPts = dpNext * marginFrac;
  return out;
}

// Computes fixed prior-round out-of-TB boundary scale & physical cap for a same-regime SRNNF001
// boundary net landing at `nextLines < terminalLines`:
//   B_k(b', n, k', nl) = min(capPts, max(0, f_{NN_{k-1}}(b', n, k', repLine(nl)) - m) *
//   E_{k-1}(nl))
// Scaling by fixed prior-round E_{k-1}(nl) cancels the Round-(k-1) normalization factor identically
// and avoids dynamic E_k coupling across lc == 0 transitions.
inline FhOutBoundaryScale fhComputeFixedFhBoundaryScale(int nextLines, int terminalLines,
                                                        double priorEmptyAtNext,
                                                        double fhMargin) noexcept {
  FhOutBoundaryScale out{};
  if (nextLines < 0
      || nextLines >= terminalLines
      || !(priorEmptyAtNext > 0.0)
      || !std::isfinite(priorEmptyAtNext)) {
    return out;
  }
  const double dpNext = fhTheoreticalMaxScore(nextLines, terminalLines, 0.0);
  if (!(dpNext > 0.0) || !std::isfinite(dpNext)) {
    return out;
  }
  const double m = (std::isfinite(fhMargin) && fhMargin > 0.0) ? fhMargin : 0.0;
  const double marginFrac = std::clamp(1.0 - m, 0.5, 1.0);
  out.scalePts = priorEmptyAtNext;
  out.capPts = dpNext * marginFrac;
  return out;
}

// Maximum upper-bound value across terminalTb's handoff lines [terminalLines .. terminalLines + 3],
// supporting both dense and sparse-anchor terminal tablebases.
template <typename FhTbType>
inline double fhTerminalHandoffMax(const FhTbType *terminalTb, int terminalLines) noexcept {
  if (terminalTb == nullptr || !terminalTb->isLoaded()) {
    return 0.0;
  }
  double maxVal = 0.0;
  for (int l = terminalLines; l < terminalLines + 4; ++l) {
    if (terminalTb->hasLineCount(l)) {
      maxVal = std::max(maxVal, terminalTb->maxValueBoundAt(l));
    }
  }
  return maxVal;
}

// Computes out-of-TB boundary scale & cap for a terminal-crossing transition `nextLines >=
// terminalLines` into `terminalTb`. Caps consistently against `terminalTb->maxValueBoundAt(nl)` so
// out-of-TB continuations never exceed the empirical/theoretical handoff ceiling.
template <typename FhTbType>
inline FhOutBoundaryScale fhComputeTerminalOutBoundaryScale(const FhTbType *terminalTb,
                                                            int nextLines, double statEmptyVal,
                                                            double statMargin) noexcept {
  FhOutBoundaryScale out{};
  if (terminalTb == nullptr
      || !terminalTb->isLoaded()
      || !terminalTb->hasLineCount(nextLines)
      || !(statEmptyVal > 0.0)
      || !std::isfinite(statEmptyVal)) {
    return out;
  }
  const double termEmpty = terminalTb->emptyBoardValueAt(nextLines);
  if (!(termEmpty > 0.0) || !std::isfinite(termEmpty)) {
    return out;
  }
  const double m = (std::isfinite(statMargin) && statMargin > 0.0) ? statMargin : 0.0;
  const double mFrac = std::clamp(1.0 - (m / statEmptyVal), 0.5, 1.0);
  const double capBound =
      std::min(terminalTb->maxValueBoundAt(nextLines),
               fhTheoreticalMaxScore(nextLines, terminalTb->terminalLines(), 0.0));
  out.scalePts = termEmpty / statEmptyVal;
  out.capPts = std::max(0.0, capBound * mFrac);
  return out;
}

inline float computeFhSliceScale(double maxValue) noexcept {
  if (!(maxValue > 0.0) || !std::isfinite(maxValue)) {
    return 0.0f;
  }
  // Nudge up by 1e-6 so maxValue / scale <= 65535.0 even after float32 rounding.
  const double s = (maxValue / FH_QUANT_MAX) * (1.0 + 1e-6);
  const float fs = static_cast<float>(s);
  return (fs > 0.0f && std::isfinite(fs)) ? fs : std::numeric_limits<float>::min();
}

inline uint16_t packFhValue(double v, double invScale) noexcept {
  if (!(v > 0.0) || !(invScale > 0.0) || !std::isfinite(v)) {
    return 0U;
  }
  const double scaled = std::floor(v * invScale + 0.5);
  if (scaled >= FH_QUANT_MAX) {
    return 65535U;
  }
  return static_cast<uint16_t>(scaled);
}

inline float unpackFhValue(uint16_t q, float scale) noexcept {
  return static_cast<float>(q) * scale;
}

struct TablebaseHeaderFh {
  char magic[8];                // "SRTBS001"
  uint64_t numBoards;           // N shared sorted BoardKeys
  uint32_t keyEncoding;         // KEY_ENCODING_K16_OPT2C (1)
  uint32_t keyBytes;            // 16
  uint32_t maxRows;             // 20
  uint32_t maxHoles;            // 9
  uint32_t rngMode;             // 0 = Uniform, 1 = Nes
  uint32_t levelBand;           // 18 (gravity 3) or 19 (gravity 2)
  uint32_t minLines;            // smallest lineCount present
  uint32_t maxLines;            // largest lineCount present
  uint32_t terminalLines;       // line count where horizon terminates (e.g. 230 or 130)
  uint32_t numSlices;           // number of FhSliceMeta entries (>= 1)
  uint32_t numDasBuckets;       // 2 or 3
  uint32_t reactionTimeFrames;  // 0..63
  uint32_t moveFlags;           // TB_V4_MOVE_* bits
  uint32_t dpadGapFrames;       // 0..7
  uint32_t rotGapFrames;        // 0..7
  uint32_t quicktapDelayFrames; // 2..5
  uint32_t flags;               // reserved (0)
  uint32_t reserved;            // 0
  uint64_t keysOffset;          // byte offset of BoardKey[numBoards] (sorted ascending)
  uint64_t dirOffset;           // byte offset of FhSliceMeta[numSlices] (lineCount ascending)
};
static_assert(sizeof(TablebaseHeaderFh) == 104, "TablebaseHeaderFh must be 104 bytes");

struct FhSliceMeta {
  uint32_t lineCount;     // exact line count L (strictly ascending across directory)
  uint32_t reserved;      // 0
  float scale;            // maxValue / 65535.0f (0.0f iff maxValue == 0.0f)
  float maxValue;         // exact max unquantized value in slice (finite, >= 0)
  double emptyBoardValue; // E_c[V(0, c, highest bucket, L)] or MISSING_BOARD_VALUE
  uint64_t dataOffset;    // 64-bit byte offset of uint16_t[numBoards * 7 * numDasBuckets]
};
static_assert(sizeof(FhSliceMeta) == 32, "FhSliceMeta must be 32 bytes");

template <typename HeaderT>
inline void fillMoveSearchHeaderFields(HeaderT &hdr, const MoveSearchConfig &cfg) noexcept {
  hdr.reactionTimeFrames = static_cast<uint32_t>(cfg.reactionTime);
  uint32_t mf = 0U;
  if (cfg.enableSlowTaps)
    mf |= TB_V4_MOVE_SLOW_TAPS;
  if (cfg.enablePoleVaults)
    mf |= TB_V4_MOVE_POLE_VAULTS;
  if (cfg.enableQuicktaps)
    mf |= TB_V4_MOVE_QUICKTAPS;
  if (cfg.enableTucks)
    mf |= TB_V4_MOVE_TUCKS;
  hdr.moveFlags = mf;
  hdr.dpadGapFrames = static_cast<uint32_t>(cfg.dpadGapFrames);
  hdr.rotGapFrames = static_cast<uint32_t>(cfg.rotGapFrames);
  hdr.quicktapDelayFrames = static_cast<uint32_t>(cfg.quicktapDelayFrames);
}

template <typename HeaderT>
inline MoveSearchConfig moveConfigFromHeaderFields(const HeaderT &hdr, int level) noexcept {
  MoveSearchConfig cfg{};
  cfg.gravity = getGravity20(level);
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
inline bool moveSearchHeaderRulesMatch(const HdrA &a, const HdrB &b) noexcept {
  return a.moveFlags == b.moveFlags
         && a.dpadGapFrames == b.dpadGapFrames
         && a.rotGapFrames == b.rotGapFrames
         && a.quicktapDelayFrames == b.quicktapDelayFrames;
}

inline void fillHeaderFhMoveFields(TablebaseHeaderFh &hdr, const MoveSearchConfig &cfg) noexcept {
  fillMoveSearchHeaderFields(hdr, cfg);
}

inline MoveSearchConfig moveConfigFromHeaderFh(const TablebaseHeaderFh &hdr) noexcept {
  return moveConfigFromHeaderFields(hdr, static_cast<int>(hdr.levelBand));
}

namespace detail {

inline bool rangeFitsInFile(uint64_t offset, uint64_t bytes, uint64_t fileSize) noexcept {
  return offset <= fileSize && bytes <= fileSize - offset;
}

inline bool rangesOverlap(uint64_t aOff, uint64_t aLen, uint64_t bOff, uint64_t bLen) noexcept {
  if (aLen == 0 || bLen == 0) {
    return false;
  }
  return aOff < bOff + bLen && bOff < aOff + aLen;
}

inline bool validateFhHeaderFields(const TablebaseHeaderFh &hdr, const std::string &path,
                                   std::string *errOut) {
  auto fail = [&](const char *msg) {
    if (errOut)
      *errOut = std::string(msg) + ": " + path;
    return false;
  };
  if (hdr.keyEncoding != KEY_ENCODING_K16_OPT2C
      || hdr.keyBytes != sizeof(BoardKey)
      || hdr.maxRows != BOARD_ROWS
      || hdr.maxHoles != KEY_MAX_HOLES) {
    return fail("Unsupported key geometry/encoding in SRTBS001");
  }
  if (hdr.rngMode > 1U
      || hdr.flags != 0U
      || hdr.reserved != 0U
      || (hdr.moveFlags & ~TB_V4_MOVE_FLAGS_MASK) != 0U) {
    return fail("Unsupported rngMode/flags in SRTBS001");
  }
  if (hdr.levelBand != 18U && hdr.levelBand != 19U) {
    return fail("Unsupported levelBand in SRTBS001 (expected 18 or 19)");
  }
  if (!isValidDasBucketCount(static_cast<int>(hdr.numDasBuckets))) {
    return fail("Unsupported numDasBuckets in SRTBS001 (expected 2 or 3)");
  }
  if (hdr.reactionTimeFrames > 63U
      || hdr.dpadGapFrames > 7U
      || hdr.rotGapFrames > 7U
      || hdr.quicktapDelayFrames < 2U
      || hdr.quicktapDelayFrames > 5U) {
    return fail("Unsupported move-search timing fields in SRTBS001");
  }
  if (hdr.terminalLines == 0U
      || hdr.terminalLines > static_cast<uint32_t>(FH_MAX_SUPPORTED_LINES)) {
    return fail("Invalid terminalLines in SRTBS001");
  }
  return true;
}

inline bool validateFhHeaderAndDir(const TablebaseHeaderFh &hdr,
                                   const std::vector<FhSliceMeta> &dir, uint64_t fileSize,
                                   const std::string &path, std::string *errOut) {
  auto fail = [&](const char *msg) {
    if (errOut)
      *errOut = std::string(msg) + ": " + path;
    return false;
  };
  if (std::memcmp(hdr.magic, TABLEBASE_FH_MAGIC, sizeof(TABLEBASE_FH_MAGIC)) != 0) {
    return fail("Invalid SRTBS001 magic");
  }
  if (!validateFhHeaderFields(hdr, path, errOut)) {
    return false;
  }
  if (hdr.numSlices == 0U || hdr.minLines > hdr.maxLines || hdr.maxLines >= hdr.terminalLines) {
    return fail("Invalid slice line bounds in SRTBS001");
  }
  const uint64_t lineSpan = static_cast<uint64_t>(hdr.maxLines - hdr.minLines) + 1ULL;
  if (hdr.numSlices > lineSpan) {
    return fail("numSlices exceeds [minLines..maxLines] span in SRTBS001");
  }
  if (dir.size() != static_cast<size_t>(hdr.numSlices)) {
    return fail("Slice directory size mismatch in SRTBS001");
  }

  const uint64_t dirBytes = static_cast<uint64_t>(hdr.numSlices) * sizeof(FhSliceMeta);
  if (hdr.dirOffset < sizeof(TablebaseHeaderFh)
      || !rangeFitsInFile(hdr.dirOffset, dirBytes, fileSize)) {
    return fail("Slice directory out of bounds in SRTBS001");
  }
  if (hdr.numBoards > std::numeric_limits<uint64_t>::max() / sizeof(BoardKey)) {
    return fail("numBoards overflows key table size in SRTBS001");
  }
  const uint64_t keysBytes = hdr.numBoards * sizeof(BoardKey);
  if (hdr.keysOffset < sizeof(TablebaseHeaderFh)
      || !rangeFitsInFile(hdr.keysOffset, keysBytes, fileSize)
      || rangesOverlap(hdr.dirOffset, dirBytes, hdr.keysOffset, keysBytes)) {
    return fail("Keys region out of bounds or overlapping directory in SRTBS001");
  }

  const uint64_t vpb = static_cast<uint64_t>(NUM_PIECES) * static_cast<uint64_t>(hdr.numDasBuckets);
  const uint64_t sliceElemBytes = vpb * sizeof(uint16_t);
  if (hdr.numBoards > std::numeric_limits<uint64_t>::max() / sliceElemBytes) {
    return fail("numBoards overflows slice payload size in SRTBS001");
  }
  const uint64_t sliceBytes = hdr.numBoards * sliceElemBytes;

  for (size_t s = 0; s < dir.size(); ++s) {
    const FhSliceMeta &m = dir[s];
    if (m.reserved != 0U) {
      return fail("Non-zero reserved field in SRTBS001 slice directory");
    }
    if (!std::isfinite(m.scale)
        || m.scale < 0.0f
        || !std::isfinite(m.maxValue)
        || m.maxValue < 0.0f) {
      return fail("Invalid scale or maxValue in SRTBS001 slice directory");
    }
    if ((m.maxValue == 0.0f && m.scale != 0.0f) || (m.maxValue > 0.0f && m.scale <= 0.0f)) {
      return fail("Inconsistent scale/maxValue in SRTBS001 slice directory");
    }
    if (!std::isfinite(m.emptyBoardValue)
        || (m.emptyBoardValue < 0.0 && m.emptyBoardValue != MISSING_BOARD_VALUE)) {
      return fail("Invalid emptyBoardValue in SRTBS001 slice directory");
    }
    if (s == 0 && m.lineCount != hdr.minLines) {
      return fail("First slice lineCount != minLines in SRTBS001");
    }
    if (s + 1 == dir.size() && m.lineCount != hdr.maxLines) {
      return fail("Last slice lineCount != maxLines in SRTBS001");
    }
    if (s > 0 && m.lineCount <= dir[s - 1].lineCount) {
      return fail("Unsorted or duplicate slice lineCount in SRTBS001");
    }
    if (m.dataOffset < sizeof(TablebaseHeaderFh)
        || !rangeFitsInFile(m.dataOffset, sliceBytes, fileSize)
        || rangesOverlap(m.dataOffset, sliceBytes, hdr.dirOffset, dirBytes)
        || rangesOverlap(m.dataOffset, sliceBytes, hdr.keysOffset, keysBytes)) {
      return fail("Slice payload out of bounds or overlapping metadata in SRTBS001");
    }
  }
  if (sliceBytes > 0 && dir.size() > 1) {
    std::vector<uint64_t> offsets;
    offsets.reserve(dir.size());
    for (const auto &m : dir) {
      offsets.push_back(m.dataOffset);
    }
    std::sort(offsets.begin(), offsets.end());
    for (size_t i = 1; i < offsets.size(); ++i) {
      if (offsets[i] < offsets[i - 1] + sliceBytes) {
        return fail("Overlapping slice payloads in SRTBS001");
      }
    }
  }
  return true;
}

#ifndef _WIN32
inline bool pwriteAllChecked(int fd, const void *data, size_t bytes, uint64_t offset,
                             std::string *errOut) {
  const uint8_t *p = static_cast<const uint8_t *>(data);
  size_t done = 0;
  while (done < bytes) {
    const size_t chunk = std::min(bytes - done, FH_MAX_POSIX_IO_CHUNK);
    const ssize_t w = ::pwrite(fd, p + done, chunk, static_cast<off_t>(offset + done));
    if (w < 0) {
      if (errno == EINTR)
        continue;
      if (errOut)
        *errOut = std::string("pwrite failed on SRTBS001: ") + std::strerror(errno);
      return false;
    }
    done += static_cast<size_t>(w);
  }
  return true;
}
#endif

} // namespace detail

// Lightweight header + slice-directory reader for SRTBS001 that validates file bounds and slice
// metadata without mapping or reading board keys or slice payloads.
inline bool readFhTablebaseHeaderAndDir(const std::string &path, TablebaseHeaderFh &hdrOut,
                                        std::vector<FhSliceMeta> &dirOut,
                                        std::string *errOut = nullptr) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) {
    if (errOut)
      *errOut = "Failed to open SRTBS001 file: " + path;
    return false;
  }
  const std::streamoff endPos = in.tellg();
  if (endPos < static_cast<std::streamoff>(sizeof(TablebaseHeaderFh))) {
    if (errOut)
      *errOut = "SRTBS001 file smaller than header: " + path;
    return false;
  }
  const uint64_t fileSize = static_cast<uint64_t>(endPos);
  TablebaseHeaderFh hdr{};
  in.seekg(0, std::ios::beg);
  in.read(reinterpret_cast<char *>(&hdr), sizeof(hdr));
  if (!in.good()) {
    if (errOut)
      *errOut = "Failed reading SRTBS001 header: " + path;
    return false;
  }
  if (std::memcmp(hdr.magic, TABLEBASE_FH_MAGIC, sizeof(TABLEBASE_FH_MAGIC)) != 0) {
    if (errOut)
      *errOut = "Invalid SRTBS001 magic: " + path;
    return false;
  }
  if (hdr.numSlices == 0U || hdr.numSlices > static_cast<uint32_t>(FH_MAX_SUPPORTED_LINES)) {
    if (errOut)
      *errOut = "Invalid numSlices in SRTBS001: " + path;
    return false;
  }
  const uint64_t dirBytes = static_cast<uint64_t>(hdr.numSlices) * sizeof(FhSliceMeta);
  if (hdr.dirOffset < sizeof(TablebaseHeaderFh)
      || !detail::rangeFitsInFile(hdr.dirOffset, dirBytes, fileSize)) {
    if (errOut)
      *errOut = "Slice directory out of bounds in SRTBS001: " + path;
    return false;
  }
  std::vector<FhSliceMeta> dir(static_cast<size_t>(hdr.numSlices));
  in.seekg(static_cast<std::streamoff>(hdr.dirOffset), std::ios::beg);
  in.read(reinterpret_cast<char *>(dir.data()), static_cast<std::streamsize>(dirBytes));
  if (!in.good()) {
    if (errOut)
      *errOut = "Failed reading SRTBS001 slice directory: " + path;
    return false;
  }
  if (!detail::validateFhHeaderAndDir(hdr, dir, fileSize, path, errOut)) {
    return false;
  }
  hdrOut = hdr;
  dirOut = std::move(dir);
  return true;
}

// Extracts E[V(0, full, L)] for every L in [minLines..maxLines] from a validated SRTBS001 slice
// directory (exact lookup on dense slices, linear interpolation across sparse anchors), storing
// the result into `outEmptyByLine[L]` (sized to `terminalLines`). Fails if the directory is empty
// or malformed, if `[minLines..maxLines]` is not covered, or if any covered line lacks a finite
// positive emptyBoardValue.
inline bool extractFhEmptyByLineFromDir(const TablebaseHeaderFh &hdr,
                                        const std::vector<FhSliceMeta> &dir, int minLines,
                                        int maxLines, std::vector<double> &outEmptyByLine,
                                        std::string *errOut = nullptr) {
  if (dir.empty()
      || dir.size() != static_cast<size_t>(hdr.numSlices)
      || hdr.terminalLines == 0U
      || hdr.terminalLines > static_cast<uint32_t>(FH_MAX_SUPPORTED_LINES)) {
    if (errOut)
      *errOut = "Invalid or empty SRTBS001 slice directory";
    return false;
  }
  for (size_t i = 1; i < dir.size(); ++i) {
    if (dir[i].lineCount <= dir[i - 1].lineCount) {
      if (errOut)
        *errOut = "SRTBS001 slice directory is not strictly ascending by lineCount";
      return false;
    }
  }
  if (minLines < 0
      || maxLines < minLines
      || static_cast<uint32_t>(minLines) < hdr.minLines
      || static_cast<uint32_t>(maxLines) > hdr.maxLines
      || static_cast<uint32_t>(maxLines) >= hdr.terminalLines) {
    if (errOut)
      *errOut = "SRTBS001 ["
                + std::to_string(hdr.minLines)
                + ".."
                + std::to_string(hdr.maxLines)
                + ", term="
                + std::to_string(hdr.terminalLines)
                + "] does not cover requested ["
                + std::to_string(minLines)
                + ".."
                + std::to_string(maxLines)
                + "]";
    return false;
  }
  std::vector<double> empty(static_cast<size_t>(hdr.terminalLines), 0.0);
  size_t sIdx = 0;
  for (int l = minLines; l <= maxLines; ++l) {
    const uint32_t lu = static_cast<uint32_t>(l);
    while (sIdx + 1 < dir.size() && dir[sIdx + 1].lineCount <= lu) {
      ++sIdx;
    }
    double val = MISSING_BOARD_VALUE;
    if (dir[sIdx].lineCount == lu) {
      val = dir[sIdx].emptyBoardValue;
    } else if (sIdx + 1 < dir.size() && dir[sIdx].lineCount < lu && lu < dir[sIdx + 1].lineCount) {
      const double vLo = dir[sIdx].emptyBoardValue;
      const double vHi = dir[sIdx + 1].emptyBoardValue;
      if (vLo > 0.0 && vHi > 0.0 && std::isfinite(vLo) && std::isfinite(vHi)) {
        const double t = static_cast<double>(lu - dir[sIdx].lineCount)
                         / static_cast<double>(dir[sIdx + 1].lineCount - dir[sIdx].lineCount);
        val = (1.0 - t) * vLo + t * vHi;
      }
    }
    if (!(val > 0.0) || !std::isfinite(val)) {
      if (errOut)
        *errOut = "SRTBS001 lacks positive emptyBoardValue at L=" + std::to_string(l);
      return false;
    }
    empty[static_cast<size_t>(l)] = val;
  }
  outEmptyByLine = std::move(empty);
  return true;
}

// Streaming multi-slice writer for SRTBS001.
// Stages writes to a sibling `.tmp.<pid>.<seq>` file using POSIX fd I/O (+ F_NOCACHE on macOS for
// large tables), validates all metadata upfront in open(), streams each solved slice to disk as
// uint16_t, and fsyncs + atomically renames to `path` on finalize().
class FhTablebaseWriter {
public:
  FhTablebaseWriter() = default;
  FhTablebaseWriter(const FhTablebaseWriter &) = delete;
  FhTablebaseWriter &operator=(const FhTablebaseWriter &) = delete;
  ~FhTablebaseWriter() { abort(); }

  bool open(const std::string &path, const std::vector<BoardKey> &sortedKeys,
            const TablebaseHeaderFh &meta, uint32_t expectedSlices, std::string *errOut = nullptr) {
    abort();
    if (expectedSlices == 0U || expectedSlices > static_cast<uint32_t>(FH_MAX_SUPPORTED_LINES)) {
      if (errOut)
        *errOut = "FhTablebaseWriter: expectedSlices out of range";
      return false;
    }
    if (!detail::validateSortedKeys(sortedKeys, errOut)) {
      return false;
    }

    TablebaseHeaderFh stagedHdr = meta;
    std::memcpy(stagedHdr.magic, TABLEBASE_FH_WIP_MAGIC, sizeof(TABLEBASE_FH_WIP_MAGIC));
    stagedHdr.numBoards = static_cast<uint64_t>(sortedKeys.size());
    stagedHdr.keyEncoding = KEY_ENCODING_K16_OPT2C;
    stagedHdr.keyBytes = sizeof(BoardKey);
    stagedHdr.maxRows = BOARD_ROWS;
    stagedHdr.maxHoles = KEY_MAX_HOLES;
    stagedHdr.numSlices = expectedSlices;
    stagedHdr.flags = 0U;
    stagedHdr.reserved = 0U;
    if (!detail::validateFhHeaderFields(stagedHdr, path, errOut)) {
      return false;
    }
    stagedHdr.dirOffset = sizeof(TablebaseHeaderFh);
    const uint64_t dirEnd =
        stagedHdr.dirOffset + static_cast<uint64_t>(expectedSlices) * sizeof(FhSliceMeta);
    stagedHdr.keysOffset = (dirEnd + 15ULL) & ~15ULL;

    const std::filesystem::path targetPath(path);
    if (targetPath.has_parent_path()) {
      std::error_code ec;
      std::filesystem::create_directories(targetPath.parent_path(), ec);
    }

    static std::atomic<uint64_t> tmpSeq{0};
    const uint64_t seq = tmpSeq.fetch_add(1, std::memory_order_relaxed);
#ifndef _WIN32
    const std::string tmpPath =
        path + ".tmp." + std::to_string(::getpid()) + "." + std::to_string(seq);
    const int fd = ::open(tmpPath.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
      if (errOut)
        *errOut = "Failed to open SRTBS001 temp file " + tmpPath + ": " + std::strerror(errno);
      return false;
    }
#ifdef F_NOCACHE
    if (sortedKeys.size() >= FH_NOCACHE_MIN_BOARDS) {
      ::fcntl(fd, F_NOCACHE, 1);
    }
#endif
    std::vector<FhSliceMeta> blankDir(expectedSlices, FhSliceMeta{});
    bool ok =
        detail::pwriteAllChecked(fd, &stagedHdr, sizeof(stagedHdr), 0, errOut)
        && detail::pwriteAllChecked(fd, blankDir.data(), blankDir.size() * sizeof(FhSliceMeta),
                                    stagedHdr.dirOffset, errOut);
    if (ok && stagedHdr.keysOffset > dirEnd) {
      char pad[16] = {};
      ok = detail::pwriteAllChecked(fd, pad, static_cast<size_t>(stagedHdr.keysOffset - dirEnd),
                                    dirEnd, errOut);
    }
    if (ok && !sortedKeys.empty()) {
      ok = detail::pwriteAllChecked(fd, sortedKeys.data(), sortedKeys.size() * sizeof(BoardKey),
                                    stagedHdr.keysOffset, errOut);
    }
    if (!ok) {
      ::close(fd);
      std::error_code ec;
      std::filesystem::remove(tmpPath, ec);
      return false;
    }
    fd_ = fd;
    tmpPath_ = tmpPath;
#else
    const std::string tmpPath = path + ".tmp." + std::to_string(seq);
    out_.open(tmpPath, std::ios::binary | std::ios::in | std::ios::out | std::ios::trunc);
    if (!out_) {
      if (errOut)
        *errOut = "Failed to open SRTBS001 temp file: " + tmpPath;
      return false;
    }
    out_.write(reinterpret_cast<const char *>(&stagedHdr), sizeof(stagedHdr));
    std::vector<FhSliceMeta> blankDir(expectedSlices, FhSliceMeta{});
    out_.write(reinterpret_cast<const char *>(blankDir.data()),
               static_cast<std::streamsize>(blankDir.size() * sizeof(FhSliceMeta)));
    if (stagedHdr.keysOffset > dirEnd) {
      char pad[16] = {};
      out_.write(pad, static_cast<std::streamsize>(stagedHdr.keysOffset - dirEnd));
    }
    if (!sortedKeys.empty()) {
      out_.write(reinterpret_cast<const char *>(sortedKeys.data()),
                 static_cast<std::streamsize>(sortedKeys.size() * sizeof(BoardKey)));
    }
    if (!out_.good()) {
      out_.close();
      std::error_code ec;
      std::filesystem::remove(tmpPath, ec);
      if (errOut)
        *errOut = "I/O error writing SRTBS001 header/keys: " + tmpPath;
      return false;
    }
    tmpPath_ = tmpPath;
#endif

    path_ = path;
    hdr_ = stagedHdr;
    expectedSlices_ = expectedSlices;
    numBoards_ = sortedKeys.size();
    vpb_ = NUM_PIECES * static_cast<int>(stagedHdr.numDasBuckets);
    nextSliceOffset_ = hdr_.keysOffset + hdr_.numBoards * sizeof(BoardKey);
    slices_.clear();
    slices_.reserve(expectedSlices);
    opened_ = true;
    finalized_ = false;
    return true;
  }

  // Quantizes `values` (numBoards * vpb finite >= 0 floats/doubles) and appends slice `lineCount`
  // sequentially to disk. When `precomputedMaxV >= 0.0`, callers certify that all entries are
  // finite >= 0 with maximum `precomputedMaxV`, avoiding a redundant full-slice validation scan.
  template <typename FloatT>
  bool writeSlice(uint32_t lineCount, const std::vector<FloatT> &values, double emptyBoardValue,
                  FhSliceMeta *outMeta = nullptr, std::string *errOut = nullptr,
                  double precomputedMaxV = -1.0) {
    if (!opened_ || finalized_) {
      if (errOut)
        *errOut = "FhTablebaseWriter::writeSlice called on unopened/finalized writer";
      return false;
    }
    if (slices_.size() >= static_cast<size_t>(expectedSlices_)) {
      if (errOut)
        *errOut = "FhTablebaseWriter: wrote more slices than expectedSlices";
      return false;
    }
    if (lineCount >= hdr_.terminalLines) {
      if (errOut)
        *errOut = "FhTablebaseWriter: slice lineCount >= terminalLines";
      return false;
    }
    for (const auto &s : slices_) {
      if (s.lineCount == lineCount) {
        if (errOut)
          *errOut = "FhTablebaseWriter: duplicate slice lineCount " + std::to_string(lineCount);
        return false;
      }
    }
    if (!std::isfinite(emptyBoardValue)
        || (emptyBoardValue < 0.0 && emptyBoardValue != MISSING_BOARD_VALUE)) {
      if (errOut)
        *errOut = "FhTablebaseWriter: invalid emptyBoardValue";
      return false;
    }
    const size_t expectedElems = numBoards_ * static_cast<size_t>(vpb_);
    if (values.size() != expectedElems) {
      if (errOut)
        *errOut = "FhTablebaseWriter: slice values size mismatch";
      return false;
    }

    double maxV = precomputedMaxV;
    if (maxV < 0.0) {
      maxV = 0.0;
      for (size_t i = 0; i < expectedElems; ++i) {
        const double dv = static_cast<double>(values[i]);
        if (!std::isfinite(dv) || dv < 0.0) {
          if (errOut)
            *errOut = "FhTablebaseWriter: refusing non-finite or negative slice value";
          return false;
        }
        if (dv > maxV) {
          maxV = dv;
        }
      }
    } else if (!std::isfinite(maxV)) {
      if (errOut)
        *errOut = "FhTablebaseWriter: non-finite precomputedMaxV";
      return false;
    }

    float maxVf = static_cast<float>(maxV);
    if (!std::isfinite(maxVf)) {
      if (errOut)
        *errOut = "FhTablebaseWriter: slice maxValue overflows float32";
      return false;
    }
    if (maxV > 0.0 && maxVf == 0.0f) {
      maxVf = std::numeric_limits<float>::min();
    }
    const float scale = computeFhSliceScale(static_cast<double>(maxVf));
    const double invScale = (scale > 0.0f) ? (1.0 / static_cast<double>(scale)) : 0.0;

    FhSliceMeta meta{};
    meta.lineCount = lineCount;
    meta.reserved = 0U;
    meta.scale = scale;
    meta.maxValue = maxVf;
    meta.emptyBoardValue = emptyBoardValue;
    meta.dataOffset = nextSliceOffset_;

    constexpr size_t CHUNK_ELEMS = size_t{1} << 21; // 4 MB write chunk
    const size_t bufElems = std::min(expectedElems, CHUNK_ELEMS);
    if (qBuf_.size() < bufElems) {
      qBuf_.resize(bufElems);
    }
    uint64_t writeOff = nextSliceOffset_;
    size_t pos = 0;
    while (pos < expectedElems) {
      const size_t cnt = std::min(expectedElems - pos, bufElems);
      for (size_t j = 0; j < cnt; ++j) {
        qBuf_[j] = packFhValue(static_cast<double>(values[pos + j]), invScale);
      }
      const size_t chunkBytes = cnt * sizeof(uint16_t);
#ifndef _WIN32
      if (!detail::pwriteAllChecked(fd_, qBuf_.data(), chunkBytes, writeOff, errOut)) {
        return false;
      }
#else
      out_.seekp(static_cast<std::streamoff>(writeOff), std::ios::beg);
      out_.write(reinterpret_cast<const char *>(qBuf_.data()),
                 static_cast<std::streamsize>(chunkBytes));
      if (!out_.good()) {
        if (errOut)
          *errOut = "I/O error writing SRTBS001 slice payload: " + tmpPath_;
        return false;
      }
#endif
      writeOff += chunkBytes;
      pos += cnt;
    }

    nextSliceOffset_ = writeOff;
    slices_.push_back(meta);
    if (outMeta != nullptr) {
      *outMeta = meta;
    }
    return true;
  }

  // Sorts slice directory ascending by lineCount, writes final directory + "SRTBS001" header,
  // fsyncs, and atomically renames the staged file to `path`.
  bool finalize(std::string *errOut = nullptr) {
    if (!opened_ || finalized_) {
      if (errOut)
        *errOut = "FhTablebaseWriter::finalize called on unopened/already-finalized writer";
      return false;
    }
    if (slices_.size() != static_cast<size_t>(expectedSlices_)) {
      if (errOut)
        *errOut = "FhTablebaseWriter::finalize called before all expected slices were written";
      return false;
    }
    std::sort(slices_.begin(), slices_.end(),
              [](const FhSliceMeta &a, const FhSliceMeta &b) { return a.lineCount < b.lineCount; });
    hdr_.minLines = slices_.front().lineCount;
    hdr_.maxLines = slices_.back().lineCount;
    hdr_.numSlices = static_cast<uint32_t>(slices_.size());
    std::memcpy(hdr_.magic, TABLEBASE_FH_MAGIC, sizeof(TABLEBASE_FH_MAGIC));

    if (!detail::validateFhHeaderAndDir(hdr_, slices_, nextSliceOffset_, path_, errOut)) {
      return false;
    }

#ifndef _WIN32
    const bool ok =
        detail::pwriteAllChecked(fd_, slices_.data(), slices_.size() * sizeof(FhSliceMeta),
                                 hdr_.dirOffset, errOut)
        && detail::pwriteAllChecked(fd_, &hdr_, sizeof(hdr_), 0, errOut)
        && (::fsync(fd_) == 0 || ([&]() {
              if (errOut)
                *errOut = std::string("fsync failed on SRTBS001: ") + std::strerror(errno);
              return false;
            })());
    ::close(fd_);
    fd_ = -1;
    opened_ = false;
    if (!ok) {
      std::error_code ec;
      std::filesystem::remove(tmpPath_, ec);
      tmpPath_.clear();
      return false;
    }
#else
    out_.seekp(static_cast<std::streamoff>(hdr_.dirOffset), std::ios::beg);
    out_.write(reinterpret_cast<const char *>(slices_.data()),
               static_cast<std::streamsize>(slices_.size() * sizeof(FhSliceMeta)));
    out_.seekp(0, std::ios::beg);
    out_.write(reinterpret_cast<const char *>(&hdr_), sizeof(hdr_));
    out_.flush();
    const bool ok = out_.good();
    out_.close();
    opened_ = false;
    if (!ok) {
      std::error_code ec;
      std::filesystem::remove(tmpPath_, ec);
      tmpPath_.clear();
      if (errOut)
        *errOut = "I/O error finalizing SRTBS001 header/directory: " + path_;
      return false;
    }
#endif
    std::error_code ec;
    std::filesystem::rename(tmpPath_, path_, ec);
    if (ec) {
      std::error_code rmEc;
      std::filesystem::remove(tmpPath_, rmEc);
      tmpPath_.clear();
      if (errOut)
        *errOut = "Failed renaming staged SRTBS001 to " + path_ + ": " + ec.message();
      return false;
    }
    tmpPath_.clear();
    finalized_ = true;
    return true;
  }

  void abort() noexcept {
#ifndef _WIN32
    if (fd_ >= 0) {
      ::close(fd_);
      fd_ = -1;
    }
#else
    if (out_.is_open()) {
      out_.close();
    }
#endif
    if (!tmpPath_.empty()) {
      std::error_code ec;
      std::filesystem::remove(tmpPath_, ec);
      tmpPath_.clear();
    }
    opened_ = false;
    finalized_ = false;
    slices_.clear();
  }

  const std::string &stagedTempPath() const noexcept { return tmpPath_; }

private:
  std::string path_;
  std::string tmpPath_;
#ifndef _WIN32
  int fd_ = -1;
#else
  std::fstream out_;
#endif
  TablebaseHeaderFh hdr_{};
  std::vector<FhSliceMeta> slices_;
  std::vector<uint16_t> qBuf_;
  uint32_t expectedSlices_ = 0;
  size_t numBoards_ = 0;
  int vpb_ = 0;
  uint64_t nextSliceOffset_ = 0;
  bool opened_ = false;
  bool finalized_ = false;
};

// Read-only memory-mapped SRTBS001 multi-slice finite-horizon tablebase.
// Supports exact slice lookups and O(1) precomputed linear interpolation across sparse anchors.
class MappedFhDasTablebase {
public:
  static constexpr uint64_t NOT_FOUND = ~0ULL;

  MappedFhDasTablebase() = default;
  MappedFhDasTablebase(const MappedFhDasTablebase &) = delete;
  MappedFhDasTablebase &operator=(const MappedFhDasTablebase &) = delete;
  MappedFhDasTablebase(MappedFhDasTablebase &&other) noexcept { *this = std::move(other); }

  MappedFhDasTablebase &operator=(MappedFhDasTablebase &&other) noexcept {
    if (this != &other) {
      close();
      header_ = other.header_;
      dir_ = std::move(other.dir_);
      lineInterp_ = std::move(other.lineInterp_);
      base_ = other.base_;
      vpb_ = other.vpb_;
      loaded_ = other.loaded_;
#ifndef _WIN32
      mapAddr_ = other.mapAddr_;
      mapSize_ = other.mapSize_;
      other.mapAddr_ = nullptr;
      other.mapSize_ = 0;
#else
      owned_ = std::move(other.owned_);
      base_ = owned_.data();
#endif
      other.base_ = nullptr;
      other.vpb_ = 0;
      other.loaded_ = false;
      other.header_ = {};
    }
    return *this;
  }

  ~MappedFhDasTablebase() { close(); }

  bool open(const std::string &path, std::string *errOut = nullptr, bool verifyKeys = false) {
    MappedFhDasTablebase staged;
    if (!staged.openInternal(path, errOut, verifyKeys)) {
      return false;
    }
    *this = std::move(staged);
    return true;
  }

  void close() noexcept {
#ifndef _WIN32
    if (mapAddr_ != nullptr && mapSize_ > 0) {
      ::munmap(mapAddr_, mapSize_);
    }
    mapAddr_ = nullptr;
    mapSize_ = 0;
#else
    std::vector<uint8_t>().swap(owned_);
#endif
    base_ = nullptr;
    header_ = {};
    dir_.clear();
    lineInterp_.clear();
    vpb_ = 0;
    loaded_ = false;
  }

  void adviseRandom() const noexcept {
#ifndef _WIN32
    if (mapAddr_ != nullptr && mapSize_ > 0) {
      ::madvise(mapAddr_, mapSize_, MADV_RANDOM);
    }
#endif
  }

  void adviseDontNeed() const noexcept {
#ifndef _WIN32
    if (mapAddr_ != nullptr && mapSize_ > 0) {
      ::madvise(mapAddr_, mapSize_, MADV_DONTNEED);
    }
#endif
  }

  void adviseSequentialKeys() const noexcept {
#ifndef _WIN32
    if (mapAddr_ != nullptr && header_.numBoards > 0) {
      const long ps = ::sysconf(_SC_PAGESIZE);
      if (ps <= 0)
        return;
      const uint64_t page = static_cast<uint64_t>(ps);
      const uint64_t start = (header_.keysOffset / page) * page;
      const uint64_t end =
          std::min<uint64_t>(static_cast<uint64_t>(mapSize_),
                             header_.keysOffset + header_.numBoards * sizeof(BoardKey));
      if (end > start) {
        ::madvise(static_cast<uint8_t *>(mapAddr_) + start, static_cast<size_t>(end - start),
                  MADV_SEQUENTIAL);
      }
    }
#endif
  }

  // Releases interior pages of the keys region after FlatBoardIndex has been built, leaving
  // header/directory and first slice pages untouched.
  void adviseDontNeedKeys() const noexcept {
#ifndef _WIN32
    if (mapAddr_ != nullptr && header_.numBoards > 0) {
      const long ps = ::sysconf(_SC_PAGESIZE);
      if (ps <= 0)
        return;
      const uint64_t page = static_cast<uint64_t>(ps);
      const uint64_t start = ((header_.keysOffset + page - 1ULL) / page) * page;
      const uint64_t end =
          ((header_.keysOffset + header_.numBoards * sizeof(BoardKey)) / page) * page;
      if (end > start && end <= static_cast<uint64_t>(mapSize_)) {
        ::madvise(static_cast<uint8_t *>(mapAddr_) + start, static_cast<size_t>(end - start),
                  MADV_DONTNEED);
      }
    }
#endif
  }

  // Releases interior pages of an exact slice's payload by directory index.
  void adviseSliceIdxDontNeed(int sIdx) const noexcept {
#ifndef _WIN32
    if (mapAddr_ == nullptr
        || sIdx < 0
        || sIdx >= static_cast<int>(dir_.size())
        || header_.numBoards == 0) {
      return;
    }
    const long ps = ::sysconf(_SC_PAGESIZE);
    if (ps <= 0) {
      return;
    }
    const uint64_t page = static_cast<uint64_t>(ps);
    const uint64_t sliceBytes = header_.numBoards * static_cast<uint64_t>(vpb_) * sizeof(uint16_t);
    const uint64_t off = dir_[static_cast<size_t>(sIdx)].dataOffset;
    const uint64_t start = ((off + page - 1ULL) / page) * page;
    const uint64_t end = ((off + sliceBytes) / page) * page;
    if (end > start && end <= static_cast<uint64_t>(mapSize_)) {
      ::madvise(static_cast<uint8_t *>(mapAddr_) + start, static_cast<size_t>(end - start),
                MADV_DONTNEED);
    }
#else
    (void)sIdx;
#endif
  }

  // Releases interior pages of an exact slice's payload (used during lockstep-band sweeps).
  void adviseSliceDontNeed(int lineCount) const noexcept {
    adviseSliceIdxDontNeed(exactSliceIndex(lineCount));
  }

  // Releases exact slices that are no longer needed for any lookup at `line >= nextMinLine`
  // (sparse-anchor safe: keeps an anchor slice resident while higher lines still interpolate it).
  void adviseSlicesDontNeedBefore(int prevBandStart, int nextMinLine) const noexcept {
    if (!loaded_) {
      return;
    }
    for (int s = 0; s < static_cast<int>(dir_.size()); ++s) {
      const int l = static_cast<int>(dir_[static_cast<size_t>(s)].lineCount);
      if (l >= nextMinLine) {
        break;
      }
      const bool nextStillNeeds =
          (s + 1 < static_cast<int>(dir_.size()))
          && (static_cast<int>(dir_[static_cast<size_t>(s + 1)].lineCount) > nextMinLine);
      if (nextStillNeeds) {
        continue;
      }
      const bool wasAlreadyEvicted =
          (l < prevBandStart)
          && (s + 1 == static_cast<int>(dir_.size())
              || static_cast<int>(dir_[static_cast<size_t>(s + 1)].lineCount) <= prevBandStart);
      if (!wasAlreadyEvicted) {
        adviseSliceIdxDontNeed(s);
      }
    }
  }

  // Prefetches the exact slice(s) required for `lineCount` via MADV_WILLNEED so lockstep-band
  // sweeps stream sequential NVMe reads instead of incurring synchronous 16 KB major page faults.
  void adviseSliceWillNeed(int lineCount) const noexcept {
#ifndef _WIN32
    if (!loaded_ || mapAddr_ == nullptr || !hasLineCount(lineCount) || header_.numBoards == 0) {
      return;
    }
    const long ps = ::sysconf(_SC_PAGESIZE);
    if (ps <= 0) {
      return;
    }
    const uint64_t page = static_cast<uint64_t>(ps);
    const uint64_t sliceBytes = header_.numBoards * static_cast<uint64_t>(vpb_) * sizeof(uint16_t);
    auto prefetchIdx = [&](int sIdx) {
      if (sIdx < 0 || sIdx >= static_cast<int>(dir_.size())) {
        return;
      }
      const uint64_t off = dir_[static_cast<size_t>(sIdx)].dataOffset;
      const uint64_t start = (off / page) * page;
      const uint64_t end = std::min<uint64_t>(static_cast<uint64_t>(mapSize_), off + sliceBytes);
      if (end > start) {
        ::madvise(static_cast<uint8_t *>(mapAddr_) + start, static_cast<size_t>(end - start),
                  MADV_WILLNEED);
      }
    };
    const LineInterpEntry &e = lineInterp_[static_cast<size_t>(lineCount - minLines())];
    prefetchIdx(e.loIdx);
    if (e.hiIdx != e.loIdx) {
      prefetchIdx(e.hiIdx);
    }
#else
    (void)lineCount;
#endif
  }

  // Prefetches every unique anchor slice covering `[loLine .. hiLine]` exactly once (safe on both
  // dense and sparse-anchor tablebases without duplicate MADV_WILLNEED kernel VM walks).
  void adviseLineRangeWillNeed(int loLine, int hiLine) const noexcept {
#ifndef _WIN32
    if (!loaded_ || mapAddr_ == nullptr || header_.numBoards == 0) {
      return;
    }
    const int lo = std::max(loLine, minLines());
    const int hi = std::min(hiLine, maxLines());
    if (lo > hi) {
      return;
    }
    const long ps = ::sysconf(_SC_PAGESIZE);
    if (ps <= 0) {
      return;
    }
    const uint64_t page = static_cast<uint64_t>(ps);
    const uint64_t sliceBytes = header_.numBoards * static_cast<uint64_t>(vpb_) * sizeof(uint16_t);
    const int sLo = lineInterp_[static_cast<size_t>(lo - minLines())].loIdx;
    const int sHi = lineInterp_[static_cast<size_t>(hi - minLines())].hiIdx;
    for (int s = std::max(0, sLo); s <= std::min(static_cast<int>(dir_.size()) - 1, sHi); ++s) {
      const uint64_t off = dir_[static_cast<size_t>(s)].dataOffset;
      const uint64_t start = (off / page) * page;
      const uint64_t end = std::min<uint64_t>(static_cast<uint64_t>(mapSize_), off + sliceBytes);
      if (end > start) {
        ::madvise(static_cast<uint8_t *>(mapAddr_) + start, static_cast<size_t>(end - start),
                  MADV_WILLNEED);
      }
    }
#else
    (void)loLine;
    (void)hiLine;
#endif
  }

  // Releases every unique anchor slice covering `[loLine .. hiLine]` (including bracketing anchors
  // on sparse-anchor tables) after a bounded lookup phase finishes.
  void adviseLineRangeDontNeed(int loLine, int hiLine) const noexcept {
    if (!loaded_ || header_.numBoards == 0) {
      return;
    }
    const int lo = std::max(loLine, minLines());
    const int hi = std::min(hiLine, maxLines());
    if (lo > hi) {
      return;
    }
    const int sLo = lineInterp_[static_cast<size_t>(lo - minLines())].loIdx;
    const int sHi = lineInterp_[static_cast<size_t>(hi - minLines())].hiIdx;
    for (int s = std::max(0, sLo); s <= std::min(static_cast<int>(dir_.size()) - 1, sHi); ++s) {
      adviseSliceIdxDontNeed(s);
    }
  }

  bool isLoaded() const noexcept { return loaded_; }
  const TablebaseHeaderFh &header() const noexcept { return header_; }
  uint64_t size() const noexcept { return loaded_ ? header_.numBoards : 0; }
  int numDasBuckets() const noexcept { return static_cast<int>(header_.numDasBuckets); }
  int valuesPerBoard() const noexcept { return vpb_; }
  int levelBand() const noexcept { return static_cast<int>(header_.levelBand); }
  int gravity() const noexcept { return getGravity20(levelBand()); }
  int minLines() const noexcept { return static_cast<int>(header_.minLines); }
  int maxLines() const noexcept { return static_cast<int>(header_.maxLines); }
  int terminalLines() const noexcept { return static_cast<int>(header_.terminalLines); }
  int numSlices() const noexcept { return static_cast<int>(dir_.size()); }
  const std::vector<FhSliceMeta> &slices() const noexcept { return dir_; }
  RngMode rngMode() const noexcept {
    return (header_.rngMode == 1U) ? RngMode::Nes : RngMode::Uniform;
  }

  bool hasLineCount(int lineCount) const noexcept {
    return loaded_ && lineCount >= minLines() && lineCount <= maxLines();
  }

  bool hasExactSlice(int lineCount) const noexcept {
    if (!hasLineCount(lineCount)) {
      return false;
    }
    const LineInterpEntry &e = lineInterp_[static_cast<size_t>(lineCount - minLines())];
    return e.loIdx == e.hiIdx;
  }

  int exactSliceIndex(int lineCount) const noexcept {
    if (!hasLineCount(lineCount)) {
      return -1;
    }
    const LineInterpEntry &e = lineInterp_[static_cast<size_t>(lineCount - minLines())];
    return (e.loIdx == e.hiIdx) ? e.loIdx : -1;
  }

  BoardKey keyAt(uint64_t idx) const noexcept {
    assert(loaded_ && idx < header_.numBoards);
    BoardKey k;
    std::memcpy(&k, base_ + header_.keysOffset + idx * sizeof(BoardKey), sizeof(k));
    return k;
  }

  void decodeSliceRowAt(int sliceIdx, uint64_t boardIdx, float *outRow) const noexcept {
    assert(loaded_ && sliceIdx >= 0 && sliceIdx < static_cast<int>(dir_.size()));
    assert(boardIdx < header_.numBoards);
    const FhSliceMeta &m = dir_[static_cast<size_t>(sliceIdx)];
    const uint64_t off = m.dataOffset + boardIdx * static_cast<uint64_t>(vpb_) * sizeof(uint16_t);
    uint16_t raw[MAX_RT_VALUES_PER_BOARD];
    std::memcpy(raw, base_ + off, static_cast<size_t>(vpb_) * sizeof(uint16_t));
    const float sc = m.scale;
    for (int v = 0; v < vpb_; ++v) {
      outRow[v] = unpackFhValue(raw[v], sc);
    }
  }

  // Decodes values for `boardIdx` at `lineCount` (exact when stored, or O(1) linearly interpolated
  // between bracketing anchor slices when minLines <= lineCount <= maxLines).
  bool decodeRowForLine(int lineCount, uint64_t boardIdx, float *outRow) const noexcept {
    if (!hasLineCount(lineCount) || boardIdx >= header_.numBoards) {
      return false;
    }
    const LineInterpEntry &e = lineInterp_[static_cast<size_t>(lineCount - minLines())];
    if (e.loIdx == e.hiIdx) {
      decodeSliceRowAt(e.loIdx, boardIdx, outRow);
      return true;
    }
    float rowLo[MAX_RT_VALUES_PER_BOARD];
    float rowHi[MAX_RT_VALUES_PER_BOARD];
    decodeSliceRowAt(e.loIdx, boardIdx, rowLo);
    decodeSliceRowAt(e.hiIdx, boardIdx, rowHi);
    const float wLo = static_cast<float>(e.wLo);
    const float wHi = static_cast<float>(e.wHi);
    for (int v = 0; v < vpb_; ++v) {
      outRow[v] = wLo * rowLo[v] + wHi * rowHi[v];
    }
    return true;
  }

  // Exact or anchor-interpolated upper bound on slice values at `lineCount`.
  double maxValueBoundAt(int lineCount) const noexcept {
    if (!loaded_ || lineCount >= terminalLines() || !hasLineCount(lineCount)) {
      return 0.0;
    }
    const LineInterpEntry &e = lineInterp_[static_cast<size_t>(lineCount - minLines())];
    if (e.loIdx == e.hiIdx) {
      return static_cast<double>(dir_[static_cast<size_t>(e.loIdx)].maxValue);
    }
    return static_cast<double>(e.wLo)
               * static_cast<double>(dir_[static_cast<size_t>(e.loIdx)].maxValue)
           + static_cast<double>(e.wHi)
                 * static_cast<double>(dir_[static_cast<size_t>(e.hiIdx)].maxValue);
  }

  // Returns exact or anchor-interpolated E[V(0, full, lineCount)] (0.0 for lineCount >= terminal,
  // MISSING_BOARD_VALUE if outside [minLines, maxLines] or missing in directory).
  double emptyBoardValueAt(int lineCount) const noexcept {
    if (!loaded_) {
      return MISSING_BOARD_VALUE;
    }
    if (lineCount >= terminalLines()) {
      return 0.0;
    }
    if (!hasLineCount(lineCount)) {
      return MISSING_BOARD_VALUE;
    }
    const LineInterpEntry &e = lineInterp_[static_cast<size_t>(lineCount - minLines())];
    if (e.loIdx == e.hiIdx) {
      return dir_[static_cast<size_t>(e.loIdx)].emptyBoardValue;
    }
    const double vLo = dir_[static_cast<size_t>(e.loIdx)].emptyBoardValue;
    const double vHi = dir_[static_cast<size_t>(e.hiIdx)].emptyBoardValue;
    if (vLo == MISSING_BOARD_VALUE || vHi == MISSING_BOARD_VALUE) {
      return MISSING_BOARD_VALUE;
    }
    return static_cast<double>(e.wLo) * vLo + static_cast<double>(e.wHi) * vHi;
  }

  uint64_t findIndex(BoardKey target) const noexcept {
    if (!loaded_ || header_.numBoards == 0) {
      return NOT_FOUND;
    }
    uint64_t lo = 0;
    uint64_t hi = header_.numBoards;
    while (lo < hi) {
      const uint64_t mid = lo + ((hi - lo) >> 1);
      const BoardKey midKey = keyAt(mid);
      if (midKey < target) {
        lo = mid + 1;
      } else if (midKey > target) {
        hi = mid;
      } else {
        return mid;
      }
    }
    return NOT_FOUND;
  }

  bool contains(BoardKey key) const noexcept { return findIndex(key) != NOT_FOUND; }

  bool lookupSlice(int lineCount, BoardKey key, float *outRow) const noexcept {
    if (!hasLineCount(lineCount)) {
      return false;
    }
    const uint64_t idx = findIndex(key);
    if (idx == NOT_FOUND) {
      return false;
    }
    return decodeRowForLine(lineCount, idx, outRow);
  }

private:
  struct LineInterpEntry {
    int loIdx = 0;
    int hiIdx = 0;
    double wLo = 1.0;
    double wHi = 0.0;
  };

  TablebaseHeaderFh header_{};
  std::vector<FhSliceMeta> dir_;
  std::vector<LineInterpEntry> lineInterp_;
  const uint8_t *base_ = nullptr;
  int vpb_ = 0;
  bool loaded_ = false;
#ifndef _WIN32
  void *mapAddr_ = nullptr;
  size_t mapSize_ = 0;
#else
  std::vector<uint8_t> owned_;
#endif

  bool openInternal(const std::string &path, std::string *errOut, bool verifyKeys) {
#ifndef _WIN32
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
      if (errOut)
        *errOut = "Failed to open SRTBS001 file: " + path;
      return false;
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(TablebaseHeaderFh))) {
      ::close(fd);
      if (errOut)
        *errOut = "SRTBS001 file too small or unreadable: " + path;
      return false;
    }
    const uint64_t fileSize = static_cast<uint64_t>(st.st_size);
    if (fileSize > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
      ::close(fd);
      if (errOut)
        *errOut = "SRTBS001 file exceeds addressable size_t";
      return false;
    }
    void *mapped = ::mmap(nullptr, static_cast<size_t>(fileSize), PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (mapped == MAP_FAILED) {
      if (errOut)
        *errOut = "mmap failed for SRTBS001 file: " + path;
      return false;
    }
    mapAddr_ = mapped;
    mapSize_ = static_cast<size_t>(fileSize);
    base_ = static_cast<const uint8_t *>(mapped);
#else
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) {
      if (errOut)
        *errOut = "Failed to open SRTBS001 file: " + path;
      return false;
    }
    const std::streamoff endPos = in.tellg();
    if (endPos < static_cast<std::streamoff>(sizeof(TablebaseHeaderFh))) {
      if (errOut)
        *errOut = "SRTBS001 file smaller than header: " + path;
      return false;
    }
    const uint64_t fileSize = static_cast<uint64_t>(endPos);
    in.seekg(0, std::ios::beg);
    owned_.resize(static_cast<size_t>(fileSize));
    in.read(reinterpret_cast<char *>(owned_.data()), static_cast<std::streamsize>(fileSize));
    if (!in.good()) {
      if (errOut)
        *errOut = "Failed reading SRTBS001 file: " + path;
      close();
      return false;
    }
    base_ = owned_.data();
#endif
    std::memcpy(&header_, base_, sizeof(header_));
    if (std::memcmp(header_.magic, TABLEBASE_FH_MAGIC, sizeof(TABLEBASE_FH_MAGIC)) != 0) {
      if (errOut)
        *errOut = "Invalid SRTBS001 magic: " + path;
      close();
      return false;
    }
    if (header_.numSlices == 0U
        || header_.numSlices > static_cast<uint32_t>(FH_MAX_SUPPORTED_LINES)) {
      if (errOut)
        *errOut = "Invalid numSlices in SRTBS001: " + path;
      close();
      return false;
    }
    const uint64_t dirBytes = static_cast<uint64_t>(header_.numSlices) * sizeof(FhSliceMeta);
    if (header_.dirOffset < sizeof(TablebaseHeaderFh)
        || !detail::rangeFitsInFile(header_.dirOffset, dirBytes, fileSize)) {
      if (errOut)
        *errOut = "Slice directory out of bounds in SRTBS001: " + path;
      close();
      return false;
    }
    dir_.resize(static_cast<size_t>(header_.numSlices));
    std::memcpy(dir_.data(), base_ + header_.dirOffset, static_cast<size_t>(dirBytes));
    if (!detail::validateFhHeaderAndDir(header_, dir_, fileSize, path, errOut)) {
      close();
      return false;
    }

    // Precompute O(1) exact / linear-interpolation weights for every L in [minLines..maxLines].
    const size_t span = static_cast<size_t>(header_.maxLines - header_.minLines) + 1;
    lineInterp_.resize(span);
    size_t sIdx = 0;
    for (uint32_t l = header_.minLines; l <= header_.maxLines; ++l) {
      while (sIdx + 1 < dir_.size() && dir_[sIdx + 1].lineCount <= l) {
        ++sIdx;
      }
      LineInterpEntry e{};
      if (dir_[sIdx].lineCount == l) {
        e.loIdx = static_cast<int>(sIdx);
        e.hiIdx = static_cast<int>(sIdx);
        e.wLo = 1.0;
        e.wHi = 0.0;
      } else {
        assert(sIdx + 1 < dir_.size() && dir_[sIdx].lineCount < l && l < dir_[sIdx + 1].lineCount);
        const double lLo = static_cast<double>(dir_[sIdx].lineCount);
        const double lHi = static_cast<double>(dir_[sIdx + 1].lineCount);
        e.loIdx = static_cast<int>(sIdx);
        e.hiIdx = static_cast<int>(sIdx + 1);
        e.wHi = (static_cast<double>(l) - lLo) / (lHi - lLo);
        e.wLo = 1.0 - e.wHi;
      }
      lineInterp_[static_cast<size_t>(l - header_.minLines)] = e;
    }
    vpb_ = NUM_PIECES * static_cast<int>(header_.numDasBuckets);
    loaded_ = true;

    if (verifyKeys) {
      BoardKey prev = EMPTY_BOARD_KEY;
      for (uint64_t i = 0; i < header_.numBoards; ++i) {
        const BoardKey k = keyAt(i);
        if (!isValidBoardKey(k)) {
          if (errOut)
            *errOut = "Corrupt key in SRTBS001 at index " + std::to_string(i);
          close();
          return false;
        }
        if (i > 0 && k <= prev) {
          if (errOut)
            *errOut = "Unsorted or duplicate key in SRTBS001 at index " + std::to_string(i);
          close();
          return false;
        }
        prev = k;
      }
    }
    return true;
  }
};

// O(1) FlatBoardIndex over a memory-mapped SRTBS001 file.
// Validates keys and builds the hash index in one pass (~32.8 B/board), then releases key pages
// from the mmap while reading quantized slice values directly on demand.
class IndexedFhDasTablebase {
public:
  bool buildFromMapped(MappedFhDasTablebase &&mapped, std::string *errOut = nullptr) {
    if (!mapped.isLoaded()) {
      if (errOut)
        *errOut = "Cannot index unloaded MappedFhDasTablebase";
      return false;
    }
    const uint64_t n64 = mapped.size();
    if (n64 >= static_cast<uint64_t>(INVALID_BOARD_ID)) {
      if (errOut)
        *errOut = "IndexedFhDasTablebase board count exceeds uint32_t ID range";
      return false;
    }
    const size_t n = static_cast<size_t>(n64);
    FlatBoardIndex stagedIndex;
    if (!stagedIndex.beginBuild(n, errOut)) {
      return false;
    }
    mapped.adviseSequentialKeys();
    BoardKey prevKey = EMPTY_BOARD_KEY;
    for (size_t i = 0; i < n; ++i) {
      const BoardKey k = mapped.keyAt(static_cast<uint64_t>(i));
      if (!isValidBoardKey(k)) {
        if (errOut)
          *errOut = "Corrupt key in SRTBS001 at index " + std::to_string(i);
        return false;
      }
      if (i > 0 && k <= prevKey) {
        if (errOut)
          *errOut = "Unsorted or duplicate key in SRTBS001 at index " + std::to_string(i);
        return false;
      }
      prevKey = k;
      if (!stagedIndex.insertBuiltKey(k, static_cast<uint32_t>(i), errOut)) {
        return false;
      }
    }
    mapped.adviseDontNeedKeys();
    mapped.adviseRandom();
    index_ = std::move(stagedIndex);
    mapped_ = std::move(mapped);
    return true;
  }

  bool open(const std::string &path, std::string *errOut = nullptr) {
    MappedFhDasTablebase mapped;
    if (!mapped.open(path, errOut, /*verifyKeys=*/false)) {
      return false;
    }
    return buildFromMapped(std::move(mapped), errOut);
  }

  void clear() noexcept {
    index_.clear();
    mapped_.close();
  }

  bool isLoaded() const noexcept { return mapped_.isLoaded(); }
  uint64_t size() const noexcept { return mapped_.size(); }
  const TablebaseHeaderFh &header() const noexcept { return mapped_.header(); }
  int numDasBuckets() const noexcept { return mapped_.numDasBuckets(); }
  int valuesPerBoard() const noexcept { return mapped_.valuesPerBoard(); }
  int levelBand() const noexcept { return mapped_.levelBand(); }
  int gravity() const noexcept { return mapped_.gravity(); }
  int minLines() const noexcept { return mapped_.minLines(); }
  int maxLines() const noexcept { return mapped_.maxLines(); }
  int terminalLines() const noexcept { return mapped_.terminalLines(); }
  int numSlices() const noexcept { return mapped_.numSlices(); }
  const std::vector<FhSliceMeta> &slices() const noexcept { return mapped_.slices(); }
  RngMode rngMode() const noexcept { return mapped_.rngMode(); }
  bool hasLineCount(int lineCount) const noexcept { return mapped_.hasLineCount(lineCount); }
  bool hasExactSlice(int lineCount) const noexcept { return mapped_.hasExactSlice(lineCount); }
  double maxValueBoundAt(int lineCount) const noexcept {
    return mapped_.maxValueBoundAt(lineCount);
  }
  double emptyBoardValueAt(int lineCount) const noexcept {
    return mapped_.emptyBoardValueAt(lineCount);
  }
  void adviseSliceDontNeed(int lineCount) const noexcept { mapped_.adviseSliceDontNeed(lineCount); }
  void adviseSlicesDontNeedBefore(int prevBandStart, int nextMinLine) const noexcept {
    mapped_.adviseSlicesDontNeedBefore(prevBandStart, nextMinLine);
  }
  void adviseSliceWillNeed(int lineCount) const noexcept { mapped_.adviseSliceWillNeed(lineCount); }
  void adviseLineRangeWillNeed(int loLine, int hiLine) const noexcept {
    mapped_.adviseLineRangeWillNeed(loLine, hiLine);
  }
  void adviseLineRangeDontNeed(int loLine, int hiLine) const noexcept {
    mapped_.adviseLineRangeDontNeed(loLine, hiLine);
  }

  bool contains(BoardKey key) const noexcept {
    return mapped_.isLoaded() && index_.find(key) != INVALID_BOARD_ID;
  }

  void adviseSequentialKeys() const noexcept { mapped_.adviseSequentialKeys(); }
  void adviseDontNeedKeys() const noexcept { mapped_.adviseDontNeedKeys(); }

  BoardKey keyAt(uint64_t idx) const noexcept { return mapped_.keyAt(idx); }

  bool decodeRowForLine(int lineCount, uint64_t boardIdx, float *outRow) const noexcept {
    return mapped_.decodeRowForLine(lineCount, boardIdx, outRow);
  }

  const FlatBoardIndex &flatIndex() const noexcept { return index_; }

  bool lookupSlice(int lineCount, BoardKey key, float *outRow) const noexcept {
    if (!mapped_.hasLineCount(lineCount)) {
      return false;
    }
    const uint32_t id = index_.find(key);
    if (id == INVALID_BOARD_ID) {
      return false;
    }
    return mapped_.decodeRowForLine(lineCount, static_cast<uint64_t>(id), outRow);
  }

private:
  FlatBoardIndex index_;
  MappedFhDasTablebase mapped_;
};

} // namespace das

#endif // DAS_TABLEBASE_TABLEBASE_FH_20ROW_HPP
