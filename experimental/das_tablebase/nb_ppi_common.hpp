#pragma once

// Shared helpers for Next-Box stationary (SRTBV003 + SRNNV001) Playout Policy Iteration
// (PPI) labeling, training, and Stratified Frontier Alignment Auditing.

#include "board_key.hpp"
#include "cli_utils_20row.hpp"
#include "core_20row.hpp"
#include "dig_benchmark_dataset_20row.hpp"
#include "nnue_20row.hpp"
#include "solver_20row.hpp"
#include "tablebase_io_20row.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace das {
namespace nb_ppi {

using Clock = std::chrono::steady_clock;

inline double secSince(Clock::time_point t0) noexcept {
  return std::chrono::duration<double>(Clock::now() - t0).count();
}

inline int boardHeight(const Board20 &b) noexcept {
  return (b.topNonEmptyRow < BOARD_ROWS) ? (BOARD_ROWS - static_cast<int>(b.topNonEmptyRow)) : 0;
}

inline void stripTrailingCR(std::string &s) noexcept {
  if (!s.empty() && s.back() == '\r') {
    s.pop_back();
  }
}

inline bool parseHexBoardKey(const std::string &hex, BoardKey &out) noexcept {
  if (hex.size() != 32) {
    return false;
  }
  uint64_t lo = 0;
  uint64_t hi = 0;
  for (int i = 0; i < 32; ++i) {
    const unsigned char c = static_cast<unsigned char>(hex[static_cast<size_t>(i)]);
    if (!std::isxdigit(c)) {
      return false;
    }
    const uint64_t v =
        static_cast<uint64_t>(std::isdigit(c) ? (c - '0') : (std::tolower(c) - 'a' + 10));
    if (i < 16) {
      lo = (lo << 4) | v;
    } else {
      hi = (hi << 4) | v;
    }
  }
  out.lo = lo;
  out.hi = hi;
  return true;
}

inline std::string formatHexBoardKey(BoardKey k) {
  char buf[33];
  std::snprintf(buf, sizeof(buf), "%016llx%016llx", static_cast<unsigned long long>(k.lo),
                static_cast<unsigned long long>(k.hi));
  return std::string(buf, 32);
}

// Parses either a 32-char hex BoardKey (<= 9 holes) or a 50-char hex RawBoard25 (any board)
// into validated 20-row bitmasks.
inline bool parseHexBoardToRows(const std::string &hex, uint16_t outRows[BOARD_ROWS]) noexcept {
  if (hex.size() == 32) {
    BoardKey k{};
    return parseHexBoardKey(hex, k) && decodeAndValidateBoardKey(k, outRows);
  }
  if (hex.size() == 50) {
    RawBoard25 rb{};
    return parseHexRawBoard25(hex, rb) && decodeAndValidateRawBoard25(rb, outRows);
  }
  return false;
}

// Percent-escapes control/tab/space/% characters so file paths safely round-trip inside
// tab-delimited provenance headers.
inline std::string escapeProvenanceValue(const std::string &s) {
  std::string out;
  out.reserve(s.size());
  for (unsigned char c : s) {
    if (c == '%' || c == '\t' || c == '\n' || c == '\r' || c == ' ') {
      char buf[4];
      std::snprintf(buf, sizeof(buf), "%%%02X", static_cast<unsigned>(c));
      out += buf;
    } else {
      out.push_back(static_cast<char>(c));
    }
  }
  return out;
}

template <typename IntT>
inline bool parseFlagInt(std::string_view val, const char *flagName, IntT minVal, IntT maxVal,
                         IntT &out) {
  IntT tmp = 0;
  if (!cli::parseStrictInt(val, tmp) || tmp < minVal || tmp > maxVal) {
    if constexpr (std::is_unsigned_v<IntT>) {
      fprintf(stderr, "Error: invalid %s '%.*s' (expected unsigned integer in [%llu, %llu])\n",
              flagName, static_cast<int>(val.size()), val.data(),
              static_cast<unsigned long long>(minVal), static_cast<unsigned long long>(maxVal));
    } else {
      fprintf(stderr, "Error: invalid %s '%.*s' (expected integer in [%lld, %lld])\n", flagName,
              static_cast<int>(val.size()), val.data(), static_cast<long long>(minVal),
              static_cast<long long>(maxVal));
    }
    return false;
  }
  out = tmp;
  return true;
}

inline bool parseFlagDouble(std::string_view val, const char *flagName, double minVal,
                            double maxVal, bool strictMin, double &out) {
  double tmp = 0.0;
  if (!cli::parseStrictDouble(val, tmp)
      || !std::isfinite(tmp)
      || (strictMin ? !(tmp > minVal) : !(tmp >= minVal))
      || !(tmp <= maxVal)) {
    fprintf(stderr, "Error: invalid %s '%.*s' (expected finite value in %c%.6g, %.6g])\n", flagName,
            static_cast<int>(val.size()), val.data(), strictMin ? '(' : '[', minVal, maxVal);
    return false;
  }
  out = tmp;
  return true;
}

inline bool ensureParentDirAndWritable(const std::string &path, std::string *errOut = nullptr) {
  std::error_code ec;
  const std::filesystem::path p(path);
  if (p.has_parent_path() && !p.parent_path().empty()) {
    std::filesystem::create_directories(p.parent_path(), ec);
    if (ec) {
      if (errOut) {
        *errOut = "Cannot create directory for " + path + ": " + ec.message();
      }
      return false;
    }
  }
  const std::string probePath = path + ".writecheck.tmp";
  {
    std::ofstream probe(probePath, std::ios::binary | std::ios::trunc);
    if (!probe.is_open()) {
      if (errOut) {
        *errOut = "Output path is not writable: " + path;
      }
      return false;
    }
    probe.close();
    if (!probe) {
      std::remove(probePath.c_str());
      if (errOut) {
        *errOut = "Output path close failed: " + path;
      }
      return false;
    }
  }
  std::remove(probePath.c_str());
  return true;
}

inline bool atomicWriteFile(const std::string &path,
                            const std::function<bool(std::ofstream &)> &writer) {
  std::error_code ec;
  const std::filesystem::path p(path);
  if (p.has_parent_path() && !p.parent_path().empty()) {
    std::filesystem::create_directories(p.parent_path(), ec);
    if (ec) {
      return false;
    }
  }
  const std::string tmpPath = path + ".tmp";
  {
    std::ofstream out(tmpPath, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) {
      return false;
    }
    if (!writer(out) || !out.good()) {
      out.close();
      std::remove(tmpPath.c_str());
      return false;
    }
    out.flush();
    out.close();
    if (!out) {
      std::remove(tmpPath.c_str());
      return false;
    }
  }
  if (std::rename(tmpPath.c_str(), path.c_str()) != 0) {
    std::remove(tmpPath.c_str());
    return false;
  }
  return true;
}

struct Provenance {
  bool valid = false;
  std::string kind;
  std::string mode;
  int level = -1;
  InputSpeed speed = InputSpeed::Hz30;
  bool hasSpeed = false;
  RngMode rng = RngMode::Nes;
  bool hasRng = false;
  double gamma = -1.0;
  DiscountMode disc = DiscountMode::PerLine;
  bool hasDisc = false;
};

inline bool writeProvenanceLine(std::ofstream &out, const char *kind, int level, InputSpeed speed,
                                RngMode rng, double gamma, DiscountMode disc, int targetLines,
                                double margin, uint64_t seed, const std::string &tbPath,
                                const std::string &nnPath) {
  char gbuf[32];
  std::snprintf(gbuf, sizeof(gbuf), "%.17g", gamma);
  char mbuf[32];
  std::snprintf(mbuf, sizeof(mbuf), "%.17g", margin);
  out
      << "#\tkind="
      << kind
      << "\tmode=nb\tlevel="
      << level
      << "\tspeed="
      << (speed == InputSpeed::Hz30 ? "30hz" : "10hz")
      << "\trng="
      << (rng == RngMode::Nes ? "nes" : "uniform")
      << "\tgamma="
      << gbuf
      << "\tdisc="
      << (disc == DiscountMode::PerLine ? "line" : "piece")
      << "\ttargetLines="
      << targetLines
      << "\tmargin="
      << mbuf
      << "\tseed="
      << seed
      << "\ttb="
      << escapeProvenanceValue(tbPath)
      << "\tnn="
      << escapeProvenanceValue(nnPath)
      << "\n";
  return out.good();
}

inline bool parseProvenanceLine(const std::string &rawLine, const char *expectedKind,
                                Provenance &p) {
  std::string line = rawLine;
  stripTrailingCR(line);
  std::istringstream ss(line);
  std::string tok;
  while (std::getline(ss, tok, '\t')) {
    if (tok.empty() || tok == "#") {
      continue;
    }
    const size_t eq = tok.find('=');
    if (eq == std::string::npos) {
      continue;
    }
    const std::string_view k(tok.data(), eq);
    const std::string_view v(tok.data() + eq + 1, tok.size() - eq - 1);
    if (k == "kind") {
      p.kind = std::string(v);
    } else if (k == "mode") {
      p.mode = std::string(v);
    } else if (k == "level") {
      int lv = -1;
      if (cli::parseStrictInt(v, lv)) {
        p.level = lv;
      }
    } else if (k == "speed") {
      if (v == "30hz") {
        p.speed = InputSpeed::Hz30;
        p.hasSpeed = true;
      } else if (v == "10hz") {
        p.speed = InputSpeed::Hz10;
        p.hasSpeed = true;
      }
    } else if (k == "rng") {
      if (v == "nes") {
        p.rng = RngMode::Nes;
        p.hasRng = true;
      } else if (v == "uniform") {
        p.rng = RngMode::Uniform;
        p.hasRng = true;
      }
    } else if (k == "gamma") {
      double g = -1.0;
      if (cli::parseStrictDouble(v, g) && std::isfinite(g) && g > 0.0 && g <= 1.0) {
        p.gamma = g;
      }
    } else if (k == "disc") {
      if (v == "line") {
        p.disc = DiscountMode::PerLine;
        p.hasDisc = true;
      } else if (v == "piece") {
        p.disc = DiscountMode::PerPiece;
        p.hasDisc = true;
      }
    }
  }
  const bool kindOk = (expectedKind == nullptr) || (p.kind == expectedKind);
  p.valid = kindOk
            && (p.mode == "nb")
            && (p.level == 18 || p.level == 19)
            && p.hasSpeed
            && p.hasRng
            && p.hasDisc
            && std::isfinite(p.gamma)
            && p.gamma > 0.0
            && p.gamma <= 1.0;
  return p.valid;
}

inline double expectedStationaryRow(const double row[NUM_PIECES], RngMode rngMode) noexcept {
  double acc = 0.0;
  for (int p = 0; p < NUM_PIECES; ++p) {
    const double w = (rngMode == RngMode::Nes) ? (static_cast<double>(NES_STATIONARY_NUM[p])
                                                  / static_cast<double>(NES_STATIONARY_DENOM))
                                               : (1.0 / static_cast<double>(NUM_PIECES));
    acc += w * row[p];
  }
  return acc;
}

inline double evalNnPiece(const TinyDasNet &nn, const uint16_t rows[BOARD_ROWS], int pieceIdx,
                          int gravity) noexcept {
  float feat[NN_MAX_INPUT_DIM];
  extractNnFeatures20(rows, nn.featureVersion, feat, gravity, nullptr, nn.inputSpeed);
  return static_cast<double>(nn.forwardFeaturesPiece(feat, pieceIdx));
}

inline void evalNnRow(const TinyDasNet &nn, const uint16_t rows[BOARD_ROWS], int gravity,
                      float out[NUM_PIECES]) noexcept {
  float feat[NN_MAX_INPUT_DIM];
  extractNnFeatures20(rows, nn.featureVersion, feat, gravity, nullptr, nn.inputSpeed);
  nn.forwardFeatures(feat, out);
}

inline double evalNnExpected(const TinyDasNet &nn, const uint16_t rows[BOARD_ROWS], int gravity,
                             RngMode rngMode) noexcept {
  float out[NUM_PIECES];
  evalNnRow(nn, rows, gravity, out);
  double drow[NUM_PIECES];
  for (int p = 0; p < NUM_PIECES; ++p) {
    drow[p] = static_cast<double>(out[p]);
  }
  return expectedStationaryRow(drow, rngMode);
}

// Resident SRTBV003 tablebase paired with an L1-prefetched (surface, numHoles) Bloom filter
// for fast exact ply-1 TB + ply-2 OUT->TB2 lookups.
class BloomNbTablebase {
public:
  bool open(const std::string &path, std::string *errOut = nullptr) {
    clear();
    MappedDasTablebase mapped;
    if (!mapped.open(path, errOut)) {
      return false;
    }
    mapped.adviseSequential();
    const uint64_t n64 = mapped.size();
    if (n64 == 0) {
      mapped.adviseDontNeed();
      if (errOut) {
        *errOut = "Empty SRTBV003 tablebase: " + path;
      }
      return false;
    }
    if (n64 > static_cast<uint64_t>(std::numeric_limits<size_t>::max() / NUM_PIECES)) {
      mapped.adviseDontNeed();
      if (errOut) {
        *errOut = "SRTBV003 board count overflows size_t";
      }
      return false;
    }
    const size_t n = static_cast<size_t>(n64);
    std::vector<BoardKey> stagedKeys(n);
    std::vector<float> stagedVals(n * NUM_PIECES);
    for (size_t i = 0; i < n; ++i) {
      const BoardKey k = mapped.keyAt(static_cast<uint64_t>(i));
      if (!isValidBoardKey(k) || !mapped.recordValuesValidAt(static_cast<uint64_t>(i))) {
        mapped.adviseDontNeed();
        if (errOut) {
          *errOut = "Corrupt record in SRTBV003 at index " + std::to_string(i);
        }
        return false;
      }
      if (i > 0 && k <= stagedKeys[i - 1]) {
        mapped.adviseDontNeed();
        if (errOut) {
          *errOut = "Unsorted/duplicate key in SRTBV003 at index " + std::to_string(i);
        }
        return false;
      }
      stagedKeys[i] = k;
      float row[NUM_PIECES];
      mapped.copyValuesAt(static_cast<uint64_t>(i), row);
      std::memcpy(&stagedVals[i * NUM_PIECES], row, sizeof(row));
    }
    mapped.adviseDontNeed();

    FlatBoardIndex stagedIdx;
    if (!stagedIdx.build(stagedKeys, errOut, /*buildBloom=*/true)) {
      return false;
    }

    keys_ = std::move(stagedKeys);
    vals_ = std::move(stagedVals);
    index_ = std::move(stagedIdx);
    gamma_ = mapped.gamma();
    level_ = mapped.level();
    gravity_ = mapped.gravity();
    rngMode_ = mapped.rngMode();
    discountMode_ = mapped.discountMode();
    inputSpeed_ = mapped.inputSpeed();
    for (int p = 0; p < NUM_PIECES; ++p) {
      for (int q = 0; q < NUM_PIECES; ++q) {
        transMat_[p][q] = pieceTransitionProb(rngMode_, p, q);
      }
    }
    disc_ = StepDiscountTable20::make(gamma_, discountMode_);
    loaded_ = true;
    return true;
  }

  void clear() {
    keys_.clear();
    keys_.shrink_to_fit();
    vals_.clear();
    vals_.shrink_to_fit();
    index_.clear();
    loaded_ = false;
  }

  bool isLoaded() const noexcept { return loaded_; }
  size_t size() const noexcept { return keys_.size(); }
  double gamma() const noexcept { return gamma_; }
  int level() const noexcept { return level_; }
  int gravity() const noexcept { return gravity_; }
  RngMode rngMode() const noexcept { return rngMode_; }
  DiscountMode discountMode() const noexcept { return discountMode_; }
  InputSpeed inputSpeed() const noexcept { return inputSpeed_; }
  const FlatBoardIndex &index() const noexcept { return index_; }
  const std::vector<BoardKey> &keys() const noexcept { return keys_; }
  const StepDiscountTable20 &disc() const noexcept { return disc_; }
  const double *transRow(int prevPiece) const noexcept { return transMat_[prevPiece]; }

  uint32_t findId(BoardKey k) const noexcept { return index_.findFiltered(k); }

  const float *valuesAtId(uint32_t id) const noexcept {
    return &vals_[static_cast<size_t>(id) * NUM_PIECES];
  }

  bool lookupPiece(BoardKey k, int pieceIdx, float &outVal) const noexcept {
    const uint32_t id = index_.findFiltered(k);
    if (id == INVALID_BOARD_ID) {
      return false;
    }
    outVal = vals_[static_cast<size_t>(id) * NUM_PIECES + static_cast<size_t>(pieceIdx)];
    return true;
  }

  bool lookupExpected(BoardKey k, double &outExp) const noexcept {
    const uint32_t id = index_.findFiltered(k);
    if (id == INVALID_BOARD_ID) {
      return false;
    }
    const float *row = valuesAtId(id);
    double drow[NUM_PIECES];
    for (int p = 0; p < NUM_PIECES; ++p) {
      drow[p] = static_cast<double>(row[p]);
    }
    outExp = expectedStationaryRow(drow, rngMode_);
    return true;
  }

  double emptyExpectedValue() const noexcept {
    Board20 empty{};
    BoardKey k{};
    double e = 0.0;
    if (encodeBoardKey(empty.rows(), k) && lookupExpected(k, e)) {
      return e;
    }
    return 0.0;
  }

private:
  std::vector<BoardKey> keys_;
  std::vector<float> vals_;
  FlatBoardIndex index_;
  double gamma_ = 0.975;
  int level_ = 19;
  int gravity_ = GRAVITY_L19;
  RngMode rngMode_ = RngMode::Nes;
  DiscountMode discountMode_ = DiscountMode::PerLine;
  InputSpeed inputSpeed_ = InputSpeed::Hz30;
  double transMat_[NUM_PIECES][NUM_PIECES] = {};
  StepDiscountTable20 disc_{};
  bool loaded_ = false;
};

inline bool validateDigHeaderMatchesTb(const DigDatasetHeaderV2 &hdr, const BloomNbTablebase &tb,
                                       std::string &errOut) {
  if (hdr.playMode != static_cast<uint32_t>(PlayMode::NextBox)) {
    errOut = "Dig dataset playMode mismatch (expected NextBox)";
    return false;
  }
  if (hdr.numDasBuckets != 1U) {
    errOut = "Dig dataset numDasBuckets mismatch (expected 1 for 0-frame SRTBV003)";
    return false;
  }
  if (hdr.level != static_cast<uint32_t>(tb.level())) {
    errOut = "Dig dataset level="
             + std::to_string(hdr.level)
             + " != TB level="
             + std::to_string(tb.level());
    return false;
  }
  const InputSpeed digSpeed =
      ((hdr.moveFlags & DIG_V3_MOVE_FLAG_INPUT_30HZ) != 0U) ? InputSpeed::Hz30 : InputSpeed::Hz10;
  if (digSpeed != tb.inputSpeed()) {
    errOut = "Dig dataset inputSpeed mismatch vs TB";
    return false;
  }
  if (hdr.rngMode != static_cast<uint32_t>(tb.rngMode())) {
    errOut = "Dig dataset rngMode mismatch vs TB";
    return false;
  }
  if (hdr.discountMode != static_cast<uint32_t>(tb.discountMode())
      || std::abs(hdr.gamma - tb.gamma()) > 1e-9) {
    errOut = "Dig dataset gamma/discountMode mismatch vs TB";
    return false;
  }
  return true;
}

inline bool hasAnyPly2TbHit(const Board20 &b1, BoardKey k1, int nextPiece,
                            const BloomNbTablebase &tb, PlacementList &pl2,
                            uint16_t scratch2[BOARD_ROWS]) noexcept {
  const TuckSetupInfo tucks = computeTuckSetupInfo(b1);
  findPlacements(b1, tucks, nextPiece, tb.gravity(), pl2, tb.inputSpeed());
  detail::BoardSurfHoles20 baseSurf;
  baseSurf.init(k1);
  for (int m = 0; m < pl2.count; ++m) {
    const CompactPlacement &p = pl2.data[m];
    uint64_t sh54 = 0;
    const detail::SurfHolesLc0Status st =
        detail::computeSurfHolesLc0(b1, baseSurf, nextPiece, p.rot, p.x, p.y, sh54);
    if (st == detail::SurfHolesLc0Status::OverflowHoles) {
      continue;
    }
    if (st == detail::SurfHolesLc0Status::FastLc0
        && !tb.index().mayContainSurfHolesHash(FlatBoardIndex::hashSurfHoles54(sh54))) {
      continue;
    }
    const uint8_t lc2 = applyPlacement20(b1, nextPiece, p.rot, p.x, p.y, scratch2);
    const int sr2 = (lc2 == 0) ? std::max(0, std::min<int>(b1.topNonEmptyRow, p.y)) : 0;
    BoardKey k2{};
    if (encodeBoardKey(scratch2, k2, sr2) && tb.findId(k2) != INVALID_BOARD_ID) {
      return true;
    }
  }
  return false;
}

// Left uninitialized intentionally (every field in [0, count) is initialized in Pass 1) to avoid
// zeroing 18+ KB per move on hot rollout loops.
struct W2CandidateInfo {
  uint8_t lc;
  uint8_t fitsKey;
  uint8_t inTb;
  uint8_t hasTb2;
  uint8_t ply2HasMove;
  double qVal;
  BoardKey key;
  uint16_t rows[BOARD_ROWS];
};

struct W2MoveEvalResult {
  bool found;
  bool anyGrounded;
  int bestIdx;
  int count;
  double bestQ;
  W2CandidateInfo cands[MAX_PLACEMENTS];
};

// Reusable per-thread/per-episode scratch avoiding repeated stack zeroing and duplicate ply-2
// move generation on allOut positions.
struct W2EvalScratch {
  static constexpr int PL2_CACHE_CAP = 64;
  W2MoveEvalResult res;
  PlacementList pl1;
  PlacementList pl2Cache[PL2_CACHE_CAP];
  PlacementList pl2Overflow;
};

// Evaluates all legal ply-1 placements of (board, curPiece, nextPiece) under the Bloom-accelerated
// TB2-exact Hybrid policy (W2):
// - Ply-1 TB hits: exact r + disc * V_tb(b1, nextPiece).
// - Ply-1 misses: exact Bloom-filtered OUT -> TB2 best reply
//   r1 + d1 * max_{m2 in TB}(r2 + d2 * E[V_tb(b2, .)]).
// - When anyGrounded == true: optionally also prices ungrounded ply-1 moves via NN (off by default
//   when TB-grounded moves dominate; on when scoreAllForRank == true). Ply-1 TB wins ties within
//   1e-12 over TB2/NN.
// - When anyGrounded == false (allOut): scores all ply-1 moves via 2-ply NN expectimax with
//   non-negative leaf clamping (matching chooseHybridMove20).
inline void evaluateW2Candidates(const Board20 &board, int curPiece, int nextPiece,
                                 const BloomNbTablebase &tb, const TinyDasNet &nn, double margin,
                                 bool scoreUngroundedPly1Nn, bool scoreAllForRank,
                                 W2EvalScratch &sc) noexcept {
  W2MoveEvalResult &res = sc.res;
  res.found = false;
  res.anyGrounded = false;
  res.bestIdx = -1;
  res.count = 0;
  res.bestQ = -1e30;

  findPlacements(board, curPiece, tb.gravity(), sc.pl1, tb.inputSpeed());
  if (sc.pl1.count == 0) {
    return;
  }
  res.count = sc.pl1.count;
  const StepDiscountTable20 &disc = tb.disc();
  const double *trans = tb.transRow(nextPiece);
  const double clampedMargin = std::max(0.0, margin);

  // Pass 1: ply-1 TB lookups (Bloom-filtered).
  for (int i = 0; i < sc.pl1.count; ++i) {
    const CompactPlacement &p = sc.pl1.data[i];
    W2CandidateInfo &c = res.cands[i];
    c.lc = applyPlacement20(board, curPiece, p.rot, p.x, p.y, c.rows);
    const int sr =
        (c.lc == 0)
            ? std::max(0, std::min(static_cast<int>(board.topNonEmptyRow), static_cast<int>(p.y)))
            : 0;
    c.fitsKey = encodeBoardKey(c.rows, c.key, sr) ? 1 : 0;
    c.inTb = 0;
    c.hasTb2 = 0;
    c.ply2HasMove = 1;
    c.qVal = -1e30;
    if (c.fitsKey) {
      float v = 0.0f;
      if (tb.lookupPiece(c.key, nextPiece, v)) {
        c.inTb = 1;
        c.qVal = REWARD_NORM_TETRIS[c.lc] + disc.f[c.lc] * static_cast<double>(v);
        res.anyGrounded = true;
        if (res.bestIdx < 0 || c.qVal > res.bestQ) {
          res.bestIdx = i;
          res.bestQ = c.qVal;
        }
      }
    }
  }

  // Pass 2: Bloom-filtered exact OUT -> TB2 for all ply-1 misses (caching pl2 for allOut reuse).
  uint16_t scratch2[BOARD_ROWS];
  for (int i = 0; i < sc.pl1.count; ++i) {
    W2CandidateInfo &c = res.cands[i];
    if (c.inTb) {
      continue;
    }
    const Board20 b1 = Board20::fromRows(c.rows);
    const TuckSetupInfo tucks = computeTuckSetupInfo(b1);
    PlacementList &pl2 = (i < W2EvalScratch::PL2_CACHE_CAP) ? sc.pl2Cache[i] : sc.pl2Overflow;
    findPlacements(b1, tucks, nextPiece, tb.gravity(), pl2, tb.inputSpeed());
    c.ply2HasMove = (pl2.count > 0) ? 1 : 0;
    if (pl2.count == 0) {
      continue;
    }
    double bestChild2 = -1e30;
    bool found2 = false;
    auto evalTb2Hit = [&](uint8_t lc2, uint32_t id2) noexcept {
      const float *row2 = tb.valuesAtId(id2);
      double expV = 0.0;
      for (int n2 = 0; n2 < NUM_PIECES; ++n2) {
        expV += trans[n2] * static_cast<double>(row2[n2]);
      }
      const double q2 = REWARD_NORM_TETRIS[lc2] + disc.f[lc2] * expV;
      if (!found2 || q2 > bestChild2) {
        found2 = true;
        bestChild2 = q2;
      }
    };
    if (c.fitsKey) {
      detail::BoardSurfHoles20 baseSurf;
      baseSurf.init(c.key);
      detail::forEachBloomFilteredPlacement20(
          b1, baseSurf, nextPiece, pl2, tb.index(), scratch2, evalTb2Hit, [](uint8_t) {}, []() {});
    } else {
      for (int m = 0; m < pl2.count; ++m) {
        const CompactPlacement &p2 = pl2.data[m];
        const uint8_t lc2 = applyPlacement20(b1, nextPiece, p2.rot, p2.x, p2.y, scratch2);
        const int sr2 = (lc2 == 0) ? std::max(0, std::min<int>(b1.topNonEmptyRow, p2.y)) : 0;
        BoardKey k2{};
        if (encodeBoardKey(scratch2, k2, sr2)) {
          const uint32_t id2 = tb.findId(k2);
          if (id2 != INVALID_BOARD_ID) {
            evalTb2Hit(lc2, id2);
          }
        }
      }
    }
    if (found2) {
      c.hasTb2 = 1;
      c.qVal = REWARD_NORM_TETRIS[c.lc] + disc.f[c.lc] * bestChild2;
      res.anyGrounded = true;
      // Strict +1e-12 tie-break prefers direct ply-1 TB over ply-2 TB2.
      if (res.bestIdx < 0 || c.qVal > res.bestQ + 1e-12) {
        res.bestIdx = i;
        res.bestQ = c.qVal;
      }
    }
  }

  if (res.anyGrounded) {
    if (scoreUngroundedPly1Nn || scoreAllForRank) {
      float feat[NN_MAX_INPUT_DIM];
      for (int i = 0; i < sc.pl1.count; ++i) {
        W2CandidateInfo &c = res.cands[i];
        if (c.inTb || c.hasTb2) {
          continue;
        }
        if (!c.ply2HasMove) {
          c.qVal = REWARD_NORM_TETRIS[c.lc];
        } else {
          extractNnFeatures20(c.rows, nn.featureVersion, feat, tb.gravity(), nullptr,
                              nn.inputSpeed);
          const double vNext = static_cast<double>(nn.forwardFeaturesPiece(feat, nextPiece));
          const double cont = std::max(0.0, vNext - clampedMargin);
          c.qVal = REWARD_NORM_TETRIS[c.lc] + disc.f[c.lc] * cont;
        }
        if (scoreUngroundedPly1Nn && c.qVal > res.bestQ + 1e-12) {
          res.bestIdx = i;
          res.bestQ = c.qVal;
        }
      }
    }
    res.found = (res.bestIdx >= 0);
    return;
  }

  // All ply-1 moves are double-misses (allOut): evaluate every ply-1 candidate via 2-ply NN
  // expectimax with non-negative leaf clamping (preventing immediate ply-2 topout preference).
  float feat[NN_MAX_INPUT_DIM];
  float nnOut[NUM_PIECES];
  bool bestSurvives = false;
  for (int i = 0; i < sc.pl1.count; ++i) {
    W2CandidateInfo &c = res.cands[i];
    const Board20 b1 = Board20::fromRows(c.rows);
    PlacementList *pl2Ptr = nullptr;
    if (i < W2EvalScratch::PL2_CACHE_CAP) {
      pl2Ptr = &sc.pl2Cache[i];
    } else {
      const TuckSetupInfo tucks = computeTuckSetupInfo(b1);
      findPlacements(b1, tucks, nextPiece, tb.gravity(), sc.pl2Overflow, tb.inputSpeed());
      pl2Ptr = &sc.pl2Overflow;
    }
    const PlacementList &pl2 = *pl2Ptr;
    double best2 = 0.0;
    const bool survives = (pl2.count > 0);
    if (survives) {
      best2 = -1e30;
      for (int m = 0; m < pl2.count; ++m) {
        const CompactPlacement &p2 = pl2.data[m];
        const uint8_t lc2 = applyPlacement20(b1, nextPiece, p2.rot, p2.x, p2.y, scratch2);
        extractNnFeatures20(scratch2, nn.featureVersion, feat, tb.gravity(), nullptr,
                            nn.inputSpeed);
        nn.forwardFeatures(feat, nnOut);
        double expV = 0.0;
        for (int n2 = 0; n2 < NUM_PIECES; ++n2) {
          expV += trans[n2] * std::max(0.0, static_cast<double>(nnOut[n2]));
        }
        const double q2 = REWARD_NORM_TETRIS[lc2] + disc.f[lc2] * expV;
        if (q2 > best2) {
          best2 = q2;
        }
      }
    }
    c.qVal = REWARD_NORM_TETRIS[c.lc] + disc.f[c.lc] * best2;
    const bool betterQ = (res.bestIdx < 0 || c.qVal > res.bestQ + 1e-12);
    const bool tieSurv =
        (res.bestIdx >= 0 && std::abs(c.qVal - res.bestQ) <= 1e-12 && survives && !bestSurvives);
    if (betterQ || tieSurv) {
      res.bestIdx = i;
      res.bestQ = c.qVal;
      bestSurvives = survives;
    }
  }
  res.found = (res.bestIdx >= 0);
}

inline HybridMoveChoice20 chooseW2HybridMove(const Board20 &board, int curPiece, int nextPiece,
                                             const BloomNbTablebase &tb, const TinyDasNet &nn,
                                             double margin, W2EvalScratch &sc,
                                             bool scoreUngroundedPly1Nn = false) noexcept {
  HybridMoveChoice20 out{};
  evaluateW2Candidates(board, curPiece, nextPiece, tb, nn, margin, scoreUngroundedPly1Nn,
                       /*scoreAllForRank=*/false, sc);
  if (!sc.res.found) {
    return out;
  }
  const W2CandidateInfo &best = sc.res.cands[sc.res.bestIdx];
  out.found = true;
  out.linesCleared = best.lc;
  std::memcpy(out.afterRows, best.rows, sizeof(out.afterRows));
  return out;
}

struct PlayoutEpisodeStats {
  double discountedReturn = 0.0;
  int linesCleared = 0;
  int piecesPlayed = 0;
  bool survived = false;
  bool pieceCapped = false;
  bool tbBootstrapped = false;
};

constexpr int MAX_EVAL_GAMMAS = 8;

struct MultiGammaPlayoutStats {
  double discountedReturns[MAX_EVAL_GAMMAS] = {};
  int linesCleared = 0;
  int piecesPlayed = 0;
  bool survived = false;
  bool pieceCapped = false;
  uint8_t tbBootstrappedMask = 0;
};

// Runs one NB episode using (playTb, playNn, walkerGamma) and evaluates discounted returns
// simultaneously across numEvalGammas target gammas in (0, 1].
// Tail bootstrapping via (bootTb, bootNn) is applied ONLY to slot g when allowBoot[g] == true
// (callers must leave allowBoot[g] == false whenever evalGammas[g] differs from the bootstrap
// model's gamma so cross-gamma tail values never contaminate labels).
inline MultiGammaPlayoutStats runNbPlayoutEpisodeMultiGamma(
    const uint16_t startRows[BOARD_ROWS], int curPiece, int nextPiece, uint64_t seed,
    int targetLines, int maxPieces, double walkerGamma, const double *evalGammas,
    const bool *allowBoot, int numEvalGammas, DiscountMode discMode, int gravity, RngMode rngMode,
    InputSpeed inputSpeed, const BloomNbTablebase *playTb, const TinyDasNet *playNn, double margin,
    const BloomNbTablebase *bootTb, const TinyDasNet *bootNn, W2EvalScratch &sc,
    bool scoreUngroundedPly1Nn = false) noexcept {
  MultiGammaPlayoutStats st{};
  if (playNn == nullptr
      || evalGammas == nullptr
      || allowBoot == nullptr
      || numEvalGammas <= 0
      || numEvalGammas > MAX_EVAL_GAMMAS) {
    return st;
  }
  Board20 b = Board20::fromRows(startRows);
  Rng rng(seed);
  NnSearchConfig20 nnCfg{};
  nnCfg.ply = 2;

  StepDiscountTable20 discs[MAX_EVAL_GAMMAS];
  double discPow[MAX_EVAL_GAMMAS];
  for (int g = 0; g < numEvalGammas; ++g) {
    discs[g] = StepDiscountTable20::make(evalGammas[g], discMode);
    discPow[g] = 1.0;
  }

  bool toppedOut = false;
  for (int step = 0; step < maxPieces && st.linesCleared < targetLines; ++step) {
    HybridMoveChoice20 ch{};
    if (playTb != nullptr) {
      ch = chooseW2HybridMove(b, curPiece, nextPiece, *playTb, *playNn, margin, sc,
                              scoreUngroundedPly1Nn);
    } else {
      ch = chooseHybridMove20(b, curPiece, nextPiece, gravity, walkerGamma,
                              static_cast<const IndexedDasTablebase *>(nullptr), playNn, margin,
                              rngMode, nnCfg, discMode, inputSpeed);
    }
    ++st.piecesPlayed;
    if (!ch.found) {
      toppedOut = true;
      break;
    }
    const double rew = REWARD_NORM_TETRIS[ch.linesCleared];
    for (int g = 0; g < numEvalGammas; ++g) {
      st.discountedReturns[g] += discPow[g] * rew;
      discPow[g] *= discs[g].f[ch.linesCleared];
    }
    st.linesCleared += ch.linesCleared;
    b = Board20::fromRows(ch.afterRows);
    curPiece = nextPiece;
    nextPiece = rng.sampleNextPiece(rngMode, curPiece);
  }

  if (!toppedOut) {
    st.survived = true;
    st.pieceCapped = (st.linesCleared < targetLines);
    bool anyBoot = false;
    for (int g = 0; g < numEvalGammas; ++g) {
      if (allowBoot[g]) {
        anyBoot = true;
        break;
      }
    }
    if (anyBoot && (bootTb != nullptr || bootNn != nullptr)) {
      BoardKey k{};
      if (encodeBoardKey(b.rows(), k)) {
        bool haveTbVal = false;
        double bootVal = 0.0;
        if (bootTb != nullptr) {
          float v = 0.0f;
          if (bootTb->lookupPiece(k, curPiece, v)) {
            haveTbVal = true;
            bootVal = static_cast<double>(v);
          }
        }
        bool haveBoot = haveTbVal;
        if (!haveBoot && bootNn != nullptr) {
          bootVal = std::max(0.0, evalNnPiece(*bootNn, b.rows(), curPiece, gravity));
          haveBoot = true;
        }
        if (haveBoot) {
          for (int g = 0; g < numEvalGammas; ++g) {
            if (allowBoot[g]) {
              st.discountedReturns[g] += discPow[g] * bootVal;
              if (haveTbVal) {
                st.tbBootstrappedMask |= static_cast<uint8_t>(1U << g);
              }
            }
          }
        }
      }
    }
  }
  return st;
}

// Runs one discounted NB episode from (startRows, curPiece, nextPiece) until lines >= targetLines,
// step >= maxPieces, or topout.
// - playNn must be non-null.
// - If playTb != nullptr: uses Bloom-accelerated W2 Hybrid policy.
// - If playTb == nullptr: uses 2-ply NN-only policy (chooseHybridMove20 with ply=2).
// - When !toppedOut: tail-bootstraps using bootTb (if non-null and in TB) else bootNn (if
//   non-null), clamping !fitsKey continuation to 0.0.
inline PlayoutEpisodeStats
runNbPlayoutEpisode(const uint16_t startRows[BOARD_ROWS], int curPiece, int nextPiece,
                    uint64_t seed, int targetLines, int maxPieces, double gamma,
                    DiscountMode discMode, int gravity, RngMode rngMode, InputSpeed inputSpeed,
                    const BloomNbTablebase *playTb, const TinyDasNet *playNn, double margin,
                    const BloomNbTablebase *bootTb, const TinyDasNet *bootNn, W2EvalScratch &sc,
                    bool scoreUngroundedPly1Nn = false) noexcept {
  const bool allowBoot = true;
  const MultiGammaPlayoutStats m = runNbPlayoutEpisodeMultiGamma(
      startRows, curPiece, nextPiece, seed, targetLines, maxPieces, gamma, &gamma, &allowBoot, 1,
      discMode, gravity, rngMode, inputSpeed, playTb, playNn, margin, bootTb, bootNn, sc,
      scoreUngroundedPly1Nn);
  PlayoutEpisodeStats st{};
  st.discountedReturn = m.discountedReturns[0];
  st.linesCleared = m.linesCleared;
  st.piecesPlayed = m.piecesPlayed;
  st.survived = m.survived;
  st.pieceCapped = m.pieceCapped;
  st.tbBootstrapped = ((m.tbBootstrappedMask & 1U) != 0U);
  return st;
}

// Canonical right-well (cols 0..8 filled, col 9 open well) OOD probe board matching printOodProbes.
inline void buildCanonicalCleanWellRows(int height, uint16_t outRows[BOARD_ROWS]) noexcept {
  std::memset(outRows, 0, sizeof(uint16_t) * BOARD_ROWS);
  const int h = std::clamp(height, 0, BOARD_ROWS);
  for (int r = BOARD_ROWS - h; r < BOARD_ROWS; ++r) {
    outRows[r] = 0x3FEU; // cols 0..8 filled (MSB = col 0), col 9 empty well
  }
}

} // namespace nb_ppi
} // namespace das
