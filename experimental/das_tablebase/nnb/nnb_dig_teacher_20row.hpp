#ifndef DAS_TABLEBASE_NNB_DIG_TEACHER_20ROW_HPP
#define DAS_TABLEBASE_NNB_DIG_TEACHER_20ROW_HPP

// Binary format (SRDIGT01), validation, conversion, and evaluation helpers for frozen
// multi-ply + rollout digout teacher datasets in 20-row No-Next-Box NES Tetris.
// Stores raw 20x10 row bitmasks so arbitrary >=10-hole (!fitsKey) boards are preserved cleanly.

#include "nnb_io_20row.hpp"
#include "nnb_nnue_20row.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#ifndef _WIN32
#include <unistd.h>
#endif

namespace das::nnb {

inline constexpr char DIG_TEACHER_MAGIC[8] = {'S', 'R', 'D', 'I', 'G', 'T', '0', '1'};
inline constexpr uint32_t DIG_TEACHER_VERSION = 1U;
inline constexpr uint64_t DIG_TEACHER_MAX_DECISIONS = 2000000ULL;
inline constexpr uint64_t DIG_TEACHER_MAX_MOVES = 64000000ULL;

inline constexpr uint8_t DIG_MOVE_FLAG_IN_TB = 1U << 0U;
inline constexpr uint8_t DIG_MOVE_FLAG_TERMINAL = 1U << 1U;
inline constexpr uint8_t DIG_MOVE_FLAG_SUPERVISED = 1U << 2U;

enum class DigRankSource : uint8_t {
  Bellman = 0,
  Rollout = 1,
};

inline const char *digRankSourceName(DigRankSource src) noexcept {
  return (src == DigRankSource::Rollout) ? "rollout" : "bellman";
}

inline constexpr uint32_t DIG_TEACHER_NNB_PIECE_MODE = static_cast<uint32_t>(NUM_PIECES);

struct DigTeacherHeader {
  char magic[8];
  uint32_t version;
  uint32_t numDecisions;
  uint32_t totalMoves;
  uint32_t level;
  uint32_t rngMode;      // das::RngMode
  uint32_t discountMode; // das::DiscountMode
  uint32_t nnbMode;      // Always 7 (Piece V(b, prev))
  uint32_t reserved0;
  double gamma;
  uint64_t harvestSeed;
  uint32_t rolloutHorizon;
  uint32_t rolloutCount;
};
static_assert(sizeof(DigTeacherHeader) == 64, "DigTeacherHeader must be 64 bytes");

struct DigTeacherDecisionRec {
  uint16_t rows[BOARD_ROWS]; // Raw 10-bit parent board rows
  uint32_t moveOffset;       // Start index into DigTeacherMoveRec array
  uint16_t moveCount;        // 1..MAX_PLACEMENTS
  int8_t curPiece;           // 0..6
  uint8_t crisisTier;        // 1=allOut(ply2TB2), 2=DoubleMiss(ply3TB3), 3=TripleMiss
  uint8_t hasRolloutQ;       // 0 or 1
  uint8_t reserved0;
  uint16_t reserved1;
  uint32_t sourceGame;  // Originating game index (for disjoint train/val split)
  float vParentBellman; // Best Bellman Q at root (diagnostic)
};
static_assert(sizeof(DigTeacherDecisionRec) == 60, "DigTeacherDecisionRec must be 60 bytes");

struct DigTeacherMoveRec {
  uint16_t afterRows[BOARD_ROWS]; // Raw 10-bit post-lock board rows
  uint8_t linesCleared;           // 0..4
  uint8_t flags;                  // DIG_MOVE_FLAG_*
  uint16_t reserved0;
  float contBellman; // Bellman continuation target V(b', curPiece)
  float qBellman;    // rew + dFac * contBellman
  float qRollout;    // TB-grounded paired rollout Q (when decision hasRolloutQ == 1)
};
static_assert(sizeof(DigTeacherMoveRec) == 56, "DigTeacherMoveRec must be 56 bytes");

struct DigTeacherDataset {
  DigTeacherHeader header{};
  std::vector<DigTeacherDecisionRec> decisions;
  std::vector<DigTeacherMoveRec> moves;
};

inline DigTeacherHeader makeDigTeacherHeader(uint32_t numDecisions, uint32_t totalMoves, int level,
                                             RngMode rngMode, DiscountMode discountMode,
                                             double gamma, uint64_t harvestSeed,
                                             uint32_t rolloutHorizon,
                                             uint32_t rolloutCount) noexcept {
  DigTeacherHeader hdr{};
  std::memcpy(hdr.magic, DIG_TEACHER_MAGIC, sizeof(DIG_TEACHER_MAGIC));
  hdr.version = DIG_TEACHER_VERSION;
  hdr.numDecisions = numDecisions;
  hdr.totalMoves = totalMoves;
  hdr.level = static_cast<uint32_t>(level);
  hdr.rngMode = static_cast<uint32_t>(rngMode);
  hdr.discountMode = static_cast<uint32_t>(discountMode);
  hdr.nnbMode = DIG_TEACHER_NNB_PIECE_MODE;
  hdr.reserved0 = 0U;
  hdr.gamma = gamma;
  hdr.harvestSeed = harvestSeed;
  hdr.rolloutHorizon = rolloutHorizon;
  hdr.rolloutCount = rolloutCount;
  return hdr;
}

inline bool validateDigTeacherHeader(const DigTeacherHeader &hdr, uint64_t fileBytes,
                                     std::string *errOut = nullptr) {
  auto fail = [&](const std::string &msg) {
    if (errOut != nullptr) {
      *errOut = msg;
    }
    return false;
  };
  if (std::memcmp(hdr.magic, DIG_TEACHER_MAGIC, sizeof(DIG_TEACHER_MAGIC)) != 0) {
    return fail("Invalid SRDIGT01 magic");
  }
  if (hdr.version != DIG_TEACHER_VERSION) {
    return fail("Unsupported SRDIGT01 version " + std::to_string(hdr.version));
  }
  if (hdr.numDecisions == 0U
      || static_cast<uint64_t>(hdr.numDecisions) > DIG_TEACHER_MAX_DECISIONS) {
    return fail("Invalid SRDIGT01 numDecisions " + std::to_string(hdr.numDecisions));
  }
  if (hdr.totalMoves == 0U || static_cast<uint64_t>(hdr.totalMoves) > DIG_TEACHER_MAX_MOVES) {
    return fail("Invalid SRDIGT01 totalMoves " + std::to_string(hdr.totalMoves));
  }
  if (hdr.level != 18U && hdr.level != 19U && hdr.level != 29U) {
    return fail("Invalid SRDIGT01 level " + std::to_string(hdr.level));
  }
  if (hdr.rngMode != static_cast<uint32_t>(RngMode::Uniform)
      && hdr.rngMode != static_cast<uint32_t>(RngMode::Nes)) {
    return fail("Invalid SRDIGT01 rngMode " + std::to_string(hdr.rngMode));
  }
  if (hdr.discountMode != static_cast<uint32_t>(DiscountMode::PerPiece)
      && hdr.discountMode != static_cast<uint32_t>(DiscountMode::PerLine)) {
    return fail("Invalid SRDIGT01 discountMode " + std::to_string(hdr.discountMode));
  }
  if (hdr.nnbMode != DIG_TEACHER_NNB_PIECE_MODE) {
    return fail("Unsupported SRDIGT01 nnbMode " + std::to_string(hdr.nnbMode) + " (expected 7)");
  }
  if (hdr.reserved0 != 0U) {
    return fail("Non-zero SRDIGT01 reserved0");
  }
  if (!(hdr.gamma > 0.0 && hdr.gamma <= 1.0)) {
    return fail("Invalid SRDIGT01 gamma");
  }
  const uint64_t expectedBytes =
      sizeof(DigTeacherHeader)
      + static_cast<uint64_t>(hdr.numDecisions) * sizeof(DigTeacherDecisionRec)
      + static_cast<uint64_t>(hdr.totalMoves) * sizeof(DigTeacherMoveRec);
  if (fileBytes != expectedBytes) {
    return fail("SRDIGT01 file size mismatch (got "
                + std::to_string(fileBytes)
                + ", expected "
                + std::to_string(expectedBytes)
                + ")");
  }
  return true;
}

inline bool validateDigTeacherRows(const uint16_t rows[BOARD_ROWS], const char *kind, size_t idx,
                                   std::string *errOut = nullptr) {
  for (int r = 0; r < BOARD_ROWS; ++r) {
    if ((rows[r] & ~FULL_ROW_MASK) != 0U) {
      if (errOut != nullptr) {
        *errOut = std::string("Invalid out-of-range row bits in SRDIGT01 ")
                  + kind
                  + " "
                  + std::to_string(idx)
                  + " row "
                  + std::to_string(r);
      }
      return false;
    }
    if (rows[r] == FULL_ROW_MASK) {
      if (errOut != nullptr) {
        *errOut = std::string("Invalid uncleared full row (0x3FF) in SRDIGT01 ")
                  + kind
                  + " "
                  + std::to_string(idx)
                  + " row "
                  + std::to_string(r);
      }
      return false;
    }
  }
  return true;
}

inline bool validateDigTeacherPayload(const DigTeacherHeader &hdr,
                                      const std::vector<DigTeacherDecisionRec> &decisions,
                                      const std::vector<DigTeacherMoveRec> &moves,
                                      std::string *errOut = nullptr) {
  auto fail = [&](const std::string &msg) {
    if (errOut != nullptr) {
      *errOut = msg;
    }
    return false;
  };
  if (decisions.size() != static_cast<size_t>(hdr.numDecisions)) {
    return fail("SRDIGT01 decisions.size() does not match header numDecisions");
  }
  if (moves.size() != static_cast<size_t>(hdr.totalMoves)) {
    return fail("SRDIGT01 moves.size() does not match header totalMoves");
  }
  uint64_t totalCounted = 0ULL;
  for (size_t i = 0; i < decisions.size(); ++i) {
    const auto &d = decisions[i];
    if (!validateDigTeacherRows(d.rows, "decision", i, errOut)) {
      return false;
    }
    if (d.curPiece < 0 || d.curPiece >= NUM_PIECES) {
      return fail("Invalid curPiece in SRDIGT01 decision " + std::to_string(i));
    }
    if (d.crisisTier < 1U || d.crisisTier > 3U) {
      return fail("Invalid crisisTier in SRDIGT01 decision " + std::to_string(i));
    }
    if (d.hasRolloutQ > 1U || d.reserved0 != 0U || d.reserved1 != 0U) {
      return fail("Invalid flags/reserved fields in SRDIGT01 decision " + std::to_string(i));
    }
    if (d.moveCount == 0U || static_cast<int>(d.moveCount) > MAX_PLACEMENTS) {
      return fail("Invalid moveCount in SRDIGT01 decision " + std::to_string(i));
    }
    if (static_cast<uint64_t>(d.moveOffset) != totalCounted) {
      return fail("Non-contiguous moveOffset in SRDIGT01 decision " + std::to_string(i));
    }
    if (hdr.rolloutCount == 0U && d.hasRolloutQ != 0U) {
      return fail("SRDIGT01 decision "
                  + std::to_string(i)
                  + " sets hasRolloutQ=1 when header rolloutCount=0");
    }
    if (!std::isfinite(d.vParentBellman) || d.vParentBellman < 0.0f) {
      return fail("Invalid vParentBellman in SRDIGT01 decision " + std::to_string(i));
    }
    totalCounted += static_cast<uint64_t>(d.moveCount);
    if (totalCounted > static_cast<uint64_t>(moves.size())) {
      return fail("Out-of-bounds moveOffset/moveCount in SRDIGT01 decision " + std::to_string(i));
    }
  }
  if (totalCounted != static_cast<uint64_t>(moves.size())) {
    return fail("SRDIGT01 sum of moveCounts does not match totalMoves");
  }
  constexpr uint8_t validFlagMask =
      DIG_MOVE_FLAG_IN_TB | DIG_MOVE_FLAG_TERMINAL | DIG_MOVE_FLAG_SUPERVISED;
  for (size_t i = 0; i < moves.size(); ++i) {
    const auto &m = moves[i];
    if (!validateDigTeacherRows(m.afterRows, "move", i, errOut)) {
      return false;
    }
    if (m.linesCleared > 4U
        || (m.flags & static_cast<uint8_t>(~validFlagMask)) != 0U
        || m.reserved0 != 0U) {
      return fail("Invalid linesCleared/flags/reserved in SRDIGT01 move " + std::to_string(i));
    }
    if (!std::isfinite(m.contBellman)
        || m.contBellman < 0.0f
        || !std::isfinite(m.qBellman)
        || m.qBellman < 0.0f
        || !std::isfinite(m.qRollout)
        || m.qRollout < 0.0f) {
      return fail("Invalid non-finite or negative Bellman/rollout target in SRDIGT01 move "
                  + std::to_string(i));
    }
  }
  return true;
}

inline bool writeDigTeacherDataset(const std::string &path, const DigTeacherDataset &ds,
                                   std::string *errOut = nullptr) {
  auto fail = [&](const std::string &msg) {
    if (errOut != nullptr) {
      *errOut = msg;
    }
    return false;
  };
  const uint64_t expectedBytes =
      sizeof(DigTeacherHeader)
      + static_cast<uint64_t>(ds.header.numDecisions) * sizeof(DigTeacherDecisionRec)
      + static_cast<uint64_t>(ds.header.totalMoves) * sizeof(DigTeacherMoveRec);
  if (!validateDigTeacherHeader(ds.header, expectedBytes, errOut)) {
    return false;
  }
  if (!validateDigTeacherPayload(ds.header, ds.decisions, ds.moves, errOut)) {
    return false;
  }
  std::error_code ec;
  const std::filesystem::path dst(path);
  if (dst.has_parent_path()) {
    std::filesystem::create_directories(dst.parent_path(), ec);
    if (ec) {
      return fail("Failed creating parent directory for SRDIGT01: " + ec.message());
    }
  }
  std::string tmpPath = path + ".tmp";
#ifndef _WIN32
  tmpPath += "." + std::to_string(static_cast<unsigned long>(::getpid()));
#endif
  {
    std::ofstream out(tmpPath, std::ios::binary | std::ios::trunc);
    if (!out) {
      return fail("Failed opening temp SRDIGT01 file: " + tmpPath);
    }
    out.write(reinterpret_cast<const char *>(&ds.header), sizeof(ds.header));
    out.write(reinterpret_cast<const char *>(ds.decisions.data()),
              static_cast<std::streamsize>(ds.decisions.size() * sizeof(DigTeacherDecisionRec)));
    out.write(reinterpret_cast<const char *>(ds.moves.data()),
              static_cast<std::streamsize>(ds.moves.size() * sizeof(DigTeacherMoveRec)));
    out.flush();
    if (!out.good()) {
      out.close();
      std::error_code rmEc;
      std::filesystem::remove(tmpPath, rmEc);
      return fail("Write error while saving SRDIGT01: " + path);
    }
  }
  std::filesystem::rename(tmpPath, dst, ec);
  if (ec) {
    std::error_code rmEc;
    std::filesystem::remove(tmpPath, rmEc);
    return fail("Atomic rename failed for SRDIGT01 (" + path + "): " + ec.message());
  }
  return true;
}

inline bool loadDigTeacherDataset(const std::string &path, DigTeacherDataset &dsOut,
                                  std::string *errOut = nullptr) {
  auto fail = [&](const std::string &msg) {
    if (errOut != nullptr) {
      *errOut = msg;
    }
    return false;
  };
  std::error_code ec;
  const uint64_t fileBytes = std::filesystem::file_size(path, ec);
  if (ec || fileBytes < sizeof(DigTeacherHeader)) {
    return fail("Cannot read SRDIGT01 file or truncated header: " + path);
  }
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    return fail("Failed opening SRDIGT01 file: " + path);
  }
  DigTeacherDataset tmp{};
  in.read(reinterpret_cast<char *>(&tmp.header), sizeof(tmp.header));
  if (!in.good()) {
    return fail("Failed reading SRDIGT01 header: " + path);
  }
  std::string hdrErr;
  if (!validateDigTeacherHeader(tmp.header, fileBytes, &hdrErr)) {
    return fail(hdrErr + " (" + path + ")");
  }
  tmp.decisions.resize(static_cast<size_t>(tmp.header.numDecisions));
  tmp.moves.resize(static_cast<size_t>(tmp.header.totalMoves));
  in.read(reinterpret_cast<char *>(tmp.decisions.data()),
          static_cast<std::streamsize>(tmp.decisions.size() * sizeof(DigTeacherDecisionRec)));
  in.read(reinterpret_cast<char *>(tmp.moves.data()),
          static_cast<std::streamsize>(tmp.moves.size() * sizeof(DigTeacherMoveRec)));
  if (!in.good()) {
    return fail("Failed reading SRDIGT01 payload: " + path);
  }
  std::string payErr;
  if (!validateDigTeacherPayload(tmp.header, tmp.decisions, tmp.moves, &payErr)) {
    return fail(payErr + " (" + path + ")");
  }
  dsOut = std::move(tmp);
  return true;
}

struct DigTeacherSplitStats {
  size_t trainCount = 0;
  size_t valCount = 0;
  size_t tierCounts[4] = {}; // 1..3
  size_t rolloutRankedCount = 0;
  size_t totalSupervisedChildren = 0;
};

// Converts a frozen SRDIGT01 dataset into game-disjoint train and validation NnbLabeledDecision20
// splits. When rankSource == Rollout and a decision has hasRolloutQ == 1, Boltzmann move-ranking
// uses qRollout (shift-invariant) while child-value Huber targets always use contBellman so the
// absolute value scale remains locked to V_TB.
inline void splitDigTeacherToLabeled(const DigTeacherDataset &ds, DigRankSource rankSource,
                                     uint32_t valMod, std::vector<NnbLabeledDecision20> &trainOut,
                                     std::vector<NnbLabeledDecision20> &valOut,
                                     std::vector<uint8_t> *valTiersOut = nullptr,
                                     DigTeacherSplitStats *statsOut = nullptr) {
  trainOut.clear();
  valOut.clear();
  if (valTiersOut != nullptr) {
    valTiersOut->clear();
  }
  DigTeacherSplitStats st{};
  trainOut.reserve(ds.decisions.size());
  if (valMod > 0U) {
    valOut.reserve(ds.decisions.size() / static_cast<size_t>(valMod) + 16U);
    if (valTiersOut != nullptr) {
      valTiersOut->reserve(valOut.capacity());
    }
  }

  for (const auto &d : ds.decisions) {
    NnbLabeledDecision20 dec{};
    std::memcpy(dec.rows.data(), d.rows, sizeof(d.rows));
    dec.curPiece = static_cast<int>(d.curPiece);
    dec.nextPiece = -1;
    dec.boardInTb = false;
    dec.vStarDim = NUM_PIECES;
    dec.sampleWeight = 1.0f;

    const bool useRolloutQ = (rankSource == DigRankSource::Rollout && d.hasRolloutQ != 0U);
    dec.moves.reserve(static_cast<size_t>(d.moveCount));
    double minQ = std::numeric_limits<double>::infinity();
    double maxQ = -std::numeric_limits<double>::infinity();
    size_t supCnt = 0;

    for (uint32_t k = 0; k < static_cast<uint32_t>(d.moveCount); ++k) {
      const auto &mr = ds.moves[static_cast<size_t>(d.moveOffset + k)];
      NnbLabeledMoveCand20 cand{};
      std::memcpy(cand.afterRows.data(), mr.afterRows, sizeof(mr.afterRows));
      cand.linesCleared = mr.linesCleared;
      cand.outIdx = static_cast<uint8_t>(d.curPiece);
      cand.superviseChildVal = ((mr.flags & DIG_MOVE_FLAG_SUPERVISED) != 0U);
      cand.isTerminal = ((mr.flags & DIG_MOVE_FLAG_TERMINAL) != 0U);
      cand.childValTarget = static_cast<double>(mr.contBellman);
      cand.qStar =
          useRolloutQ ? static_cast<double>(mr.qRollout) : static_cast<double>(mr.qBellman);
      if (cand.superviseChildVal) {
        ++supCnt;
      }
      if (cand.qStar < minQ) {
        minQ = cand.qStar;
      }
      if (cand.qStar > maxQ) {
        maxQ = cand.qStar;
      }
      dec.moves.push_back(cand);
    }
    dec.bestQStar = dec.moves.empty() ? 0.0 : maxQ;
    dec.hasRankingSignal = (dec.moves.size() >= 2U) && (maxQ > minQ + 1e-9);
    if (!dec.hasRankingSignal && supCnt == 0U) {
      continue;
    }

    if (d.crisisTier >= 1U && d.crisisTier <= 3U) {
      ++st.tierCounts[d.crisisTier];
    }
    if (useRolloutQ) {
      ++st.rolloutRankedCount;
    }
    st.totalSupervisedChildren += supCnt;

    const bool isVal = (valMod > 0U) && ((d.sourceGame % valMod) == 0U);
    if (isVal) {
      valOut.push_back(std::move(dec));
      if (valTiersOut != nullptr) {
        valTiersOut->push_back(d.crisisTier);
      }
      ++st.valCount;
    } else {
      trainOut.push_back(std::move(dec));
      ++st.trainCount;
    }
  }
  if (statsOut != nullptr) {
    *statsOut = st;
  }
}

struct DigValMetrics {
  double childMae = 0.0;
  double childRmse = 0.0;
  double childBias = 0.0;
  double top1Pct = 0.0;
  double meanRegret = 0.0;
  size_t decisions = 0;
  size_t children = 0;
};

struct DigTieredValReport {
  DigValMetrics all{};
  DigValMetrics tier[4]{}; // 1..3
};

// Evaluates child continuation accuracy (against contBellman) and move-ranking accuracy (against
// qStar) on a held-out Digout validation split, broken down overall and by crisisTier 1..3.
inline DigTieredValReport evaluateDigTeacherSplit(const NnbDasNet &net,
                                                  const std::vector<NnbLabeledDecision20> &valData,
                                                  const std::vector<uint8_t> &valTiers,
                                                  double gamma, DiscountMode discountMode,
                                                  int numThreads = 1) {
  DigTieredValReport rep{};
  if (!net.isLoaded() || valData.empty() || valData.size() != valTiers.size()) {
    return rep;
  }
  const int threads = std::max(1, std::min(numThreads, static_cast<int>(valData.size())));
  const StepDiscountTable20 disc = StepDiscountTable20::make(gamma, discountMode);

  struct Acc {
    double absErr[4] = {};
    double sqErr[4] = {};
    double biasSum[4] = {};
    double regSum[4] = {};
    size_t childCnt[4] = {};
    size_t rankCnt[4] = {};
    size_t top1Cnt[4] = {};
    bool sawNonFinite = false;
  };
  std::vector<Acc> accs(static_cast<size_t>(threads));
  das::detail::PersistentWorkerPool pool(threads);
  pool.run([&](int tid) {
    const size_t begin = (valData.size() * static_cast<size_t>(tid)) / static_cast<size_t>(threads);
    const size_t end =
        (valData.size() * static_cast<size_t>(tid + 1)) / static_cast<size_t>(threads);
    Acc loc{};
    float x[NNB_MAX_INPUT_DIM];
    auto addChildErr = [&](int b, double err) noexcept {
      loc.absErr[b] += std::abs(err);
      loc.sqErr[b] += err * err;
      loc.biasSum[b] += err;
      ++loc.childCnt[b];
    };
    auto addRank = [&](int b, double reg) noexcept {
      ++loc.rankCnt[b];
      loc.regSum[b] += reg;
      if (reg <= 1e-6) {
        ++loc.top1Cnt[b];
      }
    };
    for (size_t i = begin; i < end; ++i) {
      const auto &d = valData[i];
      const uint8_t tier = valTiers[i];
      const int tIdx = (tier >= 1U && tier <= 3U) ? static_cast<int>(tier) : 0;
      const int slot = static_cast<int>(d.curPiece);

      double bestTrueQ = -std::numeric_limits<double>::infinity();
      double bestPredQ = -std::numeric_limits<double>::infinity();
      size_t bestPredIdx = 0;

      for (size_t m = 0; m < d.moves.size(); ++m) {
        const auto &mv = d.moves[m];
        net.extractInputFeatures(mv.afterRows.data(), x);
        const double uPred = static_cast<double>(net.forwardFeaturesSlot(x, slot));
        if (!std::isfinite(uPred)) {
          loc.sawNonFinite = true;
        }
        if (mv.superviseChildVal) {
          const double err = uPred - mv.childValTarget;
          addChildErr(0, err);
          if (tIdx != 0) {
            addChildErr(tIdx, err);
          }
        }
        if (d.hasRankingSignal) {
          if (mv.qStar > bestTrueQ) {
            bestTrueQ = mv.qStar;
          }
          const double pq = REWARD_NORM_TETRIS[mv.linesCleared] + disc.f[mv.linesCleared] * uPred;
          if (!std::isfinite(pq)) {
            loc.sawNonFinite = true;
          }
          if (pq > bestPredQ) {
            bestPredQ = pq;
            bestPredIdx = m;
          }
        }
      }
      if (d.hasRankingSignal && d.moves.size() >= 2U) {
        const double reg = std::max(0.0, bestTrueQ - d.moves[bestPredIdx].qStar);
        addRank(0, reg);
        if (tIdx != 0) {
          addRank(tIdx, reg);
        }
      }
    }
    accs[static_cast<size_t>(tid)] = loc;
  });

  Acc tot{};
  for (const auto &a : accs) {
    tot.sawNonFinite = tot.sawNonFinite || a.sawNonFinite;
    for (int b = 0; b < 4; ++b) {
      tot.absErr[b] += a.absErr[b];
      tot.sqErr[b] += a.sqErr[b];
      tot.biasSum[b] += a.biasSum[b];
      tot.regSum[b] += a.regSum[b];
      tot.childCnt[b] += a.childCnt[b];
      tot.rankCnt[b] += a.rankCnt[b];
      tot.top1Cnt[b] += a.top1Cnt[b];
    }
  }
  auto finalize = [&](int b) -> DigValMetrics {
    DigValMetrics m{};
    m.decisions = tot.rankCnt[b];
    m.children = tot.childCnt[b];
    if (tot.sawNonFinite) {
      const double nan = std::numeric_limits<double>::quiet_NaN();
      m.childMae = nan;
      m.childRmse = nan;
      m.childBias = nan;
      m.top1Pct = nan;
      m.meanRegret = nan;
      return m;
    }
    if (tot.childCnt[b] > 0) {
      const double dc = static_cast<double>(tot.childCnt[b]);
      m.childMae = tot.absErr[b] / dc;
      m.childRmse = std::sqrt(tot.sqErr[b] / dc);
      m.childBias = tot.biasSum[b] / dc;
    }
    if (tot.rankCnt[b] > 0) {
      const double dr = static_cast<double>(tot.rankCnt[b]);
      m.top1Pct = 100.0 * static_cast<double>(tot.top1Cnt[b]) / dr;
      m.meanRegret = tot.regSum[b] / dr;
    }
    return m;
  };
  rep.all = finalize(0);
  for (int b = 1; b <= 3; ++b) {
    rep.tier[b] = finalize(b);
  }
  return rep;
}

} // namespace das::nnb

#endif // DAS_TABLEBASE_NNB_DIG_TEACHER_20ROW_HPP
