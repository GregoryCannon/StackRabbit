// nnb_tb_test.cpp — Comprehensive unit test suite for experimental/das_tablebase/nnb/.
// Verifies binary formats & cross-contamination guards, exact Bellman oracle parity (Scalar &
// Piece, Hard & Soft, PerPiece & PerLine, 1T == 4T, Ram == Disk, !fitsKey zero-call gate,
// boundaryScale, scalar projection), Soft-MC z-score parity, 6-block central finite-difference
// NNUE gradient checks (outDim=1 and outDim=7 V(b, prev)), hybrid move-selector invariants, and
// 1-ply eval.cpp parity.

#include "../nnue_20row.hpp"
#include "../tablebase_io_20row.hpp"
#include "nnb_cli_utils.hpp"
#include "nnb_dig_suite_20row.hpp"
#include "nnb_dig_teacher_20row.hpp"
#include "nnb_eval_20row.hpp"
#include "nnb_io_20row.hpp"
#include "nnb_nnue_20row.hpp"
#include "nnb_solver_20row.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace {

int gTestsRun = 0;
uint64_t gAssertions = 0;

#define CHECK(cond)                                                                                \
  do {                                                                                             \
    ++gAssertions;                                                                                 \
    if (!(cond)) {                                                                                 \
      fprintf(stderr, "FAIL at %s:%d: %s\n", __FILE__, __LINE__, #cond);                           \
      std::exit(1);                                                                                \
    }                                                                                              \
  } while (0)

std::filesystem::path makeTempDir() {
  const auto p = std::filesystem::temp_directory_path() / "sr_nnb_tb_test";
  std::error_code ec;
  std::filesystem::remove_all(p, ec);
  std::filesystem::create_directories(p, ec);
  CHECK(!ec);
  return p;
}

das::nnb::NnbDasNet makeConstTestNet(int outDim, das::RngMode rngMode, float biasVal,
                                     uint64_t seed) {
  das::nnb::NnbDasNet net;
  net.initRandom(16, 8, outDim, rngMode, seed);
  std::fill(net.params.begin(), net.params.end(), 0.0f);
  for (int p = 0; p < outDim; ++p) {
    net.params[net.offB3() + static_cast<size_t>(p)] = biasVal;
  }
  return net;
}

int findPlacementIdx(const das::PlacementList &list, int x, int rot = -1) {
  for (int i = 0; i < list.count; ++i) {
    if (list.data[i].x == x && (rot < 0 || list.data[i].rot == rot)) {
      return i;
    }
  }
  return -1;
}

void writeAndLoadTestTb(const std::filesystem::path &tmpDir, const std::string &name,
                        das::nnb::NnbMode mode, das::RngMode rngMode, double gamma,
                        das::DiscountMode dMode, const std::vector<das::BoardKey> &keys,
                        const std::vector<double> &vals, das::nnb::IndexedNnbTablebase &tbOut) {
  const size_t stride = (mode == das::nnb::NnbMode::Scalar) ? 1U : das::NUM_PIECES;
  CHECK(vals.size() == keys.size() * stride);
  std::vector<size_t> perm(keys.size());
  for (size_t i = 0; i < keys.size(); ++i) {
    perm[i] = i;
  }
  std::sort(perm.begin(), perm.end(), [&](size_t a, size_t b) { return keys[a] < keys[b]; });
  std::vector<das::BoardKey> sortedKeys(keys.size());
  std::vector<double> sortedVals(vals.size());
  for (size_t i = 0; i < perm.size(); ++i) {
    sortedKeys[i] = keys[perm[i]];
    for (size_t s = 0; s < stride; ++s) {
      sortedVals[i * stride + s] = vals[perm[i] * stride + s];
    }
  }
  const std::string path = (tmpDir / name).string();
  const auto hdr =
      das::nnb::makeNnbHeader(sortedKeys.size(), mode, rngMode, 19, gamma, dMode, 1.0, 0.0);
  CHECK(das::nnb::writeNnbTablebase(path, hdr, sortedKeys, sortedVals));
  CHECK(tbOut.load(path));
}

// Collects a compact deterministic set of reachable 20-row boards containing real multi-piece
// cycles back to EMPTY_BOARD_KEY (all 31 subsets of 2-row O-piece blocks across the 5 column
// pairs so 5 O's clear a Double straight back to empty, plus right-well stacks of height 1..5 so
// I pieces clear singles..Tetrises back to empty, plus 1-piece empty expansions).
std::vector<das::BoardKey> buildSmallTestKeys() {
  std::vector<das::BoardKey> keys;

  // All 31 non-full 2-row subsets of 5 two-column O blocks (mask 0..30; mask 0 == EMPTY_BOARD_KEY).
  // Completing mask 31 clears 2 rows straight back to EMPTY_BOARD_KEY!
  for (uint32_t mask = 0; mask < 31U; ++mask) {
    uint16_t rowBits = 0U;
    for (int pair = 0; pair < 5; ++pair) {
      if ((mask & (1U << pair)) != 0U) {
        rowBits |= static_cast<uint16_t>(0x3U << (pair * 2));
      }
    }
    uint16_t rows[das::BOARD_ROWS] = {};
    rows[das::BOARD_ROWS - 1] = rowBits;
    rows[das::BOARD_ROWS - 2] = rowBits;
    das::BoardKey k{};
    CHECK(das::encodeBoardKey(rows, k));
    keys.push_back(k);
  }

  // Add clean right-well stacks of height 1..5 (so I pieces clear 1..4 lines back to empty).
  for (int h = 1; h <= 5; ++h) {
    uint16_t rows[das::BOARD_ROWS] = {};
    for (int r = das::BOARD_ROWS - h; r < das::BOARD_ROWS; ++r) {
      rows[r] = 0x3FEU; // cols 0..8 filled, col 9 empty
    }
    das::BoardKey k{};
    CHECK(das::encodeBoardKey(rows, k));
    keys.push_back(k);
  }

  // Add a 1-piece expansion of empty board for all 7 pieces (first 4 placements each).
  const das::Board20 empty = das::Board20::empty();
  das::PlacementList pl;
  uint16_t afterRows[das::BOARD_ROWS];
  for (int c = 0; c < das::NUM_PIECES; ++c) {
    das::findPlacements10Hz(empty, c, das::GRAVITY_L19, pl);
    const int lim = std::min(4, pl.count);
    for (int m = 0; m < lim; ++m) {
      const auto &p = pl.data[m];
      das::applyPlacement20(empty, c, p.rot, p.x, p.y, afterRows);
      das::BoardKey k{};
      if (das::encodeBoardKey(afterRows, k)) {
        keys.push_back(k);
      }
    }
  }

  std::sort(keys.begin(), keys.end());
  keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
  return keys;
}

// Independent brute-force Value Iteration reference oracle directly from the mathematical Bellman
// equations for Scalar V(b) and Piece V(b, c).
template <typename BoundaryFn>
std::vector<double> bruteForceNnbOracle(const std::vector<das::BoardKey> &keys,
                                        das::nnb::NnbMode mode, das::RngMode rngMode, int level,
                                        double gamma, das::DiscountMode discMode,
                                        const BoundaryFn &boundaryFn) {
  const size_t n = keys.size();
  const size_t vpb = static_cast<size_t>(mode);
  const int gravity = das::getGravity20(level);
  const das::StepDiscountTable20 disc = das::StepDiscountTable20::make(gamma, discMode);
  const auto transProb = das::detail::buildTransitionProbMatrix(rngMode);

  das::FlatBoardIndex index;
  CHECK(index.build(keys));

  std::vector<double> vCur(n * vpb, 0.0);
  std::vector<double> vNext(n * vpb, 0.0);
  das::PlacementList pl;
  uint16_t afterRows[das::BOARD_ROWS];

  for (int iter = 0; iter < 5000; ++iter) {
    double maxDiff = 0.0;
    for (size_t i = 0; i < n; ++i) {
      const das::Board20 board = das::Board20::fromKey(keys[i]);
      double scalarEv = 0.0;
      double qPiece[das::NUM_PIECES] = {};
      for (int c = 0; c < das::NUM_PIECES; ++c) {
        das::findPlacements10Hz(board, c, gravity, pl);
        double bestQ = 0.0;
        bool haveBest = false;
        for (int m = 0; m < pl.count; ++m) {
          const auto &p = pl.data[m];
          const uint8_t lc = das::applyPlacement20(board, c, p.rot, p.x, p.y, afterRows);
          const double rew = das::REWARD_NORM_TETRIS[lc];
          const double dFac = disc.f[lc];
          das::BoardKey ak{};
          const bool fits = das::encodeBoardKey(afterRows, ak);
          const uint32_t cid = fits ? index.find(ak) : das::INVALID_BOARD_ID;
          double q = rew;
          if (cid != das::INVALID_BOARD_ID) {
            const double cont =
                (mode == das::nnb::NnbMode::Scalar)
                    ? vCur[static_cast<size_t>(cid)]
                    : vCur[static_cast<size_t>(cid) * das::NUM_PIECES + static_cast<size_t>(c)];
            q = rew + dFac * cont;
          } else if constexpr (BoundaryFn::enabled) {
            double qRaw = rew;
            if (fits) {
              double vals[das::NUM_PIECES] = {};
              boundaryFn.evalScaledNonNeg(afterRows, mode, vals);
              const double mgn = std::max(0.0, boundaryFn.margin());
              const double vRaw = (mode == das::nnb::NnbMode::Scalar) ? vals[0] : vals[c];
              const double cont = std::max(0.0, vRaw - mgn);
              qRaw = rew + dFac * cont;
            }
            q = das::unpackTerminalPayoff(das::packTerminalPayoff(qRaw));
          }
          if (!haveBest || q > bestQ) {
            haveBest = true;
            bestQ = q;
          }
        }
        if (mode == das::nnb::NnbMode::Scalar) {
          scalarEv += das::openingPieceProb(rngMode, c) * (haveBest ? bestQ : 0.0);
        } else {
          qPiece[c] = haveBest ? bestQ : 0.0;
        }
      }
      if (mode == das::nnb::NnbMode::Scalar) {
        vNext[i] = scalarEv;
        maxDiff = std::max(maxDiff, std::abs(vNext[i] - vCur[i]));
      } else {
        for (int p = 0; p < das::NUM_PIECES; ++p) {
          double vp = 0.0;
          for (int c = 0; c < das::NUM_PIECES; ++c) {
            vp += transProb[static_cast<size_t>(p)][static_cast<size_t>(c)] * qPiece[c];
          }
          const size_t idx = i * das::NUM_PIECES + static_cast<size_t>(p);
          vNext[idx] = vp;
          maxDiff = std::max(maxDiff, std::abs(vp - vCur[idx]));
        }
      }
    }
    vCur.swap(vNext);
    if (maxDiff < 1e-13) {
      break;
    }
  }
  return vCur;
}

// Counting Soft-Boundary evaluator that records whether it was ever invoked on a >=10-hole board.
struct CountingNnbBoundaryEval {
  static constexpr bool enabled = true;
  mutable std::atomic<int> totalCalls{0};
  mutable std::atomic<int> nonFitsKeyCalls{0};
  double scale = 1.0;
  double mgn = 0.1;

  double margin() const noexcept { return mgn; }

  void evalScaledNonNeg(const uint16_t afterRows[das::BOARD_ROWS], das::nnb::NnbMode mode,
                        double outVals[das::NUM_PIECES]) const noexcept {
    totalCalls.fetch_add(1, std::memory_order_relaxed);
    das::BoardKey k{};
    if (!das::encodeBoardKey(afterRows, k)) {
      nonFitsKeyCalls.fetch_add(1, std::memory_order_relaxed);
    }
    const int cnt = (mode == das::nnb::NnbMode::Scalar) ? 1 : das::NUM_PIECES;
    for (int i = 0; i < cnt; ++i) {
      outVals[i] = scale * (0.4 + 0.05 * static_cast<double>(i));
    }
  }
};

void testBinaryIoAndCrossContamination(const std::filesystem::path &tmpDir) {
  ++gTestsRun;
  const auto keys = buildSmallTestKeys();
  std::string err;

  // 0. Unloaded emptyBoardValue() returns MISSING_BOARD_VALUE.
  {
    das::nnb::MappedNnbTablebase unloadedM;
    das::nnb::IndexedNnbTablebase unloadedI;
    CHECK(unloadedM.emptyBoardValue() == das::MISSING_BOARD_VALUE);
    CHECK(unloadedI.emptyBoardValue() == das::MISSING_BOARD_VALUE);
  }

  // 1. Scalar SRTBN001 round-trip & size verification (20 B/board).
  std::vector<double> scalarVals(keys.size());
  for (size_t i = 0; i < keys.size(); ++i) {
    scalarVals[i] = 0.25 * static_cast<double>(i + 1);
  }
  const std::string scalarPath = (tmpDir / "scalar.nnb.tb.bin").string();
  const auto sHdr =
      das::nnb::makeNnbHeader(keys.size(), das::nnb::NnbMode::Scalar, das::RngMode::Uniform, 19,
                              0.975, das::DiscountMode::PerLine, scalarVals[0], 1e-7);
  CHECK(das::nnb::writeNnbTablebase(scalarPath, sHdr, keys, scalarVals, &err));
  CHECK(std::filesystem::file_size(scalarPath) == 80ULL + keys.size() * 20ULL);

  das::nnb::MappedNnbTablebase mappedS;
  CHECK(mappedS.open(scalarPath, &err));
  CHECK(mappedS.isScalar() && !mappedS.isPiece());
  CHECK(mappedS.size() == keys.size());
  CHECK(mappedS.discountMode() == das::DiscountMode::PerLine);
  das::nnb::IndexedNnbTablebase idxS;
  CHECK(idxS.load(scalarPath, &err));
  for (size_t i = 0; i < keys.size(); ++i) {
    float v = -1.0f;
    CHECK(idxS.lookupScalar(keys[i], v));
    CHECK(std::abs(static_cast<double>(v) - scalarVals[i]) < 1e-6);
    float dummyRow[das::NUM_PIECES];
    CHECK(!idxS.lookupPiece(keys[i], dummyRow)); // Scalar rejects piece lookup.
  }

  // 2. Piece SRTBN001 round-trip, size verification (44 B/board), and full value readback.
  std::vector<double> pieceVals(keys.size() * das::NUM_PIECES);
  for (size_t i = 0; i < pieceVals.size(); ++i) {
    pieceVals[i] = 0.1 * static_cast<double>((i % 17) + 1);
  }
  const std::string piecePath = (tmpDir / "piece.nnb.tb.bin").string();
  const auto pHdr =
      das::nnb::makeNnbHeader(keys.size(), das::nnb::NnbMode::Piece, das::RngMode::Nes, 19, 0.995,
                              das::DiscountMode::PerPiece, 1.0, 1e-8);
  CHECK(das::nnb::writeNnbTablebase(piecePath, pHdr, keys, pieceVals, &err));
  CHECK(std::filesystem::file_size(piecePath) == 80ULL + keys.size() * 44ULL);

  das::nnb::IndexedNnbTablebase idxP;
  CHECK(idxP.load(piecePath, &err));
  CHECK(idxP.isPiece() && idxP.rngMode() == das::RngMode::Nes);
  for (size_t i = 0; i < keys.size(); ++i) {
    float dummyS = 0.0f;
    CHECK(!idxP.lookupScalar(keys[i], dummyS)); // Piece rejects scalar lookup.
    float row[das::NUM_PIECES] = {};
    CHECK(idxP.lookupPiece(keys[i], row));
    double expectedEv = 0.0;
    for (int c = 0; c < das::NUM_PIECES; ++c) {
      const double want = pieceVals[i * das::NUM_PIECES + static_cast<size_t>(c)];
      CHECK(std::abs(static_cast<double>(row[c]) - want) < 1e-6);
      expectedEv += das::openingPieceProb(das::RngMode::Nes, c) * want;
    }
    const uint32_t id = idxP.findBoardId(keys[i]);
    CHECK(id == static_cast<uint32_t>(i));
    CHECK(std::abs(idxP.expectedValueById(id) - expectedEv) < 1e-5);
  }

  // 3. Cross-contamination guards: main-project SRTBV003 loader MUST reject SRTBN001, and
  //    SRTBN001 loader MUST reject SRTBV003.
  das::MappedDasTablebase mainTb;
  CHECK(!mainTb.open(scalarPath, &err));
  CHECK(!mainTb.open(piecePath, &err));

  const std::string nbPath = (tmpDir / "main_nb.tb.bin").string();
  {
    das::TablebaseHeaderV3 nbHdr{};
    std::memcpy(nbHdr.magic, das::TABLEBASE_V3_MAGIC, sizeof(das::TABLEBASE_V3_MAGIC));
    nbHdr.numBoards = keys.size();
    nbHdr.keyEncoding = das::KEY_ENCODING_K16_OPT2C;
    nbHdr.keyBytes = sizeof(das::BoardKey);
    nbHdr.maxRows = das::BOARD_ROWS;
    nbHdr.maxHoles = das::KEY_MAX_HOLES;
    nbHdr.rngMode = 1U;
    nbHdr.rewardMode = das::REWARD_MODE_NORM_TETRIS;
    nbHdr.level = 19U;
    nbHdr.gamma = 0.995;
    nbHdr.emptyBoardValue = 1.0;
    nbHdr.bellmanResidual = 0.0;
    CHECK(das::writeTablebaseV3(nbPath, keys, pieceVals, nbHdr, &err));
  }
  das::nnb::MappedNnbTablebase nnbReject;
  CHECK(!nnbReject.open(nbPath, &err));
  std::vector<das::BoardKey> dummyKeys;
  CHECK(!das::nnb::loadBoardKeysFromStatesOrNnbTb(nbPath, dummyKeys, &err));

  // 4. NNUE valid round-trip + cross-contamination guards (SRNNN001 vs SRNNV001 & SRNNF001).
  das::nnb::NnbDasNet nnbNet1;
  nnbNet1.initRandom(16, 8, 1, das::RngMode::Uniform, 12345ULL);
  const std::string nnbNn1Path = (tmpDir / "nnb1.nn.bin").string();
  CHECK(nnbNet1.save(nnbNn1Path, &err));
  das::nnb::NnbDasNet nnbNet1Reload;
  CHECK(nnbNet1Reload.load(nnbNn1Path, &err));
  CHECK(nnbNet1Reload.isScalar()
        && nnbNet1Reload.rngMode == das::RngMode::Uniform
        && nnbNet1Reload.params == nnbNet1.params);

  das::nnb::NnbDasNet nnbNet7;
  nnbNet7.initRandom(16, 8, 7, das::RngMode::Nes, 67890ULL);
  const std::string nnbNn7Path = (tmpDir / "nnb7.nn.bin").string();
  CHECK(nnbNet7.save(nnbNn7Path, &err));
  das::nnb::NnbDasNet nnbNet7Reload;
  CHECK(nnbNet7Reload.load(nnbNn7Path, &err));
  CHECK(nnbNet7Reload.isPiece()
        && nnbNet7Reload.rngMode == das::RngMode::Nes
        && nnbNet7Reload.params == nnbNet7.params);

  das::TinyDasNet mainNet;
  CHECK(!mainNet.load(nnbNn1Path, &err));
  CHECK(!mainNet.load(nnbNn7Path, &err));

  mainNet.initRandom(16, 8, das::RngMode::Nes, 42ULL);
  const std::string mainNnPath = (tmpDir / "main.nn.bin").string();
  CHECK(mainNet.save(mainNnPath, &err));

  // Also test SRNNF001 and legacy SRNNN001 magic rejection + transactional preservation.
  const std::string srnnfPath = (tmpDir / "fake_srnnf.nn.bin").string();
  const std::string legacyNnPath = (tmpDir / "legacy_srnnn001.nn.bin").string();
  {
    std::ifstream in(nnbNn7Path, std::ios::binary);
    std::vector<char> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    std::memcpy(bytes.data(), "SRNNF001", 8);
    std::ofstream out(srnnfPath, std::ios::binary | std::ios::trunc);
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    std::memcpy(bytes.data(), "SRNNN001", 8);
    std::ofstream outLegacy(legacyNnPath, std::ios::binary | std::ios::trunc);
    outLegacy.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  }

  const float savedParam0 = nnbNet1.params[0];
  CHECK(!nnbNet1.load(mainNnPath, &err));
  CHECK(!nnbNet1.load(srnnfPath, &err));
  CHECK(!nnbNet1.load(legacyNnPath, &err));
  CHECK(nnbNet1.isLoaded() && nnbNet1.outDim == 1 && nnbNet1.params[0] == savedParam0);

  // 5. Corrupt SRTBN001 rejections: invalid valuesPerBoard, bad flag bits, truncated file, NaN,
  //    and negative payload values.
  auto readAllBytes = [](const std::string &path) {
    std::ifstream in(path, std::ios::binary);
    return std::vector<char>((std::istreambuf_iterator<char>(in)),
                             std::istreambuf_iterator<char>());
  };
  auto writeAllBytes = [](const std::string &path, const std::vector<char> &bytes) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  };
  const std::vector<char> goodScalarBytes = readAllBytes(scalarPath);
  const std::string badPath = (tmpDir / "bad.nnb.tb.bin").string();

  // 5a: invalid valuesPerBoard
  {
    auto b = goodScalarBytes;
    das::nnb::NnbTablebaseHeader badHdr{};
    std::memcpy(&badHdr, b.data(), sizeof(badHdr));
    badHdr.valuesPerBoard = 3U;
    std::memcpy(b.data(), &badHdr, sizeof(badHdr));
    writeAllBytes(badPath, b);
    CHECK(!nnbReject.open(badPath, &err));
  }
  // 5b: bad flag bits
  {
    auto b = goodScalarBytes;
    das::nnb::NnbTablebaseHeader badHdr{};
    std::memcpy(&badHdr, b.data(), sizeof(badHdr));
    badHdr.flags |= 2U;
    std::memcpy(b.data(), &badHdr, sizeof(badHdr));
    writeAllBytes(badPath, b);
    CHECK(!nnbReject.open(badPath, &err));
  }
  // 5c: truncated file
  {
    auto b = goodScalarBytes;
    b.resize(b.size() - 4);
    writeAllBytes(badPath, b);
    CHECK(!nnbReject.open(badPath, &err));
  }
  // 5d: NaN payload value rejected on index load
  {
    auto b = goodScalarBytes;
    const float nanVal = std::numeric_limits<float>::quiet_NaN();
    std::memcpy(b.data() + sizeof(das::nnb::NnbTablebaseHeader) + sizeof(das::BoardKey), &nanVal,
                sizeof(float));
    writeAllBytes(badPath, b);
    das::nnb::IndexedNnbTablebase badIdx;
    CHECK(!badIdx.load(badPath, &err));
  }
  // 5e: negative payload value rejected on index load
  {
    auto b = goodScalarBytes;
    const float negVal = -0.5f;
    std::memcpy(b.data() + sizeof(das::nnb::NnbTablebaseHeader) + sizeof(das::BoardKey), &negVal,
                sizeof(float));
    writeAllBytes(badPath, b);
    das::nnb::IndexedNnbTablebase badIdx;
    CHECK(!badIdx.load(badPath, &err));
  }
  // 5f: legacy SRTBN001 magic rejected by open() / load() (must use --convert-vcur-to-vprev)
  {
    auto b = readAllBytes(piecePath);
    std::memcpy(b.data(), das::nnb::NNB_TB_V1_LEGACY_MAGIC, 8);
    writeAllBytes(badPath, b);
    CHECK(!nnbReject.open(badPath, &err));
    das::nnb::IndexedNnbTablebase badIdx;
    CHECK(!badIdx.load(badPath, &err));
    // Key extraction still supports legacy SRTBN001.
    std::vector<das::BoardKey> legacyKeys;
    CHECK(das::nnb::loadBoardKeysFromStatesOrNnbTb(badPath, legacyKeys, &err));
    CHECK(legacyKeys == keys);
  }
  printf("  [PASS] Test 1: Binary I/O (SRTBN002/SRNNN002) & cross-contamination guards\n");
}

void testBellmanOracleParityAndSoftMc(const std::filesystem::path &tmpDir) {
  ++gTestsRun;
  const auto keys = buildSmallTestKeys();

  // Case A: Hard Scalar Uniform PerPiece, 1T vs 4T (minParallelBoards=1) vs Oracle, Ram vs Disk.
  {
    das::nnb::NnbSolveConfig20 cfg;
    cfg.mode = das::nnb::NnbMode::Scalar;
    cfg.base.rngMode = das::RngMode::Uniform;
    cfg.base.level = 19;
    cfg.base.gamma = 0.95;
    cfg.base.discountMode = das::DiscountMode::PerPiece;
    cfg.base.tolerance = 1e-12;
    cfg.base.innerEvalSweeps = 100;
    cfg.base.minParallelBoards = 1; // Force real multi-threaded execution on small test set!
    cfg.base.numThreads = 1;
    cfg.base.policyCacheMode = das::PolicyCacheMode::Ram;

    const auto r1 = das::nnb::solve20NnbMPI(keys, cfg);
    CHECK(r1.ok && r1.converged && r1.emptyBoardValue > 0.0);

    cfg.base.numThreads = 4;
    const auto r4 = das::nnb::solve20NnbMPI(keys, cfg);
    CHECK(r4.ok && r4.values == r1.values); // Bit-for-bit 1T == 4T

    cfg.base.policyCacheMode = das::PolicyCacheMode::Disk;
    const auto rDisk = das::nnb::solve20NnbMPI(keys, cfg);
    CHECK(rDisk.ok && rDisk.usedDiskPolicyCache && rDisk.values == r1.values); // Bit-for-bit

    const auto ref =
        bruteForceNnbOracle(keys, cfg.mode, cfg.base.rngMode, cfg.base.level, cfg.base.gamma,
                            cfg.base.discountMode, das::nnb::NoOpNnbBoundaryEval20{});
    for (size_t i = 0; i < ref.size(); ++i) {
      CHECK(std::abs(r1.values[i] - ref[i]) < 1e-9);
    }
  }

  // Case B: Hard Scalar NES PerLine (i.i.d. pi_NES weights) vs Oracle + Soft-MC + stdError==0
  // guard.
  {
    das::nnb::NnbSolveConfig20 cfg;
    cfg.mode = das::nnb::NnbMode::Scalar;
    cfg.base.rngMode = das::RngMode::Nes;
    cfg.base.level = 19;
    cfg.base.gamma = 0.95;
    cfg.base.discountMode = das::DiscountMode::PerLine;
    cfg.base.tolerance = 1e-12;
    cfg.base.innerEvalSweeps = 100;
    cfg.base.minParallelBoards = 1;
    cfg.base.numThreads = 4;

    const auto res = das::nnb::solve20NnbMPI(keys, cfg);
    CHECK(res.ok && res.converged && res.emptyBoardValue > 0.0);
    const auto ref =
        bruteForceNnbOracle(keys, cfg.mode, cfg.base.rngMode, cfg.base.level, cfg.base.gamma,
                            cfg.base.discountMode, das::nnb::NoOpNnbBoundaryEval20{});
    for (size_t i = 0; i < ref.size(); ++i) {
      CHECK(std::abs(res.values[i] - ref[i]) < 1e-9);
    }

    const std::string p = (tmpDir / "scalar_pi_hard.nnb.tb.bin").string();
    const auto hdr = das::nnb::makeNnbHeader(keys.size(), cfg.mode, cfg.base.rngMode,
                                             cfg.base.level, cfg.base.gamma, cfg.base.discountMode,
                                             res.emptyBoardValue, res.bellmanResidual);
    CHECK(das::nnb::writeNnbTablebase(p, hdr, keys, res.values));
    das::nnb::IndexedNnbTablebase tb;
    CHECK(tb.load(p));
    const auto mc = das::nnb::evaluateSoftBoundaryMcNnb20(tb, 4000, 777ULL, 4);
    CHECK(std::isfinite(mc.zScore) && mc.zScore <= 3.0);

    // Zero-variance MC mismatch must produce z == +inf (never a false 0.0 PASS).
    const std::vector<das::BoardKey> onlyEmpty = {das::EMPTY_BOARD_KEY};
    const std::vector<double> bogusVals = {5.0};
    const std::string bogusPath = (tmpDir / "bogus_zero_var.nnb.tb.bin").string();
    const auto bogusHdr =
        das::nnb::makeNnbHeader(1, das::nnb::NnbMode::Scalar, das::RngMode::Uniform, 19, 0.95,
                                das::DiscountMode::PerPiece, 5.0, 0.0);
    CHECK(das::nnb::writeNnbTablebase(bogusPath, bogusHdr, onlyEmpty, bogusVals));
    das::nnb::IndexedNnbTablebase bogusTb;
    CHECK(bogusTb.load(bogusPath));
    const auto bogusMc = das::nnb::evaluateSoftBoundaryMcNnb20(bogusTb, 100, 123ULL, 2);
    CHECK(bogusMc.meanReturn == 0.0 && bogusMc.stdError == 0.0 && std::isinf(bogusMc.zScore));
  }

  // Case B2: Soft Scalar Uniform PerLine with boundaryScale, 1T == 4T, initScale warm-start,
  //          oracle parity, and Soft-MC verification.
  {
    das::nnb::NnbDasNet net1;
    net1.initRandom(32, 16, 1, das::RngMode::Uniform, 1111ULL);
    net1.params[net1.offB3()] = 1.3f;
    das::nnb::NnbSoftBoundaryEval20 soft10{&net1, 0.2, 1.0, das::GRAVITY_L19};
    das::nnb::NnbSoftBoundaryEval20 soft140{&net1, 0.2, 1.4, das::GRAVITY_L19};

    das::nnb::NnbSolveConfig20 cfg;
    cfg.mode = das::nnb::NnbMode::Scalar;
    cfg.base.rngMode = das::RngMode::Uniform;
    cfg.base.level = 19;
    cfg.base.gamma = 0.96;
    cfg.base.discountMode = das::DiscountMode::PerLine;
    cfg.base.tolerance = 1e-11;
    cfg.base.innerEvalSweeps = 100;
    cfg.base.minParallelBoards = 1;
    cfg.base.numThreads = 1;

    const auto r10 = das::nnb::solve20NnbMPI(keys, cfg, soft10);
    const auto r140_1t = das::nnb::solve20NnbMPI(keys, cfg, soft140);
    cfg.base.numThreads = 4;
    const auto r140_4t = das::nnb::solve20NnbMPI(keys, cfg, soft140);
    CHECK(r10.ok && r10.converged && r140_1t.ok && r140_1t.converged);
    CHECK(r140_4t.ok && r140_4t.values == r140_1t.values); // Bit-for-bit 1T == 4T Soft Scalar
    CHECK(r140_1t.emptyBoardValue > r10.emptyBoardValue + 0.1);

    const auto ref140 = bruteForceNnbOracle(keys, cfg.mode, cfg.base.rngMode, cfg.base.level,
                                            cfg.base.gamma, cfg.base.discountMode, soft140);
    for (size_t i = 0; i < ref140.size(); ++i) {
      CHECK(std::abs(r140_1t.values[i] - ref140[i]) < 1e-9);
    }

    const std::string sPath = (tmpDir / "scalar_soft140.nnb.tb.bin").string();
    const auto hdr = das::nnb::makeNnbHeader(keys.size(), cfg.mode, cfg.base.rngMode,
                                             cfg.base.level, cfg.base.gamma, cfg.base.discountMode,
                                             r140_1t.emptyBoardValue, r140_1t.bellmanResidual);
    CHECK(das::nnb::writeNnbTablebase(sPath, hdr, keys, r140_1t.values));

    // Warm-start with initScale != 1.0 must still converge to exact same fixed point.
    das::nnb::MappedNnbTablebase warmTb;
    CHECK(warmTb.open(sPath));
    cfg.initScale = 1.3;
    const auto rWarm = das::nnb::solve20NnbMPI(keys, cfg, soft140, &warmTb);
    CHECK(rWarm.ok && rWarm.warmStartMatched == keys.size());
    for (size_t i = 0; i < r140_1t.values.size(); ++i) {
      CHECK(std::abs(rWarm.values[i] - r140_1t.values[i]) < 1e-6);
    }

    das::nnb::IndexedNnbTablebase fastTb;
    CHECK(fastTb.load(sPath));
    const auto mc = das::nnb::evaluateSoftBoundaryMcNnb20(fastTb, 5000, 22222ULL, 4, soft140);
    CHECK(mc.meanReturn > 0.5 && std::isfinite(mc.zScore) && mc.zScore <= 3.0);
  }

  // Case C: Soft Piece NES PerLine with boundaryScale = 1.35 + 1T == 4T + warm-start (initScale) +
  //         scalar projection + Soft-MC verification.
  {
    das::nnb::NnbDasNet net;
    net.initRandom(32, 16, 7, das::RngMode::Nes, 999ULL);
    for (int p = 0; p < das::NUM_PIECES; ++p) {
      net.params[net.offB3() + static_cast<size_t>(p)] = 1.2f + 0.05f * static_cast<float>(p);
    }
    das::nnb::NnbSoftBoundaryEval20 soft10{&net, 0.2, 1.0, das::GRAVITY_L19};
    das::nnb::NnbSoftBoundaryEval20 soft135{&net, 0.2, 1.35, das::GRAVITY_L19};

    das::nnb::NnbSolveConfig20 cfg;
    cfg.mode = das::nnb::NnbMode::Piece;
    cfg.base.rngMode = das::RngMode::Nes;
    cfg.base.level = 19;
    cfg.base.gamma = 0.96;
    cfg.base.discountMode = das::DiscountMode::PerLine;
    cfg.base.tolerance = 1e-11;
    cfg.base.innerEvalSweeps = 100;
    cfg.base.minParallelBoards = 1;
    cfg.base.numThreads = 1;

    const auto r10 = das::nnb::solve20NnbMPI(keys, cfg, soft10);
    const auto r135_1t = das::nnb::solve20NnbMPI(keys, cfg, soft135);
    cfg.base.numThreads = 4;
    const auto r135 = das::nnb::solve20NnbMPI(keys, cfg, soft135);
    CHECK(r10.ok && r10.converged && r135_1t.ok && r135.ok && r135.converged);
    CHECK(r135.values == r135_1t.values); // Bit-for-bit 1T == 4T Soft Piece
    CHECK(r135.emptyBoardValue > r10.emptyBoardValue + 0.1);

    const auto ref135 = bruteForceNnbOracle(keys, cfg.mode, cfg.base.rngMode, cfg.base.level,
                                            cfg.base.gamma, cfg.base.discountMode, soft135);
    for (size_t i = 0; i < ref135.size(); ++i) {
      CHECK(std::abs(r135.values[i] - ref135[i]) < 1e-9);
    }

    const std::string pPath = (tmpDir / "piece_soft135.nnb.tb.bin").string();
    const auto hdr = das::nnb::makeNnbHeader(keys.size(), cfg.mode, cfg.base.rngMode,
                                             cfg.base.level, cfg.base.gamma, cfg.base.discountMode,
                                             r135.emptyBoardValue, r135.bellmanResidual);
    CHECK(das::nnb::writeNnbTablebase(pPath, hdr, keys, r135.values));

    das::nnb::MappedNnbTablebase warmTb;
    CHECK(warmTb.open(pPath));
    cfg.initScale = 1.25;
    const auto rWarm = das::nnb::solve20NnbMPI(keys, cfg, soft135, &warmTb);
    CHECK(rWarm.ok && rWarm.warmStartMatched == keys.size());
    for (size_t i = 0; i < r135.values.size(); ++i) {
      CHECK(std::abs(rWarm.values[i] - r135.values[i]) < 1e-6);
    }

    das::nnb::IndexedNnbTablebase fastTb;
    CHECK(fastTb.load(pPath));
    const auto mc = das::nnb::evaluateSoftBoundaryMcNnb20(fastTb, 5000, 123456ULL, 4, soft135);
    CHECK(mc.meanReturn > 0.5 && std::isfinite(mc.zScore) && mc.zScore <= 3.0);

    // Scalar projection parity & bellmanResidual reset to 0.0.
    const std::string projPath = (tmpDir / "piece_projected.nnb.tb.bin").string();
    CHECK(das::nnb::projectNnbPieceToScalarFile(pPath, projPath));
    das::nnb::IndexedNnbTablebase projTb;
    CHECK(projTb.load(projPath));
    CHECK(projTb.isScalar() && projTb.size() == keys.size());
    CHECK(projTb.header().bellmanResidual == 0.0);
    for (size_t i = 0; i < keys.size(); ++i) {
      double expected = 0.0;
      for (int c = 0; c < das::NUM_PIECES; ++c) {
        expected += das::openingPieceProb(das::RngMode::Nes, c)
                    * r135.values[i * das::NUM_PIECES + static_cast<size_t>(c)];
      }
      CHECK(
          std::abs(static_cast<double>(projTb.scalarValueById(static_cast<uint32_t>(i))) - expected)
          < 1e-5);
    }
  }

  // Case D: !fitsKey (>= 10 holes) Soft-Boundary zero-call gate for BOTH Scalar and Piece.
  {
    // Create a 9-hole board (row 18 empty under filled row 17 across cols 0..8) so many piece
    // placements create >= 10 holes (!fitsKey).
    uint16_t rows9[das::BOARD_ROWS] = {};
    rows9[17] = 0x3FEU;
    rows9[18] = 0x000U;
    rows9[19] = 0x3FEU;
    das::BoardKey k9{};
    CHECK(das::encodeBoardKey(rows9, k9));
    CHECK(das::boardKeyNumHoles(k9) == 9);
    std::vector<das::BoardKey> holeKeys = {das::EMPTY_BOARD_KEY, k9};
    std::sort(holeKeys.begin(), holeKeys.end());

    for (auto mode : {das::nnb::NnbMode::Scalar, das::nnb::NnbMode::Piece}) {
      CountingNnbBoundaryEval counter;
      das::nnb::NnbSolveConfig20 cfg;
      cfg.mode = mode;
      cfg.base.rngMode = das::RngMode::Nes;
      cfg.base.gamma = 0.95;
      cfg.base.discountMode = das::DiscountMode::PerLine;
      cfg.base.tolerance = 1e-10;
      cfg.base.minParallelBoards = 1;
      cfg.base.numThreads = 2;

      const auto r = das::nnb::solve20NnbMPI(holeKeys, cfg, counter);
      CHECK(r.ok && counter.totalCalls.load() > 0);
      CHECK(counter.nonFitsKeyCalls.load() == 0);
    }
  }

  // Case E: Exact iter-1/iter-2+/MC tie parity (bestOut wins exact tie), !topClear spawn-death
  //         zeroing in NnbSoftBoundaryEval20, and solve20NnbMPI library guard checks.
  {
    // Exact tie: 1-board TB with only EMPTY_BOARD_KEY, constant Soft-Boundary payoff = 1.0,
    // gamma = 1.0 (PerPiece), margin = 0.0 -> bestOut = 1.0 ties bestIn if V(0)=1.0, and Soft-MC
    // must match exact solved value with exitRate == 100%.
    das::nnb::NnbDasNet constNet;
    constNet.initRandom(8, 6, 1, das::RngMode::Uniform, 321ULL);
    std::fill(constNet.params.begin(), constNet.params.end(), 0.0f);
    constNet.params[constNet.offB3()] = 1.0f;
    das::nnb::NnbSoftBoundaryEval20 tieSoft{&constNet, 0.0, 1.0, das::GRAVITY_L19};

    // Verify multi-iter Soft-Boundary MPI matches the exact dense VI oracle under exact tie-break.
    das::nnb::NnbSolveConfig20 cfg;
    cfg.mode = das::nnb::NnbMode::Scalar;
    cfg.base.rngMode = das::RngMode::Uniform;
    cfg.base.gamma = 0.5;
    cfg.base.discountMode = das::DiscountMode::PerPiece;
    cfg.base.tolerance = 1e-12;
    cfg.base.minParallelBoards = 1;
    cfg.base.numThreads = 2;
    const auto rTie = das::nnb::solve20NnbMPI(keys, cfg, tieSoft);
    CHECK(rTie.ok && rTie.converged);
    const auto refTie = bruteForceNnbOracle(keys, cfg.mode, cfg.base.rngMode, cfg.base.level,
                                            cfg.base.gamma, cfg.base.discountMode, tieSoft);
    for (size_t i = 0; i < refTie.size(); ++i) {
      CHECK(std::abs(rTie.values[i] - refTie[i]) < 1e-9);
    }

    // !topClear immediate spawn-death zeroing in NnbSoftBoundaryEval20 (Scalar & Piece).
    uint16_t deadRows[das::BOARD_ROWS] = {};
    for (int r = 0; r < das::BOARD_ROWS; ++r) {
      deadRows[r] = 0x3FEU; // Spawn zone (cols 3..6 in rows 0..2) completely blocked!
    }
    double outVals[das::NUM_PIECES] = {};
    tieSoft.evalScaledNonNeg(deadRows, das::nnb::NnbMode::Scalar, outVals);
    CHECK(outVals[0] == 0.0);

    das::nnb::NnbDasNet constNet7;
    constNet7.initRandom(8, 6, 7, das::RngMode::Nes, 654ULL);
    std::fill(constNet7.params.begin(), constNet7.params.end(), 0.0f);
    for (int p = 0; p < das::NUM_PIECES; ++p) {
      constNet7.params[constNet7.offB3() + static_cast<size_t>(p)] = 2.0f;
    }
    das::nnb::NnbSoftBoundaryEval20 tieSoft7{&constNet7, 0.0, 1.0, das::GRAVITY_L19};
    tieSoft7.evalScaledNonNeg(deadRows, das::nnb::NnbMode::Piece, outVals);
    for (int p = 0; p < das::NUM_PIECES; ++p) {
      CHECK(outVals[p] == 0.0);
    }

    // Library guard rejections in solve20NnbMPI.
    das::nnb::NnbSolveConfig20 badCfg = cfg;
    badCfg.base.maxOuterIterations = 0;
    CHECK(!das::nnb::solve20NnbMPI(keys, badCfg).ok);
    badCfg = cfg;
    badCfg.base.innerEvalSweeps = -1;
    CHECK(!das::nnb::solve20NnbMPI(keys, badCfg).ok);
    badCfg = cfg;
    badCfg.base.maxValueDivergenceGuard = std::numeric_limits<double>::quiet_NaN();
    CHECK(!das::nnb::solve20NnbMPI(keys, badCfg).ok);
  }

  printf("  [PASS] Test 2: Bellman oracle parity (Scalar/Piece V_prev, Soft-MC, projection, "
         "guards)\n");
}

void testVprevBijectionAndConversion(const std::filesystem::path &tmpDir) {
  ++gTestsRun;
  const auto keys = buildSmallTestKeys();
  // Exact algebraic bijection V_prev = P * V_cur, NES anti-repeat sign on a Tetris-ready board
  // (V_prev(tet, I) < V_prev(tet, Z)), lossless SRTBN001 -> SRTBN002 conversion, and boundary
  // guards against loading/indexing/warm-starting legacy SRTBN001 handles as SRTBN002.
  uint16_t tetRows[das::BOARD_ROWS] = {};
  for (int r = 16; r < das::BOARD_ROWS; ++r) {
    tetRows[r] = 0x3FEU; // Ready for immediate Tetris with I piece
  }
  das::BoardKey tetKey{};
  CHECK(das::encodeBoardKey(tetRows, tetKey));
  std::vector<das::BoardKey> bijKeys = keys;
  if (std::find(bijKeys.begin(), bijKeys.end(), tetKey) == bijKeys.end()) {
    bijKeys.push_back(tetKey);
    std::sort(bijKeys.begin(), bijKeys.end());
  }
  const size_t tetIdx = static_cast<size_t>(std::lower_bound(bijKeys.begin(), bijKeys.end(), tetKey)
                                            - bijKeys.begin());

  das::nnb::NnbSolveConfig20 cfg;
  cfg.mode = das::nnb::NnbMode::Piece;
  cfg.base.rngMode = das::RngMode::Nes;
  cfg.base.level = 19;
  cfg.base.gamma = 0.96;
  cfg.base.discountMode = das::DiscountMode::PerPiece;
  cfg.base.tolerance = 1e-12;
  cfg.base.innerEvalSweeps = 100;
  cfg.base.minParallelBoards = 1;
  cfg.base.numThreads = 2;
  const auto rPrev = das::nnb::solve20NnbMPI(bijKeys, cfg);
  CHECK(rPrev.ok && rPrev.converged);

  // On a Tetris-ready board, just having placed I reduces next-I prob (2/64 vs 10/64 for Z), so
  // V_prev(tet, I) MUST be strictly lower than V_prev(tet, Z)!
  const double vTetAfterI = rPrev.values[tetIdx * das::NUM_PIECES + 0 /* I */];
  const double vTetAfterZ = rPrev.values[tetIdx * das::NUM_PIECES + 6 /* Z */];
  CHECK(vTetAfterI + 0.05 < vTetAfterZ);

  // Independently solve legacy V_cur(b, c) via brute-force VI on the same state set.
  const size_t n = bijKeys.size();
  const auto transProb = das::detail::buildTransitionProbMatrix(das::RngMode::Nes);
  const auto disc = das::StepDiscountTable20::make(0.96, das::DiscountMode::PerPiece);
  das::FlatBoardIndex idx;
  CHECK(idx.build(bijKeys));
  std::vector<double> vCur(n * das::NUM_PIECES, 0.0), vNext(n * das::NUM_PIECES, 0.0);
  das::PlacementList pl;
  uint16_t afterRows[das::BOARD_ROWS];
  for (int iter = 0; iter < 5000; ++iter) {
    double md = 0.0;
    for (size_t i = 0; i < n; ++i) {
      const das::Board20 b = das::Board20::fromKey(bijKeys[i]);
      for (int c = 0; c < das::NUM_PIECES; ++c) {
        das::findPlacements10Hz(b, c, das::GRAVITY_L19, pl);
        double bestQ = 0.0;
        bool have = false;
        for (int m = 0; m < pl.count; ++m) {
          const auto &p = pl.data[m];
          const uint8_t lc = das::applyPlacement20(b, c, p.rot, p.x, p.y, afterRows);
          das::BoardKey ak{};
          const uint32_t cid =
              das::encodeBoardKey(afterRows, ak) ? idx.find(ak) : das::INVALID_BOARD_ID;
          double cont = 0.0;
          if (cid != das::INVALID_BOARD_ID) {
            for (int n2 = 0; n2 < das::NUM_PIECES; ++n2) {
              cont += transProb[static_cast<size_t>(c)][static_cast<size_t>(n2)]
                      * vCur[static_cast<size_t>(cid) * das::NUM_PIECES + static_cast<size_t>(n2)];
            }
          }
          const double q = das::REWARD_NORM_TETRIS[lc] + disc.f[lc] * cont;
          if (!have || q > bestQ) {
            have = true;
            bestQ = q;
          }
        }
        const size_t slot = i * das::NUM_PIECES + static_cast<size_t>(c);
        vNext[slot] = have ? bestQ : 0.0;
        md = std::max(md, std::abs(vNext[slot] - vCur[slot]));
      }
    }
    vCur.swap(vNext);
    if (md < 1e-13) {
      break;
    }
  }

  // Verify exact bijection: V_prev(b, p) == sum_c P(c|p) * V_cur(b, c) to 1e-9!
  for (size_t i = 0; i < n; ++i) {
    for (int p = 0; p < das::NUM_PIECES; ++p) {
      double expectedPrev = 0.0;
      for (int c = 0; c < das::NUM_PIECES; ++c) {
        expectedPrev += transProb[static_cast<size_t>(p)][static_cast<size_t>(c)]
                        * vCur[i * das::NUM_PIECES + static_cast<size_t>(c)];
      }
      CHECK(std::abs(rPrev.values[i * das::NUM_PIECES + static_cast<size_t>(p)] - expectedPrev)
            < 1e-9);
    }
  }

  // Write legacy SRTBN001 file containing V_cur, convert via convertNnbVcurV1ToVprevV2File, and
  // verify the resulting SRTBN002 matches solve20NnbMPI(V_prev) within float32 precision!
  const std::string v1Path = (tmpDir / "legacy_vcur.nnb.tb.bin").string();
  const std::string v2Path = (tmpDir / "converted_vprev.nnb.tb.bin").string();
  {
    auto hdrV1 = das::nnb::makeNnbHeader(n, das::nnb::NnbMode::Piece, das::RngMode::Nes, 19, 0.96,
                                         das::DiscountMode::PerPiece, rPrev.emptyBoardValue,
                                         rPrev.bellmanResidual);
    std::memcpy(hdrV1.magic, das::nnb::NNB_TB_V1_LEGACY_MAGIC, 8);
    std::ofstream out(v1Path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char *>(&hdrV1), sizeof(hdrV1));
    for (size_t i = 0; i < n; ++i) {
      float row[das::NUM_PIECES];
      for (int c = 0; c < das::NUM_PIECES; ++c) {
        row[c] = static_cast<float>(vCur[i * das::NUM_PIECES + static_cast<size_t>(c)]);
      }
      const auto rec = das::nnb::PackedNnbPieceRecord::make(bijKeys[i], row);
      out.write(reinterpret_cast<const char *>(&rec), sizeof(rec));
    }
    CHECK(out.good());
  }
  std::string convErr;
  CHECK(das::nnb::convertNnbVcurV1ToVprevV2File(v1Path, v2Path, &convErr));
  das::nnb::IndexedNnbTablebase convTb;
  CHECK(convTb.load(v2Path, &convErr));
  CHECK(convTb.size() == n && convTb.isPiece());
  CHECK(std::abs(convTb.emptyBoardValue() - rPrev.emptyBoardValue) < 1e-5);
  for (size_t i = 0; i < n; ++i) {
    float row[das::NUM_PIECES];
    convTb.copyPieceValuesById(static_cast<uint32_t>(i), row);
    for (int p = 0; p < das::NUM_PIECES; ++p) {
      CHECK(std::abs(static_cast<double>(row[p])
                     - rPrev.values[i * das::NUM_PIECES + static_cast<size_t>(p)])
            < 1e-5);
    }
  }

  // Negative conversion & legacy-handle guards:
  CHECK(!das::nnb::convertNnbVcurV1ToVprevV2File(v1Path, v1Path, &convErr)); // Aliased paths
  CHECK(!das::nnb::convertNnbVcurV1ToVprevV2File(v2Path, (tmpDir / "bad_v2_in.tb").string(),
                                                 &convErr)); // Rejects SRTBN002 input
  // Rejects scalar legacy SRTBN001 input:
  const std::string v1ScalarPath = (tmpDir / "legacy_scalar.nnb.tb.bin").string();
  {
    auto hdrS = das::nnb::makeNnbHeader(1, das::nnb::NnbMode::Scalar, das::RngMode::Uniform, 19,
                                        0.96, das::DiscountMode::PerPiece, 1.0, 0.0);
    std::memcpy(hdrS.magic, das::nnb::NNB_TB_V1_LEGACY_MAGIC, 8);
    std::ofstream out(v1ScalarPath, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char *>(&hdrS), sizeof(hdrS));
    const auto rec = das::nnb::PackedNnbScalarRecord::make(das::EMPTY_BOARD_KEY, 1.0f);
    out.write(reinterpret_cast<const char *>(&rec), sizeof(rec));
  }
  CHECK(!das::nnb::convertNnbVcurV1ToVprevV2File(v1ScalarPath,
                                                 (tmpDir / "bad_scalar_in.tb").string(), &convErr));

  // Library-level isV2() guards: openLegacyV1 handle must be rejected by buildFromMapped &
  // warm-init.
  das::nnb::MappedNnbTablebase legacyMapped;
  CHECK(legacyMapped.openLegacyV1(v1Path, &convErr) && !legacyMapped.isV2());
  das::nnb::IndexedNnbTablebase rejectIdx;
  CHECK(!rejectIdx.buildFromMapped(legacyMapped, &convErr));
  const auto rejectWarm =
      das::nnb::solve20NnbMPI(bijKeys, cfg, das::nnb::NoOpNnbBoundaryEval20{}, &legacyMapped);
  CHECK(!rejectWarm.ok);

  printf("  [PASS] Test 3: V(b, prev) bijection, NES anti-repeat sign & SRTBN001->SRTBN002 "
         "conversion\n");
}

void testFiniteDifferenceGradients() {
  ++gTestsRun;

  auto runGradCheck = [](int outDim, das::RngMode rngMode) {
    das::nnb::NnbDasNet net;
    net.initRandom(8, 6, outDim, rngMode, 424242ULL + static_cast<uint64_t>(outDim));

    // Build 2 real decisions with boardInTb=true, explicitly including lc in {0, 1, 4} so
    // PerLine disc.f[lc] is exercised for both clears and non-clears.
    std::vector<das::nnb::NnbLabeledDecision20> data;
    bool sawClear1 = false;
    bool sawClear4 = false;
    for (int dIdx = 0; dIdx < 2; ++dIdx) {
      das::nnb::NnbLabeledDecision20 dec{};
      if (dIdx == 0) {
        dec.rows[das::BOARD_ROWS - 1] = 0x3FEU; // 1-row stack -> T piece clears Single (lc == 1)
        dec.curPiece = 4; // Non-zero slot (T) exercises single-slot routing beyond slot 0
      } else {
        for (int r = 16; r < das::BOARD_ROWS; ++r) {
          dec.rows[static_cast<size_t>(r)] = 0x3FEU; // 4-row Tetris stack -> I clears lc == 4
        }
        dec.curPiece = 0; // I piece
      }
      dec.boardInTb = true;
      for (int p = 0; p < outDim; ++p) {
        dec.vStar[static_cast<size_t>(p)] = 1.5f + 0.2f * static_cast<float>(p + dIdx);
      }

      const das::Board20 b = das::Board20::fromRows(dec.rows.data());
      das::PlacementList pl;
      das::findPlacements10Hz(b, dec.curPiece, das::GRAVITY_L19, pl);
      CHECK(pl.count >= 4);
      uint16_t afterRows[das::BOARD_ROWS];
      const das::StepDiscountTable20 disc =
          das::StepDiscountTable20::make(0.975, das::DiscountMode::PerLine);
      int nonClearAdded = 0;
      for (int m = 0; m < pl.count; ++m) {
        const auto &p = pl.data[m];
        const uint8_t lc = das::applyPlacement20(b, dec.curPiece, p.rot, p.x, p.y, afterRows);
        if (lc == 0 && nonClearAdded >= 4) {
          continue;
        }
        if (lc == 0) {
          ++nonClearAdded;
        } else if (lc == 1) {
          sawClear1 = true;
        } else if (lc == 4) {
          sawClear4 = true;
        }
        das::nnb::NnbLabeledMoveCand20 cand{};
        std::memcpy(cand.afterRows.data(), afterRows, sizeof(afterRows));
        cand.linesCleared = lc;
        cand.superviseChildVal = (dec.moves.size() != 2); // Mix supervised & unsupervised moves
        cand.childValTarget = 0.8 + 0.15 * static_cast<double>(dec.moves.size());
        cand.qStar = das::REWARD_NORM_TETRIS[lc] + disc.f[lc] * cand.childValTarget;
        dec.moves.push_back(cand);
      }
      dec.hasRankingSignal = true;
      data.push_back(std::move(dec));
    }
    CHECK(sawClear1 && sawClear4);

    das::NnTrainConfig20 cfg{};
    cfg.h1 = 8;
    cfg.h2 = 6;
    cfg.gamma = 0.975;
    cfg.discountMode = das::DiscountMode::PerLine;
    cfg.huberDelta = 0.5;
    cfg.overestWeight = 2.5; // Exercise asymmetric Huber too!
    cfg.temperature = 0.35;
    cfg.valWeight = 1.0;
    cfg.childValWeight = 1.0;
    cfg.rankWeight = 4.0;

    const int indices[2] = {0, 1};
    std::vector<double> analyticGrad(net.params.size(), 0.0);
    das::detail::WorkerTrainScratch sc;
    const double baseLoss = das::nnb::detail::computeNnbBatchSliceLossAndGrad(
        net, data, indices, 2, cfg, analyticGrad, sc);
    CHECK(std::isfinite(baseLoss) && baseLoss > 0.0);

    // Check sampled parameters across all 6 blocks (W1, b1, W2, b2, W3, b3).
    const std::array<std::pair<size_t, size_t>, 6> blocks = {{
        {net.offW1(), net.offB1()},
        {net.offB1(), net.offW2()},
        {net.offW2(), net.offB2()},
        {net.offB2(), net.offW3()},
        {net.offW3(), net.offB3()},
        {net.offB3(), net.params.size()},
    }};

    const float eps = 2e-4f;
    std::vector<double> scratchGrad(net.params.size(), 0.0);
    double maxGradSeen = 0.0;
    for (size_t bIdx = 0; bIdx < blocks.size(); ++bIdx) {
      const size_t lo = blocks[bIdx].first;
      const size_t hi = blocks[bIdx].second;
      const size_t stride = std::max<size_t>(1, (hi - lo) / 16);
      int tested = 0;
      int smooth = 0;
      for (size_t p = lo; p < hi; p += stride) {
        const float orig = net.params[p];
        net.params[p] = orig + eps;
        const double lPlus = das::nnb::detail::computeNnbBatchSliceLossAndGrad(
            net, data, indices, 2, cfg, scratchGrad, sc);
        net.params[p] = orig - eps;
        const double lMinus = das::nnb::detail::computeNnbBatchSliceLossAndGrad(
            net, data, indices, 2, cfg, scratchGrad, sc);
        net.params[p] = orig;

        const double numGrad = (lPlus - lMinus) / (2.0 * static_cast<double>(eps));
        const double fwdGrad = (lPlus - baseLoss) / static_cast<double>(eps);
        const double bwdGrad = (baseLoss - lMinus) / static_cast<double>(eps);
        const double anaGrad = analyticGrad[p];
        maxGradSeen = std::max(maxGradSeen, std::abs(anaGrad));
        const double tol = 3e-3 * (1.0 + std::max(std::abs(anaGrad), std::abs(numGrad)));
        ++tested;
        const bool isSmooth = std::abs(fwdGrad - bwdGrad) <= 2.0 * tol;
        if (isSmooth) {
          ++smooth;
          if (std::abs(anaGrad - numGrad) > tol) {
            fprintf(
                stderr,
                "Grad mismatch outDim=%d block=%zu p=%zu: ana=%.6f num=%.6f fwd=%.6f bwd=%.6f\n",
                outDim, bIdx, p, anaGrad, numGrad, fwdGrad, bwdGrad);
            CHECK(false);
          }
        } else {
          // At a ReLU/Huber kink inside [orig-eps, orig+eps], analytic subgradient must match
          // either the left or right one-sided derivative.
          CHECK(std::min(std::abs(anaGrad - fwdGrad), std::abs(anaGrad - bwdGrad)) <= tol);
        }
      }
      CHECK(tested > 0 && smooth * 10 >= tested * 8);
    }
    CHECK(maxGradSeen > 1e-3);
  };

  runGradCheck(1, das::RngMode::Uniform);
  runGradCheck(7, das::RngMode::Nes);
  printf("  [PASS] Test 3: 6-block finite-difference gradient check (outDim=1 & outDim=7 NES)\n");
}

void testHybridSelectorAndEval1Ply(const std::filesystem::path &tmpDir) {
  ++gTestsRun;

  // 1. All-OUT unclamped negative ranking + projectScalarNn independence of curPiece.
  das::nnb::NnbDasNet net7;
  net7.initRandom(16, 8, 7, das::RngMode::Nes, 555ULL);
  for (int p = 0; p < das::NUM_PIECES; ++p) {
    net7.params[net7.offB3() + static_cast<size_t>(p)] = -5.0f + 0.1f * static_cast<float>(p);
  }
  const uint16_t emptyRows[das::BOARD_ROWS] = {};
  const double proj0 = net7.evalContinuationRaw(emptyRows, das::RngMode::Nes, 0, true);
  const double proj5 = net7.evalContinuationRaw(emptyRows, das::RngMode::Nes, 5, true);
  CHECK(std::abs(proj0 - proj5) < 1e-12); // Projected scalar ignores curPiece!
  const double raw0 = net7.evalContinuationRaw(emptyRows, das::RngMode::Nes, 0, false);
  const double raw5 = net7.evalContinuationRaw(emptyRows, das::RngMode::Nes, 5, false);
  CHECK(std::abs(raw0 - raw5) > 1e-4); // True V(b, c) distinguishes curPiece!

  das::PlacementList pl;
  const auto allOutCh =
      das::nnb::chooseHybridNnbMove20(das::Board20::empty(), 0, das::GRAVITY_L19, 0.975,
                                      das::DiscountMode::PerLine, nullptr, &net7, 0.5, pl);
  CHECK(allOutCh.hasMove && allOutCh.allOut && allOutCh.chosenScore < -1.0); // Unclamped!

  // 2. Verify gateNonKeyToZero zeroes continuation on >= 10-hole children.
  uint16_t rows9[das::BOARD_ROWS] = {};
  rows9[17] = 0x3FEU;
  rows9[18] = 0x000U;
  rows9[19] = 0x3FEU;
  das::nnb::NnbDasNet posNet;
  posNet.initRandom(16, 8, 1, das::RngMode::Uniform, 888ULL);
  std::fill(posNet.params.begin(), posNet.params.end(), 0.0f);
  posNet.params[posNet.offB3()] = 3.0f; // Constant +3.0 prediction everywhere
  std::vector<das::nnb::ScoredNnbMove20> scoredGated, scoredUngated;
  const das::nnb::HybridNnbOptions20 optsGated{/*projectScalarNn=*/false,
                                               /*gateNonKeyToZero=*/true, nullptr};
  const das::nnb::HybridNnbOptions20 optsUngated{/*projectScalarNn=*/false,
                                                 /*gateNonKeyToZero=*/false, nullptr};
  das::nnb::chooseHybridNnbMove20(das::Board20::fromRows(rows9), 1, das::GRAVITY_L19, 0.975,
                                  das::DiscountMode::PerLine, nullptr, &posNet, 0.1, pl, optsGated,
                                  &scoredGated);
  das::nnb::chooseHybridNnbMove20(das::Board20::fromRows(rows9), 1, das::GRAVITY_L19, 0.975,
                                  das::DiscountMode::PerLine, nullptr, &posNet, 0.1, pl,
                                  optsUngated, &scoredUngated);
  bool sawNonFitsMove = false;
  for (size_t i = 0; i < scoredGated.size(); ++i) {
    if (!scoredGated[i].fitsKey) {
      sawNonFitsMove = true;
      CHECK(scoredGated[i].qAllOut == das::REWARD_NORM_TETRIS[scoredGated[i].linesCleared]);
      CHECK(scoredUngated[i].qAllOut > scoredGated[i].qAllOut + 2.0);
    }
  }
  CHECK(sawNonFitsMove);

  // 3. In-TB tie-break beats out-of-TB when qGrounded ties BIT-EXACTLY (dyadic binary floats:
  //    posNet(3.0f) - margin(0.5) == 2.5 == float32(2.5), so tie-break else-if MUST fire!).
  const das::Board20 empty = das::Board20::empty();
  das::findPlacements10Hz(empty, 1, das::GRAVITY_L19, pl); // O piece
  const auto lastMove = pl.data[pl.count - 1];
  uint16_t targetRows[das::BOARD_ROWS];
  das::applyPlacement20(empty, 1, lastMove.rot, lastMove.x, lastMove.y, targetRows);
  das::BoardKey targetKey{};
  CHECK(das::encodeBoardKey(targetRows, targetKey));
  std::vector<das::BoardKey> tieKeys = {das::EMPTY_BOARD_KEY, targetKey};
  std::sort(tieKeys.begin(), tieKeys.end());
  std::vector<double> tieVals = {2.5, 2.5};
  const std::string tiePath = (tmpDir / "tie.nnb.tb.bin").string();
  const auto tHdr =
      das::nnb::makeNnbHeader(tieKeys.size(), das::nnb::NnbMode::Scalar, das::RngMode::Uniform, 19,
                              0.975, das::DiscountMode::PerLine, 2.5, 0.0);
  CHECK(das::nnb::writeNnbTablebase(tiePath, tHdr, tieKeys, tieVals));
  das::nnb::IndexedNnbTablebase tieTb;
  CHECK(tieTb.load(tiePath));
  const auto tieCh = das::nnb::chooseHybridNnbMove20(
      empty, 1, das::GRAVITY_L19, 0.975, das::DiscountMode::PerLine, &tieTb, &posNet, 0.5, pl);
  CHECK(tieCh.hasMove && tieCh.anyInTb && tieCh.chosenInTb);
  CHECK(tieCh.move.x == lastMove.x && tieCh.move.y == lastMove.y && tieCh.move.rot == lastMove.rot);

  // If out-of-TB strictly exceeds in-TB (3.0 - 0.25 = 2.75 > 2.5), out-of-TB wins.
  const auto outWinsCh = das::nnb::chooseHybridNnbMove20(
      empty, 1, das::GRAVITY_L19, 0.975, das::DiscountMode::PerLine, &tieTb, &posNet, 0.25, pl);
  CHECK(outWinsCh.hasMove && outWinsCh.anyInTb && !outWinsCh.chosenInTb);

  // 4. Spawn-death check in evalContinuationPair zeroes outNonNeg on blocked spawn zone.
  uint16_t deadRows[das::BOARD_ROWS] = {};
  for (int r = 0; r < das::BOARD_ROWS; ++r) {
    deadRows[r] = 0x3FEU;
  }
  double deadRaw = 1.0, deadNonNeg = 1.0;
  posNet.evalContinuationPair(deadRows, das::RngMode::Uniform, 0, false, deadRaw, deadNonNeg,
                              das::GRAVITY_L19);
  CHECK(deadNonNeg == 0.0 && deadRaw <= 0.0);

  // 5. eval1ply clears a textbook 4-row Tetris on a clean right-well stack.
  const das::BackendContexts bc = das::BackendContexts::make10Hz();
  uint16_t tetRows[das::BOARD_ROWS] = {};
  for (int r = 16; r < das::BOARD_ROWS; ++r) {
    tetRows[r] = 0x3FEU;
  }
  const GameState st = das::board20ToGameState(das::Board20::fromRows(tetRows), 19, 130, bc, AGGRO);
  std::vector<LockPlacement> evalMoves;
  const auto eRes =
      das::nnb::chooseEval1PlyMove10Hz(st, 0 /* I piece */, bc, AGGRO, true, evalMoves);
  CHECK(eRes.hasMove && eRes.linesCleared == 4);

  printf("  [PASS] Test 4: Hybrid selector invariants & eval1ply parity\n");
}

void testAllOutPly2Expectimax(const std::filesystem::path &tmpDir) {
  ++gTestsRun;
  const das::Board20 empty = das::Board20::empty();
  das::PlacementList pl;

  const das::nnb::NnbDasNet flatNn = makeConstTestNet(1, das::RngMode::Uniform, 1.0f, 901ULL);
  const das::nnb::NnbDasNet posNn = makeConstTestNet(1, das::RngMode::Uniform, 3.0f, 902ULL);
  das::nnb::HybridNnbOptions20 optsAll{};
  optsAll.allOutPly2TopK = das::nnb::ALL_OUT_PLY2_ALL_MOVES;

  // 1. Never triggers when anyInTb == true.
  {
    das::findPlacements10Hz(empty, 1 /* O */, das::GRAVITY_L19, pl);
    uint16_t b1Rows[das::BOARD_ROWS];
    das::applyPlacement20(empty, 1, pl.data[0].rot, pl.data[0].x, pl.data[0].y, b1Rows);
    das::BoardKey k1{};
    CHECK(das::encodeBoardKey(b1Rows, k1));
    das::nnb::IndexedNnbTablebase inTb;
    writeAndLoadTestTb(tmpDir, "ply2_in_tb.nnb.tb.bin", das::nnb::NnbMode::Scalar,
                       das::RngMode::Uniform, 0.995, das::DiscountMode::PerPiece, {k1}, {2.0},
                       inTb);
    const auto ch = das::nnb::chooseHybridNnbMove20(empty, 1, das::GRAVITY_L19, 0.995,
                                                    das::DiscountMode::PerPiece, &inTb, &flatNn,
                                                    0.15, pl, optsAll);
    CHECK(ch.hasMove && ch.anyInTb && !ch.allOut && !ch.usedPly2 && !ch.ply2HasTbBranch);
  }

  // 2. Ply-2 TB re-entry (OUT -> TB2), top-K pruning, TB-only (nn == nullptr), and mixed OUT > TB.
  {
    das::findPlacements10Hz(empty, 1 /* O */, das::GRAVITY_L19, pl);
    CHECK(pl.count >= 2);
    const auto targetP1 = pl.data[pl.count - 1];
    uint16_t b1Rows[das::BOARD_ROWS];
    das::applyPlacement20(empty, 1, targetP1.rot, targetP1.x, targetP1.y, b1Rows);
    const das::Board20 b1 = das::Board20::fromRows(b1Rows);
    das::PlacementList pl2;
    das::findPlacements10Hz(b1, 1 /* O */, das::GRAVITY_L19, pl2);
    const int jStack = findPlacementIdx(pl2, targetP1.x);
    CHECK(jStack >= 0);
    uint16_t b2Rows[das::BOARD_ROWS];
    das::applyPlacement20(b1, 1, pl2.data[jStack].rot, pl2.data[jStack].x, pl2.data[jStack].y,
                          b2Rows);
    das::BoardKey b2Key{};
    CHECK(das::encodeBoardKey(b2Rows, b2Key));

    das::nnb::IndexedNnbTablebase ply2Tb;
    writeAndLoadTestTb(tmpDir, "ply2_reentry.nnb.tb.bin", das::nnb::NnbMode::Scalar,
                       das::RngMode::Uniform, 0.995, das::DiscountMode::PerPiece, {b2Key}, {10.0},
                       ply2Tb);

    // 1-ply misses ply-2 TB hit; 2-ply all-moves finds targetP1 with exact expected value.
    const auto ch1Ply = das::nnb::chooseHybridNnbMove20(
        empty, 1, das::GRAVITY_L19, 0.995, das::DiscountMode::PerPiece, &ply2Tb, &flatNn, 0.15, pl);
    CHECK(ch1Ply.hasMove && ch1Ply.allOut && !ch1Ply.usedPly2 && ch1Ply.move.x != targetP1.x);

    const auto ch2Ply = das::nnb::chooseHybridNnbMove20(empty, 1, das::GRAVITY_L19, 0.995,
                                                        das::DiscountMode::PerPiece, &ply2Tb,
                                                        &flatNn, 0.15, pl, optsAll);
    CHECK(ch2Ply.hasMove && ch2Ply.allOut && ch2Ply.usedPly2 && ch2Ply.ply2HasTbBranch);
    CHECK(ch2Ply.move.x == targetP1.x && ch2Ply.move.y == targetP1.y);
    const double expectedScore =
        0.995 * ((1.0 / 7.0) * (0.995 * 10.0) + (6.0 / 7.0) * (0.995 * 0.85));
    CHECK(std::abs(ch2Ply.chosenScore - expectedScore) < 1e-5);

    // TB-only (nn == nullptr) still discovers ply-2 TB re-entry!
    const auto chTbOnly = das::nnb::chooseHybridNnbMove20(empty, 1, das::GRAVITY_L19, 0.995,
                                                          das::DiscountMode::PerPiece, &ply2Tb,
                                                          nullptr, 0.15, pl, optsAll);
    CHECK(chTbOnly.hasMove && chTbOnly.allOut && chTbOnly.usedPly2 && chTbOnly.ply2HasTbBranch);
    CHECK(chTbOnly.move.x == targetP1.x);
    const double expTbOnly = 0.995 * (1.0 / 7.0) * (0.995 * 10.0);
    CHECK(std::abs(chTbOnly.chosenScore - expTbOnly) < 1e-5);

    // Top-1 pruning only expands index 0 (cannot see targetP1 at the end).
    das::nnb::HybridNnbOptions20 optsTop1{};
    optsTop1.allOutPly2TopK = 1;
    const auto chTop1 = das::nnb::chooseHybridNnbMove20(empty, 1, das::GRAVITY_L19, 0.995,
                                                        das::DiscountMode::PerPiece, &ply2Tb,
                                                        &flatNn, 0.15, pl, optsTop1);
    CHECK(chTop1.hasMove && chTop1.allOut && chTop1.usedPly2 && !chTop1.ply2HasTbBranch);
    CHECK(chTop1.move.x == pl.data[0].x);

    // Weak TB hit (0.1) vs strong NNUE (3.0 - 0.15 = 2.85): OUT beats TB on every piece ->
    // bestG2Tb stays false, so ply2HasTbBranch is false!
    das::nnb::IndexedNnbTablebase weakTb;
    writeAndLoadTestTb(tmpDir, "ply2_weak.nnb.tb.bin", das::nnb::NnbMode::Scalar,
                       das::RngMode::Uniform, 0.995, das::DiscountMode::PerPiece, {b2Key}, {0.1},
                       weakTb);
    const auto chWeak = das::nnb::chooseHybridNnbMove20(empty, 1, das::GRAVITY_L19, 0.995,
                                                        das::DiscountMode::PerPiece, &weakTb,
                                                        &posNn, 0.15, pl, optsAll);
    CHECK(chWeak.hasMove && chWeak.allOut && chWeak.usedPly2 && !chWeak.ply2HasTbBranch);
  }

  // 3. Exact ply-2 spawn-death avoidance with both positive NNUE and all-negative raw NNUE.
  {
    // Center pillar at cols 4-5 (rows 4..19): dropping vertical I at col 5 fills rows 0..3
    // (blocking spawn for all 7 next pieces!), while shifting I left/right drops clear to the
    // floor.
    uint16_t pillarRows[das::BOARD_ROWS] = {};
    for (int r = 4; r < das::BOARD_ROWS; ++r) {
      pillarRows[r] = 0x030U; // cols 4 and 5 only
    }
    const das::Board20 pillar = das::Board20::fromRows(pillarRows);
    // Confirm the board actually has both a fatal spawn-blocking move and a safe surviving move.
    das::findPlacements10Hz(pillar, 0 /* I */, das::GRAVITY_L19, pl);
    bool sawFatal = false;
    bool sawSafe = false;
    das::PlacementList plCheck;
    uint16_t tmpRows[das::BOARD_ROWS];
    for (int i = 0; i < pl.count; ++i) {
      das::applyPlacement20(pillar, 0, pl.data[i].rot, pl.data[i].x, pl.data[i].y, tmpRows);
      const das::Board20 bAfter = das::Board20::fromRows(tmpRows);
      int legalPieces = 0;
      for (int n = 0; n < das::NUM_PIECES; ++n) {
        das::findPlacements10Hz(bAfter, n, das::GRAVITY_L19, plCheck);
        if (plCheck.count > 0) {
          ++legalPieces;
        }
      }
      if (legalPieces == 0) {
        sawFatal = true;
      } else if (legalPieces == das::NUM_PIECES) {
        sawSafe = true;
      }
    }
    CHECK(sawFatal && sawSafe);

    const auto chSafePos = das::nnb::chooseHybridNnbMove20(pillar, 0 /* I */, das::GRAVITY_L19,
                                                           0.995, das::DiscountMode::PerPiece,
                                                           nullptr, &posNn, 0.15, pl, optsAll);
    CHECK(chSafePos.hasMove && chSafePos.allOut && chSafePos.usedPly2);
    for (int n = 0; n < das::NUM_PIECES; ++n) {
      das::findPlacements10Hz(chSafePos.afterBoard, n, das::GRAVITY_L19, plCheck);
      CHECK(plCheck.count > 0);
    }

    // All-negative raw NNUE (-2.0 everywhere): cand.nonNeg == 0.0 for every move, so raw tie-break
    // with SPAWN_DEATH_RAW_PENALTY must still strictly prefer surviving over instant spawn death!
    const das::nnb::NnbDasNet negNn = makeConstTestNet(1, das::RngMode::Uniform, -2.0f, 903ULL);
    const auto chSafeNeg = das::nnb::chooseHybridNnbMove20(pillar, 0 /* I */, das::GRAVITY_L19,
                                                           0.995, das::DiscountMode::PerPiece,
                                                           nullptr, &negNn, 0.15, pl, optsAll);
    CHECK(chSafeNeg.hasMove && chSafeNeg.allOut && chSafeNeg.usedPly2);
    for (int n = 0; n < das::NUM_PIECES; ++n) {
      das::findPlacements10Hz(chSafeNeg.afterBoard, n, das::GRAVITY_L19, plCheck);
      CHECK(plCheck.count > 0);
    }
  }

  // 4. Exact NES anti-repeat weighting (10/64 vs 4/64) and PerLine clear discounting.
  {
    const das::nnb::NnbDasNet zeroNn7 = makeConstTestNet(7, das::RngMode::Nes, 0.0f, 904ULL);
    das::findPlacements10Hz(empty, 1 /* O */, das::GRAVITY_L19, pl);
    const int idxLeft = findPlacementIdx(pl, -1); // O at cols 0..1
    const int idxRight = findPlacementIdx(pl, 7); // O at cols 8..9
    CHECK(idxLeft >= 0 && idxRight >= 0);

    uint16_t bLeftRows[das::BOARD_ROWS], bRightRows[das::BOARD_ROWS];
    das::applyPlacement20(empty, 1, pl.data[idxLeft].rot, pl.data[idxLeft].x, pl.data[idxLeft].y,
                          bLeftRows);
    das::applyPlacement20(empty, 1, pl.data[idxRight].rot, pl.data[idxRight].x, pl.data[idxRight].y,
                          bRightRows);
    const das::Board20 bLeft = das::Board20::fromRows(bLeftRows);
    const das::Board20 bRight = das::Board20::fromRows(bRightRows);

    // On bLeft, stack another O (repeat: prob 4/64) at x=-1.
    das::PlacementList plL, plR;
    das::findPlacements10Hz(bLeft, 1 /* O */, das::GRAVITY_L19, plL);
    const int jL = findPlacementIdx(plL, -1);
    CHECK(jL >= 0);
    uint16_t b2LeftRows[das::BOARD_ROWS];
    das::applyPlacement20(bLeft, 1, plL.data[jL].rot, plL.data[jL].x, plL.data[jL].y, b2LeftRows);

    // On bRight, drop vertical I (piece 0 != O: prob 10/64) at x=7 (col 9, on top of O).
    das::findPlacements10Hz(bRight, 0 /* I */, das::GRAVITY_L19, plR);
    const int jR = findPlacementIdx(plR, 7, 1 /* vertical */);
    CHECK(jR >= 0);
    uint16_t b2RightRows[das::BOARD_ROWS];
    das::applyPlacement20(bRight, 0, plR.data[jR].rot, plR.data[jR].x, plR.data[jR].y, b2RightRows);

    das::BoardKey kL{}, kR{};
    CHECK(das::encodeBoardKey(b2LeftRows, kL) && das::encodeBoardKey(b2RightRows, kR));
    CHECK(kL != kR);
    // Use distinct per-prev values (slot 0 [I] = 10.0, slot 1 [O] = 10.0, all other slots = 1.0)
    // so both P(n | curPiece) transition weights and exact prev=n slot lookup are verified!
    std::vector<double> nesVals(2 * das::NUM_PIECES, 1.0);
    for (int b = 0; b < 2; ++b) {
      nesVals[static_cast<size_t>(b * das::NUM_PIECES + 0 /* I */)] = 10.0;
      nesVals[static_cast<size_t>(b * das::NUM_PIECES + 1 /* O */)] = 10.0;
    }
    das::nnb::IndexedNnbTablebase nesTb;
    writeAndLoadTestTb(tmpDir, "ply2_nes_weight.nnb.tb.bin", das::nnb::NnbMode::Piece,
                       das::RngMode::Nes, 0.995, das::DiscountMode::PerPiece, {kL, kR}, nesVals,
                       nesTb);

    const auto chNes = das::nnb::chooseHybridNnbMove20(empty, 1 /* O */, das::GRAVITY_L19, 0.995,
                                                       das::DiscountMode::PerPiece, &nesTb,
                                                       &zeroNn7, 0.15, pl, optsAll);
    CHECK(chNes.hasMove && chNes.allOut && chNes.usedPly2 && chNes.ply2HasTbBranch);
    CHECK(chNes.move.x == 7);
    const double pOToI = das::pieceTransitionProb(das::RngMode::Nes, 1, 0);
    const double expNes = 0.995 * pOToI * (0.995 * 10.0);
    CHECK(std::abs(chNes.chosenScore - expNes) < 1e-5);

    // PerLine discounting on a 4-line Tetris clear: rew1 = 1.0, dFac1 = 0.975^4.
    uint16_t tetRows[das::BOARD_ROWS] = {};
    for (int r = 16; r < das::BOARD_ROWS; ++r) {
      tetRows[r] = 0x3FEU;
    }
    const auto chTet = das::nnb::chooseHybridNnbMove20(
        das::Board20::fromRows(tetRows), 0 /* I */, das::GRAVITY_L19, 0.975,
        das::DiscountMode::PerLine, nullptr, &flatNn, 0.15, pl, optsAll);
    CHECK(chTet.hasMove && chTet.allOut && chTet.usedPly2 && chTet.linesCleared == 4);
    const auto discPl = das::StepDiscountTable20::make(0.975, das::DiscountMode::PerLine);
    const double expTet = 1.0 + discPl.f[4] * (discPl.f[0] * 1.0);
    CHECK(std::abs(chTet.chosenScore - expTet) < 1e-9);
  }

  printf("  [PASS] Test 5: 2-ply allOut expectimax (TB re-entry, spawn-death, NES weights, "
         "PerLine)\n");
}

void testAllOutPly3BeamExpectimax(const std::filesystem::path &tmpDir) {
  ++gTestsRun;
  const das::Board20 empty = das::Board20::empty();
  das::PlacementList pl;

  // 0a. Shared CLI parser & formatter unit checks (strict unsigned, rejects negative zero / zero
  // half / out-of-range).
  {
    int topK = -1;
    CHECK(das::nnb::cli::parseAllOutPly2TopK("0", das::nnb::ALL_OUT_PLY2_ALL_MOVES, topK)
          && topK == 0);
    CHECK(das::nnb::cli::parseAllOutPly2TopK("6", das::nnb::ALL_OUT_PLY2_ALL_MOVES, topK)
          && topK == 6);
    CHECK(das::nnb::cli::parseAllOutPly2TopK("all", das::nnb::ALL_OUT_PLY2_ALL_MOVES, topK)
          && topK == das::nnb::ALL_OUT_PLY2_ALL_MOVES);
    CHECK(!das::nnb::cli::parseAllOutPly2TopK("-0", das::nnb::ALL_OUT_PLY2_ALL_MOVES, topK));
    CHECK(!das::nnb::cli::parseAllOutPly2TopK("-1", das::nnb::ALL_OUT_PLY2_ALL_MOVES, topK));
    CHECK(!das::nnb::cli::parseAllOutPly2TopK("ALL", das::nnb::ALL_OUT_PLY2_ALL_MOVES, topK));
    CHECK(!das::nnb::cli::parseAllOutPly2TopK("", das::nnb::ALL_OUT_PLY2_ALL_MOVES, topK));

    CHECK(das::nnb::cli::formatAllOutPly2Tag(0, das::nnb::ALL_OUT_PLY2_ALL_MOVES).empty());
    CHECK(das::nnb::cli::formatAllOutPly2Tag(6, das::nnb::ALL_OUT_PLY2_ALL_MOVES)
          == "allOutPly2=top6");
    CHECK(das::nnb::cli::formatAllOutPly2Tag(das::nnb::ALL_OUT_PLY2_ALL_MOVES,
                                             das::nnb::ALL_OUT_PLY2_ALL_MOVES)
          == "allOutPly2=all");

    int k1 = -1, k2 = -1;
    CHECK(das::nnb::cli::parsePly3Beam("0x0", das::nnb::MAX_PLY3_BEAM_K1,
                                       das::nnb::MAX_PLY3_BEAM_K2, k1, k2)
          && k1 == 0
          && k2 == 0);
    CHECK(das::nnb::cli::parsePly3Beam("4x6", das::nnb::MAX_PLY3_BEAM_K1,
                                       das::nnb::MAX_PLY3_BEAM_K2, k1, k2)
          && k1 == 4
          && k2 == 6);
    CHECK(das::nnb::cli::parsePly3Beam("32x32", das::nnb::MAX_PLY3_BEAM_K1,
                                       das::nnb::MAX_PLY3_BEAM_K2, k1, k2)
          && k1 == 32
          && k2 == 32);
    CHECK(!das::nnb::cli::parsePly3Beam("-0x0", das::nnb::MAX_PLY3_BEAM_K1,
                                        das::nnb::MAX_PLY3_BEAM_K2, k1, k2));
    CHECK(!das::nnb::cli::parsePly3Beam("0x-0", das::nnb::MAX_PLY3_BEAM_K1,
                                        das::nnb::MAX_PLY3_BEAM_K2, k1, k2));
    CHECK(!das::nnb::cli::parsePly3Beam("4x0", das::nnb::MAX_PLY3_BEAM_K1,
                                        das::nnb::MAX_PLY3_BEAM_K2, k1, k2));
    CHECK(!das::nnb::cli::parsePly3Beam("0x4", das::nnb::MAX_PLY3_BEAM_K1,
                                        das::nnb::MAX_PLY3_BEAM_K2, k1, k2));
    CHECK(!das::nnb::cli::parsePly3Beam("33x4", das::nnb::MAX_PLY3_BEAM_K1,
                                        das::nnb::MAX_PLY3_BEAM_K2, k1, k2));
    CHECK(!das::nnb::cli::parsePly3Beam("4x33", das::nnb::MAX_PLY3_BEAM_K1,
                                        das::nnb::MAX_PLY3_BEAM_K2, k1, k2));
    CHECK(!das::nnb::cli::parsePly3Beam("4x4x4", das::nnb::MAX_PLY3_BEAM_K1,
                                        das::nnb::MAX_PLY3_BEAM_K2, k1, k2));
    CHECK(!das::nnb::cli::parsePly3Beam("x4", das::nnb::MAX_PLY3_BEAM_K1,
                                        das::nnb::MAX_PLY3_BEAM_K2, k1, k2));
  }

  // 0b. Transitive strict weak ordering in insertTopK20 (no epsilon-cycle inversion).
  {
    const double eps = das::nnb::detail::HYBRID_TIE_EPS;
    das::nnb::detail::PlyNonNegCand20 buf[2];
    int count = 0;
    const das::nnb::detail::PlyNonNegCand20 cA{1.0, 1.0, 10, 0};
    const das::nnb::detail::PlyNonNegCand20 cB{1.0 + 0.6 * eps, 1.0 + 0.6 * eps, 20, 1};
    const das::nnb::detail::PlyNonNegCand20 cC{1.0 + 1.2 * eps, 1.0 + 1.2 * eps, 30, 2};
    das::nnb::detail::insertTopK20(buf, count, 2, cA, das::nnb::detail::strictBetterPlyNonNeg20);
    das::nnb::detail::insertTopK20(buf, count, 2, cB, das::nnb::detail::strictBetterPlyNonNeg20);
    das::nnb::detail::insertTopK20(buf, count, 2, cC, das::nnb::detail::strictBetterPlyNonNeg20);
    CHECK(count == 2 && buf[0].idx == 30 && buf[1].idx == 20);
    // Exact tie breaks deterministically by lower prior-stage rank.
    das::nnb::detail::PlyNonNegCand20 bufTie[2];
    int tieCount = 0;
    das::nnb::detail::insertTopK20(bufTie, tieCount, 2,
                                   das::nnb::detail::PlyNonNegCand20{1.0, 1.0, 50, 5},
                                   das::nnb::detail::strictBetterPlyNonNeg20);
    das::nnb::detail::insertTopK20(bufTie, tieCount, 2,
                                   das::nnb::detail::PlyNonNegCand20{1.0, 1.0, 20, 2},
                                   das::nnb::detail::strictBetterPlyNonNeg20);
    CHECK(tieCount == 2 && bufTie[0].idx == 20 && bufTie[1].idx == 50);
  }

  const das::nnb::NnbDasNet flatNn = makeConstTestNet(1, das::RngMode::Uniform, 1.0f, 911ULL);
  const das::nnb::NnbDasNet negNn = makeConstTestNet(1, das::RngMode::Uniform, -2.0f, 912ULL);

  // Build unique ply-3 target from empty + O@x=6 (cols 7..8; isolates col 9 so NO 2-piece sequence
  // from O@6 can clear ANY line!) + S@x=-1 (rot=0, cols 0..2) + Z@x=2 (rot=0, cols 3..5).
  // Only p1 = O@6 can reach this board (unique 2x2 square at cols 7..8), via (S, Z) or (Z, S).
  // All three placements are off SPAWN_COL=3 (idx > 0), keeping K1=1 and K2=1 non-trivial.
  das::findPlacements10Hz(empty, 1 /* O */, das::GRAVITY_L19, pl);
  const int idxO6 = findPlacementIdx(pl, 6);
  CHECK(idxO6 > 0);
  uint16_t b1Rows[das::BOARD_ROWS], b2Rows[das::BOARD_ROWS], b3Rows[das::BOARD_ROWS];
  das::applyPlacement20(empty, 1, pl.data[idxO6].rot, pl.data[idxO6].x, pl.data[idxO6].y, b1Rows);
  const das::Board20 b1 = das::Board20::fromRows(b1Rows);
  das::PlacementList plS, plZ;
  das::findPlacements10Hz(b1, 5 /* S */, das::GRAVITY_L19, plS);
  const int idxS = findPlacementIdx(plS, -1, 0);
  CHECK(idxS > 0);
  das::applyPlacement20(b1, 5, plS.data[idxS].rot, plS.data[idxS].x, plS.data[idxS].y, b2Rows);
  const das::Board20 b2 = das::Board20::fromRows(b2Rows);
  das::findPlacements10Hz(b2, 6 /* Z */, das::GRAVITY_L19, plZ);
  const int idxZ = findPlacementIdx(plZ, 2, 0);
  CHECK(idxZ > 0);
  das::applyPlacement20(b2, 6, plZ.data[idxZ].rot, plZ.data[idxZ].x, plZ.data[idxZ].y, b3Rows);
  das::BoardKey b3Key{};
  CHECK(das::encodeBoardKey(b3Rows, b3Key));

  das::nnb::IndexedNnbTablebase ply3Tb;
  writeAndLoadTestTb(tmpDir, "ply3_reentry.nnb.tb.bin", das::nnb::NnbMode::Scalar,
                     das::RngMode::Uniform, 0.995, das::DiscountMode::PerPiece, {b3Key}, {20.0},
                     ply3Tb);

  // 1. Trigger guards: never triggers when allOutPly2TopK == 0, anyInTb == true, or ply2 hit TB.
  {
    das::nnb::HybridNnbOptions20 optsNoPly2{};
    optsNoPly2.allOutPly2TopK = 0;
    optsNoPly2.allOutPly3BeamK1 = 9;
    optsNoPly2.allOutPly3BeamK2 = 20;
    const auto ch0 = das::nnb::chooseHybridNnbMove20(empty, 1, das::GRAVITY_L19, 0.995,
                                                     das::DiscountMode::PerPiece, &ply3Tb, &flatNn,
                                                     0.15, pl, optsNoPly2);
    CHECK(ch0.hasMove && ch0.allOut && !ch0.usedPly2 && !ch0.usedPly3 && !ch0.ply3HasTbBranch);

    // When ply-1 hits TB, neither Stage 1 nor Stage 2 fires.
    das::BoardKey k1{};
    CHECK(das::encodeBoardKey(b1Rows, k1));
    das::nnb::IndexedNnbTablebase inTb;
    writeAndLoadTestTb(tmpDir, "ply3_in_tb.nnb.tb.bin", das::nnb::NnbMode::Scalar,
                       das::RngMode::Uniform, 0.995, das::DiscountMode::PerPiece, {k1}, {5.0},
                       inTb);
    das::nnb::HybridNnbOptions20 optsPly3{};
    optsPly3.allOutPly2TopK = das::nnb::ALL_OUT_PLY2_ALL_MOVES;
    optsPly3.allOutPly3BeamK1 = 9;
    optsPly3.allOutPly3BeamK2 = 20;
    const auto chIn = das::nnb::chooseHybridNnbMove20(empty, 1, das::GRAVITY_L19, 0.995,
                                                      das::DiscountMode::PerPiece, &inTb, &flatNn,
                                                      0.15, pl, optsPly3);
    CHECK(chIn.hasMove && chIn.anyInTb && !chIn.usedPly2 && !chIn.usedPly3);

    // When ply-2 hits TB, Stage 2 must NOT fire.
    das::BoardKey k2{};
    CHECK(das::encodeBoardKey(b2Rows, k2));
    das::nnb::IndexedNnbTablebase ply2HitTb;
    writeAndLoadTestTb(tmpDir, "ply3_ply2_hit.nnb.tb.bin", das::nnb::NnbMode::Scalar,
                       das::RngMode::Uniform, 0.995, das::DiscountMode::PerPiece, {k2}, {10.0},
                       ply2HitTb);
    const auto chP2 = das::nnb::chooseHybridNnbMove20(empty, 1, das::GRAVITY_L19, 0.995,
                                                      das::DiscountMode::PerPiece, &ply2HitTb,
                                                      &flatNn, 0.15, pl, optsPly3);
    CHECK(chP2.hasMove
          && chP2.allOut
          && chP2.usedPly2
          && chP2.ply2HasTbBranch
          && !chP2.usedPly3
          && !chP2.ply3HasTbBranch);
  }

  // 2. Ply-3 TB re-entry discovery + exact 3-ply expectimax value + K1/K2 beam truncation.
  {
    das::nnb::HybridNnbOptions20 optsPly2Only{};
    optsPly2Only.allOutPly2TopK = das::nnb::ALL_OUT_PLY2_ALL_MOVES;
    const auto ch2 = das::nnb::chooseHybridNnbMove20(empty, 1, das::GRAVITY_L19, 0.995,
                                                     das::DiscountMode::PerPiece, &ply3Tb, &flatNn,
                                                     0.15, pl, optsPly2Only);
    CHECK(ch2.hasMove && ch2.allOut && ch2.usedPly2 && !ch2.ply2HasTbBranch && !ch2.usedPly3);
    CHECK(ch2.move.x != 6);

    das::nnb::HybridNnbOptions20 optsPly3{};
    optsPly3.allOutPly2TopK = das::nnb::ALL_OUT_PLY2_ALL_MOVES;
    optsPly3.allOutPly3BeamK1 = 9;
    optsPly3.allOutPly3BeamK2 = 32;
    const auto ch3 = das::nnb::chooseHybridNnbMove20(empty, 1, das::GRAVITY_L19, 0.995,
                                                     das::DiscountMode::PerPiece, &ply3Tb, &flatNn,
                                                     0.15, pl, optsPly3);
    CHECK(ch3.hasMove
          && ch3.allOut
          && ch3.usedPly2
          && !ch3.ply2HasTbBranch
          && ch3.usedPly3
          && ch3.ply3HasTbBranch);
    CHECK(ch3.move.x == 6);
    const double g = 0.995;
    const double gOut = g * 0.85;
    const double branchHit = g * ((1.0 / 7.0) * (g * 20.0) + (6.0 / 7.0) * gOut);
    const double branchMiss = g * gOut;
    const double expVal = g * ((2.0 / 7.0) * branchHit + (5.0 / 7.0) * branchMiss);
    CHECK(std::abs(ch3.chosenScore - expVal) < 1e-5);

    // K1 = 1 restricts Stage 2 strictly to Stage 1's #1 winner (pl.data[0]), missing x = 6.
    das::nnb::HybridNnbOptions20 optsK1 = optsPly3;
    optsK1.allOutPly3BeamK1 = 1;
    const auto chK1 = das::nnb::chooseHybridNnbMove20(empty, 1, das::GRAVITY_L19, 0.995,
                                                      das::DiscountMode::PerPiece, &ply3Tb, &flatNn,
                                                      0.15, pl, optsK1);
    CHECK(chK1.hasMove && chK1.usedPly3 && !chK1.ply3HasTbBranch && chK1.move.x == pl.data[0].x);

    // K2 = 1 restricts ply-2 screening to index 0 of each piece (SPAWN_COL=3, neither S@-1 nor
    // Z@2).
    das::nnb::HybridNnbOptions20 optsK2 = optsPly3;
    optsK2.allOutPly3BeamK2 = 1;
    const auto chK2 = das::nnb::chooseHybridNnbMove20(empty, 1, das::GRAVITY_L19, 0.995,
                                                      das::DiscountMode::PerPiece, &ply3Tb, &flatNn,
                                                      0.15, pl, optsK2);
    CHECK(chK2.hasMove && chK2.usedPly3 && !chK2.ply3HasTbBranch);
  }

  // 3. Exact 3-ply NES Markov weighting P(n | cur) * P(n2 | n) and prev=n2 TB slot lookup.
  {
    const das::nnb::NnbDasNet zeroNn7 = makeConstTestNet(7, das::RngMode::Nes, 0.0f, 913ULL);
    // Branch A (repeat-heavy): O@-1 (cols 0..1) + O@1 (cols 2..3) + O@0 stacked on top (rows
    // 16..17, cols 1..2). Gravity forces O@1 at ply 2 and O@0 at ply 3 -> P(O|O)*P(O|O) = (4/64)^2.
    das::findPlacements10Hz(empty, 1 /* O */, das::GRAVITY_L19, pl);
    const int idxLeft = findPlacementIdx(pl, -1);
    CHECK(idxLeft >= 0);
    uint16_t a1[das::BOARD_ROWS], a2[das::BOARD_ROWS], a3[das::BOARD_ROWS];
    das::applyPlacement20(empty, 1, pl.data[idxLeft].rot, pl.data[idxLeft].x, pl.data[idxLeft].y,
                          a1);
    das::PlacementList plA2, plA3;
    das::findPlacements10Hz(das::Board20::fromRows(a1), 1 /* O */, das::GRAVITY_L19, plA2);
    const int idxA2 = findPlacementIdx(plA2, 1);
    CHECK(idxA2 >= 0);
    das::applyPlacement20(das::Board20::fromRows(a1), 1, plA2.data[idxA2].rot, plA2.data[idxA2].x,
                          plA2.data[idxA2].y, a2);
    das::findPlacements10Hz(das::Board20::fromRows(a2), 1 /* O */, das::GRAVITY_L19, plA3);
    const int idxA3 = findPlacementIdx(plA3, 0);
    CHECK(idxA3 >= 0);
    das::applyPlacement20(das::Board20::fromRows(a2), 1, plA3.data[idxA3].rot, plA3.data[idxA3].x,
                          plA3.data[idxA3].y, a3);
    das::BoardKey kA{};
    CHECK(das::encodeBoardKey(a3, kA));

    // Branch B (asymmetric Markov weights + distinct final-piece slots):
    // O@6 (cols 7..8; zero line clears) + T@-1 (rot=2, cols 0..2) + Z@2 (rot=0, cols 3..5).
    // Three disconnected islands -> unique p1 = O@6, paths (O->T->Z) and (O->Z->T).
    // NES transition weights: P(Z|T) = 12/64 != 10/64 = P(Z|O) = P(T|Z).
    // Setting slot[Z=6]=20.0, slot[T=4]=5.0, slot[O=1]=1.0 simultaneously verifies P(n2|n) vs
    // P(n2|curPiece) AND exact prev=n2 slot lookup vs prev=n or prev=curPiece!
    das::PlacementList plT, plZ2;
    das::findPlacements10Hz(b1, 4 /* T */, das::GRAVITY_L19, plT);
    const int idxT = findPlacementIdx(plT, -1, 2);
    CHECK(idxT > 0);
    uint16_t b2TRows[das::BOARD_ROWS], b3TZRows[das::BOARD_ROWS];
    das::applyPlacement20(b1, 4, plT.data[idxT].rot, plT.data[idxT].x, plT.data[idxT].y, b2TRows);
    const das::Board20 b2T = das::Board20::fromRows(b2TRows);
    das::findPlacements10Hz(b2T, 6 /* Z */, das::GRAVITY_L19, plZ2);
    const int idxZ2 = findPlacementIdx(plZ2, 2, 0);
    CHECK(idxZ2 > 0);
    das::applyPlacement20(b2T, 6, plZ2.data[idxZ2].rot, plZ2.data[idxZ2].x, plZ2.data[idxZ2].y,
                          b3TZRows);
    das::BoardKey kB{};
    CHECK(das::encodeBoardKey(b3TZRows, kB));
    CHECK(kA != kB);

    std::vector<double> nesVals(2 * das::NUM_PIECES, 0.0);
    // Board 0 (kA): slot[O=1] = 20.0.
    nesVals[1 /* O */] = 20.0;
    // Board 1 (kB): distinct slot values for Z=6, T=4, O=1.
    nesVals[das::NUM_PIECES + 6 /* Z */] = 20.0;
    nesVals[das::NUM_PIECES + 4 /* T */] = 5.0;
    nesVals[das::NUM_PIECES + 1 /* O */] = 1.0;

    das::nnb::IndexedNnbTablebase nesTb;
    writeAndLoadTestTb(tmpDir, "ply3_nes_markov.nnb.tb.bin", das::nnb::NnbMode::Piece,
                       das::RngMode::Nes, 0.995, das::DiscountMode::PerPiece, {kA, kB}, nesVals,
                       nesTb);

    das::nnb::HybridNnbOptions20 optsNes{};
    optsNes.allOutPly2TopK = das::nnb::ALL_OUT_PLY2_ALL_MOVES;
    optsNes.allOutPly3BeamK1 = 9;
    optsNes.allOutPly3BeamK2 = 32;
    const auto chNes = das::nnb::chooseHybridNnbMove20(empty, 1 /* O */, das::GRAVITY_L19, 0.995,
                                                       das::DiscountMode::PerPiece, &nesTb,
                                                       &zeroNn7, 0.15, pl, optsNes);
    CHECK(chNes.hasMove
          && chNes.allOut
          && chNes.usedPly2
          && !chNes.ply2HasTbBranch
          && chNes.usedPly3
          && chNes.ply3HasTbBranch);
    CHECK(chNes.move.x == 6);
    const double g = 0.995;
    const double pOT = das::pieceTransitionProb(das::RngMode::Nes, 1, 4);
    const double pTZ = das::pieceTransitionProb(das::RngMode::Nes, 4, 6);
    const double pOZ = das::pieceTransitionProb(das::RngMode::Nes, 1, 6);
    const double pZT = das::pieceTransitionProb(das::RngMode::Nes, 6, 4);
    CHECK(pTZ != pOZ); // 12/64 != 10/64
    const double expNes = g * g * g * (pOT * pTZ * 20.0 + pOZ * pZT * 5.0);
    CHECK(std::abs(chNes.chosenScore - expNes) < 1e-5);
  }

  // 4. Non-vacuous 3-ply forced spawn-death avoidance under all-negative NNUE (-2.0 everywhere).
  {
    // Rows 0..3 = 0x187 (col 0 sealed empty behind solid col 1 -> zero line clears possible;
    //                    open 4-wide shaft at cols 3..6).
    // Rows 4..7 = 0x1EF (col 0 sealed empty; only 1-wide vertical I slot at col 5 open).
    // Rows 8..19 = 0x3FF (solid floor).
    //   - Horizontal I (pl.data[0], rot=0) lands on row 3 -> all 7 ply-2 pieces still spawn & lock
    //     on rows 1..2 (0 ply-2 spawn deaths!), so 2-ply ties and picks pl.data[0] (rot=0); then
    //     6/7 ply-2 pieces block row 1 and cause ply-3 spawn death!
    //   - Vertical I (rot=1) drops into col-5 slot (rows 4..7), leaving rows 0..3 completely open
    //     so both ply 2 and ply 3 survive cleanly -> 3-ply strictly switches to rot=1!
    uint16_t shaftRows[das::BOARD_ROWS] = {};
    for (int r = 0; r < das::BOARD_ROWS; ++r) {
      if (r < 4) {
        shaftRows[r] = 0x187U;
      } else if (r < 8) {
        shaftRows[r] = 0x1EFU;
      } else {
        shaftRows[r] = 0x3FFU;
      }
    }
    const das::Board20 shaft = das::Board20::fromRows(shaftRows);
    das::findPlacements10Hz(shaft, 0 /* I */, das::GRAVITY_L19, pl);
    CHECK(pl.count >= 2 && pl.data[0].rot == 0);

    // 2-ply alone cannot see ply-3 spawn death and picks pl.data[0] (horizontal I, rot == 0).
    das::nnb::HybridNnbOptions20 opts2Only{};
    opts2Only.allOutPly2TopK = das::nnb::ALL_OUT_PLY2_ALL_MOVES;
    const auto ch2Only = das::nnb::chooseHybridNnbMove20(shaft, 0 /* I */, das::GRAVITY_L19, 0.995,
                                                         das::DiscountMode::PerPiece, nullptr,
                                                         &negNn, 0.15, pl, opts2Only);
    CHECK(ch2Only.hasMove && ch2Only.allOut && ch2Only.usedPly2 && !ch2Only.usedPly3);
    CHECK(ch2Only.linesCleared == 0 && ch2Only.move.rot == 0 && ch2Only.chosenScore == 0.0);

    // 3-ply detects ply-3 spawn death on rot == 0 and switches to vertical I (rot == 1).
    das::nnb::HybridNnbOptions20 optsDeath{};
    optsDeath.allOutPly2TopK = das::nnb::ALL_OUT_PLY2_ALL_MOVES;
    optsDeath.allOutPly3BeamK1 = 16;
    optsDeath.allOutPly3BeamK2 = 32;
    const auto chSafe = das::nnb::chooseHybridNnbMove20(shaft, 0 /* I */, das::GRAVITY_L19, 0.995,
                                                        das::DiscountMode::PerPiece, nullptr,
                                                        &negNn, 0.15, pl, optsDeath);
    CHECK(chSafe.hasMove && chSafe.allOut && chSafe.usedPly2 && chSafe.usedPly3);
    CHECK(chSafe.linesCleared == 0 && chSafe.move.rot == 1 && chSafe.chosenScore == 0.0);
  }

  printf("  [PASS] Test 6: 3-ply allOut beam expectimax (CLI, strict top-K, TB3, NES Markov, "
         "ply-3 death)\n");
}

void testDistillationTrainingAndEvaluation(const std::filesystem::path &tmpDir) {
  ++gTestsRun;
  const auto keys = buildSmallTestKeys();

  for (auto mode : {das::nnb::NnbMode::Scalar, das::nnb::NnbMode::Piece}) {
    const das::RngMode rngMode =
        (mode == das::nnb::NnbMode::Scalar) ? das::RngMode::Uniform : das::RngMode::Nes;
    das::nnb::NnbSolveConfig20 scfg;
    scfg.mode = mode;
    scfg.base.rngMode = rngMode;
    scfg.base.level = 19;
    scfg.base.gamma = 0.96;
    scfg.base.discountMode = das::DiscountMode::PerLine;
    scfg.base.tolerance = 1e-10;
    scfg.base.minParallelBoards = 1;
    scfg.base.numThreads = 2;

    const auto solved = das::nnb::solve20NnbMPI(keys, scfg);
    CHECK(solved.ok && solved.converged);

    const std::string tbPath =
        (tmpDir / (mode == das::nnb::NnbMode::Scalar ? "distill_s.tb" : "distill_p.tb")).string();
    const auto hdr =
        das::nnb::makeNnbHeader(keys.size(), mode, rngMode, 19, 0.96, das::DiscountMode::PerLine,
                                solved.emptyBoardValue, solved.bellmanResidual);
    CHECK(das::nnb::writeNnbTablebase(tbPath, hdr, keys, solved.values));

    das::nnb::IndexedNnbTablebase tb;
    CHECK(tb.load(tbPath));

    // Round-0 sampling (guideNn == nullptr) with non-divisible maxDecisions=127 across 4 threads.
    das::nnb::NnbDistillSampleConfig20 sampleCfg{};
    sampleCfg.numGames = 200;
    sampleCfg.maxDecisions = 127;
    sampleCfg.maxPiecesPerGame = 50;
    sampleCfg.numThreads = 4;
    sampleCfg.baseSeed = 50000ULL + static_cast<uint64_t>(mode);

    std::vector<das::nnb::NnbLabeledDecision20> trainData;
    das::nnb::NnbDistillSampleStats20 st{};
    das::nnb::sampleDistillDatasetNnb20(tb, nullptr, sampleCfg, trainData, st);

    CHECK(trainData.size() == 127);
    CHECK(st.decisions == trainData.size());
    CHECK(st.withRanking > 0); // Must preserve ranking signal on Round 0 even with partial OUT!

    // Verify statsOut exactness under truncation & zero playable fitsKey==true 0.0 supervision.
    size_t chkParent = 0, chkRank = 0, chkSup = 0, chkTerm = 0;
    for (const auto &d : trainData) {
      if (d.boardInTb) {
        ++chkParent;
      }
      if (d.hasRankingSignal) {
        ++chkRank;
      }
      for (const auto &mv : d.moves) {
        CHECK(mv.superviseChildVal);
        ++chkSup;
        das::BoardKey k{};
        const bool fits = das::encodeBoardKey(mv.afterRows.data(), k);
        const bool inTb = fits && (tb.findBoardId(k) != das::INVALID_BOARD_ID);
        if (mv.isTerminal) {
          ++chkTerm;
          CHECK(!inTb);
          CHECK(!fits
                || !das::nnb::anyPieceHasLegalMove10Hz(mv.afterRows.data(), das::GRAVITY_L19));
          CHECK(mv.childValTarget == 0.0);
        } else {
          CHECK(inTb); // Playable fitsKey==true out-of-TB boards must NEVER enter dec.moves!
        }
      }
    }
    CHECK(st.parentInTb == chkParent);
    CHECK(st.withRanking == chkRank);
    CHECK(st.supervisedChildren == chkSup);
    CHECK(st.terminalChildren == chkTerm);

    // Train small NNUE and verify valMAE and valRMSE decrease cleanly.
    const int outDim = static_cast<int>(mode);
    das::nnb::NnbDasNet net;
    net.initRandom(16, 8, outDim, rngMode, 7777ULL + static_cast<uint64_t>(outDim));
    const auto before =
        das::nnb::evaluateNnbDasNet(net, trainData, 0.96, das::DiscountMode::PerLine, 2);
    CHECK(std::isfinite(before.valMae) && std::isfinite(before.valRmse));

    das::NnTrainConfig20 tcfg{};
    tcfg.h1 = 16;
    tcfg.h2 = 8;
    tcfg.gamma = 0.96;
    tcfg.discountMode = das::DiscountMode::PerLine;
    tcfg.epochs = 12;
    tcfg.batchSize = 16;
    tcfg.lr = 1e-2;
    tcfg.minLr = 1e-3;
    tcfg.verbose = false;
    tcfg.numThreads = 2;
    tcfg.seed = 8888ULL + static_cast<uint64_t>(outDim);

    das::nnb::trainNnbDasNet(net, trainData, trainData, tcfg, outDim, rngMode);
    das::NnCalibrationStats20 cal{};
    const auto after =
        das::nnb::evaluateNnbDasNet(net, trainData, 0.96, das::DiscountMode::PerLine, 2, &cal);
    CHECK(std::isfinite(after.valMae) && std::isfinite(after.valRmse));
    CHECK(after.valMae < before.valMae);
    CHECK(after.valRmse < before.valRmse);
    CHECK(cal.all.outputs > 0);

    // Round-1+ guided sampling must STILL never include playable out-of-TB moves in dec.moves!
    std::vector<das::nnb::NnbLabeledDecision20> guidedData;
    das::nnb::NnbDistillSampleStats20 gst{};
    das::nnb::sampleDistillDatasetNnb20(tb, &net, sampleCfg, guidedData, gst);
    CHECK(!guidedData.empty() && gst.decisions == guidedData.size());
    for (const auto &d : guidedData) {
      for (const auto &mv : d.moves) {
        CHECK(mv.superviseChildVal);
        das::BoardKey k{};
        const bool fits = das::encodeBoardKey(mv.afterRows.data(), k);
        const bool inTb = fits && (tb.findBoardId(k) != das::INVALID_BOARD_ID);
        if (!inTb) {
          CHECK(mv.isTerminal);
          CHECK(!fits
                || !das::nnb::anyPieceHasLegalMove10Hz(mv.afterRows.data(), das::GRAVITY_L19));
        }
      }
    }

    // Overflowing scaledOutputCopy must return unloaded net; NaN weights must return NaN cleanly.
    net.params[net.offB3()] = 1e30f;
    const auto badScaled = net.scaledOutputCopy(1e20f);
    CHECK(!badScaled.isLoaded());
    net.params[net.offB3()] = std::numeric_limits<float>::quiet_NaN();
    const auto nanMetrics =
        das::nnb::evaluateNnbDasNet(net, trainData, 0.96, das::DiscountMode::PerLine, 2, &cal);
    CHECK(std::isnan(nanMetrics.valMae) && std::isnan(nanMetrics.valRmse));
  }

  printf("  [PASS] Test 7: Distillation sampling (Round 0 & guided), training, & evaluation\n");
}

void testDigSuiteFormatAndPlayability(const std::filesystem::path &tmpDir) {
  ++gTestsRun;

  // Build two states: one clean playable board and one >=10-hole board outside K16-Opt2c.
  das::nnb::DigState20 s0{};
  s0.rows[18] = 0x3F0U;
  s0.rows[19] = 0x3E0U;
  s0.curPiece = 4;  // T
  s0.prevPiece = 1; // O
  s0.maxHeight = das::nnb::boardMaxHeight20(s0.rows);
  s0.numHoles = das::nnb::countBoardHoles20(s0.rows);
  s0.sourceGame = 7U;
  CHECK(s0.maxHeight == 2 && s0.numHoles == 1);
  CHECK(das::nnb::isPlayableDigState20(das::Board20::fromRows(s0.rows), s0.curPiece,
                                       das::GRAVITY_L19));

  das::nnb::DigState20 s1{};
  for (int r = 8; r < das::BOARD_ROWS; ++r) {
    s1.rows[r] = (r == 8) ? 0x3FEU : 0x2AAU; // 11 rows x 4 holes under row 8 -> >10 holes!
  }
  s1.curPiece = 0; // I
  s1.prevPiece = -1;
  s1.maxHeight = das::nnb::boardMaxHeight20(s1.rows);
  s1.numHoles = das::nnb::countBoardHoles20(s1.rows);
  s1.sourceGame = 42U;
  CHECK(s1.maxHeight == 12 && s1.numHoles >= 10);
  das::BoardKey k1{};
  CHECK(!das::encodeBoardKey(s1.rows, k1)); // Confirms raw SRDIG001 preserves !fitsKey boards!
  CHECK(das::nnb::isPlayableDigState20(das::Board20::fromRows(s1.rows), s1.curPiece,
                                       das::GRAVITY_L19));

  // Case (a): 0 legal moves (solid board) fails isPlayableDigState20.
  uint16_t deadRows[das::BOARD_ROWS];
  std::fill(deadRows, deadRows + das::BOARD_ROWS, das::FULL_ROW_MASK);
  CHECK(!das::nnb::isPlayableDigState20(das::Board20::fromRows(deadRows), 0, das::GRAVITY_L19));

  // Case (b): Exactly 1 legal move (O-piece trapped in 2-wide center shaft cols 4..5) fails.
  uint16_t oneMoveRows[das::BOARD_ROWS];
  std::fill(oneMoveRows, oneMoveRows + das::BOARD_ROWS, static_cast<uint16_t>(0x3CFU));
  const das::Board20 oneMoveBoard = das::Board20::fromRows(oneMoveRows);
  das::PlacementList plCheck;
  das::findPlacements10Hz(oneMoveBoard, 1 /*O*/, das::GRAVITY_L19, plCheck);
  CHECK(plCheck.count == 1);
  CHECK(!das::nnb::isPlayableDigState20(oneMoveBoard, 1 /*O*/, das::GRAVITY_L19));

  // Case (c): >=2 legal ply-1 moves, but every landing blocks spawn cols 4..5 on row 0 so all
  // 7 next pieces die on ply 2 -> must fail isPlayableDigState20.
  uint16_t ply2DeadRows[das::BOARD_ROWS];
  ply2DeadRows[0] = 0x000U;
  for (int r = 1; r < das::BOARD_ROWS; ++r) {
    ply2DeadRows[r] = 0x3FEU; // Row 1 blocks cols 0..8; I-piece horizontal lands on row 0!
  }
  const das::Board20 ply2DeadBoard = das::Board20::fromRows(ply2DeadRows);
  das::findPlacements10Hz(ply2DeadBoard, 0 /*I*/, das::GRAVITY_L19, plCheck);
  CHECK(plCheck.count >= 2);
  CHECK(!das::nnb::isPlayableDigState20(ply2DeadBoard, 0 /*I*/, das::GRAVITY_L19));

  // Round-trip write & load via makeDigSuiteHeader.
  const das::nnb::DigSuiteHeader hdr = das::nnb::makeDigSuiteHeader(
      2U, 19, das::RngMode::Nes, das::DiscountMode::PerLine, 0.95, 40000000ULL);
  const std::string path = (tmpDir / "test_dig.dig.bin").string();
  std::string err;
  CHECK(das::nnb::writeDigSuite(path, hdr, {s0, s1}, &err));
  das::nnb::DigSuiteHeader loadedHdr{};
  std::vector<das::nnb::DigState20> loaded;
  CHECK(das::nnb::loadDigSuite(path, loadedHdr, loaded, &err));
  CHECK(loadedHdr.count == 2U && loaded.size() == 2U && loadedHdr.gamma == 0.95);
  CHECK(std::memcmp(&loaded[0], &s0, sizeof(s0)) == 0);
  CHECK(std::memcmp(&loaded[1], &s1, sizeof(s1)) == 0);

  // Symmetric writer validation rejects invalid records and headers upfront.
  const std::string badPath = (tmpDir / "bad_dig.dig.bin").string();
  {
    das::nnb::DigState20 badBits = s0;
    badBits.rows[19] = 0x400U;
    CHECK(!das::nnb::writeDigSuite(badPath, hdr, {badBits, s1}, &err));

    das::nnb::DigState20 fullRow = s0;
    fullRow.rows[19] = das::FULL_ROW_MASK;
    CHECK(!das::nnb::writeDigSuite(badPath, hdr, {fullRow, s1}, &err));

    das::nnb::DigState20 badPiece = s0;
    badPiece.curPiece = 7;
    CHECK(!das::nnb::writeDigSuite(badPath, hdr, {badPiece, s1}, &err));

    das::nnb::DigSuiteHeader badMagic = hdr;
    badMagic.magic[7] = '9';
    CHECK(!das::nnb::writeDigSuite(badPath, badMagic, {s0, s1}, &err));

    das::nnb::DigSuiteHeader badRes = hdr;
    badRes.reserved0 = 1U;
    CHECK(!das::nnb::writeDigSuite(badPath, badRes, {s0, s1}, &err));
  }

  // Hostile raw-file rejection & transactional preservation of loadedHdr/loaded on every failure.
  auto writeRaw = [&](const das::nnb::DigSuiteHeader &h, const std::vector<das::nnb::DigState20> &v,
                      size_t extraBytes = 0) {
    std::ofstream out(badPath, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char *>(&h), sizeof(h));
    if (!v.empty()) {
      out.write(reinterpret_cast<const char *>(v.data()),
                static_cast<std::streamsize>(v.size() * sizeof(das::nnb::DigState20)));
    }
    for (size_t i = 0; i < extraBytes; ++i) {
      out.put('\0');
    }
  };
  auto checkHostileFailsTransactionally = [&]() {
    CHECK(!das::nnb::loadDigSuite(badPath, loadedHdr, loaded, &err));
    CHECK(loadedHdr.count == 2U && loaded.size() == 2U);
    CHECK(std::memcmp(&loaded[0], &s0, sizeof(s0)) == 0);
  };

  {
    das::nnb::DigSuiteHeader h = hdr;
    h.magic[0] = 'X';
    writeRaw(h, {s0, s1});
    checkHostileFailsTransactionally();
  }
  {
    das::nnb::DigSuiteHeader h = hdr;
    h.version = 99U;
    writeRaw(h, {s0, s1});
    checkHostileFailsTransactionally();
  }
  {
    das::nnb::DigSuiteHeader h = hdr;
    h.count = 0U;
    writeRaw(h, {});
    checkHostileFailsTransactionally();
  }
  {
    das::nnb::DigSuiteHeader h = hdr;
    h.reserved0 = 42U;
    writeRaw(h, {s0, s1});
    checkHostileFailsTransactionally();
  }
  {
    das::nnb::DigSuiteHeader h = hdr;
    h.gamma = std::numeric_limits<double>::quiet_NaN();
    writeRaw(h, {s0, s1});
    checkHostileFailsTransactionally();
  }
  {
    writeRaw(hdr, {s0, s1}, 1); // Oversized file
    checkHostileFailsTransactionally();
  }
  {
    das::nnb::DigState20 badBits = s0;
    badBits.rows[19] = 0x400U;
    writeRaw(hdr, {badBits, s1});
    checkHostileFailsTransactionally();
  }
  {
    das::nnb::DigState20 fullRow = s0;
    fullRow.rows[19] = das::FULL_ROW_MASK;
    writeRaw(hdr, {fullRow, s1});
    checkHostileFailsTransactionally();
  }
  {
    das::nnb::DigState20 badPiece = s0;
    badPiece.prevPiece = 7;
    writeRaw(hdr, {badPiece, s1});
    checkHostileFailsTransactionally();
  }

  printf("  [PASS] Test 8: SRDIG001 dig suite I/O, !fitsKey preservation & playability guards\n");
}

void testDigTeacherFormatAndWeightedGrad(const std::filesystem::path &tmpDir) {
  ++gTestsRun;

  // 1. Build a 2-decision SRDIGT01 dataset (game 0 -> val under valMod=2, game 1 -> train),
  //    including a >=10-hole !fitsKey board and distinct Bellman vs Rollout rankings on Tier 3.
  das::nnb::DigTeacherDataset ds{};
  das::nnb::DigTeacherDecisionRec d0{};
  d0.rows[18] = 0x3F0U;
  d0.rows[19] = 0x3E0U;
  d0.moveOffset = 0U;
  d0.moveCount = 2U;
  d0.curPiece = 4; // T
  d0.crisisTier = 1U;
  d0.hasRolloutQ = 0U;
  d0.sourceGame = 0U;
  d0.vParentBellman = 2.1f;

  das::nnb::DigTeacherDecisionRec d1{};
  for (int r = 8; r < das::BOARD_ROWS; ++r) {
    d1.rows[r] = (r == 8) ? 0x3FEU : 0x2AAU; // >=10 holes (!fitsKey)
  }
  das::BoardKey kCheck{};
  CHECK(!das::encodeBoardKey(d1.rows, kCheck));
  d1.moveOffset = 2U;
  d1.moveCount = 2U;
  d1.curPiece = 0; // I
  d1.crisisTier = 3U;
  d1.hasRolloutQ = 1U;
  d1.sourceGame = 1U;
  d1.vParentBellman = 1.4f;

  das::nnb::DigTeacherMoveRec m0{};
  m0.afterRows[19] = 0x3E0U;
  m0.linesCleared = 1U;
  m0.flags = das::nnb::DIG_MOVE_FLAG_IN_TB | das::nnb::DIG_MOVE_FLAG_SUPERVISED;
  m0.contBellman = 2.10f;
  m0.qBellman = 2.0283333f;
  m0.qRollout = 0.0f;

  das::nnb::DigTeacherMoveRec m1{};
  m1.afterRows[18] = 0x3F0U;
  m1.afterRows[19] = 0x3E0U;
  m1.linesCleared = 0U;
  m1.flags = das::nnb::DIG_MOVE_FLAG_SUPERVISED;
  m1.contBellman = 1.50f;
  m1.qBellman = 1.50f;
  m1.qRollout = 0.0f;

  das::nnb::DigTeacherMoveRec m2{};
  std::memcpy(m2.afterRows, d1.rows, sizeof(d1.rows));
  m2.linesCleared = 0U;
  m2.flags = das::nnb::DIG_MOVE_FLAG_SUPERVISED;
  m2.contBellman = 1.40f;
  m2.qBellman = 1.40f;
  m2.qRollout = 0.80f; // Rollout ranks m3 above m2, Bellman ranks m2 above m3!

  das::nnb::DigTeacherMoveRec m3{};
  m3.afterRows[17] = 0x3FEU;
  m3.afterRows[18] = 0x2AAU;
  m3.afterRows[19] = 0x2AAU;
  m3.linesCleared = 1U;
  m3.flags = das::nnb::DIG_MOVE_FLAG_SUPERVISED;
  m3.contBellman = 1.10f;
  m3.qBellman = 1.0783333f;
  m3.qRollout = 1.65f;

  ds.decisions = {d0, d1};
  ds.moves = {m0, m1, m2, m3};
  ds.header =
      das::nnb::makeDigTeacherHeader(2U, 4U, 19, das::RngMode::Nes, das::DiscountMode::PerLine,
                                     das::nnb::NnbMode::Piece, 0.95, 60000000ULL, 10U, 64U);

  const std::string path = (tmpDir / "test_dig_teacher.bin").string();
  std::string err;
  CHECK(das::nnb::writeDigTeacherDataset(path, ds, &err));

  das::nnb::DigTeacherDataset loaded{};
  CHECK(das::nnb::loadDigTeacherDataset(path, loaded, &err));
  CHECK(loaded.header.numDecisions == 2U && loaded.header.totalMoves == 4U);
  CHECK(std::memcmp(&loaded.decisions[1], &d1, sizeof(d1)) == 0);
  CHECK(std::memcmp(&loaded.moves[2], &m2, sizeof(m2)) == 0);

  // 2. Symmetric writer rejection & raw-byte hostile-file transactional load preservation.
  const std::string badPath = (tmpDir / "bad_dig_teacher.bin").string();
  {
    auto badDs = ds;
    badDs.moves[0].contBellman = -0.1f;
    CHECK(!das::nnb::writeDigTeacherDataset(badPath, badDs, &err));

    auto badFull = ds;
    badFull.moves[1].afterRows[19] = das::FULL_ROW_MASK;
    CHECK(!das::nnb::writeDigTeacherDataset(badPath, badFull, &err));

    auto badOff = ds;
    badOff.decisions[1].moveOffset = 3U;
    CHECK(!das::nnb::writeDigTeacherDataset(badPath, badOff, &err));
  }
  auto writeRawT = [&](const das::nnb::DigTeacherDataset &x, size_t extra = 0) {
    std::ofstream out(badPath, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char *>(&x.header), sizeof(x.header));
    out.write(
        reinterpret_cast<const char *>(x.decisions.data()),
        static_cast<std::streamsize>(x.decisions.size() * sizeof(das::nnb::DigTeacherDecisionRec)));
    out.write(reinterpret_cast<const char *>(x.moves.data()),
              static_cast<std::streamsize>(x.moves.size() * sizeof(das::nnb::DigTeacherMoveRec)));
    for (size_t i = 0; i < extra; ++i) {
      out.put('\0');
    }
  };
  auto checkHostilePreserves = [&]() {
    CHECK(!das::nnb::loadDigTeacherDataset(badPath, loaded, &err));
    CHECK(loaded.header.numDecisions == 2U
          && loaded.decisions.size() == 2U
          && loaded.moves.size() == 4U);
  };
  {
    auto x = ds;
    x.header.magic[7] = '9';
    writeRawT(x);
    checkHostilePreserves();
  }
  {
    auto x = ds;
    x.header.reserved0 = 1U;
    writeRawT(x);
    checkHostilePreserves();
  }
  {
    auto x = ds;
    x.moves[2].qRollout = std::numeric_limits<float>::quiet_NaN();
    writeRawT(x);
    checkHostilePreserves();
  }
  {
    writeRawT(ds, 1); // Oversized
    checkHostilePreserves();
  }

  // 3. Disjoint split & Bellman vs Rollout rank-source check.
  std::vector<das::nnb::NnbLabeledDecision20> trBell, vaBell, trRoll, vaRoll;
  std::vector<uint8_t> vaTiers;
  das::nnb::DigTeacherSplitStats stBell{}, stRoll{};
  das::nnb::splitDigTeacherToLabeled(loaded, das::nnb::DigRankSource::Bellman, 2U, trBell, vaBell,
                                     &vaTiers, &stBell);
  das::nnb::splitDigTeacherToLabeled(loaded, das::nnb::DigRankSource::Rollout, 2U, trRoll, vaRoll,
                                     nullptr, &stRoll);
  CHECK(trBell.size() == 1U && vaBell.size() == 1U && vaTiers.size() == 1U && vaTiers[0] == 1U);
  CHECK(stBell.rolloutRankedCount == 0U && stRoll.rolloutRankedCount == 1U);
  // Bellman keeps qBellman; Rollout switches qStar to qRollout while preserving contBellman!
  CHECK(std::abs(trBell[0].moves[0].qStar - 1.40) < 1e-5);
  CHECK(std::abs(trRoll[0].moves[0].qStar - 0.80) < 1e-5);
  CHECK(std::abs(trRoll[0].moves[1].qStar - 1.65) < 1e-5);
  CHECK(std::abs(trRoll[0].moves[0].childValTarget - 1.40) < 1e-5);
  CHECK(std::abs(trRoll[0].moves[1].childValTarget - 1.10) < 1e-5);

  // 4. Exact finite-difference gradient check with non-unit sampleWeight (0.5 and 3.25).
  das::nnb::NnbDasNet net;
  net.initRandom(8, 6, 7, das::RngMode::Nes, 7777ULL);
  std::vector<das::nnb::NnbLabeledDecision20> wData = {vaBell[0], trRoll[0]};
  wData[0].boardInTb = true;
  for (int p = 0; p < das::NUM_PIECES; ++p) {
    wData[0].vStar[static_cast<size_t>(p)] = 2.0f + 0.05f * static_cast<float>(p);
  }
  wData[0].sampleWeight = 0.5f;
  wData[1].sampleWeight = 3.25f;

  das::NnTrainConfig20 tcfg{};
  tcfg.h1 = 8;
  tcfg.h2 = 6;
  tcfg.gamma = 0.95;
  tcfg.discountMode = das::DiscountMode::PerLine;
  tcfg.valWeight = 1.5;
  tcfg.childValWeight = 1.0;
  tcfg.rankWeight = 4.0;
  tcfg.huberDelta = 0.5;
  tcfg.overestWeight = 1.0;
  tcfg.temperature = 0.35;

  const int idxs[2] = {0, 1};
  std::vector<double> grad(net.params.size(), 0.0);
  das::detail::WorkerTrainScratch sc;
  const double baseLoss =
      das::nnb::detail::computeNnbBatchSliceLossAndGrad(net, wData, idxs, 2, tcfg, grad, sc);
  CHECK(std::isfinite(baseLoss) && baseLoss > 0.0);

  // Exact algebraic linearity check across ALL parameters:
  // L(w0*d0 + w1*d1) == w0*L(d0) + w1*L(d1) and grad == w0*g0 + w1*g1 down to 1e-11!
  std::vector<das::nnb::NnbLabeledDecision20> unitData = wData;
  unitData[0].sampleWeight = 1.0f;
  unitData[1].sampleWeight = 1.0f;
  const int idx0[1] = {0};
  const int idx1[1] = {1};
  std::vector<double> g0(net.params.size(), 0.0), g1(net.params.size(), 0.0);
  const double l0 =
      das::nnb::detail::computeNnbBatchSliceLossAndGrad(net, unitData, idx0, 1, tcfg, g0, sc);
  const double l1 =
      das::nnb::detail::computeNnbBatchSliceLossAndGrad(net, unitData, idx1, 1, tcfg, g1, sc);
  CHECK(std::abs(baseLoss - (0.5 * l0 + 3.25 * l1)) < 1e-11);
  for (size_t pIdx = 0; pIdx < net.params.size(); ++pIdx) {
    CHECK(std::abs(grad[pIdx] - (0.5 * g0[pIdx] + 3.25 * g1[pIdx])) < 1e-11);
  }

  // Smooth finite-difference parity check across sampled indices in all 6 blocks.
  constexpr float eps = 2e-4f;
  std::vector<double> dummyGrad(net.params.size(), 0.0);
  int smoothChecked = 0;
  for (size_t pIdx = 0; pIdx < net.params.size(); pIdx += 19) {
    const float orig = net.params[pIdx];
    net.params[pIdx] = orig + eps;
    const double lp =
        das::nnb::detail::computeNnbBatchSliceLossAndGrad(net, wData, idxs, 2, tcfg, dummyGrad, sc);
    net.params[pIdx] = orig - eps;
    const double lm =
        das::nnb::detail::computeNnbBatchSliceLossAndGrad(net, wData, idxs, 2, tcfg, dummyGrad, sc);
    net.params[pIdx] = orig;
    const double numG = (lp - lm) / (2.0 * static_cast<double>(eps));
    const double fwdG = (lp - baseLoss) / static_cast<double>(eps);
    const double bwdG = (baseLoss - lm) / static_cast<double>(eps);
    const double anaG = grad[pIdx];
    const double tol = 3e-3 * (1.0 + std::max(std::abs(anaG), std::abs(numG)));
    if (std::abs(fwdG - bwdG) <= 2.0 * tol) {
      CHECK(std::abs(numG - anaG) <= tol);
      ++smoothChecked;
    }
  }
  CHECK(smoothChecked >= 50);

  // Verify sampleWeight == 0.0f skips the decision completely and valMod == 0 routes all to train.
  {
    auto zeroW = wData;
    zeroW[1].sampleWeight = 0.0f;
    std::vector<double> gZ(net.params.size(), 0.0);
    const double lZ =
        das::nnb::detail::computeNnbBatchSliceLossAndGrad(net, zeroW, idxs, 2, tcfg, gZ, sc);
    CHECK(std::abs(lZ - 0.5 * l0) < 1e-11);
    for (size_t pIdx = 0; pIdx < net.params.size(); ++pIdx) {
      CHECK(std::abs(gZ[pIdx] - 0.5 * g0[pIdx]) < 1e-11);
    }
    std::vector<das::nnb::NnbLabeledDecision20> trAll, vaNone;
    das::nnb::splitDigTeacherToLabeled(loaded, das::nnb::DigRankSource::Bellman, 0U, trAll, vaNone);
    CHECK(trAll.size() == 2U && vaNone.empty());
  }

  // Verify evaluateDigTeacherSplit (including defensive tier=0 non-double-count).
  const auto rep =
      das::nnb::evaluateDigTeacherSplit(net, vaBell, vaTiers, 0.95, das::DiscountMode::PerLine, 2);
  CHECK(rep.all.decisions == 1U && rep.all.children == 2U && std::isfinite(rep.all.childMae));
  CHECK(rep.tier[1].decisions == 1U && rep.tier[1].children == 2U);
  const std::vector<uint8_t> zeroTier = {0U};
  const auto repZero =
      das::nnb::evaluateDigTeacherSplit(net, vaBell, zeroTier, 0.95, das::DiscountMode::PerLine, 1);
  CHECK(repZero.all.decisions == 1U && repZero.all.children == 2U);

  // Verify evalPostLockExpectimax2PlyBeam direct TB short-circuit & anyBestTb propagation.
  {
    const das::Board20 empty = das::Board20::empty();
    das::PlacementList plO;
    das::findPlacements10Hz(empty, 1 /*O*/, das::GRAVITY_L19, plO);
    uint16_t rO[das::BOARD_ROWS];
    das::applyPlacement20(empty, 1, plO.data[0].rot, plO.data[0].x, plO.data[0].y, rO);
    das::BoardKey kO{};
    CHECK(das::encodeBoardKey(rO, kO));
    std::vector<double> valsO(das::NUM_PIECES, 0.0);
    valsO[1 /*O*/] = 10.0;
    das::nnb::IndexedNnbTablebase tbO;
    writeAndLoadTestTb(tmpDir, "beam2ply_tb_shortcircuit.nnb.tb.bin", das::nnb::NnbMode::Piece,
                       das::RngMode::Nes, 0.95, das::DiscountMode::PerLine, {kO}, valsO, tbO);
    const das::nnb::NnbDasNet zeroNn = makeConstTestNet(7, das::RngMode::Nes, 0.0f, 925ULL);
    das::nnb::HybridNnbOptions20 hOpts{};
    das::nnb::detail::HybridSearchCtx20 ctx{};
    ctx.disc = das::StepDiscountTable20::make(0.95, das::DiscountMode::PerLine);
    ctx.tb = &tbO;
    ctx.nn = &zeroNn;
    ctx.opts = &hOpts;
    ctx.clampedMargin = 0.05;
    ctx.gravity = das::GRAVITY_L19;
    ctx.modelRng = das::RngMode::Nes;
    ctx.hasTb = true;
    ctx.hasNn = true;
    ctx.needKey = true;
    ctx.finiteMargin = true;
    ctx.isPieceModel = true;
    const auto ex = das::nnb::detail::evalPostLockExpectimax2PlyBeam(empty, 4 /*T*/, ctx, 2);
    const double pTO = das::pieceTransitionProb(das::RngMode::Nes, 4, 1);
    const double expectedQ = pTO * ctx.disc.f[0] * 10.0;
    CHECK(ex.anyBestTb);
    CHECK(std::abs(ex.expGrounded - expectedQ) < 1e-5);
    CHECK(std::abs(ex.expNonNeg - expectedQ) < 1e-5);
  }

  printf("  [PASS] Test 9: SRDIGT01 teacher I/O, split/rank-source & weighted gradient parity\n");
}

// ============================================================================
// Test 10: featureVersion=3 digout/surface/reachability features, v2->v3 expansion,
// fast-path 128x64/192x64 parity, SRNNN002 v3 I/O & hostile guards, and smooth active FD grads.
// ============================================================================
void testFeatureVersion3DigFeaturesAndGrads(const std::filesystem::path &tmpDir) {
  ++gTestsRun;
  auto nearF = [](float a, float b) { return std::abs(a - b) < 1e-5f; };
  auto bit = [](int c) -> uint16_t { return static_cast<uint16_t>(1U << (9 - c)); };
  auto makeRow = [](const char (&s)[11]) -> uint16_t {
    uint16_t m = 0U;
    for (int c = 0; c < 10; ++c) {
      if (s[c] == '#') {
        m |= static_cast<uint16_t>(1U << (9 - c));
      }
    }
    return m;
  };

  // 1. Clean empty board: v3 [0..271] bit-identical to v2, every appended slot 0 except flats=1.
  {
    uint16_t empty[das::BOARD_ROWS] = {};
    float x2[das::nnb::NNB_INPUT_DIM_V2];
    float x3[das::nnb::NNB_INPUT_DIM_V3];
    das::nnb::extractNnbFeatures20(empty, das::nnb::NNB_FEATURE_VERSION_V2, x2);
    das::nnb::extractNnbFeatures20(empty, das::nnb::NNB_FEATURE_VERSION_V3, x3);
    CHECK(std::memcmp(x2, x3, sizeof(x2)) == 0);
    for (int i = das::nnb::NNB_INPUT_DIM_V2; i < das::nnb::NNB_INPUT_DIM_V3; ++i) {
      const float expected = (i == das::nnb::NNB_V3_FLAT_SPOTS_OFF) ? 1.0f : 0.0f;
      CHECK(nearF(x3[i], expected));
    }
  }

  // 2. Full upward burial scan skipping intermediate empty hole row in same column.
  {
    uint16_t rows[das::BOARD_ROWS] = {};
    rows[14] = makeRow(".###......"); // col 2 filled (burial #1, hw row 14)
    rows[15] = makeRow(".###......"); // col 2 filled (burial #2, hw row 15)
    rows[16] = makeRow(".#.#......"); // col 2 hole (not filled -> not hw row)
    rows[17] = makeRow(".###......"); // col 2 filled (burial #3, hw row 17)
    rows[18] = makeRow(".#.#......"); // col 2 lowest true hole
    rows[19] = makeRow("########.#");
    float x3[das::nnb::NNB_INPUT_DIM_V3];
    das::nnb::extractNnbFeatures20(rows, das::nnb::NNB_FEATURE_VERSION_V3, x3);
    CHECK(nearF(x3[das::nnb::NNB_V3_HOLE_WEIGHT_OFF], 3.0f / 20.0f));
    CHECK(nearF(x3[das::nnb::NNB_V3_COL_BURIAL_OFF + 2], 3.0f / 20.0f));
    CHECK(nearF(x3[das::nnb::NNB_V3_HW_ROW_MASK_OFF + 14], 1.0f));
    CHECK(nearF(x3[das::nnb::NNB_V3_HW_ROW_MASK_OFF + 15], 1.0f));
    CHECK(nearF(x3[das::nnb::NNB_V3_HW_ROW_MASK_OFF + 16], 0.0f));
    CHECK(nearF(x3[das::nnb::NNB_V3_HW_ROW_MASK_OFF + 17], 1.0f));
    CHECK(nearF(x3[das::nnb::NNB_V3_HW_ROW_MASK_OFF + 18], 0.0f));
    CHECK(nearF(x3[das::nnb::NNB_V3_TRUE_HOLES_OFF], 2.0f / 10.0f));
    CHECK(nearF(x3[das::nnb::NNB_V3_OPEN_OVERHANG_OFF], 0.0f));
  }

  // 3. Sky-open overhang vs. sealed 3-wide cave + col 0 / col 9 no-wraparound guard.
  {
    uint16_t openRows[das::BOARD_ROWS] = {};
    openRows[18] = makeRow("...#......");
    openRows[19] = makeRow("###.......");
    float xOpen[das::nnb::NNB_INPUT_DIM_V3];
    das::nnb::extractNnbFeatures20(openRows, das::nnb::NNB_FEATURE_VERSION_V3, xOpen);
    CHECK(nearF(xOpen[das::nnb::NNB_V3_OPEN_OVERHANG_OFF], 1.0f / 10.0f));
    CHECK(nearF(xOpen[das::nnb::NNB_V3_TRUE_HOLES_OFF], 0.0f));
    CHECK(nearF(xOpen[das::nnb::NNB_V3_HOLE_WEIGHT_OFF], 0.0f));

    uint16_t caveRows[das::BOARD_ROWS] = {};
    caveRows[17] = makeRow("...#####..");
    caveRows[18] = makeRow("...#...#..");
    caveRows[19] = makeRow("#########.");
    float xCave[das::nnb::NNB_INPUT_DIM_V3];
    das::nnb::extractNnbFeatures20(caveRows, das::nnb::NNB_FEATURE_VERSION_V3, xCave);
    CHECK(nearF(xCave[das::nnb::NNB_V3_OPEN_OVERHANG_OFF], 0.0f));
    CHECK(nearF(xCave[das::nnb::NNB_V3_TRUE_HOLES_OFF], 3.0f / 10.0f));
    CHECK(nearF(xCave[das::nnb::NNB_V3_HOLE_WEIGHT_OFF], 1.0f / 20.0f));

    // Col 0 hole with col 1 filled and col 9 sky-open must NOT wrap around into an open overhang.
    uint16_t wrapOpen[das::BOARD_ROWS] = {};
    wrapOpen[17] = makeRow("#########."); // col 9 sky-open
    wrapOpen[18] = makeRow(".########."); // col 0 true hole, col 9 still sky-open
    wrapOpen[19] = makeRow("#########.");
    float xWrapOpen[das::nnb::NNB_INPUT_DIM_V3];
    das::nnb::extractNnbFeatures20(wrapOpen, das::nnb::NNB_FEATURE_VERSION_V3, xWrapOpen);
    CHECK(nearF(xWrapOpen[das::nnb::NNB_V3_OPEN_OVERHANG_OFF], 0.0f));
    CHECK(nearF(xWrapOpen[das::nnb::NNB_V3_TRUE_HOLES_OFF], 1.0f / 10.0f));

    // Consecutive-row holes at col 0 (row 18) and col 9 (row 19) must NOT wrap into diag1/diag2.
    uint16_t wrapDiag[das::BOARD_ROWS] = {};
    wrapDiag[17] = makeRow("########.#"); // cols 0..7 and 9 filled
    wrapDiag[18] = makeRow(".#########"); // only col 0 is a hole
    wrapDiag[19] = makeRow("#########."); // only col 9 is a hole
    float xWrapDiag[das::nnb::NNB_INPUT_DIM_V3];
    das::nnb::extractNnbFeatures20(wrapDiag, das::nnb::NNB_FEATURE_VERSION_V3, xWrapDiag);
    CHECK(nearF(xWrapDiag[das::nnb::NNB_V3_OPEN_OVERHANG_OFF], 0.0f));
    CHECK(nearF(xWrapDiag[das::nnb::NNB_V3_TRUE_HOLES_OFF], 2.0f / 10.0f));
    CHECK(nearF(xWrapDiag[das::nnb::NNB_V3_DIAG_ADJ1_OFF], 0.0f));
    CHECK(nearF(xWrapDiag[das::nnb::NNB_V3_DIAG_ADJ2_OFF], 0.0f));
  }

  // 4. Swiss cheese, vertical shaft, single-row multi-hole, tight/2-apart/far alternating shelves.
  {
    uint16_t singleRow[das::BOARD_ROWS] = {};
    singleRow[18] = makeRow("#########.");
    singleRow[19] = makeRow("##....###.");
    float xS[das::nnb::NNB_INPUT_DIM_V3];
    das::nnb::extractNnbFeatures20(singleRow, das::nnb::NNB_FEATURE_VERSION_V3, xS);
    CHECK(nearF(xS[das::nnb::NNB_V3_HOLE_CAP_ROWS_OFF], 1.0f / 10.0f));
    CHECK(nearF(xS[das::nnb::NNB_V3_HOLE_CAP_COUNT_OFF], 4.0f / 10.0f));
    CHECK(nearF(xS[das::nnb::NNB_V3_DIAG_ADJ1_OFF], 0.0f));
    CHECK(nearF(xS[das::nnb::NNB_V3_DIAG_ADJ2_OFF], 0.0f));

    uint16_t shaft[das::BOARD_ROWS] = {};
    shaft[15] = makeRow("#########.");
    for (int r = 16; r <= 19; ++r) {
      shaft[r] = makeRow("##.######.");
    }
    float xV[das::nnb::NNB_INPUT_DIM_V3];
    das::nnb::extractNnbFeatures20(shaft, das::nnb::NNB_FEATURE_VERSION_V3, xV);
    CHECK(nearF(xV[das::nnb::NNB_V3_HOLE_CAP_ROWS_OFF], 1.0f / 10.0f));
    CHECK(nearF(xV[das::nnb::NNB_V3_HOLE_CAP_COUNT_OFF], 1.0f / 10.0f));
    CHECK(nearF(xV[das::nnb::NNB_V3_DIAG_ADJ1_OFF], 0.0f));
    CHECK(nearF(xV[das::nnb::NNB_V3_DIAG_ADJ2_OFF], 0.0f));

    uint16_t tight[das::BOARD_ROWS] = {};
    tight[15] = makeRow("#######...");
    tight[16] = makeRow("##.####...");
    tight[17] = makeRow("#.#####...");
    tight[18] = makeRow("##.####...");
    tight[19] = makeRow("#.#######.");
    float xT[das::nnb::NNB_INPUT_DIM_V3];
    das::nnb::extractNnbFeatures20(tight, das::nnb::NNB_FEATURE_VERSION_V3, xT);
    CHECK(nearF(xT[das::nnb::NNB_V3_HOLE_CAP_ROWS_OFF], 4.0f / 10.0f));
    CHECK(nearF(xT[das::nnb::NNB_V3_HOLE_CAP_COUNT_OFF], 4.0f / 10.0f));
    CHECK(nearF(xT[das::nnb::NNB_V3_DIAG_ADJ1_OFF], 3.0f / 10.0f));
    CHECK(nearF(xT[das::nnb::NNB_V3_DIAG_ADJ2_OFF], 0.0f));

    uint16_t twoApart[das::BOARD_ROWS] = {};
    twoApart[15] = makeRow("#######...");
    twoApart[16] = makeRow("###.###...");
    twoApart[17] = makeRow("#.#####...");
    twoApart[18] = makeRow("###.###...");
    twoApart[19] = makeRow("#.#######.");
    float x2A[das::nnb::NNB_INPUT_DIM_V3];
    das::nnb::extractNnbFeatures20(twoApart, das::nnb::NNB_FEATURE_VERSION_V3, x2A);
    CHECK(nearF(x2A[das::nnb::NNB_V3_HOLE_CAP_ROWS_OFF], 4.0f / 10.0f));
    CHECK(nearF(x2A[das::nnb::NNB_V3_HOLE_CAP_COUNT_OFF], 4.0f / 10.0f));
    CHECK(nearF(x2A[das::nnb::NNB_V3_DIAG_ADJ1_OFF], 0.0f));
    CHECK(nearF(x2A[das::nnb::NNB_V3_DIAG_ADJ2_OFF], 3.0f / 10.0f));

    uint16_t farApart[das::BOARD_ROWS] = {};
    farApart[15] = makeRow("#######...");
    farApart[16] = makeRow("#####.#...");
    farApart[17] = makeRow("#.#####...");
    farApart[18] = makeRow("#####.#...");
    farApart[19] = makeRow("#.#######.");
    float xFar[das::nnb::NNB_INPUT_DIM_V3];
    das::nnb::extractNnbFeatures20(farApart, das::nnb::NNB_FEATURE_VERSION_V3, xFar);
    CHECK(nearF(xFar[das::nnb::NNB_V3_HOLE_CAP_ROWS_OFF], 4.0f / 10.0f));
    CHECK(nearF(xFar[das::nnb::NNB_V3_HOLE_CAP_COUNT_OFF], 4.0f / 10.0f));
    CHECK(nearF(xFar[das::nnb::NNB_V3_DIAG_ADJ1_OFF], 0.0f));
    CHECK(nearF(xFar[das::nnb::NNB_V3_DIAG_ADJ2_OFF], 0.0f));

    // Mutual exclusivity: hole at col 1 below holes at cols 2 & 3 counts in diag1 only, not diag2.
    uint16_t mutexRows[das::BOARD_ROWS] = {};
    mutexRows[17] = makeRow("#########.");
    mutexRows[18] = makeRow("##..#####.");
    mutexRows[19] = makeRow("#.#######.");
    float xM[das::nnb::NNB_INPUT_DIM_V3];
    das::nnb::extractNnbFeatures20(mutexRows, das::nnb::NNB_FEATURE_VERSION_V3, xM);
    CHECK(nearF(xM[das::nnb::NNB_V3_DIAG_ADJ1_OFF], 1.0f / 10.0f));
    CHECK(nearF(xM[das::nnb::NNB_V3_DIAG_ADJ2_OFF], 0.0f));
  }

  // 5. Surface colDiff (clamped [-6, 6]), colWellDepth, and all-height flatSpotCount (H=12..13).
  {
    const int hs[10] = {5, 5, 1, 5, 4, 4, 4, 4, 12, 0};
    uint16_t rows[das::BOARD_ROWS] = {};
    for (int c = 0; c < 10; ++c) {
      for (int r = das::BOARD_ROWS - hs[c]; r < das::BOARD_ROWS; ++r) {
        rows[r] |= bit(c);
      }
    }
    float x3[das::nnb::NNB_INPUT_DIM_V3];
    das::nnb::extractNnbFeatures20(rows, das::nnb::NNB_FEATURE_VERSION_V3, x3);
    CHECK(nearF(x3[das::nnb::NNB_V3_COL_DIFF_OFF + 0], 0.0f));
    CHECK(nearF(x3[das::nnb::NNB_V3_COL_DIFF_OFF + 1], -4.0f / 6.0f));
    CHECK(nearF(x3[das::nnb::NNB_V3_COL_DIFF_OFF + 2], 4.0f / 6.0f));
    CHECK(nearF(x3[das::nnb::NNB_V3_COL_DIFF_OFF + 7], 1.0f));
    CHECK(nearF(x3[das::nnb::NNB_V3_COL_DIFF_OFF + 8], -1.0f));
    CHECK(nearF(x3[das::nnb::NNB_V3_COL_WELL_OFF + 2], 4.0f / 10.0f));
    CHECK(nearF(x3[das::nnb::NNB_V3_COL_WELL_OFF + 9], 1.0f));
    CHECK(nearF(x3[das::nnb::NNB_V3_FLAT_SPOTS_OFF], 4.0f / 9.0f));

    // High-stack sawtooth (H=12..13): 0 flat spots; high-stack paired steps (H=12..13): 4 flat.
    uint16_t saw[das::BOARD_ROWS] = {};
    uint16_t highFlat[das::BOARD_ROWS] = {};
    for (int r = 8; r < 20; ++r) {
      saw[r] = makeRow("#########.");
      highFlat[r] = makeRow("#########.");
    }
    saw[7] = makeRow(".#.#.#.#..");
    highFlat[7] = makeRow(".##..##..."); // pairs (1,2),(3,4),(5,6),(7,8) all at H=12 or H=13
    float xSaw[das::nnb::NNB_INPUT_DIM_V3];
    float xHighFlat[das::nnb::NNB_INPUT_DIM_V3];
    das::nnb::extractNnbFeatures20(saw, das::nnb::NNB_FEATURE_VERSION_V3, xSaw);
    das::nnb::extractNnbFeatures20(highFlat, das::nnb::NNB_FEATURE_VERSION_V3, xHighFlat);
    CHECK(nearF(xSaw[das::nnb::NNB_V3_FLAT_SPOTS_OFF], 0.0f));
    CHECK(nearF(xHighFlat[das::nnb::NNB_V3_FLAT_SPOTS_OFF], 4.0f / 9.0f));
  }

  // 6. Exact L19 10Hz left5 / leftL / right4 envelopes.
  {
    uint16_t rL[das::BOARD_ROWS] = {};
    for (int r = 13; r < 20; ++r) {
      rL[r] = bit(0);
    }
    float xL[das::nnb::NNB_INPUT_DIM_V3];
    das::nnb::extractNnbFeatures20(rL, das::nnb::NNB_FEATURE_VERSION_V3, xL);
    CHECK(nearF(xL[das::nnb::NNB_V3_LEFT5_EXCESS_OFF], 1.0f / 10.0f));
    CHECK(nearF(xL[das::nnb::NNB_V3_LEFT5_BLOCKED_OFF], 1.0f));
    CHECK(nearF(xL[das::nnb::NNB_V3_LEFTL_EXCESS_OFF], 0.0f));
    CHECK(nearF(xL[das::nnb::NNB_V3_LEFTL_BLOCKED_OFF], 0.0f));
    CHECK(nearF(xL[das::nnb::NNB_V3_RIGHT4_BLOCKED_OFF], 0.0f));

    uint16_t rB[das::BOARD_ROWS] = {};
    for (int r = 7; r < 20; ++r) {
      rB[r] |= bit(3);
    }
    for (int r = 3; r < 20; ++r) {
      rB[r] |= bit(6);
    }
    float xB[das::nnb::NNB_INPUT_DIM_V3];
    das::nnb::extractNnbFeatures20(rB, das::nnb::NNB_FEATURE_VERSION_V3, xB);
    CHECK(nearF(xB[das::nnb::NNB_V3_LEFT5_EXCESS_OFF], 3.0f / 10.0f));
    CHECK(nearF(xB[das::nnb::NNB_V3_LEFT5_BLOCKED_OFF], 1.0f));
    CHECK(nearF(xB[das::nnb::NNB_V3_LEFTL_EXCESS_OFF], 3.0f / 10.0f));
    CHECK(nearF(xB[das::nnb::NNB_V3_LEFTL_BLOCKED_OFF], 1.0f));
    CHECK(nearF(xB[das::nnb::NNB_V3_RIGHT4_EXCESS_OFF], 2.0f / 10.0f));
    CHECK(nearF(xB[das::nnb::NNB_V3_RIGHT4_BLOCKED_OFF], 1.0f));
  }

  uint16_t probe[das::BOARD_ROWS] = {};
  probe[15] = makeRow("#######...");
  probe[16] = makeRow("##.####...");
  probe[17] = makeRow("#.#####...");
  probe[18] = makeRow("##.####...");
  probe[19] = makeRow("#.#######.");

  // 7. expandV2ToV3() bit-exact parity, scaledOutputCopy(), and SRNNN002 v3 I/O & hostile guards.
  {
    das::nnb::NnbDasNet netV2;
    netV2.initRandom(128, 64, 7, das::RngMode::Nes, 1001ULL, das::nnb::NNB_FEATURE_VERSION_V2);
    das::nnb::NnbDasNet netV3 = netV2.expandV2ToV3();
    CHECK(netV3.isLoaded());
    CHECK(netV3.featureVersion == das::nnb::NNB_FEATURE_VERSION_V3);
    CHECK(netV3.inDim == das::nnb::NNB_INPUT_DIM_V3);
    CHECK(!netV3.expandV2ToV3().isLoaded());

    const das::nnb::NnbDasNet scaledV3 = netV3.scaledOutputCopy(0.5f);
    CHECK(scaledV3.isLoaded());
    CHECK(scaledV3.featureVersion == das::nnb::NNB_FEATURE_VERSION_V3);
    CHECK(scaledV3.inDim == das::nnb::NNB_INPUT_DIM_V3);

    float out2[das::NUM_PIECES], out3[das::NUM_PIECES];
    netV2.evalPieceAll(probe, out2);
    netV3.evalPieceAll(probe, out3);
    for (int p = 0; p < das::NUM_PIECES; ++p) {
      CHECK(out2[p] == out3[p]);
    }

    const std::string v3Path = (tmpDir / "test_v3.nn.bin").string();
    std::string err;
    CHECK(netV3.save(v3Path, &err));
    das::nnb::NnbDasNet reloaded;
    CHECK(reloaded.load(v3Path, &err));
    CHECK(reloaded.featureVersion == das::nnb::NNB_FEATURE_VERSION_V3);
    CHECK(reloaded.inDim == das::nnb::NNB_INPUT_DIM_V3);
    CHECK(reloaded.params == netV3.params);

    std::ifstream src(v3Path, std::ios::binary);
    const std::vector<char> origBytes((std::istreambuf_iterator<char>(src)),
                                      std::istreambuf_iterator<char>());
    auto checkRejectHeader = [&](const char *fname, uint32_t fv, uint32_t dim) {
      std::vector<char> bytes = origBytes;
      std::memcpy(bytes.data() + offsetof(das::TinyNnHeader, featureVersion), &fv, sizeof(fv));
      std::memcpy(bytes.data() + offsetof(das::TinyNnHeader, inDim), &dim, sizeof(dim));
      const std::string p = (tmpDir / fname).string();
      {
        std::ofstream dst(p, std::ios::binary | std::ios::trunc);
        dst.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
      }
      das::nnb::NnbDasNet badNet;
      CHECK(!badNet.load(p, &err));
      CHECK(!badNet.isLoaded());
    };
    checkRejectHeader("test_v3_bad_fv2_335.nn.bin", 2U, 335U);
    checkRejectHeader("test_v3_bad_fv3_272.nn.bin", 3U, 272U);
    checkRejectHeader("test_v3_bad_fv4_335.nn.bin", 4U, 335U);
  }

  // 8. Verify computeHiddenFixed<128, 64> and <192, 64> read all 335 inputs (not truncated at 272).
  {
    auto checkFastPathParity = [&](int h1, int h2, uint64_t seed) {
      das::nnb::NnbDasNet net;
      net.initRandom(h1, h2, 7, das::RngMode::Nes, seed, das::nnb::NNB_FEATURE_VERSION_V3);
      float x[das::nnb::NNB_INPUT_DIM_V3];
      das::nnb::extractNnbFeatures20(probe, das::nnb::NNB_FEATURE_VERSION_V3, x);
      float fastOut[das::NUM_PIECES];
      net.evalPieceAll(probe, fastOut);

      // Independent scalar reference over all 335 inputs (plus confirm v3 rows affect output).
      std::vector<double> a1(static_cast<size_t>(h1), 0.0);
      for (int j = 0; j < h1; ++j) {
        double s = static_cast<double>(net.params[net.offB1() + static_cast<size_t>(j)]);
        for (int i = 0; i < net.inDim; ++i) {
          s += static_cast<double>(x[i])
               * static_cast<double>(net.params[net.offW1()
                                                + static_cast<size_t>(i) * static_cast<size_t>(h1)
                                                + static_cast<size_t>(j)]);
        }
        a1[static_cast<size_t>(j)] = std::max(0.0, s);
      }
      std::vector<double> a2(static_cast<size_t>(h2), 0.0);
      for (int k = 0; k < h2; ++k) {
        double s = static_cast<double>(net.params[net.offB2() + static_cast<size_t>(k)]);
        for (int j = 0; j < h1; ++j) {
          s += a1[static_cast<size_t>(j)]
               * static_cast<double>(net.params[net.offW2()
                                                + static_cast<size_t>(j) * static_cast<size_t>(h2)
                                                + static_cast<size_t>(k)]);
        }
        a2[static_cast<size_t>(k)] = std::max(0.0, s);
      }
      double maxDiff = 0.0;
      for (int o = 0; o < 7; ++o) {
        double s = static_cast<double>(net.params[net.offB3() + static_cast<size_t>(o)]);
        for (int k = 0; k < h2; ++k) {
          s += a2[static_cast<size_t>(k)]
               * static_cast<double>(net.params[net.offW3()
                                                + static_cast<size_t>(o) * static_cast<size_t>(h2)
                                                + static_cast<size_t>(k)]);
        }
        maxDiff = std::max(maxDiff, std::abs(s - static_cast<double>(fastOut[o])));
      }
      CHECK(maxDiff < 1e-4);

      // Zeroing W1[272..334] must measurably change the fast-path output.
      das::nnb::NnbDasNet zeroTail = net;
      const size_t tailOff =
          static_cast<size_t>(das::nnb::NNB_INPUT_DIM_V2) * static_cast<size_t>(h1);
      std::fill(zeroTail.params.begin() + static_cast<std::ptrdiff_t>(tailOff),
                zeroTail.params.begin() + static_cast<std::ptrdiff_t>(zeroTail.offB1()), 0.0f);
      float truncOut[das::NUM_PIECES];
      zeroTail.evalPieceAll(probe, truncOut);
      double delta = 0.0;
      for (int o = 0; o < 7; ++o) {
        delta = std::max(delta, std::abs(static_cast<double>(fastOut[o] - truncOut[o])));
      }
      CHECK(delta > 1e-4);
    };
    checkFastPathParity(128, 64, 1010ULL);
    checkFastPathParity(192, 64, 1011ULL);
  }

  // 9. Smooth active finite-difference gradient check on appended v3 W1[272..334] weights
  //    + trainNnbDasNet (default featureVersion preserves loaded v3) / evaluateNnbDasNet / DigVal.
  {
    das::nnb::NnbDasNet gNet;
    gNet.initRandom(16, 8, 7, das::RngMode::Nes, 1002ULL, das::nnb::NNB_FEATURE_VERSION_V3);
    das::nnb::NnbLabeledDecision20 dec{};
    std::memcpy(dec.rows.data(), probe, sizeof(probe));
    dec.curPiece = 4;
    dec.boardInTb = true;
    dec.hasRankingSignal = true;
    for (int p = 0; p < 7; ++p) {
      dec.vStar[static_cast<size_t>(p)] = 1.2f + 0.1f * static_cast<float>(p);
    }
    for (int m = 0; m < 2; ++m) {
      das::nnb::NnbLabeledMoveCand20 mv{};
      std::memcpy(mv.afterRows.data(), probe, sizeof(probe));
      mv.afterRows[14] = (m == 0) ? makeRow("###.......") : makeRow("...###....");
      mv.linesCleared = 0;
      mv.superviseChildVal = true;
      mv.childValTarget = 0.8 + 0.3 * static_cast<double>(m);
      mv.qStar = mv.childValTarget;
      dec.moves.push_back(mv);
    }
    const std::vector<das::nnb::NnbLabeledDecision20> ds = {dec};
    const int idx0 = 0;
    das::NnTrainConfig20 cfg{};
    cfg.gamma = 0.95;
    cfg.discountMode = das::DiscountMode::PerLine;
    cfg.valWeight = 1.0;
    cfg.childValWeight = 1.0;
    cfg.rankWeight = 2.0;

    std::vector<double> grad(gNet.params.size(), 0.0);
    std::vector<double> gTmp(gNet.params.size(), 0.0);
    das::detail::WorkerTrainScratch sc;
    const double baseLoss =
        das::nnb::detail::computeNnbBatchSliceLossAndGrad(gNet, ds, &idx0, 1, cfg, grad, sc);

    // Strictly verify smooth finite-difference agreement on ACTIVE non-zero v3 W1 weights.
    const size_t w1V3Begin =
        static_cast<size_t>(das::nnb::NNB_INPUT_DIM_V2) * static_cast<size_t>(gNet.h1);
    const size_t w1V3End = gNet.offB1();
    int activeSmoothChecked = 0;
    constexpr float eps = 2e-4f;
    for (size_t pi = w1V3Begin; pi < w1V3End; ++pi) {
      if (std::abs(grad[pi]) <= 1e-5) {
        continue;
      }
      const float orig = gNet.params[pi];
      gNet.params[pi] = orig + eps;
      const double lp =
          das::nnb::detail::computeNnbBatchSliceLossAndGrad(gNet, ds, &idx0, 1, cfg, gTmp, sc);
      gNet.params[pi] = orig - eps;
      const double lm =
          das::nnb::detail::computeNnbBatchSliceLossAndGrad(gNet, ds, &idx0, 1, cfg, gTmp, sc);
      gNet.params[pi] = orig;

      const double fwdGrad = (lp - baseLoss) / static_cast<double>(eps);
      const double bwdGrad = (baseLoss - lm) / static_cast<double>(eps);
      const double numGrad = (lp - lm) / (2.0 * static_cast<double>(eps));
      const double scale = std::max({1.0, std::abs(grad[pi]), std::abs(numGrad)});
      const bool isSmooth = std::abs(fwdGrad - bwdGrad) <= 1e-2 * scale;
      if (isSmooth) {
        CHECK(std::abs(grad[pi] - numGrad) <= 2e-3 * scale);
        ++activeSmoothChecked;
      }
    }
    CHECK(activeSmoothChecked >= 40);

    // Verify default 6-arg trainNnbDasNet preserves pre-loaded v3 net and evaluates cleanly.
    cfg.h1 = 16;
    cfg.h2 = 8;
    cfg.epochs = 1;
    cfg.batchSize = 1;
    cfg.verbose = false;
    das::nnb::trainNnbDasNet(gNet, ds, ds, cfg, 7, das::RngMode::Nes);
    CHECK(gNet.isLoaded() && gNet.featureVersion == das::nnb::NNB_FEATURE_VERSION_V3);
    const auto vm = das::nnb::evaluateNnbDasNet(gNet, ds, cfg.gamma, cfg.discountMode, 1);
    CHECK(std::isfinite(vm.valMae));
    const std::vector<uint8_t> tiers = {3U};
    const auto drep =
        das::nnb::evaluateDigTeacherSplit(gNet, ds, tiers, cfg.gamma, cfg.discountMode, 1);
    CHECK(drep.all.decisions == 1U && std::isfinite(drep.all.childMae));
  }

  printf("  [PASS] Test 10: featureVersion=3 dig/surface/reach features, v2->v3 expand & grad\n");
}

} // namespace

int main() {
  const auto tmpDir = makeTempDir();
  printf("Running NNB 20-row unit tests...\n");
  testBinaryIoAndCrossContamination(tmpDir);
  testBellmanOracleParityAndSoftMc(tmpDir);
  testVprevBijectionAndConversion(tmpDir);
  testFiniteDifferenceGradients();
  testHybridSelectorAndEval1Ply(tmpDir);
  testAllOutPly2Expectimax(tmpDir);
  testAllOutPly3BeamExpectimax(tmpDir);
  testDistillationTrainingAndEvaluation(tmpDir);
  testDigSuiteFormatAndPlayability(tmpDir);
  testDigTeacherFormatAndWeightedGrad(tmpDir);
  testFeatureVersion3DigFeaturesAndGrads(tmpDir);

  std::error_code ec;
  std::filesystem::remove_all(tmpDir, ec);
  printf("ALL %d NNB TEST SUITES PASSED (%llu assertions)!\n", gTestsRun,
         static_cast<unsigned long long>(gAssertions));
  return 0;
}
