// Comprehensive unit tests for Phase 1 distillation harvester primitives (distill_common.hpp).
//
// Compile & run:
//   clang++ -O2 -std=c++17 -Wall -Wextra -Werror -I experimental/das_tablebase \
//     experimental/cpp_distill/test_distill_harvester.cpp -o build/cpp_distill/test_distill_harvester && \
//     ./build/cpp_distill/test_distill_harvester

#include "distill_common.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <unistd.h>
#include <vector>

#define ASSERT_TRUE(cond)                                                                      \
  do {                                                                                         \
    if (!(cond)) {                                                                             \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                     \
      std::exit(1);                                                                            \
    }                                                                                          \
  } while (0)

struct TempDirGuard {
  std::filesystem::path path;
  ~TempDirGuard() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
};

int main() {
  // 1. Neutral stopping set edge cases & clamped slab bounds
  {
    uint16_t empty[20] = {};
    ASSERT_TRUE(distill::isNeutralBoard(empty, 4));
    ASSERT_TRUE(!distill::isNeutralBoard(empty, -1));
    ASSERT_TRUE(distill::isAllZeroBoard(empty));

    uint16_t clean4[20] = {};
    distill::makeCleanSlab(4, clean4);
    ASSERT_TRUE(distill::isNeutralBoard(clean4, 4));
    ASSERT_TRUE(!distill::isNeutralBoard(clean4, 3));

    // Over-range heights clamp safely without buffer underflow
    uint16_t clamped[20] = {};
    distill::makeCleanSlab(99, clamped);
    ASSERT_TRUE(clamped[0] == 0x3FEU && clamped[19] == 0x3FEU);
    distill::makeHoleSlab(-5, 3, clamped);
    ASSERT_TRUE(distill::isAllZeroBoard(clamped));

    uint16_t wellFilled[20] = {};
    distill::makeCleanSlab(4, wellFilled);
    wellFilled[19] |= 1U;
    ASSERT_TRUE(!distill::isNeutralBoard(wellFilled, 4));

    uint16_t oneHole[20] = {};
    distill::makeHoleSlab(4, 1, oneHole);
    ASSERT_TRUE(!distill::isNeutralBoard(oneHole, 4));

    uint16_t dep3[20] = {};
    distill::makeCleanSlab(3, dep3);
    for (int r = 17; r < 20; ++r) dep3[r] &= static_cast<uint16_t>(~(1U << (9 - 4)));
    ASSERT_TRUE(!distill::isNeutralBoard(dep3, 4));
  }

  // 2. Spawn-collision aliveMask & anyPieceHasLegalMove tests
  {
    uint16_t empty[20] = {};
    ASSERT_TRUE(distill::computePieceAliveMask(empty, 2, das::InputSpeed::Hz10) == 0x7FU);
    ASSERT_TRUE(distill::anyPieceHasLegalMove(empty, 2, das::InputSpeed::Hz10));

    // Row 0 spawn zone blocked (cols 3..6 = 0x078U) -> all 7 pieces dead
    uint16_t deadTop[20] = {};
    deadTop[0] = 0x078U;
    ASSERT_TRUE(distill::computePieceAliveMask(deadTop, 2, das::InputSpeed::Hz10) == 0U);
    ASSERT_TRUE(!distill::anyPieceHasLegalMove(deadTop, 2, das::InputSpeed::Hz10));

    // Row 0 clear, Row 1 cols 4..5 blocked -> I can spawn on row 0, O/L/J/T/S/Z blocked
    uint16_t partialTop[20] = {};
    partialTop[1] = 0x030U; // cols 4, 5
    const uint8_t pmask = distill::computePieceAliveMask(partialTop, 2, das::InputSpeed::Hz10);
    ASSERT_TRUE((pmask & 1U) == 1U); // I piece (index 0) alive
    ASSERT_TRUE(pmask != 0x7FU);     // some non-I pieces blocked
  }

  // 3. Strict decodeBenchmarkBoardString tests (valid + malformed rejection)
  {
    uint16_t rows[20] = {};
    ASSERT_TRUE(distill::decodeBenchmarkBoardString("20,,0", rows));
    ASSERT_TRUE(distill::isAllZeroBoard(rows));

    ASSERT_TRUE(distill::decodeBenchmarkBoardString("18,qaCa,0", rows));
    ASSERT_TRUE(rows[0] == 0U && rows[17] == 0U && rows[18] != 0U && rows[19] != 0U);

    ASSERT_TRUE(distill::decodeBenchmarkBoardString("16,,4", rows));
    ASSERT_TRUE(rows[15] == 0U && rows[16] == 0x3FEU && rows[19] == 0x3FEU);

    // Malformed cases MUST fail cleanly
    ASSERT_TRUE(!distill::decodeBenchmarkBoardString("", rows));
    ASSERT_TRUE(!distill::decodeBenchmarkBoardString(",aa,0", rows));
    ASSERT_TRUE(!distill::decodeBenchmarkBoardString("xyz,aa,0", rows));
    ASSERT_TRUE(!distill::decodeBenchmarkBoardString("18x,qaCa,0", rows));
    ASSERT_TRUE(!distill::decodeBenchmarkBoardString("18,qaCa,0,extra", rows));
    ASSERT_TRUE(!distill::decodeBenchmarkBoardString("18,qaCa,garbage", rows));
    ASSERT_TRUE(!distill::decodeBenchmarkBoardString("15,aa,0", rows));   // sum 16 != 20
    ASSERT_TRUE(!distill::decodeBenchmarkBoardString("19,qaCa,0", rows)); // sum 21 != 20
    ASSERT_TRUE(!distill::decodeBenchmarkBoardString("18,q,0", rows));    // odd mid length
    ASSERT_TRUE(!distill::decodeBenchmarkBoardString("19,z9,0", rows));   // invalid char '9'
    std::string withNul("19,a", 4);
    withNul.push_back('\0');
    withNul += ",0";
    ASSERT_TRUE(!distill::decodeBenchmarkBoardString(withNul, rows));
  }

  // 4. Repo-default ExclusionSet loads ALL 13 Dig Suites (incl. L19), 5 JSONLs, and OOD probes
  distill::ExclusionSet excl;
  std::string err;
  ASSERT_TRUE(excl.loadRepoDefaultExclusions(".", &err));
  std::printf("[Test] Loaded repo ExclusionSet: %zu unique boards\n", excl.size());
  ASSERT_TRUE(excl.size() >= 5000);

  const auto probes = distill::buildOodProbes();
  for (const auto &p : probes) {
    if (std::strcmp(p.name, "empty") == 0) {
      ASSERT_TRUE(!excl.contains(p.rows));
    } else {
      ASSERT_TRUE(excl.contains(p.rows));
    }
  }
  {
    uint16_t rows[20] = {};
    ASSERT_TRUE(distill::decodeBenchmarkBoardString("18,qaCa,0", rows));
    ASSERT_TRUE(excl.contains(rows));
  }

  // 5. Synthetic tall board generator: valid, non-empty, zero ExclusionSet collisions
  {
    das::Rng rng(123456789ULL);
    for (int max5 : {6, 10, 14}) {
      int highCount = 0;
      for (int i = 0; i < 500; ++i) {
        uint16_t rows[20] = {};
        ASSERT_TRUE(distill::sampleSyntheticTallBoard(rng, max5, &excl, rows));
        ASSERT_TRUE(distill::isValidBoardRows(rows));
        ASSERT_TRUE(!distill::isAllZeroBoard(rows));
        ASSERT_TRUE(!excl.contains(rows));
        const auto m = distill::computeBoardMetrics(rows);
        if (m.maxAll >= max5) highCount++;
      }
      ASSERT_TRUE(highCount >= 400);
    }
  }

  // 6. Binary SRDV0001 + SRDD0001 round-trip (non-empty + empty + addAllValFilesInDir)
  {
    TempDirGuard tmpDir{std::filesystem::path("build/cpp_distill/test_tmp_" +
                                              std::to_string(static_cast<long>(::getpid())))};
    std::filesystem::create_directories(tmpDir.path);

    // 6a. SRDV0001 non-empty + empty
    const std::string valPath = (tmpDir.path / "val_a14_val.bin").string();
    distill::DistillValFileHeader vhdr{};
    std::memcpy(vhdr.magic, distill::VAL_FILE_MAGIC, 8);
    vhdr.version = 1U;
    vhdr.anchorId = distill::ANCHOR_30HZ_L19;
    vhdr.gravity = 2U;
    vhdr.is30hz = 1U;
    vhdr.hNeut = 8U;
    vhdr.count = 2U;
    vhdr.rhoEmp = 0.8507f;
    vhdr.vEmpty = 9.2991f;

    std::vector<distill::DistillValRecord> recs(2);
    distill::makeCleanSlab(5, recs[0].rows);
    recs[0].S = 1.0f;
    recs[0].A = 0.061f;
    recs[0].anchorId = 2U;
    recs[0].stratum = 0U;
    recs[0].numTrials = 0U;
    recs[0].prevPiece = -1;
    distill::makeHoleSlab(11, 2, recs[1].rows);
    recs[1].S = 0.969f;
    recs[1].A = -2.10f;
    recs[1].anchorId = 2U;
    recs[1].stratum = 2U;
    recs[1].numTrials = 16U;
    recs[1].prevPiece = -1;

    ASSERT_TRUE(distill::writeValFileAtomic(valPath, vhdr, recs, &err));
    distill::DistillValFileHeader vhdrIn{};
    std::vector<distill::DistillValRecord> recsIn;
    ASSERT_TRUE(distill::readValFile(valPath, vhdrIn, recsIn, &err));
    ASSERT_TRUE(vhdrIn.count == 2U && recsIn.size() == 2U);
    ASSERT_TRUE(std::memcmp(recsIn.data(), recs.data(),
                            recs.size() * sizeof(distill::DistillValRecord)) == 0);

    // Header mismatch must fail cleanly
    vhdr.count = 99U;
    ASSERT_TRUE(!distill::writeValFileAtomic((tmpDir.path / "bad.bin").string(), vhdr, recs, &err));

    // Empty SRDV0001 round-trip
    vhdr.count = 0U;
    std::vector<distill::DistillValRecord> emptyRecs;
    const std::string emptyValPath = (tmpDir.path / "empty_val.bin").string();
    ASSERT_TRUE(distill::writeValFileAtomic(emptyValPath, vhdr, emptyRecs, &err));
    ASSERT_TRUE(distill::readValFile(emptyValPath, vhdrIn, recsIn, &err));
    ASSERT_TRUE(vhdrIn.count == 0U && recsIn.empty());

    // 6b. SRDD0001 round-trip
    const std::string decPath = (tmpDir.path / "dec_a14_val.bin").string();
    distill::DistillDecFileHeader dhdr{};
    std::memcpy(dhdr.magic, distill::DEC_FILE_MAGIC, 8);
    dhdr.version = 1U;
    dhdr.anchorId = distill::ANCHOR_30HZ_L19;
    dhdr.gravity = 2U;
    dhdr.is30hz = 1U;
    dhdr.numDecisions = 1U;
    dhdr.numCands = 2U;

    std::vector<distill::DistillDecMeta> metas(1);
    metas[0].candOffset = 0;
    metas[0].candCount = 2;
    metas[0].curPiece = 3;
    metas[0].anchorId = 2;
    metas[0].stratum = 1;

    std::vector<distill::DistillCandRecord> cands(2);
    distill::makeCleanSlab(6, cands[0].rows);
    cands[0].qTeacher = 9.21f;
    cands[0].lc = 0;
    cands[0].terminal = 0;
    distill::makeCleanSlab(7, cands[1].rows);
    cands[1].qTeacher = 8.95f;
    cands[1].lc = 1;
    cands[1].terminal = 0;

    ASSERT_TRUE(distill::writeDecFileAtomic(decPath, dhdr, metas, cands, &err));
    distill::DistillDecFileHeader dhdrIn{};
    std::vector<distill::DistillDecMeta> metasIn;
    std::vector<distill::DistillCandRecord> candsIn;
    ASSERT_TRUE(distill::readDecFile(decPath, dhdrIn, metasIn, candsIn, &err));
    ASSERT_TRUE(dhdrIn.numDecisions == 1U && dhdrIn.numCands == 2U);
    ASSERT_TRUE(std::memcmp(metasIn.data(), metas.data(), sizeof(distill::DistillDecMeta)) == 0);
    ASSERT_TRUE(std::memcmp(candsIn.data(), cands.data(),
                            2 * sizeof(distill::DistillCandRecord)) == 0);

    // 6c. addAllValFilesInDir loads both val_*_val.bin and dec_*_val.bin
    distill::ExclusionSet dirExcl;
    ASSERT_TRUE(dirExcl.addAllValFilesInDir(tmpDir.path.string(), &err));
    ASSERT_TRUE(dirExcl.contains(recs[0].rows));
    ASSERT_TRUE(dirExcl.contains(recs[1].rows));
    ASSERT_TRUE(dirExcl.contains(cands[0].rows));
    ASSERT_TRUE(dirExcl.contains(cands[1].rows));
  }

  // 7. SplitMix64 trial-seed independence check (regression test against Weyl-stride shift bug!)
  {
    std::array<std::vector<int>, 4> streams;
    for (int k = 0; k < 4; ++k) {
      das::Rng r(distill::mixTrialSeed(140300000ULL, 7ULL, static_cast<uint64_t>(k)));
      int cur = r.sampleOpeningPiece(das::RngMode::Nes);
      streams[static_cast<size_t>(k)].push_back(cur);
      for (int t = 0; t < 15; ++t) {
        cur = r.sampleNextPiece(das::RngMode::Nes, cur);
        streams[static_cast<size_t>(k)].push_back(cur);
      }
    }
    for (int k = 0; k < 3; ++k) {
      const auto &a = streams[static_cast<size_t>(k)];
      const auto &b = streams[static_cast<size_t>(k + 1)];
      int shift1Matches = 0;
      for (size_t t = 0; t + 1 < a.size(); ++t) {
        if (a[t + 1] == b[t]) shift1Matches++;
      }
      // Under Weyl-stride collision, shift1Matches was 15/15 (100%)!
      ASSERT_TRUE(shift1Matches < 10);
    }
  }

  // 8. Correlation edge cases (mismatched lengths & NaN)
  {
    ASSERT_TRUE(distill::computePearson({1.0, 2.0, 3.0}, {1.0, 2.0}) == 0.0);
    ASSERT_TRUE(distill::computeSpearman({1.0, std::numeric_limits<double>::quiet_NaN()},
                                         {1.0, 2.0}) == 0.0);
    ASSERT_TRUE(std::abs(distill::computeSpearman({1.0, 2.0, 3.0}, {10.0, 20.0, 30.0}) - 1.0) <
                1e-9);
  }

  std::printf("[Test] ALL Phase 1 harvester C++ unit tests PASSED!\n");
  return 0;
}
