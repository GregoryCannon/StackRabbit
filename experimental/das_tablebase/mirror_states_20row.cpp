// mirror_states_20row.cpp — Utility to horizontally mirror SRSTV002 board sets, union two
// SRSTV002 board sets, print well-column histograms, and audit asymmetric tuck-setup frequency.
//
// Build (repo root):
//   clang++ -O3 -march=native -std=c++17 -pthread -Wall -Wextra -Werror -I. -Isrc \
//     experimental/das_tablebase/mirror_states_20row.cpp -o build/mirror_states_20row

#include "board_key.hpp"
#include "cli_utils_20row.hpp"
#include "core_20row.hpp"
#include "tablebase_io_20row.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <iterator>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace {

inline das::BoardKey mirrorBoardKey(das::BoardKey key) noexcept {
  uint16_t rows[das::BOARD_ROWS];
  das::decodeBoardKey(key, rows);
  das::mirrorBoardRows(rows, rows);
  das::BoardKey out{};
  const bool ok = das::encodeBoardKey(rows, out);
  assert(ok);
  (void)ok;
  return out;
}

struct alignas(64) BoardStats {
  uint64_t totalBoards = 0;
  uint64_t zeroHoleBoards = 0;
  uint64_t readyCol[das::BOARD_WIDTH] = {}; // Boards with >= 1 clean Tetris-ready row in col c
  uint64_t deepestWellCol[das::BOARD_WIDTH] = {}; // Unique deepest well (depth >= 2)
  uint64_t noDeepWell = 0;
  uint64_t tiedDeepWell = 0;
  // Asymmetric tuck-setup audit counters (per board):
  uint64_t vitCol8 = 0; // c == 8 vertical I-tuck trigger (present in computeTuckSetupInfo)
  uint64_t vitCol1 = 0; // c == 1 vertical I-tuck trigger (mirror, absent in core)
  uint64_t catchallRightOnly = 0;  // c <= 7 sky-covered tuck cell (present in core)
  uint64_t catchallLeftMirror = 0; // c >= 2 sky-covered tuck cell (mirror, absent in core)
};

BoardStats computeBoardStats(const std::vector<das::BoardKey> &keys, int threads) {
  das::detail::PersistentWorkerPool pool(std::max(1, threads));
  const int nT = pool.numThreads();
  std::vector<BoardStats> perT(static_cast<size_t>(nT));

  pool.runSubrange(0, keys.size(), 4096, [&](int tid, size_t lo, size_t hi) {
    BoardStats &st = perT[static_cast<size_t>(tid)];
    for (size_t i = lo; i < hi; ++i) {
      const das::Board20 b = das::Board20::fromKey(keys[i]);
      const uint16_t *rPtr = b.rows();
      st.totalBoards++;
      if (b.numHoles == 0) {
        st.zeroHoleBoards++;
      }

      // Clean Tetris-ready rows per column (all other 9 cols filled, well col uncovered).
      uint32_t covered = 0U;
      uint32_t readyMask = 0U;
      for (int r = b.topNonEmptyRow; r < das::BOARD_ROWS; ++r) {
        const uint32_t row = rPtr[r];
        if (__builtin_popcount(row) == das::BOARD_WIDTH - 1) {
          const uint32_t emptyBit = (~row) & das::FULL_ROW_MASK;
          if ((covered & emptyBit) == 0U) {
            readyMask |= emptyBit;
          }
        }
        covered |= row;
      }
      for (int c = 0; c < das::BOARD_WIDTH; ++c) {
        if ((readyMask & das::colBitMask(c)) != 0U) {
          st.readyCol[c]++;
        }
      }

      // Deepest well column (depth >= 2).
      int bestDepth = 1;
      int bestCol = -1;
      bool tied = false;
      for (int c = 0; c < das::BOARD_WIDTH; ++c) {
        const int lh = (c == 0) ? das::BOARD_ROWS : static_cast<int>(b.surface[c - 1]);
        const int rh =
            (c + 1 == das::BOARD_WIDTH) ? das::BOARD_ROWS : static_cast<int>(b.surface[c + 1]);
        const int d = std::min(lh, rh) - static_cast<int>(b.surface[c]);
        if (d > bestDepth) {
          bestDepth = d;
          bestCol = c;
          tied = false;
        } else if (d == bestDepth && d >= 2) {
          tied = true;
        }
      }
      if (bestCol < 0) {
        st.noDeepWell++;
      } else if (tied) {
        st.tiedDeepWell++;
      } else {
        st.deepestWellCol[bestCol]++;
      }

      // Asymmetric computeTuckSetupInfo trigger audit.
      if (b.numHoles > 0) {
        bool hitVit8 = false;
        bool hitVit1 = false;
        bool hitRightOnly = false;
        bool hitLeftMirror = false;
        uint32_t cov = 0U;
        for (int r = b.topNonEmptyRow; r < das::BOARD_ROWS; ++r) {
          const uint32_t row = rPtr[r];
          uint32_t holes = (~row) & cov;
          uint32_t hMask = holes << 22;
          while (hMask) {
            const int c = __builtin_clz(hMask);
            hMask ^= (0x80000000U >> c);
            const bool leftSkyOk = (c >= 2
                                    && ((row >> (9 - c)) & 0x7U) == 0
                                    && (das::BOARD_ROWS - b.surface[c - 1] >= r + 1)
                                    && (das::BOARD_ROWS - b.surface[c - 2] >= r + 1));
            const bool rightSkyOk = (c <= 7
                                     && ((row >> (7 - c)) & 0x7U) == 0
                                     && (das::BOARD_ROWS - b.surface[c + 1] >= r + 1)
                                     && (das::BOARD_ROWS - b.surface[c + 2] >= r + 1));
            const bool rightAny = (c <= 7 && ((row >> (7 - c)) & 0x7U) == 0);
            const bool leftAny = (c >= 2 && ((row >> (9 - c)) & 0x7U) == 0);

            if (!leftSkyOk && !rightSkyOk && rightAny) {
              hitRightOnly = true;
            }
            if (!leftSkyOk && !rightSkyOk && leftAny) {
              hitLeftMirror = true;
            }
            if (!leftSkyOk
                && !rightAny
                && c == 8
                && r <= 16
                && (rPtr[r] & 0x3U) == 0
                && (rPtr[r + 1] & 0x3U) == 0
                && (rPtr[r + 2] & 0x3U) == 0
                && (rPtr[r + 3] & 0x3U) == 0) {
              hitVit8 = true;
            }
            if (!rightSkyOk
                && !leftAny
                && c == 1
                && r <= 16
                && (rPtr[r] & 0x300U) == 0
                && (rPtr[r + 1] & 0x300U) == 0
                && (rPtr[r + 2] & 0x300U) == 0
                && (rPtr[r + 3] & 0x300U) == 0) {
              hitVit1 = true;
            }
          }
          cov |= row;
        }
        if (hitVit8)
          st.vitCol8++;
        if (hitVit1)
          st.vitCol1++;
        if (hitRightOnly)
          st.catchallRightOnly++;
        if (hitLeftMirror)
          st.catchallLeftMirror++;
      }
    }
  });

  BoardStats tot{};
  for (const auto &s : perT) {
    tot.totalBoards += s.totalBoards;
    tot.zeroHoleBoards += s.zeroHoleBoards;
    tot.noDeepWell += s.noDeepWell;
    tot.tiedDeepWell += s.tiedDeepWell;
    tot.vitCol8 += s.vitCol8;
    tot.vitCol1 += s.vitCol1;
    tot.catchallRightOnly += s.catchallRightOnly;
    tot.catchallLeftMirror += s.catchallLeftMirror;
    for (int c = 0; c < das::BOARD_WIDTH; ++c) {
      tot.readyCol[c] += s.readyCol[c];
      tot.deepestWellCol[c] += s.deepestWellCol[c];
    }
  }
  return tot;
}

void printBoardStats(const char *label, const BoardStats &st) {
  const double inv = (st.totalBoards > 0) ? (100.0 / static_cast<double>(st.totalBoards)) : 0.0;
  printf("=== State-Set Stats: %s (%llu boards, %.2f%% 0-hole) ===\n", label,
         static_cast<unsigned long long>(st.totalBoards),
         static_cast<double>(st.zeroHoleBoards) * inv);
  printf("  Clean Tetris-ready row present by col:");
  for (int c = 0; c < das::BOARD_WIDTH; ++c) {
    printf(" c%d=%.2f%%", c, static_cast<double>(st.readyCol[c]) * inv);
  }
  printf("\n");
  printf("  Unique deepest well (>=2) by col:     ");
  for (int c = 0; c < das::BOARD_WIDTH; ++c) {
    printf(" c%d=%.2f%%", c, static_cast<double>(st.deepestWellCol[c]) * inv);
  }
  printf(" (none=%.2f%%, tied=%.2f%%)\n", static_cast<double>(st.noDeepWell) * inv,
         static_cast<double>(st.tiedDeepWell) * inv);
  printf("  Asymmetric tuck-setup triggers:\n");
  printf("    c==8 vertical I-tuck (in core):     %8llu (%.4f%%)\n",
         static_cast<unsigned long long>(st.vitCol8), static_cast<double>(st.vitCol8) * inv);
  printf("    c==1 vertical I-tuck (mirror):      %8llu (%.4f%%)\n",
         static_cast<unsigned long long>(st.vitCol1), static_cast<double>(st.vitCol1) * inv);
  printf("    c<=7 sky-less catchall (in core):   %8llu (%.4f%%)\n",
         static_cast<unsigned long long>(st.catchallRightOnly),
         static_cast<double>(st.catchallRightOnly) * inv);
  printf("    c>=2 sky-less catchall (mirror):    %8llu (%.4f%%)\n",
         static_cast<unsigned long long>(st.catchallLeftMirror),
         static_cast<double>(st.catchallLeftMirror) * inv);
}

void printUsage(FILE *stream, const char *prog) {
  fprintf(stream,
          "Usage:\n"
          "  %s --in=KEY_FILE --out=OUT_STATES [--threads=N]\n"
          "      Horizontally mirror every board (col c <-> 9-c) from SRSTV002/SRTBV003/SRTBV004/\n"
          "      SRTBN002 and write SRSTV002.\n"
          "  %s --union-a=KEY_FILE --union-b=KEY_FILE --out=OUT_STATES [--threads=N]\n"
          "      Write sorted deduplicated union of two SRSTV002/SRTB* key sets.\n"
          "  %s --stats=KEY_FILE [--threads=N]\n"
          "      Print well-column histogram and asymmetric tuck-setup audit.\n",
          prog, prog, prog);
}

} // namespace

int main(int argc, char **argv) {
  using namespace das::cli;
  std::string inPath;
  std::string unionA;
  std::string unionB;
  std::string outPath;
  std::string statsPath;
  int threads = 8;
  std::unordered_set<std::string> seen;

  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    std::string_view val;
    if (arg == "-h" || arg == "--help") {
      printUsage(stdout, argv[0]);
      return 0;
    }
    if (tryPrefix(arg, "--in=", val)) {
      if (!markUniqueFlag(seen, "--in") || !parseNonEmptyPath(val, "--in", inPath))
        return 1;
    } else if (tryPrefix(arg, "--union-a=", val)) {
      if (!markUniqueFlag(seen, "--union-a") || !parseNonEmptyPath(val, "--union-a", unionA))
        return 1;
    } else if (tryPrefix(arg, "--union-b=", val)) {
      if (!markUniqueFlag(seen, "--union-b") || !parseNonEmptyPath(val, "--union-b", unionB))
        return 1;
    } else if (tryPrefix(arg, "--out=", val)) {
      if (!markUniqueFlag(seen, "--out") || !parseNonEmptyPath(val, "--out", outPath))
        return 1;
    } else if (tryPrefix(arg, "--stats=", val)) {
      if (!markUniqueFlag(seen, "--stats") || !parseNonEmptyPath(val, "--stats", statsPath))
        return 1;
    } else if (tryPrefix(arg, "--threads=", val)) {
      if (!markUniqueFlag(seen, "--threads")) {
        return 1;
      }
      if (!parseStrictInt(val, threads) || threads < 1) {
        fprintf(stderr, "Error: invalid --threads\n");
        return 1;
      }
    } else {
      fprintf(stderr, "Error: unknown argument '%.*s'\n", static_cast<int>(arg.size()), arg.data());
      printUsage(stderr, argv[0]);
      return 1;
    }
  }

  const bool modeMirror = !inPath.empty();
  const bool modeUnion = !unionA.empty() || !unionB.empty();
  const bool modeStats = !statsPath.empty();
  const int modes = (modeMirror ? 1 : 0) + (modeUnion ? 1 : 0) + (modeStats ? 1 : 0);
  if (modes != 1) {
    fprintf(stderr, "Error: specify exactly one of --in, --union-a/--union-b, or --stats\n");
    printUsage(stderr, argv[0]);
    return 1;
  }

  std::string err;
  const auto t0 = std::chrono::steady_clock::now();

  if (modeStats) {
    if (!outPath.empty()) {
      fprintf(stderr, "Error: --out cannot be combined with --stats\n");
      return 1;
    }
    std::vector<das::BoardKey> keys;
    if (!das::loadInputBoardKeysAnyFormat(statsPath, keys, &err)) {
      fprintf(stderr, "Error loading %s: %s\n", statsPath.c_str(), err.c_str());
      return 1;
    }
    const BoardStats st = computeBoardStats(keys, threads);
    printBoardStats(statsPath.c_str(), st);
    return 0;
  }

  if (outPath.empty()) {
    fprintf(stderr, "Error: --out is required\n");
    return 1;
  }

  if (modeMirror) {
    std::vector<das::BoardKey> keys;
    if (!das::loadInputBoardKeysAnyFormat(inPath, keys, &err)) {
      fprintf(stderr, "Error loading %s: %s\n", inPath.c_str(), err.c_str());
      return 1;
    }
    const size_t origCount = keys.size();
    std::vector<das::BoardKey> mirrored(origCount);
    das::detail::PersistentWorkerPool pool(threads);
    pool.runSubrange(0, origCount, 4096, [&](int, size_t lo, size_t hi) {
      for (size_t i = lo; i < hi; ++i) {
        mirrored[i] = mirrorBoardKey(keys[i]);
      }
    });
    std::sort(mirrored.begin(), mirrored.end());
    mirrored.erase(std::unique(mirrored.begin(), mirrored.end()), mirrored.end());
    if (mirrored.size() != origCount) {
      fprintf(stderr, "Error: mirrored unique count (%zu) != input count (%zu)\n", mirrored.size(),
              origCount);
      return 1;
    }
    if (!das::writeStatesFileV2(outPath, mirrored, &err)) {
      fprintf(stderr, "Error writing %s: %s\n", outPath.c_str(), err.c_str());
      return 1;
    }
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("Mirrored %zu boards from %s -> %s in %.2fs\n", mirrored.size(), inPath.c_str(),
           outPath.c_str(), sec);
    printBoardStats(inPath.c_str(), computeBoardStats(keys, threads));
    printBoardStats(outPath.c_str(), computeBoardStats(mirrored, threads));
    return 0;
  }

  // modeUnion
  if (unionA.empty() || unionB.empty()) {
    fprintf(stderr, "Error: both --union-a and --union-b are required\n");
    return 1;
  }
  std::vector<das::BoardKey> keysA, keysB;
  if (!das::loadInputBoardKeysAnyFormat(unionA, keysA, &err)) {
    fprintf(stderr, "Error loading %s: %s\n", unionA.c_str(), err.c_str());
    return 1;
  }
  if (!das::loadInputBoardKeysAnyFormat(unionB, keysB, &err)) {
    fprintf(stderr, "Error loading %s: %s\n", unionB.c_str(), err.c_str());
    return 1;
  }
  const size_t countA = keysA.size();
  const size_t countB = keysB.size();
  std::vector<das::BoardKey> merged;
  merged.reserve(countA + countB);
  std::set_union(keysA.begin(), keysA.end(), keysB.begin(), keysB.end(),
                 std::back_inserter(merged));
  std::vector<das::BoardKey>().swap(keysA);
  std::vector<das::BoardKey>().swap(keysB);
  const size_t overlap = countA + countB - merged.size();
  if (!das::writeStatesFileV2(outPath, merged, &err)) {
    fprintf(stderr, "Error writing %s: %s\n", outPath.c_str(), err.c_str());
    return 1;
  }
  const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  printf("Union %zu + %zu (overlap %zu) -> %zu boards in %s (%.2fs)\n", countA, countB, overlap,
         merged.size(), outPath.c_str(), sec);
  printBoardStats(outPath.c_str(), computeBoardStats(merged, threads));
  return 0;
}
