// Parity check & Accelerate batched throughput micro-benchmark for SpatialNet20 (SRSPN001).
//
// Modes:
//   --parity --model=M.spn.bin --boards=BOARDS.bin --nls=NLS.bin --ref=REF.bin
//     Verifies max |C++ - PyTorch fp32| < 1e-4 across all boards and all 14 heads, plus
//     bit-exact determinism across 1T and 10T concurrent evaluations.
//
//   --bench --model=M.spn.bin [--sec=1.5]
//     Measures sustained Apple Accelerate cblas_sgemm + vForce boards/s and per-batch latency
//     across threads in {1, 7, 10} and batch sizes in {16, 32, 64, 128, 256, 512, 1024}.

#include "experimental/das_tablebase/cli_utils_20row.hpp"
#include "experimental/das_tablebase/spatial_net_20row.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <vector>

int main(int argc, char **argv) {
  das::pinAccelerateSingleThread();
  using namespace das::cli;

  std::string modelPath;
  std::string boardsPath;
  std::string nlsPath;
  std::string refPath;
  bool doParity = false;
  bool doBench = false;
  double benchSecPerPoint = 1.5;
  std::unordered_set<std::string> seen;

  for (int i = 1; i < argc; ++i) {
    std::string_view arg(argv[i]);
    if (arg == "-h" || arg == "--help") {
      printf("Usage: %s --model=M.spn.bin (--parity --boards=.. --nls=.. --ref=.. | --bench [--sec=F])\n",
             argv[0]);
      return 0;
    }
    std::string_view val;
    if (arg == "--parity") {
      if (!markUniqueFlag(seen, "--parity"))
        return 1;
      doParity = true;
    } else if (arg == "--bench") {
      if (!markUniqueFlag(seen, "--bench"))
        return 1;
      doBench = true;
    } else if (tryPrefix(arg, "--model=", val)) {
      if (!markUniqueFlag(seen, "--model") || !parseNonEmptyPath(val, "--model", modelPath))
        return 1;
    } else if (tryPrefix(arg, "--boards=", val)) {
      if (!markUniqueFlag(seen, "--boards") || !parseNonEmptyPath(val, "--boards", boardsPath))
        return 1;
    } else if (tryPrefix(arg, "--nls=", val)) {
      if (!markUniqueFlag(seen, "--nls") || !parseNonEmptyPath(val, "--nls", nlsPath))
        return 1;
    } else if (tryPrefix(arg, "--ref=", val)) {
      if (!markUniqueFlag(seen, "--ref") || !parseNonEmptyPath(val, "--ref", refPath))
        return 1;
    } else if (tryPrefix(arg, "--sec=", val)) {
      if (!markUniqueFlag(seen, "--sec"))
        return 1;
      if (!parseStrictDouble(val, benchSecPerPoint) || !(benchSecPerPoint > 0.0)
          || benchSecPerPoint > 300.0) {
        fprintf(stderr, "Error: invalid --sec (expected finite in (0, 300])\n");
        return 1;
      }
    } else {
      fprintf(stderr, "Error: unknown arg '%.*s'\n", static_cast<int>(arg.size()), arg.data());
      return 1;
    }
  }
  if (modelPath.empty() || (!doParity && !doBench)) {
    fprintf(stderr,
            "Usage: %s --model=M.spn.bin (--parity --boards=.. --nls=.. --ref=.. | --bench [--sec=F])\n",
            argv[0]);
    return 1;
  }
  if (doParity && doBench) {
    fprintf(stderr, "Error: --parity and --bench are mutually exclusive\n");
    return 1;
  }
  if (doParity) {
    if (boardsPath.empty() || nlsPath.empty() || refPath.empty()) {
      fprintf(stderr, "Error: --parity requires --boards, --nls, and --ref\n");
      return 1;
    }
    if (seen.count("--sec") != 0U) {
      fprintf(stderr, "Error: --sec is only valid with --bench\n");
      return 1;
    }
  } else {
    if (!boardsPath.empty() || !nlsPath.empty() || !refPath.empty()) {
      fprintf(stderr, "Error: --boards/--nls/--ref are only valid with --parity\n");
      return 1;
    }
  }

  das::SpatialNet20 net;
  std::string err;
  if (!net.load(modelPath, &err)) {
    fprintf(stderr, "Error loading model: %s\n", err.c_str());
    return 1;
  }
  const int H = net.outHeads();

  if (doParity) {
    auto readAll = [](const std::string &p, std::vector<char> &buf) -> bool {
      std::ifstream ifs(p, std::ios::binary | std::ios::ate);
      if (!ifs)
        return false;
      const auto sz = ifs.tellg();
      if (sz <= 0)
        return false;
      ifs.seekg(0, std::ios::beg);
      buf.resize(static_cast<size_t>(sz));
      ifs.read(buf.data(), sz);
      return ifs.good();
    };
    std::vector<char> bRaw, nRaw, rRaw;
    if (!readAll(boardsPath, bRaw) || !readAll(nlsPath, nRaw) || !readAll(refPath, rRaw)) {
      fprintf(stderr, "Error reading non-empty parity input files\n");
      return 1;
    }
    if ((nRaw.size() % sizeof(int32_t)) != 0U) {
      fprintf(stderr, "Error: --nls file size not a multiple of 4 bytes\n");
      return 1;
    }
    const int N = static_cast<int>(nRaw.size() / sizeof(int32_t));
    if (N <= 0 || bRaw.size() != static_cast<size_t>(N) * das::BOARD_ROWS * sizeof(uint16_t)
        || rRaw.size() != static_cast<size_t>(N) * static_cast<size_t>(H) * sizeof(float)) {
      fprintf(stderr, "Parity file size mismatch (N=%d, H=%d)\n", N, H);
      return 1;
    }
    const auto *boards = reinterpret_cast<const uint16_t *>(bRaw.data());
    const auto *nls = reinterpret_cast<const int32_t *>(nRaw.data());
    const auto *ref = reinterpret_cast<const float *>(rRaw.data());

    // 1. Single-batch evaluation
    std::vector<float> out1(static_cast<size_t>(N * H), 0.0f);
    das::SpatialNetScratch sc;
    net.evalBatch(boards, nls, N, out1.data(), sc);

    double maxDiff = 0.0;
    double meanDiff = 0.0;
    bool allFinite = true;
    for (int i = 0; i < N * H; ++i) {
      if (!std::isfinite(out1[i]) || !std::isfinite(ref[i])) {
        allFinite = false;
        break;
      }
      const double d = std::abs(static_cast<double>(out1[i]) - static_cast<double>(ref[i]));
      if (d > maxDiff)
        maxDiff = d;
      meanDiff += d;
    }
    meanDiff /= static_cast<double>(N * H);

    // 2. Concurrent 10-thread invariance check (bit-exact vs single-thread)
    std::vector<std::vector<float>> tOuts(10,
                                          std::vector<float>(static_cast<size_t>(N * H), 0.0f));
    std::vector<std::thread> threads;
    for (int t = 0; t < 10; ++t) {
      threads.emplace_back([&, t]() {
        das::SpatialNetScratch tsc;
        net.evalBatch(boards, nls, N, tOuts[static_cast<size_t>(t)].data(), tsc);
      });
    }
    for (auto &th : threads)
      th.join();

    bool bitExact10T = true;
    for (int t = 0; t < 10; ++t) {
      if (std::memcmp(out1.data(), tOuts[static_cast<size_t>(t)].data(),
                      out1.size() * sizeof(float))
          != 0) {
        bitExact10T = false;
      }
    }

    printf("PARITY N=%d H=%d | finite=%s | max|dV|=%.6e | mean|dV|=%.6e | 10T_bit_exact=%s\n", N,
           H, allFinite ? "YES" : "NO", maxDiff, meanDiff, bitExact10T ? "YES" : "NO");
    if (!allFinite || !(maxDiff < 1e-4) || !bitExact10T) {
      fprintf(stderr, "PARITY GATE FAILED!\n");
      return 1;
    }
  }

  if (doBench) {
    const int batches[] = {16, 32, 64, 128, 256, 512, 1024};
    const int threadCounts[] = {1, 7, 10};
    constexpr int MAX_B = 1024;
    std::vector<uint16_t> synthBoards(MAX_B * das::BOARD_ROWS, 0U);
    std::vector<int> synthNls(MAX_B, 220);
    das::Rng rng(12345ULL);
    for (int b = 0; b < MAX_B; ++b) {
      for (int r = 8; r < das::BOARD_ROWS; ++r) {
        synthBoards[b * das::BOARD_ROWS + r] = static_cast<uint16_t>(rng.nextU64() & 0x3FEU);
      }
      synthNls[b] = 200 + (b % 30);
    }

    printf("Accelerate SpatialNet20 Micro-Benchmark (VECLIB_MAXIMUM_THREADS=%s, microBatch=%d)\n",
           std::getenv("VECLIB_MAXIMUM_THREADS") ? std::getenv("VECLIB_MAXIMUM_THREADS") : "unset",
           das::SPATIAL_NET_MAX_MICRO_BATCH);
    printf("Threads | Batch | Total boards/s | Per-worker ms/batch | Per-board us (1 worker)\n");
    for (int tc : threadCounts) {
      for (int B : batches) {
        std::atomic<uint64_t> totalBatches{0};
        std::atomic<int> readyCount{0};
        std::atomic<bool> go{false};
        std::atomic<bool> stop{false};
        std::vector<std::thread> ws;
        ws.reserve(static_cast<size_t>(tc));
        for (int t = 0; t < tc; ++t) {
          ws.emplace_back([&]() {
            das::SpatialNetScratch sc;
            std::vector<float> out(static_cast<size_t>(B * H), 0.0f);
            // Warmup before barrier
            net.evalBatch(synthBoards.data(), synthNls.data(), B, out.data(), sc);
            readyCount.fetch_add(1, std::memory_order_release);
            while (!go.load(std::memory_order_acquire)) {
              std::this_thread::yield();
            }
            uint64_t local = 0;
            while (!stop.load(std::memory_order_relaxed)) {
              net.evalBatch(synthBoards.data(), synthNls.data(), B, out.data(), sc);
              ++local;
            }
            totalBatches.fetch_add(local, std::memory_order_relaxed);
          });
        }
        while (readyCount.load(std::memory_order_acquire) < tc) {
          std::this_thread::yield();
        }
        const auto t0 = std::chrono::steady_clock::now();
        go.store(true, std::memory_order_release);
        std::this_thread::sleep_for(
            std::chrono::milliseconds(static_cast<int>(benchSecPerPoint * 1000.0)));
        stop.store(true, std::memory_order_relaxed);
        for (auto &w : ws)
          w.join();
        const double sec =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const double totBoards = static_cast<double>(totalBatches.load()) * static_cast<double>(B);
        const double bps = totBoards / sec;
        const double msPerBatch = (1000.0 * sec * static_cast<double>(tc))
                                  / std::max(1.0, static_cast<double>(totalBatches.load()));
        const double usPerBoard = (msPerBatch * 1000.0) / static_cast<double>(B);
        printf("%7d | %5d | %14.1f | %19.3f | %23.2f\n", tc, B, bps, msPerBatch, usPerBoard);
        fflush(stdout);
      }
    }
  }
  return 0;
}
