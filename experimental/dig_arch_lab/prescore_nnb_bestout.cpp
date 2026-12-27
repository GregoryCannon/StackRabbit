// Pre-scores NNB Level 18 stationary tablebase out-of-TB boundary payoffs (bestOutStore words)
// using an external spatial PyTorch/MPS model driven by eval_server.py --all7 over binary
// stdin/stdout RPC, with fast 10-thread C++ fv3 (bigfracB) top-K pre-filtering, double-buffered
// CPU/MPS overlap, board-only BoardKey deduplication, and simultaneous multi-margin SRNBO001
// output in a single MPS pass.
//
// Strictly enforces all solver hard rules:
//   - !fitsKey (>= 10 holes) and deadSpawn moves get continuation = 0.0 (never sent to NN), while
//     preserving immediate line-clear reward REWARD_NORM_TETRIS[lc].
//   - Every OUT move (including alive moves) updates bestZeroContQ >= REWARD_NORM_TETRIS[lc] so
//     pre-filtering can never drop a guaranteed immediate line-clear reward (e.g. 4-line Tetris).
//   - Packs exact 32-bit terminal payoff words via das::packTerminalPayoff matching
//   solver_20row.hpp
//     bit-for-bit, and fails hard on any non-finite MPS output or TERMINAL_MAX_PAYOFF overflow.

#include "experimental/das_tablebase/core_20row.hpp"
#include "experimental/das_tablebase/nnue_20row.hpp"
#include "experimental/das_tablebase/solver_20row.hpp"
#include "experimental/das_tablebase/tablebase_io_20row.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <vector>

#ifndef _WIN32
#include <signal.h>
#include <unistd.h>
#endif

namespace {

std::atomic<bool> gStopRequested{false};

#ifndef _WIN32
extern "C" void prescoreStopHandler(int /*signum*/) {
  gStopRequested.store(true, std::memory_order_relaxed);
}
#endif

struct BestOutHeaderV1 {
  char magic[8]; // "SRNBO001"
  uint64_t numBoards;
  uint64_t keysHash;
  double gamma;
  double margin;
  uint32_t topK;
  uint32_t level;
  uint32_t discountMode;
  uint32_t reserved;
};
static_assert(sizeof(BestOutHeaderV1) == 56, "BestOutHeaderV1 must be 56 bytes");

uint64_t computeKeysHash(const das::BoardKey *keys, size_t n) noexcept {
  uint64_t h = 0xCBF29CE484222325ULL ^ static_cast<uint64_t>(n);
  for (size_t i = 0; i < n; ++i) {
    h ^= keys[i].lo;
    h *= 0x100000001B3ULL;
    h ^= keys[i].hi;
    h *= 0x100000001B3ULL;
  }
  return h;
}

bool parseDoubleStrict(std::string_view s, double &out) {
  if (s.empty()) {
    return false;
  }
  std::string tmp(s);
  char *end = nullptr;
  errno = 0;
  const double v = std::strtod(tmp.c_str(), &end);
  if (errno != 0 || end != tmp.c_str() + tmp.size() || !std::isfinite(v)) {
    return false;
  }
  out = v;
  return true;
}

bool parseIntStrict(std::string_view s, int &out) {
  if (s.empty()) {
    return false;
  }
  std::string tmp(s);
  char *end = nullptr;
  errno = 0;
  const long long v = std::strtoll(tmp.c_str(), &end, 10);
  if (errno != 0
      || end != tmp.c_str() + tmp.size()
      || v < std::numeric_limits<int>::min()
      || v > std::numeric_limits<int>::max()) {
    return false;
  }
  out = static_cast<int>(v);
  return true;
}

bool parseSizeStrict(std::string_view s, size_t &out) {
  if (s.empty() || s[0] == '-') {
    return false;
  }
  std::string tmp(s);
  char *end = nullptr;
  errno = 0;
  const unsigned long long v = std::strtoull(tmp.c_str(), &end, 10);
  if (errno != 0 || end != tmp.c_str() + tmp.size()) {
    return false;
  }
  out = static_cast<size_t>(v);
  return true;
}

struct Config {
  std::string tbPath;
  std::string proxyNnPath;
  std::string outPrefix;
  std::vector<double> margins = {0.15, 0.20, 0.25, 0.30, 0.40, 0.50};
  int topK = 5;
  int chunkBoards = 16384;
  int threads = 10;
  size_t maxBoards = 0; // 0 = all TB boards
};

inline uint64_t hashBoardKey(const das::BoardKey &k) noexcept {
  uint64_t h = k.lo ^ (k.hi * 0x9E3779B97F4A7C15ULL);
  h ^= h >> 33;
  h *= 0xFF51AFD7ED558CCDULL;
  h ^= h >> 33;
  h *= 0xC4CEB9FE1A85EC53ULL;
  h ^= h >> 33;
  return h;
}

// Pre-allocated flat open-addressed BoardKey -> index table with O(1) generation-stamped reset.
struct BoardBatchRequest {
  struct Slot {
    das::BoardKey key{};
    uint32_t gen = 0;
    int idx = -1;
  };

  std::vector<uint16_t> rowsFlat;
  std::vector<Slot> table;
  uint32_t gen = 1;
  size_t count = 0;

  void initCapacity(size_t expectedUnique) {
    size_t cap = 1024;
    while (cap < expectedUnique * 2) {
      cap <<= 1;
    }
    if (table.size() < cap) {
      table.assign(cap, Slot{});
      gen = 1;
    }
    if (rowsFlat.capacity() < expectedUnique * das::BOARD_ROWS) {
      rowsFlat.reserve(expectedUnique * das::BOARD_ROWS);
    }
  }

  void clear(size_t expectedUnique) {
    rowsFlat.clear();
    count = 0;
    if (table.empty()) {
      initCapacity(expectedUnique);
      return;
    }
    ++gen;
    if (gen == 0U) {
      for (auto &s : table) {
        s.gen = 0U;
      }
      gen = 1U;
    }
  }

  void grow() {
    std::vector<Slot> old;
    old.swap(table);
    const size_t newCap = std::max<size_t>(1024, old.size() * 2);
    table.assign(newCap, Slot{});
    const size_t mask = newCap - 1;
    const uint32_t curGen = gen;
    for (const auto &s : old) {
      if (s.gen == curGen) {
        size_t pos = static_cast<size_t>(hashBoardKey(s.key)) & mask;
        while (table[pos].gen == curGen) {
          pos = (pos + 1) & mask;
        }
        table[pos] = s;
      }
    }
  }

  int add(const das::BoardKey &key) {
    if ((count + 1) * 10 >= table.size() * 6) {
      grow();
    }
    const size_t mask = table.size() - 1;
    const uint32_t curGen = gen;
    size_t pos = static_cast<size_t>(hashBoardKey(key)) & mask;
    while (table[pos].gen == curGen) {
      if (table[pos].key == key) {
        return table[pos].idx;
      }
      pos = (pos + 1) & mask;
    }
    const int idx = static_cast<int>(count++);
    table[pos] = Slot{key, curGen, idx};
    uint16_t decoded[das::BOARD_ROWS];
    das::decodeBoardKey(key, decoded);
    rowsFlat.insert(rowsFlat.end(), decoded, decoded + das::BOARD_ROWS);
    return idx;
  }
};

#ifndef _WIN32
bool writeExactFd(int fd, const void *buf, size_t n) {
  const uint8_t *p = static_cast<const uint8_t *>(buf);
  size_t sent = 0;
  while (sent < n) {
    const ssize_t w = ::write(fd, p + sent, n - sent);
    if (w < 0) {
      if (errno == EINTR) {
        if (gStopRequested.load(std::memory_order_relaxed)) {
          return false;
        }
        continue;
      }
      return false;
    }
    if (w == 0) {
      return false;
    }
    sent += static_cast<size_t>(w);
  }
  return true;
}

bool readExactFd(int fd, void *buf, size_t n) {
  uint8_t *p = static_cast<uint8_t *>(buf);
  size_t got = 0;
  while (got < n) {
    const ssize_t r = ::read(fd, p + got, n - got);
    if (r < 0) {
      if (errno == EINTR) {
        if (gStopRequested.load(std::memory_order_relaxed)) {
          return false;
        }
        continue;
      }
      return false;
    }
    if (r == 0) {
      return false;
    }
    got += static_cast<size_t>(r);
  }
  return true;
}
#else
bool writeExactFd(int, const void *buf, size_t n) {
  return n == 0 || (std::fwrite(buf, 1, n, stdout) == n && std::fflush(stdout) == 0);
}
bool readExactFd(int, void *buf, size_t n) { return n == 0 || std::fread(buf, 1, n, stdin) == n; }
#endif

// Queries eval_server.py --all7: sends k + k*20*u16 rows, reads k*7*f32 values.
bool queryExternalBatchAll7(const BoardBatchRequest &req, std::vector<float> &outVals) {
  const uint32_t k = static_cast<uint32_t>(req.count);
  outVals.resize(static_cast<size_t>(k) * das::NUM_PIECES);
  if (k == 0U) {
    return true;
  }
  if (gStopRequested.load(std::memory_order_relaxed)) {
    return false;
  }
  if (!writeExactFd(STDOUT_FILENO, &k, sizeof(k))
      || !writeExactFd(STDOUT_FILENO, req.rowsFlat.data(),
                       req.rowsFlat.size() * sizeof(uint16_t))) {
    return false;
  }
  return readExactFd(STDIN_FILENO, outVals.data(), outVals.size() * sizeof(float));
}

void sendShutdown() {
  const uint32_t zero = 0U;
  (void)writeExactFd(STDOUT_FILENO, &zero, sizeof(zero));
}

struct SelectedCand {
  das::BoardKey key{};
  uint8_t lc = 0;
  float proxyQ = 0.0f;
  float proxyRaw = 0.0f;
  int extIdx = -1;
};

struct SlotWork {
  bool haveZeroCont = false;
  double bestZeroContQ = 0.0;
  uint8_t numSel = 0;
  std::array<SelectedCand, 16> sel{}; // Supports topK up to 16
};

struct ChunkBuffer {
  size_t startBoard = 0;
  size_t count = 0;
  uint64_t rawSel = 0;
  std::vector<SlotWork> work;
  BoardBatchRequest req;
};

std::string formatMarginTag(double m) {
  char buf[32];
  std::snprintf(buf, sizeof(buf), "m%03d", static_cast<int>(std::llround(m * 1000.0)));
  return std::string(buf);
}

} // namespace

int main(int argc, char **argv) {
#ifndef _WIN32
  signal(SIGPIPE, SIG_IGN);
  signal(SIGINT, prescoreStopHandler);
  signal(SIGTERM, prescoreStopHandler);
#endif

  Config cfg;
  for (int i = 1; i < argc; ++i) {
    std::string_view arg(argv[i]);
    auto getVal = [&](std::string_view pfx) -> std::string_view { return arg.substr(pfx.size()); };
    if (arg.rfind("--tb=", 0) == 0) {
      cfg.tbPath = std::string(getVal("--tb="));
    } else if (arg.rfind("--proxy-nn=", 0) == 0) {
      cfg.proxyNnPath = std::string(getVal("--proxy-nn="));
    } else if (arg.rfind("--out-prefix=", 0) == 0) {
      cfg.outPrefix = std::string(getVal("--out-prefix="));
    } else if (arg.rfind("--margins=", 0) == 0) {
      cfg.margins.clear();
      std::string s(getVal("--margins="));
      if (s.empty() || s.back() == ',') {
        std::fprintf(stderr, "Invalid empty/trailing-comma --margins\n");
        sendShutdown();
        return 1;
      }
      size_t pos = 0;
      while (pos < s.size()) {
        size_t c = s.find(',', pos);
        std::string_view tok = (c == std::string::npos) ? std::string_view(s).substr(pos)
                                                        : std::string_view(s).substr(pos, c - pos);
        pos = (c == std::string::npos) ? s.size() : c + 1;
        double mv = 0.0;
        if (!parseDoubleStrict(tok, mv) || mv < 0.0) {
          std::fprintf(stderr, "Invalid margin token in --margins: '%.*s'\n",
                       static_cast<int>(tok.size()), tok.data());
          sendShutdown();
          return 1;
        }
        cfg.margins.push_back(mv);
      }
    } else if (arg.rfind("--top-k=", 0) == 0) {
      if (!parseIntStrict(getVal("--top-k="), cfg.topK)) {
        std::fprintf(stderr, "Invalid --top-k\n");
        sendShutdown();
        return 1;
      }
    } else if (arg.rfind("--chunk=", 0) == 0) {
      if (!parseIntStrict(getVal("--chunk="), cfg.chunkBoards)) {
        std::fprintf(stderr, "Invalid --chunk\n");
        sendShutdown();
        return 1;
      }
    } else if (arg.rfind("--threads=", 0) == 0) {
      if (!parseIntStrict(getVal("--threads="), cfg.threads)) {
        std::fprintf(stderr, "Invalid --threads\n");
        sendShutdown();
        return 1;
      }
    } else if (arg.rfind("--max-boards=", 0) == 0) {
      if (!parseSizeStrict(getVal("--max-boards="), cfg.maxBoards)) {
        std::fprintf(stderr, "Invalid --max-boards\n");
        sendShutdown();
        return 1;
      }
    } else {
      std::fprintf(stderr, "Unknown arg: %s\n", argv[i]);
      sendShutdown();
      return 1;
    }
  }
  if (cfg.tbPath.empty()
      || cfg.proxyNnPath.empty()
      || cfg.outPrefix.empty()
      || cfg.margins.empty()
      || cfg.topK <= 0
      || cfg.topK > 16
      || cfg.chunkBoards <= 0
      || cfg.threads <= 0) {
    std::fprintf(stderr, "Invalid/missing args. Required: --tb --proxy-nn --out-prefix (topK "
                         "1..16, threads >= 1)\n");
    sendShutdown();
    return 1;
  }

  // Ensure margin filename tags are strictly unique
  {
    std::unordered_set<std::string> seenTags;
    for (double m : cfg.margins) {
      std::string tag = formatMarginTag(m);
      if (!seenTags.insert(tag).second) {
        std::fprintf(stderr, "Duplicate/colliding margin tag '%s' in --margins\n", tag.c_str());
        sendShutdown();
        return 1;
      }
    }
  }

  das::MappedNnbTablebase mtb;
  std::string err;
  if (!mtb.open(cfg.tbPath, &err, false)) {
    std::fprintf(stderr, "Failed opening TB: %s\n", err.c_str());
    sendShutdown();
    return 1;
  }
  const size_t fullBoards = static_cast<size_t>(mtb.size());
  const double gamma = mtb.gamma();
  const int level = mtb.level();
  const int gravity = mtb.gravity();
  const das::RngMode rngMode = mtb.rngMode();
  const das::InputSpeed inputSpeed = mtb.inputSpeed();
  const das::DiscountMode discMode = mtb.discountMode();

  std::vector<das::BoardKey> allKeys(fullBoards);
  for (size_t i = 0; i < fullBoards; ++i) {
    allKeys[i] = mtb.keyAt(static_cast<uint64_t>(i));
  }
  mtb.close();

  // Build exact FlatBoardIndex over FULL TB so in-TB detection matches solve_20row bit-for-bit!
  das::FlatBoardIndex index;
  if (!index.build(allKeys, &err)) {
    std::fprintf(stderr, "Failed building FlatBoardIndex: %s\n", err.c_str());
    sendShutdown();
    return 1;
  }

  das::TinyDasNet proxyNn;
  if (!proxyNn.loadForMode(cfg.proxyNnPath, das::PlayMode::NoNextBox, &err)) {
    std::fprintf(stderr, "Failed loading proxy NN: %s\n", err.c_str());
    sendShutdown();
    return 1;
  }
  if (proxyNn.isFiniteHorizon()
      || proxyNn.rngMode != rngMode
      || proxyNn.inputSpeed != inputSpeed
      || (proxyNn.trainedLevel != 0U && static_cast<int>(proxyNn.trainedLevel) != level)) {
    std::fprintf(stderr, "Proxy NN metadata mismatch (FH=%d rng=%d/%d speed=%d/%d level=%u/%d)\n",
                 proxyNn.isFiniteHorizon() ? 1 : 0, static_cast<int>(proxyNn.rngMode),
                 static_cast<int>(rngMode), static_cast<int>(proxyNn.inputSpeed),
                 static_cast<int>(inputSpeed), static_cast<unsigned>(proxyNn.trainedLevel), level);
    sendShutdown();
    return 1;
  }

  const size_t nBoards = (cfg.maxBoards > 0) ? std::min(cfg.maxBoards, fullBoards) : fullBoards;
  const uint64_t keysHash = computeKeysHash(allKeys.data(), nBoards);
  const das::StepDiscountTable20 disc = das::StepDiscountTable20::make(gamma, discMode);
  const size_t nMargins = cfg.margins.size();
  const std::string pidTag =
#ifndef _WIN32
      std::to_string(static_cast<long long>(::getpid()));
#else
      "tmp";
#endif

  // Open temporary output files for each margin and write validated 56-byte headers
  std::vector<std::string> finalPaths(nMargins), tmpPaths(nMargins);
  std::vector<std::ofstream> outs(nMargins);
  for (size_t mi = 0; mi < nMargins; ++mi) {
    finalPaths[mi] = cfg.outPrefix + "_" + formatMarginTag(cfg.margins[mi]) + ".bin";
    tmpPaths[mi] = finalPaths[mi] + ".tmp." + pidTag;
    outs[mi].open(tmpPaths[mi], std::ios::binary | std::ios::trunc);
    if (!outs[mi]) {
      std::fprintf(stderr, "Failed opening output %s\n", tmpPaths[mi].c_str());
      sendShutdown();
      return 1;
    }
    BestOutHeaderV1 hdr{};
    std::memcpy(hdr.magic, "SRNBO001", 8);
    hdr.numBoards = static_cast<uint64_t>(nBoards);
    hdr.keysHash = keysHash;
    hdr.gamma = gamma;
    hdr.margin = cfg.margins[mi];
    hdr.topK = static_cast<uint32_t>(cfg.topK);
    hdr.level = static_cast<uint32_t>(level);
    hdr.discountMode = static_cast<uint32_t>(discMode);
    hdr.reserved = 0U;
    outs[mi].write(reinterpret_cast<const char *>(&hdr), sizeof(hdr));
    if (!outs[mi].good()) {
      std::fprintf(stderr, "Failed writing header to %s\n", tmpPaths[mi].c_str());
      sendShutdown();
      return 1;
    }
  }

  std::fprintf(stderr,
               "[prescore] boards=%zu/%zu | topK=%d | chunk=%d | threads=%d | margins=%zu | "
               "gamma=%.5f level=%d discMode=%u (all7 + double-buffered)\n",
               nBoards, fullBoards, cfg.topK, cfg.chunkBoards, cfg.threads, nMargins, gamma, level,
               static_cast<unsigned>(discMode));
  std::fflush(stderr);

  das::detail::PersistentWorkerPool pool(cfg.threads);
  std::array<ChunkBuffer, 2> bufs;
  const size_t chunkSlots = static_cast<size_t>(cfg.chunkBoards) * das::NUM_PIECES;
  const size_t initUniqueEst =
      static_cast<size_t>(cfg.chunkBoards) * static_cast<size_t>(cfg.topK) * 4;
  for (auto &cb : bufs) {
    cb.work.resize(chunkSlots);
    cb.req.initCapacity(initUniqueEst);
  }
  std::vector<std::vector<uint32_t>> chunkWords(nMargins, std::vector<uint32_t>(chunkSlots, 0U));
  std::vector<float> extVals;

  // Prepares one chunk (10T CPU move-gen + bigfracB top-K + fast flat BoardKey dedup).
  auto prepareChunk = [&](ChunkBuffer &cb, size_t startBoard, size_t cnt) {
    cb.startBoard = startBoard;
    cb.count = cnt;
    cb.rawSel = 0;

    pool.runSubrange(0, cnt, 64, [&](int /*tid*/, size_t subBegin, size_t subEnd) {
      das::PlacementList pl;
      uint16_t srcRows[das::BOARD_ROWS];
      uint16_t afterRows[das::BOARD_ROWS];
      std::array<SelectedCand, das::MAX_PLACEMENTS> candBuf{};

      for (size_t i = subBegin; i < subEnd; ++i) {
        das::decodeBoardKey(allKeys[startBoard + i], srcRows);
        const das::Board20 b = das::Board20::fromRows(srcRows);
        const das::TuckSetupInfo tucks = das::computeTuckSetupInfo(b);

        for (int p = 0; p < das::NUM_PIECES; ++p) {
          SlotWork &sw = cb.work[i * das::NUM_PIECES + static_cast<size_t>(p)];
          sw.haveZeroCont = false;
          sw.bestZeroContQ = 0.0;
          sw.numSel = 0;

          das::findPlacements10Hz(b, tucks, p, gravity, pl);
          int nAlive = 0;

          for (int j = 0; j < pl.count; ++j) {
            const auto &mv = pl.data[j];
            const uint8_t lc = das::applyPlacement20(b, p, mv.rot, mv.x, mv.y, afterRows);
            const int sr = (lc == 0) ? std::max(0, std::min(static_cast<int>(b.topNonEmptyRow),
                                                            static_cast<int>(mv.y)))
                                     : 0;
            das::BoardKey ak{};
            const bool fitsKey = das::encodeBoardKey(afterRows, ak, sr);
            const uint32_t cid = fitsKey ? index.find(ak) : das::INVALID_BOARD_ID;
            if (cid != das::INVALID_BOARD_ID) {
              continue; // In-TB move handled by solver directly
            }
            const double rew = das::REWARD_NORM_TETRIS[lc];
            // Guaranteed lower bound for EVERY OUT move (continuation >= 0.0):
            // ensures top-K pre-filtering can never drop a 4-line Tetris or other clear.
            if (!sw.haveZeroCont || rew > sw.bestZeroContQ) {
              sw.haveZeroCont = true;
              sw.bestZeroContQ = rew;
            }
            if (!fitsKey) {
              continue; // Hard invariant: !fitsKey (>= 10 holes) -> continuation 0.0
            }
            const bool topBusy =
                ((afterRows[0] | afterRows[1] | afterRows[2]) & das::FULL_ROW_MASK) != 0U;
            if (topBusy && !das::anyPieceHasLegalMove10Hz(afterRows, gravity)) {
              continue; // Hard invariant: deadSpawn -> continuation 0.0
            }
            double raw = 0.0, nonNeg = 0.0;
            // Pass -1 for gravity because topBusy dead-spawn check was already performed above.
            proxyNn.evalContinuationPair(afterRows, p, raw, nonNeg, -1);
            SelectedCand &sc = candBuf[static_cast<size_t>(nAlive++)];
            sc.key = ak;
            sc.lc = lc;
            sc.proxyQ = static_cast<float>(rew + disc.f[lc] * nonNeg);
            sc.proxyRaw = static_cast<float>(rew + disc.f[lc] * raw);
            sc.extIdx = -1;
          }

          if (nAlive > 0) {
            const int keep = std::min(nAlive, cfg.topK);
            if (keep < nAlive) {
              std::partial_sort(candBuf.begin(), candBuf.begin() + keep, candBuf.begin() + nAlive,
                                [](const SelectedCand &a, const SelectedCand &b) {
                                  if (a.proxyQ != b.proxyQ) {
                                    return a.proxyQ > b.proxyQ;
                                  }
                                  return a.proxyRaw > b.proxyRaw;
                                });
            }
            sw.numSel = static_cast<uint8_t>(keep);
            for (int k = 0; k < keep; ++k) {
              sw.sel[static_cast<size_t>(k)] = candBuf[static_cast<size_t>(k)];
            }
          }
        }
      }
    });

    // Deduplicate selected OUT boards by lossless BoardKey (all 7 piece heads returned in 1 MPS
    // call!)
    cb.req.clear(initUniqueEst);
    uint64_t rawSel = 0;
    for (size_t i = 0; i < cnt; ++i) {
      for (int p = 0; p < das::NUM_PIECES; ++p) {
        SlotWork &sw = cb.work[i * das::NUM_PIECES + static_cast<size_t>(p)];
        for (uint8_t k = 0; k < sw.numSel; ++k) {
          sw.sel[k].extIdx = cb.req.add(sw.sel[k].key);
          ++rawSel;
        }
      }
    }
    cb.rawSel = rawSel;
  };

  uint64_t totalSentBoards = 0;
  uint64_t totalRawSel = 0;
  uint64_t nonFiniteCnt = 0;
  std::vector<double> sumBestOut(nMargins, 0.0);
  std::vector<double> maxBestOut(nMargins, 0.0);
  std::vector<uint64_t> cntBestOut(nMargins, 0ULL);
  std::vector<uint64_t> overflowCnt(nMargins, 0ULL);

  const auto tStart = std::chrono::steady_clock::now();
  const uint32_t emptyAct = das::packPolicyAction(das::INVALID_BOARD_ID, 0);

  bool ok = true;
  size_t doneBoards = 0;
  size_t chunkIdx = 0;

  // Prime buffer 0 synchronously
  if (nBoards > 0 && !gStopRequested.load(std::memory_order_relaxed)) {
    const size_t cnt0 = std::min<size_t>(static_cast<size_t>(cfg.chunkBoards), nBoards);
    prepareChunk(bufs[0], 0, cnt0);
  }

  while (doneBoards < nBoards && !gStopRequested.load(std::memory_order_relaxed)) {
    const int curIdx = static_cast<int>(chunkIdx & 1U);
    const int nxtIdx = curIdx ^ 1;
    ChunkBuffer &cur = bufs[static_cast<size_t>(curIdx)];
    const size_t cnt = cur.count;
    const size_t nextStart = cur.startBoard + cnt;

    // Launch CPU prep of next chunk concurrently with MPS RPC of current chunk!
    std::thread prepThread;
    if (nextStart < nBoards && !gStopRequested.load(std::memory_order_relaxed)) {
      const size_t nextCnt =
          std::min<size_t>(static_cast<size_t>(cfg.chunkBoards), nBoards - nextStart);
      prepThread = std::thread([&, nxtIdx, nextStart, nextCnt]() {
        prepareChunk(bufs[static_cast<size_t>(nxtIdx)], nextStart, nextCnt);
      });
    }

    totalRawSel += cur.rawSel;
    totalSentBoards += cur.req.count;
    const bool rpcOk = queryExternalBatchAll7(cur.req, extVals);

    if (prepThread.joinable()) {
      prepThread.join();
    }

    if (!rpcOk) {
      if (!gStopRequested.load()) {
        std::fprintf(stderr, "RPC failure at board %zu\n", doneBoards);
      }
      ok = false;
      break;
    }

    // Fold exact packTerminalPayoff words for ALL requested margins simultaneously
    for (size_t mi = 0; mi < nMargins; ++mi) {
      const double mVal = cfg.margins[mi];
      uint32_t *dst = chunkWords[mi].data();
      for (size_t i = 0; i < cnt; ++i) {
        for (int p = 0; p < das::NUM_PIECES; ++p) {
          const size_t slot = i * das::NUM_PIECES + static_cast<size_t>(p);
          const SlotWork &sw = cur.work[slot];
          bool haveOut = false;
          double bestQ = 0.0;
          uint32_t bestAct = emptyAct;

          if (sw.haveZeroCont) {
            const uint32_t tw = das::packTerminalPayoff(sw.bestZeroContQ);
            bestQ = das::unpackTerminalPayoff(tw);
            bestAct = tw;
            haveOut = true;
          }
          for (uint8_t k = 0; k < sw.numSel; ++k) {
            const SelectedCand &sc = sw.sel[k];
            const double raw = static_cast<double>(
                extVals[static_cast<size_t>(sc.extIdx) * das::NUM_PIECES + static_cast<size_t>(p)]);
            if (!std::isfinite(raw)) {
              ++nonFiniteCnt;
              continue;
            }
            const double cont = std::max(0.0, raw - mVal);
            const double qRaw = das::REWARD_NORM_TETRIS[sc.lc] + disc.f[sc.lc] * cont;
            if (qRaw > das::TERMINAL_MAX_PAYOFF) {
              ++overflowCnt[mi];
            }
            const uint32_t tw = das::packTerminalPayoff(qRaw);
            const double qQuant = das::unpackTerminalPayoff(tw);
            if (!haveOut || qQuant > bestQ) {
              haveOut = true;
              bestQ = qQuant;
              bestAct = tw;
            }
          }
          dst[slot] = bestAct;
          if (haveOut) {
            sumBestOut[mi] += bestQ;
            if (bestQ > maxBestOut[mi]) {
              maxBestOut[mi] = bestQ;
            }
            ++cntBestOut[mi];
          }
        }
      }
      outs[mi].write(reinterpret_cast<const char *>(dst),
                     static_cast<std::streamsize>(cnt * das::NUM_PIECES * sizeof(uint32_t)));
      if (!outs[mi].good()) {
        std::fprintf(stderr, "Disk write error on %s\n", tmpPaths[mi].c_str());
        ok = false;
        break;
      }
    }
    if (!ok) {
      break;
    }

    doneBoards += cnt;
    ++chunkIdx;
    if (doneBoards == nBoards || (chunkIdx % 10 == 0)) {
      const double el =
          std::chrono::duration<double>(std::chrono::steady_clock::now() - tStart).count();
      const double tbRate = static_cast<double>(doneBoards) / std::max(el, 1e-6);
      const double eta = static_cast<double>(nBoards - doneBoards) / std::max(tbRate, 1e-6);
      std::fprintf(
          stderr,
          "[prescore] %zu/%zu TB boards (%.0f TB/s) | elapsed %.1fs ETA %.1fs | "
          "sent=%.2fM (%.1f/TB, dedup=%.2fx)\n",
          doneBoards, nBoards, tbRate, el, eta, static_cast<double>(totalSentBoards) / 1e6,
          static_cast<double>(totalSentBoards) / std::max(1.0, static_cast<double>(doneBoards)),
          static_cast<double>(totalRawSel) / std::max(1.0, static_cast<double>(totalSentBoards)));
      std::fflush(stderr);
    }
  }

  for (size_t mi = 0; mi < nMargins; ++mi) {
    outs[mi].flush();
    outs[mi].close();
    if (outs[mi].fail()) {
      std::fprintf(stderr, "Flush/close error on %s\n", tmpPaths[mi].c_str());
      ok = false;
    }
  }
  sendShutdown();

  uint64_t totalOverflow = 0;
  for (uint64_t ov : overflowCnt) {
    totalOverflow += ov;
  }
  if (!ok || doneBoards != nBoards || nonFiniteCnt > 0 || totalOverflow > 0) {
    std::fprintf(stderr,
                 "[prescore] FAILED/ABORTED at %zu/%zu boards (nonFinite=%llu overflow=%llu; "
                 "tmp files retained)\n",
                 doneBoards, nBoards, static_cast<unsigned long long>(nonFiniteCnt),
                 static_cast<unsigned long long>(totalOverflow));
    return gStopRequested.load() ? 130 : 1;
  }

  for (size_t mi = 0; mi < nMargins; ++mi) {
    if (std::rename(tmpPaths[mi].c_str(), finalPaths[mi].c_str()) != 0) {
      std::fprintf(stderr, "Rename failed %s -> %s\n", tmpPaths[mi].c_str(),
                   finalPaths[mi].c_str());
      return 1;
    }
    const double meanB =
        cntBestOut[mi] > 0 ? sumBestOut[mi] / static_cast<double>(cntBestOut[mi]) : 0.0;
    std::fprintf(stderr,
                 "[prescore] Wrote %s | m=%.3f | meanBestOut=%.4f maxBestOut=%.4f overflow=%llu\n",
                 finalPaths[mi].c_str(), cfg.margins[mi], meanB, maxBestOut[mi],
                 static_cast<unsigned long long>(overflowCnt[mi]));
  }
  return 0;
}
