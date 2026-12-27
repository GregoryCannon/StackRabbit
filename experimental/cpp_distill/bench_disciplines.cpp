// Full-game production PRECOMPUTE benchmark across the 4 live-play disciplines
// (18 -> 29, 0 -> 230 lines, paired NES piece sequences):
//   1. das_noqt_nnb : DAS, no quicktap ("X....."), NNB (reactionTime = 60 -> usedNoNextBoxPath)
//   2. das_noqt_18f : DAS, no quicktap ("X....."), 18-frame reaction time
//   3. das_qt8_18f  : DAS + 8-high quicktap ("X.."), 18-frame reaction time
//   4. hz30_18f     : 30 Hz tap/roll ("X."), 18-frame reaction time
//
// Calls the exact production mainProcess(..., PRECOMPUTE, &timing) endpoint on every move,
// carrying board, level, lines, and dasCharge directly from the returned PRECOMPUTE response
// (matching stackrabbit.lua and live_game_server.cpp). Games run sequentially so each move
// gets uncontended 7-thread precompute CPU under the live-game timeBudgetMs deadline.
//
// Build:
//   clang++ -O3 -std=c++17 -pthread -Wall -Wextra -Werror \
//     -I src/backend -I experimental/das_tablebase \
//     experimental/cpp_distill/bench_disciplines.cpp -o build/cpp_distill/bench_disciplines
//
// Example:
//   ./build/cpp_distill/bench_disciplines --games=50 --budget-ms=160 --depth=4 --aggro=aggro

#include "main.cpp"
#include "core_20row.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

struct DisciplineSpec {
  const char *name;
  const char *label;
  bool useDas;
  const char *timeline;
  int firstPieceRt; // reactionTime on piece 0 (0 for RT disciplines, 60 for pure NNB)
  int normalRt;     // reactionTime on pieces >= 1 (18 for RT disciplines, 60 for pure NNB)
  bool expectNoAdj; // true for pure NNB: assert engine never peeks at nextPiece
};

struct RunConfig {
  int numGames = 50;
  uint64_t seedBase = 800000ULL;
  int startLevel = 18;
  int maxLines = 230;
  int expectimaxDepth = 4;
  std::string stageBreadths;
  int timeBudgetMs = 160; // 0 = omit timeBudgetMs (fixed-depth mode)
  std::string aggroStr = "aggro";
  std::string onlyDiscipline;
  std::string outJsonlPath;
};

struct ParsedOutcome {
  bool valid = false;
  std::string board;
  int level = 18;
  int lines = 0;
  int dasCharge = -1;
};

struct GameResult {
  double score = 0.0;
  int lines = 0;
  int pieces = 0;
  int tetrisLines = 0;
  int totalCleared = 0;
  bool survivedGoal = false;
  int deathLines = -1;
  int numAdjustmentsUsed = 0;
  std::vector<double> moveMs;
};

static constexpr char kPieceChars[7] = {'I', 'O', 'L', 'J', 'T', 'S', 'Z'};

static int nesPoints(int lc, int postLevel) noexcept {
  static constexpr int kBase[5] = {0, 40, 100, 300, 1200};
  if (lc < 1 || lc > 4) {
    return 0;
  }
  return kBase[lc] * (postLevel + 1);
}

// Parses a PRECOMPUTE placement payload:
//   <relRot>,<relX>,<relY>|<sequence>|<board200>|<level>|<lines>|<dasChargeAfter>
static bool parsePlacementPayload(const std::string &payload, ParsedOutcome &out) {
  out = {};
  std::vector<std::string> parts;
  size_t pos = 0;
  while (true) {
    const size_t sep = payload.find('|', pos);
    if (sep == std::string::npos) {
      parts.push_back(payload.substr(pos));
      break;
    }
    parts.push_back(payload.substr(pos, sep - pos));
    pos = sep + 1;
  }
  if (parts.size() != 6 || parts[2].size() != 200) {
    return false;
  }
  int lvl = 0;
  int lns = 0;
  int das = -1;
  if (!parseStrictInt(parts[3], lvl)
      || !parseStrictInt(parts[4], lns)
      || !parseStrictInt(parts[5], das)) {
    return false;
  }
  out.valid = true;
  out.board = parts[2];
  out.level = lvl;
  out.lines = lns;
  out.dasCharge = das;
  return true;
}

static bool parsePrecomputeResponse(const std::string &resp, int reactionTime, int nextPieceIdx,
                                    bool expectNoAdj, ParsedOutcome &out, bool &usedAdjustment,
                                    std::string &errorOut) {
  out = {};
  usedAdjustment = false;
  if (resp.rfind("Error:", 0) == 0) {
    errorOut = resp;
    return false;
  }
  if (resp == "none") {
    return true; // Topped out (out.valid == false)
  }

  std::string defaultPayload;
  std::string piecePayloads[7];
  size_t pos = 0;
  while (pos < resp.size()) {
    const size_t nl = resp.find('\n', pos);
    const std::string line =
        (nl == std::string::npos) ? resp.substr(pos) : resp.substr(pos, nl - pos);
    const size_t colon = line.find(':');
    if (colon != std::string::npos) {
      const std::string tag = line.substr(0, colon);
      const std::string val = line.substr(colon + 1);
      if (tag == "Default") {
        defaultPayload = val;
      } else if (tag.size() == 1) {
        for (int p = 0; p < 7; ++p) {
          if (tag[0] == kPieceChars[p]) {
            piecePayloads[p] = val;
            break;
          }
        }
      }
    }
    if (nl == std::string::npos) {
      break;
    }
    pos = nl + 1;
  }

  if (expectNoAdj) {
    for (int p = 0; p < 7; ++p) {
      if (piecePayloads[p] != "continue" && piecePayloads[p] != "none") {
        errorOut = "Expected pure NNB (no mid-air adjustments), but piece "
                   + std::string(1, kPieceChars[p])
                   + " returned: "
                   + piecePayloads[p].substr(0, 32);
        return false;
      }
    }
  }

  ParsedOutcome defaultOutcome{};
  if (reactionTime > 0) {
    if (!parsePlacementPayload(defaultPayload, defaultOutcome)) {
      errorOut = "Failed to parse Default line: " + defaultPayload.substr(0, 64);
      return false;
    }
  }

  const std::string &adjPayload = piecePayloads[nextPieceIdx];
  if (reactionTime > 0 && (adjPayload == "continue" || adjPayload == "none")) {
    out = defaultOutcome;
    return true;
  }
  if (reactionTime == 0 && adjPayload == "none") {
    return true; // Topped out at reactionTime == 0
  }
  if (!parsePlacementPayload(adjPayload, out)) {
    errorOut = "Failed to parse piece adjustment line: " + adjPayload.substr(0, 64);
    return false;
  }
  usedAdjustment = (reactionTime > 0);
  return true;
}

static GameResult runOneGame(const DisciplineSpec &disc, const RunConfig &cfg, uint64_t gameSeed) {
  GameResult gr{};
  gr.moveMs.reserve(650);

  std::string board(200, '0');
  int level = cfg.startLevel;
  int lines = 0;
  int dasCharge = disc.useDas ? 0 : -1;

  das::Rng rng(gameSeed);
  int curPieceIdx = rng.sampleOpeningPiece(das::RngMode::Nes);
  int nextPieceIdx = rng.sampleNextPiece(das::RngMode::Nes, curPieceIdx);

  const int maxPieces = std::max(1500, cfg.maxLines * 8);
  const std::string budgetStr = cfg.timeBudgetMs > 0 ? std::to_string(cfg.timeBudgetMs) : "";

  for (int mv = 0; mv < maxPieces && lines < cfg.maxLines; ++mv) {
    const int rt = (mv == 0) ? disc.firstPieceRt : disc.normalRt;
    std::string pipe;
    pipe.reserve(280);
    pipe += board;
    pipe += '|';
    pipe += std::to_string(level);
    pipe += '|';
    pipe += std::to_string(lines);
    pipe += '|';
    pipe += std::to_string(curPieceIdx);
    pipe += "|-1|";
    pipe += disc.timeline;
    pipe += '|';
    pipe += std::to_string(cfg.expectimaxDepth);
    pipe += '|';
    pipe += cfg.stageBreadths;
    pipe += '|';
    pipe += budgetStr;
    pipe += '|';
    pipe += cfg.aggroStr;
    pipe += '|';
    pipe += std::to_string(dasCharge);
    pipe += '|';
    pipe += std::to_string(rt);
    pipe += '|';

    const auto t0 = std::chrono::steady_clock::now();
    EngineTimingContext timing{};
    timing.hasRequestReceived = true;
    timing.requestReceived = t0;
    const std::string resp = mainProcess(pipe.c_str(), PRECOMPUTE, &timing);
    const double dtMs =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    gr.moveMs.push_back(dtMs);

    ParsedOutcome next{};
    bool usedAdj = false;
    std::string parseErr;
    if (!parsePrecomputeResponse(resp, rt, nextPieceIdx, disc.expectNoAdj, next, usedAdj,
                                 parseErr)) {
      fprintf(stderr, "FATAL [%s seed=%llu mv=%d]: %s\n", disc.name,
              static_cast<unsigned long long>(gameSeed), mv, parseErr.c_str());
      std::exit(2);
    }
    if (!next.valid) {
      gr.deathLines = lines;
      break;
    }

    const int lc = next.lines - lines;
    if (lc < 0 || lc > 4) {
      fprintf(stderr, "FATAL [%s seed=%llu mv=%d]: illegal line delta %d (%d -> %d)\n", disc.name,
              static_cast<unsigned long long>(gameSeed), mv, lc, lines, next.lines);
      std::exit(2);
    }
    if (lc > 0) {
      gr.score += static_cast<double>(nesPoints(lc, next.level));
      gr.totalCleared += lc;
      if (lc == 4) {
        gr.tetrisLines += 4;
      }
    }
    if (usedAdj) {
      gr.numAdjustmentsUsed++;
    }

    board = std::move(next.board);
    level = next.level;
    lines = next.lines;
    dasCharge = disc.useDas ? next.dasCharge : -1;
    gr.lines = lines;
    gr.pieces = mv + 1;

    curPieceIdx = nextPieceIdx;
    nextPieceIdx = rng.sampleNextPiece(das::RngMode::Nes, curPieceIdx);
  }

  gr.survivedGoal = (lines >= cfg.maxLines);
  return gr;
}

static double percentile(std::vector<double> &v, double p) {
  if (v.empty()) {
    return 0.0;
  }
  const size_t idx =
      std::min(v.size() - 1, static_cast<size_t>(std::floor(p * static_cast<double>(v.size()))));
  std::nth_element(v.begin(), v.begin() + static_cast<ptrdiff_t>(idx), v.end());
  return v[idx];
}

static bool parseStrictUint64(const char *s, uint64_t &outVal) {
  if (s == nullptr || *s == '\0') {
    return false;
  }
  uint64_t acc = 0;
  for (const char *p = s; *p != '\0'; ++p) {
    if (*p < '0' || *p > '9') {
      return false;
    }
    const uint64_t digit = static_cast<uint64_t>(*p - '0');
    if (acc > (UINT64_MAX - digit) / 10ULL) {
      return false;
    }
    acc = acc * 10ULL + digit;
  }
  outVal = acc;
  return true;
}

} // namespace

int main(int argc, char **argv) {
  static const DisciplineSpec kDisciplines[] = {
      {"das_noqt_nnb", "DAS no-QT NNB", true, "X.....", 60, 60, true},
      {"das_noqt_18f", "DAS no-QT 18f RT", true, "X.....", 0, 18, false},
      {"das_qt8_18f", "DAS + 8-high QT 18f RT", true, "X..", 0, 18, false},
      {"hz30_18f", "30 Hz 18f RT", false, "X.", 0, 18, false},
  };

  RunConfig cfg{};
  for (int i = 1; i < argc; ++i) {
    if (std::strncmp(argv[i], "--games=", 8) == 0) {
      if (!parseStrictInt(argv[i] + 8, cfg.numGames) || cfg.numGames < 1) {
        fprintf(stderr, "Error: invalid --games (expected integer >= 1): %s\n", argv[i] + 8);
        return 1;
      }
    } else if (std::strncmp(argv[i], "--seed=", 7) == 0) {
      if (!parseStrictUint64(argv[i] + 7, cfg.seedBase)) {
        fprintf(stderr, "Error: invalid --seed (expected non-negative integer): %s\n", argv[i] + 7);
        return 1;
      }
    } else if (std::strncmp(argv[i], "--depth=", 8) == 0) {
      if (!parseStrictInt(argv[i] + 8, cfg.expectimaxDepth)
          || cfg.expectimaxDepth < 0
          || cfg.expectimaxDepth > MAX_EXPECTIMAX_DEPTH) {
        fprintf(stderr, "Error: invalid --depth (expected 0-%d): %s\n", MAX_EXPECTIMAX_DEPTH,
                argv[i] + 8);
        return 1;
      }
    } else if (std::strncmp(argv[i], "--breadths=", 11) == 0) {
      cfg.stageBreadths = argv[i] + 11;
    } else if (std::strncmp(argv[i], "--budget-ms=", 12) == 0) {
      if (!parseStrictInt(argv[i] + 12, cfg.timeBudgetMs)
          || cfg.timeBudgetMs < 0
          || cfg.timeBudgetMs > MAX_TIME_BUDGET_MS) {
        fprintf(stderr, "Error: invalid --budget-ms (expected 0 or 1-%d): %s\n", MAX_TIME_BUDGET_MS,
                argv[i] + 12);
        return 1;
      }
    } else if (std::strncmp(argv[i], "--aggro=", 8) == 0) {
      cfg.aggroStr = argv[i] + 8;
      if (cfg.aggroStr != "safe" && cfg.aggroStr != "aggro" && cfg.aggroStr != "hyper") {
        fprintf(stderr, "Error: invalid --aggro (expected safe, aggro, or hyper): %s\n",
                argv[i] + 8);
        return 1;
      }
    } else if (std::strncmp(argv[i], "--max-lines=", 12) == 0) {
      if (!parseStrictInt(argv[i] + 12, cfg.maxLines) || cfg.maxLines < 1) {
        fprintf(stderr, "Error: invalid --max-lines (expected integer >= 1): %s\n", argv[i] + 12);
        return 1;
      }
    } else if (std::strncmp(argv[i], "--only=", 7) == 0) {
      cfg.onlyDiscipline = argv[i] + 7;
    } else if (std::strncmp(argv[i], "--out=", 6) == 0) {
      cfg.outJsonlPath = argv[i] + 6;
    } else {
      fprintf(stderr, "Unknown arg: %s\n", argv[i]);
      return 1;
    }
  }
  if (cfg.expectimaxDepth == 0 && cfg.timeBudgetMs > 0) {
    fprintf(stderr, "Error: --budget-ms cannot be > 0 when --depth=0\n");
    return 1;
  }
  if (!cfg.onlyDiscipline.empty()) {
    bool found = false;
    FILE *outFile = nullptr;
    if (!cfg.outJsonlPath.empty()) {
      outFile = std::fopen(cfg.outJsonlPath.c_str(), "a");
      if (outFile == nullptr) {
        fprintf(stderr, "Error: failed to open --out file '%s'\n", cfg.outJsonlPath.c_str());
        return 1;
      }
    }

    for (const DisciplineSpec &disc : kDisciplines) {
      if (cfg.onlyDiscipline == disc.name) {
        found = true;
        break;
      }
    }
    if (!found) {
      fprintf(stderr,
              "Error: unknown --only discipline '%s' (expected das_noqt_nnb, das_noqt_18f, "
              "das_qt8_18f, or hz30_18f)\n",
              cfg.onlyDiscipline.c_str());
      return 1;
    }
  }

  printf("StackRabbit Production PRECOMPUTE Discipline Baseline\n");
  printf("Config: games=%d seed=%llu regime=L%d->%dL depth=%d breadths=%s budgetMs=%s aggro=%s\n\n",
         cfg.numGames, static_cast<unsigned long long>(cfg.seedBase), cfg.startLevel, cfg.maxLines,
         cfg.expectimaxDepth, cfg.stageBreadths.empty() ? "default" : cfg.stageBreadths.c_str(),
         cfg.timeBudgetMs > 0 ? std::to_string(cfg.timeBudgetMs).c_str() : "none(fixed)",
         cfg.aggroStr.c_str());
  fflush(stdout);

  FILE *outFile = nullptr;
  if (!cfg.outJsonlPath.empty()) {
    outFile = std::fopen(cfg.outJsonlPath.c_str(), "a");
    if (outFile == nullptr) {
      fprintf(stderr, "Error: failed to open --out file '%s'\n", cfg.outJsonlPath.c_str());
      return 1;
    }
  }

  for (const DisciplineSpec &disc : kDisciplines) {
    if (!cfg.onlyDiscipline.empty() && cfg.onlyDiscipline != disc.name) {
      continue;
    }
    const auto discT0 = std::chrono::steady_clock::now();
    std::vector<double> scores;
    scores.reserve(static_cast<size_t>(cfg.numGames));
    std::vector<double> allMoveMs;
    allMoveMs.reserve(static_cast<size_t>(cfg.numGames) * 600);

    int goals = 0;
    long long totalLines = 0;
    long long totalTetrisLines = 0;
    long long totalCleared = 0;
    long long totalPieces = 0;
    long long totalAdj = 0;
    long long overBudgetMoves = 0;
    int deathBuckets[5] = {}; // <130, 130-169, 170-199, 200-226, 227+
    int pieceCapHits = 0;

    for (int g = 0; g < cfg.numGames; ++g) {
      const uint64_t gameSeed = cfg.seedBase + static_cast<uint64_t>(g);
      const GameResult gr = runOneGame(disc, cfg, gameSeed);
      scores.push_back(gr.score);
      if (outFile != nullptr) {
        double gSumMs = 0.0;
        for (double ms : gr.moveMs) {
          gSumMs += ms;
        }
        const double gMeanMs =
            gr.moveMs.empty() ? 0.0 : gSumMs / static_cast<double>(gr.moveMs.size());
        fprintf(outFile,
                "{\"discipline\":\"%s\",\"seed\":%llu,\"score\":%.0f,\"lines\":%d,\"pieces\":%d,"
                "\"tetrisLines\":%d,\"totalCleared\":%d,\"survivedGoal\":%s,\"deathLines\":%d,"
                "\"adjustments\":%d,\"meanMs\":%.2f}\n",
                disc.name, static_cast<unsigned long long>(gameSeed), gr.score, gr.lines, gr.pieces,
                gr.tetrisLines, gr.totalCleared, gr.survivedGoal ? "true" : "false", gr.deathLines,
                gr.numAdjustmentsUsed, gMeanMs);
        fflush(outFile);
      }
      if (gr.survivedGoal) {
        goals++;
      } else if (gr.deathLines < 0) {
        pieceCapHits++;
      } else {
        const int dl = gr.deathLines;
        if (dl < 130) {
          deathBuckets[0]++;
        } else if (dl < 170) {
          deathBuckets[1]++;
        } else if (dl < 200) {
          deathBuckets[2]++;
        } else if (dl < 227) {
          deathBuckets[3]++;
        } else {
          deathBuckets[4]++;
        }
      }
      totalLines += gr.lines;
      totalTetrisLines += gr.tetrisLines;
      totalCleared += gr.totalCleared;
      totalPieces += gr.pieces;
      totalAdj += gr.numAdjustmentsUsed;
      for (double ms : gr.moveMs) {
        allMoveMs.push_back(ms);
        if (cfg.timeBudgetMs > 0 && ms > static_cast<double>(cfg.timeBudgetMs)) {
          overBudgetMoves++;
        }
      }
    }

    double sumScore = 0.0;
    for (double s : scores) {
      sumScore += s;
    }
    const double meanScore = sumScore / std::max(1, cfg.numGames);
    double varScore = 0.0;
    for (double s : scores) {
      const double d = s - meanScore;
      varScore += d * d;
    }
    const double seScore = (cfg.numGames > 1) ? std::sqrt(varScore
                                                          / static_cast<double>(cfg.numGames - 1)
                                                          / static_cast<double>(cfg.numGames))
                                              : 0.0;

    double sumMs = 0.0;
    double maxMs = 0.0;
    for (double ms : allMoveMs) {
      sumMs += ms;
      if (ms > maxMs) {
        maxMs = ms;
      }
    }
    const double meanMs = allMoveMs.empty() ? 0.0 : sumMs / static_cast<double>(allMoveMs.size());
    const double p50Ms = percentile(allMoveMs, 0.50);
    const double p95Ms = percentile(allMoveMs, 0.95);
    const double goalPct = 100.0 * static_cast<double>(goals) / std::max(1, cfg.numGames);
    const double trtPct =
        totalCleared > 0
            ? 100.0 * static_cast<double>(totalTetrisLines) / static_cast<double>(totalCleared)
            : 0.0;
    const double adjPct =
        totalPieces > 0 ? 100.0 * static_cast<double>(totalAdj) / static_cast<double>(totalPieces)
                        : 0.0;
    const double overPct =
        allMoveMs.empty()
            ? 0.0
            : 100.0 * static_cast<double>(overBudgetMoves) / static_cast<double>(allMoveMs.size());
    const double wallSec =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - discT0).count();

    printf("[%s] (%s)\n", disc.name, disc.label);
    printf("  Score: %.0f +- %.0f | Goal(>=%dL): %d/%d (%.1f%%) | MeanL: %.1f | TRT: %.1f%% | "
           "AdjRate: %.1f%%\n",
           meanScore, seScore, cfg.maxLines, goals, cfg.numGames, goalPct,
           static_cast<double>(totalLines) / std::max(1, cfg.numGames), trtPct, adjPct);
    printf("  Move ms: mean=%.1f p50=%.1f p95=%.1f max=%.1f (>budget=%.2f%%) | "
           "Deaths[<130/130-169/170-199/200-226/227+]: [%d/%d/%d/%d/%d]%s | Wall: %.1fs\n\n",
           meanMs, p50Ms, p95Ms, maxMs, overPct, deathBuckets[0], deathBuckets[1], deathBuckets[2],
           deathBuckets[3], deathBuckets[4],
           pieceCapHits > 0 ? (" pieceCap=" + std::to_string(pieceCapHits)).c_str() : "", wallSec);
    fflush(stdout);
  }

  if (outFile != nullptr) {
    std::fclose(outFile);
  }
  return 0;
}
