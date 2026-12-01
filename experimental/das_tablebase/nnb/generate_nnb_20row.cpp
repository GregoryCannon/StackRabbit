// generate_nnb_20row.cpp — Isolated state-set generator (SRSTV002) for 20-row No-Next-Box
// (no mid-air adjustments, 10 Hz pure DAS) tablebases.
// Supports:
//   - Round 0 neutral 1-ply eval.cpp seeding (--seed-eval-nnb)
//   - On-policy SRTBN002 + SRNNN002 rollouts (50/50 exploration + core siblings + nn-error
//   eviction)
//   - Exact 5-tier --merge-mode=pin|compete, live --target-boards early stop, save-on-fail
//   --min-boards.

#include "../state_gen_20row.hpp"
#include "nnb_cli_utils.hpp"
#include "nnb_eval_20row.hpp"
#include "nnb_io_20row.hpp"
#include "nnb_nnue_20row.hpp"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

void printUsage(FILE *stream, const char *prog) {
  fprintf(
      stream,
      "Usage: %s --out=PATH [options]\n"
      "  --seed-eval-nnb           Seed states via 1-ply eval.cpp (Round 0 only)\n"
      "  --tb=PATH                 SRTBN002 tablebase for on-policy rollouts & nn-error\n"
      "  --nn=PATH                 SRNNN002 NNUE (optional with --tb)\n"
      "  --merge=PATH              Prior SRSTV002 or SRTBN002 board set to merge\n"
      "  --merge-mode=pin|compete  pin or compete when --merge is set (default pin)\n"
      "  --level=19|18             Stationary level (default 19)\n"
      "  --rng=nes|uniform         Rollout RNG (required with --seed-eval-nnb; defaults to TB)\n"
      "  --games=N                 Max rollout games (default 30000)\n"
      "  --max-lines=N             Line cap per rollout game (default 100 L19 / 130 L18, 0=off)\n"
      "  --max-pieces=N            Piece cap per rollout game (default 500)\n"
      "  --epsilon=F               Exploration rate (default 0.12)\n"
      "  --top-k=N                 Exploration runner-up beam (default 6)\n"
      "  --out-margin=F            Partial-OUT margin during --tb rollouts (default 0.6)\n"
      "  --allout-ply2-top-k=K|all 2-ply expectimax on greedy allOut moves during --tb rollouts "
      "(0=off [default], K=top-K, all=all legal moves)\n"
      "  --min-visits=N            Minimum visit filter (default 2)\n"
      "  --target-boards=N         Early-stop once qualified boards >= N (default 0=off)\n"
      "  --min-boards=N            Exit nonzero (after saving --out) if output < N (default 0)\n"
      "  --max-boards=N            Output board cap (default 1000000, 0=unlimited)\n"
      "  --sibling-min-visits=N    Expand core siblings on >=N-visit boards (--tb only; default 4, "
      "0=off)\n"
      "  --priority-mode=visits|nn-error  Eviction priority (default visits; nn-error requires "
      "--tb & --nn)\n"
      "  --protected-core=N        Top-N visited boards immune to nn-error eviction (100000)\n"
      "  --nn-error-weight=F       Weight on |E[V_tb] - E[V_nn]| (default 2.0)\n"
      "  --err-cap=F               Cap on |E[V_tb] - E[V_nn]| (default 3.0)\n"
      "  --frontier-boost=F        Priority multiplier for out-of-TB frontier (default 2.0)\n"
      "  --aggro=safe|aggro|hyper  eval.cpp aggression when --seed-eval-nnb (default aggro)\n"
      "  --seed=U64                Base RNG seed (default 10000000)\n"
      "  --threads=N               Worker threads (default auto)\n",
      prog);
}

// Expands 1-ply greedy TB+NN replies (plus best out-of-TB NN frontier reply) on high-visit core
// boards so interior recovery gaps enter the tablebase cleanly.
std::vector<das::BoardKey>
expandCoreSiblingsNnb20(const std::vector<std::pair<das::BoardKey, uint32_t>> &rawEntries,
                        const das::StateGenConfig20 &cfg, const das::nnb::IndexedNnbTablebase *tb,
                        const das::nnb::NnbDasNet *nn) {
  if (cfg.siblingMinVisits == 0U) {
    return {};
  }
  assert(rawEntries.size() <= std::numeric_limits<uint32_t>::max());
  std::vector<uint32_t> hotIdxs;
  for (size_t i = 0; i < rawEntries.size(); ++i) {
    if (rawEntries[i].second >= cfg.siblingMinVisits) {
      hotIdxs.push_back(static_cast<uint32_t>(i));
    }
  }
  if (hotIdxs.empty()) {
    return {};
  }

  const int gravity = das::getGravity20(cfg.level);
  const double gamma = (tb != nullptr && tb->isLoaded()) ? tb->gamma() : cfg.gamma;
  const das::DiscountMode discMode =
      (tb != nullptr && tb->isLoaded()) ? tb->discountMode() : das::DiscountMode::PerPiece;
  const int threads = std::max(1, std::min(cfg.numThreads, static_cast<int>(hotIdxs.size())));
  const bool hasTb = (tb != nullptr && tb->isLoaded());
  const bool hasNn = (nn != nullptr && nn->isLoaded());
  constexpr size_t DEDUP_WATERMARK = 1000000;
  constexpr size_t MAX_DEDUP_STEP = 2000000;

  std::vector<std::vector<das::BoardKey>> threadSibs(static_cast<size_t>(threads));
  das::detail::PersistentWorkerPool pool(threads);

  pool.run([&](int tid) {
    const size_t begin = (hotIdxs.size() * static_cast<size_t>(tid)) / static_cast<size_t>(threads);
    const size_t end =
        (hotIdxs.size() * static_cast<size_t>(tid + 1)) / static_cast<size_t>(threads);
    // Stack-local accumulation eliminates cache-line false sharing across worker threads.
    std::vector<das::BoardKey> local;
    size_t nextDedup = DEDUP_WATERMARK;
    das::PlacementList pl;
    std::vector<das::nnb::ScoredNnbMove20> scored;

    for (size_t i = begin; i < end; ++i) {
      const das::Board20 board = das::Board20::fromKey(rawEntries[hotIdxs[i]].first);
      const das::TuckSetupInfo tucks = das::computeTuckSetupInfo(board);
      const das::nnb::HybridNnbOptions20 opts{/*projectScalarNn=*/false,
                                              /*gateNonKeyToZero=*/true, &tucks};
      for (int c = 0; c < das::NUM_PIECES; ++c) {
        const auto ch = das::nnb::chooseHybridNnbMove20(
            board, c, gravity, gamma, discMode, hasTb ? tb : nullptr, hasNn ? nn : nullptr,
            cfg.outMargin, pl, opts, hasNn ? &scored : nullptr);
        if (!ch.hasMove) {
          continue;
        }
        if (ch.fitsKey) {
          local.push_back(ch.afterKey);
        }
        if (hasNn && !scored.empty()) {
          double bestOutQ = -std::numeric_limits<double>::infinity();
          das::BoardKey bestOutKey = das::EMPTY_KEY;
          for (const auto &mv : scored) {
            if (!mv.inTb && mv.fitsKey && mv.qAllOut > bestOutQ) {
              bestOutQ = mv.qAllOut;
              bestOutKey = mv.afterKey;
            }
          }
          if (bestOutKey != das::EMPTY_KEY) {
            local.push_back(bestOutKey);
          }
        }
      }
      if (local.size() >= nextDedup) {
        std::sort(local.begin(), local.end());
        local.erase(std::unique(local.begin(), local.end()), local.end());
        nextDedup =
            local.size() + std::min(std::max(DEDUP_WATERMARK, local.size()), MAX_DEDUP_STEP);
      }
    }
    std::sort(local.begin(), local.end());
    local.erase(std::unique(local.begin(), local.end()), local.end());
    threadSibs[static_cast<size_t>(tid)] = std::move(local);
  });

  std::vector<uint32_t>().swap(hotIdxs);
  return das::detail::mergeSortedKeyVectors(threadSibs);
}

// Deterministic 3-way merge (rawEntries + priorBoards + coreSiblings) with exact 5-tier eviction
// matching state_gen_20row.hpp (TIER_EMPTY < TIER_PRIOR < TIER_CORE < TIER_SCORED < TIER_SIBLING
// < TIER_PRIOR_FILLER). Clears fastTb as soon as nn-error scoring completes (if still loaded).
std::vector<das::BoardKey>
mergeFilterAndCapNnb20(std::vector<std::pair<das::BoardKey, uint32_t>> &rawEntries,
                       const std::vector<das::BoardKey> &priorBoards,
                       std::vector<das::BoardKey> &coreSiblings, const das::StateGenConfig20 &cfg,
                       das::nnb::IndexedNnbTablebase *fastTb, const das::nnb::NnbDasNet *nn,
                       size_t *siblingFillersKeptOut = nullptr) {
  if (siblingFillersKeptOut != nullptr) {
    *siblingFillersKeptOut = 0;
  }
  std::sort(rawEntries.begin(), rawEntries.end(),
            [](const auto &a, const auto &b) { return a.first < b.first; });

  auto forEachMergedCandidate = [&](auto &&fn) {
    size_t ir = 0, ip = 0, is = 0;
    while (ir < rawEntries.size() || ip < priorBoards.size() || is < coreSiblings.size()) {
      das::BoardKey cur = das::EMPTY_KEY;
      if (ir < rawEntries.size() && rawEntries[ir].first < cur) {
        cur = rawEntries[ir].first;
      }
      if (ip < priorBoards.size() && priorBoards[ip] < cur) {
        cur = priorBoards[ip];
      }
      if (is < coreSiblings.size() && coreSiblings[is] < cur) {
        cur = coreSiblings[is];
      }
      uint32_t visits = 0;
      bool inPrior = false, inSib = false;
      if (ir < rawEntries.size() && rawEntries[ir].first == cur) {
        visits = rawEntries[ir].second;
        ++ir;
      }
      if (ip < priorBoards.size() && priorBoards[ip] == cur) {
        inPrior = true;
        ++ip;
      }
      if (is < coreSiblings.size() && coreSiblings[is] == cur) {
        inSib = true;
        ++is;
      }
      const bool isEmptyBoard = (cur == das::EMPTY_BOARD_KEY);
      if (!isEmptyBoard && !inPrior && !inSib && visits < cfg.minVisits) {
        continue;
      }
      fn(cur, visits, inPrior, inSib, isEmptyBoard);
    }
  };

  size_t exactCount = 0;
  bool sawEmpty = false;
  forEachMergedCandidate([&](das::BoardKey /*cur*/, uint32_t /*visits*/, bool /*inPrior*/,
                             bool /*inSib*/, bool isEmptyBoard) {
    if (isEmptyBoard) {
      sawEmpty = true;
    }
    ++exactCount;
  });
  if (!sawEmpty) {
    ++exactCount;
  }

  if (cfg.maxBoards == 0 || exactCount <= cfg.maxBoards) {
    std::vector<das::BoardKey> out;
    out.reserve(exactCount);
    if (!sawEmpty) {
      out.push_back(das::EMPTY_BOARD_KEY);
    }
    forEachMergedCandidate(
        [&](das::BoardKey cur, uint32_t visits, bool inPrior, bool inSib, bool isEmptyBoard) {
          if (!isEmptyBoard
              && !(inPrior && cfg.mergeMode == das::MergeMode::Pin)
              && inSib
              && visits < cfg.minVisits
              && siblingFillersKeptOut != nullptr) {
            ++(*siblingFillersKeptOut);
          }
          out.push_back(cur);
        });
    std::vector<std::pair<das::BoardKey, uint32_t>>().swap(rawEntries);
    std::vector<das::BoardKey>().swap(coreSiblings);
    if (fastTb != nullptr) {
      fastTb->clear();
    }
    return out;
  }

  std::vector<das::detail::PrioritizedBoard20> items;
  items.reserve(exactCount);
  sawEmpty = false;
  size_t visitedScoredCount = 0;
  size_t nonScoredCount = 0;
  size_t nonSiblingCount = 0;
  size_t nonFillerCount = 0;
  forEachMergedCandidate(
      [&](das::BoardKey cur, uint32_t visits, bool inPrior, bool inSib, bool isEmptyBoard) {
        if (isEmptyBoard) {
          sawEmpty = true;
        }
        uint8_t tier = das::detail::PrioritizedBoard20::TIER_SCORED;
        if (isEmptyBoard) {
          tier = das::detail::PrioritizedBoard20::TIER_EMPTY;
        } else if (inPrior && cfg.mergeMode == das::MergeMode::Pin) {
          tier = das::detail::PrioritizedBoard20::TIER_PRIOR;
        } else if (inSib && visits < cfg.minVisits) {
          tier = das::detail::PrioritizedBoard20::TIER_SIBLING;
        } else if (inPrior && !inSib && visits == 0U && cfg.mergeMode == das::MergeMode::Compete) {
          tier = das::detail::PrioritizedBoard20::TIER_PRIOR_FILLER;
        }
        if (tier < das::detail::PrioritizedBoard20::TIER_SCORED) {
          ++nonScoredCount;
        }
        if (tier < das::detail::PrioritizedBoard20::TIER_SIBLING) {
          ++nonSiblingCount;
        }
        if (tier < das::detail::PrioritizedBoard20::TIER_PRIOR_FILLER) {
          ++nonFillerCount;
        }
        if (tier == das::detail::PrioritizedBoard20::TIER_SCORED && visits > 0U) {
          ++visitedScoredCount;
        }
        items.push_back({cur, static_cast<double>(visits), visits, tier});
      });
  if (!sawEmpty) {
    items.push_back({das::EMPTY_BOARD_KEY, 0.0, 0U, das::detail::PrioritizedBoard20::TIER_EMPTY});
    ++nonScoredCount;
    ++nonSiblingCount;
    ++nonFillerCount;
  }
  std::vector<std::pair<das::BoardKey, uint32_t>>().swap(rawEntries);
  std::vector<das::BoardKey>().swap(coreSiblings);

  if (cfg.priorityMode == das::BoardPriorityMode::NnError
      && cfg.protectedCore > 0
      && visitedScoredCount > 0U) {
    assert(items.size() <= std::numeric_limits<uint32_t>::max());
    std::vector<uint32_t> eligible;
    eligible.reserve(visitedScoredCount);
    for (size_t i = 0; i < items.size(); ++i) {
      if (items[i].tier == das::detail::PrioritizedBoard20::TIER_SCORED && items[i].visits > 0U) {
        eligible.push_back(static_cast<uint32_t>(i));
      }
    }
    const size_t kCore = std::min(cfg.protectedCore, eligible.size());
    if (kCore > 0) {
      auto byVisits = [&](uint32_t a, uint32_t b) noexcept {
        if (items[a].visits != items[b].visits) {
          return items[a].visits > items[b].visits;
        }
        return items[a].key < items[b].key;
      };
      if (kCore < eligible.size()) {
        std::nth_element(eligible.begin(), eligible.begin() + static_cast<std::ptrdiff_t>(kCore),
                         eligible.end(), byVisits);
      }
      for (size_t i = 0; i < kCore; ++i) {
        items[eligible[i]].tier = das::detail::PrioritizedBoard20::TIER_CORE;
      }
      nonScoredCount += kCore;
    }
  }

  const bool tbActive = (fastTb != nullptr && fastTb->isLoaded());
  const bool scoreScored = (nonScoredCount < cfg.maxBoards && nonSiblingCount > cfg.maxBoards);
  const bool scoreSibling = (nonSiblingCount < cfg.maxBoards && nonFillerCount > cfg.maxBoards);
  const bool scoreFiller = (nonFillerCount < cfg.maxBoards);
  const bool useNnErr = (cfg.priorityMode == das::BoardPriorityMode::NnError
                         && tbActive
                         && nn != nullptr
                         && nn->isLoaded());

  if (useNnErr && (scoreScored || scoreSibling || scoreFiller)) {
    const uint8_t targetTier =
        scoreScored ? das::detail::PrioritizedBoard20::TIER_SCORED
                    : (scoreSibling ? das::detail::PrioritizedBoard20::TIER_SIBLING
                                    : das::detail::PrioritizedBoard20::TIER_PRIOR_FILLER);
    const das::RngMode scoreRng = fastTb->rngMode();
    constexpr size_t DYNAMIC_CHUNK = 1024;
    constexpr size_t PREFETCH_AHEAD = 8;
    std::atomic<size_t> nextItem{0};
    das::detail::PersistentWorkerPool pool(std::max(1, cfg.numThreads));
    pool.run([&](int /*tid*/) {
      uint16_t rows[das::BOARD_ROWS];
      while (true) {
        const size_t b0 = nextItem.fetch_add(DYNAMIC_CHUNK, std::memory_order_relaxed);
        if (b0 >= items.size()) {
          break;
        }
        const size_t b1 = std::min(items.size(), b0 + DYNAMIC_CHUNK);
        for (size_t i = b0; i < b1; ++i) {
          if (i + PREFETCH_AHEAD < b1 && items[i + PREFETCH_AHEAD].tier == targetTier) {
            fastTb->prefetchKey(items[i + PREFETCH_AHEAD].key);
          }
          if (items[i].tier != targetTier) {
            continue;
          }
          const double baseVisits = std::max(1.0, static_cast<double>(items[i].visits));
          const uint32_t id = fastTb->findBoardId(items[i].key);
          if (id != das::INVALID_BOARD_ID) {
            das::decodeBoardKey(items[i].key, rows);
            const double vTb = fastTb->expectedValueById(id);
            const double vNn = nn->evalExpected(rows, scoreRng);
            const double err = std::min(cfg.priorityErrCap, std::abs(vTb - vNn));
            items[i].score = baseVisits * (1.0 + cfg.nnErrorWeight * err);
          } else {
            items[i].score = baseVisits * cfg.frontierBoost;
          }
        }
      }
    });
  }

  // Release indexed TB before nth_element + output sort to reduce peak RAM at large scale.
  if (fastTb != nullptr) {
    fastTb->clear();
  }

  auto cmpKeep = [](const das::detail::PrioritizedBoard20 &a,
                    const das::detail::PrioritizedBoard20 &b) noexcept {
    if (a.tier != b.tier) {
      return a.tier < b.tier;
    }
    if (a.score != b.score) {
      return a.score > b.score;
    }
    if (a.visits != b.visits) {
      return a.visits > b.visits;
    }
    return a.key < b.key;
  };
  std::nth_element(items.begin(), items.begin() + static_cast<std::ptrdiff_t>(cfg.maxBoards),
                   items.end(), cmpKeep);

  std::vector<das::BoardKey> out;
  out.reserve(cfg.maxBoards);
  for (size_t i = 0; i < cfg.maxBoards; ++i) {
    const auto &it = items[i];
    if (it.tier == das::detail::PrioritizedBoard20::TIER_SIBLING
        && siblingFillersKeptOut != nullptr) {
      ++(*siblingFillersKeptOut);
    }
    out.push_back(it.key);
  }
  std::vector<das::detail::PrioritizedBoard20>().swap(items);
  std::sort(out.begin(), out.end());
  return out;
}

std::vector<das::BoardKey> runSeedEvalNnb(const das::StateGenConfig20 &cfg, AggressionLevel aggro,
                                          const std::vector<das::BoardKey> &priorBoards,
                                          das::StateGenStats20 &statsOut) {
  const auto t0 = std::chrono::steady_clock::now();
  statsOut = {};

  const das::BackendContexts bc = das::BackendContexts::make10Hz();
  const int threads = std::max(1, cfg.numThreads);
  const int startLines = (cfg.level == 19) ? 130 : 0;

  das::ShardedVisitCounter20 counter;
  das::detail::LiveStateGenProgress20 progress(priorBoards, cfg, t0);
  std::atomic<int> nextGame{0};
  std::atomic<uint64_t> totalMoves{0};
  std::atomic<uint64_t> inKeyMoves{0};

  das::detail::PersistentWorkerPool pool(threads);
  pool.run([&](int tid) {
    das::detail::VisitBatchRecorder20 recorder(counter, progress, tid);
    std::vector<LockPlacement> movesBuf;
    std::vector<std::pair<float, LockPlacement>> scoredMoves;
    uint64_t localMoves = 0;
    uint64_t localInKey = 0;

    while (!progress.targetReached()) {
      const int g = nextGame.fetch_add(1, std::memory_order_relaxed);
      if (g >= cfg.numGames) {
        break;
      }
      das::Rng rng(cfg.baseSeed + static_cast<uint64_t>(g) * 1009ULL);
      GameState st =
          das::board20ToGameState(das::Board20::empty(), cfg.level, startLines, bc, aggro);
      int curPiece = rng.sampleOpeningPiece(cfg.rngMode);
      int linesClearedTotal = 0;

      for (int step = 0; step < cfg.maxPiecesPerGame; ++step) {
        if (cfg.maxLinesPerGame > 0 && linesClearedTotal >= cfg.maxLinesPerGame) {
          break;
        }
        const bool explore = (cfg.epsilon > 0.0 && rng.nextUniform01() < cfg.epsilon);
        const auto res =
            das::nnb::chooseEval1PlyMove10Hz(st, curPiece, bc, aggro, /*stationaryLevel=*/true,
                                             movesBuf, explore ? &scoredMoves : nullptr);
        if (!res.hasMove) {
          break;
        }
        if (explore && scoredMoves.size() > 1) {
          std::stable_sort(scoredMoves.begin(), scoredMoves.end(),
                           [](const auto &a, const auto &b) { return a.first > b.first; });
          const int kLim =
              std::min<int>(std::max(2, cfg.exploreTopK), static_cast<int>(scoredMoves.size()));
          const int pick = 1 + static_cast<int>(rng.nextU64() % static_cast<uint64_t>(kLim - 1));
          const EvalContext ctx = getEvalContext(st, bc.lookup, false, aggro);
          GameState after =
              advanceGameState(st, scoredMoves[static_cast<size_t>(pick)].second, &ctx);
          after.level = st.level;
          linesClearedTotal += (after.lines - st.lines);
          st = das::board20ToGameState(das::gameStateToBoard20(after), st.level, st.lines, bc,
                                       aggro);
        } else {
          linesClearedTotal += res.linesCleared;
          st = res.afterState;
        }

        ++localMoves;
        const das::Board20 b20 = das::gameStateToBoard20(st);
        das::BoardKey k{};
        const bool hasKey = das::encodeBoardKey(b20.rows(), k, b20.topNonEmptyRow);
        if (hasKey) {
          ++localInKey;
        }
        recorder.recordStep(hasKey, k);
        curPiece = rng.sampleNextPiece(cfg.rngMode, curPiece);
      }
      recorder.finishGame();
    }
    recorder.flush();
    totalMoves.fetch_add(localMoves, std::memory_order_relaxed);
    inKeyMoves.fetch_add(localInKey, std::memory_order_relaxed);
  });

  statsOut.gamesPlayed = progress.gamesCompleted();
  statsOut.targetBoardsReached = progress.targetReached();
  statsOut.totalMoves = totalMoves.load();
  statsOut.inKeyMoves = inKeyMoves.load();

  auto rawEntries = counter.drainAndRelease();
  statsOut.rawUniqueBoards = rawEntries.size();

  // No TB/NN sibling expansion on Round 0 eval seed; filter & cap directly.
  std::vector<das::BoardKey> noSibs;
  auto out = mergeFilterAndCapNnb20(rawEntries, priorBoards, noSibs, cfg, nullptr, nullptr,
                                    &statsOut.siblingFillersKept);
  statsOut.outputBoards = out.size();
  statsOut.elapsedSeconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  return out;
}

std::vector<das::BoardKey> runTbNnNnbGen(const das::StateGenConfig20 &cfg,
                                         das::nnb::IndexedNnbTablebase &tb,
                                         const das::nnb::NnbDasNet *nn, int allOutPly2TopK,
                                         const std::vector<das::BoardKey> &priorBoards,
                                         das::StateGenStats20 &statsOut,
                                         uint64_t *ply2MovesOut = nullptr) {
  const auto t0 = std::chrono::steady_clock::now();
  statsOut = {};
  if (ply2MovesOut != nullptr) {
    *ply2MovesOut = 0;
  }

  const int gravity = das::getGravity20(cfg.level);
  const double gamma = tb.gamma();
  const das::DiscountMode discMode = tb.discountMode();
  const bool hasNn = (nn != nullptr && nn->isLoaded());
  // Scalar tablebases assume i.i.d. piece draws matching openingPieceProb(rngMode); Piece
  // tablebases follow Markov piece transitions.
  const bool scalarIid = tb.isScalar();
  const int threads = std::max(1, cfg.numThreads);

  das::ShardedVisitCounter20 counter;
  das::detail::LiveStateGenProgress20 progress(priorBoards, cfg, t0);
  std::atomic<int> nextGame{0};
  std::atomic<uint64_t> totalMoves{0};
  std::atomic<uint64_t> inKeyMoves{0};
  std::atomic<uint64_t> totalPly2Moves{0};

  das::detail::PersistentWorkerPool pool(threads);
  pool.run([&](int tid) {
    das::detail::VisitBatchRecorder20 recorder(counter, progress, tid);
    das::PlacementList pl;
    std::vector<das::nnb::ScoredNnbMove20> scored;
    uint16_t outIdxs[das::MAX_PLACEMENTS];
    uint16_t afterRows[das::BOARD_ROWS];
    das::nnb::HybridNnbOptions20 optsGreedy{};
    optsGreedy.gateNonKeyToZero = true;
    optsGreedy.allOutPly2TopK = allOutPly2TopK;
    das::nnb::HybridNnbOptions20 optsExplore{};
    optsExplore.gateNonKeyToZero = true;
    uint64_t localMoves = 0;
    uint64_t localInKey = 0;
    uint64_t localPly2 = 0;

    while (!progress.targetReached()) {
      const int g = nextGame.fetch_add(1, std::memory_order_relaxed);
      if (g >= cfg.numGames) {
        break;
      }
      das::Rng rng(cfg.baseSeed + static_cast<uint64_t>(g) * 1009ULL);
      das::Board20 board = das::Board20::empty();
      int curPiece = rng.sampleOpeningPiece(cfg.rngMode);
      int linesClearedTotal = 0;

      for (int step = 0; step < cfg.maxPiecesPerGame; ++step) {
        if (cfg.maxLinesPerGame > 0 && linesClearedTotal >= cfg.maxLinesPerGame) {
          break;
        }
        const bool explore = (cfg.epsilon > 0.0 && rng.nextUniform01() < cfg.epsilon);
        const auto ch = das::nnb::chooseHybridNnbMove20(
            board, curPiece, gravity, gamma, discMode, &tb, hasNn ? nn : nullptr, cfg.outMargin, pl,
            explore ? optsExplore : optsGreedy, explore ? &scored : nullptr);
        if (!ch.hasMove) {
          break;
        }
        if (ch.usedPly2) {
          ++localPly2;
        }

        bool hasKey = false;
        das::BoardKey k{};
        if (explore && scored.size() > 1) {
          // 50/50 split: half runner-up exploration, half out-of-TB NN frontier probe.
          const bool frontierProbe = hasNn && ((rng.nextU64() & 1ULL) != 0ULL);
          bool picked = false;
          if (frontierProbe) {
            size_t outCount = 0;
            for (size_t idx = 0; idx < scored.size(); ++idx) {
              if (!scored[idx].inTb && scored[idx].fitsKey) {
                outIdxs[outCount++] = static_cast<uint16_t>(idx);
              }
            }
            if (outCount > 0) {
              std::stable_sort(outIdxs, outIdxs + outCount, [&](uint16_t a, uint16_t b) {
                return scored[a].qAllOut > scored[b].qAllOut;
              });
              const size_t kLim =
                  std::min<size_t>(static_cast<size_t>(std::max(1, cfg.exploreTopK)), outCount);
              const size_t pickIdx = outIdxs[static_cast<size_t>(rng.nextU64() % kLim)];
              const auto &mv = scored[pickIdx];
              const uint8_t lc = das::applyPlacement20(board, curPiece, mv.move.rot, mv.move.x,
                                                       mv.move.y, afterRows);
              linesClearedTotal += static_cast<int>(lc);
              board = das::Board20::fromRows(afterRows);
              hasKey = mv.fitsKey;
              k = mv.afterKey;
              picked = true;
            }
          }
          if (!picked) {
            const auto &mv = das::nnb::pickRunnerUpNnbMove20(scored, ch.allOut, rng,
                                                             std::max(2, cfg.exploreTopK));
            const uint8_t lc = das::applyPlacement20(board, curPiece, mv.move.rot, mv.move.x,
                                                     mv.move.y, afterRows);
            linesClearedTotal += static_cast<int>(lc);
            board = das::Board20::fromRows(afterRows);
            hasKey = mv.fitsKey;
            k = mv.afterKey;
          }
        } else {
          linesClearedTotal += static_cast<int>(ch.linesCleared);
          board = ch.afterBoard;
          hasKey = ch.fitsKey;
          k = ch.afterKey;
        }

        ++localMoves;
        if (hasKey) {
          ++localInKey;
        }
        recorder.recordStep(hasKey, k);
        curPiece = scalarIid ? rng.sampleOpeningPiece(cfg.rngMode)
                             : rng.sampleNextPiece(cfg.rngMode, curPiece);
      }
      recorder.finishGame();
    }
    recorder.flush();
    totalMoves.fetch_add(localMoves, std::memory_order_relaxed);
    inKeyMoves.fetch_add(localInKey, std::memory_order_relaxed);
    totalPly2Moves.fetch_add(localPly2, std::memory_order_relaxed);
  });

  statsOut.gamesPlayed = progress.gamesCompleted();
  statsOut.targetBoardsReached = progress.targetReached();
  statsOut.totalMoves = totalMoves.load();
  statsOut.inKeyMoves = inKeyMoves.load();
  if (ply2MovesOut != nullptr) {
    *ply2MovesOut = totalPly2Moves.load();
  }

  auto rawEntries = counter.drainAndRelease();
  statsOut.rawUniqueBoards = rawEntries.size();

  auto coreSibs = expandCoreSiblingsNnb20(rawEntries, cfg, &tb, hasNn ? nn : nullptr);
  statsOut.siblingBoardsAdded = coreSibs.size();

  // Free indexed TB before merge/sort whenever nn-error scoring will not need it.
  if (cfg.priorityMode != das::BoardPriorityMode::NnError || !hasNn) {
    tb.clear();
  }

  auto out =
      mergeFilterAndCapNnb20(rawEntries, priorBoards, coreSibs, cfg, tb.isLoaded() ? &tb : nullptr,
                             hasNn ? nn : nullptr, &statsOut.siblingFillersKept);
  statsOut.outputBoards = out.size();
  statsOut.elapsedSeconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  return out;
}

} // namespace

int main(int argc, char **argv) {
  using namespace das::nnb::cli;

  bool seedEvalNnb = false;
  std::string tbPath;
  std::string nnPath;
  std::string mergePath;
  std::string outPath;
  size_t minBoards = 0;
  bool hasRng = false;
  bool hasLevel = false;
  bool hasMaxLines = false;
  bool hasMergeMode = false;
  bool hasAggro = false;
  bool hasOutMargin = false;
  int allOutPly2TopK = 0;
  bool hasAllOutPly2 = false;
  bool hasSiblingMinVisits = false;
  bool hasPriorityMode = false;
  bool hasProtectedCore = false;
  bool hasNnErrWeight = false;
  bool hasErrCap = false;
  bool hasFrontierBoost = false;
  AggressionLevel aggro = AGGRO;
  das::StateGenConfig20 cfg{};
  cfg.maxBoards = 1000000;
  cfg.protectedCore = 100000;
  cfg.numThreads = 0;
  std::unordered_set<std::string> seenFlags;

  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    if (arg == "-h" || arg == "--help") {
      printUsage(stdout, argv[0]);
      return 0;
    }
    if (arg == "--seed-eval-nnb") {
      if (!markUniqueFlag(seenFlags, "--seed-eval-nnb")) {
        return 1;
      }
      seedEvalNnb = true;
      continue;
    }
    std::string_view val;
    if (tryPrefix(arg, "--tb=", val)) {
      if (!markUniqueFlag(seenFlags, "--tb") || !parseNonEmptyPath(val, "--tb", tbPath)) {
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--nn=", val)) {
      if (!markUniqueFlag(seenFlags, "--nn") || !parseNonEmptyPath(val, "--nn", nnPath)) {
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--merge=", val)) {
      if (!markUniqueFlag(seenFlags, "--merge") || !parseNonEmptyPath(val, "--merge", mergePath)) {
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--merge-mode=", val)) {
      if (!markUniqueFlag(seenFlags, "--merge-mode")) {
        return 1;
      }
      if (!das::parseMergeMode(val, cfg.mergeMode)) {
        fprintf(stderr, "Error: invalid --merge-mode (expected pin or compete)\n");
        return 1;
      }
      hasMergeMode = true;
      continue;
    }
    if (tryPrefix(arg, "--out=", val)) {
      if (!markUniqueFlag(seenFlags, "--out") || !parseNonEmptyPath(val, "--out", outPath)) {
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--level=", val)) {
      if (!markUniqueFlag(seenFlags, "--level")) {
        return 1;
      }
      if (!parseStrictInt(val, cfg.level) || (cfg.level != 18 && cfg.level != 19)) {
        fprintf(stderr, "Error: invalid --level (expected 18 or 19)\n");
        return 1;
      }
      hasLevel = true;
      continue;
    }
    if (tryPrefix(arg, "--rng=", val)) {
      if (!markUniqueFlag(seenFlags, "--rng")) {
        return 1;
      }
      if (!das::parseRngMode(val, cfg.rngMode)) {
        fprintf(stderr, "Error: invalid --rng (expected nes or uniform)\n");
        return 1;
      }
      hasRng = true;
      continue;
    }
    if (tryPrefix(arg, "--games=", val)) {
      if (!markUniqueFlag(seenFlags, "--games")) {
        return 1;
      }
      if (!parseStrictInt(val, cfg.numGames) || cfg.numGames <= 0) {
        fprintf(stderr, "Error: invalid --games\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--max-lines=", val)) {
      if (!markUniqueFlag(seenFlags, "--max-lines")) {
        return 1;
      }
      if (!parseStrictInt(val, cfg.maxLinesPerGame) || cfg.maxLinesPerGame < 0) {
        fprintf(stderr, "Error: invalid --max-lines\n");
        return 1;
      }
      hasMaxLines = true;
      continue;
    }
    if (tryPrefix(arg, "--max-pieces=", val)) {
      if (!markUniqueFlag(seenFlags, "--max-pieces")) {
        return 1;
      }
      if (!parseStrictInt(val, cfg.maxPiecesPerGame) || cfg.maxPiecesPerGame <= 0) {
        fprintf(stderr, "Error: invalid --max-pieces\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--epsilon=", val)) {
      if (!markUniqueFlag(seenFlags, "--epsilon")) {
        return 1;
      }
      if (!parseStrictDouble(val, cfg.epsilon) || cfg.epsilon < 0.0 || cfg.epsilon > 1.0) {
        fprintf(stderr, "Error: invalid --epsilon\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--top-k=", val)) {
      if (!markUniqueFlag(seenFlags, "--top-k")) {
        return 1;
      }
      if (!parseStrictInt(val, cfg.exploreTopK) || cfg.exploreTopK < 1) {
        fprintf(stderr, "Error: invalid --top-k\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--out-margin=", val)) {
      if (!markUniqueFlag(seenFlags, "--out-margin")) {
        return 1;
      }
      if (!parseStrictDouble(val, cfg.outMargin) || cfg.outMargin < 0.0) {
        fprintf(stderr, "Error: invalid --out-margin\n");
        return 1;
      }
      hasOutMargin = true;
      continue;
    }
    if (tryPrefix(arg, "--allout-ply2-top-k=", val)) {
      if (!markUniqueFlag(seenFlags, "--allout-ply2-top-k")) {
        return 1;
      }
      if (!parseAllOutPly2TopK(val, das::nnb::ALL_OUT_PLY2_ALL_MOVES, allOutPly2TopK)) {
        fprintf(stderr,
                "Error: invalid --allout-ply2-top-k (expected non-negative integer or 'all')\n");
        return 1;
      }
      hasAllOutPly2 = true;
      continue;
    }
    if (tryPrefix(arg, "--min-visits=", val)) {
      if (!markUniqueFlag(seenFlags, "--min-visits")) {
        return 1;
      }
      if (!parseStrictInt(val, cfg.minVisits) || cfg.minVisits < 1U) {
        fprintf(stderr, "Error: invalid --min-visits\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--target-boards=", val)) {
      if (!markUniqueFlag(seenFlags, "--target-boards")) {
        return 1;
      }
      if (!parseStrictInt(val, cfg.targetBoards)) {
        fprintf(stderr, "Error: invalid --target-boards\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--min-boards=", val)) {
      if (!markUniqueFlag(seenFlags, "--min-boards")) {
        return 1;
      }
      if (!parseStrictInt(val, minBoards)) {
        fprintf(stderr, "Error: invalid --min-boards\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--max-boards=", val)) {
      if (!markUniqueFlag(seenFlags, "--max-boards")) {
        return 1;
      }
      if (!parseStrictInt(val, cfg.maxBoards)) {
        fprintf(stderr, "Error: invalid --max-boards\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--sibling-min-visits=", val)) {
      if (!markUniqueFlag(seenFlags, "--sibling-min-visits")) {
        return 1;
      }
      if (!parseStrictInt(val, cfg.siblingMinVisits)) {
        fprintf(stderr, "Error: invalid --sibling-min-visits\n");
        return 1;
      }
      hasSiblingMinVisits = true;
      continue;
    }
    if (tryPrefix(arg, "--priority-mode=", val)) {
      if (!markUniqueFlag(seenFlags, "--priority-mode")) {
        return 1;
      }
      if (!das::parseBoardPriorityMode(val, cfg.priorityMode)) {
        fprintf(stderr, "Error: invalid --priority-mode (expected visits or nn-error)\n");
        return 1;
      }
      hasPriorityMode = true;
      continue;
    }
    if (tryPrefix(arg, "--protected-core=", val)) {
      if (!markUniqueFlag(seenFlags, "--protected-core")) {
        return 1;
      }
      if (!parseStrictInt(val, cfg.protectedCore)) {
        fprintf(stderr, "Error: invalid --protected-core\n");
        return 1;
      }
      hasProtectedCore = true;
      continue;
    }
    if (tryPrefix(arg, "--nn-error-weight=", val)) {
      if (!markUniqueFlag(seenFlags, "--nn-error-weight")) {
        return 1;
      }
      if (!parseStrictDouble(val, cfg.nnErrorWeight) || cfg.nnErrorWeight < 0.0) {
        fprintf(stderr, "Error: invalid --nn-error-weight\n");
        return 1;
      }
      hasNnErrWeight = true;
      continue;
    }
    if (tryPrefix(arg, "--err-cap=", val)) {
      if (!markUniqueFlag(seenFlags, "--err-cap")) {
        return 1;
      }
      if (!parseStrictDouble(val, cfg.priorityErrCap) || cfg.priorityErrCap <= 0.0) {
        fprintf(stderr, "Error: invalid --err-cap\n");
        return 1;
      }
      hasErrCap = true;
      continue;
    }
    if (tryPrefix(arg, "--frontier-boost=", val)) {
      if (!markUniqueFlag(seenFlags, "--frontier-boost")) {
        return 1;
      }
      if (!parseStrictDouble(val, cfg.frontierBoost) || cfg.frontierBoost <= 0.0) {
        fprintf(stderr, "Error: invalid --frontier-boost\n");
        return 1;
      }
      hasFrontierBoost = true;
      continue;
    }
    if (tryPrefix(arg, "--aggro=", val)) {
      if (!markUniqueFlag(seenFlags, "--aggro")) {
        return 1;
      }
      if (!das::nnb::parseAggroLevel(val, aggro)) {
        fprintf(stderr, "Error: invalid --aggro (expected safe, aggro, or hyper)\n");
        return 1;
      }
      hasAggro = true;
      continue;
    }
    if (tryPrefix(arg, "--seed=", val)) {
      if (!markUniqueFlag(seenFlags, "--seed")) {
        return 1;
      }
      if (!parseStrictInt(val, cfg.baseSeed)) {
        fprintf(stderr, "Error: invalid --seed\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--threads=", val)) {
      if (!markUniqueFlag(seenFlags, "--threads")) {
        return 1;
      }
      if (!parseStrictInt(val, cfg.numThreads) || cfg.numThreads < 0) {
        fprintf(stderr, "Error: invalid --threads\n");
        return 1;
      }
      continue;
    }
    fprintf(stderr, "Error: unknown arg '%.*s'\n", static_cast<int>(arg.size()), arg.data());
    return 1;
  }

  if (outPath.empty()) {
    fprintf(stderr, "Error: --out is required\n");
    return 1;
  }
  if (seedEvalNnb == !tbPath.empty()) {
    fprintf(stderr, "Error: specify exactly one of --seed-eval-nnb or --tb=PATH\n");
    return 1;
  }
  if (hasMergeMode && mergePath.empty()) {
    fprintf(stderr, "Error: --merge-mode requires --merge\n");
    return 1;
  }
  if (cfg.maxBoards > 0 && minBoards > cfg.maxBoards) {
    fprintf(stderr, "Error: --min-boards (%zu) exceeds --max-boards (%zu)\n", minBoards,
            cfg.maxBoards);
    return 1;
  }
  if (seedEvalNnb) {
    if (!nnPath.empty()) {
      fprintf(stderr, "Error: --nn cannot be combined with --seed-eval-nnb\n");
      return 1;
    }
    if (!hasRng) {
      fprintf(stderr, "Error: --rng=nes|uniform is required with --seed-eval-nnb\n");
      return 1;
    }
    if (hasOutMargin
        || hasAllOutPly2
        || hasSiblingMinVisits
        || hasPriorityMode
        || hasProtectedCore
        || hasNnErrWeight
        || hasErrCap
        || hasFrontierBoost) {
      fprintf(stderr,
              "Error: --out-margin/--allout-ply2-top-k/--sibling-min-visits/--priority-mode/"
              "--protected-core/--nn-error-weight/--err-cap/--frontier-boost cannot be used with "
              "--seed-eval-nnb\n");
      return 1;
    }
  } else {
    if (hasAggro) {
      fprintf(stderr, "Error: --aggro can only be used with --seed-eval-nnb\n");
      return 1;
    }
    if (cfg.priorityMode == das::BoardPriorityMode::NnError && nnPath.empty()) {
      fprintf(stderr, "Error: --priority-mode=nn-error requires --nn\n");
      return 1;
    }
    if (cfg.priorityMode != das::BoardPriorityMode::NnError
        && (hasProtectedCore || hasNnErrWeight || hasErrCap || hasFrontierBoost)) {
      fprintf(stderr,
              "Error: --protected-core/--nn-error-weight/--err-cap/--frontier-boost require "
              "--priority-mode=nn-error\n");
      return 1;
    }
  }
  if (das::detail::isSameFilePath(outPath, tbPath)
      || das::detail::isSameFilePath(outPath, nnPath)
      || das::detail::isSameFilePath(outPath, mergePath)) {
    fprintf(stderr, "Error: --out must not alias --tb, --nn, or --merge\n");
    return 1;
  }
  if (cfg.numThreads == 0) {
    cfg.numThreads = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
  }
  if (!hasMaxLines) {
    cfg.maxLinesPerGame = (cfg.level == 18) ? 130 : 100;
  }

  std::string err;
  std::vector<das::BoardKey> priorBoards;
  if (!mergePath.empty()) {
    if (!das::nnb::loadBoardKeysFromStatesOrNnbTb(mergePath, priorBoards, &err)) {
      fprintf(stderr, "Error loading --merge: %s\n", err.c_str());
      return 1;
    }
  }

  std::vector<das::BoardKey> outKeys;
  das::StateGenStats20 stats{};
  uint64_t ply2Moves = 0;
  if (seedEvalNnb) {
    outKeys = runSeedEvalNnb(cfg, aggro, priorBoards, stats);
  } else {
    das::nnb::IndexedNnbTablebase tb;
    if (!tb.load(tbPath, &err)) {
      fprintf(stderr, "Error loading --tb: %s\n", err.c_str());
      return 1;
    }
    if (!hasRng) {
      cfg.rngMode = tb.rngMode();
    }
    if (hasLevel && cfg.level != tb.level()) {
      fprintf(stderr, "Error: --level (%d) does not match --tb level (%d)\n", cfg.level,
              tb.level());
      return 1;
    }
    cfg.level = tb.level();
    if (!hasMaxLines) {
      cfg.maxLinesPerGame = (cfg.level == 18) ? 130 : 100;
    }
    das::nnb::NnbDasNet nn;
    if (!nnPath.empty()) {
      if (!nn.load(nnPath, &err)) {
        fprintf(stderr, "Error loading --nn: %s\n", err.c_str());
        return 1;
      }
      if (nn.mode() != tb.mode()) {
        fprintf(stderr, "Error: --nn mode (%s) != --tb mode (%s)\n",
                das::nnb::nnbModeName(nn.mode()), das::nnb::nnbModeName(tb.mode()));
        return 1;
      }
      if (nn.rngMode != tb.rngMode()) {
        fprintf(stderr, "Error: --nn rng (%s) != --tb rng (%s)\n", das::rngModeName(nn.rngMode),
                das::rngModeName(tb.rngMode()));
        return 1;
      }
    }
    outKeys = runTbNnNnbGen(cfg, tb, nn.isLoaded() ? &nn : nullptr, allOutPly2TopK, priorBoards,
                            stats, &ply2Moves);
  }

  // Always persist generated state set before checking --min-boards.
  if (!das::writeStatesFileV2(outPath, outKeys, &err)) {
    fprintf(stderr, "Error saving --out: %s\n", err.c_str());
    return 1;
  }

  size_t priorRetained = 0;
  if (!priorBoards.empty()) {
    size_t i = 0, j = 0;
    while (i < outKeys.size() && j < priorBoards.size()) {
      if (outKeys[i] == priorBoards[j]) {
        ++priorRetained;
        ++i;
        ++j;
      } else if (outKeys[i] < priorBoards[j]) {
        ++i;
      } else {
        ++j;
      }
    }
  }
  const auto dist = das::computeStateSetDistribution20(outKeys);
  const double inKeyPct = (stats.totalMoves > 0)
                              ? (100.0 * static_cast<double>(stats.inKeyMoves) / stats.totalMoves)
                              : 0.0;
  std::string ply2Tag;
  const std::string ply2Part =
      formatAllOutPly2Tag(allOutPly2TopK, das::nnb::ALL_OUT_PLY2_ALL_MOVES);
  if (!ply2Part.empty()) {
    char buf[96];
    const double ply2Pct =
        (stats.totalMoves > 0) ? (100.0 * static_cast<double>(ply2Moves) / stats.totalMoves) : 0.0;
    std::snprintf(buf, sizeof(buf), " %s(%.2f%%)", ply2Part.c_str(), ply2Pct);
    ply2Tag = buf;
  }
  printf("Generated NNB states -> %s in %.2fs:\n"
         "  games=%d (targetReached=%s) moves=%llu (inK16=%.2f%%) rawUnique=%zu siblings=%zu%s\n"
         "  output=%zu (priorRetained=%zu new=%zu sibFillers=%zu)\n"
         "  dist: avgMaxH=%.2f H>=10=%.1f%% H>=12=%.1f%% H>=14=%.1f%% withHoles=%.1f%%\n",
         outPath.c_str(), stats.elapsedSeconds, stats.gamesPlayed,
         stats.targetBoardsReached ? "yes" : "no",
         static_cast<unsigned long long>(stats.totalMoves), inKeyPct, stats.rawUniqueBoards,
         stats.siblingBoardsAdded, ply2Tag.c_str(), outKeys.size(), priorRetained,
         outKeys.size() - priorRetained, stats.siblingFillersKept, dist.avgMaxHeight,
         dist.pctHeightGe10, dist.pctHeightGe12, dist.pctHeightGe14, dist.pctWithHoles);

  if (minBoards > 0 && outKeys.size() < minBoards) {
    fprintf(stderr, "ERROR: output=%zu < --min-boards=%zu (saved output anyway)\n", outKeys.size(),
            minBoards);
    return 1;
  }
  return 0;
}
