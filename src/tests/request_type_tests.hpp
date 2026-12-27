// SECTION B: per request type tests.
//
// Header-only: included by stackrabbit_test.cpp. One TEST_CASE per request
// type, asserting the structure of each output format, plus a matrix test
// covering all types across representative boards.

#ifndef SR_REQUEST_TYPE_TESTS
#define SR_REQUEST_TYPE_TESTS

TEST_CASE("GET_MOVE returns a sane [rotation, xOffset, yOffset] triple") {
  auto input =
      InputBuilder().withBoard1(makeFlatBoard(4)).withLevel(19).withCurPiece(IDX_I).build();
  std::string output = runRequest(GET_MOVE, input);
  int rot = 0, xOffset = 0, yOffset = 0;
  parseMoveTriple(output, rot, xOffset, yOffset);
  CHECK(rot >= 0);
  CHECK(rot <= 3);
  CHECK(xOffset >= -8);
  CHECK(xOffset <= 8);
  CHECK(yOffset >= 0);
  CHECK(yOffset <= 19);
}

TEST_CASE("GET_MOVE is deterministic across repeated calls") {
  auto input = InputBuilder()
                   .withBoard1(makeFlatBoard(4))
                   .withLevel(18)
                   .withCurPiece(IDX_T)
                   .withNextPiece(IDX_S)
                   .build();
  std::string first = runRequest(GET_MOVE, input);
  std::string second = runRequest(GET_MOVE, input);
  CHECK(first == second);
}

TEST_CASE("GET_TOP_MOVES returns a full JSON move list with the right shape") {
  auto input = InputBuilder().build(); // empty board, I piece, O next, level 18
  std::string output = runRequest(GET_TOP_MOVES, input);

  CHECK(output[0] == '[');
  CHECK(output[output.size() - 1] == ']');
  // One entry per engine move, up to NUM_ENGINE_MOVES (8)
  int numMoves = countOccurrences(output, "{\"firstPlacement\"");
  CHECK(numMoves == 8);
  // Every entry carries both scores, an explanation, and 7 playout objects
  CHECK(countOccurrences(output, "\"playoutScore\"") == 8);
  CHECK(countOccurrences(output, "\"shallowEvalScore\"") == 8);
  CHECK(countOccurrences(output, "\"evalExplanation\"") == 8);
  CHECK(countOccurrences(output, "\"playout7\"") == 8);
}

TEST_CASE("GET_TOP_MOVES includes the player's move when a second board is given") {
  // Player placed the I piece vertically on top of the leftmost column.
  auto playerBoard = makeBoardWithStackedColumn(4, 4, 0);
  auto input = InputBuilder()
                   .withBoard1(makeFlatBoard(4))
                   .withBoard2(playerBoard)
                   .withTimeline("X.X.X.X.X.X.X.X.") // generous taps so the stack is reachable
                   .build();
  std::string output = runRequest(GET_TOP_MOVES, input);
  CHECK(output.find("\"isPlayerMove\":true") != std::string::npos);
}

TEST_CASE("GET_TOP_MOVES_HYBRID returns both noNextBox and nextBox lists") {
  auto input = InputBuilder().build();
  std::string output = runRequest(GET_TOP_MOVES_HYBRID, input);

  CHECK(output.find("\"noNextBox\":") == 1); // immediately after the opening brace
  CHECK(output.find("\"nextBox\":") != std::string::npos);
  // NUM_ENGINE_MOVES entries without next box + NUM_ENGINE_MOVES_ADJUSTMENTS with
  int noNextCount = countOccurrences(output, "{\"firstPlacement\"");
  CHECK(noNextCount == 8 + 3);
}

TEST_CASE("GET_LOCK_VALUE_LOOKUP returns a JSON map of lock positions to scores") {
  auto input = InputBuilder().withBoard1(makeFlatBoard(4)).withCurPiece(IDX_O).build();
  std::string output = runRequest(GET_LOCK_VALUE_LOOKUP, input);

  REQUIRE(output.size() >= 2);
  CHECK(output[0] == '{');
  CHECK(output[output.size() - 1] == '}');
  // Keys are lock positions encoded as "rot|x|y" (encodeLockPosition)
  CHECK(output.find('|') != std::string::npos);
}

TEST_CASE("GET_LOCK_VALUE_LOOKUP supports custom stageBreadths and optional timeBudgetMs") {
  auto customInput = InputBuilder()
                         .withBoard1(makeFlatBoard(4))
                         .withCurPiece(IDX_O)
                         .withExpectimaxDepth(2)
                         .withStageBreadths("8x3")
                         .build();
  std::string customOut = runRequest(GET_LOCK_VALUE_LOOKUP, customInput);
  REQUIRE(customOut.size() >= 2);
  CHECK(customOut[0] == '{');
  CHECK(customOut[customOut.size() - 1] == '}');
  CHECK(customOut.find('|') != std::string::npos);

  auto timedInput = InputBuilder()
                        .withBoard1(makeFlatBoard(4))
                        .withCurPiece(IDX_O)
                        .withExpectimaxDepth(2)
                        .withTimeBudgetMs(50)
                        .build();
  std::string timedOut = runRequest(GET_LOCK_VALUE_LOOKUP, timedInput);
  REQUIRE(timedOut.size() >= 2);
  CHECK(timedOut[0] == '{');
  CHECK(timedOut[timedOut.size() - 1] == '}');
  CHECK(timedOut.find('|') != std::string::npos);
}

TEST_CASE("GET_LOCK_VALUE_LOOKUP_DAS supports optional timeBudgetMs and custom stageBreadths") {
  auto input = InputBuilder()
                   .withBoard1(makeFlatBoard(4))
                   .withCurPiece(IDX_O)
                   .withExpectimaxDepth(2)
                   .withStageBreadths("8x3")
                   .withTimeBudgetMs(50)
                   .build();
  std::string output = runRequest(GET_LOCK_VALUE_LOOKUP_DAS, input);

  REQUIRE(output.size() >= 2);
  CHECK(output[0] == '[');
  CHECK(output[output.size() - 1] == ']');
  // Three sub-maps, separated by ",\n"
  CHECK(countOccurrences(output, ",\n") == 2);
  CHECK(output.find('|') != std::string::npos);
}

TEST_CASE("GET_LOCK_VALUE_LOOKUP_DAS returns an array of three maps") {
  // Per getLockValueLookupDas: [partialChargePenalties, minChargePenalties, deepValues]
  auto input = InputBuilder().withBoard1(makeFlatBoard(4)).withCurPiece(IDX_O).build();
  std::string output = runRequest(GET_LOCK_VALUE_LOOKUP_DAS, input);

  REQUIRE(output.size() >= 2);
  CHECK(output[0] == '[');
  CHECK(output[output.size() - 1] == ']');
  // Three sub-maps, separated by ",\n"
  CHECK(countOccurrences(output, ",\n") == 2);
  // Keys are lock positions encoded as "rot|x|y" (encodeLockPosition)
  CHECK(output.find('|') != std::string::npos);
}

TEST_CASE("GET_LOCK_VALUE_LOOKUP_DAS filters first-piece placements by dasCharge") {
  // When dasCharge >= 0, first-piece reachability starts from that charge; when -1,
  // it defaults to DAS_CHARGE_MAX. The three-map bucket shape always holds.
  for (int dasCharge : {0, 5, 10, 16}) {
    auto input = InputBuilder()
                     .withBoard1(makeFlatBoard(4))
                     .withCurPiece(IDX_O)
                     .withDasCharge(dasCharge)
                     .build();
    std::string output = runRequest(GET_LOCK_VALUE_LOOKUP_DAS, input);

    REQUIRE(output.size() >= 2);
    CHECK(output[0] == '[');
    CHECK(output[output.size() - 1] == ']');
    CHECK(countOccurrences(output, ",\n") == 2);
    CHECK(output.find('|') != std::string::npos);
  }

  // On a tall level-19 board with low incoming DAS (0), far-left placements reachable at full
  // charge (e.g. Z at 1|-1|11) are excluded from all three maps, whereas dasCharge == -1
  // falls back to DAS_CHARGE_MAX and includes them.
  const std::string tallBoard = "00000000000000000000000000000000000000000000000000"
                                "00000000000000000000000000000000000000000000000000"
                                "00000000001000000000100101100010111111111111111110"
                                "11111111101111111110111111111011111111101111111110";
  REQUIRE(tallBoard.size() == 200);
  auto makeTallInput = [&](int charge) {
    return InputBuilder()
        .withBoard1(tallBoard)
        .withLevel(19)
        .withLines(130)
        .withCurPiece(IDX_Z)
        .withNextPiece(IDX_J)
        .withTimeline("X.....")
        .withExpectimaxDepth(0)
        .withAggression("aggro")
        .withDasCharge(charge)
        .build();
  };
  std::string outZero = runRequest(GET_LOCK_VALUE_LOOKUP_DAS, makeTallInput(0));
  std::string outFull = runRequest(GET_LOCK_VALUE_LOOKUP_DAS, makeTallInput(16));
  std::string outDefault = runRequest(GET_LOCK_VALUE_LOOKUP_DAS, makeTallInput(-1));

  CHECK(outZero.find("\"1|-1|11\"") == std::string::npos);
  CHECK(outFull.find("\"1|-1|11\"") != std::string::npos);
  CHECK(outDefault.find("\"1|-1|11\"") != std::string::npos);
  CHECK(outZero.find("\"1|2|10\"") != std::string::npos);
}

/** Extracts the numeric value stored for `key` in a "{...}" penalty/value map. */
static float lookupMapValue(const std::string &mapJson, const std::string &key) {
  size_t keyPos = mapJson.find("\"" + key + "\":");
  REQUIRE(keyPos != std::string::npos);
  size_t valueStart = keyPos + key.size() + 3; // skip "key":
  size_t valueEnd = mapJson.find_first_of(",}", valueStart);
  REQUIRE(valueEnd != std::string::npos);
  return std::stof(mapJson.substr(valueStart, valueEnd - valueStart));
}

TEST_CASE("GET_LOCK_VALUE_LOOKUP_DAS penalties never reward losing DAS (regression)") {
  // Reproduces a positive-penalty report: for the first lock cell "3|-2|9" the
  // full-charge bucket reached the second cell (3,-1,12) as a TUCK while the
  // partial/min-charge buckets reached the identical cell as a plain DAS drop
  // that slid under the first piece's overhang mid-fall. advanceGameState only
  // applied its under-overhang surface clamp to tuck placements, so the plain
  // drop's surface was pushed below the overhang and the cavity it leaves was
  // never counted -- the identical board scored ~1.3 partial holes BETTER in the
  // low-charge buckets, producing positive penalties (+32.05 / +150.05). Fixed at
  // the source by clamping the surface in getNewSurfaceAndNumNewHoles for every
  // placement (a piece can never lower a column's surface), making the eval
  // path-independent for the same board. The penalty maps also clamp deltas at
  // zero (out-of-scope maneuvers must not be rewarded), which is why the
  // endpoint-level assertion below is <= 0 either way.
  auto input = InputBuilder()
                   .withBoard1("00000000000000000000000000000000000000000000000000"
                               "00000000000000000000000000000000000000000000000000"
                               "00000000000000001000100001110010000111001000011100"
                               "10111111001111111110111111111011111111101111111110")
                   .withLevel(19)
                   .withLines(22)
                   .withCurPiece(IDX_J)
                   .withNextPiece(IDX_L)
                   .withTimeline("X..")
                   .withExpectimaxDepth(0) // penalty maps are built from shallow lookups
                   .withAggression("aggro")
                   .withDasCharge(16)
                   .build();
  std::string output = runRequest(GET_LOCK_VALUE_LOOKUP_DAS, input);

  REQUIRE(output.size() >= 2);
  REQUIRE(output[0] == '[');
  REQUIRE(output[output.size() - 1] == ']');
  size_t sep1 = output.find(",\n");
  size_t sep2 = output.find(",\n", sep1 + 1);
  REQUIRE(sep1 != std::string::npos);
  REQUIRE(sep2 != std::string::npos);
  std::string partialPenalties = output.substr(1, sep1 - 1);
  std::string minPenalties = output.substr(sep1 + 2, sep2 - sep1 - 2);
  // The reported regression key must not carry a positive penalty in either map.
  CHECK(lookupMapValue(partialPenalties, "3|-2|9") <= 0.0f);
  CHECK(lookupMapValue(minPenalties, "3|-2|9") <= 0.0f);
}

TEST_CASE("GET_LOCK_VALUE_LOOKUP_DAS clamps out-of-scope maneuver deltas to zero") {
  // The min-charge (5) bucket can reach maneuvers the full-charge search cannot,
  // via the DAS-reset stair-step (the first shift happens at spawn but resets the
  // charge to 0, so the piece descends deep between column crossings). On this
  // board that finds a Z tuck under the first piece's overhang (second cell
  // (1,-1,12)) that fills ~3.2 partial holes -- an eval ~146 points better than
  // anything full charge can do for first lock cell "0|-1|9", i.e. a POSITIVE
  // penalty of +146.62. These are valid-but-out-of-scope maneuvers (double-tuck
  // chains the engine deliberately omits), so the maps clamp the delta at zero
  // instead of rewarding them -- and the request must complete rather than throw
  // (an earlier fail-fast guard threw here).
  auto input = InputBuilder()
                   .withBoard1("00000000000000000000000000000000000000000000000000"
                               "00000000000000000000000000000000000000000000000000"
                               "00000000000000000000100000000010000000001010010000"
                               "11111110001111111110111111111011111111101111111110")
                   .withLevel(19)
                   .withLines(6)
                   .withCurPiece(IDX_S)
                   .withNextPiece(IDX_Z)
                   .withTimeline("X..")
                   .withExpectimaxDepth(0) // penalty maps are eval-only regardless of depth
                   .withAggression("aggro")
                   .withDasCharge(16)
                   .build();
  std::string output = runRequest(GET_LOCK_VALUE_LOOKUP_DAS, input);

  REQUIRE(output.size() >= 2);
  REQUIRE(output[0] == '[');
  REQUIRE(output[output.size() - 1] == ']');
  size_t sep1 = output.find(",\n");
  size_t sep2 = output.find(",\n", sep1 + 1);
  REQUIRE(sep1 != std::string::npos);
  REQUIRE(sep2 != std::string::npos);
  std::string partialPenalties = output.substr(1, sep1 - 1);
  std::string minPenalties = output.substr(sep1 + 2, sep2 - sep1 - 2);
  // The stair-step tuck inflated the min-charge delta to +146.62; it must be clamped.
  CHECK(lookupMapValue(minPenalties, "0|-1|9") == 0.0f);
}

TEST_CASE("thirdPieceDasPenalty scales linearly below 15 and caps at charge 5") {
  CHECK(thirdPieceDasPenalty(-1) == doctest::Approx(0.0f));
  CHECK(thirdPieceDasPenalty(0) == doctest::Approx(-20.0f));
  CHECK(thirdPieceDasPenalty(4) == doctest::Approx(-20.0f));
  CHECK(thirdPieceDasPenalty(5) == doctest::Approx(-20.0f));
  CHECK(thirdPieceDasPenalty(6) == doctest::Approx(-18.0f));
  CHECK(thirdPieceDasPenalty(10) == doctest::Approx(-10.0f));
  CHECK(thirdPieceDasPenalty(14) == doctest::Approx(-2.0f));
  CHECK(thirdPieceDasPenalty(15) == doctest::Approx(0.0f));
  CHECK(thirdPieceDasPenalty(16) == doctest::Approx(0.0f));

  // Calibrated Teq scale (-0.007 Teq/charge, capped at -0.07 Teq).
  CHECK(thirdPieceDasPenalty(-1, /* useTeqUnits= */ true) == doctest::Approx(0.0f));
  CHECK(thirdPieceDasPenalty(0, /* useTeqUnits= */ true) == doctest::Approx(-0.07f));
  CHECK(thirdPieceDasPenalty(5, /* useTeqUnits= */ true) == doctest::Approx(-0.07f));
  CHECK(thirdPieceDasPenalty(10, /* useTeqUnits= */ true) == doctest::Approx(-0.035f));
  CHECK(thirdPieceDasPenalty(14, /* useTeqUnits= */ true) == doctest::Approx(-0.007f));
  CHECK(thirdPieceDasPenalty(15, /* useTeqUnits= */ true) == doctest::Approx(0.0f));
}

TEST_CASE(
    "getLockValueLookupDasMaps penalizes third-piece DAS loss without mutating shallow lockValue") {
  // On a tall level-19 stack, a flat-dropped O leaves an open board where an O next piece
  // wants to drop near spawn or shift once; starting piece 2 at partial/min charge lowers
  // piece 2's ending DAS charge (penalizing piece 3) even when the same cell is reachable,
  // while shallow maps.lockValue (playoutCount = 0) stays equal to raw evalScoreInclReward.
  GameState g = {};
  g.level = 19;
  g.lines = 0;
  std::string board = makeFlatBoard(14);
  encodeBoard(board.c_str(), g.board);
  getSurfaceArray(g.board, g.surfaceArray);
  updateSurfaceAndHoles(g.surfaceArray, g.board, 9, false);
  const PieceRangeContext contexts[4] = {
      getPieceRangeContext("X..", 1, /* gravityDoubled= */ true),
      getPieceRangeContext("X..", 1, /* gravityDoubled= */ false),
      getPieceRangeContext("X..", 2, /* gravityDoubled= */ false),
      getPieceRangeContext("X..", 3, /* gravityDoubled= */ false),
  };
  const EvalContext ctx = getEvalContext(g, contexts, /* useTestWeights= */ false, SAFE);
  const Piece *O = &PIECE_LIST[IDX_O];

  const DasLockValueMaps maps = getLockValueLookupDasMaps(
      g, O, O, /* pruningBreadth= */ 20, /* playoutCount= */ 0,
      /* playoutLength= */ 0, /* firstPieceDasCharge= */ DAS_CHARGE_MAX, "X..", &ctx, contexts);

  // Verify shallow maps.lockValue equals unpenalized full-charge searchDepth2 max eval.
  std::vector<Possibility> rawFull;
  searchDepth2(g, O, O, /* firstPieceDasCharge= */ DAS_CHARGE_MAX, /* secondPieceDasCharge= */ 15,
               "X..", &ctx, rawFull);
  std::unordered_map<std::string, float> expectedRaw;
  for (const Possibility &p : rawFull) {
    const std::string key = encodeLockPosition(p.firstPlacement);
    auto it = expectedRaw.find(key);
    if (it == expectedRaw.end() || p.evalScoreInclReward > it->second) {
      expectedRaw[key] = p.evalScoreInclReward;
    }
  }
  REQUIRE(maps.lockValue.size() == expectedRaw.size());
  for (const auto &entry : expectedRaw) {
    CHECK(maps.lockValue.at(entry.first) == doctest::Approx(entry.second));
  }

  // With the third-piece penalty applied to all three shallow maps, every penalty stays <= 0
  // and at least one placement reflects a non-zero partial/min penalty.
  bool sawPartialPenalty = false;
  bool sawMinPenalty = false;
  for (const auto &entry : maps.partialPenalty) {
    CHECK(entry.second <= 0.0f);
    if (entry.second < 0.0f) {
      sawPartialPenalty = true;
    }
  }
  for (const auto &entry : maps.minPenalty) {
    CHECK(entry.second <= 0.0f);
    if (entry.second < 0.0f) {
      sawMinPenalty = true;
    }
  }
  CHECK(sawPartialPenalty);
  CHECK(sawMinPenalty);
}

TEST_CASE("leafValue_1 embedded evaluator, expectimax, and API breakdowns") {
  SUBCASE("evalLeafValueSA matches golden SRLV0001 reference outputs across 6 feature regimes") {
    const PieceRangeContext prc = getPieceRangeContext("X.....", 2, /* gravityDoubled= */ false);
    auto makeRowsBoard = [](const std::vector<std::string> &bottomRows) {
      std::string s(200, '0');
      for (size_t i = 0; i < bottomRows.size(); ++i) {
        const size_t rowIdx = 19 - i;
        const std::string &rowStr = bottomRows[bottomRows.size() - 1 - i];
        REQUIRE(rowStr.size() == 10);
        for (size_t c = 0; c < 10; ++c) {
          s[rowIdx * 10 + c] = rowStr[c];
        }
      }
      GameState g = {};
      encodeBoard(s.c_str(), g.board);
      return g;
    };

    struct GoldenCase {
      std::vector<std::string> rows;
      int prevPiece;
      float expectedS;
      float expectedA;
    };
    const std::vector<GoldenCase> cases = {
        {{}, -1, 0.9993425f, 0.0601997f},
        {{"1111111110", "1111111110", "1111111110", "1111111110"}, 0, 0.9974217f, 0.3803612f},
        {{"1111111110", "1110111110", "1111110110", "1111111110", "1111101110", "1101111110"},
         4,
         0.9841010f,
         -1.9130306f},
        {{"0011100000", "0110100000", "1110111100", "1100111110", "1111111110"},
         1,
         0.9827814f,
         -1.0182240f},
        {{"1111111111", "1111111111", "1101111110", "1111011110", "1111110110", "1111111111"},
         6,
         0.9914063f,
         -1.4369897f},
        {std::vector<std::string>(12, "1111111110"), 2, 0.0004228f, -0.0914550f},
    };
    for (const GoldenCase &tc : cases) {
      const GameState g = makeRowsBoard(tc.rows);
      const LeafEvalSA sa = evalLeafValueSA(g.board, prc, tc.prevPiece);
      CHECK(sa.survival == doctest::Approx(tc.expectedS).epsilon(1e-4));
      CHECK(sa.advantage == doctest::Approx(tc.expectedA).epsilon(1e-4));
    }
  }

  SUBCASE("clearRewardTeq drops opportunity cost past line 230 under lineoutAt29") {
    const float rho = leafInterpRho(6);
    const float rewBefore = clearRewardTeq(1, 229, 29, 19, rho, /* lineoutAt29= */ true);
    const float rewCross = clearRewardTeq(4, 228, 29, 19, rho, /* lineoutAt29= */ true);
    const float rewNoFix = clearRewardTeq(4, 228, 29, 19, rho, /* lineoutAt29= */ false);
    CHECK(std::isfinite(rewBefore));
    CHECK(rewCross > rewNoFix);
    const float rewPost = clearRewardTeq(4, 230, 29, 19, rho, /* lineoutAt29= */ true);
    CHECK(rewPost == doctest::Approx(30.0f / 20.0f));
  }

  SUBCASE("7-thread and 1-thread NNB expectimax produce exact parity across depths 1..3") {
    GameState gs = {};
    gs.level = 19;
    gs.lines = 0;
    const std::string boardStr = makeWellBoard(4, 4, 9);
    encodeBoard(boardStr.c_str(), gs.board);
    getSurfaceArray(gs.board, gs.surfaceArray);
    updateSurfaceAndHoles(gs.surfaceArray, gs.board, 9, false);
    const PieceRangeContext contexts[4] = {
        getPieceRangeContext("X.....", 1, /* gravityDoubled= */ true),
        getPieceRangeContext("X.....", 1, /* gravityDoubled= */ false),
        getPieceRangeContext("X.....", 2, /* gravityDoubled= */ false),
        getPieceRangeContext("X.....", 3, /* gravityDoubled= */ false),
    };
    const EvalContext evalCtx = getEvalContext(gs, contexts, /* useTestWeights= */ false, AGGRO);
    std::vector<Possibility> poss;
    searchDepth1(gs, &PIECE_LIST[IDX_T], &evalCtx, poss, /* generateExplanation= */ false, contexts,
                 /* hasNextBox= */ false);
    REQUIRE(poss.size() >= 8);

    for (int depth = 1; depth <= 3; ++depth) {
      ExpectimaxConfig cfg1T{};
      cfg1T.depth = depth;
      cfg1T.b1 = 6;
      cfg1T.b2 = 3;
      cfg1T.b3 = 2;
      cfg1T.parallel7T = false;

      ExpectimaxConfig cfg7T = cfg1T;
      cfg7T.parallel7T = true;

      const std::vector<ExpectimaxEvalResult> r1 = evaluatePossibilitiesExpectimax(
          gs, poss, &PIECE_LIST[IDX_T], /* hasNextBox= */ false, &evalCtx, contexts, cfg1T);
      const std::vector<ExpectimaxEvalResult> r7 = evaluatePossibilitiesExpectimax(
          gs, poss, &PIECE_LIST[IDX_T], /* hasNextBox= */ false, &evalCtx, contexts, cfg7T);
      REQUIRE(r1.size() == r7.size());
      for (size_t i = 0; i < r1.size(); ++i) {
        CHECK(r1[i].totalScore == doctest::Approx(r7[i].totalScore).epsilon(1e-5));
        CHECK(r1[i].survivalChance == doctest::Approx(r7[i].survivalChance).epsilon(1e-5));
        CHECK(r1[i].advantageTeq == doctest::Approx(r7[i].advantageTeq).epsilon(1e-5));
        CHECK(r1[i].evaluatedStage == r7[i].evaluatedStage);
      }
    }
  }

  SUBCASE("expectimax honors forcedEvalIndices, stage monotonicity, cancellation, and L28->L29") {
    GameState gs = {};
    gs.level = 28;
    gs.lines = 226;
    const std::string boardStr = makeWellBoard(6, 6, 9);
    encodeBoard(boardStr.c_str(), gs.board);
    getSurfaceArray(gs.board, gs.surfaceArray);
    updateSurfaceAndHoles(gs.surfaceArray, gs.board, 9, false);
    const PieceRangeContext contexts[4] = {
        getPieceRangeContext("X.....", 1, /* gravityDoubled= */ true),
        getPieceRangeContext("X.....", 1, /* gravityDoubled= */ false),
        getPieceRangeContext("X.....", 2, /* gravityDoubled= */ false),
        getPieceRangeContext("X.....", 3, /* gravityDoubled= */ false),
    };
    const EvalContext evalCtx = getEvalContext(gs, contexts, /* useTestWeights= */ false, AGGRO);
    REQUIRE(evalCtx.lineoutAt29);
    std::vector<Possibility> poss;
    searchDepth1(gs, &PIECE_LIST[IDX_I], &evalCtx, poss, /* generateExplanation= */ false, contexts,
                 /* hasNextBox= */ false);
    REQUIRE(poss.size() >= 6);

    // Find worst Stage-0 placement and force it through Stage 2.
    int worstIdx = 0;
    for (size_t i = 1; i < poss.size(); ++i) {
      if (poss[i].evalScoreInclReward < poss[static_cast<size_t>(worstIdx)].evalScoreInclReward) {
        worstIdx = static_cast<int>(i);
      }
    }
    ExpectimaxConfig cfg{};
    cfg.depth = 2;
    cfg.b1 = 4;
    cfg.b2 = 2;
    const std::vector<int> forced = {worstIdx};
    const std::vector<ExpectimaxEvalResult> res = evaluatePossibilitiesExpectimax(
        gs, poss, &PIECE_LIST[IDX_I], /* hasNextBox= */ false, &evalCtx, contexts, cfg, &forced);
    CHECK(res[static_cast<size_t>(worstIdx)].evaluatedStage == 2);

    // Stage-0 unpromoted moves must not outrank naturally promoted Stage-2 finalists.
    float minNaturalStage2 = 1e30f;
    float maxStage0 = -1e30f;
    for (size_t i = 0; i < res.size(); ++i) {
      if (static_cast<int>(i) == worstIdx) {
        continue;
      }
      if (res[i].evaluatedStage == 2) {
        minNaturalStage2 = std::min(minNaturalStage2, res[i].totalScore);
      } else if (res[i].evaluatedStage == 0) {
        maxStage0 = std::max(maxStage0, res[i].totalScore);
      }
    }
    if (minNaturalStage2 < 1e20f && maxStage0 > -1e20f) {
      CHECK(maxStage0 < minNaturalStage2);
    }

    // Immediate cancellation exits cleanly at Stage 0.
    std::atomic<bool> cancelled{true};
    cfg.cancelFlag = &cancelled;
    const std::vector<ExpectimaxEvalResult> resCancelled = evaluatePossibilitiesExpectimax(
        gs, poss, &PIECE_LIST[IDX_I], /* hasNextBox= */ false, &evalCtx, contexts, cfg);
    REQUIRE(resCancelled.size() == poss.size());
    for (const ExpectimaxEvalResult &ev : resCancelled) {
      CHECK(ev.evaluatedStage == 0);
    }
  }

  SUBCASE("RATE_MOVE emits valid numeric survivalChance and advantageTeq for NNB and NB") {
    auto extractJsonNum = [](const std::string &json, const std::string &key) {
      const size_t pos = json.find(key);
      REQUIRE(pos != std::string::npos);
      return std::stod(json.substr(pos + key.size()));
    };

    std::string boardAfter = makeEmptyBoard();
    boardAfter[19 * 10 + 0] = '1';
    boardAfter[19 * 10 + 1] = '1';
    boardAfter[19 * 10 + 2] = '1';
    boardAfter[19 * 10 + 3] = '1';

    auto inputNnb = InputBuilder()
                        .withBoard2(boardAfter)
                        .withCurPiece(IDX_I)
                        .withNextPiece(-1)
                        .withExpectimaxDepth(1)
                        .withStageBreadths("8")
                        .build();
    const std::string outNnb = runRequest(RATE_MOVE, inputNnb);
    const double pNoAdj = extractJsonNum(outNnb, "\"playerMoveNoAdjustment\":");
    const double bNoAdj = extractJsonNum(outNnb, "\"bestMoveNoAdjustment\":");
    const double pSurv = extractJsonNum(outNnb, "\"playerSurvivalNoAdjustment\":");
    const double bSurv = extractJsonNum(outNnb, "\"bestSurvivalNoAdjustment\":");
    const double pAdv = extractJsonNum(outNnb, "\"playerAdvantageNoAdjustment\":");
    const double bAdv = extractJsonNum(outNnb, "\"bestAdvantageNoAdjustment\":");
    CHECK(bNoAdj >= pNoAdj - 1e-4);
    CHECK(pSurv >= 0.0);
    CHECK(pSurv <= 1.0);
    CHECK(bSurv >= 0.0);
    CHECK(bSurv <= 1.0);
    CHECK(std::isfinite(pAdv));
    CHECK(std::isfinite(bAdv));
    CHECK(outNnb.find("\"playerSurvivalAfterAdjustment\":") == std::string::npos);

    auto inputNb = InputBuilder()
                       .withBoard2(boardAfter)
                       .withCurPiece(IDX_I)
                       .withNextPiece(IDX_O)
                       .withExpectimaxDepth(1)
                       .withStageBreadths("8")
                       .build();
    const std::string outNb = runRequest(RATE_MOVE, inputNb);
    const double pAfter = extractJsonNum(outNb, "\"playerMoveAfterAdjustment\":");
    const double bAfter = extractJsonNum(outNb, "\"bestMoveAfterAdjustment\":");
    const double pSurvAfter = extractJsonNum(outNb, "\"playerSurvivalAfterAdjustment\":");
    const double bSurvAfter = extractJsonNum(outNb, "\"bestSurvivalAfterAdjustment\":");
    const double pAdvAfter = extractJsonNum(outNb, "\"playerAdvantageAfterAdjustment\":");
    const double bAdvAfter = extractJsonNum(outNb, "\"bestAdvantageAfterAdjustment\":");
    CHECK(bAfter >= pAfter - 1e-4);
    CHECK(pSurvAfter >= 0.0);
    CHECK(pSurvAfter <= 1.0);
    CHECK(bSurvAfter >= 0.0);
    CHECK(bSurvAfter <= 1.0);
    CHECK(std::isfinite(pAdvAfter));
    CHECK(std::isfinite(bAdvAfter));
  }

  SUBCASE("GET_TOP_MOVES, GET_TOP_MOVES_HYBRID, and LINEOUT isolation") {
    auto inputStd = InputBuilder().withExpectimaxDepth(1).withStageBreadths("8").build();
    const std::string outStd = runRequest(GET_TOP_MOVES, inputStd);
    CHECK(countOccurrences(outStd, "\"survivalChance\":") == 8);
    CHECK(countOccurrences(outStd, "\"advantageTeq\":") == 8);
    CHECK(countOccurrences(outStd, "\"playout1\":") == 8);
    CHECK(countOccurrences(outStd, "\"playout7\":") == 8);

    const std::string outHybrid = runRequest(GET_TOP_MOVES_HYBRID, inputStd);
    CHECK(countOccurrences(outHybrid, "\"survivalChance\":") == 11);
    CHECK(countOccurrences(outHybrid, "\"advantageTeq\":") == 11);

    // 2 Hz at level 29 triggers LINEOUT (max5TapHeight < 4) and stays on legacy fastEval.
    std::string boardAfter = makeEmptyBoard();
    boardAfter[19 * 10 + 3] = '1';
    boardAfter[19 * 10 + 4] = '1';
    boardAfter[19 * 10 + 5] = '1';
    boardAfter[19 * 10 + 6] = '1';
    auto inputLineout = InputBuilder()
                            .withBoard2(boardAfter)
                            .withLevel(29)
                            .withLines(230)
                            .withCurPiece(IDX_I)
                            .withNextPiece(IDX_O)
                            .withTimeline("X.............................")
                            .withExpectimaxDepth(1)
                            .withStageBreadths("8")
                            .build();
    const std::string outLineoutMoves = runRequest(GET_TOP_MOVES, inputLineout);
    CHECK(outLineoutMoves.find("\"survivalChance\":") == std::string::npos);
    CHECK(outLineoutMoves.find("\"advantageTeq\":") == std::string::npos);

    const std::string outLineoutRate = runRequest(RATE_MOVE, inputLineout);
    CHECK(outLineoutRate.find("\"playerSurvivalNoAdjustment\":") == std::string::npos);
    CHECK(outLineoutRate.find("\"playerAdvantageNoAdjustment\":") == std::string::npos);

    const std::string lineoutPrePipe =
        makePrecomputePipe(makeFlatBoard(4), 29, 230, IDX_T, "X.............................", 0,
                           "", "", /* dasCharge= */ -1, /* reactionTime= */ 8);
    const PreparedFixture lineoutPre = prepareFixtureFromPipe(lineoutPrePipe);
    CHECK_FALSE(lineoutPre.state.useTeqUnits);
  }
}

TEST_CASE("searchDepth2 validates firstPieceDasCharge and secondPieceDasCharge combinations") {
  // firstPieceDasCharge selects tap (-1) vs DAS (0..16) for piece 1;
  // secondPieceDasCharge inherits dasChargeAfter (-1) or prescribes piece 2's charge (0..16).
  // Prescribing secondPieceDasCharge in tap mode is invalid and returns 0.
  GameState g = {};
  g.level = 18;
  g.lines = 0;
  std::string board = makeFlatBoard(4);
  encodeBoard(board.c_str(), g.board);
  getSurfaceArray(g.board, g.surfaceArray);
  updateSurfaceAndHoles(g.surfaceArray, g.board, 9, false);
  const PieceRangeContext contexts[4] = {
      getPieceRangeContext("X..", 1, /* gravityDoubled= */ true),
      getPieceRangeContext("X..", 1, /* gravityDoubled= */ false),
      getPieceRangeContext("X..", 2, /* gravityDoubled= */ false),
      getPieceRangeContext("X..", 3, /* gravityDoubled= */ false),
  };
  const EvalContext ctx = getEvalContext(g, contexts, /* useTestWeights= */ false, SAFE);
  const Piece *J = &PIECE_LIST[IDX_J];
  const Piece *I = &PIECE_LIST[IDX_I];

  std::vector<Possibility> rejected;
  CHECK(searchDepth2(g, J, I, /* firstPieceDasCharge= */ -1, /* secondPieceDasCharge= */ 10, "X..",
                     &ctx, rejected)
        == 0);
  CHECK(rejected.size() == 0);

  std::vector<Possibility> prescribedBoth;
  CHECK(searchDepth2(g, J, I, /* firstPieceDasCharge= */ 16, /* secondPieceDasCharge= */ 10, "X..",
                     &ctx, prescribedBoth)
        > 0);
  std::vector<Possibility> lowFirstPrescribedSecond;
  CHECK(searchDepth2(g, J, I, /* firstPieceDasCharge= */ 0, /* secondPieceDasCharge= */ 10, "X..",
                     &ctx, lowFirstPrescribedSecond)
        > 0);
  // Lower incoming first-piece DAS charge can reach at most as many placements as full charge.
  CHECK(lowFirstPrescribedSecond.size() <= prescribedBoth.size());

  std::vector<Possibility> inheritMode;
  CHECK(searchDepth2(g, J, I, /* firstPieceDasCharge= */ 16, /* secondPieceDasCharge= */ -1, "X..",
                     &ctx, inheritMode)
        > 0);
  std::vector<Possibility> tapMode;
  CHECK(searchDepth2(g, J, I, /* firstPieceDasCharge= */ -1, /* secondPieceDasCharge= */ -1, "X..",
                     &ctx, tapMode)
        > 0);
}

TEST_CASE("All request types complete on empty, tall, and notched boards") {
  std::string boards[3] = {
      makeEmptyBoard(),
      makeFlatBoard(16),
      makeWellBoard(4, 4, 9),
  };
  RequestType types[4] = {GET_MOVE, GET_TOP_MOVES, GET_LOCK_VALUE_LOOKUP, RATE_MOVE};
  for (const auto &board : boards) {
    // Every type gets a player board: RATE_MOVE requires one (see findings in
    // TESTING.md -- without it the fallback path reads out of bounds).
    // The player board is a vertical I dropped onto col 0 of the *current*
    // board, so the move is always reachable by the current piece (I).
    auto input = InputBuilder()
                     .withBoard1(board)
                     .withBoard2(withVerticalIOnColumn(board, 0))
                     .withTimeline("X.X.X.X.X.X.X.X.")
                     .withCurPiece(IDX_I)
                     .build();
    for (RequestType type : types) {
      std::string output = runRequest(type, input);
      CHECK(output.size() > 0);
      CHECK(output.find("Error") == std::string::npos);
    }
  }
}

// --- PRECOMPUTE_BACKUP ----------------------------------------------------
//
// The backup response: the best-eval placement plus keep-playing-the-default
// markers for every next piece; served when the full precompute has not
// finished by poll time. The pipes here follow the precompute format: the
// standard 10 fields plus reactionTime (nextPiece is unused, -1), so they are
// built straight from InputBuilder's 10 fields + "<reactionTime>|".

/** The backup-relevant request state, rebuilt the way mainProcess builds it. */
struct BackupProbe {
  GameState gameState;
  EvalContext evalContext;
  PieceRangeContext contexts[4];
};

// Mirrors main.cpp's PRECOMPUTE/BACKUP setup: board parse, surface/holes, the
// piece-range and eval contexts. In tap mode the timeline is the request's
// own; in DAS mode the caller passes the derived DAS-equivalent timeline
// (main.cpp keeps the real one for the searches only).
static BackupProbe probeStateFrom(const std::string &boardStr, int level, int lines,
                                  const std::string &timeline, std::string aggression) {
  BackupProbe probe;
  probe.gameState = GameState{};
  encodeBoard(boardStr.c_str(), probe.gameState.board);
  probe.gameState.level = level;
  probe.gameState.lines = lines;
  getSurfaceArray(probe.gameState.board, probe.gameState.surfaceArray);
  std::pair<int, float> holes =
      updateSurfaceAndHoles(probe.gameState.surfaceArray, probe.gameState.board,
                            /* wellColumn= */ 9, /* isDigMode= */ false);
  probe.gameState.numTrueHoles = holes.first;
  probe.gameState.numPartialHoles = holes.second;
  probe.contexts[0] = getPieceRangeContext(timeline.c_str(), 1, /* gravityDoubled= */ true);
  probe.contexts[1] = getPieceRangeContext(timeline.c_str(), 1, /* gravityDoubled= */ false);
  probe.contexts[2] = getPieceRangeContext(timeline.c_str(), 2, /* gravityDoubled= */ false);
  probe.contexts[3] = getPieceRangeContext(timeline.c_str(), 3, /* gravityDoubled= */ false);
  AggressionLevel aggressionLevel = SAFE;
  if (aggression == "aggro") {
    aggressionLevel = AGGRO;
  } else if (aggression == "hyper") {
    aggressionLevel = HYPER;
  }
  probe.evalContext =
      getEvalContext(probe.gameState, probe.contexts, /* useTestWeights= */ false, aggressionLevel);
  std::pair<int, float> holes2 =
      updateSurfaceAndHoles(probe.gameState.surfaceArray, probe.gameState.board,
                            probe.evalContext.countWellHoles ? -1 : probe.evalContext.wellColumn,
                            probe.evalContext.aiMode == DIG);
  probe.gameState.numTrueHoles = holes2.first;
  probe.gameState.numPartialHoles = holes2.second;
  return probe;
}

/**
 * The documented backup selection procedure, applied independently: score
 * every fullMoveSearch result with leafValue_1 in STANDARD/DIG (or fastEval
 * in LINEOUT) and return the argmax index. Ties keep the first result in
 * search order (strict >).
 */
static int backupSelectionIndex(const BackupProbe &probe, const Piece *curPiece,
                                const std::vector<FullMovePossibility> &results) {
  const bool leafMode = useLeafValueMode(&probe.evalContext);
  const float rhoRoot =
      leafMode ? leafInterpRho(probe.evalContext.pieceRangeContext.max5TapHeight) : 0.0f;
  const float lamRoot =
      leafMode ? computeProductionLambda(probe.gameState.level,
                                         /* hasNextBox= */ false, probe.evalContext.aggressionLevel)
               : 0.0f;
  int winner = -1;
  float bestScore = FLOAT_MIN;
  for (size_t i = 0; i < results.size(); i++) {
    const FullMovePossibility &result = results[i];
    LockPlacement placement = {result.x, result.y,         result.rotationIndex,
                               -1,       result.tuckInput, curPiece};
    GameState resultingState = advanceGameState(probe.gameState, placement, &probe.evalContext);
    float score = 0.0f;
    if (leafMode) {
      const int lc = resultingState.lines - probe.gameState.lines;
      const float rew =
          clearRewardTeq(lc, probe.gameState.lines, resultingState.level, probe.gameState.level,
                         rhoRoot, probe.evalContext.lineoutAt29);
      const LeafEvalSA sa =
          evalStateLeafSA(resultingState, curPiece->index, probe.evalContext.aiMode,
                          probe.evalContext.lineoutAt29, &probe.evalContext, probe.contexts);
      score = rew + combineLeafSA(sa.survival, sa.advantage, lamRoot);
    } else {
      score = fastEval(probe.gameState, resultingState, placement, &probe.evalContext, nullptr);
    }
    if (score > bestScore) {
      bestScore = score;
      winner = (int)i;
    }
  }
  REQUIRE(winner >= 0);
  return winner;
}

/** The "rot,x,y|" head of the Default line. */
static std::string defaultLineHead(const std::string &response) {
  size_t lineEnd = response.find('\n');
  REQUIRE(lineEnd != std::string::npos);
  return response.substr(0, lineEnd);
}

TEST_CASE(
    "PRECOMPUTE_BACKUP returns the exact backup response for the obvious well-fill placement") {
  // An 8-high stack with an 8-deep well at column 9, I piece, tap mode: dropping
  // the vertical I into col 9 clears 4 lines and drops the stack cleanly to height 4.
  const std::string board8 = makeWellBoard(8, 8, 9);
  auto input = InputBuilder()
                   .withBoard1(board8)
                   .withLevel(18)
                   .withLines(0)
                   .withCurPiece(IDX_I)
                   .withNextPiece(-1)
                   .withTimeline("X.X.X.X.X.X.X.X.")
                   .withExpectimaxDepth(1)
                   .withStageBreadths("4")
                   .withAggression("safe")
                   .withDasCharge(-1)
                   .build()
               + "10|";

  BackupProbe probe = probeStateFrom(board8, 18, 0, "X.X.X.X.X.X.X.X.", "safe");
  const Piece *curPiece = &PIECE_LIST[IDX_I];
  std::vector<FullMovePossibility> results;
  fullMoveSearch(probe.gameState, curPiece, "X.X.X.X.X.X.X.X.", /* dasCharge= */ -1,
                 /* trackInputSequences= */ true, results, FullMoveSearchContext(),
                 /* reactionTime= */ 10, /* adjTimeCaptures= */ NULL);
  const FullMovePossibility &best = results[backupSelectionIndex(probe, curPiece, results)];
  CHECK(best.rotationIndex == 1);
  CHECK(best.x == 7);
  CHECK(best.numLinesCleared == 4);

  std::string output = runRequest(PRECOMPUTE_BACKUP, input);
  CHECK(output.rfind("Default:1,4,18|", 0) == 0);
  CHECK(output.find("|18|4|-1\nI:continue\nO:continue\nL:continue\nJ:continue\nT:continue\nS:"
                    "continue\nZ:continue")
        != std::string::npos);
  // Deterministic: the same request answers the same bytes.
  CHECK(runRequest(PRECOMPUTE_BACKUP, input) == output);
}

TEST_CASE("PRECOMPUTE_BACKUP picks the best-eval placement, not the search's first result") {
  const std::string board8 = makeWellBoard(8, 8, 9);
  auto input = InputBuilder()
                   .withBoard1(board8)
                   .withLevel(18)
                   .withLines(0)
                   .withCurPiece(IDX_I)
                   .withNextPiece(-1)
                   .withTimeline("X.X.X.X.X.X.X.X.")
                   .withExpectimaxDepth(1)
                   .withStageBreadths("4")
                   .withAggression("safe")
                   .withDasCharge(-1)
                   .build()
               + "10|";

  BackupProbe probe = probeStateFrom(board8, 18, 0, "X.X.X.X.X.X.X.X.", "safe");
  const Piece *curPiece = &PIECE_LIST[IDX_I];
  std::vector<FullMovePossibility> results;
  fullMoveSearch(probe.gameState, curPiece, "X.X.X.X.X.X.X.X.", /* dasCharge= */ -1,
                 /* trackInputSequences= */ true, results, FullMoveSearchContext(),
                 /* reactionTime= */ 10, /* adjTimeCaptures= */ NULL);
  REQUIRE(results.size() > 1);

  int winner = backupSelectionIndex(probe, curPiece, results);
  // The premise of this pin: on this board the search's first result is a
  // naive left-edge placement that is NOT the best-eval placement.
  REQUIRE(winner != 0);

  std::string output = runRequest(PRECOMPUTE_BACKUP, input);
  std::string head = defaultLineHead(output);
  REQUIRE(head.rfind("Default:", 0) == 0);
  size_t firstComma = head.find(',');
  size_t secondComma = head.find(',', firstComma + 1);
  REQUIRE(firstComma != std::string::npos);
  REQUIRE(secondComma != std::string::npos);
  int relRot = std::stoi(head.substr(8, firstComma - 8));
  int relX = std::stoi(head.substr(firstComma + 1, secondComma - firstComma - 1));
  int relY = std::stoi(head.substr(secondComma + 1));

  // The chosen placement is the argmax under the documented procedure.
  const int numOrientations = 2; // the I piece
  const FullMovePossibility &best = results[winner];
  CHECK(relRot == (best.rotationIndex - 0 + numOrientations) % numOrientations);
  CHECK(relX == best.x - INITIAL_X);
  CHECK(relY == best.y - curPiece->initialY);
  // Hand-verifiable anchor: the well fill (vertical I at column 9, four lines
  // cleared) is what the procedure must find.
  CHECK(best.rotationIndex == 1);
  CHECK(best.x == 7);
  CHECK(best.numLinesCleared == 4);
}

TEST_CASE("PRECOMPUTE_BACKUP breaks exact eval ties by keeping the first result in search order") {
  // In LINEOUT mode (fastEval), on a 1-high flat stack the I piece's middle horizontal
  // placements tie bit-for-bit; strict '>' keeps the earlier result in search order.
  auto input = InputBuilder()
                   .withBoard1(makeFlatBoard(1))
                   .withLevel(29)
                   .withLines(230)
                   .withCurPiece(IDX_I)
                   .withNextPiece(-1)
                   .withTimeline("X.............................")
                   .withExpectimaxDepth(1)
                   .withStageBreadths("4")
                   .withAggression("safe")
                   .withDasCharge(-1)
                   .build()
               + "10|";

  BackupProbe probe =
      probeStateFrom(makeFlatBoard(1), 29, 230, "X.............................", "safe");
  REQUIRE(probe.evalContext.aiMode == LINEOUT);
  const Piece *curPiece = &PIECE_LIST[IDX_I];
  std::vector<FullMovePossibility> results;
  fullMoveSearch(probe.gameState, curPiece, "X.............................", /* dasCharge= */ -1,
                 /* trackInputSequences= */ true, results, FullMoveSearchContext(),
                 /* reactionTime= */ 10, /* adjTimeCaptures= */ NULL);
  REQUIRE(results.size() >= 2);

  int winner = backupSelectionIndex(probe, curPiece, results);
  REQUIRE(winner >= 0);
  const FullMovePossibility &best = results[winner];
  std::string head = defaultLineHead(runRequest(PRECOMPUTE_BACKUP, input));
  const std::string expectedPrefix = "Default:"
                                     + std::to_string(best.rotationIndex)
                                     + ","
                                     + std::to_string(best.x - INITIAL_X)
                                     + ","
                                     + std::to_string(best.y - curPiece->initialY)
                                     + "|";
  CHECK(head.rfind(expectedPrefix, 0) == 0);
}

TEST_CASE("PRECOMPUTE_BACKUP returns exactly none when the piece has no legal placement") {
  // A fully topped-out board leaves no spawn cell free.
  auto input = InputBuilder()
                   .withBoard1(makeFlatBoard(20))
                   .withLevel(18)
                   .withLines(0)
                   .withCurPiece(IDX_I)
                   .withNextPiece(-1)
                   .withTimeline("X...")
                   .withExpectimaxDepth(1)
                   .withStageBreadths("4")
                   .withAggression("safe")
                   .withDasCharge(-1)
                   .build()
               + "10|";
  CHECK(runRequest(PRECOMPUTE_BACKUP, input) == "none");
}

TEST_CASE("PRECOMPUTE_BACKUP's 999 reaction time puts the full sequence in the Default line") {
  // Tap mode: the whole sequence (lock/wait markers included) sits before the
  // ~~ separator, nothing after it.
  const std::string board8 = makeWellBoard(8, 8, 9);
  auto tapInput = InputBuilder()
                      .withBoard1(board8)
                      .withLevel(18)
                      .withLines(0)
                      .withCurPiece(IDX_I)
                      .withNextPiece(-1)
                      .withTimeline("X.X.X.X.X.X.X.X.")
                      .withExpectimaxDepth(1)
                      .withStageBreadths("4")
                      .withAggression("safe")
                      .withDasCharge(-1)
                      .build()
                  + "10|";
  {
    BackupProbe probe = probeStateFrom(board8, 18, 0, "X.X.X.X.X.X.X.X.", "safe");
    const Piece *curPiece = &PIECE_LIST[IDX_I];
    std::vector<FullMovePossibility> results;
    fullMoveSearch(probe.gameState, curPiece, "X.X.X.X.X.X.X.X.", -1, true, results,
                   FullMoveSearchContext(), 10, NULL);
    const FullMovePossibility &best = results[backupSelectionIndex(probe, curPiece, results)];

    std::string defaultLine = defaultLineHead(runRequest(PRECOMPUTE_BACKUP, tapInput));
    std::string expectedLine =
        "Default:1,4,18|" + best.inputSequence + "~~|" + makeWellBoard(4, 4, 9) + "|18|4|-1";
    CHECK(defaultLine == expectedLine);
    CHECK(countOccurrences(defaultLine, "~~") == 1);
  }

  // DAS mode: the sequence carries the '_' hold-through-ARE marker (the branch
  // whose slice index would be reactionTime + 1) and lowercase held inputs;
  // the same no-slicing outcome applies.
  auto dasInput = InputBuilder()
                      .withBoard1(board8)
                      .withLevel(18)
                      .withLines(0)
                      .withCurPiece(IDX_I)
                      .withNextPiece(-1)
                      .withTimeline("X.....")
                      .withExpectimaxDepth(1)
                      .withStageBreadths("4")
                      .withAggression("safe")
                      .withDasCharge(16)
                      .build()
                  + "10|";
  {
    std::string dasEquivalent = getDasEquivalentInputTimeline("X.....");
    BackupProbe probe = probeStateFrom(board8, 18, 0, dasEquivalent, "safe");
    const Piece *curPiece = &PIECE_LIST[IDX_I];
    std::vector<FullMovePossibility> results;
    fullMoveSearch(probe.gameState, curPiece, "X.....", /* dasCharge= */ 16, true, results,
                   FullMoveSearchContext(), 10, NULL);
    const FullMovePossibility &best = results[backupSelectionIndex(probe, curPiece, results)];

    std::string defaultLine = defaultLineHead(runRequest(PRECOMPUTE_BACKUP, dasInput));
    std::string expectedLine =
        "Default:1,4,18|" + best.inputSequence + "~~|" + makeWellBoard(4, 4, 9) + "|18|4|16";
    CHECK(defaultLine == expectedLine);
    CHECK(countOccurrences(defaultLine, "~~") == 1);
    // The hold branch is genuinely exercised: the sequence holds through ARE.
    CHECK(best.inputSequence.find('_') != std::string::npos);
  }
}

TEST_CASE("PRECOMPUTE_BACKUP shares PRECOMPUTE's reaction-time field validation") {
  auto base = InputBuilder()
                  .withBoard1(makeFlatBoard(4))
                  .withLevel(18)
                  .withLines(0)
                  .withCurPiece(IDX_O)
                  .withNextPiece(-1)
                  .withTimeline("X...")
                  .withExpectimaxDepth(1)
                  .withStageBreadths("4")
                  .withAggression("safe")
                  .withDasCharge(-1)
                  .build()
              + "5|";
  // A 10-field pipe (no reactionTime) is rejected identically by both types.
  std::string tenField = base.substr(0, base.size() - 2);
  REQUIRE(tenField.back() == '|');
  std::string missingError = "Error: please provide a value for reactionTime.";
  CHECK(runRequest(PRECOMPUTE_BACKUP, tenField) == missingError);
  CHECK(runRequest(PRECOMPUTE, tenField) == missingError);

  SUBCASE("junk reaction time") {
    std::string junk = base.substr(0, base.size() - 2) + "junk|";
    std::string junkError =
        "Error: invalid reactionTime value (expected an integer between 0 and 60): junk";
    CHECK(runRequest(PRECOMPUTE_BACKUP, junk) == junkError);
    CHECK(runRequest(PRECOMPUTE, junk) == junkError);
  }
  SUBCASE("reaction time above 60") {
    std::string over = base.substr(0, base.size() - 2) + "61|";
    std::string overError =
        "Error: reaction time exceeds the maximum possible of 60 frames. Did you accidentally send "
        "it in milliseconds? 61";
    CHECK(runRequest(PRECOMPUTE_BACKUP, over) == overError);
    CHECK(runRequest(PRECOMPUTE, over) == overError);
  }
}

TEST_CASE("Optional timeBudgetMs supports lookup, precompute, and GET_MOVE") {
  std::string evalOnlyLookup = runRequest(GET_LOCK_VALUE_LOOKUP, InputBuilder()
                                                                     .withBoard1(makeFlatBoard(4))
                                                                     .withCurPiece(IDX_O)
                                                                     .withExpectimaxDepth(0)
                                                                     .build());

  // Non-zero timeBudgetMs lookup produces a valid JSON map without uninitialized scores.
  std::string timedLookup = runRequest(GET_LOCK_VALUE_LOOKUP, InputBuilder()
                                                                  .withBoard1(makeFlatBoard(4))
                                                                  .withCurPiece(IDX_O)
                                                                  .withExpectimaxDepth(2)
                                                                  .withTimeBudgetMs(25)
                                                                  .build());
  CHECK(timedLookup.size() >= 2);
  CHECK(timedLookup.front() == '{');
  CHECK(timedLookup.back() == '}');
  CHECK(timedLookup.find("-999999") == std::string::npos);

  // DAS timed lookup produces the three-map JSON array cleanly.
  std::string timedDas = runRequest(GET_LOCK_VALUE_LOOKUP_DAS, InputBuilder()
                                                                   .withBoard1(makeFlatBoard(4))
                                                                   .withCurPiece(IDX_O)
                                                                   .withDasCharge(16)
                                                                   .withExpectimaxDepth(2)
                                                                   .withTimeBudgetMs(25)
                                                                   .build());
  CHECK(timedDas.front() == '[');
  CHECK(timedDas.back() == ']');
  CHECK(countOccurrences(timedDas, ",\n") == 2);

  // Timed GET_MOVE is also supported uniformly.
  int rot = -1, xOff = 0, yOff = 0;
  std::string timedMove = runRequest(GET_MOVE, InputBuilder()
                                                   .withBoard1(makeFlatBoard(4))
                                                   .withCurPiece(IDX_O)
                                                   .withExpectimaxDepth(2)
                                                   .withTimeBudgetMs(25)
                                                   .build());
  parseMoveTriple(timedMove, rot, xOff, yOff);
  CHECK(rot >= 0);

  // Already-expired requestReceived deadline falls back cleanly to eval-only PRECOMPUTE.
  std::string fixedZeroPre = runRequest(PRECOMPUTE, InputBuilder()
                                                            .withBoard1(makeWellBoard(4, 4, 9))
                                                            .withCurPiece(IDX_I)
                                                            .withNextPiece(-1)
                                                            .withTimeline("X.....")
                                                            .withExpectimaxDepth(0)
                                                            .build()
                                                        + "10|");
  std::string timed30Pipe = InputBuilder()
                                .withBoard1(makeWellBoard(4, 4, 9))
                                .withCurPiece(IDX_I)
                                .withNextPiece(-1)
                                .withTimeline("X.....")
                                .withExpectimaxDepth(4)
                                .withTimeBudgetMs(30)
                                .build()
                            + "10|";
  EngineTimingContext expiredTiming;
  expiredTiming.hasRequestReceived = true;
  expiredTiming.requestReceived = std::chrono::steady_clock::now() - std::chrono::milliseconds(100);
  expiredTiming.calibratedMovesPerMs7T = 150.0;
  std::string expiredOut = mainProcess(timed30Pipe.c_str(), PRECOMPUTE, &expiredTiming);
  CHECK(expiredOut == fixedZeroPre);

  // Tight non-zero deadline on GET_LOCK_VALUE_LOOKUP falls back cleanly to eval-only when expired.
  std::string expiredLookupPipe = InputBuilder()
                                      .withBoard1(makeFlatBoard(4))
                                      .withCurPiece(IDX_O)
                                      .withExpectimaxDepth(3)
                                      .withTimeBudgetMs(10)
                                      .build();
  std::string expiredLookup =
      mainProcess(expiredLookupPipe.c_str(), GET_LOCK_VALUE_LOOKUP, &expiredTiming);
  CHECK(expiredLookup == evalOnlyLookup);
}

TEST_CASE("playSequence preserves originalAiMode weights across mid-playout mode transitions") {
  const char *dasTimeline = getDasEquivalentInputTimeline("X.....");
  const PieceRangeContext contexts[4] = {
      getPieceRangeContext(dasTimeline, 1, /* gravityDoubled= */ true),
      getPieceRangeContext(dasTimeline, 1, /* gravityDoubled= */ false),
      getPieceRangeContext(dasTimeline, 2, /* gravityDoubled= */ false),
      getPieceRangeContext(dasTimeline, 3, /* gravityDoubled= */ false),
  };

  SUBCASE("STANDARD playout that creates a hole mid-playout still uses STANDARD weights at leaf") {
    // Sawtooth surface [2, 1, 2, 1, 2, 1, 2, 1, 9, 0] with 0 existing holes -> STANDARD mode.
    // Every placement of an O piece on this surface overhangs a step and creates a true hole,
    // flipping the state into DIG mode on ply 1.
    GameState g = {};
    g.level = 18;
    g.lines = 0;
    const int heights[10] = {2, 1, 2, 1, 2, 1, 2, 1, 9, 0};
    for (int col = 0; col < 10; col++) {
      for (int r = 20 - heights[col]; r < 20; r++) {
        g.board[r] |= (1U << (9 - col));
      }
    }
    getSurfaceArray(g.board, g.surfaceArray);
    std::pair<int, float> holes = updateSurfaceAndHoles(g.surfaceArray, g.board, 9, false);
    g.numTrueHoles = holes.first;
    g.numPartialHoles = holes.second;
    REQUIRE(g.numTrueHoles == 0);

    const EvalContext initialCtx = getEvalContext(g, contexts, /* useTestWeights= */ false, SAFE);
    REQUIRE(initialCtx.aiMode == STANDARD);

    uint8_t seq[SEQUENCE_LENGTH] = {};
    seq[0] = IDX_O;
    seq[1] = IDX_O;

    // Trace the 2-ply playout manually to verify ply 0 enters DIG and compute the true STANDARD
    // leaf eval.
    std::vector<LockPlacement> locks0;
    fastMoveSearch(g, &PIECE_LIST[seq[0]], initialCtx.pieceRangeContext.inputFrameTimeline, locks0);
    REQUIRE(!locks0.empty());
    LockPlacement best0 = pickLockPlacement(g, &initialCtx, locks0);
    GameState after0 = advanceGameState(g, best0, &initialCtx);
    REQUIRE(after0.numTrueHoles >= 1);
    float reward0 =
        getLineClearFactor(after0.lines - g.lines, initialCtx.weights,
                           initialCtx.shouldRewardLineClears, g.lines, initialCtx.lineoutAt29);

    const EvalContext ply1Ctx = getEvalContext(after0, contexts, /* useTestWeights= */ false, SAFE);
    REQUIRE(ply1Ctx.aiMode == DIG);
    std::vector<LockPlacement> locks1;
    fastMoveSearch(after0, &PIECE_LIST[seq[1]], ply1Ctx.pieceRangeContext.inputFrameTimeline,
                   locks1);
    REQUIRE(!locks1.empty());
    LockPlacement best1 = pickLockPlacement(after0, &ply1Ctx, locks1);

    EvalContext expectedLeafCtx = ply1Ctx;
    expectedLeafCtx.aiMode = STANDARD;
    expectedLeafCtx.weights = getWeights(STANDARD, /* useTestWeights= */ false, SAFE);
    expectedLeafCtx.shouldRewardLineClears = false;
    GameState after1 = advanceGameState(after0, best1, &expectedLeafCtx);
    float expectedStandardEval = fastEval(after0, after1, best1, &expectedLeafCtx);
    float buggyDigEval = fastEval(after0, after1, best1, &ply1Ctx);
    REQUIRE(expectedStandardEval != doctest::Approx(buggyDigEval));

    float actualScore = playSequence(g, contexts, seq, /* playoutLength= */ 2, SAFE,
                                     initialCtx.aiMode, /* playoutDataList= */ nullptr);
    CHECK(actualScore == doctest::Approx(reward0 + expectedStandardEval));
  }

  SUBCASE("DIG playout that clears its hole mid-playout still uses DIG weights at leaf") {
    // Row 19 has a hole at col 0 under a 1-cell roof at (row 18, col 0), with cols 4-7 empty in
    // row 18 and a tall stack in col 8 (height 11). Dropping a horizontal I into cols 4-7 of row 18
    // clears row 18, removing the roof over col 0 so numTrueHoles becomes 0 (STANDARD mode) on
    // ply 1.
    GameState g = {};
    g.level = 18;
    g.lines = 0;
    // Row 19: cols 1..8 filled, col 0 and col 9 empty
    for (int col = 1; col <= 8; col++) {
      g.board[19] |= (1U << (9 - col));
    }
    // Row 18: cols 0..3 and 8..9 filled, cols 4..7 empty (horizontal I slot)
    for (int col : {0, 1, 2, 3, 8, 9}) {
      g.board[18] |= (1U << (9 - col));
    }
    // Col 8 stacked up to height 11 (rows 9..17)
    for (int r = 9; r <= 17; r++) {
      g.board[r] |= (1U << (9 - 8));
    }
    getSurfaceArray(g.board, g.surfaceArray);
    std::pair<int, float> holes = updateSurfaceAndHoles(g.surfaceArray, g.board, 9, true);
    g.numTrueHoles = holes.first;
    g.numPartialHoles = holes.second;
    REQUIRE(g.numTrueHoles == 1);

    const EvalContext initialCtx = getEvalContext(g, contexts, /* useTestWeights= */ false, SAFE);
    REQUIRE(initialCtx.aiMode == DIG);

    uint8_t seq[SEQUENCE_LENGTH] = {};
    seq[0] = IDX_I;
    seq[1] = IDX_O;

    std::vector<LockPlacement> locks0;
    fastMoveSearch(g, &PIECE_LIST[seq[0]], initialCtx.pieceRangeContext.inputFrameTimeline, locks0);
    REQUIRE(!locks0.empty());
    LockPlacement best0 = pickLockPlacement(g, &initialCtx, locks0);
    GameState after0 = advanceGameState(g, best0, &initialCtx);
    REQUIRE(after0.numTrueHoles == 0);
    // Intermediate burns in a DIG-rooted playout use DIG weights (matching plies 1-2, the leaf
    // ply, and terminal guaranteedBurns) rather than STANDARD weights.
    float reward0 = getLineClearFactor(after0.lines - g.lines, initialCtx.weights, false, g.lines,
                                       initialCtx.lineoutAt29);

    const EvalContext ply1Ctx = getEvalContext(after0, contexts, /* useTestWeights= */ false, SAFE);
    REQUIRE(ply1Ctx.aiMode == STANDARD);
    std::vector<LockPlacement> locks1;
    fastMoveSearch(after0, &PIECE_LIST[seq[1]], ply1Ctx.pieceRangeContext.inputFrameTimeline,
                   locks1);
    REQUIRE(!locks1.empty());
    LockPlacement best1 = pickLockPlacement(after0, &ply1Ctx, locks1);

    EvalContext expectedLeafCtx = ply1Ctx;
    expectedLeafCtx.aiMode = DIG;
    expectedLeafCtx.weights = getWeights(DIG, /* useTestWeights= */ false, SAFE);
    expectedLeafCtx.shouldRewardLineClears = false;
    GameState after1 = advanceGameState(after0, best1, &expectedLeafCtx);
    float expectedDigEval = fastEval(after0, after1, best1, &expectedLeafCtx);
    float buggyStandardEval = fastEval(after0, after1, best1, &ply1Ctx);
    REQUIRE(expectedDigEval != doctest::Approx(buggyStandardEval));

    float actualScore = playSequence(g, contexts, seq, /* playoutLength= */ 2, SAFE,
                                     initialCtx.aiMode, /* playoutDataList= */ nullptr);
    CHECK(actualScore == doctest::Approx(reward0 + expectedDigEval));

    // Also verify under HYPER aggression: intermediate burns in a DIG-rooted playout must still
    // use DIG's burnCoef (-1), not STANDARD HYPER's -30 (which otherwise makes stalling/covering
    // the well outscore actually digging out a hole at depth >= 4).
    float actualHyperScore = playSequence(g, contexts, seq, /* playoutLength= */ 2, HYPER,
                                          initialCtx.aiMode, /* playoutDataList= */ nullptr);
    CHECK(actualHyperScore == doctest::Approx(reward0 + expectedDigEval));

    // Also verify that when the hole is cleared on the root candidate move before getPlayoutScore
    // is called (so after0 already has numTrueHoles == 0), passing initialCtx.aiMode (DIG) into
    // getPlayoutScore still evaluates the playout leaf with DIG weights rather than STANDARD.
    uint8_t seqFromAfter0[SEQUENCE_LENGTH] = {};
    seqFromAfter0[0] = IDX_O;
    float scoreFromPostRootMove = playSequence(after0, contexts, seqFromAfter0,
                                               /* playoutLength= */ 1, SAFE, initialCtx.aiMode,
                                               /* playoutDataList= */ nullptr);
    CHECK(scoreFromPostRootMove == doctest::Approx(expectedDigEval));
  }

  SUBCASE("HYPER DIG depth-8 precompute avoids covering the well") {
    // Regression test: with a hole at row 19 col 3 on level 26 (lines=204, DIG mode) under HYPER
    // aggression, the engine must not cover the well on the right (2,3,15) to stall burns.
    std::string board = std::string(160, '0')
                        + "0000001110"
                          "0000001110"
                          "0011001110"
                          "1110111111";
    REQUIRE(board.size() == 200);
    std::string pipe = board + "|26|204|2|-1|X..|2|||hyper|15|18|";
    std::string response = mainProcess(pipe.c_str(), PRECOMPUTE);
    CHECK(response.rfind("Default:", 0) == 0);
    CHECK(response.rfind("Default:2,3,15|", 0) != 0);
  }

  SUBCASE("Pre-killscreen playout stops immediately upon reaching Level 29 LINEOUT and evaluates "
          "in Level 28 context") {
    // At level 28, lines = 226, a 4-deep right well with height 10 on cols 0..8 is Tetris-ready.
    // Dropping a vertical I into col 9 on ply 0 clears 4 lines (226 -> 230, advancing to level 29
    // LINEOUT). Even when playoutLength = 6, playSequence must terminate immediately after ply 0
    // and evaluate the post-Tetris board using the Level 28 STANDARD EvalContext rather than
    // simulating 5 more plies under Level 29 gravity or applying LINEOUT's scareHeight = 0.
    GameState g = {};
    g.level = 28;
    g.lines = 226;
    std::string wellBoard = makeWellBoard(/* height= */ 8, /* wellDepth= */ 8, /* wellCol= */ 9);
    encodeBoard(wellBoard.c_str(), g.board);
    getSurfaceArray(g.board, g.surfaceArray);
    std::pair<int, float> holes = updateSurfaceAndHoles(g.surfaceArray, g.board, 9, false);
    g.numTrueHoles = holes.first;
    g.numPartialHoles = holes.second;
    REQUIRE(g.numTrueHoles == 0);

    const EvalContext initialCtx = getEvalContext(g, contexts, /* useTestWeights= */ false, SAFE);
    REQUIRE(initialCtx.aiMode == STANDARD);

    uint8_t seq[SEQUENCE_LENGTH] = {IDX_I, IDX_Z, IDX_S, IDX_O, IDX_T, IDX_L};

    std::vector<LockPlacement> locks0;
    fastMoveSearch(g, &PIECE_LIST[seq[0]], initialCtx.pieceRangeContext.inputFrameTimeline, locks0);
    REQUIRE(!locks0.empty());
    LockPlacement best0 = pickLockPlacement(g, &initialCtx, locks0);
    GameState after0 = advanceGameState(g, best0, &initialCtx);
    REQUIRE(after0.level == 29);
    REQUIRE(after0.lines == 230);
    float expectedEarlyStopEval = fastEval(g, after0, best0, &initialCtx);

    std::vector<PlayoutData> playoutDataList;
    float actualScore = playSequence(g, contexts, seq, /* playoutLength= */ 6, SAFE,
                                     initialCtx.aiMode, &playoutDataList);
    CHECK(actualScore == doctest::Approx(expectedEarlyStopEval));
    REQUIRE(playoutDataList.size() == 1);
    CHECK(playoutDataList[0].placements.size() == 1);

    // If the root move itself already crossed into Level 29 (so playSequence is entered with
    // after0.level == 29 while originalAiMode == STANDARD), playSequence stops on entry (0 plies
    // played on Level 29) and returns the Level 28 board evaluation (excluding the root move's
    // immediateReward, which the caller adds).
    float rootImmediateReward =
        getLineClearFactor(after0.lines - g.lines, initialCtx.weights,
                           initialCtx.shouldRewardLineClears, g.lines, initialCtx.lineoutAt29);
    std::vector<PlayoutData> postRootPlayoutData;
    float postRootScore = playSequence(after0, contexts, seq, /* playoutLength= */ 6, SAFE,
                                       initialCtx.aiMode, &postRootPlayoutData);
    CHECK(rootImmediateReward + postRootScore == doctest::Approx(expectedEarlyStopEval));
    REQUIRE(postRootPlayoutData.size() == 1);
    CHECK(postRootPlayoutData[0].placements.empty());

    // Conversely, a search that *starts* on Level 29 (originalAiMode == LINEOUT) runs all requested
    // playout plies in LINEOUT mode.
    const EvalContext level29Ctx =
        getEvalContext(after0, contexts, /* useTestWeights= */ false, SAFE);
    REQUIRE(level29Ctx.aiMode == LINEOUT);
    std::vector<PlayoutData> lineoutPlayoutData;
    playSequence(after0, contexts, seq, /* playoutLength= */ 2, SAFE, level29Ctx.aiMode,
                 &lineoutPlayoutData);
    REQUIRE(lineoutPlayoutData.size() == 1);
    CHECK(lineoutPlayoutData[0].placements.size() == 2);
  }

  SUBCASE("Level 28 playouts prefer scoring Tetrises into 29 over burning or digging into 29") {
    // At level 28, lines = 228, build a clean height-8 stack with a right well (col 9 empty) and
    // row 12 having cols 0..6 filled and cols 7..9 empty (so an L piece can either burn 1 line by
    // filling cols 7..9 or stack cleanly on the left while keeping the Tetris well open).
    GameState g = {};
    g.level = 28;
    g.lines = 228;
    // Rows 13..19 (7 rows): cols 0..8 filled, col 9 empty (7-deep right well)
    for (int r = 13; r < 20; r++) {
      for (int col = 0; col <= 8; col++) {
        g.board[r] |= (1U << (9 - col));
      }
    }
    getSurfaceArray(g.board, g.surfaceArray);
    std::pair<int, float> holes = updateSurfaceAndHoles(g.surfaceArray, g.board, 9, false);
    g.numTrueHoles = holes.first;
    g.numPartialHoles = holes.second;
    REQUIRE(g.numTrueHoles == 0);

    const EvalContext ctx = getEvalContext(g, contexts, /* useTestWeights= */ false, SAFE);
    REQUIRE(ctx.aiMode == STANDARD);

    // Compare a candidate placement that keeps the board clean and Tetris-ready vs a candidate
    // placement that creates a hole over the well to enter DIG mode.
    LockPlacement cleanPlacement = {
        /* x= */ 0,          /* y= */ 10,      /* rotationIndex= */ 0,
        /* tuckFrame= */ -1, NO_TUCK_NOTATION, &PIECE_LIST[IDX_O]};
    LockPlacement holePlacement = {
        /* x= */ 7,          /* y= */ 10,      /* rotationIndex= */ 2,
        /* tuckFrame= */ -1, NO_TUCK_NOTATION, &PIECE_LIST[IDX_L]};
    GameState cleanState = advanceGameState(g, cleanPlacement, &ctx);
    GameState holeState = advanceGameState(g, holePlacement, &ctx);
    REQUIRE(cleanState.numTrueHoles == 0);
    REQUIRE(holeState.numTrueHoles >= 1);

    float cleanScore = getPlayoutScore(cleanState, /* playoutCount= */ 49, /* playoutLength= */ 6,
                                       contexts, IDX_O, SAFE, ctx.aiMode, nullptr);
    float holeScore = getPlayoutScore(holeState, /* playoutCount= */ 49, /* playoutLength= */ 6,
                                      contexts, IDX_L, SAFE, ctx.aiMode, nullptr);
    CHECK(cleanScore > holeScore);
  }

  SUBCASE("Timed precompute at lines=229 does not inflate moves/ms from early-stopped playouts") {
    // Regression pin: at level 28, lines = 229, any line clear crosses into level 29 and stops
    // playSequence early (0 or 1 ply instead of 8). Counting totalPlayoutsRun * playoutLength
    // instead of actual plies executed inflated getObservedMovesPerMs() by ~5x-10x after Round 1,
    // causing Round 2 to schedule 8000-sample full-length playouts and overrun a 60ms deadline by
    // >500ms.
    std::string board =
        "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
        "000000000000000000000000000000000000000011000000001110000000111100100011111111101111111110"
        "11111111101111111110";
    std::string pipe = InputBuilder()
                           .withBoard1(board)
                           .withLevel(28)
                           .withLines(229)
                           .withCurPiece(IDX_S)
                           .withNextPiece(-1)
                           .withTimeline("X..")
                           .withExpectimaxDepth(4)
                           .withTimeBudgetMs(60)
                           .withAggression("aggro")
                           .withDasCharge(16)
                           .build()
                       + "18|";
    auto start = std::chrono::steady_clock::now();
    std::string out = runRequest(PRECOMPUTE, pipe);
    double elapsedMs =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    CHECK(out.rfind("Default:", 0) == 0);
    CHECK(elapsedMs < 150.0);
  }

  SUBCASE("EngineTimingContext::cancelFlag halts in-flight PRECOMPUTE immediately") {
    std::string board =
        "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
        "000000000000000000000000000000000000000011000000001110000000111100100011111111101111111110"
        "11111111101111111110";
    std::string pipe = InputBuilder()
                           .withBoard1(board)
                           .withLevel(18)
                           .withLines(0)
                           .withCurPiece(IDX_T)
                           .withNextPiece(-1)
                           .withTimeline("X..")
                           .withExpectimaxDepth(4)
                           .withTimeBudgetMs(2000)
                           .withAggression("safe")
                           .withDasCharge(16)
                           .build()
                       + "18|";
    std::atomic<bool> cancelRequested{false};
    EngineTimingContext timing;
    timing.cancelFlag = &cancelRequested;

    std::thread canceller([&cancelRequested]() {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
      cancelRequested.store(true, std::memory_order_relaxed);
    });
    auto start = std::chrono::steady_clock::now();
    std::string out = mainProcess(pipe.c_str(), PRECOMPUTE, &timing);
    double elapsedMs =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    canceller.join();
    CHECK(out == "none");
    CHECK(elapsedMs < 100.0);
  }

  SUBCASE("Precompute at lines=228 avoids burning to 229 with a covered well on S -> O") {
    // Regression pin from live gameplay: at level 28, lines = 228, S current and O next,
    // burning 1 line into 229 while covering the right well (S=1|6|14, leaving guaranteedBurns=1
    // so lines + guaranteedBurns == 230) must be heavily penalized by KILLSCREEN_PENALTY so the
    // engine keeps the board at 228 lines with an open well instead.
    std::string board =
        "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
        "000000000000000000000000000000000000000000000100000011110000011111110011111111101111111110"
        "11111111101111111110";
    std::string pipe = InputBuilder()
                           .withBoard1(board)
                           .withLevel(28)
                           .withLines(228)
                           .withCurPiece(IDX_S)
                           .withNextPiece(-1)
                           .withTimeline("X..")
                           .withExpectimaxDepth(2)
                           .withAggression("aggro")
                           .withDasCharge(16)
                           .build()
                       + "18|";
    std::string out = runRequest(PRECOMPUTE, pipe);
    // Resolve the effective O placement (Default: when O:continue) and verify it stays at 228
    // lines rather than burning to 229 with a covered well.
    size_t oPos = out.find("\nO:");
    REQUIRE(oPos != std::string::npos);
    size_t oEnd = out.find('\n', oPos + 1);
    std::string oLine = out.substr(oPos + 1, oEnd - (oPos + 1));
    std::string effectiveOLine = (oLine == "O:continue") ? defaultLineHead(out) : oLine;
    CHECK(effectiveOLine.find("|28|228|") != std::string::npos);
  }
}

TEST_CASE("preparePrecomputeState offsets phantom prefix slice by 1 when '_' holds through ARE") {
  // With full DAS charge (16) and reactionTime = 7, holding right through ARE prepends '_' at
  // index 0, so the 7 pre-reaction active frames (0..6) occupy indices 1..7 (slice length 8):
  //   - +1 shift (x = 4): "_Rrrrrr." (stops shifting on frame 6)
  //   - +2 shift (x = 5): "_RrrrrrR" (shifts again on frame 6)
  // Both prefixes must be preserved as distinct phantoms, matching preAdjInputSequence.
  std::string dasEquivalent = getDasEquivalentInputTimeline("X..");
  PieceRangeContext contexts[4] = {
      getPieceRangeContext(dasEquivalent.c_str(), 1, /* gravityDoubled= */ true),
      getPieceRangeContext(dasEquivalent.c_str(), 1, /* gravityDoubled= */ false),
      getPieceRangeContext(dasEquivalent.c_str(), 2, /* gravityDoubled= */ false),
      getPieceRangeContext(dasEquivalent.c_str(), 3, /* gravityDoubled= */ false),
  };
  BackupProbe probe = probeStateFrom(makeEmptyBoard(), 18, 0, dasEquivalent, "safe");
  PrecomputeState state = preparePrecomputeState(
      probe.gameState, &PIECE_LIST[IDX_O], "X..", /* dasCharge= */ 16, /* reactionTime= */ 7,
      /* pruningBreadth= */ 4, /* playoutCount= */ 0, /* playoutLength= */ 0, &probe.evalContext,
      contexts);

  bool sawOneShiftPrefix = false;
  bool sawTwoShiftPrefix = false;
  for (const PrecomputePhantom &phantom : state.phantoms) {
    if (phantom.hasInitialPlacement && phantom.hasAdjustmentState) {
      CHECK(phantom.inputSequence == phantom.adjustmentCtx.preAdjInputSequence);
    }
    if (phantom.inputSequence == "_Rrrrrr.") {
      sawOneShiftPrefix = true;
    } else if (phantom.inputSequence == "_RrrrrrR") {
      sawTwoShiftPrefix = true;
    }
  }
  CHECK(sawOneShiftPrefix);
  CHECK(sawTwoShiftPrefix);
}

TEST_CASE("2-ply intermediate eval tiebreak takes an immediate Tetris on I -> I") {
  // On an 8-high Tetris-ready right-well board with current piece I and next piece I, placing
  // the first I onto the stack and saving the Tetris for the second I reaches the identical
  // post-2-piece board as taking the Tetris immediately, while costing fewer post-reaction
  // adjustment inputs (e.g. at reactionTime = 18 with full DAS, the piece is at col 8 one frame
  // short of col 9). The 1-ply intermediate eval tiebreak prefers clearing the Tetris on the
  // first I across eval-only, playout-backed, DAS, low-DAS, and tap modes.
  const std::string board = makeWellBoard(8, 8, 9);

  auto checkPrecomputeITakesTetris = [&](int dasCharge, int expectimaxDepth) {
    INFO("dasCharge=", dasCharge, " depth=", expectimaxDepth);
    std::string pipe = InputBuilder()
                           .withBoard1(board)
                           .withLevel(18)
                           .withLines(20)
                           .withCurPiece(IDX_I)
                           .withNextPiece(-1)
                           .withTimeline("X..")
                           .withExpectimaxDepth(expectimaxDepth)
                           .withAggression("aggro")
                           .withDasCharge(dasCharge)
                           .build()
                       + "18|";
    std::string out = runRequest(PRECOMPUTE, pipe);
    size_t defEnd = out.find('\n');
    REQUIRE(defEnd != std::string::npos);
    std::string defLine = out.substr(0, defEnd);
    size_t iPos = out.find("\nI:");
    REQUIRE(iPos != std::string::npos);
    size_t iEnd = out.find('\n', iPos + 1);
    std::string iLine = out.substr(iPos + 1, iEnd - (iPos + 1));
    // Taking the Tetris clears 4 lines (20 -> 24); if I continues with Default, check Default.
    const std::string &effectiveILine = (iLine == "I:continue") ? defLine : iLine;
    CHECK(effectiveILine.find("|18|24|") != std::string::npos);
  };

  // Eval-only across full DAS (mid-flight col-8 snapshot), zero DAS, and tap mode
  checkPrecomputeITakesTetris(/* dasCharge= */ 16, 0);
  checkPrecomputeITakesTetris(/* dasCharge= */ 0, 0);
  checkPrecomputeITakesTetris(/* dasCharge= */ -1, 0);

  // Expectimax search mode
  checkPrecomputeITakesTetris(/* dasCharge= */ 16, 2);
  checkPrecomputeITakesTetris(/* dasCharge= */ 0, 2);

  // Direct 2-ply GET_MOVE (I -> I): vertical I in col 9 (rot=1, xOffset=+4)
  std::string getMovePipe = InputBuilder()
                                .withBoard1(board)
                                .withLevel(18)
                                .withLines(20)
                                .withCurPiece(IDX_I)
                                .withNextPiece(IDX_I)
                                .withTimeline("X..")
                                .withExpectimaxDepth(2)
                                .withAggression("aggro")
                                .build();
  int rot = -1, xOff = 0, yOff = 0;
  parseMoveTriple(runRequest(GET_MOVE, getMovePipe), rot, xOff, yOff);
  CHECK(rot == 1);
  CHECK(xOff == 4);
}

TEST_CASE("preparePrecomputeState keeps all initial placements without prefix deduplication") {
  // At reactionTime = 18 with full DAS (16) on an 8-high Tetris-ready right-well board,
  // vertical I at col 8 (relRot=1, relX=3) and vertical I at col 9 (relRot=1, relX=4, Tetris)
  // share the 19-char pre-reaction prefix "_IrrrrrRrrrrrRrrrrr" (the 4th 'R' into col 9 lands
  // on frame 18). Both initial placements remain in state.phantoms (ordered by fewest inputs),
  // and collapseAndFormatPrecompute selects the col-9 Tetris as Default because the majority
  // of next pieces take the Tetris.
  const std::string board = makeWellBoard(8, 8, 9);
  std::string dasEquivalent = getDasEquivalentInputTimeline("X..");
  PieceRangeContext contexts[4] = {
      getPieceRangeContext(dasEquivalent.c_str(), 1, /* gravityDoubled= */ true),
      getPieceRangeContext(dasEquivalent.c_str(), 1, /* gravityDoubled= */ false),
      getPieceRangeContext(dasEquivalent.c_str(), 2, /* gravityDoubled= */ false),
      getPieceRangeContext(dasEquivalent.c_str(), 3, /* gravityDoubled= */ false),
  };
  BackupProbe probe = probeStateFrom(board, 18, 20, dasEquivalent, "aggro");
  PrecomputeState state = preparePrecomputeState(
      probe.gameState, &PIECE_LIST[IDX_I], "X..", /* dasCharge= */ 16, /* reactionTime= */ 18,
      /* pruningBreadth= */ 20, /* playoutCount= */ 0, /* playoutLength= */ 0, &probe.evalContext,
      contexts);

  int sawCol8Idx = -1;
  int sawCol9TetrisIdx = -1;
  for (int idx = 0; idx < static_cast<int>(state.phantoms.size()); idx++) {
    const PrecomputePhantom &phantom = state.phantoms[idx];
    if (phantom.inputSequence == "_IrrrrrRrrrrrRrrrrr" && phantom.initial.rot == 1) {
      if (phantom.initial.x == 6) {
        sawCol8Idx = idx;
      } else if (phantom.initial.x == 7 && phantom.initial.numLinesCleared == 4) {
        sawCol9TetrisIdx = idx;
      }
    }
  }
  CHECK(sawCol8Idx != -1);
  CHECK(sawCol9TetrisIdx != -1);
  CHECK(sawCol8Idx < sawCol9TetrisIdx);

  const std::string response = collapseAndFormatPrecompute(
      state, probe.gameState.board, &PIECE_LIST[IDX_I], 18, 20, SHOULD_PUSHDOWN);
  CHECK(response.rfind("Default:1,4,", 0) == 0);
}

TEST_CASE("tournament transposition check prevents deferred I -> I from beating immediate Tetris") {
  // Regression pin from live gameplay: fastEval ranks (Tetris, col 0) ahead of (Tetris, col 7),
  // whereas 8-ply playouts prefer the (Tetris + col 7) board. Without reconciling transposed
  // post-2-piece states at publish time, Round 3 could lock the Tetris candidate onto (Tetris,
  // col 0) while the col-7 candidate deepened (col 7, Tetris) and outscored it. Reconciling
  // sampled resultingStates at publish time gives (Tetris, col 7) the deeper (col 7, Tetris)
  // estimate plus its higher immediateReward.
  const std::string board = "00000000000000000000000000000000000000000000000000"
                            "00000000000000000000000000000000000000000000000000"
                            "00000000000000000000000001000011001110001111111000"
                            "11111110001111111110111111111011111111101111111110";
  REQUIRE(board.size() == 200);

  auto checkITakesTetris = [&](const std::string &out) {
    size_t defEnd = out.find('\n');
    REQUIRE(defEnd != std::string::npos);
    std::string defLine = out.substr(0, defEnd);
    size_t iPos = out.find("\nI:");
    REQUIRE(iPos != std::string::npos);
    size_t iEnd = out.find('\n', iPos + 1);
    std::string iLine = out.substr(iPos + 1, iEnd - (iPos + 1));
    const std::string &effectiveILine = (iLine == "I:continue") ? defLine : iLine;
    CHECK(effectiveILine.find("|19|110|16") != std::string::npos);
  };

  // Fixed-budget tournament (deep enough that col 7 beats col 0 on playouts)
  std::string fixedPipe = InputBuilder()
                              .withBoard1(board)
                              .withLevel(19)
                              .withLines(106)
                              .withCurPiece(IDX_I)
                              .withNextPiece(-1)
                              .withTimeline("X..")
                              .withExpectimaxDepth(2)
                              .withAggression("aggro")
                              .withDasCharge(16)
                              .build()
                          + "18|";
  checkITakesTetris(runRequest(PRECOMPUTE, fixedPipe));

  // Timed search at the live server's calibrated 7-thread rate
  std::string timedPipe = InputBuilder()
                              .withBoard1(board)
                              .withLevel(19)
                              .withLines(106)
                              .withCurPiece(IDX_I)
                              .withNextPiece(-1)
                              .withTimeline("X..")
                              .withExpectimaxDepth(4)
                              .withTimeBudgetMs(344)
                              .withAggression("aggro")
                              .withDasCharge(16)
                              .build()
                          + "18|";
  EngineTimingContext timing;
  timing.hasRequestReceived = true;
  timing.requestReceived = std::chrono::steady_clock::now();
  timing.calibratedMovesPerMs7T = 123.0;
  checkITakesTetris(mainProcess(timedPipe.c_str(), PRECOMPUTE, &timing));
}

TEST_CASE("tiered tournament Round 1 rescues top-eval candidate with deceptive cont#0") {
  // Regression test for 2-ply tiered Round 1: on this level 19 hyper board with J (lines=85,
  // das=15) and next=S, 1|4|11 ([1,1,12]) is a top-eval candidate whose eval-best cont#0 creates
  // a central chasm. Tiered R1 screens extra continuations for top-eval candidates so 1|4|11
  // survives Cut 1 and beats 1|7|11 ([1,4,12]) in the deep lookup. (Tested directly on the 2-ply
  // DAS tournament path rather than PRECOMPUTE rt=60, which takes the 1-ply no-next-box path.)
  std::string board = std::string(130, '0')
                      + "1000000100"
                        "1000011110"
                        "1100111110"
                        "1101111111"
                        "1111111110"
                        "1111111110"
                        "1111111110";
  REQUIRE(board.size() == 200);
  std::string pipe = InputBuilder()
                         .withBoard1(board)
                         .withLevel(19)
                         .withLines(85)
                         .withCurPiece(IDX_J)
                         .withNextPiece(IDX_S)
                         .withTimeline("X.....")
                         .withExpectimaxDepth(2)
                         .withAggression("hyper")
                         .withDasCharge(15)
                         .build();
  std::string output = runRequest(GET_LOCK_VALUE_LOOKUP_DAS, pipe);
  size_t sep1 = output.find(",\n");
  size_t sep2 = output.find(",\n", sep1 + 1);
  REQUIRE(sep1 != std::string::npos);
  REQUIRE(sep2 != std::string::npos);
  std::string deepValues = output.substr(sep2 + 2, output.size() - sep2 - 3);
  CHECK(lookupMapValue(deepValues, "1|4|11") > lookupMapValue(deepValues, "1|7|11"));
}

TEST_CASE("runDebugGroundTruth validates arguments and compares placements across 7 pieces") {
  std::string board = makeFlatBoard(4);
  std::string pipe = InputBuilder()
                         .withBoard1(board)
                         .withLevel(18)
                         .withLines(0)
                         .withCurPiece(IDX_L)
                         .withNextPiece(-1)
                         .withTimeline("X..")
                         .withExpectimaxDepth(2)
                         .withAggression("safe")
                         .withDasCharge(16)
                         .build()
                     + "18|";

  // Validation errors
  CHECK(debug_gt::runDebugGroundTruth(pipe, {}, -1, 5).rfind("Error:", 0) == 0);
  CHECK(debug_gt::runDebugGroundTruth(pipe, {}, 50000, 5).rfind("Error:", 0) == 0);
  CHECK(debug_gt::runDebugGroundTruth(pipe, {}, 10, 0).rfind("Error:", 0) == 0);
  CHECK(debug_gt::runDebugGroundTruth(pipe, {"a", "b", "c", "d", "e", "f", "g"}, 10, 5)
            .rfind("Error:", 0)
        == 0);
  CHECK(debug_gt::runDebugGroundTruth("bad_pipe", {}, 10, 5).rfind("Error:", 0) == 0);

  // Valid eval-only + playout runs
  std::string json = debug_gt::runDebugGroundTruth(pipe, {}, /* playoutCount= */ 20,
                                                   /* maxConts= */ 3);
  REQUIRE(json.rfind("Error:", 0) != 0);
  CHECK(json.find("\"aiMode\":\"STANDARD\"") != std::string::npos);
  CHECK(json.find("\"playoutCount\":20") != std::string::npos);
  CHECK(json.find("\"reachablePlacements\":[") != std::string::npos);
  CHECK(json.find("\"candidates\":[") != std::string::npos);
  CHECK(json.find("\"weightedAvg\":") != std::string::npos);
  CHECK(json.find("\"bestContEvalRank\":") != std::string::npos);
  for (const char *p : {"\"I\":", "\"O\":", "\"L\":", "\"J\":", "\"T\":", "\"S\":", "\"Z\":"}) {
    CHECK(json.find(p) != std::string::npos);
  }

  // Unreachable key is reported cleanly rather than crashing.
  std::string unreachableJson =
      debug_gt::runDebugGroundTruth(pipe, {"9|9|9"}, /* playoutCount= */ 0, /* maxConts= */ 3);
  CHECK(unreachableJson.find("\"key\":\"9|9|9\",\"reachable\":false") != std::string::npos);

  // 1-ply NNB ground truth mode.
  std::string nnbJson = debug_gt::runDebugGroundTruth(pipe, {}, /* playoutCount= */ 20,
                                                      /* maxConts= */ 3, /* noNextBox= */ true);
  REQUIRE(nnbJson.rfind("Error:", 0) != 0);
  CHECK(nnbJson.find("\"isNoNextBox\":true") != std::string::npos);
  CHECK(nnbJson.find("\"avgDasPenalty\":") != std::string::npos);
  CHECK(nnbJson.find("\"bestCont\":\"none\"") == std::string::npos);
  CHECK(nnbJson.find("\"bestContTuck\":\"") != std::string::npos);
  // Verify ply-1 fastEval does not double-count firstMoveReward when ply 1 clears lines.
  std::string wellPipe = InputBuilder()
                             .withBoard1(makeWellBoard(4, 4, 9))
                             .withLevel(18)
                             .withLines(0)
                             .withCurPiece(IDX_I)
                             .withNextPiece(-1)
                             .withTimeline("X.X.X.X.X.X.X.X.")
                             .withExpectimaxDepth(0)
                             .withAggression("safe")
                             .withDasCharge(-1)
                             .build()
                         + "0|";
  std::string wellGtJson = debug_gt::runDebugGroundTruth(wellPipe, {},
                                                         /* playoutCount= */ 0, /* maxConts= */ 1,
                                                         /* noNextBox= */ true);
  REQUIRE(wellGtJson.rfind("Error:", 0) != 0);
  // Candidate 0 is the well-fill Tetris (+4 lines). In eval-only NNB mode, fastEval (summary)
  // and weightedAvg (b.firstMoveEval) must match (no double-counting firstMoveReward).
  size_t candsPos = wellGtJson.find("\"candidates\":[");
  REQUIRE(candsPos != std::string::npos);
  size_t fePos = wellGtJson.find("\"fastEval\":", candsPos);
  size_t waPos = wellGtJson.find("\"weightedAvg\":", candsPos);
  REQUIRE(fePos != std::string::npos);
  REQUIRE(waPos != std::string::npos);
  CHECK(wellGtJson.find("\"linesCleared\":4", candsPos) < waPos);
  std::string feVal = wellGtJson.substr(fePos + 11, wellGtJson.find(',', fePos) - (fePos + 11));
  std::string waVal = wellGtJson.substr(waPos + 14, wellGtJson.find(',', waPos) - (waPos + 14));
  CHECK(feVal == waVal);
}

TEST_CASE("runDebugPrecompute returns ranked phantom collapse breakdown matching winner") {
  std::string board = makeFlatBoard(4);
  std::string pipe = InputBuilder()
                         .withBoard1(board)
                         .withLevel(19)
                         .withLines(0)
                         .withCurPiece(IDX_L)
                         .withNextPiece(-1)
                         .withTimeline("X..")
                         .withExpectimaxDepth(0)
                         .withAggression("safe")
                         .withDasCharge(16)
                         .build()
                     + "18|";

  // Validation errors
  CHECK(debug_pre::runDebugPrecompute("bad_pipe").rfind("Error:", 0) == 0);

  std::string json = debug_pre::runDebugPrecompute(pipe);
  REQUIRE(json.rfind("Error:", 0) != 0);
  CHECK(json.find("\"aiMode\":\"STANDARD\"") != std::string::npos);
  CHECK(json.find("\"useDas\":true") != std::string::npos);
  CHECK(json.find("\"reactionTime\":18") != std::string::npos);
  CHECK(json.find("\"isWinner\":true") != std::string::npos);
  CHECK(json.find("\"weightedAvg\":") != std::string::npos);
  CHECK(json.find("\"rawLockValue\":") != std::string::npos);
  CHECK(json.find("\"dasPenalty\":") != std::string::npos);
  CHECK(json.find("\"inputCost\":") != std::string::npos);

  // Winner's response matches standard runRequest(PRECOMPUTE, pipe) exactly.
  std::string expectedResponse = runRequest(PRECOMPUTE, pipe);
  CHECK(json.find("\"response\":\"" + debug_gt::jsonEscape(expectedResponse) + "\"")
        != std::string::npos);
}

TEST_CASE("runDebugTournament traces R1/Cut1/R2/Cut2/R3 and validates inputs") {
  std::string board = makeFlatBoard(4);
  std::string tmtPipe = InputBuilder()
                            .withBoard1(board)
                            .withLevel(19)
                            .withLines(0)
                            .withCurPiece(IDX_L)
                            .withNextPiece(-1)
                            .withTimeline("X..")
                            .withExpectimaxDepth(2)
                            .withTimeBudgetMs(150)
                            .withAggression("safe")
                            .withDasCharge(16)
                            .build()
                        + "18|";
  std::string fixedPipe = InputBuilder()
                              .withBoard1(board)
                              .withLevel(19)
                              .withLines(0)
                              .withCurPiece(IDX_L)
                              .withNextPiece(-1)
                              .withTimeline("X..")
                              .withExpectimaxDepth(2)
                              .withAggression("safe")
                              .withDasCharge(16)
                              .build()
                          + "18|";

  // Validation checks (-1 is NEXT_PIECE_NNB; -2 and 7 are out of range)
  CHECK(debug_tmt::parseNextPieceArg("NNB") == debug_tmt::NEXT_PIECE_NNB);
  CHECK(debug_tmt::parseNextPieceArg("-1") == debug_tmt::NEXT_PIECE_NNB);
  CHECK(debug_tmt::parseNextPieceArg("X") == debug_tmt::NEXT_PIECE_INVALID);
  CHECK(debug_tmt::runDebugTournament(tmtPipe, debug_tmt::NEXT_PIECE_INVALID).rfind("Error:", 0)
        == 0);
  CHECK(debug_tmt::runDebugTournament(tmtPipe, 7).rfind("Error:", 0) == 0);
  CHECK(debug_tmt::runDebugTournament(fixedPipe, IDX_J).rfind("Error:", 0) == 0);
  CHECK(debug_tmt::runDebugTournament("bad_pipe", IDX_J).rfind("Error:", 0) == 0);

  // Valid 2-ply tournament trace
  std::string json = debug_tmt::runDebugTournament(tmtPipe, IDX_J);
  REQUIRE(json.rfind("Error:", 0) != 0);
  CHECK(json.find("\"isNoNextBox\":false") != std::string::npos);
  CHECK(json.find("\"nextPiece\":\"J\"") != std::string::npos);
  CHECK(json.find("\"usedEvalOnlyFallback\":false") != std::string::npos);
  CHECK(json.find("\"survivorsCut1\":") != std::string::npos);
  CHECK(json.find("\"finalistsCut2\":") != std::string::npos);
  CHECK(json.find("\"publishedScore\":") != std::string::npos);
  CHECK(json.find("\"conts\":[") != std::string::npos);
  CHECK(json.find("\"isR3Cont\":true") != std::string::npos);

  // Valid 1-ply NNB tournament trace
  std::string nnbJson = debug_tmt::runDebugTournament(tmtPipe, debug_tmt::NEXT_PIECE_NNB);
  REQUIRE(nnbJson.rfind("Error:", 0) != 0);
  CHECK(nnbJson.find("\"isNoNextBox\":true") != std::string::npos);
  CHECK(nnbJson.find("\"nextPiece\":\"NNB\"") != std::string::npos);
  CHECK(nnbJson.find("\"useTieredR1\":false") != std::string::npos);
  CHECK(nnbJson.find("\"contKey\":\"none\"") != std::string::npos);
  CHECK(nnbJson.find("\"isR3Cont\":true") != std::string::npos);
}

TEST_CASE("runDebugPlayoutCompare matches getPlayoutScore exactly and decomposes deltas") {
  // Level-19 right-well board with a col-0 step where J [1,2,11] (overhang) and J [1,-4,14]
  // (left wall) both answer Z with [1,-3,13]: verifies exact parity with getPlayoutScore plus
  // score-delta, behavioral, depth-curve, and trace fields in both 2-ply and 1-ply NNB modes.
  const std::string board = "00000000000000000000000000000000000000000000000000"
                            "00000000000000000000000000000000000000000000000000"
                            "00000000000000000000000000000000000010000001001000"
                            "00111011001111111110111111111011111111101111111110";
  REQUIRE(board.size() == 200);
  std::string pipe = InputBuilder()
                         .withBoard1(board)
                         .withLevel(19)
                         .withLines(10)
                         .withCurPiece(IDX_J)
                         .withNextPiece(-1)
                         .withTimeline("X.....")
                         .withExpectimaxDepth(3)
                         .withTimeBudgetMs(300)
                         .withAggression("aggro")
                         .withDasCharge(15)
                         .build()
                     + "0|";

  // Validation error checks
  CHECK(debug_pc::runDebugPlayoutCompare(pipe, debug_tmt::NEXT_PIECE_INVALID, "1|5|10;1|0|12",
                                         "1|-1|13;1|0|12", 20)
            .rfind("Error:", 0)
        == 0);
  CHECK(debug_pc::runDebugPlayoutCompare(pipe, IDX_Z, "badpair", "1|-1|13;1|0|12", 20)
            .rfind("Error:", 0)
        == 0);
  CHECK(debug_pc::runDebugPlayoutCompare(pipe, IDX_Z, "1|5|10;1|0|12", "1|-1|13;1|0|12", 0)
            .rfind("Error:", 0)
        == 0);
  CHECK(debug_pc::runDebugPlayoutCompare(pipe, IDX_Z, "1|5|10;1|0|12", "1|-1|13;1|0|12",
                                         CANONICAL_SEQUENCE_BATCH_SIZE + 1)
            .rfind("Error:", 0)
        == 0);
  CHECK(debug_pc::runDebugPlayoutCompare(pipe, IDX_Z, "1|5|10;1|0|12", "1|-1|13;1|0|12", 20,
                                         /* filterFirstPieceIdx= */ IDX_I)
            .rfind("Error:", 0)
        == 0);
  CHECK(debug_pc::runDebugPlayoutCompare(pipe, debug_tmt::NEXT_PIECE_NNB, "1|5|10", "1|-1|13", 20,
                                         /* filterFirstPieceIdx= */ 7)
            .rfind("Error:", 0)
        == 0);
  CHECK(debug_pc::runDebugPlayoutCompare(pipe, debug_tmt::NEXT_PIECE_NNB, "1|5|10;1|0|12",
                                         "1|-1|13", 20)
            .rfind("Error:", 0)
        == 0);
  // Unreachable placement/pair returns an explicit error
  CHECK(debug_pc::runDebugPlayoutCompare(pipe, debug_tmt::NEXT_PIECE_NNB, "0|9|19", "1|-1|13", 10)
            .rfind("Error:", 0)
        == 0);
  CHECK(debug_pc::runDebugPlayoutCompare(pipe, IDX_Z, "0|9|19;1|0|12", "1|-1|13;1|0|12", 10)
            .rfind("Error:", 0)
        == 0);

  std::string json =
      debug_pc::runDebugPlayoutCompare(pipe, IDX_Z, "1|5|10;1|0|12", "1|-1|13;1|0|12", 50);
  REQUIRE(json.rfind("Error:", 0) != 0);
  CHECK(json.find("\"sideA\":{") != std::string::npos);
  CHECK(json.find("\"sideB\":{") != std::string::npos);
  CHECK(json.find("\"depth0Eval\":") != std::string::npos);
  CHECK(json.find("\"winsA\":") != std::string::npos);
  CHECK(json.find("\"leafTermDeltas\":[") != std::string::npos);
  CHECK(json.find("\"depthCurve\":[") != std::string::npos);
  CHECK(json.find("\"traces\":[") != std::string::npos);
  CHECK(json.find("\"quantiles\":{") != std::string::npos);

  // Verify exact parity with getPlayoutScore on depth 8, N=50 for both sideA and sideB
  debug_gt::ParsedDebugPipe parsed;
  std::string parseErr;
  REQUIRE(debug_gt::parseDebugPipe(pipe, parsed, parseErr));
  const std::string eqTl = getDasEquivalentInputTimeline(parsed.inputFrameTimeline.c_str());
  const PieceRangeContext contexts[4] = {
      getPieceRangeContext(eqTl.c_str(), 1, true),
      getPieceRangeContext(eqTl.c_str(), 1, false),
      getPieceRangeContext(eqTl.c_str(), 2, false),
      getPieceRangeContext(eqTl.c_str(), 3, false),
  };
  const EvalContext ctx = getEvalContext(parsed.gameState, contexts, false, parsed.aggressionLevel);
  std::vector<Possibility> poss;
  searchDepth2(parsed.gameState, parsed.curPiece, &PIECE_LIST[IDX_Z], parsed.dasCharge, 15,
               parsed.inputFrameTimeline.c_str(), &ctx, poss);
  const Possibility *pA = nullptr;
  const Possibility *pB = nullptr;
  for (const Possibility &p : poss) {
    if (encodeLockPosition(p.firstPlacement) == "1|5|10"
        && encodeLockPosition(p.secondPlacement) == "1|0|12") {
      pA = &p;
    }
    if (encodeLockPosition(p.firstPlacement) == "1|-1|13"
        && encodeLockPosition(p.secondPlacement) == "1|0|12") {
      pB = &p;
    }
  }
  REQUIRE(pA != nullptr);
  REQUIRE(pB != nullptr);
  const float expectedA = pA->immediateReward
                          + getPlayoutScore(pA->resultingState, 50, parsed.playoutLength, contexts,
                                            IDX_Z, AGGRO, ctx.aiMode, nullptr);
  const float expectedB = pB->immediateReward
                          + getPlayoutScore(pB->resultingState, 50, parsed.playoutLength, contexts,
                                            IDX_Z, AGGRO, ctx.aiMode, nullptr);
  const size_t sideAPos = json.find("\"sideA\":");
  const size_t sideBPos = json.find("\"sideB\":");
  REQUIRE(sideAPos != std::string::npos);
  REQUIRE(sideBPos != std::string::npos);
  const std::string sideASlice = json.substr(sideAPos, sideBPos - sideAPos);
  const std::string sideBSlice = json.substr(sideBPos, json.find("\"meanDiff\":") - sideBPos);
  char expectedBuf[32];
  snprintf(expectedBuf, sizeof(expectedBuf), "\"mean\":%.2f", expectedA);
  CHECK(sideASlice.find(expectedBuf) != std::string::npos);
  snprintf(expectedBuf, sizeof(expectedBuf), "\"mean\":%.2f", expectedB);
  CHECK(sideBSlice.find(expectedBuf) != std::string::npos);

  // 1-ply NNB mode: exact parity with getPlayoutScore(..., curPiece=IDX_J) + first-piece filter
  std::string nnbJson =
      debug_pc::runDebugPlayoutCompare(pipe, debug_tmt::NEXT_PIECE_NNB, "1|5|10", "1|-1|13", 50);
  REQUIRE(nnbJson.rfind("Error:", 0) != 0);
  CHECK(nnbJson.find("\"isNoNextBox\":true") != std::string::npos);
  CHECK(nnbJson.find("\"nextPiece\":\"NNB\"") != std::string::npos);
  CHECK(nnbJson.find("\"filterFirstPiece\":null") != std::string::npos);
  CHECK(nnbJson.find("\"ply1 immediateReward\"") != std::string::npos);
  CHECK(nnbJson.find("\"secondRel\":null") != std::string::npos);

  const FirstMoveSearchResult firstMoves = buildFirstMoveBranches(
      parsed.gameState, parsed.curPiece, parsed.dasCharge, parsed.inputFrameTimeline.c_str(), &ctx);
  const FirstMoveBranch *bA = nullptr;
  for (const FirstMoveBranch &b : firstMoves.branches) {
    if (encodeLockPosition({b.firstPlacement.x, b.firstPlacement.y, b.firstPlacement.rotationIndex})
        == "1|5|10") {
      bA = &b;
      break;
    }
  }
  REQUIRE(bA != nullptr);
  const float expectedNnbA = bA->firstMoveReward
                             + getPlayoutScore(bA->afterFirstMove, 50, parsed.playoutLength,
                                               contexts, IDX_J, AGGRO, ctx.aiMode, nullptr);
  const size_t nnbAPos = nnbJson.find("\"sideA\":");
  const size_t nnbBPos = nnbJson.find("\"sideB\":");
  REQUIRE(nnbAPos != std::string::npos);
  REQUIRE(nnbBPos != std::string::npos);
  snprintf(expectedBuf, sizeof(expectedBuf), "\"mean\":%.2f", expectedNnbA);
  CHECK(nnbJson.substr(nnbAPos, nnbBPos - nnbAPos).find(expectedBuf) != std::string::npos);

  std::string nnbFilteredJson = debug_pc::runDebugPlayoutCompare(
      pipe, debug_tmt::NEXT_PIECE_NNB, "1|5|10", "1|-1|13", 25, /* filterFirstPieceIdx= */ IDX_Z);
  REQUIRE(nnbFilteredJson.rfind("Error:", 0) != 0);
  CHECK(nnbFilteredJson.find("\"filterFirstPiece\":\"Z\"") != std::string::npos);
  CHECK(nnbFilteredJson.find("\"playoutCount\":25") != std::string::npos);

  // Pin 1-ply NNB depth0Eval on a ply-1 Tetris (must NOT double-count firstMoveReward).
  std::string wellPipe = InputBuilder()
                             .withBoard1(makeWellBoard(4, 4, 9))
                             .withLevel(18)
                             .withLines(0)
                             .withCurPiece(IDX_I)
                             .withNextPiece(-1)
                             .withTimeline("X.X.X.X.X.X.X.X.")
                             .withExpectimaxDepth(1)
                             .withAggression("safe")
                             .withDasCharge(-1)
                             .build()
                         + "0|";
  debug_gt::ParsedDebugPipe wellParsed;
  REQUIRE(debug_gt::parseDebugPipe(wellPipe, wellParsed, parseErr));
  const PieceRangeContext wellCtxs[4] = {
      getPieceRangeContext("X.X.X.X.X.X.X.X.", 1, true),
      getPieceRangeContext("X.X.X.X.X.X.X.X.", 1, false),
      getPieceRangeContext("X.X.X.X.X.X.X.X.", 2, false),
      getPieceRangeContext("X.X.X.X.X.X.X.X.", 3, false),
  };
  const EvalContext wellEvalCtx = getEvalContext(wellParsed.gameState, wellCtxs, false, SAFE);
  const FirstMoveSearchResult wellFirst = buildFirstMoveBranches(
      wellParsed.gameState, wellParsed.curPiece, -1, "X.X.X.X.X.X.X.X.", &wellEvalCtx, wellCtxs,
      /* hasNextBox= */ false, /* forceLegacyFastEval= */ true);
  const FirstMoveBranch *tetrisBranch = nullptr;
  const FirstMoveBranch *altBranch = nullptr;
  for (const FirstMoveBranch &b : wellFirst.branches) {
    if (b.afterFirstMove.lines == 4) {
      tetrisBranch = &b;
    } else if (altBranch == nullptr) {
      altBranch = &b;
    }
  }
  REQUIRE(tetrisBranch != nullptr);
  REQUIRE(altBranch != nullptr);
  REQUIRE(tetrisBranch->firstMoveReward > 1.0f);
  const std::string tetrisKey =
      encodeLockPosition({tetrisBranch->firstPlacement.x, tetrisBranch->firstPlacement.y,
                          tetrisBranch->firstPlacement.rotationIndex});
  const std::string altKey =
      encodeLockPosition({altBranch->firstPlacement.x, altBranch->firstPlacement.y,
                          altBranch->firstPlacement.rotationIndex});
  std::string wellCompareJson =
      debug_pc::runDebugPlayoutCompare(wellPipe, debug_tmt::NEXT_PIECE_NNB, tetrisKey, altKey, 5);
  REQUIRE(wellCompareJson.rfind("Error:", 0) != 0);
  snprintf(expectedBuf, sizeof(expectedBuf), "\"depth0Eval\":%.2f", tetrisBranch->firstMoveEval);
  const size_t wAPos = wellCompareJson.find("\"sideA\":");
  const size_t wBPos = wellCompareJson.find("\"sideB\":");
  REQUIRE(wAPos != std::string::npos);
  REQUIRE(wBPos != std::string::npos);
  CHECK(wellCompareJson.substr(wAPos, wBPos - wAPos).find(expectedBuf) != std::string::npos);
}

// --- PRECOMPUTE_JSON ------------------------------------------------------

TEST_CASE("PRECOMPUTE_JSON shares PRECOMPUTE pipe validation") {
  auto base = InputBuilder()
                  .withBoard1(makeFlatBoard(4))
                  .withLevel(18)
                  .withLines(0)
                  .withCurPiece(IDX_O)
                  .withNextPiece(-1)
                  .withTimeline("X...")
                  .withExpectimaxDepth(1)
                  .withStageBreadths("4")
                  .withAggression("safe")
                  .withDasCharge(-1)
                  .build()
              + "5|";
  std::string tenField = base.substr(0, base.size() - 2);
  CHECK(runRequest(PRECOMPUTE_JSON, tenField) == runRequest(PRECOMPUTE, tenField));

  std::string junk = tenField + "junk|";
  CHECK(runRequest(PRECOMPUTE_JSON, junk) == runRequest(PRECOMPUTE, junk));

  std::string over = tenField + "61|";
  CHECK(runRequest(PRECOMPUTE_JSON, over) == runRequest(PRECOMPUTE, over));
}

TEST_CASE("PRECOMPUTE_JSON returns noLegalMoves JSON preserving reactionTime and useDas") {
  auto dasToppedOut = InputBuilder()
                          .withBoard1(makeFlatBoard(20))
                          .withLevel(18)
                          .withLines(0)
                          .withCurPiece(IDX_I)
                          .withNextPiece(-1)
                          .withTimeline("X.....")
                          .withExpectimaxDepth(1)
                          .withStageBreadths("4")
                          .withAggression("safe")
                          .withDasCharge(16)
                          .build()
                      + "18|";
  CHECK(runRequest(PRECOMPUTE_JSON, dasToppedOut)
        == "{\"noLegalMoves\":true,\"reactionTime\":18,\"useDas\":true,"
           "\"usedNoNextBoxPath\":false,\"useTeqUnits\":true,\"totalPhantoms\":0,"
           "\"bestNoAdj\":null,\"phantoms\":[]}");

  auto tapToppedOut = InputBuilder()
                          .withBoard1(makeFlatBoard(20))
                          .withLevel(18)
                          .withLines(0)
                          .withCurPiece(IDX_I)
                          .withNextPiece(-1)
                          .withTimeline("X...")
                          .withExpectimaxDepth(1)
                          .withStageBreadths("4")
                          .withAggression("safe")
                          .withDasCharge(-1)
                          .build()
                      + "12|";
  CHECK(runRequest(PRECOMPUTE_JSON, tapToppedOut)
        == "{\"noLegalMoves\":true,\"reactionTime\":12,\"useDas\":false,"
           "\"usedNoNextBoxPath\":false,\"useTeqUnits\":true,\"totalPhantoms\":0,"
           "\"bestNoAdj\":null,\"phantoms\":[]}");
}

TEST_CASE("PRECOMPUTE_JSON covers tap, DAS, RT=0, RT=18, RT=60 and matches PRECOMPUTE winner") {
  auto assertNoInvalidTokens = [](const std::string &json) {
    REQUIRE(json.size() >= 2);
    CHECK(json.front() == '{');
    CHECK(json.back() == '}');
    CHECK(json.find("NaN") == std::string::npos);
    CHECK(json.find("nan") == std::string::npos);
    CHECK(json.find("Infinity") == std::string::npos);
    CHECK(json.find("inf") == std::string::npos);
  };

  auto checkWinnerParity = [&](const std::string &pipe, const Piece *curPiece, bool expectDas) {
    const std::string plain = runRequest(PRECOMPUTE, pipe);
    const std::string json = runRequest(PRECOMPUTE_JSON, pipe);
    assertNoInvalidTokens(json);
    CHECK(json.find("\"noLegalMoves\":false") != std::string::npos);
    CHECK(json.find(expectDas ? "\"useDas\":true" : "\"useDas\":false") != std::string::npos);

    // Winner must be first phantom in JSON.
    const size_t firstPhantomPos = json.find("\"phantoms\":[{");
    REQUIRE(firstPhantomPos != std::string::npos);
    const size_t secondPhantomPos = json.find("{\"phantomIndex\":", firstPhantomPos + 15);
    const std::string firstPhantom =
        secondPhantomPos == std::string::npos
            ? json.substr(firstPhantomPos)
            : json.substr(firstPhantomPos, secondPhantomPos - firstPhantomPos);
    CHECK(firstPhantom.find("\"isWinner\":true") != std::string::npos);
    CHECK(firstPhantom.find("\"midair\":{") != std::string::npos);
    CHECK(firstPhantom.find("\"frameIndex\":18") != std::string::npos);
    CHECK(firstPhantom.find("\"inputSequence\":\"") != std::string::npos);

    // Parse Default:relRot,relX,relY|... from plaintext PRECOMPUTE and verify default.key matches.
    const size_t defStart = plain.find("Default:");
    REQUIRE(defStart == 0);
    const size_t defBar = plain.find('|', 8);
    REQUIRE(defBar != std::string::npos);
    int relRot = 0, relX = 0, relY = 0;
    REQUIRE(sscanf(plain.substr(8, defBar - 8).c_str(), "%d,%d,%d", &relRot, &relX, &relY) == 3);
    char expectedDefKey[32];
    snprintf(expectedDefKey, sizeof(expectedDefKey), "\"default\":{\"key\":\"%d|%d|%d\"", relRot,
             INITIAL_X + relX, curPiece->initialY + relY);
    CHECK(firstPhantom.find(expectedDefKey) != std::string::npos);

    // Verify all 7 next pieces exist in byPiece with inputSequence and match plaintext non-continue
    // placements.
    static const char *PIECE_NAMES[7] = {"I", "O", "L", "J", "T", "S", "Z"};
    for (int p = 0; p < 7; p++) {
      const std::string pieceTag = std::string("\"") + PIECE_NAMES[p] + "\":{";
      const size_t pPos = firstPhantom.find(pieceTag);
      REQUIRE(pPos != std::string::npos);
      CHECK(firstPhantom.find("\"inputSequence\":\"", pPos) != std::string::npos);
      CHECK(firstPhantom.find("\"dasChargeAfter\":", pPos) != std::string::npos);
    }
  };

  SUBCASE("tap mode RT=18 matches PRECOMPUTE winner") {
    auto pipe = InputBuilder()
                    .withBoard1(makeWellBoard(4, 4, 9))
                    .withLevel(18)
                    .withLines(0)
                    .withCurPiece(IDX_T)
                    .withNextPiece(-1)
                    .withTimeline("X.X.X.X.X.X.X.X.")
                    .withExpectimaxDepth(1)
                    .withStageBreadths("8")
                    .withAggression("safe")
                    .withDasCharge(-1)
                    .build()
                + "18|";
    checkWinnerParity(pipe, &PIECE_LIST[IDX_T], /* expectDas= */ false);
  }

  SUBCASE("DAS mode RT=18 matches PRECOMPUTE winner and includes DAS input strings") {
    auto pipe = InputBuilder()
                    .withBoard1(makeWellBoard(4, 4, 9))
                    .withLevel(18)
                    .withLines(0)
                    .withCurPiece(IDX_J)
                    .withNextPiece(-1)
                    .withTimeline("X.....")
                    .withExpectimaxDepth(1)
                    .withStageBreadths("8")
                    .withAggression("safe")
                    .withDasCharge(16)
                    .build()
                + "18|";
    checkWinnerParity(pipe, &PIECE_LIST[IDX_J], /* expectDas= */ true);
  }

  SUBCASE("RT=0 emits null midair/default/noAdjWeightedAvg and 1 phantom") {
    auto pipe = InputBuilder()
                    .withBoard1(makeFlatBoard(4))
                    .withLevel(18)
                    .withLines(0)
                    .withCurPiece(IDX_O)
                    .withNextPiece(-1)
                    .withTimeline("X.....")
                    .withExpectimaxDepth(1)
                    .withStageBreadths("8")
                    .withAggression("safe")
                    .withDasCharge(16)
                    .build()
                + "0|";
    const std::string json = runRequest(PRECOMPUTE_JSON, pipe);
    assertNoInvalidTokens(json);
    CHECK(json.find("\"noLegalMoves\":false") != std::string::npos);
    CHECK(json.find("\"reactionTime\":0") != std::string::npos);
    CHECK(json.find("\"totalPhantoms\":1") != std::string::npos);
    CHECK(json.find("\"bestNoAdj\":null") != std::string::npos);
    CHECK(json.find("\"isWinner\":true") != std::string::npos);
    CHECK(json.find("\"midair\":null") != std::string::npos);
    CHECK(json.find("\"default\":null") != std::string::npos);
    CHECK(json.find("\"noAdjWeightedAvg\":null") != std::string::npos);
  }

  SUBCASE("RT=60 on high stack locks early: usedNoNextBoxPath=true and midair=null") {
    auto pipe = InputBuilder()
                    .withBoard1(makeFlatBoard(14))
                    .withLevel(19)
                    .withLines(0)
                    .withCurPiece(IDX_O)
                    .withNextPiece(-1)
                    .withTimeline("X.....")
                    .withExpectimaxDepth(1)
                    .withStageBreadths("8")
                    .withAggression("safe")
                    .withDasCharge(16)
                    .build()
                + "60|";
    const std::string json = runRequest(PRECOMPUTE_JSON, pipe);
    assertNoInvalidTokens(json);
    CHECK(json.find("\"noLegalMoves\":false") != std::string::npos);
    CHECK(json.find("\"usedNoNextBoxPath\":true") != std::string::npos);
    CHECK(json.find("\"bestNoAdj\":{") != std::string::npos);
    CHECK(json.find("\"midair\":null") != std::string::npos);
    CHECK(json.find("\"midair\":{") == std::string::npos);
    CHECK(json.find("\"isContinue\":true") != std::string::npos);
    CHECK(json.find("\"inputSequence\":\"\"") != std::string::npos);
  }
}

TEST_CASE("formatPrecomputeJson drops NaN phantoms, deduplicates hovers, and keeps bestNoAdj") {
  const Piece *curPiece = &PIECE_LIST[IDX_T];
  PrecomputeState state;
  state.reactionTime = 18;
  state.useDAS = true;

  auto makePoss = [](int rot, int x, int y, const std::string &seq, int dasAfter) {
    PrecomputePossibility p{};
    p.rot = rot;
    p.x = x;
    p.y = y;
    p.relRot = rot;
    p.relX = x - INITIAL_X;
    p.relY = y - (-1);
    p.inputSequence = seq;
    p.tuckInput = '.';
    p.dasChargeAfter = dasAfter;
    p.numLinesCleared = 0;
    return p;
  };

  // Phantom 0: hover at (rot=0, x=2, y=5), highest noAdjWeightedAvg (20.0), lower post-adj (20.0).
  // Must be deduplicated out of phantoms[] by p1, yet selected as bestNoAdj!
  PrecomputePhantom p0;
  p0.hasInitialPlacement = true;
  p0.initial = makePoss(0, 2, 16, "_LlllllL..........", 15);
  p0.inputSequence = "_LlllllL...........";
  p0.hasAdjustmentState = true;
  p0.adjustmentCtx.existingRotation = 0;
  p0.adjustmentCtx.existingXOffset = -1; // x = 2
  p0.adjustmentCtx.existingYOffset = 6;  // y = -1 + 6 = 5
  p0.adjustmentCtx.framesAlreadyElapsed = 18;
  p0.adjustmentCtx.preAdjInputSequence = "_LlllllL...........";
  p0.adjustmentDasCharge = 15;
  p0.possibleAdjustments.push_back(makePoss(0, 2, 16, "...", 15));

  // Phantom 1: EXACT same hover at (rot=0, x=2, y=5), lower noAdjWeightedAvg (12.0), higher
  // post-adj weightedAvg (25.0) via an adjustment -> must win phantoms[] & dedupe p0 out of
  // phantoms[], while bestNoAdj still points to p0!
  PrecomputePhantom p1 = p0;
  p1.initial = makePoss(0, 1, 16, "_LlllllL...L......", 10);
  p1.possibleAdjustments.clear();
  p1.possibleAdjustments.push_back(makePoss(0, 1, 16, "L..", 10));
  p1.possibleAdjustments.push_back(makePoss(0, 0, 16, "L..", 10));

  // Phantom 2: distinct hover at (rot=1, x=4, y=5), score 15.0 -> must be kept!
  PrecomputePhantom p2;
  p2.hasInitialPlacement = true;
  p2.initial = makePoss(1, 4, 16, "_I.................", 16);
  p2.inputSequence = "_I.................";
  p2.hasAdjustmentState = true;
  p2.adjustmentCtx.existingRotation = 1;
  p2.adjustmentCtx.existingXOffset = 1; // x = 4
  p2.adjustmentCtx.existingYOffset = 6; // y = 5
  p2.adjustmentCtx.framesAlreadyElapsed = 18;
  p2.adjustmentCtx.preAdjInputSequence = "_I.................";
  p2.adjustmentDasCharge = 16;
  p2.possibleAdjustments.push_back(makePoss(1, 4, 16, "..", 16));

  // Phantom 3: locked before reactionTime with missing lock key -> NaN weightedAvg -> must drop!
  PrecomputePhantom p3;
  p3.hasInitialPlacement = true;
  p3.initial = makePoss(0, 5, 16, "RR..", 10);
  p3.hasAdjustmentState = false;

  state.phantoms.push_back(p0);
  state.phantoms.push_back(p1);
  state.phantoms.push_back(p2);
  state.phantoms.push_back(p3);

  for (int i = 0; i < 7; i++) {
    state.lockValues[i]["0|2|16"] = 20.0;
    state.lockValues[i]["0|1|16"] = 12.0;
    state.lockValues[i]["0|0|16"] = 25.0;
    state.lockValues[i]["1|4|16"] = 15.0;
    for (const char *k : {"0|2|16", "0|1|16", "0|0|16", "1|4|16"}) {
      state.partialPenalties[i][k] = 0.0;
      state.minPenalties[i][k] = 0.0;
    }
  }

  const std::string json = formatPrecomputeJson(state, curPiece);
  CHECK(json.find("NaN") == std::string::npos);
  CHECK(json.find("\"totalPhantoms\":2") != std::string::npos);

  const size_t bestNoAdjPos = json.find("\"bestNoAdj\":{");
  const size_t phantomsPos = json.find(",\"phantoms\":[");
  REQUIRE(bestNoAdjPos != std::string::npos);
  REQUIRE(phantomsPos != std::string::npos);
  const std::string bestNoAdjSlice = json.substr(bestNoAdjPos, phantomsPos - bestNoAdjPos);
  const std::string phantomsSlice = json.substr(phantomsPos);

  // bestNoAdj must pick Phantom 0 (noAdjWeightedAvg 20.0) even though it was deduped out of
  // phantoms[].
  CHECK(bestNoAdjSlice.find("\"phantomIndex\":0,\"isWinner\":false") != std::string::npos);
  CHECK(bestNoAdjSlice.find("\"noAdjWeightedAvg\":20.00") != std::string::npos);
  CHECK(bestNoAdjSlice.find("\"default\":{\"key\":\"0|2|16\"") != std::string::npos);

  // Phantom 1 (higher post-adj score at hover 0|2|5) is kept as winner; Phantom 0 is deduped away.
  CHECK(phantomsSlice.find("\"phantomIndex\":1,\"isWinner\":true") != std::string::npos);
  CHECK(phantomsSlice.find("\"phantomIndex\":0") == std::string::npos);
  // Phantom 2 (distinct hover 1|4|5) is kept second; Phantom 3 (NaN) is dropped.
  CHECK(phantomsSlice.find("\"phantomIndex\":2,\"isWinner\":false") != std::string::npos);
  CHECK(phantomsSlice.find("\"phantomIndex\":3") == std::string::npos);
  // Midair coordinates & input strings match adjustmentCtx.
  CHECK(
      phantomsSlice.find("\"midair\":{\"rot\":0,\"x\":2,\"y\":5,\"dasCharge\":15,\"frameIndex\":18,"
                         "\"inputSequence\":\"_LlllllL...........\"}")
      != std::string::npos);
  CHECK(phantomsSlice.find("\"default\":{\"key\":\"0|1|16\",\"rot\":0,\"x\":1,\"y\":16,"
                           "\"dasChargeAfter\":10,\"linesCleared\":0,"
                           "\"inputSequence\":\"_LlllllL...L......\"}")
        != std::string::npos);
  CHECK(phantomsSlice.find("\"inputSequence\":\"L..\"") != std::string::npos);
}

TEST_CASE("PRECOMPUTE_JSON supports optional timeBudgetMs") {
  auto pipe = InputBuilder()
                  .withBoard1(makeWellBoard(4, 4, 9))
                  .withLevel(18)
                  .withLines(0)
                  .withCurPiece(IDX_T)
                  .withNextPiece(-1)
                  .withTimeline("X.....")
                  .withExpectimaxDepth(3)
                  .withTimeBudgetMs(80)
                  .withAggression("safe")
                  .withDasCharge(16)
                  .build()
              + "18|";
  const std::string json = runRequest(PRECOMPUTE_JSON, pipe);
  CHECK(json.rfind("Error:", 0) != 0);
  CHECK(json.find("\"noLegalMoves\":false") != std::string::npos);
  CHECK(json.find("\"useTeqUnits\":true") != std::string::npos);
  CHECK(json.find("\"isWinner\":true") != std::string::npos);
  CHECK(json.find("NaN") == std::string::npos);
}

TEST_CASE("PRECOMPUTE_JSON emits useTeqUnits false in LINEOUT mode") {
  auto lineoutPipe = InputBuilder()
                         .withBoard1(makeFlatBoard(4))
                         .withLevel(29)
                         .withLines(230)
                         .withCurPiece(IDX_T)
                         .withNextPiece(-1)
                         .withTimeline("X.....")
                         .withExpectimaxDepth(0)
                         .withAggression("safe")
                         .withDasCharge(-1)
                         .build()
                     + "12|";
  const std::string json = runRequest(PRECOMPUTE_JSON, lineoutPipe);
  CHECK(json.rfind("Error:", 0) != 0);
  CHECK(json.find("\"noLegalMoves\":false") != std::string::npos);
  CHECK(json.find("\"useTeqUnits\":false") != std::string::npos);
  CHECK(json.find("\"survivalChance\":") == std::string::npos);
  CHECK(json.find("\"advantageTeq\":") == std::string::npos);
  CHECK(json.find("\"noAdjSurvivalChance\":") == std::string::npos);
  CHECK(json.find("\"noAdjAdvantageTeq\":") == std::string::npos);
}

TEST_CASE("PRECOMPUTE_JSON exposes calibrated S/A decomposition across tap, DAS, RT=0, NNB, d=0") {
  auto checkTeqJson = [](const std::string &pipe, bool expectNoAdjNull) {
    const std::string json = runRequest(PRECOMPUTE_JSON, pipe);
    REQUIRE(json.rfind("Error:", 0) != 0);
    CHECK(json.find("\"noLegalMoves\":false") != std::string::npos);
    CHECK(json.find("\"useTeqUnits\":true") != std::string::npos);
    CHECK(json.find("\"survivalChance\":") != std::string::npos);
    CHECK(json.find("\"advantageTeq\":") != std::string::npos);
    if (expectNoAdjNull) {
      CHECK(json.find("\"noAdjSurvivalChance\":null") != std::string::npos);
      CHECK(json.find("\"noAdjAdvantageTeq\":null") != std::string::npos);
    } else {
      CHECK(json.find("\"noAdjSurvivalChance\":") != std::string::npos);
      CHECK(json.find("\"noAdjSurvivalChance\":null") == std::string::npos);
      CHECK(json.find("\"noAdjAdvantageTeq\":") != std::string::npos);
      CHECK(json.find("\"noAdjAdvantageTeq\":null") == std::string::npos);
    }
    CHECK(json.find("NaN") == std::string::npos);
    CHECK(json.find("Infinity") == std::string::npos);
  };

  const std::string board = makeWellBoard(6, 4, 9);
  // Tap mode, RT=18, depth=1
  checkTeqJson(InputBuilder()
                       .withBoard1(board)
                       .withLevel(18)
                       .withLines(20)
                       .withCurPiece(IDX_T)
                       .withNextPiece(-1)
                       .withTimeline("X...")
                       .withExpectimaxDepth(1)
                       .withStageBreadths("4")
                       .withAggression("safe")
                       .withDasCharge(-1)
                       .build()
                   + "18|",
               /* expectNoAdjNull= */ false);
  // DAS mode, RT=18, depth=0 (verifies shallow DAS lockSA + penaltySA path)
  checkTeqJson(InputBuilder()
                       .withBoard1(board)
                       .withLevel(19)
                       .withLines(140)
                       .withCurPiece(IDX_J)
                       .withNextPiece(-1)
                       .withTimeline("X.....")
                       .withExpectimaxDepth(0)
                       .withAggression("aggro")
                       .withDasCharge(10)
                       .build()
                   + "18|",
               /* expectNoAdjNull= */ false);
  // DAS mode, RT=0 (noAdj fields must be null)
  checkTeqJson(InputBuilder()
                       .withBoard1(board)
                       .withLevel(18)
                       .withLines(0)
                       .withCurPiece(IDX_L)
                       .withNextPiece(-1)
                       .withTimeline("X.....")
                       .withExpectimaxDepth(1)
                       .withStageBreadths("4")
                       .withAggression("safe")
                       .withDasCharge(15)
                       .build()
                   + "0|",
               /* expectNoAdjNull= */ true);
  // DAS mode, RT=60 (1-ply NNB path with 7-piece DAS penaltySA maps)
  const std::string nnbRt60Pipe = InputBuilder()
                                      .withBoard1(board)
                                      .withLevel(19)
                                      .withLines(140)
                                      .withCurPiece(IDX_T)
                                      .withNextPiece(-1)
                                      .withTimeline("X.....")
                                      .withExpectimaxDepth(1)
                                      .withStageBreadths("4")
                                      .withAggression("aggro")
                                      .withDasCharge(12)
                                      .build()
                                  + "60|";
  checkTeqJson(nnbRt60Pipe, /* expectNoAdjNull= */ false);
  CHECK(runRequest(PRECOMPUTE_JSON, nnbRt60Pipe).find("\"usedNoNextBoxPath\":true")
        != std::string::npos);

  // Structural check on PrecomputeState & analyzePrecomputeCollapse for DAS mode:
  // verify DAS SA penalty maps match scalar penalty maps and phantom S/A averages reconcile.
  GameState gs{};
  gs.level = 19;
  gs.lines = 140;
  encodeBoard(board.c_str(), gs.board);
  getSurfaceArray(gs.board, gs.surfaceArray);
  auto holes = updateSurfaceAndHoles(gs.surfaceArray, gs.board, 9, false);
  gs.numTrueHoles = holes.first;
  gs.numPartialHoles = holes.second;
  const std::string eqTl = getDasEquivalentInputTimeline("X.....");
  const PieceRangeContext prc[4] = {
      getPieceRangeContext(eqTl.c_str(), 1, true),
      getPieceRangeContext(eqTl.c_str(), 1, false),
      getPieceRangeContext(eqTl.c_str(), 2, false),
      getPieceRangeContext(eqTl.c_str(), 3, false),
  };
  const EvalContext evalCtx = getEvalContext(gs, prc, false, AGGRO);
  const int breadths[MAX_EXPECTIMAX_DEPTH] = {4, 0, 0, 0};
  const SearchBudget budget = SearchBudget::fromFixedDepth(breadths, 1);
  const PrecomputeState state = preparePrecomputeState(
      gs, &PIECE_LIST[IDX_T], "X.....", /* dasCharge= */ 10, /* reactionTime= */ 18,
      /* pruningBreadth= */ 4, /* playoutCount= */ 0, /* playoutLength= */ 1, &evalCtx, prc,
      &budget);
  REQUIRE(state.useTeqUnits);
  REQUIRE(state.hasLeafSA);
  for (int i = 0; i < 7; ++i) {
    CHECK(state.lockSA[i].size() == state.lockValues[i].size());
    CHECK(!state.partialPenaltySA[i].empty());
    CHECK(!state.minPenaltySA[i].empty());
    for (const auto &kv : state.partialPenaltySA[i]) {
      const auto pIt = state.partialPenalties[i].find(kv.first);
      REQUIRE(pIt != state.partialPenalties[i].end());
      if (pIt->second == 0.0) {
        CHECK(kv.second.survival == doctest::Approx(0.0f));
        CHECK(kv.second.advantage == doctest::Approx(0.0f));
      }
    }
    for (const auto &kv : state.minPenaltySA[i]) {
      const auto mIt = state.minPenalties[i].find(kv.first);
      REQUIRE(mIt != state.minPenalties[i].end());
      if (mIt->second == 0.0) {
        CHECK(kv.second.survival == doctest::Approx(0.0f));
        CHECK(kv.second.advantage == doctest::Approx(0.0f));
      }
    }
  }
  const std::vector<PrecomputePhantomBreakdown> bds =
      analyzePrecomputeCollapse(state, &PIECE_LIST[IDX_T]);
  REQUIRE(!bds.empty());
  const PrecomputePhantomBreakdown &winner = bds[0];
  CHECK(winner.hasLeafBreakdown);
  CHECK(winner.survivalChance >= 0.0);
  CHECK(winner.survivalChance <= 1.0);
  CHECK(std::isfinite(winner.advantageTeq));
  CHECK(winner.hasNoAdjLeafBreakdown);
  CHECK(winner.noAdjSurvivalChance >= 0.0);
  CHECK(winner.noAdjSurvivalChance <= 1.0);
  CHECK(std::isfinite(winner.noAdjAdvantageTeq));
  // Verify NES-weighted average reconciliation across the 7 pieces (T -> I,O,L,J,T,S,Z).
  static const double kTWeights[7] = {10.0 / 64.0, 10.0 / 64.0, 10.0 / 64.0, 10.0 / 64.0,
                                      2.0 / 64.0,  10.0 / 64.0, 12.0 / 64.0};
  double expectedSurv = 0.0;
  double expectedAdv = 0.0;
  for (int i = 0; i < 7; ++i) {
    const PrecomputePieceBreakdown &pb = winner.byPiece[i];
    CHECK(pb.hasLeafBreakdown);
    CHECK(pb.survivalChance >= 0.0);
    CHECK(pb.survivalChance <= 1.0);
    CHECK(std::isfinite(pb.advantageTeq));
    expectedSurv += kTWeights[i] * pb.survivalChance;
    expectedAdv += kTWeights[i] * pb.advantageTeq;
  }
  CHECK(winner.survivalChance == doctest::Approx(expectedSurv).epsilon(1e-6));
  CHECK(winner.advantageTeq == doctest::Approx(expectedAdv).epsilon(1e-6));

  // Verify non-zero DAS penalty (dS, dA) and inputCost propagation on a synthetic Teq state.
  {
    PrecomputeState syn;
    syn.reactionTime = 18;
    syn.useDAS = true;
    syn.useTeqUnits = true;
    syn.hasLeafSA = true;
    PrecomputePhantom ph{};
    ph.hasInitialPlacement = true;
    ph.initial = {0, 0, 16, 0, 3, 16, "......", '.', 10, 0};
    ph.hasAdjustmentState = true;
    ph.adjustmentCtx = {};
    ph.adjustmentCtx.framesAlreadyElapsed = 18;
    ph.possibleAdjustments.push_back({0, 1, 16, 0, 4, 16, "R.....", '.', 5, 0});
    syn.phantoms.push_back(ph);
    for (int i = 0; i < 7; ++i) {
      syn.lockValues[i]["0|3|16"] = 7.0;
      syn.lockValues[i]["0|4|16"] = 7.2;
      syn.partialPenalties[i]["0|3|16"] = -0.15;
      syn.minPenalties[i]["0|3|16"] = -0.35;
      syn.partialPenalties[i]["0|4|16"] = -0.10;
      syn.minPenalties[i]["0|4|16"] = -0.25;
      syn.lockSA[i]["0|3|16"] = {0.95f, 0.35f};
      syn.lockSA[i]["0|4|16"] = {0.98f, 0.34f};
      syn.partialPenaltySA[i]["0|3|16"] = {-0.02f, -0.01f};
      syn.minPenaltySA[i]["0|3|16"] = {-0.04f, -0.07f};
      syn.partialPenaltySA[i]["0|4|16"] = {-0.01f, -0.03f};
      syn.minPenaltySA[i]["0|4|16"] = {-0.03f, -0.04f};
    }
    const auto synBds = analyzePrecomputeCollapse(syn, &PIECE_LIST[IDX_T]);
    REQUIRE(synBds.size() == 1);
    // Adjustment picks 0|4|16 with dasChargeAfter=5 (min bucket): S = 0.98 - 0.03 = 0.95,
    // A = 0.34 - 0.04 + inputCost (-0.0005 for one shift 'R') = 0.2995.
    CHECK(synBds[0].survivalChance == doctest::Approx(0.95).epsilon(1e-5));
    CHECK(synBds[0].advantageTeq == doctest::Approx(0.2995).epsilon(1e-5));
    // No-adj baseline uses 0|3|16 with dasChargeAfter=10 (partial bucket): S = 0.95 - 0.02 = 0.93,
    // A = 0.35 - 0.01 = 0.34.
    CHECK(synBds[0].noAdjSurvivalChance == doctest::Approx(0.93).epsilon(1e-5));
    CHECK(synBds[0].noAdjAdvantageTeq == doctest::Approx(0.34).epsilon(1e-5));

    // Synthetic state with useTeqUnits=true but hasLeafSA=false omits SA fields cleanly.
    syn.hasLeafSA = false;
    const std::string noSaJson = formatPrecomputeJson(syn, &PIECE_LIST[IDX_T]);
    CHECK(noSaJson.find("\"useTeqUnits\":true") != std::string::npos);
    CHECK(noSaJson.find("\"survivalChance\":") == std::string::npos);
    CHECK(noSaJson.find("\"advantageTeq\":") == std::string::npos);
  }

  // Verify cancelled PRECOMPUTE_JSON preserves useTeqUnits in both STANDARD and LINEOUT.
  {
    std::atomic<bool> cancelled{true};
    SearchBudget cancelBudget = SearchBudget::fromFixedDepth(breadths, 1);
    cancelBudget.cancelFlag = &cancelled;
    const std::string stdCancelled = runPrecomputeJson(gs, &PIECE_LIST[IDX_T], "X.....", 10, 18, 4,
                                                       0, 1, &evalCtx, prc, &cancelBudget);
    CHECK(stdCancelled.find("\"noLegalMoves\":true") != std::string::npos);
    CHECK(stdCancelled.find("\"useTeqUnits\":true") != std::string::npos);

    GameState loGs = gs;
    loGs.level = 29;
    loGs.lines = 230;
    const PieceRangeContext tapPrc[4] = {
        getPieceRangeContext("X.....", 1, true),
        getPieceRangeContext("X.....", 1, false),
        getPieceRangeContext("X.....", 2, false),
        getPieceRangeContext("X.....", 3, false),
    };
    const EvalContext loCtx = getEvalContext(loGs, tapPrc, false, SAFE);
    const std::string loCancelled = runPrecomputeJson(loGs, &PIECE_LIST[IDX_T], "X.....", -1, 12, 0,
                                                      0, 0, &loCtx, tapPrc, &cancelBudget);
    CHECK(loCancelled.find("\"noLegalMoves\":true") != std::string::npos);
    CHECK(loCancelled.find("\"useTeqUnits\":false") != std::string::npos);
  }
}

TEST_CASE("LINEOUT GET_TOP_MOVES at expectimaxDepth 0 returns eval-only moves (not empty)") {
  // Level 29 with 10 Hz timeline forces LINEOUT mode (max5TapHeight < 4).
  auto pipe = InputBuilder()
                  .withBoard1(makeFlatBoard(4))
                  .withLevel(29)
                  .withLines(230)
                  .withCurPiece(IDX_T)
                  .withNextPiece(IDX_I)
                  .withTimeline("X.....")
                  .withExpectimaxDepth(0)
                  .withAggression("safe")
                  .withDasCharge(-1)
                  .build();
  const std::string json = runRequest(GET_TOP_MOVES, pipe);
  CHECK(json.rfind("Error:", 0) != 0);
  CHECK(json != "[]");
  CHECK(json.find("\"firstPlacement\":") != std::string::npos);
  CHECK(json.find("\"playoutScore\":") != std::string::npos);
  CHECK(json.find("\"survivalChance\":") == std::string::npos);
}

TEST_CASE("GET_TOP_MOVES_HYBRID and RATE_MOVE support stageBreadths and timeBudgetMs") {
  auto playerBoard = makeBoardWithStackedColumn(4, 4, 0);
  auto pipe = InputBuilder()
                  .withBoard1(makeFlatBoard(4))
                  .withBoard2(playerBoard)
                  .withLevel(18)
                  .withLines(0)
                  .withCurPiece(IDX_I)
                  .withNextPiece(IDX_T)
                  .withTimeline("X.X.X.X.X.X.X.X.")
                  .withExpectimaxDepth(2)
                  .withStageBreadths("6x2")
                  .withTimeBudgetMs(80)
                  .withAggression("safe")
                  .withDasCharge(-1)
                  .build();

  const std::string hybridJson = runRequest(GET_TOP_MOVES_HYBRID, pipe);
  CHECK(hybridJson.rfind("Error:", 0) != 0);
  CHECK(hybridJson.find("\"noNextBox\":[") != std::string::npos);
  CHECK(hybridJson.find("\"nextBox\":[") != std::string::npos);
  CHECK(hybridJson.find("\"survivalChance\":") != std::string::npos);

  const std::string rateJson = runRequest(RATE_MOVE, pipe);
  CHECK(rateJson.rfind("Error:", 0) != 0);
  CHECK(rateJson.find("\"playerMoveNoAdjustment\":") != std::string::npos);
  CHECK(rateJson.find("\"bestMoveAfterAdjustment\":") != std::string::npos);
  CHECK(rateJson.find("\"playerSurvivalNoAdjustment\":") != std::string::npos);
}

#endif // SR_REQUEST_TYPE_TESTS
