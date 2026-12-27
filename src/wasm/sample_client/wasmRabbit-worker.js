var Module = {
  initialized: false,
  onRuntimeInitialized: () => {
    console.log("onRuntimeInitialized");
    Module.initialized = true;
    workerInit();
  },
};

const SR_PIECES_INDEXES = {
  I: 0,
  O: 1,
  L: 2,
  J: 3,
  T: 4,
  S: 5,
  Z: 6,
};

const DELIM = "|";

function parseBackendJson(rawRes, methodName) {
  if (typeof rawRes !== "string") {
    return rawRes;
  }
  const trimmed = rawRes.trim();
  if (trimmed.startsWith("{") || trimmed.startsWith("[")) {
    return JSON.parse(trimmed);
  }
  throw new Error(
    trimmed.startsWith("Error:")
      ? trimmed
      : `Backend method ${methodName} returned non-JSON output: ${trimmed}`
  );
}

function toValidatedInt32(value) {
  return Number.isInteger(value) && value >= -0x80000000 && value <= 0x7fffffff
    ? value
    : -1;
}

const DEPRECATED_SEARCH_KEYS = [
  "playoutCount",
  "playoutLength",
  "pruningBreadth",
];

function encodeStageBreadths(stageBreadths, expectimaxDepth) {
  if (stageBreadths === undefined || stageBreadths === null) {
    return "";
  }
  if (typeof stageBreadths === "string") {
    if (stageBreadths.includes(DELIM)) {
      throw new Error(
        "Error: stageBreadths must not contain '|' characters."
      );
    }
    return stageBreadths;
  }
  if (!Array.isArray(stageBreadths)) {
    throw new Error(
      "Error: stageBreadths must be an array of positive integers (e.g. [12, 4, 2]) or omitted."
    );
  }
  if (stageBreadths.length === 0) {
    if (Number(expectimaxDepth) === 0) {
      return "";
    }
    throw new Error(
      "Error: stageBreadths cannot be empty when expectimaxDepth > 0 (omit stageBreadths to use defaults)."
    );
  }
  for (let i = 0; i < stageBreadths.length; i++) {
    if (!Number.isInteger(stageBreadths[i]) || stageBreadths[i] < 1) {
      throw new Error(
        `Error: stageBreadths[${i}] must be a positive integer.`
      );
    }
  }
  return stageBreadths.join("x");
}

function getStackRabbitArgString(args) {
  const safeArgs = args && typeof args === "object" ? args : {};
  for (const legacyKey of DEPRECATED_SEARCH_KEYS) {
    if (safeArgs[legacyKey] !== undefined) {
      throw new Error(
        `Error: '${legacyKey}' has been retired; pass expectimaxDepth (0-4) with optional stageBreadths and timeBudgetMs instead.`
      );
    }
  }
  const expectimaxDepth =
    safeArgs.expectimaxDepth === undefined ? 2 : safeArgs.expectimaxDepth;
  const stageBreadths = encodeStageBreadths(
    safeArgs.stageBreadths,
    expectimaxDepth
  );
  const timeBudgetMs =
    safeArgs.timeBudgetMs === undefined || safeArgs.timeBudgetMs === null
      ? ""
      : String(safeArgs.timeBudgetMs);
  const currentPieceIndex = SR_PIECES_INDEXES[safeArgs.currentPiece];
  const nextPieceIndex = SR_PIECES_INDEXES.hasOwnProperty(safeArgs.nextPiece)
    ? SR_PIECES_INDEXES[safeArgs.nextPiece]
    : -1;
  const timeline =
    typeof safeArgs.inputFrameTimeline === "string"
      ? safeArgs.inputFrameTimeline.replace(/-/g, ".")
      : "";

  // Optional second board (player's resulting board), e.g. for getTopMoves to
  // guarantee the player's move shows up even if it's outside the top N.
  // Formats as follows: board1|board2|rest.
  const boardPrefix = safeArgs.secondBoard
    ? safeArgs.board + DELIM + safeArgs.secondBoard
    : safeArgs.board;

  const nonBoardFields = [
    safeArgs.level,
    safeArgs.lines,
    currentPieceIndex,
    nextPieceIndex,
    // The C++ parser requires X/. frames with at least one input frame; it does
    // not normalize hyphens, so '-' is normalized to '.' here.
    timeline,
    expectimaxDepth,
    stageBreadths,
    timeBudgetMs,
    safeArgs.aggressionLevel === undefined ? "safe" : safeArgs.aggressionLevel,
    safeArgs.dasCharge === undefined ? -1 : safeArgs.dasCharge, // -1 = tap mode
  ];
  if (safeArgs.reactionTime !== undefined) {
    nonBoardFields.push(safeArgs.reactionTime);
  }
  for (const field of nonBoardFields) {
    if (String(field).includes(DELIM)) {
      throw new Error("Error: request fields must not contain '|' characters.");
    }
  }

  return [boardPrefix, ...nonBoardFields].join(DELIM) + DELIM; // The C++ parsing requires an extra delimiter at the end.
}

// supported methods
const API = {
  getLockValueLookup: (args) => {
    const rawRes = Module.getLockValueLookup(getStackRabbitArgString(args));
    return parseBackendJson(rawRes, "getLockValueLookup");
  },
  getMove: (args) => {
    const rawRes = Module.getMove(getStackRabbitArgString(args));
    return parseBackendJson(rawRes, "getMove");
  },
  getTopMoves: (args) => {
    const rawRes = Module.getTopMoves(getStackRabbitArgString(args));
    return parseBackendJson(rawRes, "getTopMoves");
  },
  getTopMovesHybrid: (args) => {
    const rawRes = Module.getTopMovesHybrid(getStackRabbitArgString(args));
    return parseBackendJson(rawRes, "getTopMovesHybrid");
  },
  rateMove: (args) => {
    const rawRes = Module.rateMove(getStackRabbitArgString(args));
    return parseBackendJson(rawRes, "rateMove");
  },
  precomputeJson: (args) => {
    const rawRes = Module.precomputeJson(getStackRabbitArgString(args));
    return parseBackendJson(rawRes, "precomputeJson");
  },
  // Optional rotCooldown defaults to dpadCooldown only when omitted (null/undefined);
  // any non-integer value is forwarded as -1 so C++ rejects it cleanly.
  bfsMoveSearch: (args) => {
    const safeArgs = args && typeof args === "object" ? args : {};
    const pieceIndex =
      typeof safeArgs.currentPiece === "number"
        ? toValidatedInt32(safeArgs.currentPiece)
        : typeof safeArgs.currentPiece === "string" &&
            SR_PIECES_INDEXES.hasOwnProperty(safeArgs.currentPiece)
          ? SR_PIECES_INDEXES[safeArgs.currentPiece]
          : -1;
    const dpadCooldown = toValidatedInt32(safeArgs.dpadCooldown);
    const rotCooldown =
      safeArgs.rotCooldown == null
        ? dpadCooldown
        : toValidatedInt32(safeArgs.rotCooldown);
    const returnInputSequences = Boolean(safeArgs.returnInputSequences);
    const rawRes = Module.bfsMoveSearch(
      typeof safeArgs.board === "string" ? safeArgs.board : "",
      toValidatedInt32(safeArgs.level),
      pieceIndex,
      dpadCooldown,
      rotCooldown,
      returnInputSequences
    );
    return parseBackendJson(rawRes, "bfsMoveSearch");
  },
};

function handle_message(e) {
  const reply_channel = e.ports[0];

  try {
    const [method, ...args] = e.data;
    const result = API[method].apply(API, args);
    reply_channel.postMessage({ result });
  } catch (err) {
    console.error(err);
    reply_channel.postMessage({
      error: err && err.message ? err.message : String(err),
    });
  }
}

self.onmessage = () => {
  console.log("Worker not initialized");
};

function workerInit() {
  console.log("workerInit");
  postMessage({ type: "init" });
  self.onmessage = handle_message;
}

importScripts("./compiledWasmRabbit.js");
