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

function getStackRabbitArgString(args) {
  // Make playouts exhaustive for small lengths (fixed-breadth legacy mode only)
  const pruningBreadth =
    args.pruningBreadth === undefined ? 12 : args.pruningBreadth;
  const playoutCount =
    pruningBreadth >= 0 && args.playoutLength <= 3
      ? Math.pow(7, args.playoutLength)
      : args.playoutCount;
  const currentPieceIndex = SR_PIECES_INDEXES[args.currentPiece];
  const nextPieceIndex = SR_PIECES_INDEXES.hasOwnProperty(args.nextPiece)
    ? SR_PIECES_INDEXES[args.nextPiece]
    : -1;

  // Optional second board (player's resulting board), e.g. for getTopMoves to
  // guarantee the player's move shows up even if it's outside the top N.
  // Formats as follows: board1|board2|rest.
  const boardPrefix = args.secondBoard
    ? args.board + DELIM + args.secondBoard
    : args.board;

  const fieldsToJoin = [
    boardPrefix,
    args.level,
    args.lines,
    currentPieceIndex,
    nextPieceIndex,
    // The C++ parser requires X/. frames with at least one input frame; it does
    // not normalize hyphens, so '-' is normalized to '.' here.
    args.inputFrameTimeline.replace(/-/g, "."),
    playoutCount,
    args.playoutLength,
    // Every field below is mandatory in the C++ pipe format; explicit values are
    // required rather than silent defaults (an omitted field is an error now).
    pruningBreadth,
    args.aggressionLevel === undefined ? "safe" : args.aggressionLevel,
    args.dasCharge === undefined ? -1 : args.dasCharge, // -1 = tap mode
  ];
  if (args.reactionTime !== undefined) {
    fieldsToJoin.push(args.reactionTime);
  }

  return fieldsToJoin.join(DELIM) + DELIM; // The C++ parsing requires an extra delimiter at the end.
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
