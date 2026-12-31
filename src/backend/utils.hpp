#ifndef UTILS
#define UTILS

#include "./config.hpp"
#include <list>
#include <random>
#include <stdarg.h>
#include <stdio.h>

// Shifts a variable X by Y places, either left or right depending on the sign
#define SHIFTBY(x, y) ((y) > 0 ? x >> (y) : (x) << (-1 * (y)))

// Piece spawn locations
#define SPAWN_X 3
#define SPAWN_Y(pieceIndex) ((pieceIndex) == 0 ? -2 : -1)

// Useful bit-rows
#define FULL_ROW 1023U             // = 1111111111
#define HOLE_WEIGHT_BIT (1U << 30) // = 01000...0000000000, marks when a row needs to be cleared
#define TUCK_SETUP_BIT(x)                                                                          \
  (1U << (29 - x)) // See the comment in types.h for an explanation of this encoding
#define HOLE_BIT(x)                                                                                \
  (1U << (19 - x)) // See the comment in types.h for an explanation of this encoding
#define CELL_BIT(x) (1U << (9 - x))
#define ALL_TUCK_SETUP_BITS (1023U << 20)
#define ALL_HOLE_BITS (1023U << 10)
#define ALL_AUXILIARY_BITS (~1023U) // The union of hole bits and tuck bits

// Other encodings
#define TUCK_COL_ENCODED(r, x)                                                                     \
  ((r) * 10 + (x) + 2) // Encoding of a rotation/column pair, as a number 0-39
#define UNREACHED 99

// Converts a SimState to a LockPlacement (assuming no tuck)
#define TO_LOCK_PLACEMENT(s) ({(s).x, (s).y, (s).rotationIndex, -1, '.'})

#define MOD_4(x) ((x) & 3)

/* ---------- LOGGING ----------- */

void maybePrint(const char *format, ...) {
  if (!LOGGING_ENABLED) {
    return;
  }
  va_list args;
  va_start(args, format);
  vprintf(format, args);
  va_end(args);
}

void debugPrint(const char *format, ...) {
  if (!MOVE_SEARCH_DEBUG_LOGGING) {
    return;
  }
  va_list args;
  va_start(args, format);
  vprintf(format, args);
  va_end(args);
}

void printBoard(const unsigned int board[20]) {
  printf("----- Board start -----\n");
  for (int i = 0; i < 20; i++) {
    char line[] = "..........";
    int thisRow = board[i];
    for (int j = 0; j < 10; j++) {
      line[9 - j] = (thisRow & 0x1) ? 'X' : '.';
      thisRow = thisRow >> 1;
    }
    printf("%s\n", line);
  }
}

void printBoardWithPiece(const unsigned int board[20], Piece piece, int x, int y, int rot) {
  printf("----- Board & piece start -----\n");
  for (int i = 0; i < 20; i++) {
    char line[] = "..........";
    int thisRow = board[i];
    if (i >= y && i < y + 4) {
      thisRow |= SHIFTBY(piece.rowsByRotation[rot][i - y], x);
    }
    for (int j = 0; j < 10; j++) {
      line[9 - j] = (thisRow & 0x1) ? 'X' : '.';
      thisRow = thisRow >> 1;
    }
    printf("%s\n", line);
  }
}

void printSurface(const int surfaceArray[10]) {
  for (int i = 0; i < 9; i++) {
    printf("%d ", surfaceArray[i]);
  }
  printf("%d\n", surfaceArray[9]);
}

void printArray(int *array, int range, char const *description) {
  printf("%s:  ", description);
  for (int i = 0; i < range; i++) {
    printf("%02d ", array[i]);
  }
  printf("\n");
}

void printBoardBits(const unsigned int board[20]) {
  maybePrint("Tuck setups:\n");
  for (int i = 0; i < 19; i++) {
    maybePrint("%d ", (board[i] & ALL_TUCK_SETUP_BITS) >> 20);
  }
  maybePrint("%d\n", (board[19] & ALL_TUCK_SETUP_BITS) >> 20);
  maybePrint("Holes:\n");
  for (int i = 0; i < 19; i++) {
    maybePrint("%d ", (board[i] & ALL_HOLE_BITS) >> 10);
  }
  maybePrint("%d\n", (board[19] & ALL_HOLE_BITS) >> 10);
  maybePrint("Hole weights:\n");
  for (int i = 0; i < 19; i++) {
    maybePrint("%d ", (board[i] & HOLE_WEIGHT_BIT) > 0);
  }
  maybePrint("%d\n", (board[19] & HOLE_WEIGHT_BIT) > 0);

  maybePrint("END OF INITIAL BOARD STATE\n");
}

/* --------- BOARD ENCODINGS -------- */

void encodeBoard(char const *boardStr, unsigned int outBoard[20]) {
  for (int i = 0; i < 20; i++) {
    int acc = 0;
    for (int j = 0; j < 10; j++) {
      char c = boardStr[i * 10 + j];
      acc *= 2;
      if (c == '1') {
        acc += 1;
      }
    }
    outBoard[i] = acc;
  }
}

void copyBoard(unsigned int sourceBoard[20], unsigned int destBoard[20]) {
  for (int i = 0; i < 20; i++) {
    destBoard[i] = sourceBoard[i];
  }
}

void getSurfaceArray(unsigned int board[20], int outSurface[10]) {
  for (int col = 0; col < 10; col++) {
    int colMask = 1 << (9 - col);
    int row = 0;
    while (!(board[row] & colMask) && row < 20) {
      row++;
    }
    outSurface[col] = 20 - row;
  }
}

/* ----------- MISC GAMEPLAY HELPERS ----------- */

int getLevelAfterLineClears(int level, int lines, int numLinesCleared) {
  // If it hasn't reached transition, it can't go up in level
  if (level == 18 && lines < 126) {
    return 18;
  }
  if (level == 19 && lines < 136) {
    return 19;
  }
  if (level == 29 && lines < 196) {
    return 29;
  }

  // Otherwise it goes up every time you cross a multiple of 10
  if ((lines % 10) + numLinesCleared >= 10) {
    return level + 1;
  }
  return level;
}

int getGravity(int level) {
  if (level <= 18) {
    return 3;
  } else if (level < 29) {
    return 2;
  }
  return 1;
}

bool isGravityDoubled(int level) {
  return (DOUBLE_KILLSCREEN_ENABLED && level >= 39) || DEBUG_DOUBLE_KS_ALWAYS_ENABLED;
}

/**
 * Given a string such as X.... that represents a loop of which frames are allowed for inputs,
 * determines if a given frame index is an input frame
 */
int shouldPerformInputsThisFrame(int frameIndex, char const *inputFrameTimeline) {
  int len = (int)strlen(inputFrameTimeline);
  int index = frameIndex % len;
  return inputFrameTimeline[index] == 'X';
}

/**
 * The fake "10-12 Hz tapper" timeline used to approximate a DAS holder in
 * tap-mode code paths (piece ranges, eval, playouts). The real timeline is
 * only used by the DAS move search (fullMoveSearch) to gate Phase A rotations
 * and set Phase B/C quicktap/tuck wait frames (minFramesWait = strlen - 1).
 *
 * Returns a static string, so the pointer stays valid for the lifetime of the process.
 */
char const *getDasEquivalentInputTimeline(char const *quickTapInputTimeline) {
  // How many frames the button is de-pressed while doing a quicktap. (Frame perfect would be 1.)
  int quickTapDelay = (int)strlen(quickTapInputTimeline) - 1;
  if (quickTapDelay <= 2) {
    // Hits 8 high left quicktap, which means it acts like "12 hz" or so.
    // We timeline it like this so that it, like DAS, does the slower shifts first (and potentially
    // hanging on the stack)
    return "X.....X.....X..X.....";
  }
  if (quickTapDelay <= 4) {
    // Acts like "11 Hz"
    return "X.....X.....X...X.....";
  }
  // Otherwise, use 10 Hz
  return "X.....";
}

SimState predictStateAtAdjustmentTime(LockPlacement placement, char const *inputFrameTimeline,
                                      int gravity, bool gravityDoubled, int reactionTimeFrames) {
  // Figure out how many frames of input will have elapsed
  // At the same time, calculate the Y value at adjustment time
  int inputsPerformed = 0;
  int adjTimeY = placement.piece->initialY;
  for (int frame = 0; frame < reactionTimeFrames; frame++) {
    if (shouldPerformInputsThisFrame(frame, inputFrameTimeline)) {
      inputsPerformed++;
    }
    // On double killscreen, increment gravity twice every frame
    if (gravityDoubled) {
      adjTimeY += 2;
    }
    // Returns true every Nth frame, where N = gravity
    else if (frame % gravity == gravity - 1) {
      adjTimeY++;
    }
  }
  if (adjTimeY > placement.y) {
    return {};
  }

  // Calculate the X position at adjustment time
  int endXOffset = placement.x - SPAWN_X;
  int shiftInputsNeeded = abs(endXOffset);
  int shiftsPerformed = std::min(shiftInputsNeeded, inputsPerformed);
  int adjTimeX = SPAWN_X + (endXOffset < 0 ? -1 : 1) * shiftsPerformed;

  // Calculate the rotation at adjustment time
  int adjTimeRot = 0;
  int rotationInputsNeeded = placement.rotationIndex == 3 ? 1 : placement.rotationIndex;

  // If there's enough time to do all rotations, it'll be at the final rotation
  if (rotationInputsNeeded <= inputsPerformed) {
    adjTimeRot = placement.rotationIndex;
  }
  // The only other cases are when there's 0 inputs performed, or when 1/2 right rotations are done.
  // There would only ever be a single left rotation, so that doesn't need to be considered here.
  else {
    adjTimeRot = inputsPerformed;
  }

  // Check if ARR was reset
  int arrWasReset = shiftInputsNeeded < inputsPerformed && rotationInputsNeeded < inputsPerformed;

  return {adjTimeX,
          adjTimeY,
          adjTimeRot,
          reactionTimeFrames,
          arrWasReset ? 0 : reactionTimeFrames,
          placement.piece};
}

/* ----------------- SORTING & GENERIC ALGS -------------- */

bool lockLocationEquals(LockLocation a, LockLocation b) {
  return a.rotationIndex == b.rotationIndex && a.x == b.x && a.y == b.y;
}

/** Performs the insertion operation from insertion sort. */
void insertIntoList(EngineMoveData newData, OUT std::list<EngineMoveData> &sortedList) {
  // printf("inserting into list %d %d\n", newData.firstPlacement.x,
  // newData.firstPlacement.rotationIndex); Insert into the list in its correct sorted place
  for (auto ptr = sortedList.begin(); true; ptr++) {
    if (ptr == sortedList.end()) {
      sortedList.push_back(newData);
      break;
    }
    if (newData.playoutScore > ptr->playoutScore) {
      sortedList.insert(ptr, newData);
      break;
    }
  }
}

/** Performs the insertion operation from insertion sort. */
void insertIntoList(PlayoutData newData, OUT std::vector<PlayoutData> *sortedList) {
  // printf("inserting into list %d %d\n", newData.firstPlacement.x,
  // newData.firstPlacement.rotationIndex); Insert into the list in its correct sorted place
  for (auto ptr = sortedList->begin(); true; ptr++) {
    if (ptr == sortedList->end()) {
      sortedList->push_back(newData);
      break;
    }
    if (newData.totalScore > ptr->totalScore) {
      sortedList->insert(ptr, newData);
      break;
    }
  }
}

/** Random number generator taken from StackOverflow */
template <typename T> T qualityRandom(T range_from, T range_to) {
  std::random_device rand_dev;
  std::mt19937 generator(rand_dev());
  std::uniform_int_distribution<T> distr(range_from, range_to - 1);
  return distr(generator);
}

#endif
