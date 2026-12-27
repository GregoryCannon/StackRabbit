#ifndef FORMATTING
#define FORMATTING

#include "types.hpp"
#include <stdio.h>
#include <stdlib.h>
#include <string>
using namespace std;

const std::string BOARD_ENCODING =
    "abcdefghijklmnopqrstuvwxyzABCDEF"; // Encodes 5 bits of information (32 chars)

/** Concatenates the position of a piece into a single string.
 *
 * NB: differs from formatLockPosition by the order of the values and the X coordinate system.
 * There's no real need to have both beyond legacy reasons.
 */
std::string encodeLockPosition(LockLocation lockLocation) {
  if (VARIABLE_RANGE_CHECKS_ENABLED || true) {
    // Check variable ranges to avoid buffer overflows
    if (lockLocation.rotationIndex > 4 || lockLocation.rotationIndex < 0) {
      printf("rotation index out of range %d\n", lockLocation.rotationIndex);
    }
    if (lockLocation.x > 7 || lockLocation.x < -2) {
      printf("x index out of range %d\n", lockLocation.x);
    }
    if (lockLocation.y < -2 || lockLocation.y > 19) {
      printf("y index out of range %d\n", lockLocation.y);
    }
  }
  char
      buffer[10]; // 2 for separators, 1 for rotIndex, 2 for x, 2 for y, 3 for expect the unexpected
  snprintf(buffer, 10, "%d|%d|%d", lockLocation.rotationIndex, lockLocation.x, lockLocation.y);
  return string(buffer);
}

/** Formats a human-readable lock location */
std::string formatLockPosition(LockLocation lockLocation, int pieceInitialY) {
  if (lockLocation.x == NULL_LOCK_LOCATION.x) {
    return "null";
  }
  char
      buffer[12]; // 4 for separators, 1 for rotIndex, 2 for x, 2 for y, 3 for expect the unexpected
  snprintf(buffer, 12, "[%d,%d,%d]", lockLocation.rotationIndex, lockLocation.x - INITIAL_X,
           lockLocation.y - pieceInitialY);
  return string(buffer);
}

/** Formats a board using a simple proprietary compression/encoding system.
 *
 * Example compressed board:
 * 15,CaEa,3
 *
 * - The first number is the # of empty rows at the top of the board
 * - The number at the end is the # of full-right-well rows at the bottom of the board
 * - Each letter in the middle section corresponds to half a row, based on the following encoding:
 * a = 00000
 * b = 00001
 * ...
 * z = 11001
 * A = 11010
 * ...
 * F = 11111
 */
std::string formatBoard(const unsigned int board[20]) {
  std::string output;

  // Skip empty rows at the top
  int i = 0;
  while (i < 20 && ((board[i] & FULL_ROW) == 0)) {
    i++;
  }

  // Skip full right well rows at the bottom
  int j = 20;
  while ((board[j - 1] & FULL_ROW) == (FULL_ROW - 1)) {
    j--;
  }

  output += std::to_string(i);
  output += ',';
  for (; i < j; i++) {
    unsigned int rightHalfMask = 31U;
    unsigned int indexRight = board[i] & rightHalfMask;
    unsigned int indexLeft = (board[i] >> 5) & rightHalfMask;

    output += BOARD_ENCODING.at(indexLeft);
    output += BOARD_ENCODING.at(indexRight);
  }
  output += ',';
  output += std::to_string(20 - j);
  return output;
}

/** Parses a compressed board string, as produced by formatBoard, back into a game board.
 *
 * Example input: 15,CaEa,3
 * Only cell occupancy is representable in the compressed format, so the
 * auxiliary per-row bits (holes, tuck setups, burned flag) come back cleared.
 * On a malformed string, prints an error and leaves the board unmodified.
 */
void parseCompressedBoard(const std::string &compressedBoard, OUT unsigned int outBoard[20]) {
  size_t firstComma = compressedBoard.find(',');
  size_t secondComma = firstComma == std::string::npos ? std::string::npos
                                                       : compressedBoard.find(',', firstComma + 1);
  if (secondComma == std::string::npos) {
    printf("Error: malformed compressed board: %s\n", compressedBoard.c_str());
    return;
  }

  int numEmptyRows = atoi(compressedBoard.substr(0, firstComma).c_str());
  std::string middleRows = compressedBoard.substr(firstComma + 1, secondComma - firstComma - 1);
  int numRightWellRows = atoi(compressedBoard.substr(secondComma + 1).c_str());

  // Each letter encodes half a row, so the middle must have an even number of letters,
  // and the three sections must together describe all 20 rows.
  if (numEmptyRows < 0
      || numRightWellRows < 0
      || middleRows.length() % 2 != 0
      || numEmptyRows + (int)(middleRows.length() / 2) + numRightWellRows != 20) {
    printf("Error: malformed compressed board: %s\n", compressedBoard.c_str());
    return;
  }

  // Validate the letters up front, so a malformed string can't leave a half-written board
  for (size_t i = 0; i < middleRows.length(); i++) {
    if (BOARD_ENCODING.find(middleRows.at(i)) == std::string::npos) {
      printf("Error: invalid character in compressed board: %s\n", compressedBoard.c_str());
      return;
    }
  }

  // Zero the board up front; that covers the empty top rows and leaves the auxiliary bits cleared
  for (int i = 0; i < 20; i++) {
    outBoard[i] = 0;
  }

  // Decode the middle rows, two letters per row (left half of the row first, as in formatBoard)
  int row = numEmptyRows;
  for (size_t i = 0; i < middleRows.length(); i += 2) {
    int leftHalfIndex = BOARD_ENCODING.find(middleRows.at(i));
    int rightHalfIndex = BOARD_ENCODING.find(middleRows.at(i + 1));
    outBoard[row] = (leftHalfIndex << 5) | rightHalfIndex;
    row++;
  }

  // Fill in the right well rows at the bottom
  for (; row < 20; row++) {
    outBoard[row] = FULL_ROW - 1;
  }
}

std::string formatPlayout(PlayoutData playoutData) {
  std::string output = std::string("{ ");

  // Add the piece sequence
  output += "\"pieceSequence\":\"" + playoutData.pieceSequence;

  // Add the placements list
  output += "\", \"placements\": [";
  int i = 0;
  for (auto placement : playoutData.placements) {
    int initialY = playoutData.pieceSequence.at(i) == 'I' ? -2 : -1;
    i++;
    output += formatLockPosition(placement, initialY) + ",";
  }
  if (playoutData.placements.size() > 0) {
    output.pop_back(); // Remove the last comma
  }
  output += " ]";

  // Add the resulting board
  output += ", \"resultingBoard\":\"";
  output += formatBoard(playoutData.resultingBoard);
  output += "\", ";

  // Add the score
  output += " \"score\":";
  char scoreBuffer[32];
  snprintf(scoreBuffer, sizeof(scoreBuffer), "%.4f", static_cast<double>(playoutData.totalScore));
  output += scoreBuffer;
  output += " }";
  return output;
}

/** Escapes a string for safe embedding in JSON output. */
inline std::string escapeJsonString(const std::string &input) {
  std::string output;
  output.reserve(input.size());
  for (char c : input) {
    switch (c) {
    case '"':
      output += "\\\"";
      break;
    case '\\':
      output += "\\\\";
      break;
    case '\n':
      output += "\\n";
      break;
    case '\r':
      output += "\\r";
      break;
    case '\t':
      output += "\\t";
      break;
    default:
      output += c;
      break;
    }
  }
  return output;
}

/**
 * Formats a list of engine moves, for use in the "engine-movelist-cpp" API request.
 * The format is JSON-like, as follows:
 * "[
 *   {
 *     firstPlacement: [0, -4, 18],
 *     secondPlacement: [1, 4, 20],
 *     playoutScore: 10.4521,
 *     shallowEvalScore: 10.3800,
 *     survivalChance: 0.9912,       // Present in STANDARD/DIG (omitted in LINEOUT)
 *     advantageTeq: 0.4510,         // Present in STANDARD/DIG (omitted in LINEOUT)
 *     evalExplanation: "...",       // Only present when non-empty
 *     isPlayerMove: true,           // Only present when matching secondBoard
 *   },
 *   { ... },
 *   { ... },
 * ]"
 */
std::string formatEngineMoveList(list<EngineMoveData> moveList, const Piece *firstPiece,
                                 const Piece *secondPiece) {
  std::string output = std::string("[");
  for (const auto &move : moveList) {
    output += "{\"firstPlacement\":";
    output += formatLockPosition(move.firstPlacement, firstPiece->initialY);
    if (move.secondPlacement.x != NULL_LOCK_LOCATION.x) {
      output += ", \"secondPlacement\":";
      output += formatLockPosition(move.secondPlacement, secondPiece->initialY);
    }
    char formattedMoveBuffer[192];
    if (move.hasLeafBreakdown) {
      snprintf(formattedMoveBuffer, sizeof(formattedMoveBuffer),
               ", \"playoutScore\":%.4f, \"shallowEvalScore\":%.4f, \"survivalChance\":%.4f, "
               "\"advantageTeq\":%.4f",
               static_cast<double>(move.playoutScore), static_cast<double>(move.evalScore),
               static_cast<double>(move.survivalChance), static_cast<double>(move.advantageTeq));
    } else {
      snprintf(formattedMoveBuffer, sizeof(formattedMoveBuffer),
               ", \"playoutScore\":%.2f, \"shallowEvalScore\":%.2f",
               static_cast<double>(move.playoutScore), static_cast<double>(move.evalScore));
    }
    output.append(formattedMoveBuffer);

    output += ", \"resultingBoard\":\"";
    output += move.resultingBoard;
    output += "\"";

    // Include the eval factor breakdown when available (only populated for
    // GET_TOP_MOVES / GET_TOP_MOVES_HYBRID requests to avoid overhead elsewhere).
    if (!move.evalExplanation.empty()) {
      output += ", \"evalExplanation\":\"";
      output += escapeJsonString(move.evalExplanation);
      output += "\"";
    }

    // Only present when true (i.e. when a player board was supplied and this move matched it)
    if (move.isPlayerMove) {
      output += ", \"isPlayerMove\":true";
    }

    output += ", \"playout1\":";
    output += formatPlayout(move.playout1);
    output += ", \"playout2\":";
    output += formatPlayout(move.playout2);
    output += ", \"playout3\":";
    output += formatPlayout(move.playout3);
    output += ", \"playout4\":";
    output += formatPlayout(move.playout4);
    output += ", \"playout5\":";
    output += formatPlayout(move.playout5);
    output += ", \"playout6\":";
    output += formatPlayout(move.playout6);
    output += ", \"playout7\":";
    output += formatPlayout(move.playout7);

    output.append(" },");
  }
  if (moveList.size() > 0) {
    output.pop_back(); // Remove the last comma
  }
  output.append("]");
  return output;
}

struct RateMoveLeafBreakdown {
  float playerSurvivalNoAdj = 0.0f;
  float bestSurvivalNoAdj = 0.0f;
  float playerAdvantageNoAdj = 0.0f;
  float bestAdvantageNoAdj = 0.0f;
  float playerSurvivalAfterAdj = 0.0f;
  float bestSurvivalAfterAdj = 0.0f;
  float playerAdvantageAfterAdj = 0.0f;
  float bestAdvantageAfterAdj = 0.0f;
};

inline std::string formatFixedFloat4(float v) {
  char buf[32];
  snprintf(buf, sizeof(buf), "%.4f", static_cast<double>(v));
  if (strcmp(buf, "-0.0000") == 0) {
    return "0.0000";
  }
  return std::string(buf);
}

std::string formatRateMove(float playerNoAdj, float bestNoAdj, float playerWithAdj,
                           float bestWithAdj, bool hasNb,
                           const RateMoveLeafBreakdown *leaf = nullptr) {
  std::string output = "{\"playerMoveNoAdjustment\":";
  output += leaf != nullptr ? formatFixedFloat4(playerNoAdj) : std::to_string(playerNoAdj);
  output += ", \"bestMoveNoAdjustment\":";
  output += leaf != nullptr ? formatFixedFloat4(bestNoAdj) : std::to_string(bestNoAdj);
  if (leaf != nullptr) {
    output += ", \"playerSurvivalNoAdjustment\":";
    output += formatFixedFloat4(leaf->playerSurvivalNoAdj);
    output += ", \"bestSurvivalNoAdjustment\":";
    output += formatFixedFloat4(leaf->bestSurvivalNoAdj);
    output += ", \"playerAdvantageNoAdjustment\":";
    output += formatFixedFloat4(leaf->playerAdvantageNoAdj);
    output += ", \"bestAdvantageNoAdjustment\":";
    output += formatFixedFloat4(leaf->bestAdvantageNoAdj);
  }
  if (hasNb) {
    output += ", \"playerMoveAfterAdjustment\":";
    output += leaf != nullptr ? formatFixedFloat4(playerWithAdj) : std::to_string(playerWithAdj);
    output += ", \"bestMoveAfterAdjustment\":";
    output += leaf != nullptr ? formatFixedFloat4(bestWithAdj) : std::to_string(bestWithAdj);
    if (leaf != nullptr) {
      output += ", \"playerSurvivalAfterAdjustment\":";
      output += formatFixedFloat4(leaf->playerSurvivalAfterAdj);
      output += ", \"bestSurvivalAfterAdjustment\":";
      output += formatFixedFloat4(leaf->bestSurvivalAfterAdj);
      output += ", \"playerAdvantageAfterAdjustment\":";
      output += formatFixedFloat4(leaf->playerAdvantageAfterAdj);
      output += ", \"bestAdvantageAfterAdjustment\":";
      output += formatFixedFloat4(leaf->bestAdvantageAfterAdj);
    }
  }
  output += "}";
  return output;
}

#endif
