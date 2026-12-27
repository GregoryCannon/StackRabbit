#ifndef DAS_TABLEBASE_CLI_UTILS_20ROW_HPP
#define DAS_TABLEBASE_CLI_UTILS_20ROW_HPP

// Shared strict CLI parsing utilities for all 20-row DAS tablebase & NNUE executables.

#include "core_20row.hpp"

#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_set>
#include <vector>

namespace das::cli {

using das::parseInputSpeed;
using das::parsePlayMode;

struct InputSpeedResolver {
  bool hasResolved = false;
  das::InputSpeed speed = das::InputSpeed::Hz10;
  const char *source = nullptr;

  bool checkOrAdopt(das::InputSpeed candidate, const char *candidateSource) {
    if (!hasResolved) {
      hasResolved = true;
      speed = candidate;
      source = candidateSource;
      return true;
    }
    if (speed != candidate) {
      fprintf(stderr, "Error: input-speed conflict between %s (%s) and %s (%s)\n", source,
              das::inputSpeedName(speed), candidateSource, das::inputSpeedName(candidate));
      return false;
    }
    return true;
  }

  das::InputSpeed resolvedOrDefault() const noexcept {
    return hasResolved ? speed : das::InputSpeed::Hz10;
  }
};

template <typename IntT> inline bool parseStrictInt(std::string_view s, IntT &out) {
  if (s.empty()) {
    return false;
  }
  if constexpr (std::is_unsigned_v<IntT>) {
    if (s[0] == '-') {
      return false;
    }
  }
  IntT val = 0;
  const char *begin = s.data();
  const char *end = begin + s.size();
  const auto res = std::from_chars(begin, end, val);
  if (res.ec != std::errc() || res.ptr != end) {
    return false;
  }
  out = val;
  return true;
}

inline bool parseStrictBool01(std::string_view s, bool &out) noexcept {
  if (s == "0") {
    out = false;
    return true;
  }
  if (s == "1") {
    out = true;
    return true;
  }
  return false;
}

inline bool parseStrictDouble(std::string_view s, double &out) {
  if (s.empty() || std::isspace(static_cast<unsigned char>(s[0]))) {
    return false;
  }
  std::string tmp(s);
  char *endPtr = nullptr;
  const double v = std::strtod(tmp.c_str(), &endPtr);
  if (endPtr != tmp.c_str() + tmp.size() || !std::isfinite(v)) {
    return false;
  }
  out = v;
  return true;
}

inline bool parseStrictNonNegDoubleOrInf(std::string_view s, double &out) {
  if (s == "inf" || s == "INF" || s == "+inf" || s == "infinity") {
    out = std::numeric_limits<double>::infinity();
    return true;
  }
  double v = 0.0;
  if (!parseStrictDouble(s, v) || v < 0.0) {
    return false;
  }
  out = v;
  return true;
}

inline bool tryPrefix(std::string_view arg, std::string_view prefix, std::string_view &val) {
  if (arg.size() >= prefix.size() && arg.substr(0, prefix.size()) == prefix) {
    val = arg.substr(prefix.size());
    return true;
  }
  return false;
}

// Guards against silent last-win duplicate CLI options.
inline bool markUniqueFlag(std::unordered_set<std::string> &seenFlags, const char *flagName) {
  if (!seenFlags.emplace(flagName).second) {
    fprintf(stderr, "Error: duplicate flag %s\n", flagName);
    return false;
  }
  return true;
}

inline bool parseNonEmptyPath(std::string_view val, const char *flagName, std::string &out) {
  if (val.empty()) {
    fprintf(stderr, "Error: empty path for %s\n", flagName);
    return false;
  }
  out = std::string(val);
  return true;
}

// Splits a comma-separated list of 1..`maxCount` non-empty paths (rejects empty tokens such as
// leading/trailing/consecutive commas).
inline bool parseCommaPathList(std::string_view val, const char *flagName, size_t maxCount,
                               std::vector<std::string> &out) {
  out.clear();
  if (val.empty()) {
    fprintf(stderr, "Error: empty path list for %s\n", flagName);
    return false;
  }
  size_t pos = 0;
  while (pos <= val.size()) {
    const size_t comma = val.find(',', pos);
    const std::string_view tok =
        (comma == std::string_view::npos) ? val.substr(pos) : val.substr(pos, comma - pos);
    if (tok.empty()) {
      out.clear();
      fprintf(stderr, "Error: empty path entry in %s\n", flagName);
      return false;
    }
    if (out.size() >= maxCount) {
      out.clear();
      fprintf(stderr, "Error: %s accepts at most %zu comma-separated paths\n", flagName, maxCount);
      return false;
    }
    out.emplace_back(tok);
    if (comma == std::string_view::npos) {
      break;
    }
    pos = comma + 1;
  }
  return !out.empty();
}

inline bool parseAllOutPly2TopK(std::string_view val, int allMovesVal, int &out) {
  if (val == "all") {
    out = allMovesVal;
    return true;
  }
  unsigned int parsed = 0;
  if (!parseStrictInt(val, parsed)
      || parsed > static_cast<unsigned int>(std::numeric_limits<int>::max())) {
    return false;
  }
  out = static_cast<int>(parsed);
  return true;
}

inline bool parsePly3Beam(std::string_view val, int maxK1, int maxK2, int &k1Out, int &k2Out) {
  const size_t xPos = val.find('x');
  if (xPos == std::string_view::npos
      || xPos == 0
      || xPos + 1 >= val.size()
      || val.find('x', xPos + 1) != std::string_view::npos) {
    return false;
  }
  unsigned int k1 = 0;
  unsigned int k2 = 0;
  if (!parseStrictInt(val.substr(0, xPos), k1) || !parseStrictInt(val.substr(xPos + 1), k2)) {
    return false;
  }
  if (k1 == 0U && k2 == 0U) {
    k1Out = 0;
    k2Out = 0;
    return true;
  }
  if (k1 < 1U
      || k1 > static_cast<unsigned int>(maxK1)
      || k2 < 1U
      || k2 > static_cast<unsigned int>(maxK2)) {
    return false;
  }
  k1Out = static_cast<int>(k1);
  k2Out = static_cast<int>(k2);
  return true;
}

inline std::string formatAllOutPly2Tag(int ply2TopK, int allMovesVal) {
  if (ply2TopK >= allMovesVal) {
    return "allOutPly2=all";
  }
  if (ply2TopK > 0) {
    return "allOutPly2=top" + std::to_string(ply2TopK);
  }
  return {};
}

} // namespace das::cli

#endif // DAS_TABLEBASE_CLI_UTILS_20ROW_HPP
