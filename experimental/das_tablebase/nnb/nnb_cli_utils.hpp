#ifndef DAS_TABLEBASE_NNB_CLI_UTILS_HPP
#define DAS_TABLEBASE_NNB_CLI_UTILS_HPP

#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_set>

namespace das::nnb::cli {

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

} // namespace das::nnb::cli

#endif // DAS_TABLEBASE_NNB_CLI_UTILS_HPP
