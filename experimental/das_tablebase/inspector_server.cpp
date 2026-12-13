// inspector_server.cpp — Standalone local HTTP server for the 20x10 DAS Tablebase + NNUE Inspector.
//
// Build:
//   g++ -O2 -std=c++17 -Wall -Wextra -Werror experimental/das_tablebase/inspector_server.cpp \
//       -o build/das_inspector
//
// Run:
//   Single regime: ./build/das_inspector [--tb=PATH] [--nn=PATH] [--level=19|18] [--port=3030]
//   Dual regime:   ./build/das_inspector [--tb-l18=PATH] [--nn-l18=PATH]
//                      [--tb-l19=PATH] [--nn-l19=PATH] [--port=3030]

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <csignal>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#endif

#include "cli_utils_20row.hpp"
#include "inspector_routes.hpp"

#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>

namespace {

constexpr int DEFAULT_PORT = 3030;
constexpr int RECV_TIMEOUT_SECONDS = 5;
constexpr size_t READ_BUFFER_LIMIT = 16384;
constexpr int LISTEN_BACKLOG = 16;

#ifdef _WIN32
using SocketFd = SOCKET;
const SocketFd INVALID_SOCK = INVALID_SOCKET;
bool initSockets() {
  WSADATA wsa{};
  return WSAStartup(MAKEWORD(2, 2), &wsa) == 0;
}
void cleanupSockets() { WSACleanup(); }
void closeSocket(SocketFd fd) { closesocket(fd); }
void setRecvTimeout(SocketFd fd, int sec) {
  DWORD ms = static_cast<DWORD>(sec) * 1000;
  setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char *>(&ms), sizeof(ms));
}
void setListenReuseAddr(SocketFd) {}
bool isInterruptedAccept() { return WSAGetLastError() == WSAEINTR; }
#else
using SocketFd = int;
const SocketFd INVALID_SOCK = -1;
bool initSockets() {
  std::signal(SIGPIPE, SIG_IGN);
  return true;
}
void cleanupSockets() {}
void closeSocket(SocketFd fd) { ::close(fd); }
void setRecvTimeout(SocketFd fd, int sec) {
  timeval tv{};
  tv.tv_sec = sec;
  setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char *>(&tv), sizeof(tv));
}
void setListenReuseAddr(SocketFd fd) {
  int one = 1;
  setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char *>(&one), sizeof(one));
}
bool isInterruptedAccept() { return errno == EINTR; }
#endif

struct SocketGuard {
  bool ok = false;
  SocketGuard() : ok(initSockets()) {}
  ~SocketGuard() {
    if (ok)
      cleanupSockets();
  }
};

const char *statusText(int status) {
  switch (status) {
  case 200:
    return "OK";
  case 204:
    return "No Content";
  case 400:
    return "Bad Request";
  case 404:
    return "Not Found";
  case 408:
    return "Request Timeout";
  case 431:
    return "Request Header Fields Too Large";
  case 500:
    return "Internal Server Error";
  default:
    return "Error";
  }
}

void sendAll(SocketFd fd, const char *data, size_t len) {
  size_t sent = 0;
  while (sent < len) {
    const size_t chunk = (len - sent) > 65536 ? 65536 : (len - sent);
    const auto n = ::send(fd, data + sent, static_cast<int>(chunk), 0);
    if (n <= 0)
      return;
    sent += static_cast<size_t>(n);
  }
}

void sendHttpResponse(SocketFd fd, int status, const std::string &contentType,
                      const std::string &body) {
  std::string head = "HTTP/1.1 "
                     + std::to_string(status)
                     + " "
                     + statusText(status)
                     + "\r\nContent-Type: "
                     + contentType
                     + "\r\nAccess-Control-Allow-Origin: *"
                       "\r\nAccess-Control-Allow-Methods: GET, OPTIONS"
                       "\r\nCache-Control: no-store"
                       "\r\nContent-Length: "
                     + std::to_string(body.size())
                     + "\r\nConnection: close\r\n\r\n";
  sendAll(fd, head.data(), head.size());
  if (!body.empty()) {
    sendAll(fd, body.data(), body.size());
  }
}

enum class HeaderReadStatus { OK, TIMEOUT_OR_EOF, TOO_LARGE };

HeaderReadStatus readRequestHeaders(SocketFd fd, std::string &out) {
  char buf[2048];
  out.clear();
  for (;;) {
    const auto n = ::recv(fd, buf, static_cast<int>(sizeof(buf)), 0);
    if (n <= 0)
      return HeaderReadStatus::TIMEOUT_OR_EOF;
    out.append(buf, static_cast<size_t>(n));
    if (out.find("\r\n\r\n") != std::string::npos)
      return HeaderReadStatus::OK;
    if (out.size() > READ_BUFFER_LIMIT)
      return HeaderReadStatus::TOO_LARGE;
  }
}

std::string defaultHtmlPath() {
  std::string src = __FILE__;
  const size_t slash = src.find_last_of("/\\");
  if (slash != std::string::npos) {
    return src.substr(0, slash + 1) + "inspector.html";
  }
  return "experimental/das_tablebase/inspector.html";
}

bool readTextFile(const std::string &path, std::string &out) {
  std::ifstream in(path, std::ios::binary);
  if (!in)
    return false;
  std::ostringstream ss;
  ss << in.rdbuf();
  out = ss.str();
  return true;
}

void handleConnection(SocketFd fd, das::InspectorContext &ctx, const std::string &htmlPath) {
  setRecvTimeout(fd, RECV_TIMEOUT_SECONDS);
  std::string raw;
  const HeaderReadStatus rs = readRequestHeaders(fd, raw);
  if (rs == HeaderReadStatus::TOO_LARGE) {
    sendHttpResponse(fd, 431, "application/json; charset=utf-8",
                     "{\"error\":\"Request headers exceeded buffer limit\"}");
    return;
  }
  if (rs != HeaderReadStatus::OK) {
    sendHttpResponse(fd, 408, "application/json; charset=utf-8",
                     "{\"error\":\"Request headers incomplete or timed out\"}");
    return;
  }

  const size_t lineEnd = raw.find("\r\n");
  const std::string requestLine = raw.substr(0, lineEnd);
  const size_t sp1 = requestLine.find(' ');
  const size_t sp2 =
      (sp1 == std::string::npos) ? std::string::npos : requestLine.find(' ', sp1 + 1);
  const bool wellFormed = sp1 != std::string::npos
                          && sp2 != std::string::npos
                          && sp2 + 1 < requestLine.size()
                          && requestLine.find(' ', sp2 + 1) == std::string::npos
                          && requestLine.compare(sp2 + 1, 5, "HTTP/") == 0;
  if (!wellFormed) {
    sendHttpResponse(fd, 400, "application/json; charset=utf-8",
                     "{\"error\":\"Malformed HTTP request line\"}");
    return;
  }

  const std::string method = requestLine.substr(0, sp1);
  if (method == "OPTIONS") {
    sendHttpResponse(fd, 204, "text/plain; charset=utf-8", "");
    return;
  }
  if (method != "GET") {
    sendHttpResponse(fd, 400, "application/json; charset=utf-8",
                     "{\"error\":\"Only GET requests are supported\"}");
    return;
  }

  const std::string target = requestLine.substr(sp1 + 1, sp2 - sp1 - 1);
  std::string path = target;
  std::string query;
  const size_t qPos = target.find('?');
  if (qPos != std::string::npos) {
    path = target.substr(0, qPos);
    query = target.substr(qPos + 1);
  }

  if (path == "/" || path == "/inspector.html" || path == "/index.html") {
    std::string html;
    if (!readTextFile(htmlPath, html)) {
      sendHttpResponse(fd, 500, "text/plain; charset=utf-8",
                       "Failed to read inspector.html at: " + htmlPath);
      return;
    }
    sendHttpResponse(fd, 200, "text/html; charset=utf-8", html);
    return;
  }

  const das::HttpRouteResult res = das::inspector::handleApiRequest(path, query, ctx);
  sendHttpResponse(fd, res.status, res.contentType, res.body);
}

void printUsage(FILE *stream, const char *prog) {
  fprintf(
      stream,
      "Usage:\n"
      "  Single regime: %s [--tb=PATH] [--nn=PATH] [--tb-fh=PATH] [--nn-fh=PATH]\n"
      "                 [--tb-nnb=PATH] [--nn-nnb=PATH] [--play-mode=nb|nnb]\n"
      "                 [--allout-ply2-top-k=K|all] [--allout-ply3-beam=K1xK2]\n"
      "                 [--fh-min-line=N] [--out-margin-fh=F|inf] [--level=19|18] [--port=3030]\n"
      "  Dual regime:   %s [--tb-l18=PATH] [--nn-l18=PATH] [--tb-l19=PATH] [--nn-l19=PATH]\n"
      "                 [--tb-fh-l18=PATH] [--nn-fh-l18=PATH] [--tb-fh-l19=PATH] "
      "[--nn-fh-l19=PATH]\n"
      "                 [--tb-nnb=PATH] [--nn-nnb=PATH] [--play-mode=nb|nnb]\n"
      "                 [--allout-ply2-top-k=K|all] [--allout-ply3-beam=K1xK2]\n"
      "                 [--fh-min-line=N] [--out-margin-fh=F|inf]\n"
      "                 [--trans-blend-start=0..128] [--trans-blend-mode=full|fast2] "
      "[--port=3030]\n"
      "                 (--tb/--nn auto-detect SRTBN002/SRNNN002 for NNB standalone mode;\n"
      "                  pass --tb-nnb/--nn-nnb alongside NB flags to serve both modes live)\n",
      prog, prog);
}

} // namespace

int main(int argc, char **argv) {
  using namespace das::cli;

  SocketGuard guard;
  if (!guard.ok) {
    fprintf(stderr, "das_inspector: failed to initialize sockets\n");
    return 1;
  }

  int port = DEFAULT_PORT;
  bool levelExplicit = false;
  bool hasSingleFlag = false;
  bool hasDualFlag = false;
  bool hasExplicitNnbFlag = false;
  bool hasPlayModeFlag = false;
  bool hasAllOutPly2Flag = false;
  bool hasAllOutPly3Flag = false;
  bool hasTransBlendFlag = false;
  bool hasTransBlendModeFlag = false;
  bool hasFhMinLineFlag = false;
  bool hasOutMarginFhFlag = false;
  std::string rawSingleTbPath;
  std::string rawSingleNnPath;
  std::unordered_set<std::string> seenFlags;
  das::InspectorContext ctx;

  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    if (arg == "-h" || arg == "--help") {
      printUsage(stdout, argv[0]);
      return 0;
    }
    std::string_view val;
    auto tryPathFlag = [&](std::string_view prefix, const char *flagName, std::string &dest,
                           bool &groupFlag, bool &badErr) -> bool {
      if (!tryPrefix(arg, prefix, val)) {
        return false;
      }
      if (!markUniqueFlag(seenFlags, flagName) || !parseNonEmptyPath(val, flagName, dest)) {
        badErr = true;
        return true;
      }
      groupFlag = true;
      return true;
    };
    bool badErr = false;
    if (tryPathFlag("--tb=", "--tb", rawSingleTbPath, hasSingleFlag, badErr)
        || tryPathFlag("--nn=", "--nn", rawSingleNnPath, hasSingleFlag, badErr)
        || tryPathFlag("--tb-fh=", "--tb-fh", ctx.configuredFhTbPath, hasSingleFlag, badErr)
        || tryPathFlag("--nn-fh=", "--nn-fh", ctx.configuredFhNnPath, hasSingleFlag, badErr)
        || tryPathFlag("--tb-l18=", "--tb-l18", ctx.configuredTbPath, hasDualFlag, badErr)
        || tryPathFlag("--nn-l18=", "--nn-l18", ctx.configuredNnPath, hasDualFlag, badErr)
        || tryPathFlag("--tb-fh-l18=", "--tb-fh-l18", ctx.configuredFhTbPath, hasDualFlag, badErr)
        || tryPathFlag("--nn-fh-l18=", "--nn-fh-l18", ctx.configuredFhNnPath, hasDualFlag, badErr)
        || tryPathFlag("--tb-l19=", "--tb-l19", ctx.configuredTbL19Path, hasDualFlag, badErr)
        || tryPathFlag("--nn-l19=", "--nn-l19", ctx.configuredNnL19Path, hasDualFlag, badErr)
        || tryPathFlag("--tb-fh-l19=", "--tb-fh-l19", ctx.configuredFhTbL19Path, hasDualFlag,
                       badErr)
        || tryPathFlag("--nn-fh-l19=", "--nn-fh-l19", ctx.configuredFhNnL19Path, hasDualFlag,
                       badErr)
        || tryPathFlag("--tb-nnb=", "--tb-nnb", ctx.configuredNnbTbPath, hasExplicitNnbFlag, badErr)
        || tryPathFlag("--nn-nnb=", "--nn-nnb", ctx.configuredNnbNnPath, hasExplicitNnbFlag,
                       badErr)) {
      if (badErr) {
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--play-mode=", val)) {
      if (!markUniqueFlag(seenFlags, "--play-mode")) {
        return 1;
      }
      if (!parsePlayMode(val, ctx.defaultPlayMode)) {
        fprintf(stderr, "das_inspector: invalid --play-mode (expected nb or nnb)\n");
        return 1;
      }
      hasPlayModeFlag = true;
      continue;
    }
    if (tryPrefix(arg, "--allout-ply2-top-k=", val)) {
      if (!markUniqueFlag(seenFlags, "--allout-ply2-top-k")) {
        return 1;
      }
      if (!parseAllOutPly2TopK(val, das::ALL_OUT_PLY2_ALL_MOVES, ctx.nnbAllOutPly2TopK)) {
        fprintf(
            stderr,
            "das_inspector: invalid --allout-ply2-top-k (expected non-negative int or 'all')\n");
        return 1;
      }
      hasAllOutPly2Flag = true;
      continue;
    }
    if (tryPrefix(arg, "--allout-ply3-beam=", val)) {
      if (!markUniqueFlag(seenFlags, "--allout-ply3-beam")) {
        return 1;
      }
      if (!parsePly3Beam(val, das::MAX_PLY3_BEAM_K1, das::MAX_PLY3_BEAM_K2, ctx.nnbAllOutPly3BeamK1,
                         ctx.nnbAllOutPly3BeamK2)) {
        fprintf(stderr,
                "das_inspector: invalid --allout-ply3-beam (expected 0x0 or K1xK2 with "
                "1<=K1<=%d, 1<=K2<=%d)\n",
                das::MAX_PLY3_BEAM_K1, das::MAX_PLY3_BEAM_K2);
        return 1;
      }
      hasAllOutPly3Flag = true;
      continue;
    }
    if (tryPrefix(arg, "--level=", val)) {
      if (!markUniqueFlag(seenFlags, "--level")) {
        return 1;
      }
      if (!parseStrictInt(val, ctx.level) || (ctx.level != 18 && ctx.level != 19)) {
        fprintf(stderr, "das_inspector: invalid --level (expected 18 or 19)\n");
        return 1;
      }
      ctx.nnbLevel = ctx.level;
      levelExplicit = true;
      continue;
    }
    if (tryPrefix(arg, "--port=", val)) {
      if (!markUniqueFlag(seenFlags, "--port")) {
        return 1;
      }
      if (!parseStrictInt(val, port) || port < 1 || port > 65535) {
        fprintf(stderr, "das_inspector: invalid --port (expected 1..65535)\n");
        return 1;
      }
      continue;
    }
    if (tryPrefix(arg, "--trans-blend-start=", val)) {
      if (!markUniqueFlag(seenFlags, "--trans-blend-start")) {
        return 1;
      }
      if (!parseStrictInt(val, ctx.transBlendStart)
          || ctx.transBlendStart < 0
          || ctx.transBlendStart >= 129) {
        fprintf(stderr,
                "das_inspector: invalid --trans-blend-start (expected 0..128; 0 disables)\n");
        return 1;
      }
      hasTransBlendFlag = true;
      continue;
    }
    if (tryPrefix(arg, "--trans-blend-mode=", val)) {
      if (!markUniqueFlag(seenFlags, "--trans-blend-mode")) {
        return 1;
      }
      if (!das::parseTransBlendMode(val, ctx.transBlendMode)) {
        fprintf(stderr, "das_inspector: invalid --trans-blend-mode (expected full|fast2)\n");
        return 1;
      }
      hasTransBlendModeFlag = true;
      continue;
    }
    if (tryPrefix(arg, "--fh-min-line=", val)) {
      if (!markUniqueFlag(seenFlags, "--fh-min-line")) {
        return 1;
      }
      if (!parseStrictInt(val, ctx.fhMinLine)
          || ctx.fhMinLine < 0
          || ctx.fhMinLine > das::FH_MAX_SUPPORTED_LINES) {
        fprintf(stderr, "das_inspector: invalid --fh-min-line (expected 0..%d)\n",
                das::FH_MAX_SUPPORTED_LINES);
        return 1;
      }
      hasFhMinLineFlag = true;
      continue;
    }
    if (tryPrefix(arg, "--out-margin-fh=", val)) {
      if (!markUniqueFlag(seenFlags, "--out-margin-fh")) {
        return 1;
      }
      if (!parseStrictNonNegDoubleOrInf(val, ctx.defaultMarginFh)) {
        fprintf(stderr, "das_inspector: invalid --out-margin-fh (expected non-negative float or "
                        "inf)\n");
        return 1;
      }
      hasOutMarginFhFlag = true;
      continue;
    }
    fprintf(stderr, "das_inspector: unknown option '%.*s'\n", static_cast<int>(arg.size()),
            arg.data());
    printUsage(stderr, argv[0]);
    return 1;
  }

  if (hasSingleFlag && hasDualFlag) {
    fprintf(stderr, "das_inspector: cannot mix single-regime (--tb*/--nn*) with dual-regime "
                    "(--tb*-l18/--nn*-l18/--tb*-l19/--nn*-l19) flags\n");
    return 1;
  }

  // Auto-detect SRTBN002 / SRNNN002 on single-regime --tb / --nn flags.
  bool singleTbIsNnb = false;
  bool singleNnIsNnb = false;
  if (!rawSingleTbPath.empty()) {
    const std::string magic = das::peekFileMagic(rawSingleTbPath);
    if (magic.empty()) {
      fprintf(stderr, "das_inspector: failed to open or read header of --tb: %s\n",
              rawSingleTbPath.c_str());
      return 1;
    }
    if (magic == std::string(das::NNB_TB_MAGIC, 8)) {
      if (!ctx.configuredNnbTbPath.empty()) {
        fprintf(stderr, "das_inspector: --tb is SRTBN002 and cannot be combined with --tb-nnb\n");
        return 1;
      }
      ctx.configuredNnbTbPath = rawSingleTbPath;
      singleTbIsNnb = true;
    } else {
      ctx.configuredTbPath = rawSingleTbPath;
    }
  }
  if (!rawSingleNnPath.empty()) {
    const std::string magic = das::peekFileMagic(rawSingleNnPath);
    if (magic.empty()) {
      fprintf(stderr, "das_inspector: failed to open or read header of --nn: %s\n",
              rawSingleNnPath.c_str());
      return 1;
    }
    if (magic == std::string(das::NN_NNB_FILE_MAGIC, 8)
        || magic == std::string(das::NN_NNB_FH_FILE_MAGIC, 8)) {
      if (!ctx.configuredNnbNnPath.empty()) {
        fprintf(stderr, "das_inspector: --nn is NNB NNUE and cannot be combined with --nn-nnb\n");
        return 1;
      }
      ctx.configuredNnbNnPath = rawSingleNnPath;
      singleNnIsNnb = true;
    } else {
      ctx.configuredNnPath = rawSingleNnPath;
    }
  }
  if (!rawSingleTbPath.empty() && !rawSingleNnPath.empty() && singleTbIsNnb != singleNnIsNnb) {
    fprintf(stderr, "das_inspector: --tb and --nn have conflicting play modes (use --tb-nnb/"
                    "--nn-nnb alongside NB flags to load both simultaneously)\n");
    return 1;
  }
  if ((singleTbIsNnb || singleNnIsNnb)
      && (!ctx.configuredFhTbPath.empty() || !ctx.configuredFhNnPath.empty())) {
    fprintf(stderr, "das_inspector: cannot combine NNB --tb/--nn with --tb-fh/--nn-fh\n");
    return 1;
  }

  if (ctx.nnbAllOutPly3BeamK1 > 0 && ctx.nnbAllOutPly2TopK < ctx.nnbAllOutPly3BeamK1) {
    fprintf(stderr,
            "das_inspector: --allout-ply3-beam K1 (%d) requires --allout-ply2-top-k >= K1 (%d)\n",
            ctx.nnbAllOutPly3BeamK1, ctx.nnbAllOutPly2TopK);
    return 1;
  }
  if ((hasAllOutPly2Flag || hasAllOutPly3Flag) && !ctx.isNnbConfigured()) {
    fprintf(stderr, "das_inspector: --allout-ply2-top-k/--allout-ply3-beam require an NNB model "
                    "(--tb-nnb/--nn-nnb or SRTBN002/SRNNN002)\n");
    return 1;
  }
  if (hasTransBlendFlag && ctx.transBlendStart > 0 && !hasDualFlag) {
    fprintf(stderr,
            "das_inspector: --trans-blend-start > 0 requires dual-regime L18 + L19 flags\n");
    return 1;
  }
  if (hasTransBlendModeFlag && ctx.transBlendStart <= 0) {
    fprintf(stderr, "das_inspector: --trans-blend-mode requires --trans-blend-start > 0\n");
    return 1;
  }
  if (hasDualFlag) {
    if (levelExplicit) {
      fprintf(stderr, "das_inspector: cannot combine --level with dual-regime flags\n");
      return 1;
    }
    if (ctx.configuredTbPath.empty()
        && ctx.configuredFhTbPath.empty()
        && ctx.configuredNnPath.empty()) {
      fprintf(stderr,
              "das_inspector: dual regime requires --tb-l18, --tb-fh-l18, and/or --nn-l18\n");
      return 1;
    }
    if (ctx.configuredTbL19Path.empty()
        && ctx.configuredFhTbL19Path.empty()
        && ctx.configuredNnL19Path.empty()) {
      fprintf(stderr,
              "das_inspector: dual regime requires --tb-l19, --tb-fh-l19, and/or --nn-l19\n");
      return 1;
    }
    ctx.dualRegime = true;
    ctx.level = 18;
  }
  if (hasPlayModeFlag) {
    if (ctx.defaultPlayMode == das::PlayMode::NextBox
        && (singleTbIsNnb || singleNnIsNnb || (!ctx.isNbConfigured() && ctx.isNnbConfigured()))) {
      fprintf(stderr, "das_inspector: --play-mode=nb conflicts with NNB-only model flags\n");
      return 1;
    }
    if (ctx.defaultPlayMode == das::PlayMode::NoNextBox
        && !ctx.isNnbConfigured()
        && ctx.isNbConfigured()) {
      fprintf(stderr, "das_inspector: --play-mode=nnb conflicts with NB-only model flags\n");
      return 1;
    }
  } else {
    ctx.defaultPlayMode = (!ctx.isNbConfigured() && ctx.isNnbConfigured())
                              ? das::PlayMode::NoNextBox
                              : das::PlayMode::NextBox;
  }

  std::string err;
  if (ctx.isNbConfigured() || ctx.isNnbConfigured()) {
    if (!ctx.reloadConfigured(&err)) {
      fprintf(stderr, "das_inspector: %s\n", err.c_str());
      return 1;
    }
  }
  if (hasFhMinLineFlag && ctx.fhMinLine > 0 && !ctx.anyFhLoaded()) {
    fprintf(stderr, "das_inspector: --fh-min-line requires a loaded SRTBS001 tablebase\n");
    return 1;
  }
  if (hasOutMarginFhFlag && !ctx.anyFhLoaded()) {
    fprintf(stderr, "das_inspector: --out-margin-fh requires a loaded SRTBS001 tablebase\n");
    return 1;
  }
  if (!ctx.dualRegime && ctx.isTbLoaded() && levelExplicit) {
    const int loadedLevel = ctx.primaryRegime().tbLevel();
    if (loadedLevel != ctx.level) {
      fprintf(stderr, "das_inspector: --level=%d does not match loaded tablebase level (%d)\n",
              ctx.level, loadedLevel);
      return 1;
    }
  }
  if (ctx.isNnbTbLoaded() && levelExplicit && ctx.nnbTb.level() != ctx.nnbLevel) {
    fprintf(stderr, "das_inspector: --level=%d does not match loaded NNB tablebase level (%d)\n",
            ctx.nnbLevel, ctx.nnbTb.level());
    return 1;
  }

  auto logRegime = [&](const char *tag, const das::InspectorRegimeView &r,
                       const std::string &tbPath, const std::string &nnPath,
                       const std::string &fhTbPath, const std::string &fhNnPath) {
    if (r.hasRtTb()) {
      printf("das_inspector [%s]: loaded SRTBV004 (%llu boards, L%d, K=%d, rt=%df, rng=%s, "
             "gamma=%.4f [%s], E[V(0,full)]=%.5f, res=%.2e) from %s\n",
             tag, static_cast<unsigned long long>(r.rtTb->size()), r.tbLevel(), r.numDasBuckets(),
             ctx.rtMoveCfg.reactionTime, das::rngModeName(r.rngMode()), r.gamma(),
             das::discountModeName(r.discountMode()), r.emptyBoardValue(), r.bellmanResidual(),
             tbPath.c_str());
    } else if (r.hasV3Tb()) {
      printf("das_inspector [%s]: loaded SRTBV003 (%llu boards, L%d, %s, rng=%s, gamma=%.4f [%s], "
             "E[V(0)]=%.5f, res=%.2e) from %s\n",
             tag, static_cast<unsigned long long>(r.tb->size()), r.tbLevel(),
             das::inputSpeedName(r.tb->inputSpeed()), das::rngModeName(r.rngMode()), r.gamma(),
             das::discountModeName(r.discountMode()), r.emptyBoardValue(), r.bellmanResidual(),
             tbPath.c_str());
    }
    if (r.hasFhTb()) {
      const std::string &fhSrc = fhTbPath.empty() ? tbPath : fhTbPath;
      printf("das_inspector [%s FH]: loaded SRTBS001 (%llu boards, L%d, K=%d, rt=%df, rng=%s, "
             "lines=%d..%d [active>=%d] -> term=%d, slices=%u, mFh=%.4f) from %s\n",
             tag, static_cast<unsigned long long>(r.fhTb->size()), r.fhTb->levelBand(),
             r.fhTb->numDasBuckets(), ctx.rtMoveCfg.reactionTime,
             das::rngModeName(r.fhTb->rngMode()), r.fhTb->minLines(), r.fhTb->maxLines(),
             ctx.effectiveFhMinLine(r), r.fhTb->terminalLines(), r.fhTb->numSlices(),
             ctx.defaultMarginFh, fhSrc.c_str());
    }
    if (r.hasNn()) {
      printf("das_inspector [%s]: loaded TinyDasNet (%dx%d -> %d, %zu params, %.1f KB, %s, rng=%s) "
             "from %s\n",
             tag, r.nn->h1, r.nn->h2, r.nn->outDim, r.nn->params.size(),
             static_cast<double>(r.nn->params.size() * sizeof(float)) / 1024.0,
             das::inputSpeedName(r.nn->inputSpeed), das::rngModeName(r.nn->rngMode),
             nnPath.c_str());
    }
    if (r.hasFhNn()) {
      const std::string &fhNnSrc = fhNnPath.empty() ? nnPath : fhNnPath;
      printf("das_inspector [%s FH]: loaded %s (%dx%d -> %d, %zu params, %.1f KB, rng=%s) "
             "from %s\n",
             tag, r.nnFh->formatMagicTag(), r.nnFh->h1, r.nnFh->h2, r.nnFh->outDim,
             r.nnFh->params.size(),
             static_cast<double>(r.nnFh->params.size() * sizeof(float)) / 1024.0,
             das::rngModeName(r.nnFh->rngMode), fhNnSrc.c_str());
    }
  };
  if (ctx.dualRegime) {
    logRegime("L18", ctx.primaryRegime(), ctx.configuredTbPath, ctx.configuredNnPath,
              ctx.configuredFhTbPath, ctx.configuredFhNnPath);
    logRegime("L19+", ctx.l19Regime(), ctx.configuredTbL19Path, ctx.configuredNnL19Path,
              ctx.configuredFhTbL19Path, ctx.configuredFhNnL19Path);
    if (ctx.transBlendStart > 0) {
      printf("das_inspector [Blend]: linear L18->L19 blend active on lines %d..129 "
             "(--trans-blend-start=%d --trans-blend-mode=%s)\n",
             ctx.transBlendStart + 1, ctx.transBlendStart,
             das::transBlendModeName(ctx.transBlendMode));
    }
  } else {
    logRegime("Single", ctx.primaryRegime(), ctx.configuredTbPath, ctx.configuredNnPath,
              ctx.configuredFhTbPath, ctx.configuredFhNnPath);
  }
  if (ctx.isNnbTbLoaded()) {
    printf("das_inspector [NNB]: loaded SRTBN002 (%llu boards, L%d, rng=%s, gamma=%.4f [%s], "
           "E[V(0)]=%.5f, res=%.2e) from %s\n",
           static_cast<unsigned long long>(ctx.nnbTb.size()), ctx.nnbTb.level(),
           das::rngModeName(ctx.nnbTb.rngMode()), ctx.nnbTb.gamma(),
           das::discountModeName(ctx.nnbTb.discountMode()), ctx.nnbTb.emptyBoardValue(),
           ctx.nnbTb.bellmanResidual(), ctx.configuredNnbTbPath.c_str());
  }
  if (ctx.isNnbNnLoaded()) {
    printf("das_inspector [NNB]: loaded SRNNN002 (fv=%u, %dx%dx%d -> %d, %zu params, %.1f KB, "
           "rng=%s) from %s\n",
           ctx.nnbNn.featureVersion, ctx.nnbNn.inDim, ctx.nnbNn.h1, ctx.nnbNn.h2, ctx.nnbNn.outDim,
           ctx.nnbNn.params.size(),
           static_cast<double>(ctx.nnbNn.params.size() * sizeof(float)) / 1024.0,
           das::rngModeName(ctx.nnbNn.rngMode), ctx.configuredNnbNnPath.c_str());
  }
  if (ctx.isNnbLoaded() && (ctx.nnbAllOutPly2TopK > 0 || ctx.nnbAllOutPly3BeamK1 > 0)) {
    const std::string p2Tag =
        das::cli::formatAllOutPly2Tag(ctx.nnbAllOutPly2TopK, das::ALL_OUT_PLY2_ALL_MOVES);
    printf("das_inspector [NNB]: search defaults (%s%s%s)\n",
           p2Tag.empty() ? "allOutPly2=off" : p2Tag.c_str(),
           ctx.nnbAllOutPly3BeamK1 > 0 ? ", allOutPly3=" : "",
           ctx.nnbAllOutPly3BeamK1 > 0 ? (std::to_string(ctx.nnbAllOutPly3BeamK1)
                                          + "x"
                                          + std::to_string(ctx.nnbAllOutPly3BeamK2))
                                             .c_str()
                                       : "");
  }

  const SocketFd listenFd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (listenFd == INVALID_SOCK) {
    perror("das_inspector: socket");
    return 1;
  }
  setListenReuseAddr(listenFd);

  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = htons(static_cast<uint16_t>(port));
  if (::bind(listenFd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) {
    perror("das_inspector: bind");
    closeSocket(listenFd);
    return 1;
  }
  if (::listen(listenFd, LISTEN_BACKLOG) != 0) {
    perror("das_inspector: listen");
    closeSocket(listenFd);
    return 1;
  }

  const std::string htmlPath = defaultHtmlPath();
  printf("das_inspector: listening on http://127.0.0.1:%d/ (inputSpeed=%s)\n", port,
         das::inputSpeedName(ctx.inputSpeed));
  fflush(stdout);

  for (;;) {
    const SocketFd clientFd = ::accept(listenFd, nullptr, nullptr);
    if (clientFd == INVALID_SOCK) {
      if (isInterruptedAccept())
        continue;
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
      continue;
    }
    handleConnection(clientFd, ctx, htmlPath);
    closeSocket(clientFd);
  }
}
