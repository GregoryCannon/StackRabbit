#ifndef DAS_TABLEBASE_NNB_CLI_UTILS_HPP
#define DAS_TABLEBASE_NNB_CLI_UTILS_HPP

// TODO(unification): Remove thin forwarder once nnb/ CLIs fold into unified entrypoints.

#include "../cli_utils_20row.hpp"

namespace das::nnb::cli {

using das::cli::formatAllOutPly2Tag;
using das::cli::markUniqueFlag;
using das::cli::parseAllOutPly2TopK;
using das::cli::parseNonEmptyPath;
using das::cli::parsePlayMode;
using das::cli::parsePly3Beam;
using das::cli::parseStrictDouble;
using das::cli::parseStrictInt;
using das::cli::parseStrictNonNegDoubleOrInf;
using das::cli::tryPrefix;

} // namespace das::nnb::cli

#endif // DAS_TABLEBASE_NNB_CLI_UTILS_HPP
