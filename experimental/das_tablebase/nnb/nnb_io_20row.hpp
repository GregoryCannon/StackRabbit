#ifndef DAS_TABLEBASE_NNB_IO_20ROW_HPP
#define DAS_TABLEBASE_NNB_IO_20ROW_HPP

// TODO(unification): Remove thin forwarder once nnb/ CLIs fold into unified entrypoints.

#include "../tablebase_io_20row.hpp"

#include <cstring>
#include <string>
#include <vector>

namespace das::nnb {

using das::IndexedNnbTablebase;
using das::isValidNnbValuesPerBoard;
using das::makeNnbHeader;
using das::MappedNnbTablebase;
using das::NNB_TB_MAGIC;
using das::NnbTablebaseHeader;
using das::PackedNnbPieceRecord;
using das::writeNnbTablebase;

// Loads strictly sorted BoardKeys from SRSTV002 or SRTBN002; rejects all other tablebase magics.
inline bool loadBoardKeysFromStatesOrNnbTb(const std::string &path, std::vector<BoardKey> &outKeys,
                                           std::string *errOut = nullptr) {
  const std::string magic = das::peekFileMagic(path);
  if (magic.size() != sizeof(STATES_V2_MAGIC)) {
    if (errOut) {
      *errOut = "Failed to read 8-byte input magic: " + path;
    }
    return false;
  }
  if (std::memcmp(magic.data(), STATES_V2_MAGIC, sizeof(STATES_V2_MAGIC)) != 0
      && std::memcmp(magic.data(), NNB_TB_MAGIC, sizeof(NNB_TB_MAGIC)) != 0) {
    if (errOut) {
      *errOut = "Unrecognized NNB input magic (expected SRSTV002 or SRTBN002): " + path;
    }
    return false;
  }
  return das::loadInputBoardKeysAnyFormat(path, outKeys, errOut);
}

} // namespace das::nnb

#endif // DAS_TABLEBASE_NNB_IO_20ROW_HPP
