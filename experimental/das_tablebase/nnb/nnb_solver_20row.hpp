#ifndef DAS_TABLEBASE_NNB_SOLVER_20ROW_HPP
#define DAS_TABLEBASE_NNB_SOLVER_20ROW_HPP

// TODO(unification): Remove thin forwarder once nnb/ CLIs fold into unified entrypoints.

#include "../solver_20row.hpp"

namespace das::nnb {

using das::evaluateSoftBoundaryMcNnb20;
using das::NoOpNnbBoundaryEval20;
using das::solve20NnbMPI;
using das::summarizeMaxValueBoardNnb20;

// TODO(unification): Remove NnbSolveConfig20 wrapper once nnb/ callers use das::SolveConfig20.
struct NnbSolveConfig20 {
  SolveConfig20 base{};
  double initScale = 1.0;

  NnbSolveConfig20() { base.autoDiskThresholdBoards = NNB_DEFAULT_AUTO_DISK_THRESHOLD_BOARDS; }
};

template <typename BoundaryFn = NoOpNnbBoundaryEval20>
inline SolveResult20 solve20NnbMPI(const std::vector<BoardKey> &sortedKeys,
                                   const NnbSolveConfig20 &cfg,
                                   const BoundaryFn &boundaryFn = NoOpNnbBoundaryEval20{},
                                   const MappedNnbTablebase *initTb = nullptr) {
  SolveConfig20 merged = cfg.base;
  merged.initScale = cfg.initScale;
  return das::solve20NnbMPI(sortedKeys, merged, boundaryFn, initTb);
}

} // namespace das::nnb

#endif // DAS_TABLEBASE_NNB_SOLVER_20ROW_HPP
