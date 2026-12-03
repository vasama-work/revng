#pragma once

//
// This file is distributed under the MIT License. See LICENSE.md for details.
//

#include <map>
#include <vector>

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SetVector.h"

#include "revng/ADT/ConstantRangeSet.h"
#include "revng/MFP/Graph.h"
#include "revng/MFP/MFP.h"
#include "revng/ValueMaterializer/ControlFlowEdgesGraph.h"
#include "revng/ValueMaterializer/DataFlowRangeAnalysis.h"

namespace llvm {
class Instruction;
class LazyValueInfo;
class DominatorTree;
} // namespace llvm

class DataFlowGraph;

/// Provides, for a given instruction, the instructions whose constraints can be
/// used for it, if we're allowed to zero-extend constraints: the instruction
/// itself, its truncated versions and their zero-extended versions.
///
/// Collecting them requires walking the users of the instruction, which can be
/// expensive (in the root function some values have 100k+ users). This class
/// caches the results, so that they can be shared across multiple runs of
/// AdvancedValueInfo on the same function, as long as the IR does not change.
class AVICandidatesCache {
public:
  using CandidatesSet = llvm::SmallSetVector<llvm::Instruction *, 4>;

private:
  /// Note: this map is only used for lookups, never iterated upon
  llvm::DenseMap<llvm::Instruction *, CandidatesSet> Cache;

public:
  /// \note the returned reference is invalidated by the next call
  const CandidatesSet &get(llvm::Instruction *I);
};

class AdvancedValueInfoMFI {
public:
  using LatticeElement = std::map<llvm::Instruction *, ConstantRangeSet>;
  using GraphType = const ControlFlowEdgesGraph *;
  using Label = const ControlFlowEdgesGraph::Node *;
  using ResultsMap = std::map<Label, mfp::MFPResult<LatticeElement>>;
  using InstructionsSet = llvm::SmallPtrSetImpl<llvm::Instruction *>;
  using ExtraStateType = mfp::NoExtraState;

private:
  /// An instruction whose range we track, along with the instructions whose
  /// constraints can be used for it: the instruction itself and, if requested,
  /// its truncated and zero-extended versions.
  struct TrackedInstruction {
    llvm::Instruction *I = nullptr;
    AVICandidatesCache::CandidatesSet Candidates;
  };

private:
  llvm::LazyValueInfo &LVI;
  DataFlowRangeAnalysis &DFRA;
  const llvm::DominatorTree &DT;
  llvm::Instruction *Context;

  /// Computed once in the constructor, since the transfer function runs many
  /// times.
  std::vector<TrackedInstruction> TrackedInstructions;

public:
  /// \p CandidatesCache if not null, it's used to obtain the candidates of each
  ///    instruction in \p Instructions when \p ZeroExtendConstraints is true.
  AdvancedValueInfoMFI(llvm::LazyValueInfo &LVI,
                       DataFlowRangeAnalysis &DFRA,
                       const llvm::DominatorTree &DT,
                       llvm::Instruction *Context,
                       InstructionsSet &Instructions,
                       bool ZeroExtendConstraints,
                       AVICandidatesCache *CandidatesCache);

public:
  LatticeElement combineValues(const LatticeElement &LHS,
                               const LatticeElement &RHS) const;

  bool isLessOrEqual(const LatticeElement &LHS,
                     const LatticeElement &RHS) const;

  LatticeElement applyTransferFunction(Label L,
                                       const LatticeElement &E,
                                       mfp::NoExtraState &) const;

public:
  static void dump(GraphType CFEG, const ResultsMap &AllResults);
};

static_assert(mfp::MonotoneFrameworkInstance<AdvancedValueInfoMFI>);

/// \p DFG the data flow graph containing the instructions we're interested in.
/// \p Context the position in the function for the current query.
/// \p CandidatesCache optional cache to share across runs on the same function,
///    see AVICandidatesCache.
std::tuple<
  std::map<llvm::Instruction *, ConstantRangeSet>,
  ControlFlowEdgesGraph,
  std::map<const ForwardNode<ControlFlowEdgesNode> *,
           mfp::MFPResult<std::map<llvm::Instruction *, ConstantRangeSet>>>>
runAVI(const DataFlowGraph &DFG,
       llvm::Instruction *Context,
       const llvm::DominatorTree &DT,
       llvm::LazyValueInfo &LVI,
       DataFlowRangeAnalysis &DFRA,
       bool ZeroExtendConstraints,
       AVICandidatesCache *CandidatesCache = nullptr);

template<>
void mfp::dump(llvm::raw_ostream &Stream,
               unsigned Indent,
               const std::map<llvm::Instruction *, ConstantRangeSet> &Element);

template<>
void mfp::dumpLabel(llvm::raw_ostream &Stream,
                    const ControlFlowEdgesGraph::Node *const &Label);
