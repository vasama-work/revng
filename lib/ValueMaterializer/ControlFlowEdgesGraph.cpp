//
// This file is distributed under the MIT License. See LICENSE.md for details.
//

#include "llvm/IR/AssemblyAnnotationWriter.h"
#include "llvm/IR/CFG.h"
#include "llvm/IR/Instructions.h"
#include "llvm/Support/FormattedStream.h"
#include "llvm/Support/GraphWriter.h"

#include "revng/Support/DOTGraphTraits.h"
#include "revng/Support/IRHelpers.h"
#include "revng/ValueMaterializer/ControlFlowEdgesGraph.h"

using namespace llvm;

std::string ControlFlowEdgesNode::toString() const {
  revng_assert(Source != nullptr);
  std::string Result = getName(Source);
  if (Destination != nullptr)
    Result += " -> " + getName(Destination);
  return Result;
}

void ControlFlowEdgesGraph::dump() const {
  WriteGraph(this, "cfeg");
}

using BlockSet = SmallPtrSetImpl<BasicBlock *>;

/// The successors of \p BB that are in \p NodeSet, in successor order and with
/// repetitions (several cases of a switch can have the same destination), i.e.,
/// `successors(BB)` filtered by \p NodeSet.
///
/// When \p BB ends with a switch with more successors than \p NodeSet has
/// blocks (e.g., the dispatcher), the blocks of \p NodeSet among them are found
/// through their uses, rather than by scanning all the successors, unless that
/// turns out to cost more than the scan.
static SmallVector<BasicBlock *, 4> successorsInSet(BasicBlock *BB,
                                                    const BlockSet &NodeSet) {
  SmallVector<BasicBlock *, 4> Result;

  auto *Switch = dyn_cast_or_null<SwitchInst>(BB->getTerminator());
  if (Switch != nullptr and Switch->getNumSuccessors() > NodeSet.size()) {
    // The uses of the blocks of NodeSet as destinations of Switch, as
    // (successor index, destination)
    SmallVector<std::pair<unsigned, BasicBlock *>, 4> Destinations;
    size_t Budget = Switch->getNumSuccessors();
    bool WithinBudget = true;
    for (BasicBlock *Candidate : NodeSet) {
      for (const Use &U : Candidate->uses()) {
        if (Budget == 0) {
          WithinBudget = false;
          break;
        }
        --Budget;

        if (U.getUser() == Switch) {
          // Operand 1 is the default destination, i.e., successor 0, and
          // operand 2 * I + 3 is the destination of case I, i.e., successor
          // I + 1: see SwitchInst::getSuccessor
          unsigned OperandNumber = U.getOperandNo();
          revng_assert(OperandNumber % 2 == 1);
          unsigned Index = (OperandNumber - 1) / 2;
          revng_assert(Switch->getSuccessor(Index) == Candidate);
          Destinations.emplace_back(Index, Candidate);
        }
      }

      if (not WithinBudget)
        break;
    }

    if (WithinBudget) {
      // Each successor index appears once
      llvm::sort(Destinations, [](const auto &LHS, const auto &RHS) {
        return LHS.first < RHS.first;
      });
      for (const auto &[Index, Destination] : Destinations)
        Result.push_back(Destination);
      return Result;
    }
  }

  for (BasicBlock *Destination : successors(BB))
    if (NodeSet.contains(Destination))
      Result.push_back(Destination);

  return Result;
}

ControlFlowEdgesGraph
ControlFlowEdgesGraph::fromNodeSet(const BlockSet &NodeSet) {
  using namespace llvm;

  ControlFlowEdgesGraph Result;

  auto GetNode = [&Result](BasicBlock *BB) -> Node * {
    auto It = Result.NodeMap.find(BB);
    if (It != Result.NodeMap.end())
      return It->second;
    else
      return Result.NodeMap[BB] = Result.addNode(BB);
  };

  // Create nodes for blocks
  for (BasicBlock *BB : NodeSet) {
    // Get/create node for block
    Node *Source = GetNode(BB);

    for (BasicBlock *Destination : successorsInSet(BB, NodeSet)) {
      // Create node representing the edge on the CFG and connect it
      Node *EdgeNode = Result.addNode(BB, Destination);
      Source->addSuccessor(EdgeNode);
      EdgeNode->addSuccessor(GetNode(Destination));
    }
  }

  return Result;
}

class HighlightInstructions : public AssemblyAnnotationWriter {
public:
  using InstructionSet = SmallPtrSetImpl<Instruction *>;

private:
  const InstructionSet &Interesting;
  bool Open = false;

public:
  HighlightInstructions(const InstructionSet &Interesting) :
    Interesting(Interesting) {}

  ~HighlightInstructions() { revng_assert(not Open); }

public:
  void emitInstructionAnnot(const Instruction *I,
                            formatted_raw_ostream &Stream) final {
    if (Open) {
      Open = false;
      Stream << "</FONT>";
    }

    if (Interesting.contains(I)) {
      Open = true;
      Stream << "<FONT COLOR=\"RED\">";
    }
  }

  void finish(raw_ostream &Stream) {
    if (Open) {
      Open = false;
      Stream << "</FONT>";
    }
  }
};

using CFEG = ControlFlowEdgesGraph;

/// Put Source and Destination BasicBlocks in the node label
std::string DOTGraphTraits<const CFEG *>::getNodeLabel(const CFEG::Node *Node,
                                                       const CFEG *Graph) {
  std::string Result;

  Result += "<FONT FACE=\"monospace\">";

  if (Node->Destination != nullptr) {
    Result += "From " + getName(Node->Source) + HTMLNewline;
    Result += "  to " + getName(Node->Destination);
  } else {
    {
      HighlightInstructions Highlighter(Graph->interstingInstructions());
      raw_string_ostream Stream(Result);
      Node->Source->print(Stream, &Highlighter);
      Highlighter.finish(Stream);
    }
    replaceAll(Result, "\n", HTMLNewline);
  }

  Result += "</FONT>";

  return Result;
}

std::string
DOTGraphTraits<const CFEG *>::getNodeAttributes(const CFEG::Node *Node,
                                                const CFEG *Graph) {
  std::string Result;

  if (Node->Destination != nullptr)
    Result += "style=dashed";

  return Result;
}
