//
// This file is distributed under the MIT License. See LICENSE.md for details.
//

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/DepthFirstIterator.h"
#include "llvm/ADT/GraphTraits.h"
#include "llvm/ADT/PostOrderIterator.h"
#include "llvm/ADT/STLExtras.h"

#include "revng/ADT/FilteredGraphTraits.h"

#include "DLAStep.h"

namespace dla {

using GT = llvm::GraphTraits<LayoutTypeSystemNode *>;

static bool isInstanceAtOffset0(const GT::EdgeRef &E) {
  if (not isInstanceEdge(E))
    return false;

  return not E.second->getOffsetExpr().Offset;
}

using Instance0Graph = EdgeFilteredGraph<dla::LayoutTypeSystemNode *,
                                         isInstanceAtOffset0>;

using CInstance0Graph = EdgeFilteredGraph<const dla::LayoutTypeSystemNode *,
                                          isInstanceAtOffset0>;

using Instance0Inverse = llvm::Inverse<Instance0Graph>;

using CInstance0Inverse = llvm::Inverse<CInstance0Graph>;

using DFVisitSet = llvm::df_iterator_default_set<const LayoutTypeSystemNode *,
                                                 8>;

static DFVisitSet getGrandParentsAtOffset0(const LayoutTypeSystemNode *N) {

  DFVisitSet Result;
  for ([[maybe_unused]] const auto *_ :
       llvm::depth_first_ext(CInstance0Inverse(N), Result))
    ;
  return Result;
}

static DFVisitSet getChildrenAtOffset0(const LayoutTypeSystemNode *Parent) {
  DFVisitSet Children;
  const auto
    &Instance0SuccessorsRange = llvm::make_filter_range(Parent->Successors,
                                                        isInstanceAtOffset0);
  for (const LayoutTypeSystemNode *Child :
       llvm::make_first_range(Instance0SuccessorsRange))
    Children.insert(Child);
  return Children;
}

static uint64_t getNumChildrenAtOffset0(const LayoutTypeSystemNode *Parent) {
  return getChildrenAtOffset0(Parent).size();
}

/// The nodes that are part of a cycle, i.e. of a strongly connected component
/// of more than one node, looking at all the edges (Tarjan's algorithm,
/// iterative).
static llvm::DenseSet<const LayoutTypeSystemNode *>
getNodesInCycles(const LayoutTypeSystem &TS) {
  using LTSN = LayoutTypeSystemNode;
  llvm::DenseMap<const LTSN *, unsigned> Index;
  llvm::DenseMap<const LTSN *, unsigned> LowLink;
  llvm::DenseSet<const LTSN *> OnStack;
  llvm::SmallVector<const LTSN *> Stack;
  llvm::DenseSet<const LTSN *> Result;

  struct Frame {
    const LTSN *Node;
    LTSN::NeighborsSet::const_iterator NextSuccessor;
  };
  llvm::SmallVector<Frame> Visit;

  const auto Push = [&](const LTSN *N) {
    unsigned I = Index.size();
    Index[N] = I;
    LowLink[N] = I;
    Stack.push_back(N);
    OnStack.insert(N);
    Visit.push_back({ N, N->Successors.begin() });
  };

  for (const LTSN *Start : llvm::nodes(&TS)) {
    if (Index.count(Start))
      continue;

    Push(Start);
    while (not Visit.empty()) {
      Frame &Top = Visit.back();
      if (Top.NextSuccessor != Top.Node->Successors.end()) {
        const LTSN *Child = (Top.NextSuccessor++)->first;
        if (not Index.count(Child))
          Push(Child);
        else if (OnStack.contains(Child))
          LowLink[Top.Node] = std::min(LowLink[Top.Node], Index[Child]);
        continue;
      }

      const LTSN *N = Top.Node;
      Visit.pop_back();
      if (not Visit.empty()) {
        const LTSN *Parent = Visit.back().Node;
        LowLink[Parent] = std::min(LowLink[Parent], LowLink[N]);
      }

      if (LowLink[N] != Index[N])
        continue;

      // N is the root of a strongly connected component: pop it
      bool IsCycle = Stack.back() != N;
      const LTSN *Member = nullptr;
      do {
        Member = Stack.pop_back_val();
        OnStack.erase(Member);
        if (IsCycle)
          Result.insert(Member);
      } while (Member != N);
    }
  }

  return Result;
}

bool PushDownPointers::runOnTypeSystem(LayoutTypeSystem &TS) {

  bool Changed = false;

  if (VerifyLog.isEnabled())
    revng_assert(TS.verifyDAG());

  // A pointer pushed down below Parent points to a grandparent at offset 0 of
  // Parent, other than Parent, and is reachable from Parent: it closes a cycle
  // through Parent. So a Parent that is not part of any cycle has nothing to
  // push down, and we can skip the visit of everything reachable from it,
  // which on large graphs, done for every node, is quadratic.
  //
  // The cycles are computed once, on the graph at the start: pushing down a
  // pointer moves it to a node reachable from its former pointee through
  // instance edges, so nothing becomes reachable that wasn't before, and no
  // new cycle appears.
  const auto NodesInCycles = getNodesInCycles(TS);

  for (LayoutTypeSystemNode *Parent : llvm::nodes(&TS)) {

    if (isInstanceLeaf(Parent))
      continue;

    if (not NodesInCycles.contains(Parent))
      continue;

    revng_assert(not isPointerNode(Parent));

    DFVisitSet GrandParentsAtOffset0 = getGrandParentsAtOffset0(Parent);
    llvm::SmallVector<LayoutTypeSystemNode *, 8> PointersToGrandParents;

    {
      llvm::SmallPtrSet<LayoutTypeSystemNode *, 8> Visited;
      for (LayoutTypeSystemNode *Child :
           llvm::make_first_range(Parent->Successors)) {
        for (LayoutTypeSystemNode *Pointer :
             llvm::post_order_ext(Child, Visited)) {
          if (not isPointerNode(Pointer))
            continue;
          revng_assert(Pointer->Successors.size() == 1);
          LayoutTypeSystemNode *Pointee = Pointer->Successors.begin()->first;
          if (Pointee != Parent and GrandParentsAtOffset0.count(Pointee))
            PointersToGrandParents.push_back(Pointer);
        }
      }
    }

    for (LayoutTypeSystemNode *Pointer : PointersToGrandParents) {
      revng_assert(isPointerNode(Pointer) and Pointer->Successors.size() == 1);
      auto PointerEdgeIt = Pointer->Successors.begin();
      LayoutTypeSystemNode *Pointee = PointerEdgeIt->first;
      LayoutTypeSystemNode *NewPointee = nullptr;
      DFVisitSet Visited = getChildrenAtOffset0(Parent);
      for (LayoutTypeSystemNode *N :
           llvm::depth_first_ext(Instance0Graph(Pointee), Visited)) {
        if (getNumChildrenAtOffset0(N) > 1) {
          NewPointee = N;
          break;
        }
      }

      if (not NewPointee)
        NewPointee = Parent;

      TS.eraseEdge(Pointer, PointerEdgeIt);
      TS.addPointerLink(Pointer, NewPointee);
      Changed = true;
    }
  }

  if (VerifyLog.isEnabled())
    revng_assert(TS.verifyDAG());

  return Changed;
}

} // end namespace dla
