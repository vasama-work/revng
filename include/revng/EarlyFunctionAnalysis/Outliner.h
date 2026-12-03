#pragma once

//
// This file is distributed under the MIT License. See LICENSE.md for details.
//

#include <optional>

#include "llvm/IR/Module.h"
#include "llvm/Support/ModRef.h"
#include "llvm/Transforms/Utils/CodeExtractor.h"

#include "revng/BasicAnalyses/RootFunction.h"
#include "revng/EarlyFunctionAnalysis/FunctionSummaryOracle.h"
#include "revng/EarlyFunctionAnalysis/TemporaryOpaqueFunction.h"
#include "revng/Model/FunctionTags.h"
#include "revng/Model/NamedTypedRegister.h"
#include "revng/Support/OpaqueFunctionsPool.h"
#include "revng/Support/UniqueValuePtr.h"

namespace efa {

class CallHandler;
class OutlinedFunctionsMap;

/// An outlined function helper object.
struct OutlinedFunction {
public:
  MetaAddress Address;

  /// The marker for indirect jumps
  // NOTE: do not move this field, F holds a reference to it and therefore it
  //       needs to be destroyed first.
  UniqueValuePtr<llvm::Function> IndirectBranchInfoMarker;

  /// The actual LLVM outlined function
  UniqueValuePtr<llvm::Function> Function;

  // Special blocks
  llvm::BasicBlock *AnyPCCloned = nullptr;
  llvm::BasicBlock *UnexpectedPCCloned = nullptr;

  std::vector<MetaAddress> InlinedFunctionsByIndex = { MetaAddress::invalid() };

public:
  OutlinedFunction() = default;

  OutlinedFunction(const OutlinedFunction &Other) = delete;
  OutlinedFunction &operator=(const OutlinedFunction &) = delete;

  OutlinedFunction(OutlinedFunction &&Other) { *this = std::move(Other); }

  OutlinedFunction &operator=(OutlinedFunction &&Other) {
    if (this != &Other) {
      Address = Other.Address;
      Function = std::move(Other.Function);
      IndirectBranchInfoMarker = std::move(Other.IndirectBranchInfoMarker);
      AnyPCCloned = Other.AnyPCCloned;
      UnexpectedPCCloned = Other.UnexpectedPCCloned;
      InlinedFunctionsByIndex = Other.InlinedFunctionsByIndex;

      Other.Address = MetaAddress::invalid();
      Other.Function = nullptr;
      Other.IndirectBranchInfoMarker.reset();
      Other.AnyPCCloned = nullptr;
      Other.UnexpectedPCCloned = nullptr;
    }
    return *this;
  }

public:
  llvm::Function *releaseFunction() {
    auto *ToReturn = Function.release();
    Function = nullptr;
    return ToReturn;
  }
};

/// The part of an Outliner's state that is built from the whole module: the
/// analysis cache of root and the pool of opaque return-address functions.
///
/// Building it costs time proportional to the size of root and of the module,
/// so several Outliners used one after the other on the same module can share
/// one instead of each building its own (see Isolate). This is equivalent:
///
/// * Outliner::outline only extracts *clones* of root's blocks and never
///   changes the original ones, which are what the cache describes;
/// * the pool records the existing opaque return-address functions on
///   construction, and the ones it creates afterwards. So it holds the same
///   functions that a new pool, initialized from the module, would find, as
///   long as no one else creates or deletes them.
class OutlinerSharedState {
private:
  friend class Outliner;

  /// Analysis cache of root's blocks, used by CodeExtractor
  llvm::CodeExtractorAnalysisCache CEAC;

  OpaqueFunctionsPool<llvm::Type *> OpaqueReturnAddress;

public:
  explicit OutlinerSharedState(llvm::Module &M) :
    CEAC(*M.getFunction("root")), OpaqueReturnAddress(&M, false) {
    using namespace llvm;
    auto Effects = MemoryEffects::inaccessibleMemOnly(llvm::ModRefInfo::Ref);
    OpaqueReturnAddress.setMemoryEffects(Effects);
    OpaqueReturnAddress.addFnAttribute(Attribute::NoUnwind);
    OpaqueReturnAddress.addFnAttribute(Attribute::WillReturn);
    OpaqueReturnAddress.setTags({ &FunctionTags::OpaqueReturnAddressFunction,
                                  &FunctionTags::UniquedByPrototype });
    OpaqueReturnAddress
      .initializeFromReturnType(FunctionTags::OpaqueReturnAddressFunction);
  }

  OutlinerSharedState(const OutlinerSharedState &) = delete;
  OutlinerSharedState &operator=(const OutlinerSharedState &) = delete;
  OutlinerSharedState(OutlinerSharedState &&) = delete;
  OutlinerSharedState &operator=(OutlinerSharedState &&) = delete;

public:
  /// The only way CodeExtractor can change root, other than the extracted
  /// clones, is moving allocas used only by the extracted code. Sharing the
  /// cache is equivalent only if root has none.
  bool canBeShared() const { return CEAC.getAllocas().empty(); }
};

/// This class, given an Oracle, can outline functions from root
class Outliner {
private:
  llvm::Module &M;
  RootFunction &RootF;
  const CSVGlobals &Globals;
  FunctionSummaryOracle &Oracle;

  /// UnexpectedPCMarker is used to indicate that `unexpectedpc` basic
  /// block of a function to inline need to be adjusted to jump to
  /// `unexpectedpc` of their caller.
  TemporaryOpaqueFunction UnexpectedPCMarker;

  /// Our own state, or a shared one (see OutlinerSharedState)
  std::optional<OutlinerSharedState> OwnedState;
  OutlinerSharedState &State;

public:
  Outliner(llvm::Module &M,
           RootFunction &RootF,
           const CSVGlobals &Globals,
           FunctionSummaryOracle &Oracle) :
    Outliner(M, RootF, Globals, Oracle, nullptr) {}

  // State might refer to OwnedState
  Outliner(const Outliner &) = delete;
  Outliner &operator=(const Outliner &) = delete;
  Outliner(Outliner &&) = delete;
  Outliner &operator=(Outliner &&) = delete;

  /// Use \p SharedState, if not null, instead of building one. It must have
  /// been built for \p M, must outlive this Outliner, and must be used by one
  /// Outliner at a time.
  Outliner(llvm::Module &M,
           RootFunction &RootF,
           const CSVGlobals &Globals,
           FunctionSummaryOracle &Oracle,
           OutlinerSharedState *SharedState) :
    M(M),
    RootF(RootF),
    Globals(Globals),
    Oracle(Oracle),
    UnexpectedPCMarker(initializeUnexpectedPCMarker(M)),
    OwnedState(),
    State(SharedState != nullptr ? *SharedState : OwnedState.emplace(M)) {}

public:
  OutlinedFunction outline(const MetaAddress &EntryAddress,
                           CallHandler *TheCallHandler);

private:
  static TemporaryOpaqueFunction initializeUnexpectedPCMarker(llvm::Module &M) {
    return { llvm::FunctionType::get(llvm::Type::getVoidTy(M.getContext()),
                                     false),
             "unexpectedpc_hook",
             &M };
  }

private:
  OutlinedFunction
  outlineFunctionInternal(CallHandler *TheCallHandler,
                          const MetaAddress &EntryAddress,
                          OutlinedFunctionsMap &FunctionsToInline);

  /// \return a description of the call and boolean indicating whether the call
  ///         site is a tail call or not.
  std::pair<const FunctionSummary *, bool>
  getCallSiteInfo(MetaAddress CallerFunction,
                  llvm::BasicBlock *CallerBlock,
                  llvm::CallInst *FunctionCall,
                  llvm::CallInst *JumpToSymbol,
                  MetaAddress Callee);

  void integrateFunctionCallee(CallHandler *TheCallHandler,
                               MetaAddress Caller,
                               llvm::BasicBlock *CallerBlock,
                               llvm::CallInst *FunctionCall,
                               llvm::CallInst *JumpToSymbol,
                               MetaAddress Callee,
                               OutlinedFunctionsMap &FunctionsToInline);

  llvm::Function *
  createFunctionToInline(CallHandler *TheCallHandler,
                         const MetaAddress &Entry,
                         OutlinedFunctionsMap &FunctionsToInline);

  void createAnyPCHooks(CallHandler *TheCallHandler, OutlinedFunction *F);
};

} // namespace efa
