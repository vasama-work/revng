//
// This file is distributed under the MIT License. See LICENSE.md for details.
//

#define BOOST_TEST_MODULE TrackingSession
bool init_unit_test();
#include <chrono>
#include <cstdlib>
#include <functional>
#include <memory>
#include <random>
#include <utility>
#include <vector>

#include "boost/test/unit_test.hpp"

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/raw_ostream.h"

#include "revng/Model/Binary.h"
#include "revng/TupleTree/Tracking.h"
#include "revng/TupleTree/TrackingImpl.h"
#include "revng/TupleTree/TrackingSession.h"
#include "revng/TupleTree/TupleTree.h"
#include "revng/UnitTestHelpers/UnitTestHelpers.h"

//
// Differential test of revng::TrackingSession against the tree-wide
// revng::Tracking functions.
//
// Two identical models go through the same random sequence of reads, pushes,
// pops, DisableTracking guards on subtrees and collects: one with the
// Tracking functions, the other with a TrackingSession. Every collect must
// give the same result.
//
// Some elements are removed from the containers of the two models, and keys
// are picked from a third, complete and untracked, copy of the model: this
// way, some lookups look for keys that don't exist.
//

namespace {

using Clock = std::chrono::steady_clock;

class Differential {
private:
  std::mt19937 RNG;
  const model::Binary &Full;
  const model::Binary &Old;
  const model::Binary &New;
  std::optional<revng::TrackingSession<model::Binary>> Session;

  unsigned Pushes = 0;
  std::vector<std::pair<std::shared_ptr<void>, std::shared_ptr<void>>> Guards;

  /// Reads to repeat later through the same references, without going
  /// through the containers again.
  std::vector<std::function<void()>> Held;

public:
  unsigned Collects = 0;
  size_t ReadPaths = 0;
  size_t ExactPaths = 0;
  Clock::duration OldTime{};
  Clock::duration NewTime{};

public:
  Differential(unsigned Seed,
               const model::Binary &Full,
               const model::Binary &Old,
               const model::Binary &New) :
    RNG(Seed), Full(Full), Old(Old), New(New) {}

  void run(unsigned Steps) {
    timed(OldTime, [&] { revng::Tracking::clearAndResume(Old); });
    timed(NewTime, [&] { Session.emplace(New); });

    for (unsigned I = 0; I < Steps; ++I)
      step();

    // Unwind everything and compare
    while (Pushes > 0)
      pop();
    while (not Guards.empty())
      Guards.pop_back();
    compare();

    // The state left behind must be equivalent too
    Held.clear();
    timed(NewTime, [&] { Session.reset(); });
    timed(OldTime, [&] { revng::Tracking::stop(Old); });
    check(revng::Tracking::collect(Old), revng::Tracking::collect(New));
  }

private:
  template<typename F>
  static void timed(Clock::duration &Total, F &&Callable) {
    auto Start = Clock::now();
    Callable();
    Total += Clock::now() - Start;
  }

  bool chance(unsigned Percent) {
    return std::uniform_int_distribution<unsigned>(0, 99)(RNG) < Percent;
  }

  size_t pick(size_t Size) {
    return std::uniform_int_distribution<size_t>(0, Size - 1)(RNG);
  }

  void step() {
    unsigned Choice = pick(100);
    if (Choice < 35) {
      readTuple(Full, Old, New, 6);
    } else if (Choice < 47) {
      if (not Held.empty())
        Held[pick(Held.size())]();
    } else if (Choice < 59) {
      if (Pushes < 3) {
        timed(OldTime, [&] { revng::Tracking::push(Old); });
        timed(NewTime, [&] { Session->push(); });
        ++Pushes;
      }
    } else if (Choice < 71) {
      if (Pushes > 0)
        pop();
    } else if (Choice < 85) {
      compare();
    } else if (Choice < 93) {
      if (Guards.size() < 3)
        pushGuard();
    } else {
      if (not Guards.empty())
        Guards.pop_back();
    }
  }

  void pop() {
    timed(OldTime, [&] { revng::Tracking::pop(Old); });
    timed(NewTime, [&] { Session->pop(); });
    --Pushes;
  }

  void compare() {
    ReadFields OldResult;
    ReadFields NewResult;
    timed(OldTime, [&] { OldResult = revng::Tracking::collect(Old); });
    timed(NewTime, [&] { NewResult = Session->collect(); });
    check(OldResult, NewResult);
    ++Collects;
    ReadPaths += OldResult.Read.size();
    ExactPaths += OldResult.ExactVectors.size();
  }

  static void dump(llvm::StringRef Name, const ReadFields &Fields) {
    llvm::errs() << Name << ":\n";
    for (const TupleTreePath &Path : Fields.Read)
      llvm::errs() << "  read  " << *pathAsString<model::Binary>(Path) << "\n";
    for (const TupleTreePath &Path : Fields.ExactVectors)
      llvm::errs() << "  exact " << *pathAsString<model::Binary>(Path) << "\n";
  }

  static void check(const ReadFields &OldResult, const ReadFields &NewResult) {
    bool Same = OldResult.Read == NewResult.Read
                and OldResult.ExactVectors == NewResult.ExactVectors;
    if (not Same) {
      dump("Tracking::collect", OldResult);
      dump("TrackingSession::collect", NewResult);
    }
    BOOST_REQUIRE(Same);
  }

  /// DisableTracking on the whole model, or on a function or a type
  /// definition
  void pushGuard() {
    auto Guard = [](const auto &Object) -> std::shared_ptr<void> {
      using T = std::remove_cvref_t<decltype(Object)>;
      return std::make_shared<DisableTracking<T>>(Object);
    };

    switch (pick(3)) {
    case 0:
      Guards.emplace_back(Guard(Old), Guard(New));
      break;

    case 1:
      if (Full.Functions().size() > 0) {
        const model::Function &Function = *std::next(Full.Functions().begin(),
                                                     pick(Full.Functions()
                                                            .size()));
        MetaAddress Key = Function.Entry();
        const model::Function *OldFunction = Old.Functions().tryGet(Key);
        const model::Function *NewFunction = New.Functions().tryGet(Key);
        BOOST_REQUIRE((OldFunction == nullptr) == (NewFunction == nullptr));
        if (OldFunction != nullptr)
          Guards.emplace_back(Guard(*OldFunction), Guard(*NewFunction));
      }
      break;

    case 2:
      if (Full.TypeDefinitions().size() > 0) {
        auto &Element = *std::next(Full.TypeDefinitions().begin(),
                                   pick(Full.TypeDefinitions().size()));
        auto Key = Element->key();
        auto *OldDefinition = Old.TypeDefinitions().tryGet(Key);
        auto *NewDefinition = New.TypeDefinitions().tryGet(Key);
        BOOST_REQUIRE((OldDefinition == nullptr) == (NewDefinition == nullptr));
        if (OldDefinition != nullptr)
          Guards.emplace_back(Guard(*OldDefinition->get()),
                              Guard(*NewDefinition->get()));
      }
      break;
    }
  }

  template<typename T>
  void readTuple(const T &F, const T &X, const T &Y, unsigned Budget) {
    [&]<size_t... I>(std::index_sequence<I...>) {
      (..., readField<T, I>(F, X, Y, Budget));
    }(std::make_index_sequence<std::tuple_size_v<T>>{});
  }

  template<typename T, size_t I>
  void readField(const T &F, const T &X, const T &Y, unsigned Budget) {
    if (not chance(40))
      return;

    // Tracked accessors
    const auto &FieldX = get<I>(X);
    const auto &FieldY = get<I>(Y);
    const auto &FieldF = get<I>(F);

    using FieldType = std::remove_cvref_t<decltype(FieldX)>;
    if constexpr (StrictSpecializationOf<FieldType, UpcastablePointer>) {
      if (Budget > 0)
        readUpcastable(FieldF, FieldX, FieldY, Budget - 1);
    } else if constexpr (TupleSizeCompatible<FieldType>) {
      if (Budget > 0)
        readTuple(FieldF, FieldX, FieldY, Budget - 1);
    } else if constexpr (revng::SetOrKOC<FieldType>) {
      readContainer(FieldF, FieldX, FieldY, Budget);
    }
  }

  template<typename UP>
  void readUpcastable(const UP &F, const UP &X, const UP &Y, unsigned Budget) {
    BOOST_REQUIRE(X.isEmpty() == Y.isEmpty());
    if (X.isEmpty())
      return;

    X.upcast([&](const auto &UX) {
      using U = std::remove_cvref_t<decltype(UX)>;
      Y.upcast([&](const auto &UY) {
        if constexpr (std::is_same_v<std::remove_cvref_t<decltype(UY)>, U>) {
          const U &UF = *llvm::cast<U>(F.get());
          readTuple<U>(UF, UX, UY, Budget);
        } else {
          BOOST_FAIL("Different kinds");
        }
      });
    });
  }

  template<typename V>
  void readElement(const V &F, const V &X, const V &Y, unsigned Budget) {
    if constexpr (StrictSpecializationOf<V, UpcastablePointer>)
      readUpcastable(F, X, Y, Budget);
    else if constexpr (TupleSizeCompatible<V>)
      readTuple(F, X, Y, Budget);
  }

  template<typename C>
  void readContainer(const C &F, const C &X, const C &Y, unsigned Budget) {
    using ValueType = typename C::value_type;
    using KeyType = std::remove_cv_t<typename C::key_type>;

    // Sometimes, inspect the whole container
    if (chance(10)) {
      switch (pick(3)) {
      case 0:
        (void) X.size();
        (void) Y.size();
        break;
      case 1:
        (void) X.begin();
        (void) Y.begin();
        break;
      case 2:
        (void) X.empty();
        (void) Y.empty();
        break;
      }
    }

    // F is not tracked
    size_t Size = F.size();
    if (Size == 0)
      return;

    llvm::SmallVector<KeyType, 4> Keys;
    for (size_t Count = pick(4); Count > 0; --Count) {
      const ValueType &Element = *std::next(F.begin(), pick(Size));
      auto &Mutable = const_cast<ValueType &>(Element);
      Keys.push_back(KeyedObjectTraits<ValueType>::key(Mutable));
    }

    for (const KeyType &Key : Keys) {
      if (chance(30)) {
        (void) X.count(Key);
        (void) Y.count(Key);
        continue;
      }

      const ValueType *ElementX = X.tryGet(Key);
      const ValueType *ElementY = Y.tryGet(Key);
      BOOST_REQUIRE((ElementX == nullptr) == (ElementY == nullptr));
      if (ElementX == nullptr or Budget == 0)
        continue;

      const ValueType &ElementF = F.at(Key);
      if (chance(20)) {
        Held.push_back([this, &ElementF, ElementX, ElementY, Budget] {
          readElement(ElementF, *ElementX, *ElementY, Budget - 1);
        });
      }

      readElement(ElementF, *ElementX, *ElementY, Budget - 1);
    }
  }
};

/// Remove the same random elements from the containers of two identical
/// models.
class Reducer {
private:
  std::mt19937 RNG;

public:
  explicit Reducer(unsigned Seed) : RNG(Seed) {}

  template<typename T>
  void reduceTuple(T &A, T &B) {
    [&]<size_t... I>(std::index_sequence<I...>) {
      (..., reduceField(get<I>(A), get<I>(B)));
    }(std::make_index_sequence<std::tuple_size_v<T>>{});
  }

private:
  template<typename FieldType>
  void reduceField(FieldType &A, FieldType &B) {
    if constexpr (StrictSpecializationOf<FieldType, UpcastablePointer>) {
      reduceUpcastable(A, B);
    } else if constexpr (TupleSizeCompatible<FieldType>) {
      reduceTuple(A, B);
    } else if constexpr (revng::SetOrKOC<FieldType>) {
      using ValueType = typename FieldType::value_type;
      using KeyType = std::remove_cv_t<typename FieldType::key_type>;
      std::vector<KeyType> ToRemove;
      for (ValueType &Element : A)
        if (std::uniform_int_distribution<unsigned>(0, 3)(RNG) == 0)
          ToRemove.push_back(KeyedObjectTraits<ValueType>::key(Element));

      for (const KeyType &Key : ToRemove) {
        A.erase(Key);
        B.erase(Key);
      }

      for (ValueType &Element : A) {
        ValueType &Other = B.at(KeyedObjectTraits<ValueType>::key(Element));
        if constexpr (StrictSpecializationOf<ValueType, UpcastablePointer>)
          reduceUpcastable(Element, Other);
        else if constexpr (TupleSizeCompatible<ValueType>)
          reduceTuple(Element, Other);
      }
    }
  }

  template<typename UP>
  void reduceUpcastable(UP &A, UP &B) {
    if (A.isEmpty())
      return;
    A.upcast([&](auto &Upcasted) {
      using U = std::remove_cvref_t<decltype(Upcasted)>;
      reduceTuple(Upcasted, *llvm::cast<U>(B.get()));
    });
  }
};

TupleTree<model::Binary> load(llvm::StringRef YAML) {
  auto MaybeModel = TupleTree<model::Binary>::fromString(YAML);
  if (not MaybeModel) {
    llvm::errs() << llvm::toString(MaybeModel.takeError()) << "\n";
    BOOST_FAIL("Cannot load the model");
  }
  return std::move(*MaybeModel);
}

void runDifferential(llvm::StringRef YAML,
                     unsigned Seeds,
                     unsigned Steps,
                     bool Report) {
  auto Full = load(YAML);
  auto Old = load(YAML);
  auto New = load(YAML);
  Reducer(0).reduceTuple(*Old, *New);

  unsigned Collects = 0;
  size_t ReadPaths = 0;
  size_t ExactPaths = 0;
  Clock::duration OldTime{};
  Clock::duration NewTime{};
  for (unsigned Seed = 0; Seed < Seeds; ++Seed) {
    Differential Test(Seed, *Full, *Old, *New);
    Test.run(Steps);
    Collects += Test.Collects;
    ReadPaths += Test.ReadPaths;
    ExactPaths += Test.ExactPaths;
    OldTime += Test.OldTime;
    NewTime += Test.NewTime;
  }

  if (Report) {
    using std::chrono::duration_cast;
    using std::chrono::milliseconds;
    llvm::errs() << Seeds << " seeds, " << Collects << " collects compared ("
                 << ReadPaths << " read paths, " << ExactPaths
                 << " exact vectors). "
                 << "Tracking: " << duration_cast<milliseconds>(OldTime).count()
                 << " ms, TrackingSession: "
                 << duration_cast<milliseconds>(NewTime).count() << " ms\n";
  }
}

// A slice of the model of calc-native-dynamic after the initial
// auto-analysis
const char *SmallModel = R"YAML(
Version: 15
Architecture: x86_64
OperatingSystem: Linux
EntryPoint: "0x4006f0:Code_x86_64"
DefaultABI: SystemV_x86_64
DefaultPrototype:
  Kind: DefinedType
  Definition: "/TypeDefinitions/28-RawFunctionDefinition"
Binaries:
  - Index: 0
    Hash: 0000000000000000000000000000000000000000000000000000000000000000
    Size: 51239
    CanonicalPath: '/calc'
AddressSpaces:
  - Index: 0
    IsPositionIndependent: false
Segments:
  - Binary: "/Binaries/0"
    StartAddress: "0x400000:Generic64"
    VirtualSize: 4872
    FileSize: 4872
    IsReadable: true
    IsExecutable: true
    Type:
      Kind: DefinedType
      Definition: "/TypeDefinitions/0-StructDefinition"
  - Binary: "/Binaries/0"
    StartAddress: "0x402db0:Generic64"
    VirtualSize: 633
    StartOffset: 7600
    FileSize: 632
    IsReadable: true
    IsWriteable: true
    Type:
      Kind: DefinedType
      Definition: "/TypeDefinitions/18-StructDefinition"
ImportedLibraries:
  - libc.so.6
  - librt.so.1
ImportedDynamicFunctions:
  - Name: __libc_start_main
    Relocations:
      - Address: "0x403000:Generic64"
        Type: Absolute
        Size: 8
  - Name: printf
    Prototype:
      Kind: DefinedType
      Definition: "/TypeDefinitions/37-CABIFunctionDefinition"
    Relocations:
      - Address: "0x403010:Generic64"
        Type: Absolute
        Size: 8
  - Name: strlen
    Prototype:
      Kind: DefinedType
      Definition: "/TypeDefinitions/38-CABIFunctionDefinition"
    Relocations:
      - Address: "0x403008:Generic64"
        Type: Absolute
        Size: 8
Functions:
  - Entry: "0x400000:Code_x86_64"
    Prototype:
      Kind: DefinedType
      Definition: "/TypeDefinitions/99-CABIFunctionDefinition"
    CallSitePrototypes:
      - CallerBlockAddress: "0x400002:Code_x86_64"
        Prototype:
          Kind: DefinedType
          Definition: "/TypeDefinitions/102-CABIFunctionDefinition"
  - Entry: "0x400040:Code_x86_64"
    Prototype:
      Kind: DefinedType
      Definition: "/TypeDefinitions/100-CABIFunctionDefinition"
    CallSitePrototypes:
      - CallerBlockAddress: "0x400040:Code_x86_64"
        Prototype:
          Kind: DefinedType
          Definition: "/TypeDefinitions/103-CABIFunctionDefinition"
      - CallerBlockAddress: "0x400114:Code_x86_64"
        Prototype:
          Kind: DefinedType
          Definition: "/TypeDefinitions/104-CABIFunctionDefinition"
  - Entry: "0x400177:Code_x86_64"
    Prototype:
      Kind: DefinedType
      Definition: "/TypeDefinitions/101-CABIFunctionDefinition"
    Attributes:
      - NoReturn
  - Entry: "0x400698:Code_x86_64"
    Name: _init
    StackFrame:
      Type:
        Kind: DefinedType
        Definition: "/TypeDefinitions/69-StructDefinition"
    Prototype:
      Kind: DefinedType
      Definition: "/TypeDefinitions/79-CABIFunctionDefinition"
  - Entry: "0x4006c0:Code_x86_64"
    Name: __libc_start_main_2
    Prototype:
      Kind: DefinedType
      Definition: "/TypeDefinitions/28-RawFunctionDefinition"
    Attributes:
      - AlwaysInline
  - Entry: "0x4006d0:Code_x86_64"
    Name: strlen_2
    Prototype:
      Kind: DefinedType
      Definition: "/TypeDefinitions/38-CABIFunctionDefinition"
    Attributes:
      - AlwaysInline
TypeDefinitions:
  - ID: 0
    Kind: StructDefinition
    Size: 4872
    IsSingleton: true
    CanContainCode: true
    Fields:
      - Offset: 568
        Name: interp
        Type:
          Kind: DefinedType
          Definition: "/TypeDefinitions/1-StructDefinition"
      - Offset: 596
        Name: note_ABI-tag
        Type:
          Kind: DefinedType
          Definition: "/TypeDefinitions/2-StructDefinition"
      - Offset: 632
        Name: dynsym
        Type:
          Kind: DefinedType
          Definition: "/TypeDefinitions/3-StructDefinition"
      - Offset: 800
        Name: dynstr
        Type:
          Kind: DefinedType
          Definition: "/TypeDefinitions/4-StructDefinition"
      - Offset: 1464
        Name: gnu_hash
        Type:
          Kind: DefinedType
          Definition: "/TypeDefinitions/5-StructDefinition"
      - Offset: 1496
        Name: hash
        Type:
          Kind: DefinedType
          Definition: "/TypeDefinitions/6-StructDefinition"
      - Offset: 1544
        Name: gnu_version
        Type:
          Kind: DefinedType
          Definition: "/TypeDefinitions/7-StructDefinition"
      - Offset: 1560
        Name: gnu_version_r
        Type:
          Kind: DefinedType
          Definition: "/TypeDefinitions/8-StructDefinition"
      - Offset: 1592
        Name: rela_dyn
        Type:
          Kind: DefinedType
          Definition: "/TypeDefinitions/9-StructDefinition"
      - Offset: 1616
        Name: rela_plt
        Type:
          Kind: DefinedType
          Definition: "/TypeDefinitions/10-StructDefinition"
      - Offset: 1688
        Name: init
        Type:
          Kind: DefinedType
          Definition: "/TypeDefinitions/11-StructDefinition"
      - Offset: 1712
        Name: plt
        Type:
          Kind: DefinedType
          Definition: "/TypeDefinitions/12-StructDefinition"
      - Offset: 1776
        Name: text
        Type:
          Kind: DefinedType
          Definition: "/TypeDefinitions/13-StructDefinition"
      - Offset: 4568
        Name: fini
        Type:
          Kind: DefinedType
          Definition: "/TypeDefinitions/14-StructDefinition"
      - Offset: 4580
        Name: rodata
        Type:
          Kind: DefinedType
          Definition: "/TypeDefinitions/15-StructDefinition"
      - Offset: 4592
        Name: eh_frame
        Type:
          Kind: DefinedType
          Definition: "/TypeDefinitions/16-StructDefinition"
      - Offset: 4820
        Name: eh_frame_hdr
        Type:
          Kind: DefinedType
          Definition: "/TypeDefinitions/17-StructDefinition"
  - ID: 1
    Kind: StructDefinition
    Size: 28
    IsSingleton: true
  - ID: 28
    Kind: RawFunctionDefinition
    Architecture: x86_64
    Arguments:
      - Location: rcx_x86_64
        Type:
          Kind: PrimitiveType
          PrimitiveKind: PointerOrNumber
          Size: 8
      - Location: rdx_x86_64
        Type:
          Kind: PrimitiveType
          PrimitiveKind: PointerOrNumber
          Size: 8
      - Location: rsi_x86_64
        Type:
          Kind: PrimitiveType
          PrimitiveKind: PointerOrNumber
          Size: 8
      - Location: rdi_x86_64
        Type:
          Kind: PrimitiveType
          PrimitiveKind: PointerOrNumber
          Size: 8
      - Location: r8_x86_64
        Type:
          Kind: PrimitiveType
          PrimitiveKind: PointerOrNumber
          Size: 8
      - Location: r9_x86_64
        Type:
          Kind: PrimitiveType
          PrimitiveKind: PointerOrNumber
          Size: 8
    ReturnValues:
      - Location: rax_x86_64
        Type:
          Kind: PrimitiveType
          PrimitiveKind: PointerOrNumber
          Size: 8
      - Location: rdx_x86_64
        Type:
          Kind: PrimitiveType
          PrimitiveKind: PointerOrNumber
          Size: 8
    PreservedRegisters:
      - rbx_x86_64
      - rbp_x86_64
      - r12_x86_64
      - r13_x86_64
      - r14_x86_64
      - r15_x86_64
    FinalStackOffset: 8
  - ID: 31
    Kind: TypedefDefinition
    Name: size_t
    UnderlyingType:
      Kind: PrimitiveType
      PrimitiveKind: Unsigned
      Size: 8
  - ID: 32
    Kind: TypedefDefinition
    Name: value_t
    UnderlyingType:
      Kind: PrimitiveType
      PrimitiveKind: Signed
      Size: 4
  - ID: 33
    Kind: EnumDefinition
    UnderlyingType:
      Kind: PrimitiveType
      PrimitiveKind: Unsigned
      Size: 4
    Entries:
      - Value: 0
        Name: none
      - Value: 1
        Name: positive
      - Value: 2
        Name: negative
  - ID: 37
    Kind: CABIFunctionDefinition
    ABI: SystemV_x86_64
    ReturnType:
      Kind: PrimitiveType
      PrimitiveKind: Signed
      Size: 4
    Arguments:
      - Index: 0
        Type:
          Kind: PointerType
          PointerSize: 8
          PointeeType:
            Kind: PrimitiveType
            IsConst: true
            PrimitiveKind: Signed
            Size: 1
  - ID: 38
    Kind: CABIFunctionDefinition
    ABI: SystemV_x86_64
    ReturnType:
      Kind: DefinedType
      Definition: "/TypeDefinitions/31-TypedefDefinition"
    Arguments:
      - Index: 0
        Type:
          Kind: PointerType
          PointerSize: 8
          PointeeType:
            Kind: PrimitiveType
            IsConst: true
            PrimitiveKind: Signed
            Size: 1
)YAML";

} // namespace

BOOST_AUTO_TEST_CASE(TrackingSessionMatchesTreeWideTracking) {
  runDifferential(SmallModel, 500, 300, true);
}

/// Set REVNG_TRACKING_SESSION_TEST_MODELS to a colon-separated list of model
/// files to run the differential test on them too, and
/// REVNG_TRACKING_SESSION_TEST_SEEDS to the number of seeds (default: 5).
BOOST_AUTO_TEST_CASE(TrackingSessionMatchesTreeWideTrackingOnModelFiles) {
  const char *Paths = std::getenv("REVNG_TRACKING_SESSION_TEST_MODELS");
  if (Paths == nullptr)
    return;

  unsigned Seeds = 5;
  if (const char *Value = std::getenv("REVNG_TRACKING_SESSION_TEST_SEEDS"))
    Seeds = std::atoi(Value);

  llvm::SmallVector<llvm::StringRef> Files;
  llvm::StringRef(Paths).split(Files, ':', -1, false);
  for (llvm::StringRef Path : Files) {
    llvm::errs() << Path << ": ";
    auto Buffer = llvm::MemoryBuffer::getFile(Path);
    BOOST_REQUIRE(static_cast<bool>(Buffer));
    runDifferential((*Buffer)->getBuffer(), Seeds, 300, true);
  }
}
