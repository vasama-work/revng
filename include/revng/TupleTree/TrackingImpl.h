#pragma once

//
// This file is distributed under the MIT License. See LICENSE.md for details.
//

#include <cstdint>
#include <limits>
#include <optional>
#include <tuple>
#include <vector>

#include "revng/TupleTree/Tracking.h"
#include "revng/TupleTree/Visits.h"

namespace revng {

/// Type-erased description of a tracked tree, used by TrackingSession (see
/// TrackingSession.h) to map the address of a tracker to its path.
namespace tracking_session {

inline constexpr uint32_t None = std::numeric_limits<uint32_t>::max();

/// Operations on the requested keys of a TrackingContainer of a given type.
struct ContainerOps {
  void (*PushKeys)(const void *Container);
  void (*PopKeys)(const void *Container);
  void (*ClearKeys)(const void *Container);
  bool (*KeysAreEmpty)(const void *Container);
  /// Appends Path + [Key] to Info.Read for each requested key. Path is the
  /// path of the container, and is left unchanged.
  void (*AppendReadKeys)(const void *Container,
                         TupleTreePath &Path,
                         ReadFields &Info);
  /// Make the container report its next recorded key again.
  void (*ForgetReport)(const void *Container);
};

/// What a tracked address is, within the object that contains it.
struct Member {
  enum KindType : uint8_t {
    /// The AccessTracker of field Field.
    FieldTracker,
    /// The TrackingContainer in field Field.
    Container,
    /// The Exact AccessTracker of the TrackingContainer in field Field.
    ContainerExact
  };

  KindType Kind;
  uint32_t Field;
  /// Only for Container.
  const ContainerOps *Ops = nullptr;
};

using ResolverType = std::optional<Member> (*)(const void *Object,
                                               const void *Address);
using AppendComponentsType = void (*)(const void *Link, TupleTreePath &Path);

/// How an object is reached from its parent object: the path of the object is
/// the path of the parent, plus Field, plus what AppendComponents(Link) adds
/// (the key of a container element, the kind of an upcasted object).
struct Link {
  uint32_t Parent = None;
  uint32_t Field = 0;
  const void *LinkData = nullptr;
  AppendComponentsType AppendComponents = nullptr;
};

/// A tuple-like object of the tree (the root, a struct field, the pointee of
/// an UpcastablePointer, a container element).
struct Object {
  const char *Begin;
  size_t Size;
  Link From;
  /// The closest ancestor whose memory contains this object, if any.
  uint32_t MemoryParent;
  ResolverType Resolve;
};

/// Collects the objects of a tree, and the trackers that have a state.
class IndexBuilder {
public:
  std::vector<Object> Objects;
  std::vector<std::pair<AccessTracker *, std::pair<uint32_t, Member>>> Trackers;

public:
  uint32_t addObject(const void *Begin,
                     size_t Size,
                     const Link &From,
                     ResolverType Resolve) {
    const char *Start = static_cast<const char *>(Begin);

    // An object is either inside its parent (a struct field), or allocated
    // separately (a container element, the pointee of an UpcastablePointer).
    uint32_t MemoryParent = None;
    if (From.Parent != None) {
      const Object &Parent = Objects[From.Parent];
      if (Parent.Begin <= Start and Start + Size <= Parent.Begin + Parent.Size)
        MemoryParent = From.Parent;
    }

    Objects.push_back({ Start, Size, From, MemoryParent, Resolve });
    return Objects.size() - 1;
  }

  void addTracker(AccessTracker &Tracker, uint32_t Object, Member What) {
    Trackers.push_back({ &Tracker, { Object, What } });
  }
};

} // namespace tracking_session

struct TrackingImpl {
  struct PopVisitor {
    template<revng::SetOrKOC Type>
    static void visitKeyedObjectContainer(const Type &CurrentItem) {
      CurrentItem.trackingPop();
    }

    template<typename Type, size_t FieldIndex>
    static void visitTupleElement(const Type &CurrentItem) {
      CurrentItem.template getTracker<FieldIndex>().pop();
    }
  };

  struct PushVisitor {
    template<revng::SetOrKOC Type>
    static void visitKeyedObjectContainer(const Type &CurrentItem) {
      CurrentItem.trackingPush();
    }

    template<typename Type, size_t FieldIndex>
    static void visitTupleElement(const Type &CurrentItem) {
      CurrentItem.template getTracker<FieldIndex>().push();
    }
  };

  struct ClearVisitor {
    template<revng::SetOrKOC Type>
    static void visitKeyedObjectContainer(const Type &CurrentItem) {
      CurrentItem.clearTracking();
    }

    template<typename Type, size_t FieldIndex>
    static void visitTupleElement(const Type &CurrentItem) {
      CurrentItem.template getTracker<FieldIndex>().clear();
    }
  };

  struct StopTrackingVisitor {
    template<revng::SetOrKOC Type>
    static void visitKeyedObjectContainer(const Type &CurrentItem) {
      CurrentItem.stopTracking();
    }

    template<typename Type, size_t FieldIndex>
    static void visitTupleElement(const Type &CurrentItem) {
      CurrentItem.template getTracker<FieldIndex>().stopTracking();
    }
  };

  // Uncomment the following for easier debugging:
  // #define RECURSIVE_COLLECT_TUPLE

#ifdef RECURSIVE_COLLECT_TUPLE
  template<typename M, size_t I = 0, typename T>
  static void
  collectTuple(const T &LHS, TupleTreePath &Stack, ReadFields &Info) {
    if constexpr (I < std::tuple_size_v<T>) {

      Stack.push_back(size_t(I));
      if (LHS.template getTracker<I>().isSet()) {
        Info.Read.push_back(Stack);
      }
      collectImpl<M>(LHS.template untrackedGet<I>(), Stack, Info);
      Stack.pop_back();

      // Recur
      collectTuple<M, I + 1>(LHS, Stack, Info);
    }
  }
#endif

  template<typename M, StrictSpecializationOf<UpcastablePointer> T>
  static void collectImpl(const T &UP, TupleTreePath &Stack, ReadFields &Info) {
    if (!UP.isEmpty()) {
      auto KindTrackingSuspender = UP.get()->KindTracker.suspend();
      UP.upcast([&](auto &Upcasted) {
        // Don't forget to add the kind of the polymorphic object to the stack.
        static_assert(!std::is_const_v<
                      std::remove_reference_t<decltype(Upcasted)>>);
        Stack.push_back(Upcasted.Kind());
        collectImpl<M>(Upcasted, Stack, Info);
        Stack.pop_back();
      });
    }
  }

#ifdef RECURSIVE_COLLECT_TUPLE
  template<typename M, TupleSizeCompatible T>
  static void
  collectImpl(const T &LHS, TupleTreePath &Stack, ReadFields &Info) {
    collectTuple<M>(LHS, Stack, Info);
  }

#else
  // collectImpl remains unchanged
  template<typename M, TupleSizeCompatible T>
  static void
  collectImpl(const T &LHS, TupleTreePath &Stack, ReadFields &Info) {
    collectTuple<M>(LHS, Stack, Info);
  }

  // Helper function with index sequence
  template<typename M, typename T, size_t... Is>
  static void collectTupleImpl(const T &LHS,
                               TupleTreePath &Stack,
                               ReadFields &Info,
                               std::index_sequence<Is...>) {
    // Use a fold expression to process each index
    (...,
     (Stack.push_back(Is),
      (LHS.template getTracker<Is>().isSet() ?
         (Info.Read.push_back(Stack), void()) :
         void()),
      collectImpl<M>(LHS.template untrackedGet<Is>(), Stack, Info),
      Stack.pop_back()));
  }

  // Main function using index sequence
  template<typename M, typename T>
  static void
  collectTuple(const T &LHS, TupleTreePath &Stack, ReadFields &Info) {
    collectTupleImpl<M>(LHS,
                        Stack,
                        Info,
                        std::make_index_sequence<std::tuple_size_v<T>>{});
  }
#endif

  template<typename M, revng::SetOrKOC T>
  static void
  collectImpl(const T &LHS, TupleTreePath &Stack, ReadFields &Info) {
    typename T::TrackingResult TrackingResult = LHS.getTrackingResult();
    if (TrackingResult.Exact)
      Info.ExactVectors.push_back(Stack);

    using KeyType = std::remove_cv_t<typename T::key_type>;
    for (KeyType Key : TrackingResult.InspectedKeys) {
      Stack.push_back(Key);
      Info.Read.push_back(Stack);
      Stack.pop_back();
    }
    for (auto &LHSElement : LHS.Content) {
      using value_type = typename T::value_type;

      using Type = decltype(LHSElement);
      auto &Mutable = const_cast<std::remove_cvref_t<Type> &>(LHSElement);
      static_assert(!std::is_const_v<
                    std::remove_reference_t<decltype(Mutable)>>);
      Stack.push_back(KeyedObjectTraits<value_type>::key(Mutable));

      collectImpl<M>(LHSElement, Stack, Info);
      Stack.pop_back();
    }
  }

  template<typename M, NotTupleTreeCompatible T>
  static void
  collectImpl(const T &LHS, TupleTreePath &Stack, ReadFields &Info) {}

  template<typename M, typename Visitor, size_t I = 0, typename T>
  static void visitTuple(const T &LHS) {
    if constexpr (I < std::tuple_size_v<T>) {

      visitImpl<M, Visitor>(LHS.template untrackedGet<I>());
      Visitor::template visitTupleElement<T, I>(LHS);

      // Recur
      visitTuple<M, Visitor, I + 1, T>(LHS);
    }
  }

  template<typename M,
           typename Visitor,
           StrictSpecializationOf<UpcastablePointer> T>
  static void visitImpl(T &UP) {
    if (!UP.isEmpty()) {
      auto KindTrackingSuspender = UP.get()->KindTracker.suspend();
      UP.upcast([&](const auto &Upcasted) { visitImpl<M, Visitor>(Upcasted); });
    }
  }

  template<typename M, typename Visitor, TupleSizeCompatible T>
  static void visitImpl(const T &LHS) {
    visitTuple<M, Visitor>(LHS);
  }

  template<typename M, typename Visitor, revng::SetOrKOC T>
  static void visitImpl(const T &LHS) {
    for (auto &LHSElement : LHS.Content) {
      visitImpl<M, Visitor>(LHSElement);
    }
    Visitor::template visitKeyedObjectContainer<T>(LHS);
  }

  template<typename M, typename Visitor, NotTupleTreeCompatible T>
  static void visitImpl(const T &LHS) {}

  //
  // Support for TrackingSession
  //

  /// Visit the tree rooted in \p Root as clearAndResume does, and index its
  /// objects and the trackers that are still set (outer layers).
  ///
  /// The recursion mirrors collectImpl, so that the path of each object is the
  /// one collect would compute, and visitImpl, so that the effect on the
  /// trackers is the one clearAndResume would have (including the
  /// KindTracker suspension).
  template<typename M>
  static void index(const M &Root, tracking_session::IndexBuilder &Builder) {
    indexTuple(Root, Builder, tracking_session::Link{});
  }

  template<typename C>
  static const tracking_session::ContainerOps &containerOps() {
    static constexpr tracking_session::ContainerOps Ops = {
      .PushKeys =
        [](const void *Container) {
          static_cast<const C *>(Container)->pushKeyTracking();
        },
      .PopKeys =
        [](const void *Container) {
          static_cast<const C *>(Container)->popKeyTracking();
        },
      .ClearKeys =
        [](const void *Container) {
          static_cast<const C *>(Container)->clearKeyTracking();
        },
      .KeysAreEmpty =
        [](const void *Container) {
          return static_cast<const C *>(Container)->keyTrackingIsEmpty();
        },
      .AppendReadKeys =
        [](const void *Container, TupleTreePath &Path, ReadFields &Info) {
          // Same as collectImpl for SetOrKOC
          const C &TheContainer = *static_cast<const C *>(Container);
          typename C::TrackingResult Result = TheContainer.getTrackingResult();
          using KeyType = std::remove_cv_t<typename C::key_type>;
          for (KeyType Key : Result.InspectedKeys) {
            Path.push_back(Key);
            Info.Read.push_back(Path);
            Path.pop_back();
          }
        },
      .ForgetReport =
        [](const void *Container) {
          static_cast<const C *>(Container)->ReportedEpoch = 0;
        },
    };
    return Ops;
  }

private:
  template<typename T>
  static void indexTuple(const T &Object,
                         tracking_session::IndexBuilder &Builder,
                         const tracking_session::Link &From) {
    uint32_t Index = Builder.addObject(&Object,
                                       sizeof(T),
                                       From,
                                       &resolveMember<T>);
    [&]<size_t... I>(std::index_sequence<I...>) {
      (..., indexField<T, I>(Object, Index, Builder));
    }(std::make_index_sequence<std::tuple_size_v<T>>{});
  }

  template<typename T, size_t I>
  static void indexField(const T &Object,
                         uint32_t Index,
                         tracking_session::IndexBuilder &Builder) {
    using namespace tracking_session;

    AccessTracker &Tracker = Object.template getTracker<I>();
    Tracker.clear();
    if (Tracker.isSet())
      Builder.addTracker(Tracker, Index, Member{ Member::FieldTracker, I });

    const auto &Field = Object.template untrackedGet<I>();
    using FieldType = std::remove_cvref_t<decltype(Field)>;
    if constexpr (StrictSpecializationOf<FieldType, UpcastablePointer>) {
      Link From{ Index, I, &Field, &appendKind<FieldType> };
      indexUpcastable(Field, Builder, From);
    } else if constexpr (TupleSizeCompatible<FieldType>) {
      indexTuple(Field, Builder, Link{ Index, I });
    } else if constexpr (revng::SetOrKOC<FieldType>) {
      Field.clearTracking();
      if (Field.Exact.isSet())
        Builder.addTracker(Field.Exact,
                           Index,
                           Member{ Member::ContainerExact, I });

      using ValueType = typename FieldType::value_type;
      for (const ValueType &Element : Field.Content) {
        Link From{ Index, I, &Element, &appendKey<ValueType> };
        if constexpr (StrictSpecializationOf<ValueType, UpcastablePointer>) {
          indexUpcastable(Element, Builder, From);
        } else if constexpr (TupleSizeCompatible<ValueType>) {
          indexTuple(Element, Builder, From);
        } else {
          static_assert(NotTupleTreeCompatible<ValueType>,
                        "Unsupported container element");
        }
      }
    } else {
      static_assert(NotTupleTreeCompatible<FieldType>, "Unsupported field");
    }
  }

  template<typename UP>
  static void indexUpcastable(const UP &Pointer,
                              tracking_session::IndexBuilder &Builder,
                              const tracking_session::Link &From) {
    if (Pointer.isEmpty())
      return;

    auto KindTrackingSuspender = Pointer.get()->KindTracker.suspend();
    Pointer.upcast([&](auto &Upcasted) {
      indexTuple(Upcasted, Builder, From);
    });
  }

  /// Path components of an upcasted object: its kind, as collectImpl does.
  template<typename UP>
  static void appendKind(const void *Link, TupleTreePath &Path) {
    const UP &Pointer = *static_cast<const UP *>(Link);
    auto KindTrackingSuspender = Pointer.get()->KindTracker.suspend();
    Pointer.upcast([&](auto &Upcasted) { Path.push_back(Upcasted.Kind()); });
  }

  /// Path components of a container element: its key, as collectImpl does,
  /// plus its kind, if the element is an UpcastablePointer.
  template<typename ValueType>
  static void appendKey(const void *Link, TupleTreePath &Path) {
    const ValueType &Element = *static_cast<const ValueType *>(Link);
    auto &Mutable = const_cast<ValueType &>(Element);
    Path.push_back(KeyedObjectTraits<ValueType>::key(Mutable));
    if constexpr (StrictSpecializationOf<ValueType, UpcastablePointer>)
      appendKind<ValueType>(Link, Path);
  }

  template<typename T>
  static std::optional<tracking_session::Member>
  resolveMember(const void *Object, const void *Address) {
    const T &TheObject = *static_cast<const T *>(Object);
    std::optional<tracking_session::Member> Result;
    [&]<size_t... I>(std::index_sequence<I...>) {
      (..., resolveField<T, I>(TheObject, Address, Result));
    }(std::make_index_sequence<std::tuple_size_v<T>>{});
    return Result;
  }

  template<typename T, size_t I>
  static void resolveField(const T &Object,
                           const void *Address,
                           std::optional<tracking_session::Member> &Result) {
    using namespace tracking_session;
    if (Result.has_value())
      return;

    if (&Object.template getTracker<I>() == Address) {
      Result = Member{ Member::FieldTracker, I };
      return;
    }

    const auto &Field = Object.template untrackedGet<I>();
    using FieldType = std::remove_cvref_t<decltype(Field)>;
    if constexpr (revng::SetOrKOC<FieldType>) {
      if (static_cast<const void *>(&Field) == Address)
        Result = Member{ Member::Container, I, &containerOps<FieldType>() };
      else if (&Field.Exact == Address)
        Result = Member{ Member::ContainerExact, I };
    }
  }
};

template<typename M>
ReadFields Tracking::collect(const M &LHS) {
  stop(LHS);
  TupleTreePath Stack;
  ReadFields Info;
  TrackingImpl::collectImpl<M>(LHS, Stack, Info);
  clearAndResume(LHS);
  Info.deduplicate();
  return Info;
}

template<typename M>
void Tracking::clearAndResume(const M &LHS) {
  TrackingImpl::visitTuple<M, TrackingImpl::ClearVisitor>(LHS);
}

template<typename M>
void Tracking::push(const M &LHS) {
  TrackingImpl::visitTuple<M, TrackingImpl::PushVisitor>(LHS);
}

template<typename M>
void Tracking::pop(const M &LHS) {
  TrackingImpl::visitTuple<M, TrackingImpl::PopVisitor>(LHS);
}

template<typename M>
void Tracking::stop(const M &LHS) {
  TrackingImpl::visitTuple<M, TrackingImpl::StopTrackingVisitor>(LHS);
}

} // namespace revng
