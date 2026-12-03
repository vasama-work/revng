#pragma once

//
// This file is distributed under the MIT License. See LICENSE.md for details.
//

#include <algorithm>
#include <mutex>
#include <optional>
#include <utility>
#include <vector>

#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"

#include "revng/Support/AccessTracker.h"
#include "revng/TupleTree/TrackingImpl.h"

namespace revng {

/// Incremental equivalent of calling the Tracking functions on a whole tree.
///
/// Tracking::push, pop and collect visit the whole tree, which makes per-object
/// dependency tracking quadratic: O(objects × tree size). A session gives the
/// same results while touching only the trackers that have a state:
///
/// * on construction, it visits the tree once, as Tracking::clearAndResume
///   does, and indexes its objects, so that the address of a tracker can be
///   mapped to its path;
/// * while the session is active, trackers report when they start to record
///   something (AccessTracker::access, TrackingContainer::onKeyRecorded), and
///   the session keeps the ones that belong to its tree;
/// * push, pop and collect apply the corresponding operation only to those.
///
/// This is exact because the operations skipped are no-ops:
///
/// * for an AccessTracker whose bits are all clear, push, pop and clearing the
///   current layer leave it unchanged;
/// * for a TrackingContainer with no requested keys in any layer, they only
///   change the number of empty layers, which can't be observed: accesses go
///   to the top layer, pop discards the top layer (replacing it with an empty
///   one if it was the last), and results are the union of all layers. Two
///   stacks that differ only by empty layers at the bottom stay so under push,
///   pop, clear and accesses, and give the same results.
///
/// It also relies on the following, true while a session is active:
///
/// * the tree doesn't change (the objects stay at the same addresses);
/// * tracking is active on all the trackers of the tree, except for the
///   KindTrackers, which the tree-wide visits suspend: Tracking::stop and
///   Tracking::clearAndResume are not called on (parts of) the tree. As a
///   consequence, collect doesn't need to stop and resume tracking, which
///   only matters while it's running.
///
/// Other users can still push/pop parts of the tree with the Tracking
/// functions (e.g., DisableTracking): they act on all the trackers they visit,
/// which is always correct.
///
/// Destroying the session stops tracking on the tree, as Tracking::stop does.
template<typename M>
class TrackingSession final : public TrackingSessionBase {
private:
  using Object = tracking_session::Object;
  using Member = tracking_session::Member;

  struct Location {
    uint32_t Object;
    Member What;
  };

private:
  const M &Root;

  /// The objects of the tree, and their indices sorted by address (and, at
  /// the same address, by decreasing size: the innermost object last).
  std::vector<Object> Objects;
  std::vector<uint32_t> ByAddress;

  /// Trackers of the tree that might have a bit set (FieldTracker and
  /// ContainerExact). Insertion-ordered, for determinism.
  llvm::MapVector<AccessTracker *, Location> Trackers;

  /// Containers of the tree that might have requested keys in some layer.
  llvm::MapVector<const void *, Location> Containers;

public:
  explicit TrackingSession(const M &Root);
  ~TrackingSession() override;

  TrackingSession(const TrackingSession &) = delete;
  TrackingSession &operator=(const TrackingSession &) = delete;
  TrackingSession(TrackingSession &&) = delete;
  TrackingSession &operator=(TrackingSession &&) = delete;

public:
  /// Equivalent to Tracking::push(Root).
  void push();

  /// Equivalent to Tracking::pop(Root).
  void pop();

  /// Equivalent to Tracking::collect(Root).
  ReadFields collect();

public:
  void onTrackerSet(AccessTracker &Tracker) override;
  void onContainerKeyRecorded(const void *Container) override;

private:
  std::optional<Location> resolve(const void *Address) const;
  TupleTreePath pathOf(uint32_t Index) const;
};

template<typename M>
TrackingSession<M>::TrackingSession(const M &Root) : Root(Root) {
  tracking_session::IndexBuilder Builder;
  TrackingImpl::index(Root, Builder);

  Objects = std::move(Builder.Objects);
  revng_assert(Objects.size() < tracking_session::None);

  ByAddress.resize(Objects.size());
  for (uint32_t I = 0; I < ByAddress.size(); ++I)
    ByAddress[I] = I;
  llvm::sort(ByAddress, [this](uint32_t LHS, uint32_t RHS) {
    const Object &L = Objects[LHS];
    const Object &R = Objects[RHS];
    if (L.Begin != R.Begin)
      return L.Begin < R.Begin;
    if (L.Size != R.Size)
      return L.Size > R.Size;
    return LHS < RHS;
  });

  for (auto &[Tracker, Where] : Builder.Trackers)
    Trackers.insert({ Tracker, Location{ Where.first, Where.second } });

  detail::registerTrackingSession(*this);
}

template<typename M>
TrackingSession<M>::~TrackingSession() {
  detail::unregisterTrackingSession(*this);
  Tracking::stop(Root);
}

template<typename M>
void TrackingSession<M>::push() {
  detail::TrackingSessionOperation Operation;

  for (auto &[Tracker, Where] : Trackers)
    Tracker->push();

  for (auto &[Container, Where] : Containers)
    Where.What.Ops->PushKeys(Container);
}

template<typename M>
void TrackingSession<M>::pop() {
  detail::TrackingSessionOperation Operation;

  for (auto &[Tracker, Where] : Trackers)
    Tracker->pop();
  Trackers.remove_if([](const auto &Entry) {
    return not Entry.first->isSet();
  });

  for (auto &[Container, Where] : Containers)
    Where.What.Ops->PopKeys(Container);
  Containers.remove_if([](const auto &Entry) {
    const auto &[Container, Where] = Entry;
    if (not Where.What.Ops->KeysAreEmpty(Container))
      return false;
    Where.What.Ops->ForgetReport(Container);
    return true;
  });
}

template<typename M>
ReadFields TrackingSession<M>::collect() {
  detail::TrackingSessionOperation Operation;

  ReadFields Info;

  // Collect, as collectImpl does
  for (auto &[Tracker, Where] : Trackers) {
    if (not Tracker->isSet())
      continue;

    TupleTreePath Path = pathOf(Where.Object);
    Path.push_back(size_t(Where.What.Field));
    if (Where.What.Kind == Member::FieldTracker) {
      Info.Read.push_back(std::move(Path));
    } else {
      revng_assert(Where.What.Kind == Member::ContainerExact);
      Info.ExactVectors.push_back(std::move(Path));
    }
  }

  for (auto &[Container, Where] : Containers) {
    TupleTreePath Path = pathOf(Where.Object);
    Path.push_back(size_t(Where.What.Field));
    Where.What.Ops->AppendReadKeys(Container, Path, Info);
  }

  // Clear the current layer, as clearAndResume does. Tracking is already
  // active on these trackers (see the class comment), so leave it as is.
  for (auto &[Tracker, Where] : Trackers)
    Tracker->clearCurrentLayer();
  Trackers.remove_if([](const auto &Entry) {
    return not Entry.first->isSet();
  });

  // clearTracking forgets the requested keys of all the layers
  for (auto &[Container, Where] : Containers) {
    Where.What.Ops->ClearKeys(Container);
    Where.What.Ops->ForgetReport(Container);
  }
  Containers.clear();

  Info.deduplicate();
  return Info;
}

template<typename M>
void TrackingSession<M>::onTrackerSet(AccessTracker &Tracker) {
  // Called with the lock taken
  std::optional<Location> Where = resolve(&Tracker);
  if (not Where.has_value())
    return;

  if (Where->What.Kind == Member::FieldTracker
      or Where->What.Kind == Member::ContainerExact)
    Trackers.insert({ &Tracker, *Where });
}

template<typename M>
void TrackingSession<M>::onContainerKeyRecorded(const void *Container) {
  // Called with the lock taken
  std::optional<Location> Where = resolve(Container);
  if (not Where.has_value())
    return;

  if (Where->What.Kind == Member::Container)
    Containers.insert({ Container, *Where });
}

/// Find the object of the tree that \p Address is a member of, if any.
template<typename M>
std::optional<typename TrackingSession<M>::Location>
TrackingSession<M>::resolve(const void *Address) const {
  const char *Pointer = static_cast<const char *>(Address);

  // The last object that starts at or before Pointer. If an object contains
  // Pointer, either this is it, or this is nested in it: walk up.
  auto It = llvm::upper_bound(ByAddress,
                              Pointer,
                              [this](const char *P, uint32_t I) {
                                return P < Objects[I].Begin;
                              });
  if (It == ByAddress.begin())
    return std::nullopt;

  uint32_t Index = *std::prev(It);
  while (Index != tracking_session::None) {
    const Object &Candidate = Objects[Index];
    if (Pointer < Candidate.Begin + Candidate.Size) {
      std::optional<Member> What = Candidate.Resolve(Candidate.Begin, Address);
      if (not What.has_value())
        return std::nullopt;
      return Location{ Index, *What };
    }
    Index = Candidate.MemoryParent;
  }

  return std::nullopt;
}

template<typename M>
TupleTreePath TrackingSession<M>::pathOf(uint32_t Index) const {
  llvm::SmallVector<uint32_t, 8> Chain;
  for (; Objects[Index].From.Parent != tracking_session::None;
       Index = Objects[Index].From.Parent)
    Chain.push_back(Index);

  TupleTreePath Path;
  for (uint32_t I : llvm::reverse(Chain)) {
    const tracking_session::Link &From = Objects[I].From;
    Path.push_back(size_t(From.Field));
    if (From.AppendComponents != nullptr)
      From.AppendComponents(From.LinkData, Path);
  }

  return Path;
}

} // namespace revng
