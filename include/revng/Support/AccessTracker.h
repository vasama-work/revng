#pragma once

//
// This file is distributed under the MIT License. See LICENSE.md for details.
//

#include <atomic>
#include <cstdint>
#include <mutex>

#include "llvm/ADT/StringRef.h"

#include "revng/Support/Assert.h"
#include "revng/Support/Debug.h"

void onFieldAccess(llvm::StringRef FieldName,
                   llvm::StringRef StructName) debug_function;

namespace revng {

class AccessTracker;

/// Interface of an incremental tracking session (see TrackingSession.h).
///
/// While at least one session is registered, trackers report the first time
/// they record something, so that a session can apply the tree-wide tracking
/// operations (push, pop, collect) only to the trackers that have a state,
/// instead of visiting the whole tree.
class TrackingSessionBase {
public:
  virtual ~TrackingSessionBase() = default;

  /// \p Tracker went from "nothing recorded" (all bits clear) to "something
  /// recorded".
  virtual void onTrackerSet(AccessTracker &Tracker) = 0;

  /// The TrackingContainer at \p Container recorded the access to a key.
  virtual void onContainerKeyRecorded(const void *Container) = 0;
};

namespace detail {

/// Incremented every time the set of active sessions changes. A
/// TrackingContainer reports a recorded key at most once per epoch, unless a
/// session asks for a new report (TrackingImpl::forgetContainerReport).
extern std::atomic<uint32_t> TrackingEpoch;

void registerTrackingSession(TrackingSessionBase &Session);
void unregisterTrackingSession(TrackingSessionBase &Session);

/// Called by AccessTracker. Does nothing if no session is active.
void reportTrackerSet(AccessTracker &Tracker);

/// Called by TrackingContainer, at most once per epoch (see TrackingEpoch).
void reportContainerKeyRecorded(const void *Container);

/// Lock protecting the active sessions and their state. Sessions take it
/// around their own operations, since reports can come from any thread.
std::mutex &trackingSessionsLock();

/// Takes trackingSessionsLock() for the duration of a session operation. While
/// it's held, the current thread must not record accesses: reporting them
/// would deadlock, and the tree-wide Tracking functions it replaces run with
/// tracking stopped anyway. This is asserted.
class TrackingSessionOperation {
private:
  std::lock_guard<std::mutex> Guard;

public:
  TrackingSessionOperation();
  ~TrackingSessionOperation();
};

} // namespace detail

///
/// A AccessCounter is optimized std::stack<bool> that can contain up to 8
/// elements.
///
class AccessTracker {
private:
  std::uint8_t Counter = 0;
  bool IsTracking = false;

public:
  class TrackingSuspender {
  private:
    AccessTracker &Tracker;
    bool WasTracking = false;

  public:
    TrackingSuspender(AccessTracker &Tracker) : Tracker(Tracker) {
      WasTracking = Tracker.IsTracking;
      Tracker.IsTracking = false;
    }

    ~TrackingSuspender() { Tracker.IsTracking = WasTracking; }

    TrackingSuspender(const TrackingSuspender &) = delete;
    TrackingSuspender(TrackingSuspender &&) = delete;
    TrackingSuspender &operator=(const TrackingSuspender &) = delete;
    TrackingSuspender &operator=(TrackingSuspender &&) = delete;
  };

public:
  AccessTracker(bool StartsActive) { IsTracking = StartsActive; }

public:
  bool operator==(const AccessTracker &Other) const = default;
  bool operator!=(const AccessTracker &Other) const = default;

public:
  void clear() {
    Counter &= ~0x1;
    IsTracking = true;
  }

  void access() {
    if (not IsTracking)
      return;

    // Report the transition from "nothing recorded" to "something recorded" to
    // the active tracking sessions, if any.
    if (Counter == 0)
      detail::reportTrackerSet(*this);

    Counter |= 0x1;
  }

  /// Forget the accesses recorded in the current layer, like clear(), but
  /// without changing whether tracking is active.
  void clearCurrentLayer() { Counter &= ~0x1; }

  void push() {
    bool HasLeadingZeroes = llvm::countLeadingZeros(Counter) != 0;
    revng_assert(HasLeadingZeroes, "More than 8 pushes have been performed");
    Counter = Counter << 1;
  }

  void pop() { Counter = Counter >> 1; }
  bool front() const { return (Counter & 0x1) == 0; }
  bool peak() const { return Counter & 0x1; }
  bool isSet() const { return Counter; }
  void stopTracking() { IsTracking = false; }

  TrackingSuspender suspend() { return TrackingSuspender(*this); }
};

} // namespace revng
