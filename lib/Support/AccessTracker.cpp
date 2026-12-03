//
// This file is distributed under the MIT License. See LICENSE.md for details.
//

#include <mutex>
#include <vector>

#include "llvm/ADT/STLExtras.h"

#include "revng/Support/AccessTracker.h"
#include "revng/Support/Assert.h"

namespace revng::detail {

// Start from 1: a TrackingContainer starts with epoch 0, i.e., "not reported".
std::atomic<uint32_t> TrackingEpoch = 1;

/// Number of active sessions, readable without taking the lock.
static std::atomic<unsigned> ActiveSessionsCount = 0;

static std::vector<TrackingSessionBase *> &activeSessions() {
  static std::vector<TrackingSessionBase *> Sessions;
  return Sessions;
}

std::mutex &trackingSessionsLock() {
  static std::mutex Lock;
  return Lock;
}

/// Whether the current thread is running a session operation.
static thread_local bool InSessionOperation = false;

TrackingSessionOperation::TrackingSessionOperation() :
  Guard(trackingSessionsLock()) {
  InSessionOperation = true;
}

TrackingSessionOperation::~TrackingSessionOperation() {
  InSessionOperation = false;
}

void registerTrackingSession(TrackingSessionBase &Session) {
  std::lock_guard Guard(trackingSessionsLock());
  auto &Sessions = activeSessions();
  revng_assert(not llvm::is_contained(Sessions, &Session));
  Sessions.push_back(&Session);
  ++ActiveSessionsCount;
  ++TrackingEpoch;
}

void unregisterTrackingSession(TrackingSessionBase &Session) {
  std::lock_guard Guard(trackingSessionsLock());
  auto &Sessions = activeSessions();
  auto It = llvm::find(Sessions, &Session);
  revng_assert(It != Sessions.end());
  Sessions.erase(It);
  --ActiveSessionsCount;
  ++TrackingEpoch;
}

void reportTrackerSet(AccessTracker &Tracker) {
  if (ActiveSessionsCount.load(std::memory_order_relaxed) == 0)
    return;

  revng_assert(not InSessionOperation,
               "Access recorded while updating a tracking session");

  std::lock_guard Guard(trackingSessionsLock());
  for (TrackingSessionBase *Session : activeSessions())
    Session->onTrackerSet(Tracker);
}

void reportContainerKeyRecorded(const void *Container) {
  if (ActiveSessionsCount.load(std::memory_order_relaxed) == 0)
    return;

  revng_assert(not InSessionOperation,
               "Access recorded while updating a tracking session");

  std::lock_guard Guard(trackingSessionsLock());
  for (TrackingSessionBase *Session : activeSessions())
    Session->onContainerKeyRecorded(Container);
}

} // namespace revng::detail
