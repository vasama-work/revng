#pragma once

//
// This file is distributed under the MIT License. See LICENSE.md for details.
//

#include <vector>

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"

#include "revng/ADT/Ordering.h"
#include "revng/PipeboxCommon/ObjectID.h"

namespace revng::pypeline {

/// Type used for both incoming and outgoing requests
/// Each index maps to the i-th container passed to the 'run' function.
/// The objects of a container form a set: the order in which they are listed
/// carries no meaning (see `sortedRequest`).
using Request = std::vector<std::vector<const ObjectID *>>;

/// Returns \p Unordered with the objects of each container sorted by
/// `ObjectID`.
///
/// A request reaches the runners in whatever order its source had: from
/// Python, the iteration order of a `set` (i.e., its hash table's), from the
/// command line, the order the objects were listed in. Pipes and analyses
/// that visit the requested objects in order (e.g., the data layout analysis,
/// whose result depends on the order it sees functions in) would then produce
/// output depending on that order. The runners sort requests so that the
/// order is a property of the objects alone.
inline Request sortedRequest(const Request &Unordered) {
  Request Result = Unordered;
  for (std::vector<const ObjectID *> &Objects : Result)
    llvm::sort(Objects, PointeeLess<ObjectID>());
  return Result;
}

/// Type representing a path in the model, returned in a set when an analysis
/// runs
using ModelPath = std::string;

/// Defines the access of a container when declaring a Pipe{,Run}Argument. In
/// PipeRuns there needs to be exactly one container with either Write or
/// ReadWrite as that will be the one where the model dependencies will be
/// tracked upon.
enum class Access {
  /// The requested container will only be read (request objects as a
  /// dependency). Note that specifying this allows the container to be used
  /// without `const`, this is intended but should really be used as a
  /// last-resort in situations where the container remains conceptually const
  /// but cannot be for performance reasons.
  Read,
  /// The requested container will be written (don't request objects as a
  /// dependency, the pipe will produce them). This is required when a pipe is
  /// the first to write to a container.
  Write,
  /// The requested container will be overwritten in-place (e.g. LLVM Pipe).
  /// This still requests objects as a dependency.
  ReadWrite,
  /// Automatically detect the access based on const-ness
  /// * const -> Read
  /// * non-const -> ReadWrite
  Auto,
};

template<ConstexprString N, ConstexprString HT, Access A = Access::Auto>
struct PipeArgument {
  static constexpr llvm::StringRef Name = N;
  static constexpr llvm::StringRef HelpText = HT;
  static constexpr Access Access = A;
};

template<typename T,
         ConstexprString N,
         ConstexprString HT,
         Access A = Access::Auto>
struct PipeRunArgument : public PipeArgument<N, HT, A> {
  using Type = T;
};

class Buffer {
private:
  llvm::SmallVector<char, 0> Vector;

public:
  template<typename... T>
  Buffer(T... Args) : Vector(std::forward<T>(Args)...) {}

  llvm::SmallVector<char, 0> &data() { return Vector; }

  // Read the contents
  llvm::ArrayRef<char> data() const { return { Vector.data(), Vector.size() }; }
};

/// Type used to return the dependencies of objects produced by a pipe
/// The first index maps to the i-th container of the pipe
using ObjectDependencies = std::vector<
  std::vector<std::pair<ObjectID, ModelPath>>>;

/// Type used to return advanced invalidation data from a pipe run. Will be fed
/// back to the pipe's `invalidate` function to determine if there are
/// additional objects to invalidate. Each element of the outermost vector maps
/// to the i-th container of the pipe, whereas the innermost one is just a list
/// of pairs of {ObjectID, <opaque invalidation data>}. This structure will be
/// re-fed to the pipe's `invalidate` method for custom invalidation.
using CustomInvalidationData = std::vector<
  std::vector<std::tuple<ObjectID, Buffer>>>;

/// Type representing the output of a `Pipe::run` method
struct PipeOutput {
  ObjectDependencies Dependencies;
  CustomInvalidationData CustomInvalidation;
};

/// Type fed back to a pipe's `invalidate` method
using InvalidationData = std::vector<
  std::vector<std::tuple<ObjectID *, llvm::ArrayRef<uint8_t>>>>;

} // namespace revng::pypeline
