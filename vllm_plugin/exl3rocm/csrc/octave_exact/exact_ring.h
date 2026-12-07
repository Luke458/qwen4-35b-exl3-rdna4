// SPDX-License-Identifier: Apache-2.0
// Per-request exact K/V rows for Octave sparse attention, keyed by logical position.
//
// vLLM's RDNA4 Octave kernels keep exact FP16/BF16 copies of the 64 most recent rows and the 4 sink rows in
// hash tables tagged by the cache slot each row was written to. Under HiSparse the attended rows come from
// a hot buffer, a staged prefix or a re-admitted resident page, none of which is the written slot, so those
// tags cannot be used there. This ring is indexed by request state row and logical position instead:
//   data [rows, recent + 4, KV heads, 2 * 256]  entry pos & (recent - 1) for recent rows, recent + pos for sinks
//   tags [rows, recent + 4] int32               logical position held by the entry, -1 = empty
// `recent` is a power of two of at least a step's tokens + 63, so every row of a step is kept and each
// position in [qpos - 63, qpos] still holds this request's own row (positions are written in order before
// they are attended; with prefix caching the
// caller clears a row when a new request takes it, keeping only sinks with the same first 4 tokens).
// A selected position uses its exact row when the query is at most 63 positions after it and the recent
// entry holds it, or when it is a sink (< 4) and the sink entry holds it: the stock kernel's rule.
#pragma once

#include <cstdint>

namespace exl3_octave {

constexpr int kExactWindow = 64;
constexpr int kExactSinks = 4;

struct ExactRing {
  const void* data;          // nullptr: no exact rows
  const int32_t* tags;
  const int32_t* rows_of_q;  // [tokens] ring row of each query, -1 = none
  const int32_t* logical;    // [tokens, topk] logical position of each selected entry; nullptr = the index
  int64_t logical_stride;
  int rows;
  int recent;                // power of two >= kExactWindow
};

}  // namespace exl3_octave
