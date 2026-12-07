// SPDX-License-Identifier: Apache-2.0
// One launch per layer and step: resolve each token's ring row (state_rows[token_to_req[t]]) into q_rows and
// copy the written tokens' K|V into the per-request exact ring (exact_ring.h): entry pos & (recent - 1), and
// recent + pos for sinks (pos < 4). Rows are copied as 16-bit words, so FP16 and BF16 are handled alike.
// Replaces ~11 small torch ops per layer (gather, casts, where, cat, four index_copy).

#include <hip/hip_runtime.h>

#include <cstdint>

#include "exact_ring.h"

namespace exl3_octave {
namespace {

__device__ __forceinline__ int64_t load_index(const void* p, bool wide, int64_t i) {
  return wide ? static_cast<const int64_t*>(p)[i] : static_cast<const int32_t*>(p)[i];
}

__global__ __launch_bounds__(128) void ring_store_kernel(
    const uint16_t* key, int64_t key_token_stride, int64_t key_head_stride, const uint16_t* value,
    int64_t value_token_stride, int64_t value_head_stride, const void* positions, bool positions64,
    const void* token_to_req, bool token_to_req64, const void* state_rows, bool state_rows64, int num_state_rows,
    int32_t* q_rows, int num_write, uint16_t* data, int32_t* tags, int recent, int rows, int heads, int head_dim) {
  const int token = blockIdx.x, tid = threadIdx.x;
  const int64_t req = load_index(token_to_req, token_to_req64, token);
  int64_t row = (req >= 0 && req < num_state_rows) ? load_index(state_rows, state_rows64, req) : -1;
  if (row < 0 || row >= rows) row = -1;
  if (tid == 0) q_rows[token] = static_cast<int32_t>(row);
  if (token >= num_write || row < 0) return;
  const int64_t pos = load_index(positions, positions64, token);
  if (pos < 0) return;
  const int entries = recent + kExactSinks;
  const int64_t entry = row * entries + (pos & (recent - 1));
  const int64_t sink = pos < kExactSinks ? row * entries + recent + pos : -1;
  const int width = 2 * head_dim;
  for (int i = tid; i < heads * width; i += blockDim.x) {
    const int head = i / width, d = i - head * width;
    const uint16_t x = d < head_dim ? key[token * key_token_stride + head * key_head_stride + d]
                                    : value[token * value_token_stride + head * value_head_stride + d - head_dim];
    data[(entry * heads + head) * width + d] = x;
    if (sink >= 0) data[(sink * heads + head) * width + d] = x;
  }
  if (tid == 0) {
    tags[entry] = static_cast<int32_t>(pos);
    if (sink >= 0) tags[sink] = static_cast<int32_t>(pos);
  }
}

}  // namespace

int launch_ring_store(const void* key, int64_t key_token_stride, int64_t key_head_stride, const void* value,
                      int64_t value_token_stride, int64_t value_head_stride, const void* positions, bool positions64,
                      const void* token_to_req, bool token_to_req64, const void* state_rows, bool state_rows64,
                      int num_state_rows, int32_t* q_rows, int num_query, int num_write, void* data, int32_t* tags,
                      int recent, int rows, int heads, int head_dim, hipStream_t stream) {
  if (num_query == 0) return hipSuccess;
  ring_store_kernel<<<num_query, 128, 0, stream>>>(
      static_cast<const uint16_t*>(key), key_token_stride, key_head_stride, static_cast<const uint16_t*>(value),
      value_token_stride, value_head_stride, positions, positions64, token_to_req, token_to_req64, state_rows,
      state_rows64, num_state_rows, q_rows, num_write, static_cast<uint16_t*>(data), tags, recent, rows, heads,
      head_dim);
  return hipGetLastError();
}

}  // namespace exl3_octave
