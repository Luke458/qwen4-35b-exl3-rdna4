// SPDX-License-Identifier: Apache-2.0
// exl3_hisparse::resolve_residency: L2-scratch HiSparse residency resolver for RDNA4 (64 KiB LDS).
//
// Upstream vLLM's `hisparse_resolve_residency_kernel` (csrc/hisparse_kernels.cu) places the open-addressing
// union hash table (`2 * sizeof(int32_t) * hash_size`) and compacted LRU output (`sizeof(int16_t) * hot_size`)
// in shared memory (LDS). On 64 KiB LDS GPUs (RDNA4 / gfx1201), that caps Qwen4 QSA (`top_k = 2051`) at
// 3 query rows (`MTP-2`, `device_buffer_size <= 6153`, 63,882 B LDS with a 99.98%-full hash table) and blocks
// MTP-3 (4 rows) and DFlash2 N=5/N=7 (6-8 rows) at any ring size.
//
// This variant keeps the identical deterministic 5-phase residency & LRU algorithm while moving the three large
// per-request arrays (`hash_keys`, `hash_vals`, `lru_out`) into caller-provided per-`state_row` global scratch
// tensors (< 0.5 MiB total, resident in RDNA4's 8 MiB L2 cache) with a full 4x-sparse hash table. Only the
// tiny chunk-prefix / done-bit / counter arrays stay in LDS:
//   LDS = sizeof(int32_t) * (3 * cdiv(hot_size, 32) + 7)
//       = 2.3 KiB @ 6,153 rows, 3.8 KiB @ 10,255 rows (MTP-3), 5.3 KiB @ 14,357 rows (DFlash2 N=5),
//         12.0 KiB even at the int16 maximum of 32,768 rows.

#include <ATen/core/Tensor.h>
#include <c10/hip/HIPGuard.h>
#include <c10/hip/HIPStream.h>
#include <hip/hip_runtime.h>
#include <torch/library.h>

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <optional>

namespace exl3_hisparse {
namespace {

constexpr int kWarpSize = 32;
constexpr int32_t kHashEmpty = -1;
constexpr int32_t kEntryHit = 1 << 30;
constexpr int32_t kEntryMiss = 1 << 29;
constexpr int32_t kEntryInvalid = 1 << 28;
constexpr int32_t kEntrySlotMask = 0xFFFF;
constexpr int kResidencyCounters = 5;
constexpr int kHashLoadInverse = 4;
constexpr int kPrefetchedTopK = 2;

#define EXL3_HISPARSE_BALLOT(pred) \
  static_cast<uint32_t>(__ballot(pred) >> (__lane_id() & 32))

// Workgroup-wide fence + barrier: on RDNA4 (gfx1201), a 1024-thread workgroup spans both CUs of a WGP,
// each with its own L0 vector cache. Fencing before and after the barrier ensures global scratch writes
// flushed from one CU are visible (not stale in L0) on every wave in the workgroup.
__device__ __forceinline__ void wg_sync() {
  __threadfence_block();
  __syncthreads();
  __threadfence_block();
}

__device__ __forceinline__ int32_t wg_load_i32(const int32_t* ptr) {
  return __hip_atomic_load(ptr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
}

__device__ __forceinline__ void wg_store_i32(int32_t* ptr, int32_t val) {
  __hip_atomic_store(ptr, val, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
}

__device__ __forceinline__ int32_t hash_slot(int32_t key, int size) {
  return static_cast<int32_t>(
      __umulhi(static_cast<uint32_t>(key) * 2654435761u, static_cast<uint32_t>(size)));
}

__device__ __forceinline__ int next_slot(int h, int size) {
  return h + 1 == size ? 0 : h + 1;
}

__device__ __forceinline__ int warp_inclusive_scan(int32_t* s_data, int lane_id,
                                                   int offset, int count,
                                                   int accumulator) {
  int idx = lane_id + offset;
  int val = (idx < count) ? s_data[idx] : 0;
#pragma unroll
  for (int i = 1; i < 32; i *= 2) {
    int n = __shfl_up(val, i, kWarpSize);
    if (lane_id >= i) val += n;
  }
  val += accumulator;
  if (idx < count) {
    s_data[idx] = val;
  }
  return __shfl(val, kWarpSize - 1, kWarpSize);
}

__device__ __forceinline__ int32_t block_div(int32_t x, int32_t block_size) {
  return (block_size & (block_size - 1)) == 0 ? x >> (__ffs(block_size) - 1)
                                              : x / block_size;
}

__device__ __forceinline__ int32_t block_mod(int32_t x, int32_t block_size) {
  return (block_size & (block_size - 1)) == 0 ? x & (block_size - 1)
                                              : x % block_size;
}

__device__ __forceinline__ int64_t get_physical_hot_row(
    const int32_t* hot_block_table, int32_t row, int64_t table_stride,
    int32_t block_size, int32_t slot) {
  const int32_t block =
      hot_block_table[static_cast<int64_t>(row) * table_stride +
                      block_div(slot, block_size)];
  return static_cast<int64_t>(block) * block_size + block_mod(slot, block_size);
}

__device__ __forceinline__ void store_hot_index(
    int32_t* hot_indices, int32_t* attention_indices, int32_t index,
    int32_t physical_row, int32_t hot_block_size,
    int64_t attention_block_stride) {
  hot_indices[index] = physical_row;
  if (attention_indices != nullptr) {
    attention_indices[index] =
        physical_row < 0
            ? -1
            : block_div(physical_row, hot_block_size) * attention_block_stride +
                  block_mod(physical_row, hot_block_size);
  }
}

__device__ __forceinline__ int32_t translate_topk_entry(
    const int32_t token_index, const int32_t request_row,
    const int32_t state_row, const int32_t* __restrict__ source_block_table,
    const int32_t* __restrict__ resident_block_table, const int64_t host_rows,
    const int64_t source_bt_stride, const int32_t source_num_reqs,
    const int32_t source_num_blocks, const int32_t source_block_size,
    const int64_t resident_bt_stride, const int32_t resident_num_reqs,
    const int32_t resident_num_blocks, const int32_t resident_block_size,
    int32_t& resident_row) {
  int32_t g = token_index;
  resident_row = -1;
  if (source_block_table != nullptr) {
    const int32_t source_block =
        token_index >= 0 ? block_div(token_index, source_block_size) : -1;
    if (request_row >= 0 && request_row < source_num_reqs &&
        source_block >= 0 && source_block < source_num_blocks) {
      const int32_t physical_block =
          source_block_table[static_cast<int64_t>(request_row) *
                                 source_bt_stride +
                             source_block];
      g = physical_block > 0 ? physical_block * source_block_size +
                                   block_mod(token_index, source_block_size)
                             : -1;
    } else {
      g = -1;
    }
    if (resident_block_table != nullptr) {
      const int32_t resident_block =
          token_index >= 0 ? block_div(token_index, resident_block_size) : -1;
      if (state_row >= 0 && state_row < resident_num_reqs &&
          resident_block >= 0 && resident_block < resident_num_blocks) {
        const int32_t physical_block =
            resident_block_table[static_cast<int64_t>(state_row) *
                                     resident_bt_stride +
                                 resident_block];
        if (physical_block > 0) {
          resident_row = physical_block * resident_block_size +
                         block_mod(token_index, resident_block_size);
        }
      }
    }
  }
  return g >= host_rows ? -1 : g;
}

__device__ __forceinline__ int32_t encode_host_row(const int32_t g) {
  return -2 - g;
}

__device__ __forceinline__ void write_entry_index(
    const int32_t entry, const int row, const int i, const int32_t top_k,
    int32_t* __restrict__ hot_indices, int32_t* __restrict__ attention_indices,
    const int64_t attention_row_stride,
    const int32_t* __restrict__ hot_block_table, const int request_row,
    const int64_t hot_table_stride, const int32_t hot_block_size,
    const int64_t attention_block_stride, const bool first_reference, int& hits,
    int& misses) {
  int32_t* row_out = hot_indices + static_cast<int64_t>(row) * top_k;
  int32_t* row_attention =
      attention_indices != nullptr
          ? attention_indices + static_cast<int64_t>(row) * attention_row_stride
          : nullptr;
  if (entry & kEntryInvalid) {
    store_hot_index(row_out, row_attention, i, -1, hot_block_size,
                    attention_block_stride);
    return;
  }
  store_hot_index(row_out, row_attention, i,
                  static_cast<int32_t>(get_physical_hot_row(
                      hot_block_table, request_row, hot_table_stride,
                      hot_block_size, entry & kEntrySlotMask)),
                  hot_block_size, attention_block_stride);
  if ((entry & kEntryMiss) && first_reference) {
    ++misses;
  } else {
    ++hits;
  }
}

template <int kBlockSize>
__global__ __launch_bounds__(1024) void hisparse_resolve_residency_l2_kernel(
    const int32_t* __restrict__ hot_block_table,
    const int32_t* __restrict__ global_indices,
    const int32_t* __restrict__ request_ids,
    const int32_t* __restrict__ source_block_table,
    const int32_t* __restrict__ resident_block_table,
    int32_t* __restrict__ valid_counts,
    int32_t* __restrict__ swap_host_physical_rows,
    int32_t* __restrict__ swap_device_physical_rows,
    int32_t* __restrict__ swap_counts,
    int32_t* __restrict__ hot_indices,
    int32_t* __restrict__ attention_indices,
    int32_t* __restrict__ device_global_indices,
    int16_t* __restrict__ lru_slots,
    unsigned long long* __restrict__ stats,
    const int32_t* __restrict__ request_state_indices,
    const int32_t request_state_count, const int64_t host_rows,
    const int64_t hot_table_stride, const int32_t hot_block_size_arg,
    const int32_t top_k, const int32_t hot_size, const int32_t hash_size,
    const int32_t max_union_rows, const int64_t region_stride,
    const int64_t attention_block_stride, const int64_t source_bt_stride,
    const int32_t source_num_reqs, const int32_t source_num_blocks,
    const int32_t source_block_size_arg, const int64_t resident_bt_stride,
    const int32_t resident_num_reqs, const int32_t resident_num_blocks,
    const int32_t resident_block_size_arg, const int64_t input_row_stride,
    const int64_t attention_row_stride, const int64_t valid_count_stride,
    const int32_t* __restrict__ num_valid_rows,
    int32_t* __restrict__ scratch_hash_keys,
    int32_t* __restrict__ scratch_hash_vals,
    int16_t* __restrict__ scratch_lru_out,
    const int64_t scratch_hash_stride,
    const int64_t scratch_lru_stride) {
  const int32_t hot_block_size =
      kBlockSize > 0 ? kBlockSize : hot_block_size_arg;
  const int32_t source_block_size =
      kBlockSize > 0 ? kBlockSize : source_block_size_arg;
  const int32_t resident_block_size =
      kBlockSize > 0 ? kBlockSize : resident_block_size_arg;
  const int NUM_WARPS = blockDim.x / kWarpSize;
  const int num_buffer_chunks = (hot_size + kWarpSize - 1) / kWarpSize;

  const int tid = threadIdx.x;
  const int warp_id = tid / kWarpSize;
  const int lane_id = tid % kWarpSize;
  const unsigned int lanes_before = ((unsigned int)1 << lane_id) - 1;
  const int first_row = blockIdx.x;

  int32_t first_topk[kPrefetchedTopK];
#pragma unroll
  for (int k = 0; k < kPrefetchedTopK; ++k) {
    const int i = tid + k * blockDim.x;
    first_topk[k] = i < top_k ? global_indices[static_cast<int64_t>(first_row) *
                                                   input_row_stride +
                                               i]
                              : -1;
  }
  const int valid_rows = num_valid_rows != nullptr
                             ? min(*num_valid_rows, static_cast<int>(gridDim.x))
                             : static_cast<int>(gridDim.x);
  const auto request_of = [&](const int row) -> int32_t {
    if (request_ids == nullptr) return row;
    const int32_t request = request_ids[row];
    return row < valid_rows ? request : -1;
  };
  const int request_row = request_of(first_row);
  const int state_row =
      request_state_indices != nullptr && request_row >= 0 &&
              request_row < request_state_count
          ? request_state_indices[request_row]
          : (request_state_indices == nullptr ? request_row : -1);
  if (state_row < 0) {
    for (int i = tid; i < top_k; i += blockDim.x) {
      hot_indices[static_cast<int64_t>(first_row) * top_k + i] = -1;
      if (attention_indices != nullptr) {
        attention_indices[static_cast<int64_t>(first_row) *
                              attention_row_stride +
                          i] = -1;
      }
    }
    if (valid_counts != nullptr && tid == 0) {
      valid_counts[static_cast<int64_t>(first_row) * valid_count_stride] = 0;
    }
    if (swap_counts != nullptr && tid == 0) {
      swap_counts[first_row] = 0;
    }
    return;
  }
  if (request_ids != nullptr && first_row > 0 &&
      request_of(first_row - 1) == request_row) {
    return;
  }
  int end_row = first_row + 1;
  if (request_ids != nullptr) {
    while (end_row < static_cast<int>(gridDim.x) &&
           request_of(end_row) == request_row) {
      ++end_row;
    }
  }

  int32_t* row_dgi =
      device_global_indices + static_cast<int64_t>(state_row) * region_stride;
  int16_t* row_lru = lru_slots + static_cast<int64_t>(state_row) * hot_size;

  // Per-state-row L2-resident scratch buffers (disjoint across active blocks).
  int32_t* g_hash_keys =
      scratch_hash_keys + static_cast<int64_t>(state_row) * scratch_hash_stride;
  int32_t* g_hash_vals =
      scratch_hash_vals + static_cast<int64_t>(state_row) * scratch_hash_stride;
  int16_t* g_lru_out =
      scratch_lru_out + static_cast<int64_t>(state_row) * scratch_lru_stride;

  // Compact LDS layout (only 3 * num_buffer_chunks + 7 int32 words).
  extern __shared__ char smem_raw[];
  int32_t* s_chunk_off = reinterpret_cast<int32_t*>(smem_raw);
  int32_t* s_evict_off = s_chunk_off + (num_buffer_chunks + 1);
  int32_t* s_counters = s_evict_off + (num_buffer_chunks + 1);
  unsigned int* s_done =
      reinterpret_cast<unsigned int*>(s_counters + kResidencyCounters);

  for (int i = tid; i < num_buffer_chunks + 1; i += blockDim.x) {
    s_chunk_off[i] = 0;
    s_evict_off[i] = 0;
  }
  if (tid < kResidencyCounters) {
    s_counters[tid] = 0;
  }
  __syncthreads();

  // Phase 1: translate every row's request-relative positions in one pass,
  // resolve resident rows directly, and count host-backed positions.
  int32_t* s_row_valid = s_chunk_off;
  const int num_positions = (end_row - first_row) * top_k;
  const auto resolve_position = [&](const int position,
                                    const int32_t token_index) {
    const int row = first_row + position / top_k;
    const int i = position % top_k;
    int32_t* row_out = hot_indices + static_cast<int64_t>(row) * top_k;
    int32_t* row_attention =
        attention_indices != nullptr
            ? attention_indices +
                  static_cast<int64_t>(row) * attention_row_stride
            : nullptr;
    int32_t resident_row;
    const int32_t g = translate_topk_entry(
        token_index, request_row, state_row, source_block_table,
        resident_block_table, host_rows, source_bt_stride, source_num_reqs,
        source_num_blocks, source_block_size, resident_bt_stride,
        resident_num_reqs, resident_num_blocks, resident_block_size,
        resident_row);
    if (resident_row >= 0 || g >= 0)
      atomicAdd(&s_row_valid[row - first_row], 1);
    if (resident_row >= 0) {
      store_hot_index(row_out, row_attention, i, resident_row, hot_block_size,
                      attention_block_stride);
    } else if (g < 0) {
      store_hot_index(row_out, row_attention, i, -1, hot_block_size,
                      attention_block_stride);
    } else {
      row_out[i] = encode_host_row(g);
      atomicAdd(&s_counters[3], 1);
    }
  };
#pragma unroll
  for (int k = 0; k < kPrefetchedTopK; ++k) {
    const int position = tid + k * blockDim.x;
    if (position < num_positions) {
      resolve_position(position,
                       position < top_k
                           ? first_topk[k]
                           : global_indices[static_cast<int64_t>(
                                                first_row + position / top_k) *
                                                input_row_stride +
                                            position % top_k]);
    }
  }
  for (int position = tid + kPrefetchedTopK * blockDim.x;
       position < num_positions; position += blockDim.x) {
    resolve_position(
        position,
        global_indices[static_cast<int64_t>(first_row + position / top_k) *
                           input_row_stride +
                       position % top_k]);
  }
  wg_sync();
  for (int row = first_row + tid; row < end_row; row += blockDim.x) {
    if (valid_counts != nullptr) {
      valid_counts[static_cast<int64_t>(row) * valid_count_stride] =
          s_row_valid[row - first_row];
    }
    s_row_valid[row - first_row] = 0;
  }
  const int host_positions = s_counters[3];
  if (host_positions == 0) {
    for (int row = first_row + tid; row < end_row; row += blockDim.x) {
      if (swap_counts != nullptr) swap_counts[row] = 0;
    }
    return;
  }

  // Initialize the L2-resident open-addressing table for this request's rows.
  const int table_size =
      min(hash_size, kHashLoadInverse * (end_row - first_row) * top_k + 1);
  for (int i = tid; i < table_size; i += blockDim.x) {
    g_hash_keys[i] = kHashEmpty;
    g_hash_vals[i] = INT32_MAX;
  }
  wg_sync();

  // Phase 1b: collect the union of host rows.
  for (int position = tid; position < num_positions; position += blockDim.x) {
    const int32_t stashed =
        hot_indices[static_cast<int64_t>(first_row) * top_k + position];
    if (stashed > -2) continue;
    const int32_t g = encode_host_row(stashed);
    int h = hash_slot(g, table_size);
    bool inserted = false;
    for (int probe = 0; probe < table_size; ++probe) {
      const int32_t old = atomicCAS(&g_hash_keys[h], kHashEmpty, g);
      if (old == kHashEmpty) {
        atomicAdd(&s_counters[1], 1);
        inserted = true;
        break;
      }
      if (old == g) {
        inserted = true;
        break;
      }
      h = next_slot(h, table_size);
    }
    if (inserted) {
      atomicMin(&g_hash_vals[h], position);
    } else {
      atomicAdd(&s_counters[1], max_union_rows + 1);
    }
  }
  wg_sync();
  if (s_counters[1] > max_union_rows) {
    if (tid == 0) {
      printf(
          "HiSparse residency: request %d resolves %d host rows, above the "
          "configured bound of %d\n",
          request_row, s_counters[1], max_union_rows);
    }
    __builtin_trap();
  }

  // Phase 2: scan hot slots in slot order, marking hits on union entries and s_done.
  constexpr int kSlotBatch = 4;
  for (int base = 0; base < hot_size; base += kSlotBatch * blockDim.x) {
    int32_t cached_g[kSlotBatch];
#pragma unroll
    for (int b = 0; b < kSlotBatch; ++b) {
      const int slot = base + b * blockDim.x + tid;
      cached_g[b] = slot < hot_size ? row_dgi[slot] : -1;
    }
#pragma unroll
    for (int b = 0; b < kSlotBatch; ++b) {
      const int slot = base + b * blockDim.x + tid;
      const int32_t g = cached_g[b];
      int h = hash_slot(g, table_size);
      int32_t k = g >= 0 ? g_hash_keys[h] : kHashEmpty;
      bool is_hit = g >= 0 && k == g;
      bool probing = g >= 0 && !is_hit && k != kHashEmpty;
      while (EXL3_HISPARSE_BALLOT(probing) != 0) {
        if (probing) h = next_slot(h, table_size);
        k = probing ? g_hash_keys[h] : kHashEmpty;
        const bool found = probing && k == g;
        is_hit |= found;
        probing = probing && !found && k != kHashEmpty;
      }
      if (is_hit) wg_store_i32(&g_hash_vals[h], kEntryHit | slot);
      const unsigned int hit_bits = EXL3_HISPARSE_BALLOT(is_hit);
      if (lane_id == 0 && slot < hot_size) {
        s_done[slot / kWarpSize] = hit_bits;
      }
    }
  }
  wg_sync();

  // Phase 2b: walk hot slots in LRU order and compact [hits fwd | evict bwd] into g_lru_out.
  const int iters_buffer = (num_buffer_chunks + NUM_WARPS - 1) / NUM_WARPS;
  int total_hit_count = 0;
  int total_evict_count = 0;
  int16_t next_lru = tid < hot_size ? row_lru[tid] : int16_t(-1);
  for (int iter = 0; iter < iters_buffer; iter++) {
    const int chunk_idx = warp_id + iter * NUM_WARPS;
    const bool has_valid_chunk = chunk_idx < num_buffer_chunks;

    const int pos = chunk_idx * kWarpSize + lane_id;
    const bool has_valid_pos = has_valid_chunk && (pos < hot_size);
    const int16_t slot = has_valid_pos ? next_lru : int16_t(-1);
    const int next_pos = pos + NUM_WARPS * kWarpSize;
    next_lru = next_pos < hot_size ? row_lru[next_pos] : int16_t(-1);
    const bool is_hit = slot >= 0 && slot < hot_size &&
                        (s_done[slot / kWarpSize] >> (slot % kWarpSize)) & 1u;
    const bool is_evictable = has_valid_pos && !is_hit;

    int local_hit_off = 0;
    int local_evict_off = 0;
    if (has_valid_chunk) {
      const unsigned int hit_mask = EXL3_HISPARSE_BALLOT(is_hit);
      const unsigned int evict_mask = EXL3_HISPARSE_BALLOT(is_evictable);
      local_hit_off = __popc(hit_mask & lanes_before);
      local_evict_off = __popc(evict_mask & lanes_before);
      if (lane_id == 0) {
        s_chunk_off[chunk_idx + 1] = __popc(hit_mask);
        s_evict_off[chunk_idx + 1] = __popc(evict_mask);
      }
    }
    __syncthreads();

    if (warp_id == 0) {
      total_hit_count =
          warp_inclusive_scan(s_chunk_off, lane_id, chunk_idx + 1,
                              num_buffer_chunks + 1, total_hit_count);
      total_evict_count =
          warp_inclusive_scan(s_evict_off, lane_id, chunk_idx + 1,
                              num_buffer_chunks + 1, total_evict_count);
      if (tid == 0) {
        s_counters[0] = total_hit_count;
      }
    }
    __syncthreads();

    if (is_hit) {
      const int off = s_chunk_off[chunk_idx] + local_hit_off;
      g_lru_out[off] = slot;
    }
    if (is_evictable) {
      const int off = s_evict_off[chunk_idx] + local_evict_off;
      g_lru_out[hot_size - 1 - off] = slot;
    }
  }
  wg_sync();

  for (int i = tid; i < num_buffer_chunks + 1; i += blockDim.x) {
    s_chunk_off[i] = 0;
  }
  __syncthreads();

  // Phase 3: assign eviction slots to misses in deterministic (row, top-k) order.
  const int num_position_chunks = (num_positions + kWarpSize - 1) / kWarpSize;
  const int iters_position = (num_position_chunks + NUM_WARPS - 1) / NUM_WARPS;
  int miss_running_total = 0;
  int entry_hits = 0;
  int entry_misses = 0;
  for (int iter = 0; iter < iters_position; iter++) {
    const int chunk_idx = warp_id + iter * NUM_WARPS;
    const bool has_valid_chunk = chunk_idx < num_position_chunks;

    const int position = chunk_idx * kWarpSize + lane_id;
    int32_t g = -1;
    int h = -1;
    int32_t entry = 0;
    bool is_miss = false;
    if (has_valid_chunk && position < num_positions) {
      const int32_t stashed =
          hot_indices[static_cast<int64_t>(first_row) * top_k + position];
      if (stashed < -1) {
        g = encode_host_row(stashed);
        h = hash_slot(g, table_size);
        while (g_hash_keys[h] != g) {
          h = next_slot(h, table_size);
        }
        entry = wg_load_i32(&g_hash_vals[h]);
        is_miss = entry == position;
      }
    }

    int local_miss_off = 0;
    if (has_valid_chunk) {
      const unsigned int miss_mask_bits = EXL3_HISPARSE_BALLOT(is_miss);
      local_miss_off = __popc(miss_mask_bits & lanes_before);
      if (lane_id == 0) {
        s_chunk_off[chunk_idx + 1] = __popc(miss_mask_bits);
      }
    }
    __syncthreads();

    if (warp_id == 0) {
      miss_running_total =
          warp_inclusive_scan(s_chunk_off, lane_id, chunk_idx + 1,
                              num_position_chunks + 1, miss_running_total);
      if (tid == 0) {
        s_counters[3] = miss_running_total;
      }
    }
    __syncthreads();

    if (is_miss) {
      const int m = s_chunk_off[chunk_idx] + local_miss_off;
      const int16_t evict_slot = g_lru_out[hot_size - 1 - m];
      const int64_t compact_index = static_cast<int64_t>(first_row) * top_k + m;
      if (evict_slot < 0 || evict_slot >= region_stride) {
        entry = kEntryInvalid;
        wg_store_i32(&g_hash_vals[h], entry);
        if (swap_host_physical_rows != nullptr) {
          swap_host_physical_rows[compact_index] = g;
          swap_device_physical_rows[compact_index] = -1;
        }
      } else {
        entry = kEntryMiss | evict_slot;
        wg_store_i32(&g_hash_vals[h], entry);
        if (swap_host_physical_rows != nullptr) {
          swap_host_physical_rows[compact_index] = g;
          swap_device_physical_rows[compact_index] =
              static_cast<int32_t>(get_physical_hot_row(
                  hot_block_table, request_row, hot_table_stride,
                  hot_block_size, evict_slot));
        }
        row_dgi[evict_slot] = g;
      }
    }

    const bool resolved =
        h >= 0 && (entry & (kEntryHit | kEntryMiss | kEntryInvalid));
    if (resolved) {
      write_entry_index(
          entry, first_row + position / top_k, position % top_k, top_k,
          hot_indices, attention_indices, attention_row_stride, hot_block_table,
          request_row, hot_table_stride, hot_block_size, attention_block_stride,
          is_miss, entry_hits, entry_misses);
    }
    if (has_valid_chunk) {
      const unsigned int done_bits = EXL3_HISPARSE_BALLOT(resolved);
      if (lane_id == 0) {
        s_done[chunk_idx] = done_bits;
      }
    }
  }
  wg_sync();

  const int total_hits = s_counters[0];
  const int total_misses = s_counters[3];
  if (swap_counts != nullptr) {
    for (int row = first_row + tid; row < end_row; row += blockDim.x) {
      const int remaining = total_misses - (row - first_row) * top_k;
      swap_counts[row] = max(0, min(top_k, remaining));
    }
  }

  // Phase 4: resolve later cross-row references to misses loaded in Phase 3.
  if (end_row - first_row > 1) {
    for (int position = tid; position < num_positions; position += blockDim.x) {
      if (s_done[position / kWarpSize] & (1u << (position % kWarpSize))) {
        continue;
      }
      const int row = first_row + position / top_k;
      const int32_t stashed =
          hot_indices[static_cast<int64_t>(first_row) * top_k + position];
      if (stashed > -2) continue;
      const int32_t g = encode_host_row(stashed);
      int h = hash_slot(g, table_size);
      while (g_hash_keys[h] != g) {
        h = next_slot(h, table_size);
      }
      write_entry_index(wg_load_i32(&g_hash_vals[h]), row, position % top_k,
                        top_k, hot_indices, attention_indices,
                        attention_row_stride, hot_block_table, request_row,
                        hot_table_stride, hot_block_size,
                        attention_block_stride, false, entry_hits,
                        entry_misses);
    }
  }
  if (stats != nullptr) {
    atomicAdd(&s_counters[4], entry_hits);
    atomicAdd(&s_counters[2], entry_misses);
    __syncthreads();
    if (tid == 0) {
      atomicAdd(&stats[0], static_cast<unsigned long long>(s_counters[4]));
      atomicAdd(&stats[1], static_cast<unsigned long long>(s_counters[2]));
    }
  }

  // Phase 5: write back the updated LRU order.
  const int total_evictable = hot_size - total_hits;
  const int remaining_evictable = total_evictable - total_misses;
  for (int i = tid; i < hot_size; i += blockDim.x) {
    if (i < remaining_evictable) {
      row_lru[i] = g_lru_out[hot_size - 1 - total_misses - i];
    } else if (i < remaining_evictable + total_misses) {
      row_lru[i] = g_lru_out[hot_size - 1 - (i - remaining_evictable)];
    } else {
      row_lru[i] = g_lru_out[i - remaining_evictable - total_misses];
    }
  }
}

using at::Tensor;

int64_t check_2d_rows(const Tensor& t, const char* name, int64_t row_bytes) {
  TORCH_CHECK(t.dim() == 2, name, " must be 2D");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
  TORCH_CHECK(t.size(1) * t.element_size() == row_bytes, name,
              " row width mismatch");
  return t.size(0);
}

void resolve_residency(
    const Tensor& host_cache, const Tensor& hot_cache,
    const Tensor& hot_block_table, const Tensor& global_indices,
    const Tensor& hot_indices, const Tensor& device_global_indices,
    const Tensor& lru_slots,
    const std::optional<Tensor>& request_state_indices, int64_t region_stride,
    int64_t max_union_rows, const std::optional<Tensor>& stats,
    const std::optional<Tensor>& attention_indices,
    int64_t attention_block_stride, const std::optional<Tensor>& request_ids,
    const std::optional<Tensor>& source_block_table, int64_t source_block_size,
    const std::optional<Tensor>& valid_counts,
    const std::optional<Tensor>& swap_host_physical_rows,
    const std::optional<Tensor>& swap_device_physical_rows,
    const std::optional<Tensor>& swap_counts,
    const std::optional<Tensor>& resident_block_table,
    int64_t resident_block_size, const std::optional<Tensor>& num_valid_rows,
    const Tensor& scratch_hash_keys, const Tensor& scratch_hash_vals,
    const Tensor& scratch_lru_out) {
  TORCH_CHECK(host_cache.device().is_cpu(), "host_cache must be CPU memory");
  TORCH_CHECK(hot_cache.is_cuda(), "hot_cache must be on CUDA");
  TORCH_CHECK(hot_block_table.is_cuda() &&
                  hot_block_table.scalar_type() == at::kInt &&
                  hot_block_table.dim() == 2,
              "hot_block_table must be a 2D int32 CUDA tensor");
  TORCH_CHECK(global_indices.is_cuda() && hot_indices.is_cuda() &&
                  device_global_indices.is_cuda() && lru_slots.is_cuda(),
              "index tensors must be on CUDA");
  TORCH_CHECK(global_indices.scalar_type() == at::kInt &&
                  hot_indices.scalar_type() == at::kInt &&
                  device_global_indices.scalar_type() == at::kInt &&
                  lru_slots.scalar_type() == at::kShort,
              "unexpected dtypes for residency tensors");
  TORCH_CHECK(global_indices.dim() == 2 && global_indices.stride(1) == 1,
              "global_indices must be row-major 2D");
  const int64_t num_rows = global_indices.size(0);
  TORCH_CHECK(num_rows >= 0 && num_rows <= INT32_MAX,
              "num_rows must fit the grid");
  TORCH_CHECK(hot_indices.size(0) == num_rows &&
                  hot_indices.size(1) == global_indices.size(1) &&
                  hot_indices.is_contiguous(),
              "hot_indices must have one contiguous row per launch row");
  TORCH_CHECK(device_global_indices.dim() == 2 &&
                  device_global_indices.is_contiguous(),
              "device_global_indices must be contiguous 2D");
  TORCH_CHECK(lru_slots.dim() == 2 &&
                  lru_slots.size(0) == device_global_indices.size(0) &&
                  lru_slots.is_contiguous(),
              "lru_slots must be contiguous with one row per request state");
  TORCH_CHECK(hot_cache.dim() == 3,
              "hot_cache must be [num_blocks, block_size, row_width]");
  const int64_t row_bytes = hot_cache.size(-1) * hot_cache.element_size();
  TORCH_CHECK(row_bytes % 16 == 0, "KV rows must be 16-byte aligned");
  TORCH_CHECK(hot_cache.stride(1) * hot_cache.element_size() == row_bytes,
              "hot-cache rows must be contiguous");
  const int64_t hot_block_size = hot_cache.size(1);
  const int64_t hot_rows = hot_cache.size(0) * hot_block_size;
  const int64_t host_rows = check_2d_rows(host_cache, "host_cache", row_bytes);
  const auto launch_rows = static_cast<int32_t>(num_rows);
  const auto top_k = static_cast<int32_t>(global_indices.size(1));
  const auto hot_size = static_cast<int32_t>(lru_slots.size(1));
  TORCH_CHECK(hot_size >= top_k, "hot buffer size must be >= top_k");
  TORCH_CHECK(hot_size <= 32768, "hot buffer size must fit int16 slots");
  TORCH_CHECK(region_stride == hot_size,
              "region_stride must match the LRU size");
  TORCH_CHECK(device_global_indices.size(1) == region_stride,
              "device_global_indices must cover the full hot region");
  TORCH_CHECK(hot_block_table.size(1) >=
                  (region_stride + hot_block_size - 1) / hot_block_size,
              "hot_block_table has too few columns");
  TORCH_CHECK(hot_rows < INT32_MAX, "hot indices must fit int32");
  TORCH_CHECK(max_union_rows > 0 && max_union_rows <= hot_size,
              "max_union_rows must be in [1, hot_size], got ", max_union_rows);

  const int64_t num_state_rows = device_global_indices.size(0);
  TORCH_CHECK(scratch_hash_keys.is_cuda() && scratch_hash_vals.is_cuda() &&
                  scratch_lru_out.is_cuda(),
              "scratch buffers must be on CUDA");
  TORCH_CHECK(scratch_hash_keys.scalar_type() == at::kInt &&
                  scratch_hash_vals.scalar_type() == at::kInt &&
                  scratch_lru_out.scalar_type() == at::kShort,
              "scratch buffer dtype mismatch");
  TORCH_CHECK(scratch_hash_keys.dim() == 2 && scratch_hash_vals.dim() == 2 &&
                  scratch_lru_out.dim() == 2 &&
                  scratch_hash_keys.is_contiguous() &&
                  scratch_hash_vals.is_contiguous() &&
                  scratch_lru_out.is_contiguous(),
              "scratch buffers must be contiguous 2D");
  TORCH_CHECK(scratch_hash_keys.size(0) >= num_state_rows &&
                  scratch_hash_vals.size(0) >= num_state_rows &&
                  scratch_lru_out.size(0) >= num_state_rows,
              "scratch buffers have too few state rows");
  TORCH_CHECK(scratch_hash_keys.size(1) == scratch_hash_vals.size(1) &&
                  scratch_hash_keys.size(1) > max_union_rows &&
                  scratch_hash_keys.size(1) <= INT32_MAX,
              "scratch hash width must exceed max_union_rows");
  TORCH_CHECK(scratch_lru_out.size(1) >= hot_size,
              "scratch_lru_out width must cover hot_size");

  const int32_t* request_ids_ptr = nullptr;
  const int32_t* source_block_table_ptr = nullptr;
  int64_t source_bt_stride = 0;
  int32_t source_num_reqs = 0;
  int32_t source_num_blocks = 0;
  TORCH_CHECK(request_ids.has_value() == source_block_table.has_value(),
              "request_ids and source_block_table must be provided together");
  if (source_block_table.has_value()) {
    const auto& req = request_ids.value();
    const auto& table = source_block_table.value();
    TORCH_CHECK(req.is_cuda() && req.scalar_type() == at::kInt &&
                    req.numel() >= launch_rows && req.is_contiguous(),
                "request_ids must be contiguous int32 on CUDA");
    TORCH_CHECK(table.is_cuda() && table.scalar_type() == at::kInt &&
                    table.dim() == 2 && table.stride(1) == 1,
                "source_block_table must be row-major 2D int32 on CUDA");
    TORCH_CHECK(source_block_size > 0, "source_block_size must be positive");
    request_ids_ptr = req.const_data_ptr<int32_t>();
    source_block_table_ptr = table.const_data_ptr<int32_t>();
    source_bt_stride = table.stride(0);
    source_num_reqs = static_cast<int32_t>(table.size(0));
    source_num_blocks = static_cast<int32_t>(table.size(1));
  }
  const int32_t* num_valid_rows_ptr = nullptr;
  if (num_valid_rows.has_value()) {
    const auto& vr = num_valid_rows.value();
    TORCH_CHECK(request_ids.has_value(),
                "num_valid_rows requires request_ids");
    TORCH_CHECK(vr.is_cuda() && vr.scalar_type() == at::kInt && vr.numel() == 1,
                "num_valid_rows must be 1-element int32 on CUDA");
    num_valid_rows_ptr = vr.const_data_ptr<int32_t>();
  }
  const int32_t required_hot_rows =
      request_ids_ptr != nullptr ? source_num_reqs : launch_rows;
  TORCH_CHECK(hot_block_table.size(0) >= required_hot_rows,
              "hot_block_table has too few rows");

  const int32_t* resident_block_table_ptr = nullptr;
  int64_t resident_bt_stride = 0;
  int32_t resident_num_reqs = 0;
  int32_t resident_num_blocks = 0;
  if (resident_block_table.has_value()) {
    const auto& table = resident_block_table.value();
    TORCH_CHECK(source_block_table.has_value() && request_ids.has_value(),
                "resident lookup requires request_ids and source_block_table");
    TORCH_CHECK(table.is_cuda() && table.scalar_type() == at::kInt &&
                    table.dim() == 2 && table.stride(1) == 1,
                "resident_block_table must be row-major 2D int32 on CUDA");
    TORCH_CHECK(resident_block_size == hot_block_size,
                "resident and hot block sizes must match");
    resident_block_table_ptr = table.const_data_ptr<int32_t>();
    resident_bt_stride = table.stride(0);
    resident_num_reqs = static_cast<int32_t>(table.size(0));
    resident_num_blocks = static_cast<int32_t>(table.size(1));
  }

  int32_t* valid_counts_ptr = nullptr;
  int64_t valid_count_stride = 0;
  if (valid_counts.has_value()) {
    const auto& counts = valid_counts.value();
    TORCH_CHECK(counts.is_cuda() && counts.scalar_type() == at::kInt &&
                    counts.dim() == 1 && counts.size(0) == launch_rows,
                "valid_counts must be 1D int32 on CUDA");
    valid_counts_ptr = counts.data_ptr<int32_t>();
    valid_count_stride = counts.stride(0);
  }

  int32_t* swap_host_physical_rows_ptr = nullptr;
  int32_t* swap_device_physical_rows_ptr = nullptr;
  int32_t* swap_counts_ptr = nullptr;
  const bool has_compact_swaps = swap_host_physical_rows.has_value();
  TORCH_CHECK(has_compact_swaps == swap_device_physical_rows.has_value() &&
                  has_compact_swaps == swap_counts.has_value(),
              "compact swap tensors must be provided together");
  if (has_compact_swaps) {
    const auto& globals = swap_host_physical_rows.value();
    const auto& hots = swap_device_physical_rows.value();
    const auto& counts = swap_counts.value();
    TORCH_CHECK(globals.is_cuda() && hots.is_cuda() && counts.is_cuda() &&
                    globals.scalar_type() == at::kInt &&
                    hots.scalar_type() == at::kInt &&
                    counts.scalar_type() == at::kInt && globals.dim() == 2 &&
                    hots.dim() == 2 && globals.size(0) == launch_rows &&
                    globals.size(1) == global_indices.size(1) &&
                    hots.size(0) == launch_rows &&
                    hots.size(1) == global_indices.size(1) &&
                    counts.numel() >= launch_rows && globals.is_contiguous() &&
                    hots.is_contiguous() && counts.is_contiguous(),
                "compact swaps must be contiguous int32 matching indices");
    swap_host_physical_rows_ptr = globals.data_ptr<int32_t>();
    swap_device_physical_rows_ptr = hots.data_ptr<int32_t>();
    swap_counts_ptr = counts.data_ptr<int32_t>();
  }

  const int32_t* request_state_ptr = nullptr;
  int32_t request_state_count = 0;
  if (request_state_indices.has_value()) {
    const auto& si = request_state_indices.value();
    TORCH_CHECK(si.is_cuda() && si.scalar_type() == at::kInt && si.dim() == 1 &&
                    si.is_contiguous() && si.numel() <= INT32_MAX,
                "request_state_indices must be contiguous 1D int32 on CUDA");
    request_state_ptr = si.const_data_ptr<int32_t>();
    request_state_count = static_cast<int32_t>(si.numel());
  } else {
    TORCH_CHECK(device_global_indices.size(0) >= launch_rows,
                "device_global_indices has too few rows");
  }

  unsigned long long* stats_ptr = nullptr;
  if (stats.has_value()) {
    const auto& st = stats.value();
    TORCH_CHECK(st.is_cuda() && st.is_contiguous() && st.dim() == 1 &&
                    (st.scalar_type() == at::kUInt64 ||
                     st.scalar_type() == at::kLong) &&
                    st.numel() == 2,
                "stats must be a contiguous 2-element uint64/int64 CUDA tensor");
    stats_ptr = static_cast<unsigned long long*>(st.data_ptr());
  }

  int32_t* attention_indices_ptr = nullptr;
  int64_t attention_row_stride = 0;
  if (attention_indices.has_value()) {
    const auto& indices = attention_indices.value();
    TORCH_CHECK(indices.is_cuda() && indices.scalar_type() == at::kInt &&
                    indices.dim() == 2 && indices.size(0) == launch_rows &&
                    indices.stride(1) == 1 &&
                    indices.size(1) == global_indices.size(1),
                "attention_indices must be row-major int32 matching global_indices");
    TORCH_CHECK(attention_block_stride >= hot_block_size,
                "attention block stride must cover one hot block");
    attention_indices_ptr = indices.data_ptr<int32_t>();
    attention_row_stride = indices.stride(0);
  }

  if (launch_rows == 0 || top_k == 0) {
    return;
  }

  constexpr int kBlockSize = 1024;
  const int num_buffer_chunks = (hot_size + kWarpSize - 1) / kWarpSize;
  const size_t smem_bytes =
      sizeof(int32_t) * (3 * num_buffer_chunks + 2 + kResidencyCounters);
  const int32_t hash_size = static_cast<int32_t>(scratch_hash_keys.size(1));

  const c10::cuda::CUDAGuard device_guard(hot_cache.device());
  const hipStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

  constexpr int kFixedBlockSize = 64;
  const bool fixed_block_size =
      hot_block_size == kFixedBlockSize &&
      (!source_block_table.has_value() ||
       source_block_size == kFixedBlockSize) &&
      (!resident_block_table.has_value() ||
       resident_block_size == kFixedBlockSize);
  auto kernel = fixed_block_size
                    ? hisparse_resolve_residency_l2_kernel<kFixedBlockSize>
                    : hisparse_resolve_residency_l2_kernel<0>;
  kernel<<<launch_rows, kBlockSize, smem_bytes, stream>>>(
      hot_block_table.const_data_ptr<int32_t>(),
      global_indices.const_data_ptr<int32_t>(), request_ids_ptr,
      source_block_table_ptr, resident_block_table_ptr, valid_counts_ptr,
      swap_host_physical_rows_ptr, swap_device_physical_rows_ptr,
      swap_counts_ptr, hot_indices.data_ptr<int32_t>(), attention_indices_ptr,
      device_global_indices.data_ptr<int32_t>(), lru_slots.data_ptr<int16_t>(),
      stats_ptr, request_state_ptr, request_state_count, host_rows,
      hot_block_table.stride(0), static_cast<int32_t>(hot_block_size), top_k,
      hot_size, hash_size, static_cast<int32_t>(max_union_rows), region_stride,
      attention_block_stride, source_bt_stride, source_num_reqs,
      source_num_blocks, static_cast<int32_t>(source_block_size),
      resident_bt_stride, resident_num_reqs, resident_num_blocks,
      static_cast<int32_t>(resident_block_size), global_indices.stride(0),
      attention_row_stride, valid_count_stride, num_valid_rows_ptr,
      scratch_hash_keys.data_ptr<int32_t>(),
      scratch_hash_vals.data_ptr<int32_t>(),
      scratch_lru_out.data_ptr<int16_t>(), scratch_hash_keys.stride(0),
      scratch_lru_out.stride(0));
  const hipError_t launch_err = hipGetLastError();
  TORCH_CHECK(launch_err == hipSuccess,
              "exl3_hisparse residency kernel launch failed: ",
              hipGetErrorString(launch_err));
}

}  // namespace

TORCH_LIBRARY(exl3_hisparse, ops) {
  ops.def(
      "resolve_residency("
      "Tensor host_cache, Tensor(a!) hot_cache, Tensor hot_block_table, "
      "Tensor global_indices, Tensor(b!) hot_indices, "
      "Tensor(c!) device_global_indices, Tensor(d!) lru_slots, "
      "Tensor? request_state_indices, int region_stride, int max_union_rows, "
      "Tensor(e!)? stats, Tensor(f!)? attention_indices, int attention_block_stride, "
      "Tensor? request_ids, Tensor? source_block_table, int source_block_size, "
      "Tensor(g!)? valid_counts, Tensor(h!)? swap_host_physical_rows, "
      "Tensor(i!)? swap_device_physical_rows, Tensor(j!)? swap_counts, "
      "Tensor? resident_block_table, int resident_block_size, "
      "Tensor? num_valid_rows, "
      "Tensor(k!) scratch_hash_keys, Tensor(l!) scratch_hash_vals, "
      "Tensor(m!) scratch_lru_out) -> ()");
  ops.impl("resolve_residency", at::kCUDA, &resolve_residency);
}

}  // namespace exl3_hisparse
