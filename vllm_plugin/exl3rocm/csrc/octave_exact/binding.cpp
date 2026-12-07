// SPDX-License-Identifier: Apache-2.0
// exl3_octave::decode_sparse_ring: vLLM's RDNA4 Octave sparse attention (csrc/attention/octave_rdna4/
// geometry.hip, patched at build time by vllm_plugin/exl3rocm/octave_exact.py) with exact recent/sink rows
// read from a per-request ring keyed by logical position (exact_ring.h) instead of slot-tagged tables.
//   positions [tokens] int32           query positions (None: no exact rows)
//   ring      [rows, recent + 4, KV heads, 512] query dtype (exact_ring.h)
//   ring_tags [rows, recent + 4] int32
//   q_rows    [tokens] int32           ring row of each query
//   logical   [tokens, topk] int32     logical position of each index (None: indices are logical)
// Argument checks follow vLLM's octave_rdna4/torch_bindings.cpp.

#include <ATen/core/Tensor.h>
#include <c10/hip/HIPGuard.h>
#include <c10/hip/HIPStream.h>
#include <torch/library.h>

#include <optional>

#include "exact_ring.h"
#include "kernels.h"

namespace exl3_octave {
namespace geometry {
int launch_decode_sparse_ring(float* out, float* partial, Activation q, PagedCache cache, const int32_t* table,
                              int64_t table_stride, int columns, int requests, int pages, const int32_t* mapping,
                              const int32_t* indices, int64_t index_stride, int topk, const uint32_t* sgn,
                              const int32_t* positions, ExactRing ring, int tokens, int heads, int splits,
                              float scale, int dtype, int format, hipStream_t stream);
}  // namespace geometry

int launch_ring_store(const void* key, int64_t key_token_stride, int64_t key_head_stride, const void* value,
                      int64_t value_token_stride, int64_t value_head_stride, const void* positions, bool positions64,
                      const void* token_to_req, bool token_to_req64, const void* state_rows, bool state_rows64,
                      int num_state_rows, int32_t* q_rows, int num_query, int num_write, void* data, int32_t* tags,
                      int recent, int rows, int heads, int head_dim, hipStream_t stream);

namespace {
using at::Tensor;
constexpr int kHeadDim = 256;

Activation activation(const Tensor& tensor, at::Device device, at::ScalarType dtype) {
  TORCH_CHECK_VALUE(tensor.is_cuda() && tensor.device() == device && tensor.scalar_type() == dtype &&
                        (dtype == at::kHalf || dtype == at::kBFloat16) && tensor.dim() == 3 &&
                        tensor.size(2) == kHeadDim && tensor.stride(2) == 1,
                    "Expected (tokens, heads, 256) FP16 or BF16 on one ROCm device");
  return {tensor.const_data_ptr(), tensor.stride(0), tensor.stride(1)};
}

// vLLM checks the slot size with cache_slot_bytes (decode.hip, not built here); the launcher's format
// dispatch still rejects unknown formats.
PagedCache paged_cache(const Tensor& tensor, at::Device device) {
  TORCH_CHECK_VALUE(tensor.device() == device && tensor.scalar_type() == at::kByte && tensor.dim() == 4 &&
                        tensor.size(3) > 0 && tensor.size(1) > 0 && tensor.size(2) > 0 &&
                        tensor.stride(3) == 1 && tensor.stride(0) % 4 == 0 && tensor.stride(1) % 4 == 0 &&
                        tensor.stride(2) % 4 == 0 && reinterpret_cast<uintptr_t>(tensor.data_ptr()) % 4 == 0,
                    "Expected aligned uint8 cache (pages, KV heads, page size, slot)");
  return {tensor.data_ptr<uint8_t>(), tensor.stride(0), tensor.stride(1), tensor.stride(2),
          static_cast<int>(tensor.size(2)), static_cast<int>(tensor.size(1))};
}

template <typename T>
T* vector_data(const Tensor& tensor, int64_t length, at::Device device) {
  TORCH_CHECK_VALUE(tensor.dim() == 1 && tensor.size(0) == length && tensor.is_contiguous() &&
                        tensor.device() == device && tensor.scalar_type() == c10::CppTypeToScalarType<T>::value,
                    "Expected a contiguous ", c10::CppTypeToScalarType<T>::value, " vector with ", length,
                    " entries on ", device);
  return tensor.data_ptr<T>();
}

const int32_t* int_rows(const Tensor& tensor, at::Device device, const char* name) {
  TORCH_CHECK_VALUE(tensor.dim() == 2 && tensor.stride(1) == 1 && tensor.scalar_type() == at::kInt &&
                        tensor.device() == device,
                    "Expected ", name, " with contiguous int32 rows on ", device);
  return tensor.const_data_ptr<int32_t>();
}

void check_buffer(const Tensor& tensor, at::IntArrayRef shape, at::ScalarType dtype, at::Device device) {
  TORCH_CHECK_VALUE(tensor.sizes() == shape && tensor.scalar_type() == dtype && tensor.device() == device &&
                        tensor.is_contiguous(),
                    "Expected contiguous ", dtype, " buffer of shape ", shape, " on ", device);
}

void decode_sparse_ring(const Tensor& out, const Tensor& query, const Tensor& cache, const Tensor& block_table,
                        const Tensor& q_to_req, const Tensor& indices, const std::optional<Tensor>& scratch,
                        const Tensor& signs, double scale, int64_t splits, int64_t fmt,
                        const std::optional<Tensor>& positions, const std::optional<Tensor>& ring,
                        const std::optional<Tensor>& ring_tags, const std::optional<Tensor>& q_rows,
                        const std::optional<Tensor>& logical) {
  const auto device = query.device();
  const auto dtype = query.scalar_type();
  const auto q = activation(query, device, dtype);
  const auto pages = paged_cache(cache, device);
  const int64_t tokens = query.size(0), heads = query.size(1);
  TORCH_CHECK_VALUE(heads > 0 && heads % pages.heads == 0 && splits >= 1 && splits <= 1024,
                    "Invalid RDNA4 Octave GQA group or split count");
  check_buffer(out, query.sizes(), at::kFloat, device);
  float* partials = nullptr;
  if (splits > 1) {
    TORCH_CHECK_VALUE(scratch.has_value(), "Split attention requires scratch");
    check_buffer(*scratch, {tokens, heads, splits, kHeadDim + 2}, at::kFloat, device);
    partials = scratch->data_ptr<float>();
  }
  const auto* selected = int_rows(indices, device, "sparse index table");
  TORCH_CHECK_VALUE(indices.size(0) == tokens, "Expected one sparse index row per query");
  const int32_t* position_data = nullptr;
  ExactRing exact{};
  if (positions) {
    TORCH_CHECK_VALUE(ring && ring_tags && q_rows, "Exact rows require ring, ring_tags and q_rows");
    position_data = vector_data<int32_t>(*positions, tokens, device);
    TORCH_CHECK_VALUE(ring->dim() == 4, "Expected ring (rows, recent + 4, KV heads, 512)");
    const int64_t rows = ring->size(0), entries = ring->size(1), recent = entries - kExactSinks;
    TORCH_CHECK_VALUE(recent >= kExactWindow && (recent & (recent - 1)) == 0,
                      "Expected a power-of-two recent ring of at least 64 entries");
    check_buffer(*ring, {rows, entries, pages.heads, 2 * kHeadDim}, dtype, device);
    check_buffer(*ring_tags, {rows, entries}, at::kInt, device);
    exact.recent = static_cast<int>(recent);
    exact.data = ring->const_data_ptr();
    exact.tags = ring_tags->const_data_ptr<int32_t>();
    exact.rows_of_q = vector_data<int32_t>(*q_rows, tokens, device);
    exact.rows = static_cast<int>(rows);
    if (logical) {
      TORCH_CHECK_VALUE(logical->sizes() == indices.sizes(), "logical must match indices");
      exact.logical = int_rows(*logical, device, "logical positions");
      exact.logical_stride = logical->stride(0);
    }
  }
  const c10::cuda::CUDAGuard guard(device);
  const int status = geometry::launch_decode_sparse_ring(
      out.data_ptr<float>(), partials, q, pages, int_rows(block_table, device, "page table"), block_table.stride(0),
      static_cast<int>(block_table.size(1)), static_cast<int>(block_table.size(0)), static_cast<int>(cache.size(0)),
      vector_data<int32_t>(q_to_req, tokens, device), selected, indices.stride(0), static_cast<int>(indices.size(1)),
      reinterpret_cast<const uint32_t*>(vector_data<int32_t>(signs, kHeadDim / 32, device)), position_data, exact,
      static_cast<int>(tokens), static_cast<int>(heads), static_cast<int>(splits), static_cast<float>(scale),
      dtype == at::kBFloat16, static_cast<int>(fmt), c10::cuda::getCurrentCUDAStream().stream());
  TORCH_CHECK(status == hipSuccess, "exl3 Octave sparse launch failed: ",
              hipGetErrorString(static_cast<hipError_t>(status)));
}
bool index_vector(const Tensor& t, at::Device device, int64_t min_length, const char* name) {
  TORCH_CHECK_VALUE(t.dim() == 1 && t.is_contiguous() && t.device() == device && t.size(0) >= min_length &&
                        (t.scalar_type() == at::kInt || t.scalar_type() == at::kLong),
                    "Expected ", name, " as a contiguous int32/int64 vector of at least ", min_length,
                    " entries on ", device);
  return t.scalar_type() == at::kLong;
}

// Resolve q_rows[t] = state_rows[token_to_req[t]] (t < q_rows.numel()) and store the first num_write tokens'
// K|V into the ring at their positions.
void ring_store(const Tensor& key, const Tensor& value, const Tensor& positions, const Tensor& token_to_req,
                const Tensor& state_rows, const Tensor& q_rows, int64_t num_write, const Tensor& ring,
                const Tensor& ring_tags) {
  const auto device = key.device();
  const int64_t num_query = q_rows.numel();
  TORCH_CHECK_VALUE(key.dim() == 3 && value.sizes() == key.sizes() && key.stride(2) == 1 && value.stride(2) == 1 &&
                        key.element_size() == 2 && value.scalar_type() == key.scalar_type() &&
                        key.device() == device && value.device() == device,
                    "Expected 16-bit (tokens, KV heads, dim) key and value");
  TORCH_CHECK_VALUE(num_write >= 0 && num_write <= num_query && num_write <= key.size(0),
                    "num_write must be within the query rows and the key rows");
  TORCH_CHECK_VALUE(q_rows.dim() == 1 && q_rows.is_contiguous() && q_rows.scalar_type() == at::kInt &&
                        q_rows.device() == device,
                    "Expected int32 q_rows");
  TORCH_CHECK_VALUE(ring.dim() == 4 && ring.is_contiguous() && ring.scalar_type() == key.scalar_type() &&
                        ring.size(2) == key.size(1) && ring.size(3) == 2 * key.size(2) && ring.device() == device,
                    "Expected a contiguous ring (rows, recent + 4, KV heads, 2 * dim) of the key dtype");
  const int64_t rows = ring.size(0), recent = ring.size(1) - kExactSinks;
  TORCH_CHECK_VALUE(recent >= kExactWindow && (recent & (recent - 1)) == 0, "Expected a power-of-two ring");
  check_buffer(ring_tags, {rows, ring.size(1)}, at::kInt, device);
  const bool pos64 = index_vector(positions, device, num_write, "positions");
  const bool t2r64 = index_vector(token_to_req, device, num_query, "token_to_req");
  const bool rows64 = index_vector(state_rows, device, 0, "state_rows");
  const c10::cuda::CUDAGuard guard(device);
  const int status = launch_ring_store(
      key.const_data_ptr(), key.stride(0), key.stride(1), value.const_data_ptr(), value.stride(0), value.stride(1),
      positions.const_data_ptr(), pos64, token_to_req.const_data_ptr(), t2r64, state_rows.const_data_ptr(), rows64,
      static_cast<int>(state_rows.numel()), q_rows.data_ptr<int32_t>(), static_cast<int>(num_query),
      static_cast<int>(num_write), ring.data_ptr(), ring_tags.data_ptr<int32_t>(), static_cast<int>(recent),
      static_cast<int>(rows), static_cast<int>(key.size(1)), static_cast<int>(key.size(2)),
      c10::cuda::getCurrentCUDAStream().stream());
  TORCH_CHECK(status == hipSuccess, "exl3 ring store launch failed: ",
              hipGetErrorString(static_cast<hipError_t>(status)));
}

}  // namespace

TORCH_LIBRARY(exl3_octave, ops) {
  ops.def(
      "ring_store(Tensor key, Tensor value, Tensor positions, Tensor token_to_req, Tensor state_rows, "
      "Tensor(a!) q_rows, int num_write, Tensor(b!) ring, Tensor(c!) ring_tags) -> ()");
  ops.impl("ring_store", at::kCUDA, &ring_store);
  ops.def(
      "decode_sparse_ring(Tensor(a!) out, Tensor query, Tensor cache, Tensor block_table, Tensor q_to_req, "
      "Tensor indices, Tensor(b!)? scratch, Tensor signs, float scale, int splits, int fmt, "
      "Tensor? positions=None, Tensor? ring=None, Tensor? ring_tags=None, Tensor? q_rows=None, "
      "Tensor? logical=None) -> ()");
  ops.impl("decode_sparse_ring", at::kCUDA, &decode_sparse_ring);
}
}  // namespace exl3_octave
