#pragma once

#include "common/common.hpp"
#include "common/launch_utils.cuh"
#include "common/sm90_utils.cuh"
#include "cute/arch/cluster_sm90.hpp"
#include "tiny_infer/utils/device.hpp"
#include "tiny_infer/utils/utils.h"

#include <cstdint>
#include <cuda.h>
#include <cuda/std/limits>
#include <numeric>
/*
Top-k kernels for MoE, with renorm prob option. Based off of flashinfer's topk kernels:
https://github.com/flashinfer-ai/flashinfer/blob/main/include/flashinfer/topk.cuh
*/

/*
for moe expert selection, we don't need to worry about different K per row
*/

// Radix traits, type-specialized

namespace tiny_infer {
namespace kernels {
namespace topk_impl {

template <typename dtype_t> struct RadixTopKTraits;

template <> struct RadixTopKTraits<float> {
  using OrderedType = uint32_t;

  template <uint32_t RADIX_BITS> static __host__ __device__ constexpr uint32_t num_rounds() {
    return sizeof(OrderedType) * 8 / RADIX_BITS;
  }

  __device__ __forceinline__ static OrderedType toOrdered(float val) {
    if (__isnan(val)) {
      return 0;
    }
    // to preserve order, negative numbers get all their bits flipped while positive flip sign bit, since its uint
    uint bits = __float_as_uint(val);
    return (bits & 0x80000000) ? ~bits : bits ^ (0x80000000);
  }
  __device__ __forceinline__ static float fromOrdered(OrderedType val) {
    uint32_t bits = (val & 0x80000000) ? val ^ (0x80000000) : ~val;
    return __uint_as_float(bits);
  }

  __device__ __forceinline__ static float NegInf() { return -cuda::std::numeric_limits<float>::infinity(); }
};

template <> struct RadixTopKTraits<__nv_bfloat16> {
  using OrderedType = uint16_t;
  template <uint32_t RADIX_BITS> static __host__ __device__ constexpr uint32_t num_rounds() {
    return sizeof(OrderedType) * 8 / RADIX_BITS;
  }

  __device__ __forceinline__ static OrderedType toOrdered(__nv_bfloat16 val) {
    if (__isnan(val)) {
      return 0;
    }
    ushort bits = __bfloat16_as_ushort(val);
    return (bits & 0x8000) ? static_cast<uint16_t>(~bits) : static_cast<uint16_t>(bits ^ 0x8000);
  }
  __device__ __forceinline__ static __nv_bfloat16 fromOrdered(OrderedType ordered) {
    uint16_t bits = (ordered & 0x8000) ? static_cast<uint16_t>(ordered ^ 0x8000) : static_cast<uint16_t>(~ordered);
    return __ushort_as_bfloat16(bits);
  }

  __device__ __forceinline__ static __nv_bfloat16 NegInf() {
    return __ushort_as_bfloat16(
        static_cast<uint16_t>(0xFF80)); // 7 mantissa bits 0, exponent and sign = 1, -inf in BF16
  }
};

template <> struct RadixTopKTraits<__half> {
  using OrderedType = uint16_t;
  template <uint32_t RADIX_BITS> static __host__ __device__ constexpr uint32_t num_rounds() {
    return sizeof(OrderedType) * 8 / RADIX_BITS;
  }

  __device__ __forceinline__ static OrderedType toOrdered(__half val) {
    if (__isnan(val)) {
      return 0;
    }
    ushort bits = __half_as_ushort(val);
    return (bits & 0x8000) ? static_cast<uint16_t>(~bits) : static_cast<uint16_t>(bits ^ 0x8000);
  }
  __device__ __forceinline__ static __half fromOrdered(OrderedType ordered) {
    uint16_t bits = (ordered & 0x8000) ? static_cast<uint16_t>(ordered ^ 0x8000) : static_cast<uint16_t>(~ordered);
    return __ushort_as_half(bits);
  }

  __device__ __forceinline__ static __half NegInf() {
    return __ushort_as_half(static_cast<uint16_t>(0xFC00)); // -inf in FP16
  }
};

// global state shared across MultiCTAs describing current Radix Select State
struct RadixRowState {
  uint32_t histogram[3][256]; // triple buffered, 256 = 2^(RADIX_BITS = 8)
  uint32_t remaining_k;       // AFTER current round
  uint32_t prefix;            // TODO: not sure yet
  int arrival_counter;        // inter-CTA sync counter
  int output_counter;
  float sum_topk; // for renorm later
};

/*
Suffix sum in shared memory, need to calculate across buckets
there is an argument here to use double buffering on the suffix sums - in the grand scheme of the kernel though this
won't give too much optimization
*/

template <uint32_t kNumThreads> __device__ __forceinline__ void radix_suffix_sum(uint32_t *suffix_sum, uint32_t tx) {
  constexpr uint32_t RADIX = 256;
  for (uint32_t stride = 1; stride < RADIX; stride <<= 1) {
    uint32_t val = 0;
    if (tx < RADIX) {
      val = suffix_sum[tx];      // startin value
      if (tx + stride < RADIX) { // in bounds
        val += suffix_sum[tx + stride];
      }
    }
    __syncthreads();
    if (tx < RADIX) {
      suffix_sum[tx] = val;
    }
    __syncthreads();
  }
}

/*
Helper method to find the topk threshold bucket from the 256 radix buckets
*/

__device__ __forceinline__ void find_threshold_bucket(uint32_t *suffix_sum, uint32_t remaining_k,
                                                      uint32_t *found_bucket, uint32_t *found_remaining_k,
                                                      uint32_t tix) {
  constexpr uint32_t RADIX = 256;
  if (tix == 0) {
    *found_bucket = 0;
    *found_remaining_k = 0;
  }
  __syncthreads();
  if (tix < RADIX) {
    uint32_t gte = suffix_sum[tix];
    uint32_t gt = (tix + 1 < RADIX) ? suffix_sum[tix + 1] : 0;

    if (gte >= remaining_k &&
        gt < remaining_k) { // since it's suffix sums, we check if the >= count is greater, but the > count is smaller,
                            // that means this bucket has the top-k threshold
      *found_bucket = tix;
      *found_remaining_k = remaining_k - gt; // subtract the gt, narrowing k
    }
  }
  __syncthreads();
}

// builds histogram for one round of radix, using bit shifts

template <uint32_t kNumThreads, typename OrderedType>
__device__ __forceinline__ void build_histogram(const OrderedType *shared_ordered, // loaded in shared types (converted)
                                                uint32_t num_elem,
                                                uint32_t *local_histogram, // size 256
                                                uint32_t prefix,           // number of high k bits already done
                                                uint32_t shift,
                                                uint32_t round, // curent round [0, NUM_ROUNDS - 1]
                                                uint32_t tx) {
  constexpr uint32_t ORDERED_BITS = sizeof(OrderedType) * 8;
  constexpr uint32_t RADIX_BITS = 8;

  for (uint32_t i = tx; i < num_elem; i += kNumThreads) {
    OrderedType ordered = shared_ordered[i];

    const OrderedType mask = (round == 0)
                                 ? OrderedType(0)
                                 : static_cast<OrderedType>(~OrderedType(0) << (ORDERED_BITS - round * RADIX_BITS));
    if ((ordered & mask) == static_cast<OrderedType>(prefix)) {
      uint32_t bucket = (ordered >> shift) & 0xFF;
      atomicAdd(&local_histogram[bucket], 1);
    }
  }
  __syncthreads();
}

template <uint32_t kNumThreads, typename OrderedType, bool SINGLE_CTA>
__device__ __forceinline__ OrderedType radix_select_smem(const OrderedType *shared_ordered, uint32_t cta_num_elems,
                                                         uint32_t k, uint32_t *local_histogram, uint32_t *suffix_sum,
                                                         uint32_t *shared_scalars, // metadata for the algoorithm
                                                         uint32_t ctas_per_group, uint32_t cta_in_group, uint32_t tx,
                                                         uint32_t iter, uint32_t &out_local_gt_count) {
  constexpr uint32_t RADIX = 256;
  constexpr uint32_t RADIX_BITS = 8;
  constexpr uint32_t ORDERED_BITS = sizeof(OrderedType) * 8;
  constexpr uint32_t NUM_ROUNDS = ORDERED_BITS / RADIX_BITS;

  uint32_t &prefix_cache = shared_scalars[0];
  uint32_t &remaining_k_cache = shared_scalars[1];
  uint32_t &found_bucket = shared_scalars[2];
  uint32_t &found_remaining_k = shared_scalars[3];
  uint32_t &shared_output_counter = shared_scalars[4];

  // initialize cache variables
  if (tx == 0) {
    prefix_cache = 0;
    remaining_k_cache = k;
    shared_output_counter = 0;
  }
  SINGLE_CTA ? __syncthreads() : cute::cluster_sync();

  for (uint32_t round = 0; round < NUM_ROUNDS; ++round) {
    // uint32_t global_round = iter * NUM_ROUNDS + round;
    uint32_t shift = ORDERED_BITS - (round + 1) * RADIX_BITS;
    uint32_t prefix = prefix_cache;
    uint32_t remaining_k = remaining_k_cache;

    for (uint32_t i = tx; i < RADIX; i += kNumThreads) {
      local_histogram[i] = 0;
    }
    __syncthreads();

    for (uint32_t i = tx; i < cta_num_elems; i += kNumThreads) {
      OrderedType ordered = shared_ordered[i];

      const OrderedType mask = (round == 0)
                                   ? OrderedType(0)
                                   : static_cast<OrderedType>(~OrderedType(0) << (ORDERED_BITS - round * RADIX_BITS));
      if ((ordered & mask) == static_cast<OrderedType>(prefix)) {
        uint32_t bucket = (ordered >> shift) & 0xFF;
        atomicAdd(&local_histogram[bucket], 1);
      }
    }
    __syncthreads();

    if constexpr (!SINGLE_CTA) {
      cute::cluster_sync();
      // once every cluster has arrived here, we need to
      for (int i = tx; i < RADIX; i += kNumThreads) {
        uint32_t total = 0;
// note that this is not determinstic
#pragma unroll
        for (int peer = 1; peer < ctas_per_group; peer++) {
          uint32_t peer_rank = (peer + cta_in_group) % ctas_per_group;
          uint32_t peer_hist_addr = mapa_shared_addr_cluster(local_histogram + i, peer_rank);
          total += ld_shared_cluster_u32(peer_hist_addr);
        }
        suffix_sum[i] = local_histogram[i] + total;
      }

    } else {
      for (int i = tx; i < RADIX; i += kNumThreads) {
        suffix_sum[i] = local_histogram[i];
      }
    }
    __syncthreads();

    radix_suffix_sum<kNumThreads>(suffix_sum, tx);

    // find threshold now
    if (tx == 0) {
      found_bucket = 0;
      found_remaining_k = remaining_k;
    }
    __syncthreads();
    if (tx < RADIX) {
      uint32_t gte = suffix_sum[tx];
      uint32_t gt = (tx + 1 < RADIX) ? suffix_sum[tx + 1] : 0;

      if (gte >= remaining_k &&
          gt < remaining_k) { // since it's suffix sums, we check if the >= count is greater, but the > count is
                              // smaller, that means this bucket has the top-k threshold
        found_bucket = tx;
        found_remaining_k = remaining_k - gt; // subtract the gt, narrowing k
      }
    }
    __syncthreads();

    if (tx == 0) {
      prefix_cache = prefix | (found_bucket
                               << shift); // we update the prefix with the found bucket know, adding to the prefix bits
      remaining_k_cache = found_remaining_k;
    }
    __syncthreads();
  }

  OrderedType ordered_pivot =
      static_cast<OrderedType>(prefix_cache); // after all rounds, the prefix will just be the top kth element

  // get the count of > pivot elements by scanning shared_ordered

  if (tx == 0) {
    suffix_sum[0] = 0;
  }
  __syncthreads();

  uint32_t my_gt_count = 0;
#pragma unroll 2
  for (uint32_t i = tx; i < cta_num_elems; i += kNumThreads) {
    if (shared_ordered[i] > ordered_pivot) {
      my_gt_count++;
    }
  }

  for (int offset = 16; offset > 0; offset >>= 1) {
    my_gt_count += __shfl_down_sync(uint32_t(-1), my_gt_count, offset);
  }

  int lane = tx & 0x1f;
  if (lane == 0 && my_gt_count > 0) {
    atomicAdd(&suffix_sum[0], my_gt_count);
  }
  __syncthreads();

  out_local_gt_count = suffix_sum[0];
  return ordered_pivot;
}

template <uint32_t kNumThreads, typename dtype_t, typename Traits, uint32_t VEC_SIZE>
__device__ __forceinline__ void load_to_shared(dtype_t *input, typename Traits::OrderedType *shared_ordered,
                                               uint32_t cta_start, uint32_t cta_chunk_size, uint32_t tx) {
  using OrderedType = typename Traits::OrderedType;
  using vec_load = VEC_LOAD<sizeof(dtype_t) * 8 * VEC_SIZE, dtype_t>;
  using vec_t = typename vec_load::ptr_type;

  const uint32_t aligned_numel = (cta_chunk_size / VEC_SIZE) * VEC_SIZE;

#pragma unroll 2
  for (int i = tx * VEC_SIZE; i < aligned_numel; i += kNumThreads * VEC_SIZE) {
    vec_t load = ld_global_uint_dispatch<vec_t>(reinterpret_cast<vec_t *>(&input[cta_start + i]));
    alignas(16) dtype_t arr[VEC_SIZE];
    VEC_LOAD_CVT<vec_t, dtype_t>::convert(load, &arr[0]);
#pragma unroll
    for (int j = 0; j < VEC_SIZE; j++) {
      shared_ordered[i + j] = Traits::toOrdered(arr[j]);
    }
  }
  // handle ragged tail
  for (uint32_t i = aligned_numel + tx; i < cta_chunk_size; i += kNumThreads) {
    shared_ordered[i] = Traits::toOrdered(input[cta_start + i]);
  }
  __syncthreads();
}

// helper method to atomically increment the index counter to ensure topk indices are correctly found
template <uint32_t kNumThreads, bool SINGLE_CTA, typename OrderedType, typename OutputLambda>
__device__ __forceinline__ void
radix_collect_indices(const OrderedType *shared_ordered, uint32_t cta_num_elements, uint32_t cta_chunk_start,
                      uint32_t k, OrderedType ordered_pivot,
                      uint32_t local_gt_count, // per-cta >= count
                      uint32_t *local_histogram,
                      uint32_t *shared_output_counter, // when SINGLE_CTA = false, DSMEM counter initialized on CTA = 0,
                                                       // unused when SINGLE_CTA = false
                      uint32_t cluster_counter,        // unused when SINGLE_CTA = true
                      uint32_t ctas_per_group, uint32_t tx, OutputLambda output_func) {

  // we use the histograms for the local and global counts
  uint32_t &local_offset_gt = local_histogram[0];
  uint32_t &global_base_gt = local_histogram[1];

  if (tx == 0) {
    local_offset_gt = 0; // init to 0
    if (local_gt_count > 0) {
      if constexpr (SINGLE_CTA) { // for single cta it's useless
        global_base_gt = atomicAdd(shared_output_counter, local_gt_count);
      } else {
        global_base_gt = atom_add_shared_cluster(cluster_counter, local_gt_count);
      }
    }
  }
  __syncthreads();

// elements > pivot
#pragma unroll 2
  for (uint32_t i = tx; i < cta_num_elements; i += kNumThreads) {
    OrderedType ordered_val = shared_ordered[i];
    if (ordered_val > ordered_pivot) {
      uint32_t local_pos = atomicAdd(&local_offset_gt, 1);
      int pos = global_base_gt + local_pos;
      if (pos >= 0 && pos < static_cast<int>(k)) {
        output_func(cta_chunk_start + i, ordered_val, pos); // inputs: global_index, value, top-k position
      } else {
        printf("Error, pos = %d out of bounds (k = %u) \n", pos, k);
      }
    }
  }

  // barrier to ensure cluster CTAs finish writing GT elements
  if constexpr (!SINGLE_CTA) {
    cute::cluster_sync();
  } else {
    __syncthreads();
  }

// elements == pivot
// it's ok to do a double pass, we want to ensure all GT elements are done first
#pragma unroll 2
  for (uint32_t i = tx; i < cta_num_elements; i += kNumThreads) {
    OrderedType ordered_val = shared_ordered[i];
    if (ordered_val == ordered_pivot) {
      int pos;
      if constexpr (SINGLE_CTA) {
        pos = atomicAdd(shared_output_counter, 1);
      } else {
        pos = atom_add_shared_cluster(cluster_counter, 1);
      }

      if (pos < static_cast<int>(k)) {
        output_func(cta_chunk_start + i, ordered_val, pos);
      }
    }
  }
}

template <uint32_t kNumThreads, bool SINGLE_CTA, typename dtype_t, typename index_t, uint32_t VEC_SIZE,
          bool kSoftmaxEpilogue>
__global__ void __launch_bounds__(kNumThreads) RadixTopKKernel_Unified(
    dtype_t *logits, index_t *output_indices, dtype_t *output_values, uint32_t top_k_val, uint32_t *top_k_arr,
    uint32_t num_rows,      // total number of tokens
    uint32_t chunk_size,    // number of elements per CTA
    uint32_t hidden_dim,    // this is always fixed for now - but subject to change for more complex storage formats
    uint32_t ctas_per_group // runtime cluster size
) {

  using Traits = RadixTopKTraits<dtype_t>;
  using OrderedType = typename Traits::OrderedType;

  constexpr uint32_t RADIX = 256;
  const uint32_t global_cta_id = blockIdx.x;
  const uint32_t group_id = global_cta_id / ctas_per_group;
  const uint32_t cta_in_group = global_cta_id % ctas_per_group;
  const uint32_t tx = threadIdx.x;

  const uint32_t warp_id = threadIdx.x / 32;
  const uint32_t lane_id = threadIdx.x & 0x1f;

  extern __shared__ uint8_t smem[];
  const uint32_t num_scalars = 5;
  constexpr size_t fixed_smem_size = (RADIX + RADIX + num_scalars) * sizeof(uint32_t);
  uint32_t *local_histogram = reinterpret_cast<uint32_t *>(smem);
  uint32_t *suffix_sum = local_histogram + RADIX;
  uint32_t *shared_scalars = suffix_sum + RADIX;
  // float *shared_sum = reinterpret_cast<float *>(shared_scalars + 4);

  uint32_t *shared_output_counter;
  uint32_t cluster_counter;
  if constexpr (SINGLE_CTA) {
    shared_output_counter = &shared_scalars[4];
  } else {
    cluster_counter = mapa_shared_addr_cluster(&shared_scalars[4], 0);
  }
  size_t ordered_offset = ti_align(fixed_smem_size, 16);
  OrderedType *shared_ordered = reinterpret_cast<OrderedType *>(smem + ordered_offset);

  // grid metadata, total loops
  uint32_t num_groups = gridDim.x / ctas_per_group;
  uint32_t total_iterations = ti_ceil_div(num_rows, num_groups);

  for (uint32_t iter = 0; iter < total_iterations; iter++) {
    uint32_t cur_row = group_id + iter * num_groups;
    if (cur_row >= num_rows)
      break;

    const uint32_t cta_start = chunk_size * cta_in_group;
    const uint32_t cta_end = min(cta_start + chunk_size, hidden_dim);
    const uint32_t actual_cta_numel = cta_end - cta_start;

    uint32_t k = top_k_arr == nullptr ? top_k_val : top_k_arr[cur_row];
    DEVICE_ASSERT(k <= 256); // keep K reasonable for this kernel. not even sure when K would be this large
    // index offset
    index_t *row_output_indices = output_indices + cur_row * top_k_val;
    dtype_t *row_outputs_values = output_values + cur_row * top_k_val;
    // handle trivial case

    if (k >= hidden_dim) {
      for (uint32_t i = tx; i < cta_end - cta_start; i += kNumThreads) {
        if (cta_start + i < k) {
          row_output_indices[cta_start + i] = static_cast<index_t>(cta_start + i);
          row_outputs_values[cta_start + i] = static_cast<dtype_t>(logits[cur_row * hidden_dim + cta_start + i]);
        }
      }
      continue;
    }

    // k < hidden_dim case (more common)
    dtype_t *row_logits = logits + cur_row * hidden_dim;
    load_to_shared<kNumThreads, dtype_t, Traits, VEC_SIZE>(row_logits, shared_ordered, cta_start, actual_cta_numel, tx);
    // (syncthreads is already here)
    uint32_t local_gt_count = 0;
    OrderedType ordered_pivot = radix_select_smem<kNumThreads, OrderedType, SINGLE_CTA>(
        shared_ordered, actual_cta_numel, k, local_histogram, suffix_sum, shared_scalars, ctas_per_group, cta_in_group,
        tx, iter, local_gt_count);

    // suffix sums also contains the local_gt_count
    // now we collect indices
    radix_collect_indices<kNumThreads, SINGLE_CTA>(
        shared_ordered, actual_cta_numel, cta_start, k, ordered_pivot, local_gt_count, local_histogram,
        shared_output_counter, cluster_counter, ctas_per_group, tx,
        [&](uint32_t original_idx, OrderedType ordered_val, int k_pos) {
          row_output_indices[k_pos] = static_cast<index_t>(original_idx); // expert index
          row_outputs_values[k_pos] = Traits::fromOrdered(ordered_val);
        });

    if constexpr (kSoftmaxEpilogue) {
      // for the current row, just quickly find the max
      // k < 32 for num experts, if it's not we can use threaded
      if (k <= 32) {
        // warp reduction
        // find max first
        if (warp_id == 0) {
          float row_val = to_float(row_outputs_values[lane_id]);
          float max_val = (lane_id < k) ? row_val : -cuda::std::numeric_limits<float>::infinity();
          for (uint32_t offset = 1; offset < 32; offset <<= 1) {
            max_val = max(__shfl_xor_sync(uint32_t(-1), max_val, offset), max_val);
          }
          float numerator = __expf(row_val - max_val);
          float denom = (lane_id < k) ? numerator : 0;
          for (uint32_t offset = 1; offset < 32; offset <<= 1) {
            denom += __shfl_xor_sync(uint32_t(-1), denom, offset);
          }
          if (lane_id < k) {
            row_outputs_values[lane_id] = from_float<dtype_t>(numerator * __frcp_rn(denom));
          }
        }
      } else {
        // strided warp reduction - this kind of only works when K < some threshold, probably 512 otherwise it gets
        // messy
        if (warp_id == 0) {
          float k_vals[8]; // 256 / 32, capped K
          float max_val = -cuda::std::numeric_limits<float>::infinity();
          for (uint32_t i = lane_id, x = 0; i < k; i += 32, x++) {
            k_vals[x] = to_float(row_outputs_values[i]);
            max_val = max(k_vals[x], max_val);
          }
          for (uint32_t offset = 1; offset < 32; offset <<= 1) {
            max_val = max(__shfl_xor_sync(uint32_t(-1), max_val, offset), max_val);
          }
          float denom = 0;
          for (uint32_t i = lane_id, x = 0; i < k; i += 32, x++) {
            denom += __expf(k_vals[x] - max_val);
          }
          for (uint32_t offset = 1; offset < 32; offset <<= 1) {
            denom += __shfl_xor_sync(uint32_t(-1), denom, offset);
          }
          for (uint32_t i = lane_id, x = 0; i < k; i += 32, x++) {
            row_outputs_values[i] = from_float<dtype_t>(__expf(k_vals[x] - max_val) * __frcp_rn(denom));
          }
        }
      }
      __syncthreads();
    }
  }
}

// incomplete, will complete later for sampling
template <uint32_t kNumThreads, bool SINGLE_CTA, typename dtype_t, typename index_t>
__global__ void __launch_bounds__(kNumThreads)
    RadixTopKRenormProbKernel_Unified(dtype_t *probs,                          // (batch_size, hidden_dim)
                                      dtype_t *renormed_prob,                  // (batch_size, hidden_dim)
                                      index_t *top_k_arr,                      // [batch] or nullptr
                                      uint32_t top_k_val, uint32_t vocab_size, // hidden_size
                                      uint32_t batch_size, uint32_t cta_numel, uint32_t ctas_per_group) {
  using Traits = RadixTopKTraits<dtype_t>;
  using OrderedType = typename Traits::OrderedType;

  constexpr uint32_t RADIX = 256;
  const uint32_t global_cta_id = blockIdx.x;
  const uint32_t group_id = global_cta_id / ctas_per_group;
  const uint32_t cta_in_group = global_cta_id % ctas_per_group;
  const uint32_t tx = threadIdx.x;

  const uint32_t vec_size = std::gcd(16 / sizeof(dtype_t), vocab_size);

  extern __shared__ uint8_t smem[];
  constexpr size_t fixed_smem_size = (RADIX + RADIX + 4) * sizeof(uint32_t) + sizeof(float);
  uint32_t *local_histogram = reinterpret_cast<uint32_t *>(smem);
  uint32_t *suffix_sums = local_histogram + RADIX;
  uint32_t *shared_scalars = suffix_sums + RADIX;
  float *shared_sum = reinterpret_cast<float *>(shared_scalars + 4);

  // align starting pointer of ordered cache to 16 bytes for 128 bit loads
  size_t ordered_offset = ti_align(fixed_smem_size, 16);
  OrderedType *shared_ordered = reinterpret_cast<OrderedType *>(smem + ordered_offset);

  // grid metadata, total loops
  uint32_t num_groups = gridDim.x / ctas_per_group;
  uint32_t total_iterations = ti_ceil_div(batch_size, num_groups);

  for (uint32_t iter = 0; iter < total_iterations; iter++) {
    uint32_t cur_row = group_id + iter * num_groups;
    if (cur_row >= batch_size)
      break;

    const uint32_t cta_start = cta_numel * cta_in_group;
    const uint32_t cta_end = min(cta_start + cta_numel, vocab_size);
    const uint32_t actual_cta_numel = cta_end - cta_start;

    uint32_t k = top_k_arr == nullptr ? top_k_val : top_k_arr[cur_row];
    // pivot is compared with Probs?
    dtype_t pivot = dtype_t(0);
    float normalizer = 1.0f;

    if (k >= vocab_size) { // honestly kind of an edge case, but still needs to be covered. we can immediately normalize
      // thread stride first
      float thread_sum = 0.0f;
      using vec_load = ::VEC_LOAD<sizeof(dtype_t) * 8, dtype_t>;
      using vec_t = typename vec_load::ptr_type;
      size_t VEC_SIZE = vec_load::SIZE;
      const uint32_t aligned_size = (actual_cta_numel / VEC_SIZE) * VEC_SIZE;

#pragma unroll 2
      for (uint32_t i = tx * VEC_SIZE; i < aligned_size; i += kNumThreads * VEC_SIZE) {
        // VEC_LOAD_CVT<vec_t, dtype_t>::convert()
      }
    }
  }
}
template <typename input_t, typename index_t>
inline void radix_topkk_unified(input_t *logits, index_t *output_indices, input_t *output_values, uint32_t *top_k_arr,
                                uint32_t top_k_val, bool renorm_top_k, uint32_t num_rows, uint32_t hidden_dim,
                                cudaStream_t stream) {

  using OrderedType = typename RadixTopKTraits<input_t>::OrderedType;
  constexpr uint32_t RADIX = 256;
  constexpr uint32_t kNumThreads = 1024;
  const uint32_t vec_size = 16 / sizeof(input_t);
  HOST_ASSERT(hidden_dim % vec_size == 0, "dimension for top k should be divisible by vec loads");

  const uint32_t fixed_smem_size = ti_align(sizeof(uint32_t) * (RADIX + RADIX + 5), 16); // 128 byte aligned
  uint32_t remaining_smem = device_prop->get_smem_size() - fixed_smem_size;
  uint32_t max_chunk_elements = remaining_smem / sizeof(input_t);
  max_chunk_elements = (max_chunk_elements / vec_size) * vec_size; // round down to vec_size aligned chunk elements
  const uint32_t min_chunk_size = vec_size * kNumThreads;

  max_chunk_elements = std::max(min_chunk_size, max_chunk_elements);

  uint32_t ctas_per_group = ti_ceil_div(hidden_dim, max_chunk_elements);
  uint32_t chunk_size = ti_ceil_div(hidden_dim, ctas_per_group);

  chunk_size = ti_align(chunk_size, vec_size); // needed to avoid misalignment error

  const uint32_t smem_size = fixed_smem_size + sizeof(OrderedType) * chunk_size;

  int num_sms = device_prop->get_num_sms();
  uint32_t num_groups = std::min(static_cast<uint32_t>(num_sms) / ctas_per_group, num_rows);
  if (num_groups == 0)
    num_groups = 1;

  uint32_t num_ctas = ctas_per_group * num_groups;

  void *args[] = {&logits,   &output_indices, &output_values, &top_k_val,     &top_k_arr,
                  &num_rows, &chunk_size,     &hidden_dim,    &ctas_per_group};

  dim3 dimGrid(num_ctas, 1, 1);
  dim3 dimBlock(kNumThreads, 1, 1);
  if (get_env<int>("KERNEL_DEBUG", 0)) {
    printf("Kernel Debug: radix_topk_unified\n");
    printf("num_rows: %d\n", num_rows);
    printf("hidden_dim: %d\n", hidden_dim);
    printf("top_k_val: %d\n", top_k_val);
    printf("top_k_arr: %p\n", top_k_arr);
    printf("renorm_top_k: %d\n", renorm_top_k);
    printf("stream: %p\n", stream);
    printf("ctas_per_group: %d\n", ctas_per_group);
    printf("vec size: %d \n", vec_size);
  }
  if (ctas_per_group == 1) {
    // Single CTA case - use regular launch
    LAUNCH_VEC_SIZE(vec_size, VEC_SIZE, {
      DISPATCH_BOOL_FLAG(renorm_top_k, kSoftmaxEpilogue, {
        auto kernel = RadixTopKKernel_Unified<kNumThreads, true, input_t, index_t, VEC_SIZE, kSoftmaxEpilogue>;
        CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));
        CUDA_CHECK(cudaLaunchKernel((void *)kernel, dimGrid, dimBlock, args, smem_size, stream));
      });
    });
  } else {
    // Multi-CTA case - use cluster launch
    LAUNCH_VEC_SIZE(vec_size, VEC_SIZE, {
      DISPATCH_BOOL_FLAG(renorm_top_k, kSoftmaxEpilogue, {
        auto kernel = RadixTopKKernel_Unified<kNumThreads, false, input_t, index_t, VEC_SIZE, kSoftmaxEpilogue>;
        CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));
        CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
        cudaLaunchAttribute launch_attr[1];
        launch_attr[0].id = cudaLaunchAttributeClusterDimension;
        launch_attr[0].val.clusterDim.x = ctas_per_group;
        launch_attr[0].val.clusterDim.y = 1;
        launch_attr[0].val.clusterDim.z = 1;

        printf("ctas per group : %d", ctas_per_group);

        cudaLaunchConfig_st config{};
        config.gridDim = dimGrid;
        config.blockDim = dimBlock;
        config.dynamicSmemBytes = smem_size;
        config.stream = stream;
        config.attrs = launch_attr;
        config.numAttrs = 1;
        CUDA_CHECK(cudaLaunchKernelEx(&config, kernel, logits, output_indices, output_values, top_k_val, top_k_arr,
                                      num_rows, chunk_size, hidden_dim, ctas_per_group));
      });
    });
  }
}

} // namespace topk_impl
} // namespace kernels
} // namespace tiny_infer
