#pragma once
#include "tiny_infer/jit/utils/common.hpp"
#include <cstdint>
#include <cub/cub.cuh>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <tiny_infer/kernels/common/common.hpp>
#include <tiny_infer/utils/device.hpp>
#include <tiny_infer/utils/error.hpp>

template <typename from_t> __forceinline__ __host__ __device__ float to_float(from_t val) {
  if constexpr (std::is_same_v<from_t, __nv_bfloat16>) {
    return __bfloat162float(val);
  } else if constexpr (std::is_same_v<from_t, __half>) {
    return __half2float(val);
  } else if constexpr (std::is_same_v<from_t, float>) {
    return val;
  } else {
    static_assert(false, "Unsupported type");
  }
}

template <typename to_t> __forceinline__ __host__ __device__ to_t from_float(float val) {
  if constexpr (std::is_same_v<to_t, __nv_bfloat16>) {
    return __float2bfloat16(val);
  } else if constexpr (std::is_same_v<to_t, __half>) {
    return __float2half(val);
  } else if constexpr (std::is_same_v<to_t, float>) {
    return val;
  }
}

template <typename input_t, typename output_t> struct GDNGatingParams {
  input_t *A_log_ptr;
  input_t *b_ptr;
  input_t *a_ptr;
  output_t *beta_ptr;
  output_t *g_ptr;

  float threshold;
  float beta = 1.0;

  int block_head_size;
  int num_v_heads;
  int batch_size;
  int seqlen;

  int num_seq_per_block;

  static constexpr int vec_load_size = 8;
};

// could jit this kernel for num_v_heads, maybe later
template <class kParams> __global__ void __launch_bounds__(1024, 1) gdn_gating_kernel(kParams params) {

  int seq_block_idx = blockIdx.x;
  int v_head_block_idx = blockIdx.y;

  using input_t = typename kParams::input_t;
  using output_t = typename kParams::output_t;

  // Each thread handles one sequence from the block of 32 sequences
  int actual_seq_idx = seq_block_idx * params.num_seq_per_block + threadIdx.x;

  // Each block handles 8 consecutive v_heads (block_head_size elements per head)
  int v_head_start = v_head_block_idx * 8;

  // Bounds check
  if (actual_seq_idx >= params.seqlen || v_head_start >= params.num_v_heads) {
    return;
  }

  // Calculate offsets
  // A_log: shape [num_v_heads, block_head_size]
  auto A_off = params.A_log_ptr + v_head_start * params.block_head_size;

  // a, b, g, beta: shape [seqlen, num_v_heads, block_head_size]
  int base_offset =
      actual_seq_idx * params.num_v_heads * params.block_head_size + v_head_start * params.block_head_size;

  auto a_off = params.a_ptr + base_offset;
  auto b_off = params.b_ptr + base_offset;
  auto g_ptr = params.g_ptr + base_offset;
  auto beta_ptr = params.beta_ptr + base_offset;

  // we assume here that dt_bias = 1 for all
  using vec_load_t = typename VEC_LOAD<sizeof(input_t) * kParams::vec_load_size * 8>::ptr_type;

  vec_load_t A_log_vec_load;
  vec_load_t a_vec_load;
  vec_load_t b_vec_load;

  A_log_vec_load = __ldg(reinterpret_cast<const vec_load_t *>(A_off));
  a_vec_load = __ldg(reinterpret_cast<const vec_load_t *>(a_off));
  b_vec_load = __ldg(reinterpret_cast<const vec_load_t *>(b_off));

  input_t *A_log_arr = reinterpret_cast<input_t *>(&A_log_vec_load);
  input_t *a_arr = reinterpret_cast<input_t *>(&a_vec_load);
  input_t *b_arr = reinterpret_cast<input_t *>(&b_vec_load);

  output_t g_vals[kParams::vec_load_size];
  output_t beta_vals[kParams::vec_load_size];

#pragma unroll
  for (int i = 0; i < kParams::vec_load_size; i++) {
    input_t A_log_val = A_log_arr[i];
    input_t a_val = a_arr[i];
    input_t b_val = b_arr[i];

    float x = to_float(a_val) + 1.f;
    float softplus_x =
        (params.beta * x <= params.threshold) ? (1 / params.beta) * __logf(1 + __expf(params.beta * x)) : x;
    float g = -1.f * __expf(to_float(A_log_val)) * softplus_x;
    float beta_full = 1 / (1 + __expf(-to_float(b_val)));

    g_vals[i] = from_float<output_t>(g);
    beta_vals[i] = from_float<output_t>(beta_full);
  }

  // store
  *reinterpret_cast<vec_load_t *>(g_ptr) = *reinterpret_cast<vec_load_t *>(&g_vals[0]);
  *reinterpret_cast<vec_load_t *>(beta_ptr) = *reinterpret_cast<vec_load_t *>(&beta_vals[0]);
}

template <typename input_t, typename output_t = float>
inline void fused_gdn_gating_kernel_launch(input_t *A_log_ptr, input_t *a_ptr, input_t *b_ptr, output_t *beta_ptr,
                                           output_t *g_ptr, int num_v_heads, int batch_size, int seqlen,
                                           cudaStream_t stream, float threshold) {
  // Each block handles 32 sequences (one warp) and 8 v_heads
  int num_seq_per_block = 32;
  int total_seqlen = batch_size * seqlen;
  dim3 blockDim = dim3(32);
  dim3 gridDim = dim3((total_seqlen + 31) / 32, (num_v_heads + 7) / 8);
  GDNGatingParams params = {.A_log_ptr = A_log_ptr,
                            .a_ptr = a_ptr,
                            .b_ptr = b_ptr,
                            .beta_ptr = beta_ptr,
                            .g_ptr = g_ptr,
                            .threshold = threshold,
                            .num_v_heads = num_v_heads,
                            .block_head_size = 8,
                            .batch_size = 1,
                            .seqlen = total_seqlen,
                            .num_seq_per_block = num_seq_per_block,
                            .beta = 1.0};
  // right now num_v_heads and block_head_size are hardcoded to 8
  HOST_ASSERT(num_v_heads >= 8, "num_v_heads must be greater than or equal to vec_load_size");
  HOST_ASSERT(num_v_heads % 8 == 0, "num_v_heads must be a multiple of 8");

  gdn_gating_kernel<<<gridDim, blockDim, 0, stream>>>(params);
}

template <class kParams>
__global__ void __launch_bounds__(kParams::kThreads) chunk_local_cumsum_kernel(kParams params) {

  using input_t = typename kParams::input_t;

  int chunk_idx = blockIdx.x;
  int batch_head_idx = blockIdx.y;

  int batch_idx = batch_head_idx / params.num_v_heads;
  int head_idx = batch_head_idx % params.num_v_heads;
  bool is_varlen = params.cu_seqlens != nullptr;

  int bos, eos, T;

  if (is_varlen) {
    int batch_index = __ldg(params.chunk_indices_ptr + chunk_idx * 2);
    int chunk_index = __ldg(params.chunk_indices_ptr + chunk_idx * 2 + 1);
    bos = __ldg(params.cu_seqlens_ptr + batch_index);
    eos = __ldg(params.cu_seqlens_ptr + batch_index + 1);
    T = eos - bos;
  } else {
    bos = batch_idx * params.seq_len;
    T = params.seq_len;
  }

  int offset = bos * params.num_v_heads + head_idx;
  input_t *g_off = params.g_ptr + offset;
  input_t *output_off = params.output_ptr + offset;

  input_t data[256];
  data[threadIdx.x] = __ldg(g_off + threadIdx.x);
}

// referenced from FLA's chunk local cumsum implementation
template <typename input_t>
inline void chunk_local_cumsum(input_t *g, input_t *output_ptr, int batch_size, int seq_len, int num_heads,
                               int chunk_size = 64, int *cu_seqlens = nullptr, bool head_first = true,
                               cudaStream_t stream = nullptr) {

  // if varlen, then seq_len is the total seq_len

  std::vector<int> chunk_indices;
  if (cu_seqlens != nullptr) {
    chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size);
  }

  dim3 gridDim;

  if (cu_seqlens != nullptr) {
    gridDim = dim3(chunk_indices.size() / 2, num_heads);
  } else {
    gridDim = dim3((seq_len + chunk_size - 1) / chunk_size, num_heads * batch_size);
  }
  HOST_ASSERT(
      chunk_size < 256,
      "chunk_size must be less than 256"); // we just define thus chunk size here to be 256, for now so that i can use a
  dim3 blockDim(chunk_size);

  using BlockScan = cub::BlockScan<input_t, chunk_size>;
  // grid is set up so that gridDim.x is number of chunks, gridDim.y is total number of heads
}

// TODO: write input guards, hardset chunkSize = 64, use