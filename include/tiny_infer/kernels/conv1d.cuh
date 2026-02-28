/******************************************************************************
 * Copyright (c) 2024, Tri Dao.
 * Adapted for tiny_infer by the qwen2.c project.
 ******************************************************************************/

#pragma once

#include <tiny_infer/kernels/common/common.hpp>

namespace tiny_infer {
namespace kernels {
namespace conv1d_impl {

// ============================================================================
// Helper utilities
// ============================================================================

template <typename T> struct BytesToType {};

template <> struct BytesToType<__nv_bfloat16> {
  static constexpr int kNBytes = 2;
};
template <> struct BytesToType<__half> {
  static constexpr int kNBytes = 2;
};
template <> struct BytesToType<float> {
  static constexpr int kNBytes = 4;
};

template <int kNBytes_> struct BytesToTypeImpl {};

template <> struct BytesToTypeImpl<8> {
  using Type = uint2;
};
template <> struct BytesToTypeImpl<16> {
  using Type = uint4;
};
template <> struct BytesToTypeImpl<32> {
  using Type = ulonglong4;
};

template <int kNBytes> using BytesToTypeT = typename BytesToTypeImpl<kNBytes>::Type;

template <typename T1, typename T2> __host__ __device__ constexpr auto custom_max(T1 a, T2 b) { return a > b ? a : b; }

template <typename T> __host__ __device__ constexpr T custom_max(std::initializer_list<T> ilist) {
  T max_val = *ilist.begin();
  for (auto it = ilist.begin(); it != ilist.end(); ++it) {
    if (*it > max_val)
      max_val = *it;
  }
  return max_val;
}

// ============================================================================
// Parameter structures
// ============================================================================

struct Conv1dParamsBase {
  void *x_ptr;
  void *weight_ptr;
  void *bias_ptr;
  void *out_ptr;
  void *conv_state_ptr;
  void *initial_states_ptr;
  void *final_states_ptr;
  int *seq_idx_ptr;
  int *conv_state_indices_ptr;
  int *cache_seqlens;
  int *cu_seqlens;
  int *num_accepted_tokens_ptr;

  uint32_t batch;
  uint32_t dim;
  uint32_t seqlen;
  uint32_t width;
  uint32_t conv_state_len;

  uint32_t x_batch_stride;
  uint32_t x_c_stride;
  uint32_t x_l_stride;

  uint32_t weight_c_stride;
  uint32_t weight_width_stride;

  uint32_t out_batch_stride;
  uint32_t out_c_stride;
  uint32_t out_l_stride;

  uint32_t conv_state_batch_stride;
  uint32_t conv_state_c_stride;
  uint32_t conv_state_l_stride;

  uint32_t initial_states_batch_stride;
  uint32_t initial_states_l_stride;

  uint32_t final_states_batch_stride;
  uint32_t final_states_l_stride;

  bool silu_activation;
};

// Parameters for varlen (packed sequences) kernel
struct Conv1dVarlenParams {
  void *x_ptr;              // (total_tokens, dim) - packed input
  void *weight_ptr;         // (dim, width)
  void *bias_ptr;           // (dim,) or nullptr
  void *out_ptr;            // (total_tokens, dim) - packed output
  void *initial_states_ptr; // (num_seqs, width-1, dim) or nullptr
  void *final_states_ptr;   // (num_seqs, width-1, dim) or nullptr

  int *cu_seqlens;    // (num_seqs + 1,) cumulative sequence lengths
  int *chunk_indices; // (total_L_chunks,) maps chunk_id -> sequence_id (precomputed)
  int *chunk_offsets; // (total_L_chunks,) maps chunk_id -> offset within sequence (precomputed)

  uint32_t total_tokens; // sum of all sequence lengths
  uint32_t num_seqs;     // number of sequences
  uint32_t dim;          // hidden dimension
  uint32_t width;        // conv kernel width

  uint32_t weight_c_stride;
  uint32_t weight_width_stride;

  // Initial/final states strides: (num_seqs, width-1, dim)
  uint32_t states_seq_stride; // = (width-1) * dim
  uint32_t states_l_stride;   // = dim

  bool silu_activation;
};

// ============================================================================
// Channel-Last Forward Kernel Traits
// ============================================================================

template <int kNThreads_, int kWidth_, int kChunkSizeL_, bool kIsVecLoad_, typename input_t_, typename weight_t_>
struct Causal_conv1d_channellast_fwd_kernel_traits {
  using input_t = input_t_;
  using weight_t = weight_t_;
  static constexpr int kNThreads = kNThreads_;
  static_assert(kNThreads % 32 == 0);
  static constexpr int kNWarps = kNThreads / 32;
  static constexpr int kWidth = kWidth_;
  static constexpr int kChunkSizeL = kChunkSizeL_;
  static constexpr int kNBytes = sizeof(input_t);
  static_assert(kNBytes == 2 || kNBytes == 4);
  static constexpr int kNElts = kNBytes == 4 ? 4 : 8;
  static constexpr int kNEltsPerRow = 128 / kNBytes;
  static constexpr int kNThreadsPerRow = kNEltsPerRow / kNElts; // Always 8 for now
  static_assert(kNThreadsPerRow * kNBytes * kNElts == 128);
  static constexpr int kNColsPerWarp = 32 / kNThreadsPerRow; // Always 4 for now
  static_assert(kNColsPerWarp * kNThreadsPerRow == 32);
  static constexpr int kNColsPerLoad = kNColsPerWarp * kNWarps;
  static constexpr int kNLoads = kChunkSizeL / kNColsPerLoad;
  static_assert(kNLoads * kNColsPerLoad == kChunkSizeL);
  static constexpr bool kIsVecLoad = kIsVecLoad_;
  using vec_t = BytesToTypeT<kNBytes * kNElts>;
};

// ============================================================================
// Channel-Last Forward Kernel
// ============================================================================

template <typename Ktraits, bool kHasSeqIdx>
__global__ __launch_bounds__(Ktraits::kNThreads) void causal_conv1d_channellast_fwd_kernel(Conv1dParamsBase params) {
  constexpr int kWidth = Ktraits::kWidth;
  constexpr int kNThreads = Ktraits::kNThreads;
  constexpr int kNElts = Ktraits::kNElts;
  constexpr int kNWarp = Ktraits::kNWarps;
  constexpr int kNThreadsPerC = Ktraits::kNThreadsPerRow;
  constexpr int kLPerLoad = Ktraits::kNColsPerLoad;
  constexpr int kChunkSizeL = Ktraits::kChunkSizeL;
  constexpr int kChunkSizeC = Ktraits::kNEltsPerRow;
  using input_t = typename Ktraits::input_t;
  using vec_t = typename Ktraits::vec_t;
  using weight_t = typename Ktraits::weight_t;

  // Shared memory.
  __shared__ input_t x_smem[kWidth - 1 + kChunkSizeL][kChunkSizeC + kNElts];

  const int batch_id = blockIdx.x;
  const int chunk_l_id = blockIdx.y;
  const int chunk_c_id = blockIdx.z;
  const int tid = threadIdx.x;
  const int l_idx = tid / kNThreadsPerC;
  const int c_idx = tid % kNThreadsPerC;
  input_t *x = reinterpret_cast<input_t *>(params.x_ptr) + batch_id * params.x_batch_stride +
               (chunk_l_id * kChunkSizeL + l_idx) * params.x_l_stride + chunk_c_id * kChunkSizeC + c_idx * kNElts;
  weight_t *weight =
      reinterpret_cast<weight_t *>(params.weight_ptr) + chunk_c_id * kChunkSizeC * params.weight_c_stride;
  input_t *out = reinterpret_cast<input_t *>(params.out_ptr) + batch_id * params.out_batch_stride +
                 (chunk_l_id * kChunkSizeL + l_idx) * params.out_l_stride + chunk_c_id * kChunkSizeC + c_idx * kNElts;
  int *seq_idx =
      !kHasSeqIdx ? nullptr
                  : reinterpret_cast<int *>(params.seq_idx_ptr) + batch_id * params.seqlen + chunk_l_id * kChunkSizeL;
  input_t *initial_states =
      params.initial_states_ptr == nullptr || chunk_l_id > 0
          ? nullptr
          : reinterpret_cast<input_t *>(params.initial_states_ptr) + batch_id * params.initial_states_batch_stride +
                l_idx * params.initial_states_l_stride + chunk_c_id * kChunkSizeC + c_idx * kNElts;
  input_t *final_states = params.final_states_ptr == nullptr || chunk_l_id < gridDim.y - 1
                              ? nullptr
                              : reinterpret_cast<input_t *>(params.final_states_ptr) +
                                    batch_id * params.final_states_batch_stride + l_idx * params.final_states_l_stride +
                                    chunk_c_id * kChunkSizeC + c_idx * kNElts;

#pragma unroll
  for (int l = 0; l < Ktraits::kNLoads; ++l) {
    input_t x_vals_load[kNElts] = {0};
    if (chunk_l_id * kChunkSizeL + l * kLPerLoad + l_idx < params.seqlen &&
        chunk_c_id * kChunkSizeC + c_idx * kNElts < params.dim) {
      reinterpret_cast<vec_t *>(x_vals_load)[0] = *reinterpret_cast<vec_t *>(x + l * kLPerLoad * params.x_l_stride);
    }
    reinterpret_cast<vec_t *>(x_smem[kWidth - 1 + l * kLPerLoad + l_idx])[c_idx] =
        reinterpret_cast<vec_t *>(x_vals_load)[0];
  }
  // Load the elements from the previous chunk that are needed for convolution.
  if (l_idx < kWidth - 1) {
    input_t x_vals_load[kNElts] = {0};
    if (chunk_l_id * kChunkSizeL + l_idx - (kWidth - 1) >= 0 &&
        chunk_l_id * kChunkSizeL + l_idx - (kWidth - 1) < params.seqlen &&
        chunk_c_id * kChunkSizeC + c_idx * kNElts < params.dim) {
      reinterpret_cast<vec_t *>(x_vals_load)[0] = *reinterpret_cast<vec_t *>(x - (kWidth - 1) * params.x_l_stride);
    } else if (initial_states != nullptr && chunk_l_id * kChunkSizeL + l_idx - (kWidth - 1) < 0 &&
               chunk_c_id * kChunkSizeC + c_idx * kNElts < params.dim) {
      reinterpret_cast<vec_t *>(x_vals_load)[0] = *reinterpret_cast<vec_t *>(initial_states);
    }
    reinterpret_cast<vec_t *>(x_smem[l_idx])[c_idx] = reinterpret_cast<vec_t *>(x_vals_load)[0];
  }

  __syncthreads();

  if (final_states != nullptr && l_idx < kWidth - 1 && chunk_c_id * kChunkSizeC + c_idx * kNElts < params.dim) {
    *reinterpret_cast<vec_t *>(final_states) =
        reinterpret_cast<vec_t *>(x_smem[params.seqlen + l_idx - chunk_l_id * kChunkSizeL])[c_idx];
  }

  constexpr int kLPerThread = constexpr_min(kChunkSizeL * kChunkSizeC / kNThreads, kChunkSizeL);
  static_assert(kLPerThread * kNThreads == kChunkSizeL * kChunkSizeC);
  constexpr int kNThreadsPerRow = kChunkSizeL / kLPerThread;
  static_assert(kNThreadsPerRow * kLPerThread == kChunkSizeL);
  static_assert((kChunkSizeL & (kChunkSizeL - 1)) == 0);
  static_assert((kLPerThread & (kLPerThread - 1)) == 0);
  static_assert((kNThreadsPerRow & (kNThreadsPerRow - 1)) == 0);
  static_assert(kNThreadsPerRow <= 32);

  const int row_idx = tid / kNThreadsPerRow;
  const int col_idx = tid % kNThreadsPerRow;

  float bias_val = params.bias_ptr == nullptr || chunk_c_id * kChunkSizeC + row_idx >= params.dim
                       ? 0.f
                       : float(reinterpret_cast<weight_t *>(params.bias_ptr)[chunk_c_id * kChunkSizeC + row_idx]);
  float weight_vals[kWidth] = {0};
  if (chunk_c_id * kChunkSizeC + row_idx < params.dim) {
#pragma unroll
    for (int w = 0; w < kWidth; ++w) {
      weight_vals[w] = weight[row_idx * params.weight_c_stride + w * params.weight_width_stride];
    }
  }
  float x_vals[kWidth - 1 + kLPerThread];
#pragma unroll
  for (int i = 0; i < kWidth - 1 + kLPerThread; ++i) {
    x_vals[i] = float(x_smem[col_idx * kLPerThread + i][row_idx]);
  }
  int seq_idx_thread[kWidth - 1 + kLPerThread];
  if constexpr (kHasSeqIdx) {
#pragma unroll
    for (int i = 0; i < kWidth - 1 + kLPerThread; ++i) {
      seq_idx_thread[i] = chunk_l_id * kChunkSizeL + col_idx * kLPerThread + i - (kWidth - 1) >= 0
                              ? seq_idx[col_idx * kLPerThread + i - (kWidth - 1)]
                              : -1;
    }
  }

  float out_vals[kLPerThread];
#pragma unroll
  for (int i = 0; i < kLPerThread; ++i) {
    out_vals[i] = bias_val;
    const int seq_idx_cur = !kHasSeqIdx ? 0 : seq_idx_thread[i + kWidth - 1];
    // For padding tokens (seq_idx < 0), we skip the computation and set the output to 0.
    if (seq_idx_cur < 0) {
      out_vals[i] = 0.f;
      continue;
    }
#pragma unroll
    for (int w = 0; w < kWidth; ++w) {
      if constexpr (!kHasSeqIdx) {
        out_vals[i] += weight_vals[w] * x_vals[i + w];
      } else {
        out_vals[i] += seq_idx_thread[i + w] == seq_idx_cur ? weight_vals[w] * x_vals[i + w] : 0.f;
      }
    }
    if (params.silu_activation) {
      out_vals[i] = out_vals[i] / (1 + expf(-out_vals[i]));
    }
  }

  __syncthreads();
#pragma unroll
  for (int i = 0; i < kLPerThread; ++i) {
    x_smem[col_idx * kLPerThread + i][row_idx] = out_vals[i];
  }
  __syncthreads();

#pragma unroll
  for (int l = 0; l < Ktraits::kNLoads; ++l) {
    input_t out_vals_store[kNElts];
    reinterpret_cast<vec_t *>(out_vals_store)[0] = reinterpret_cast<vec_t *>(x_smem[l * kLPerLoad + l_idx])[c_idx];
    if (chunk_l_id * kChunkSizeL + l * kLPerLoad + l_idx < params.seqlen &&
        chunk_c_id * kChunkSizeC + c_idx * kNElts < params.dim) {
      *reinterpret_cast<vec_t *>(out + l * kLPerLoad * params.out_l_stride) =
          reinterpret_cast<vec_t *>(out_vals_store)[0];
    }
  }
}

// ============================================================================
// Varlen Channel-Last Forward Kernel
// Uses cu_seqlens for packed sequences without padding
// ============================================================================

template <typename Ktraits>
__global__ __launch_bounds__(Ktraits::kNThreads) void causal_conv1d_varlen_fwd_kernel(Conv1dVarlenParams params) {
  constexpr int kWidth = Ktraits::kWidth;
  constexpr int kNThreads = Ktraits::kNThreads;
  constexpr int kNElts = Ktraits::kNElts;
  constexpr int kNThreadsPerC = Ktraits::kNThreadsPerRow;
  constexpr int kLPerLoad = Ktraits::kNColsPerLoad;
  constexpr int kChunkSizeL = Ktraits::kChunkSizeL;
  constexpr int kChunkSizeC = Ktraits::kNEltsPerRow;
  using input_t = typename Ktraits::input_t;
  using vec_t = typename Ktraits::vec_t;
  using weight_t = typename Ktraits::weight_t;

  // Shared memory for input chunk + boundary padding
  __shared__ input_t x_smem[kWidth - 1 + kChunkSizeL][kChunkSizeC + kNElts];

  const int chunk_id = blockIdx.x;   // which L-chunk globally
  const int chunk_c_id = blockIdx.y; // which C-chunk
  const int tid = threadIdx.x;
  const int l_idx = tid / kNThreadsPerC;
  const int c_idx = tid % kNThreadsPerC;

  // Look up which sequence this chunk belongs to and the offset within that sequence
  const int seq_id = __ldg(&params.chunk_indices[chunk_id]);
  const int chunk_offset_in_seq = __ldg(&params.chunk_offsets[chunk_id]); // starting token position in sequence

  // Get sequence boundaries
  const int seq_start = params.cu_seqlens[seq_id];
  const int seq_end = params.cu_seqlens[seq_id + 1];
  const int seq_len = seq_end - seq_start;

  // Global token offset for this chunk
  const int global_token_offset = seq_start + chunk_offset_in_seq;

  // Pointers to input/output (channel-last: position * dim + channel)
  input_t *x = reinterpret_cast<input_t *>(params.x_ptr) + (global_token_offset + l_idx) * params.dim +
               chunk_c_id * kChunkSizeC + c_idx * kNElts;
  weight_t *weight =
      reinterpret_cast<weight_t *>(params.weight_ptr) + chunk_c_id * kChunkSizeC * params.weight_c_stride;
  input_t *out = reinterpret_cast<input_t *>(params.out_ptr) + (global_token_offset + l_idx) * params.dim +
                 chunk_c_id * kChunkSizeC + c_idx * kNElts;

  // Initial states for this sequence: (num_seqs, width-1, dim)
  input_t *initial_states = (params.initial_states_ptr == nullptr || chunk_offset_in_seq > 0)
                                ? nullptr
                                : reinterpret_cast<input_t *>(params.initial_states_ptr) +
                                      seq_id * params.states_seq_stride + l_idx * params.states_l_stride +
                                      chunk_c_id * kChunkSizeC + c_idx * kNElts;

  // Check if this is the last chunk for this sequence
  const int tokens_remaining = seq_len - chunk_offset_in_seq;
  const bool is_last_chunk = (tokens_remaining <= kChunkSizeL);

  // Final states for this sequence
  input_t *final_states = (params.final_states_ptr == nullptr || !is_last_chunk)
                              ? nullptr
                              : reinterpret_cast<input_t *>(params.final_states_ptr) +
                                    seq_id * params.states_seq_stride + l_idx * params.states_l_stride +
                                    chunk_c_id * kChunkSizeC + c_idx * kNElts;

// Load main chunk data into shared memory
#pragma unroll
  for (int l = 0; l < Ktraits::kNLoads; ++l) {
    input_t x_vals_load[kNElts] = {0};
    const int token_in_seq = chunk_offset_in_seq + l * kLPerLoad + l_idx;
    if (token_in_seq < seq_len && chunk_c_id * kChunkSizeC + c_idx * kNElts < params.dim) {
      reinterpret_cast<vec_t *>(x_vals_load)[0] = *reinterpret_cast<vec_t *>(x + l * kLPerLoad * params.dim);
    }
    reinterpret_cast<vec_t *>(x_smem[kWidth - 1 + l * kLPerLoad + l_idx])[c_idx] =
        reinterpret_cast<vec_t *>(x_vals_load)[0];
  }

  // Load boundary elements (kWidth-1 tokens before this chunk)
  // These come from either previous tokens in the sequence or initial_states
  if (l_idx < kWidth - 1) {
    input_t x_vals_load[kNElts] = {0};
    const int rel_pos = chunk_offset_in_seq + l_idx - (kWidth - 1); // position relative to sequence start

    if (rel_pos >= 0 && rel_pos < seq_len && chunk_c_id * kChunkSizeC + c_idx * kNElts < params.dim) {
      // Load from previous tokens in the sequence
      reinterpret_cast<vec_t *>(x_vals_load)[0] = *reinterpret_cast<vec_t *>(x - (kWidth - 1) * params.dim);
    } else if (initial_states != nullptr && rel_pos < 0 && chunk_c_id * kChunkSizeC + c_idx * kNElts < params.dim) {
      // Load from initial states - map rel_pos to state index
      // rel_pos is in range [-(kWidth-1), -1], maps to state index [0, kWidth-2]
      const int state_idx = rel_pos + (kWidth - 1); // converts to [0, kWidth-2]
      input_t *state_ptr = reinterpret_cast<input_t *>(params.initial_states_ptr) + seq_id * params.states_seq_stride +
                           state_idx * params.states_l_stride + chunk_c_id * kChunkSizeC + c_idx * kNElts;
      reinterpret_cast<vec_t *>(x_vals_load)[0] = *reinterpret_cast<vec_t *>(state_ptr);
    }
    // If rel_pos < 0 and no initial_states, x_vals_load stays zero (implicit zero padding)
    reinterpret_cast<vec_t *>(x_smem[l_idx])[c_idx] = reinterpret_cast<vec_t *>(x_vals_load)[0];
  }

  __syncthreads();

  // Write final states if this is the last chunk
  if (final_states != nullptr && l_idx < kWidth - 1 && chunk_c_id * kChunkSizeC + c_idx * kNElts < params.dim) {
    // The last (kWidth-1) valid tokens of the sequence become final_states
    // Calculate which token in smem corresponds to final_state[l_idx]
    const int last_valid_token_in_chunk = tokens_remaining < kChunkSizeL ? tokens_remaining : kChunkSizeL;
    const int final_state_smem_idx = last_valid_token_in_chunk + l_idx;
    if (final_state_smem_idx >= 0 && final_state_smem_idx < kWidth - 1 + kChunkSizeL) {
      *reinterpret_cast<vec_t *>(final_states) = reinterpret_cast<vec_t *>(x_smem[final_state_smem_idx])[c_idx];
    }
  }

  // Compute phase - reorganize threads for optimal compute
  constexpr int kLPerThread = constexpr_min(kChunkSizeL * kChunkSizeC / kNThreads, kChunkSizeL);
  static_assert(kLPerThread * kNThreads == kChunkSizeL * kChunkSizeC);
  constexpr int kNThreadsPerRow = kChunkSizeL / kLPerThread;
  static_assert(kNThreadsPerRow * kLPerThread == kChunkSizeL);
  static_assert((kChunkSizeL & (kChunkSizeL - 1)) == 0);
  static_assert((kLPerThread & (kLPerThread - 1)) == 0);
  static_assert((kNThreadsPerRow & (kNThreadsPerRow - 1)) == 0);
  static_assert(kNThreadsPerRow <= 32);

  const int row_idx = tid / kNThreadsPerRow; // channel index
  const int col_idx = tid % kNThreadsPerRow; // sequence position index

  // Load bias and weights
  float bias_val = (params.bias_ptr == nullptr || chunk_c_id * kChunkSizeC + row_idx >= params.dim)
                       ? 0.f
                       : float(reinterpret_cast<weight_t *>(params.bias_ptr)[chunk_c_id * kChunkSizeC + row_idx]);

  float weight_vals[kWidth] = {0};
  if (chunk_c_id * kChunkSizeC + row_idx < params.dim) {
#pragma unroll
    for (int w = 0; w < kWidth; ++w) {
      weight_vals[w] = weight[row_idx * params.weight_c_stride + w * params.weight_width_stride];
    }
  }

  // Load x values from shared memory
  float x_vals[kWidth - 1 + kLPerThread];
#pragma unroll
  for (int i = 0; i < kWidth - 1 + kLPerThread; ++i) {
    x_vals[i] = float(x_smem[col_idx * kLPerThread + i][row_idx]);
  }

  // Compute convolution output
  float out_vals[kLPerThread];
#pragma unroll
  for (int i = 0; i < kLPerThread; ++i) {
    // Check if this position is within the sequence (no overlap to next sequence)
    const int pos_in_seq = chunk_offset_in_seq + col_idx * kLPerThread + i;
    if (pos_in_seq >= seq_len) {
      out_vals[i] = 0.f; // Beyond sequence boundary
      continue;
    }

    out_vals[i] = bias_val;
#pragma unroll
    for (int w = 0; w < kWidth; ++w) {
      // Check if this weight position would cross sequence boundary backward
      const int src_pos = pos_in_seq - (kWidth - 1 - w);
      if (src_pos >= 0 || params.initial_states_ptr != nullptr) {
        // Either within sequence or have initial states to cover negative positions
        out_vals[i] += weight_vals[w] * x_vals[i + w];
      }
      // If src_pos < 0 and no initial_states, treat as zero (already initialized in x_vals)
    }

    if (params.silu_activation) {
      out_vals[i] = out_vals[i] / (1.f + expf(-out_vals[i]));
    }
  }

  __syncthreads();

// Write output to shared memory
#pragma unroll
  for (int i = 0; i < kLPerThread; ++i) {
    x_smem[col_idx * kLPerThread + i][row_idx] = out_vals[i];
  }
  __syncthreads();

// Store output back to global memory
#pragma unroll
  for (int l = 0; l < Ktraits::kNLoads; ++l) {
    input_t out_vals_store[kNElts];
    reinterpret_cast<vec_t *>(out_vals_store)[0] = reinterpret_cast<vec_t *>(x_smem[l * kLPerLoad + l_idx])[c_idx];
    const int token_in_seq = chunk_offset_in_seq + l * kLPerLoad + l_idx;
    if (token_in_seq < seq_len && chunk_c_id * kChunkSizeC + c_idx * kNElts < params.dim) {
      *reinterpret_cast<vec_t *>(out + l * kLPerLoad * params.dim) = reinterpret_cast<vec_t *>(out_vals_store)[0];
    }
  }
}

// ============================================================================
// Varlen Launch Functions
// ============================================================================

// template <int kNThreads, int kWidth, typename input_t, typename weight_t>
// void causal_conv1d_varlen_fwd_launch(Conv1dVarlenParams &params, int total_L_chunks, cudaStream_t stream) {
//   using Ktraits = Causal_conv1d_channellast_fwd_kernel_traits<kNThreads, kWidth, 64, true, input_t, weight_t>;
//   constexpr int kChunkSizeC = Ktraits::kNEltsPerRow;
//   const int n_chunks_C = (params.dim + kChunkSizeC - 1) / kChunkSizeC;
//   dim3 grid(total_L_chunks, n_chunks_C);
//   dim3 block(Ktraits::kNThreads);

//   auto kernel = &causal_conv1d_varlen_fwd_kernel<Ktraits>;
//   kernel<<<grid, block, 0, stream>>>(params);
//   CUDA_CHECK(cudaGetLastError());
// }

// template <typename input_t, typename weight_t>
// void causal_conv1d_varlen_fwd_cuda(Conv1dVarlenParams &params, int total_L_chunks, cudaStream_t stream) {
//   if (params.width == 2) {
//     causal_conv1d_varlen_fwd_launch<128, 2, input_t, weight_t>(params, total_L_chunks, stream);
//   } else if (params.width == 3) {
//     causal_conv1d_varlen_fwd_launch<128, 3, input_t, weight_t>(params, total_L_chunks, stream);
//   } else if (params.width == 4) {
//     causal_conv1d_varlen_fwd_launch<128, 4, input_t, weight_t>(params, total_L_chunks, stream);
//   } else {
//     HOST_ERROR("conv1d.cuh: Unsupported conv1d width (must be 2, 3, or 4)");
//   }
// }

// ============================================================================
// Update Kernel Traits
// ============================================================================

template <int kNThreads_, int kWidth_, typename input_t_, typename weight_t_>
struct Causal_conv1d_update_kernel_traits {
  using input_t = input_t_;
  using weight_t = weight_t_;
  static constexpr int kNThreads = kNThreads_;
  static constexpr int kWidth = kWidth_;
  static constexpr int kNBytes = sizeof(input_t);
  static_assert(kNBytes == 2 || kNBytes == 4);
};

// ============================================================================
// Update Kernel
// ============================================================================

template <typename Ktraits, bool kIsCircularBuffer, bool kIsSpecDecoding>
__global__ __launch_bounds__(Ktraits::kNThreads) void causal_conv1d_update_kernel(Conv1dParamsBase params) {
  constexpr int kWidth = Ktraits::kWidth;
  constexpr int kNThreads = Ktraits::kNThreads;
  using input_t = typename Ktraits::input_t;
  using weight_t = typename Ktraits::weight_t;

  const int tidx = threadIdx.x;
  const int batch_id = blockIdx.x;
  const int channel_id = blockIdx.y * kNThreads + tidx;
  if (channel_id >= params.dim)
    return;

  input_t *x =
      reinterpret_cast<input_t *>(params.x_ptr) + batch_id * params.x_batch_stride + channel_id * params.x_c_stride;
  input_t *out = reinterpret_cast<input_t *>(params.out_ptr) + batch_id * params.out_batch_stride +
                 channel_id * params.out_c_stride;

  // If params.conv_state_batch_indices is set, then the conv state is gathered from the conv state tensor
  // along the batch axis. Otherwise, the conv state coordinate is the same as the batch id.
  const int conv_state_batch_coord =
      params.conv_state_indices_ptr == nullptr ? batch_id : params.conv_state_indices_ptr[batch_id];

  // Skip padding tokens.
  if (conv_state_batch_coord < 0) {
#pragma unroll 2
    for (int i = 0; i < params.seqlen; ++i) {
      out[i * params.out_l_stride] = input_t(0.f);
    }
    return;
  }
  input_t *conv_state = reinterpret_cast<input_t *>(params.conv_state_ptr) +
                        conv_state_batch_coord * params.conv_state_batch_stride +
                        channel_id * params.conv_state_c_stride;
  weight_t *weight = reinterpret_cast<weight_t *>(params.weight_ptr) + channel_id * params.weight_c_stride;
  float bias_val = params.bias_ptr == nullptr ? 0.f : float(reinterpret_cast<weight_t *>(params.bias_ptr)[channel_id]);

  int state_len = params.conv_state_len;
  int advance_len = params.seqlen;
  int cache_seqlen = kIsCircularBuffer ? params.cache_seqlens[batch_id] % state_len : 0;
  int update_idx = cache_seqlen - (kWidth - 1);
  update_idx = update_idx < 0 ? update_idx + state_len : update_idx;

  float weight_vals[kWidth] = {0};
#pragma unroll
  for (int i = 0; i < kWidth; ++i) {
    weight_vals[i] = float(weight[i * params.weight_width_stride]);
  }
  int64_t conv_state_token_offset = 0;
  if constexpr (kIsSpecDecoding) {
    conv_state_token_offset = (int64_t)__ldg(params.num_accepted_tokens_ptr + batch_id);
    // we shift by the number of expected tokens, because we are computing the token after the forward pass
  }

  float x_vals[kWidth] = {0};
  if constexpr (!kIsCircularBuffer) {
#pragma unroll 2
    for (int i = 0; i < state_len - advance_len - conv_state_token_offset - (kWidth - 1); ++i) {
      conv_state[i * params.conv_state_l_stride] =
          conv_state[(i + advance_len + conv_state_token_offset) * params.conv_state_l_stride];
    }
#pragma unroll
    for (int i = 0; i < kWidth - 1; ++i) {
      input_t state_val = conv_state[(state_len - (kWidth - 1) + i) * params.conv_state_l_stride];
      if (i < advance_len + (kWidth - 1) && state_len - advance_len - conv_state_token_offset - (kWidth - 1) + i >= 0) {
        conv_state[(state_len - advance_len - conv_state_token_offset - (kWidth - 1) + i) *
                   params.conv_state_l_stride] = state_val;
      }
      x_vals[i] = float(state_val);
    }
  } else {
#pragma unroll
    for (int i = 0; i < kWidth - 1;
         ++i, update_idx = update_idx + 1 >= state_len ? update_idx + 1 - state_len : update_idx + 1) {
      input_t state_val = conv_state[update_idx * params.conv_state_l_stride];
      x_vals[i] = float(state_val);
    }
  }
#pragma unroll 2
  for (int i = 0; i < params.seqlen + conv_state_token_offset; ++i) {
    input_t x_val = x[i * params.x_l_stride];
    if constexpr (!kIsCircularBuffer) {
      if (i < advance_len + conv_state_token_offset && state_len - advance_len - conv_state_token_offset + i >= 0) {
        conv_state[(state_len - advance_len - conv_state_token_offset + i) * params.conv_state_l_stride] = x_val;
      }
    } else {
      conv_state[update_idx * params.conv_state_l_stride] = x_val;
      ++update_idx;
      update_idx = update_idx >= state_len ? update_idx - state_len : update_idx;
    }
    x_vals[kWidth - 1] = float(x_val);
    float out_val = bias_val;
#pragma unroll
    for (int j = 0; j < kWidth; ++j) {
      out_val += weight_vals[j] * x_vals[j];
    }
    if (params.silu_activation) {
      out_val = out_val / (1 + expf(-out_val));
    }

    if constexpr (kIsSpecDecoding) {
      if (i >= conv_state_token_offset) {
        out[(i - conv_state_token_offset) * params.out_l_stride] = input_t(out_val);
      }
    } else {
      out[i * params.out_l_stride] = input_t(out_val);
    }
// Shift the input buffer by 1
#pragma unroll
    for (int k = 0; k < kWidth - 1; ++k) {
      x_vals[k] = x_vals[k + 1];
    }
  }
}

// ============================================================================
// Launch Functions
// ============================================================================

// template <int kNThreads, int kWidth, typename input_t, typename weight_t>
// void causal_conv1d_channellast_fwd_launch(Conv1dParamsBase &params, cudaStream_t stream) {
//   const bool kHasSeqIdx = params.seq_idx_ptr != nullptr;
//   using Ktraits = Causal_conv1d_channellast_fwd_kernel_traits<kNThreads, kWidth, 64, true, input_t, weight_t>;
//   constexpr int kChunkSizeL = Ktraits::kChunkSizeL;
//   constexpr int kChunkSizeC = Ktraits::kNEltsPerRow;
//   const int n_chunks_L = (params.seqlen + kChunkSizeL - 1) / kChunkSizeL;
//   const int n_chunks_C = (params.dim + kChunkSizeC - 1) / kChunkSizeC;
//   dim3 grid(params.batch, n_chunks_L, n_chunks_C);
//   dim3 block(Ktraits::kNThreads);

//   if (kHasSeqIdx) {
//     auto kernel = &causal_conv1d_channellast_fwd_kernel<Ktraits, true>;
//     kernel<<<grid, block, 0, stream>>>(params);
//   } else {
//     auto kernel = &causal_conv1d_channellast_fwd_kernel<Ktraits, false>;
//     kernel<<<grid, block, 0, stream>>>(params);
//   }
//   CUDA_CHECK(cudaGetLastError());
// }

// template <typename input_t, typename weight_t>
// void causal_conv1d_channellast_fwd_cuda(Conv1dParamsBase &params, cudaStream_t stream) {
//   if (params.width == 2) {
//     causal_conv1d_channellast_fwd_launch<128, 2, input_t, weight_t>(params, stream);
//   } else if (params.width == 3) {
//     causal_conv1d_channellast_fwd_launch<128, 3, input_t, weight_t>(params, stream);
//   } else if (params.width == 4) {
//     causal_conv1d_channellast_fwd_launch<128, 4, input_t, weight_t>(params, stream);
//   } else {
//     HOST_ERROR("conv1d.cuh: Unsupported conv1d width (must be 2, 3, or 4)");
//   }
// }

// template <int kNThreads, int kWidth, typename input_t, typename weight_t>
// void causal_conv1d_update_launch(Conv1dParamsBase &params, cudaStream_t stream) {
//   using Ktraits = Causal_conv1d_update_kernel_traits<kNThreads, kWidth, input_t, weight_t>;
//   dim3 grid(params.batch, (params.dim + kNThreads - 1) / kNThreads);
//   if (params.cache_seqlens == nullptr) {
//     auto kernel = &causal_conv1d_update_kernel<Ktraits, false>;
//     kernel<<<grid, Ktraits::kNThreads, 0, stream>>>(params);
//   } else {
//     auto kernel = &causal_conv1d_update_kernel<Ktraits, true>;
//     kernel<<<grid, Ktraits::kNThreads, 0, stream>>>(params);
//   }
//   CUDA_CHECK(cudaGetLastError());
// }

// template <typename input_t, typename weight_t>
// void causal_conv1d_update_cuda(Conv1dParamsBase &params, cudaStream_t stream) {
//   if (params.width == 2) {
//     causal_conv1d_update_launch<64, 2, input_t, weight_t>(params, stream);
//   } else if (params.width == 3) {
//     causal_conv1d_update_launch<64, 3, input_t, weight_t>(params, stream);
//   } else if (params.width == 4) {
//     causal_conv1d_update_launch<64, 4, input_t, weight_t>(params, stream);
//   } else {
//     HOST_ERROR("conv1d.cuh: Unsupported conv1d width (must be 2, 3, or 4)");
//   }
// }

// ============================================================================
// API Functions
// ============================================================================

// inline void conv1d_channellast_fwd(at::Tensor &input, at::Tensor &weight, std::optional<at::Tensor>
// &bias,
//                                    at::Tensor &output, std::optional<at::Tensor> &initial_states,
//                                    std::optional<at::Tensor> &final_states, std::optional<at::Tensor>
//                                    &seq_idx, int width, bool silu_activation, cudaStream_t stream) {
//   // Input shape: (batch, seqlen, dim) - channel last
//   // Weight shape: (dim, width)
//   // Output shape: (batch, seqlen, dim)

//   HOST_ASSERT(input.dim() == 3, "conv1d.cuh: input must be 3D (batch, seqlen, dim)");
//   HOST_ASSERT(weight.dim() == 2, "conv1d.cuh: weight must be 2D (dim, width)");
//   HOST_ASSERT(output.dim() == 3, "conv1d.cuh: output must be 3D (batch, seqlen, dim)");
//   HOST_ASSERT(dtype_of(input) == dtype_of(output), "conv1d.cuh: input and output dtypes must match");
//   HOST_ASSERT(width >= 2 && width <= 4, "conv1d.cuh: width must be 2, 3, or 4");

//   Conv1dParamsBase params = {};
//   params.batch = input.size(0);
//   params.seqlen = input.size(1);
//   params.dim = input.size(2);
//   params.width = width;

//   params.x_ptr = input.data_ptr();
//   params.weight_ptr = weight.data_ptr();
//   params.bias_ptr = bias.has_value() ? bias->data : nullptr;
//   params.out_ptr = output.data_ptr();
//   params.initial_states_ptr = initial_states.has_value() ? initial_states->data : nullptr;
//   params.final_states_ptr = final_states.has_value() ? final_states->data : nullptr;
//   params.seq_idx_ptr = seq_idx.has_value() ? seq_idx->data_ptr<int>() : nullptr;
//   params.conv_state_ptr = nullptr;
//   params.conv_state_indices_ptr = nullptr;
//   params.cache_seqlens = nullptr;

//   // Channel-last strides: (batch, seqlen, dim)
//   params.x_batch_stride = input.size(1) * input.size(2);
//   params.x_l_stride = input.size(2);
//   params.x_c_stride = 1;

//   params.weight_c_stride = weight.size(1);
//   params.weight_width_stride = 1;

//   params.out_batch_stride = output.size(1) * output.size(2);
//   params.out_l_stride = output.size(2);
//   params.out_c_stride = 1;

//   if (initial_states.has_value()) {
//     params.initial_states_batch_stride = initial_states->shape[1] * initial_states->shape[2];
//     params.initial_states_l_stride = initial_states->shape[2];
//   }

//   if (final_states.has_value()) {
//     params.final_states_batch_stride = final_states->shape[1] * final_states->shape[2];
//     params.final_states_l_stride = final_states->shape[2];
//   }

//   params.silu_activation = silu_activation;

//   if (dtype_of(input) == c10::ScalarType::Float) {
//     if (dtype_of(weight) == c10::ScalarType::Float) {
//       causal_conv1d_channellast_fwd_cuda<float, float>(params, stream);
//     } else if (dtype_of(weight) == c10::ScalarType::BFloat16) {
//       causal_conv1d_channellast_fwd_cuda<float, __nv_bfloat16>(params, stream);
//     } else if (dtype_of(weight) == c10::ScalarType::Half) {
//       causal_conv1d_channellast_fwd_cuda<float, __half>(params, stream);
//     }
//   } else if (dtype_of(input) == c10::ScalarType::BFloat16) {
//     if (dtype_of(weight) == c10::ScalarType::Float) {
//       causal_conv1d_channellast_fwd_cuda<__nv_bfloat16, float>(params, stream);
//     } else if (dtype_of(weight) == c10::ScalarType::BFloat16) {
//       causal_conv1d_channellast_fwd_cuda<__nv_bfloat16, __nv_bfloat16>(params, stream);
//     } else if (dtype_of(weight) == c10::ScalarType::Half) {
//       causal_conv1d_channellast_fwd_cuda<__nv_bfloat16, __half>(params, stream);
//     }
//   } else if (dtype_of(input) == c10::ScalarType::Half) {
//     if (dtype_of(weight) == c10::ScalarType::Float) {
//       causal_conv1d_channellast_fwd_cuda<__half, float>(params, stream);
//     } else if (dtype_of(weight) == c10::ScalarType::BFloat16) {
//       causal_conv1d_channellast_fwd_cuda<__half, __nv_bfloat16>(params, stream);
//     } else if (dtype_of(weight) == c10::ScalarType::Half) {
//       causal_conv1d_channellast_fwd_cuda<__half, __half>(params, stream);
//     }
//   } else {
//     HOST_ERROR("conv1d.cuh: Unsupported input dtype (must be FP32, FP16, or BF16)");
//   }
// }

// inline void conv1d_update(at::Tensor &input, at::Tensor &conv_state, at::Tensor &weight,
//                           std::optional<at::Tensor> &bias, at::Tensor &output,
//                           std::optional<at::Tensor> &conv_state_indices,
//                           std::optional<at::Tensor> &cache_seqlens, int width, bool silu_activation,
//                           cudaStream_t stream) {
//   // Input shape: (batch, dim, seqlen) - channel first for update
//   // Conv state shape: (batch, dim, state_len)
//   // Weight shape: (dim, width)
//   // Output shape: (batch, dim, seqlen)

//   HOST_ASSERT(input.dim() == 3, "conv1d.cuh: input must be 3D (batch, dim, seqlen)");
//   HOST_ASSERT(conv_state.dim() == 3, "conv1d.cuh: conv_state must be 3D (batch, dim, state_len)");
//   HOST_ASSERT(weight.dim() == 2, "conv1d.cuh: weight must be 2D (dim, width)");
//   HOST_ASSERT(output.dim() == 3, "conv1d.cuh: output must be 3D (batch, dim, seqlen)");
//   HOST_ASSERT(dtype_of(input) == dtype_of(output), "conv1d.cuh: input and output dtypes must match");
//   HOST_ASSERT(width >= 2 && width <= 4, "conv1d.cuh: width must be 2, 3, or 4");

//   Conv1dParamsBase params = {};
//   params.batch = input.size(0);
//   params.dim = input.size(1);
//   params.seqlen = input.size(2);
//   params.width = width;
//   params.conv_state_len = conv_state.size(2);

//   params.x_ptr = input.data_ptr();
//   params.conv_state_ptr = conv_state.data_ptr();
//   params.weight_ptr = weight.data_ptr();
//   params.bias_ptr = bias.has_value() ? bias->data : nullptr;
//   params.out_ptr = output.data_ptr();
//   params.conv_state_indices_ptr = conv_state_indices.has_value() ? conv_state_indices->data_ptr<int>() : nullptr;
//   params.cache_seqlens = cache_seqlens.has_value() ? cache_seqlens->data_ptr<int>() : nullptr;
//   params.initial_states_ptr = nullptr;
//   params.final_states_ptr = nullptr;
//   params.seq_idx_ptr = nullptr;

//   // Channel-first strides: (batch, dim, seqlen)
//   params.x_batch_stride = input.size(1) * input.size(2);
//   params.x_c_stride = input.size(2);
//   params.x_l_stride = 1;

//   params.conv_state_batch_stride = conv_state.size(1) * conv_state.size(2);
//   params.conv_state_c_stride = conv_state.size(2);
//   params.conv_state_l_stride = 1;

//   params.weight_c_stride = weight.size(1);
//   params.weight_width_stride = 1;

//   params.out_batch_stride = output.size(1) * output.size(2);
//   params.out_c_stride = output.size(2);
//   params.out_l_stride = 1;

//   params.silu_activation = silu_activation;

//   if (dtype_of(input) == c10::ScalarType::Float) {
//     if (dtype_of(weight) == c10::ScalarType::Float) {
//       causal_conv1d_update_cuda<float, float>(params, stream);
//     } else if (dtype_of(weight) == c10::ScalarType::BFloat16) {
//       causal_conv1d_update_cuda<float, __nv_bfloat16>(params, stream);
//     } else if (dtype_of(weight) == c10::ScalarType::Half) {
//       causal_conv1d_update_cuda<float, __half>(params, stream);
//     }
//   } else if (dtype_of(input) == c10::ScalarType::BFloat16) {
//     if (dtype_of(weight) == c10::ScalarType::Float) {
//       causal_conv1d_update_cuda<__nv_bfloat16, float>(params, stream);
//     } else if (dtype_of(weight) == c10::ScalarType::BFloat16) {
//       causal_conv1d_update_cuda<__nv_bfloat16, __nv_bfloat16>(params, stream);
//     } else if (dtype_of(weight) == c10::ScalarType::Half) {
//       causal_conv1d_update_cuda<__nv_bfloat16, __half>(params, stream);
//     }
//   } else if (dtype_of(input) == c10::ScalarType::Half) {
//     if (dtype_of(weight) == c10::ScalarType::Float) {
//       causal_conv1d_update_cuda<__half, float>(params, stream);
//     } else if (dtype_of(weight) == c10::ScalarType::BFloat16) {
//       causal_conv1d_update_cuda<__half, __nv_bfloat16>(params, stream);
//     } else if (dtype_of(weight) == c10::ScalarType::Half) {
//       causal_conv1d_update_cuda<__half, __half>(params, stream);
//     }
//   } else {
//     HOST_ERROR("conv1d.cuh: Unsupported input dtype (must be FP32, FP16, or BF16)");
//   }
// }

// ============================================================================
// Varlen API Function
// ============================================================================

// inline void conv1d_varlen_fwd(at::Tensor &input,  // (total_tokens, dim) - packed
//                               at::Tensor &weight, // (dim, width)
//                               std::optional<at::Tensor> &bias,
//                               at::Tensor &output,                        // (total_tokens, dim) - packed
//                               at::Tensor &cu_seqlens,                    // (num_seqs + 1,) int32
//                               std::optional<at::Tensor> &initial_states, // (num_seqs, width-1, dim) or nullopt
//                               std::optional<at::Tensor> &final_states,   // (num_seqs, width-1, dim) or nullopt
//                               int width, bool silu_activation, cudaStream_t stream) {
//   // Varlen conv1d for packed sequences
//   // Input/output are channel-last: (total_tokens, dim)
//   // cu_seqlens gives cumulative lengths: [0, len1, len1+len2, ..., total_tokens]

//   HOST_ASSERT(input.dim() == 2, "conv1d.cuh: varlen input must be 2D (total_tokens, dim)");
//   HOST_ASSERT(weight.dim() == 2, "conv1d.cuh: weight must be 2D (dim, width)");
//   HOST_ASSERT(output.dim() == 2, "conv1d.cuh: varlen output must be 2D (total_tokens, dim)");
//   HOST_ASSERT(cu_seqlens.dim() == 1, "conv1d.cuh: cu_seqlens must be 1D (num_seqs + 1)");
//   HOST_ASSERT(dtype_of(input) == dtype_of(output), "conv1d.cuh: input and output dtypes must match");
//   HOST_ASSERT(dtype_of(cu_seqlens) == c10::ScalarType::Int, "conv1d.cuh: cu_seqlens must be INT32");
//   HOST_ASSERT(width >= 2 && width <= 4, "conv1d.cuh: width must be 2, 3, or 4");
//   HOST_ASSERT(to_int_device(cu_seqlens) >= 0, "seq lens should be on CUDA device already");

//   const uint32_t total_tokens = input.size(0);
//   const uint32_t dim = input.size(1);
//   const uint32_t num_seqs = cu_seqlens.size(0) - 1;

//   constexpr int kChunkSizeL = 64; // Must match kernel traits

//   // We need to precompute chunk_indices and chunk_offsets on the host
//   // Copy cu_seqlens to host to compute chunk mapping
//   std::vector<int> h_cu_seqlens(num_seqs + 1);
//   CUDA_CHECK(cudaMemcpyAsync(h_cu_seqlens.data(), cu_seqlens.data_ptr(), (num_seqs + 1) * sizeof(int),
//   cudaMemcpyDeviceToHost,
//                              stream));
//   CUDA_CHECK(cudaStreamSynchronize(stream));

//   // Count total chunks and build mapping
//   int total_L_chunks = 0;
//   for (uint32_t i = 0; i < num_seqs; ++i) {
//     int seq_len = h_cu_seqlens[i + 1] - h_cu_seqlens[i];
//     total_L_chunks += (seq_len + kChunkSizeL - 1) / kChunkSizeL;
//   }

//   // Build chunk_indices and chunk_offsets
//   std::vector<int> h_chunk_indices(total_L_chunks);
//   std::vector<int> h_chunk_offsets(total_L_chunks);

//   int chunk_idx = 0;
//   for (uint32_t seq_id = 0; seq_id < num_seqs; ++seq_id) {
//     int seq_len = h_cu_seqlens[seq_id + 1] - h_cu_seqlens[seq_id];
//     int num_chunks_for_seq = (seq_len + kChunkSizeL - 1) / kChunkSizeL;
//     for (int c = 0; c < num_chunks_for_seq; ++c) {
//       h_chunk_indices[chunk_idx] = seq_id;
//       h_chunk_offsets[chunk_idx] = c * kChunkSizeL;
//       ++chunk_idx;
//     }
//   }

//   // Allocate and copy chunk mapping to device
//   int *d_chunk_indices = nullptr;
//   int *d_chunk_offsets = nullptr;
//   CUDA_CHECK(cudaMallocAsync(&d_chunk_indices, total_L_chunks * sizeof(int), stream));
//   CUDA_CHECK(cudaMallocAsync(&d_chunk_offsets, total_L_chunks * sizeof(int), stream));
//   CUDA_CHECK(cudaMemcpyAsync(d_chunk_indices, h_chunk_indices.data(), total_L_chunks * sizeof(int),
//                              cudaMemcpyHostToDevice, stream));
//   CUDA_CHECK(cudaMemcpyAsync(d_chunk_offsets, h_chunk_offsets.data(), total_L_chunks * sizeof(int),
//                              cudaMemcpyHostToDevice, stream));

//   // Set up parameters
//   Conv1dVarlenParams params = {};
//   params.x_ptr = input.data_ptr();
//   params.weight_ptr = weight.data_ptr();
//   params.bias_ptr = bias.has_value() ? bias->data : nullptr;
//   params.out_ptr = output.data_ptr();
//   params.initial_states_ptr = initial_states.has_value() ? initial_states->data : nullptr;
//   params.final_states_ptr = final_states.has_value() ? final_states->data : nullptr;
//   params.cu_seqlens = cu_seqlens.data_ptr<int>();
//   params.chunk_indices = d_chunk_indices;
//   params.chunk_offsets = d_chunk_offsets;

//   params.total_tokens = total_tokens;
//   params.num_seqs = num_seqs;
//   params.dim = dim;
//   params.width = width;

//   params.weight_c_stride = weight.size(1);
//   params.weight_width_stride = 1;

//   // Initial/final states: (num_seqs, width-1, dim)
//   params.states_seq_stride = (width - 1) * dim;
//   params.states_l_stride = dim;

//   params.silu_activation = silu_activation;

//   // Launch kernel based on dtype
//   if (dtype_of(input) == c10::ScalarType::Float) {
//     if (dtype_of(weight) == c10::ScalarType::Float) {
//       causal_conv1d_varlen_fwd_cuda<float, float>(params, total_L_chunks, stream);
//     } else if (dtype_of(weight) == c10::ScalarType::BFloat16) {
//       causal_conv1d_varlen_fwd_cuda<float, __nv_bfloat16>(params, total_L_chunks, stream);
//     } else if (dtype_of(weight) == c10::ScalarType::Half) {
//       causal_conv1d_varlen_fwd_cuda<float, __half>(params, total_L_chunks, stream);
//     }
//   } else if (dtype_of(input) == c10::ScalarType::BFloat16) {
//     if (dtype_of(weight) == c10::ScalarType::Float) {
//       causal_conv1d_varlen_fwd_cuda<__nv_bfloat16, float>(params, total_L_chunks, stream);
//     } else if (dtype_of(weight) == c10::ScalarType::BFloat16) {
//       causal_conv1d_varlen_fwd_cuda<__nv_bfloat16, __nv_bfloat16>(params, total_L_chunks, stream);
//     } else if (dtype_of(weight) == c10::ScalarType::Half) {
//       causal_conv1d_varlen_fwd_cuda<__nv_bfloat16, __half>(params, total_L_chunks, stream);
//     }
//   } else if (dtype_of(input) == c10::ScalarType::Half) {
//     if (dtype_of(weight) == c10::ScalarType::Float) {
//       causal_conv1d_varlen_fwd_cuda<__half, float>(params, total_L_chunks, stream);
//     } else if (dtype_of(weight) == c10::ScalarType::BFloat16) {
//       causal_conv1d_varlen_fwd_cuda<__half, __nv_bfloat16>(params, total_L_chunks, stream);
//     } else if (dtype_of(weight) == c10::ScalarType::Half) {
//       causal_conv1d_varlen_fwd_cuda<__half, __half>(params, total_L_chunks, stream);
//     }
//   } else {
//     CUDA_CHECK(cudaFreeAsync(d_chunk_indices, stream));
//     CUDA_CHECK(cudaFreeAsync(d_chunk_offsets, stream));
//     HOST_ERROR("conv1d.cuh: Unsupported input dtype (must be FP32, FP16, or BF16)");
//   }

//   // Free temporary allocations
//   CUDA_CHECK(cudaFreeAsync(d_chunk_indices, stream));
//   CUDA_CHECK(cudaFreeAsync(d_chunk_offsets, stream));
// }

}  // namespace conv1d_impl
}  // namespace kernels
}  // namespace tiny_infer
