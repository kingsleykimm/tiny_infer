#pragma once
#include <cstddef>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <tiny_infer/utils/device.hpp>
#include <tiny_infer/utils/dtype.h>
#include <tiny_infer/utils/error.hpp>
#include <tiny_infer/utils/tensor.h>
#include <tiny_infer/utils/utils.h>

// =============================================================================
// INTERLEAVED RoPE kernels (original RoFormer style)
// =============================================================================

namespace tiny_infer {
namespace kernels {
namespace rope_impl {

template <typename T>
__global__ inline void interleaved_rope_kernel(T *A, float rope_theta, size_t batch_size, size_t num_heads,
                                               size_t seq_len, size_t head_dim, int BN, int BD) {
  using compute_T = compute_t_t<T>;

  size_t batch_index = blockIdx.z / num_heads;
  size_t head_index = blockIdx.z % num_heads;
  A += batch_index * seq_len * head_dim * num_heads + head_index * seq_len * head_dim + blockIdx.y * BN * head_dim +
       blockIdx.x * BD;
  int blockRow = threadIdx.x / BD;
  int blockCol = threadIdx.x % BD;
  int row = blockIdx.y * BN + blockRow;
  int col = blockIdx.x * BD + blockCol;
  int lane = threadIdx.x % 32;

  compute_T exponent = -(compute_T)(col - col % 2) / (compute_T)head_dim;
  compute_T freq = powf(rope_theta, exponent);
  compute_T omega = freq * (compute_T)row;

  compute_T threadVal = (row < seq_len && col < head_dim) ? to_compute<T>(A[blockRow * head_dim + blockCol]) : 0;
  compute_T receiveVal;
  if (lane % 2 == 0) {
    receiveVal = __shfl_sync(uint32_t(-1), threadVal, lane + 1) * -1;
  } else {
    receiveVal = __shfl_sync(uint32_t(-1), threadVal, lane - 1);
  }

  if (row < seq_len && col < head_dim) {
    A[blockRow * head_dim + blockCol] = from_compute<T>(threadVal * cosf(omega) + receiveVal * sinf(omega));
  }
}

template <typename T>
__global__ inline void interleaved_rope_kernel_seq_one(T *A, float rope_theta, size_t batch_size, size_t num_heads,
                                                       size_t head_dim, size_t seq_ind) {
  using compute_T = compute_t_t<T>;

  A += blockIdx.y * head_dim + blockIdx.x * blockDim.x;
  int blockCol = threadIdx.x;
  int row = seq_ind;
  int col = blockIdx.x * blockDim.x + blockCol;
  int lane = threadIdx.x % 32;

  compute_T exponent = -(compute_T)(col - col % 2) / (compute_T)head_dim;
  compute_T freq = powf(rope_theta, exponent);
  compute_T omega = freq * (compute_T)row;

  compute_T threadVal = (col < head_dim) ? to_compute<T>(A[blockCol]) : 0;
  compute_T receiveVal;
  if (lane % 2 == 0) {
    receiveVal = __shfl_sync(uint32_t(-1), threadVal, lane + 1) * -1;
  } else {
    receiveVal = __shfl_sync(uint32_t(-1), threadVal, lane - 1);
  }

  if (col < head_dim) {
    A[blockCol] = from_compute<T>(threadVal * cosf(omega) + receiveVal * sinf(omega));
  }
}

// =============================================================================
// SPLIT-HALF RoPE kernels (HuggingFace/LLaMA/Qwen style)
// =============================================================================
template <typename T>
__global__ inline void rotate_half_rope_kernel(T *A, float rope_theta, size_t seq_len, size_t head_dim, size_t half_dim,
                                               int seq_len_per_block) {
  using compute_T = compute_t_t<T>;
  extern __shared__ compute_T smem[];

  int in_block_seq_idx = threadIdx.x / 128;
  int in_block_dim_idx = threadIdx.x % 128;
  size_t pos = blockIdx.y * seq_len_per_block + in_block_seq_idx;
  if (pos >= seq_len)
    return;

  T *row_ptr = A + blockIdx.x * seq_len * head_dim + pos * head_dim;
  compute_T *shared_storage = smem + in_block_seq_idx * head_dim;

  for (int i = in_block_dim_idx; i < head_dim; i += 128) {
    shared_storage[i] = to_compute<T>(row_ptr[i]);
  }
  __syncthreads();

  for (int i = in_block_dim_idx; i < half_dim; i += 128) {
    compute_T exponent = -2.0f * (compute_T)i / (compute_T)head_dim;
    compute_T freq = powf(rope_theta, exponent);
    compute_T omega = freq * (compute_T)pos;
    compute_T cos_val = cosf(omega);
    compute_T sin_val = sinf(omega);

    compute_T x_first = shared_storage[i];
    compute_T x_second = shared_storage[i + half_dim];
    shared_storage[i] = x_first * cos_val - x_second * sin_val;
    shared_storage[i + half_dim] = x_second * cos_val + x_first * sin_val;
  }
  __syncthreads();

  for (int i = in_block_dim_idx; i < head_dim; i += 128) {
    row_ptr[i] = from_compute<T>(shared_storage[i]);
  }
}

template <typename T>
__global__ inline void rotate_half_rope_kernel_seq_one(T *A, float rope_theta, size_t head_dim, size_t half_dim,
                                                       size_t seq_ind) {
  using compute_T = compute_t_t<T>;
  extern __shared__ compute_T smem[];

  A += blockIdx.x * head_dim;

  for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
    smem[i] = to_compute<T>(A[i]);
  }
  __syncthreads();

  for (int i = threadIdx.x; i < half_dim; i += blockDim.x) {
    compute_T exponent = -2.0f * (compute_T)i / (compute_T)head_dim;
    compute_T freq = powf(rope_theta, exponent);
    compute_T omega = freq * (compute_T)seq_ind;
    compute_T cos_val = cosf(omega);
    compute_T sin_val = sinf(omega);

    compute_T x_first = smem[i];
    compute_T x_second = smem[i + half_dim];
    smem[i] = x_first * cos_val - x_second * sin_val;
    smem[i + half_dim] = x_second * cos_val + x_first * sin_val;
  }
  __syncthreads();

  for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
    A[i] = from_compute<T>(smem[i]);
  }
}

// =============================================================================
// Launcher for INTERLEAVED RoPE
// =============================================================================
template <typename T>
inline void RoPE_interleaved_impl(T *A, float rope_theta, size_t batch_size, size_t num_heads, size_t seq_len,
                                  size_t head_dim, int seq_ind, cudaStream_t stream) {
  NvtxRange range("RoPE_interleaved");
  HOST_ASSERT(head_dim % 2 == 0, "rope.cu: RoPE head_dim must be even");

  const int num_threads = 128;
  if (seq_len > 1) {
    const int BD = 32;
    const int BN = 4;
    dim3 block(num_threads);
    dim3 grid((head_dim + BD - 1) / BD, (seq_len + BN - 1) / BN, batch_size * num_heads);
    interleaved_rope_kernel<T>
        <<<grid, block, 0, stream>>>(A, rope_theta, batch_size, num_heads, seq_len, head_dim, BN, BD);
  } else {
    HOST_ASSERT(seq_ind >= 0, "rope.cu, rope_interleaved: seq_ind must be >= 0");
    dim3 block(num_threads);
    dim3 grid((head_dim + block.x - 1) / block.x, batch_size * num_heads);
    interleaved_rope_kernel_seq_one<T>
        <<<grid, block, 0, stream>>>(A, rope_theta, batch_size, num_heads, head_dim, seq_ind);
  }
  CUDA_SYNC_DEBUG();
}

// =============================================================================
// Launcher for SPLIT-HALF RoPE (HuggingFace compatible)
// =============================================================================
template <typename T>
inline void RoPE_impl(T *A, float rope_theta, size_t batch_size, size_t num_heads, size_t seq_len, size_t head_dim,
                      int seq_ind, cudaStream_t stream) {
  NvtxRange range("RoPE");
  HOST_ASSERT(head_dim % 2 == 0, "rope.cu: RoPE head_dim must be even");

  int num_threads = 128;
  size_t half_dim = head_dim / 2;
  size_t smem_size = head_dim * sizeof(compute_t_t<T>);

  if (seq_len > 1) {
    int total_num_blocks = batch_size * num_heads * seq_len;
    auto prop = device_prop->get_prop();
    int num_device_blocks = prop->maxBlocksPerMultiProcessor * prop->multiProcessorCount;

    if (total_num_blocks > num_device_blocks) {
      int block_factor = (total_num_blocks + num_device_blocks - 1) / num_device_blocks;
      num_threads *= block_factor;
      smem_size *= block_factor;
    }
    int seq_len_per_block = num_threads / 128;
    dim3 block(num_threads);
    dim3 grid(batch_size * num_heads, (seq_len + seq_len_per_block - 1) / seq_len_per_block);
    rotate_half_rope_kernel<T>
        <<<grid, block, smem_size, stream>>>(A, rope_theta, seq_len, head_dim, half_dim, seq_len_per_block);
    CUDA_SYNC_DEBUG();
  } else {
    num_threads = 128;
    HOST_ASSERT(seq_ind >= 0, "rope.cu, rope: seq_ind must be >= 0");
    dim3 block(num_threads);
    dim3 grid(batch_size * num_heads);
    rotate_half_rope_kernel_seq_one<T><<<grid, block, smem_size, stream>>>(A, rope_theta, head_dim, half_dim, seq_ind);
    CUDA_SYNC_DEBUG();
  }
}

inline void RoPE(at::Tensor &A, float rope_theta, bool interleaved, int seq_ind, cudaStream_t stream) {
  size_t batch_size = A.size(0);
  size_t num_heads = A.size(1);
  size_t seq_len = A.size(2);
  size_t head_dim = A.size(3);

  if (dtype_of(A) == c10::ScalarType::Float) {
    if (interleaved) {
      RoPE_interleaved_impl<float>(A.data_ptr<float>(), rope_theta, batch_size, num_heads, seq_len, head_dim, seq_ind,
                                   stream);
    } else {
      RoPE_impl<float>(A.data_ptr<float>(), rope_theta, batch_size, num_heads, seq_len, head_dim, seq_ind, stream);
    }
  } else if (dtype_of(A) == c10::ScalarType::BFloat16) {
    if (interleaved) {
      RoPE_interleaved_impl<__nv_bfloat16>(A.data_ptr<__nv_bfloat16>(), rope_theta, batch_size, num_heads, seq_len,
                                           head_dim, seq_ind, stream);
    } else {
      RoPE_impl<__nv_bfloat16>(A.data_ptr<__nv_bfloat16>(), rope_theta, batch_size, num_heads, seq_len, head_dim,
                               seq_ind, stream);
    }
  } else {
    HOST_ERROR("rope.cu: RoPE only supports FP32 or BF16 tensors");
  }
  CUDA_CHECK(cudaGetLastError());
}

}  // namespace rope_impl
}  // namespace kernels
}  // namespace tiny_infer
