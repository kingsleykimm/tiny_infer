#include "kernel.h"

// interleaved rope kernel from original roformer, interleaves (0,1), (2,3)
template <typename T>
__global__ void interleaved_rope_kernel(T *A, float rope_theta,
                                        size_t batch_size, size_t num_heads,
                                        size_t seq_len, size_t head_dim, int BN,
                                        int BD) {
  using compute_T = compute_t_t<T>;

  size_t batch_index = blockIdx.z / num_heads;
  size_t head_index = blockIdx.z % num_heads;
  A += batch_index * seq_len * head_dim * num_heads +
       head_index * seq_len * head_dim + blockIdx.y * BN * head_dim +
       blockIdx.x * BD;
  int blockRow = threadIdx.x / BD;
  int blockCol = threadIdx.x % BD;
  int row = blockIdx.y * BN + blockRow;
  int col = blockIdx.x * BD + blockCol;
  int lane = threadIdx.x % 32;

  // Frequency for interleaved: pairs (0,1) use freq_0, pairs (2,3) use freq_1,
  // etc. freq_i = rope_theta^(-2*i / D) where i = col / 2
  compute_T exponent = -(compute_T)(col - col % 2) / (compute_T)head_dim;
  compute_T freq = powf(rope_theta, exponent);
  compute_T omega = freq * (compute_T)row;

  compute_T threadVal = (row < seq_len && col < head_dim)
                            ? to_compute<T>(A[blockRow * head_dim + blockCol])
                            : 0;
  compute_T receiveVal;
  if (lane % 2 == 0) { // evens receive from odd (one up), negate for rotation
    receiveVal = __shfl_sync(uint32_t(-1), threadVal, lane + 1) * -1;
  } else { // odds receive from even (one down)
    receiveVal = __shfl_sync(uint32_t(-1), threadVal, lane - 1);
  }

  if (row < seq_len && col < head_dim) {
    A[blockRow * head_dim + blockCol] =
        from_compute<T>(threadVal * cosf(omega) + receiveVal * sinf(omega));
  }
}

template <typename T>
__global__ void
interleaved_rope_kernel_seq_one(T *A, float rope_theta, size_t batch_size,
                                size_t num_heads, size_t head_dim,
                                size_t seq_ind) {
  using compute_T = compute_t_t<T>;

  A += blockIdx.y * head_dim +
       blockIdx.x * blockDim.x; // (blockIdx.y * num_heads * batch_size)
  int blockCol = threadIdx.x;
  int row = seq_ind;
  int col = blockIdx.x * blockDim.x + blockCol;
  int lane = threadIdx.x % 32;

  // Frequency for interleaved: pairs (0,1) use freq_0, pairs (2,3) use freq_1,
  // etc. freq_i = rope_theta^(-2*i / D) where i = col / 2
  compute_T exponent = -(compute_T)(col - col % 2) / (compute_T)head_dim;
  compute_T freq = powf(rope_theta, exponent);
  compute_T omega = freq * (compute_T)row;

  compute_T threadVal = (col < head_dim) ? to_compute<T>(A[blockCol]) : 0;
  compute_T receiveVal;
  if (lane % 2 == 0) { // evens receive from odd (one up), negate for rotation
    receiveVal = __shfl_sync(uint32_t(-1), threadVal, lane + 1) * -1;
  } else { // odds receive from even (one down)
    receiveVal = __shfl_sync(uint32_t(-1), threadVal, lane - 1);
  }

  if (col < head_dim) {
    A[blockCol] =
        from_compute<T>(threadVal * cosf(omega) + receiveVal * sinf(omega));
  }
}

// =============================================================================
// SPLIT-HALF RoPE kernel (HuggingFace/LLaMA/Qwen style)
// Pairs dimension i with dimension i + D/2
// rotate_half(x) = cat(-x[D/2:], x[:D/2])
// x_embed = x * cos + rotate_half(x) * sin
// =============================================================================
template <typename T>
__global__ void rotate_half_rope_kernel(T *A, float rope_theta, size_t seq_len,
                                        size_t head_dim, size_t half_dim,
                                        int seq_len_per_block) {
  using compute_T = compute_t_t<T>;

  extern __shared__ compute_T smem[]; // Shared memory for the full head_dim

  // Each block handles one (batch, head, seq_pos) slice
  // blockIdx.x = batch * num_heads + head
  // blockIdx.y = seq_pos
  // 128 threads is the base unit for the rope kernel
  int in_block_seq_idx = threadIdx.x / 128;
  int in_block_dim_idx = threadIdx.x % 128;

  // Calculate actual sequence position for this thread group
  size_t pos = blockIdx.y * seq_len_per_block + in_block_seq_idx;
  if (pos >= seq_len)
    return;

  T *row_ptr = A + blockIdx.x * seq_len * head_dim + pos * head_dim;

  compute_T *shared_storage = smem + in_block_seq_idx * head_dim;
  // Load full row into shared memory
  for (int i = in_block_dim_idx; i < head_dim; i += 128) {
    shared_storage[i] = to_compute<T>(row_ptr[i]);
  }
  __syncthreads();

  // Each thread processes dimensions in [0, D/2) and their pairs in [D/2, D)
  for (int i = in_block_dim_idx; i < half_dim; i += 128) {
    // rotate-half, so
    compute_T exponent = -2.0f * (compute_T)i / (compute_T)head_dim;
    compute_T freq = powf(rope_theta, exponent);
    compute_T omega = freq * (compute_T)pos;

    compute_T cos_val = cosf(omega);
    compute_T sin_val = sinf(omega);

    // Get paired values: x[i] and x[i + D/2] from THIS thread group's shared
    // memory
    compute_T x_first = shared_storage[i];
    compute_T x_second = shared_storage[i + half_dim];

    // Apply rotation (split-half style):
    // x'[i] = x[i] * cos - x[i + D/2] * sin
    // x'[i + D/2] = x[i + D/2] * cos + x[i] * sin
    shared_storage[i] = x_first * cos_val - x_second * sin_val;
    shared_storage[i + half_dim] = x_second * cos_val + x_first * sin_val;
  }
  __syncthreads();

  // Write back to global memory
  for (int i = in_block_dim_idx; i < head_dim; i += 128) {
    row_ptr[i] = from_compute<T>(shared_storage[i]);
  }
}

template <typename T>
__global__ void
rotate_half_rope_kernel_seq_one(T *A, float rope_theta, size_t head_dim,
                                size_t half_dim, size_t seq_ind) {
  using compute_T = compute_t_t<T>;

  extern __shared__ compute_T smem[]; // Shared memory for the full head_dim

  // Each block handles one (batch, head) slice for the single sequence position
  // blockIdx.x = batch * num_heads + head
  A += blockIdx.x * head_dim;

  // Load full row into shared memory
  for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
    smem[i] = to_compute<T>(A[i]);
  }
  __syncthreads();

  // Each thread processes dimensions in [0, D/2) and their pairs in [D/2, D)
  for (int i = threadIdx.x; i < half_dim; i += blockDim.x) {
    // rotate-half, so
    compute_T exponent = -2.0f * (compute_T)i / (compute_T)head_dim;
    compute_T freq = powf(rope_theta, exponent);
    compute_T omega = freq * (compute_T)seq_ind;

    compute_T cos_val = cosf(omega);
    compute_T sin_val = sinf(omega);

    // Get paired values: x[i] and x[i + D/2]
    compute_T x_first = smem[i];
    compute_T x_second = smem[i + half_dim];

    // Apply rotation (split-half style):
    // x'[i] = x[i] * cos - x[i + D/2] * sin
    // x'[i + D/2] = x[i + D/2] * cos + x[i] * sin
    smem[i] = x_first * cos_val - x_second * sin_val;
    smem[i + half_dim] = x_second * cos_val + x_first * sin_val;
  }
  __syncthreads();

  // Write back to global memory
  for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
    A[i] = from_compute<T>(smem[i]);
  }
}

// =============================================================================
// Launcher for INTERLEAVED RoPE
// =============================================================================
template <typename T>
void RoPE_interleaved(T *A, float rope_theta, size_t batch_size,
                      size_t num_heads, size_t seq_len, size_t head_dim,
                      int seq_ind, cudaStream_t stream) {
  NvtxRange range("RoPE_interleaved");
  if (head_dim % 2 != 0) {
    throw std::runtime_error("rope.cu: RoPE head_dim must be even");
  }

  const int num_threads = 128;
  if (seq_len > 1) {
    const int BD = 32;
    const int BN = 4;

    dim3 block(num_threads);
    dim3 grid((head_dim + BD - 1) / BD, (seq_len + BN - 1) / BN,
              batch_size * num_heads);

    interleaved_rope_kernel<T><<<grid, block, 0, stream>>>(
        A, rope_theta, batch_size, num_heads, seq_len, head_dim, BN, BD);
  } else {
    if (seq_ind < 0) {
      throw std::runtime_error(
          "rope.cu, rope_interleaved: seq_ind must be >= 0");
    }
    dim3 block(num_threads);
    dim3 grid((head_dim + block.x - 1) / block.x, batch_size * num_heads);
    interleaved_rope_kernel_seq_one<T><<<grid, block, 0, stream>>>(
        A, rope_theta, batch_size, num_heads, head_dim, seq_ind);
  }

  CUDA_SYNC_DEBUG();
}

// =============================================================================
// Launcher for SPLIT-HALF RoPE (HuggingFace compatible)
// =============================================================================
template <typename T>
void RoPE(T *A, float rope_theta, size_t batch_size, size_t num_heads,
          size_t seq_len, size_t head_dim, int seq_ind, cudaStream_t stream) {
  NvtxRange range("RoPE");
  if (head_dim % 2 != 0) {
    throw std::runtime_error("rope.cu: RoPE head_dim must be even");
  }

  int num_threads =
      128; // lean towards less threads because this will be CTA-heavy
  size_t half_dim = head_dim / 2;
  size_t smem_size = head_dim * sizeof(compute_t_t<T>);
  if (seq_len > 1) {
    int total_num_blocks = batch_size * num_heads * seq_len;
    int num_device_blocks =
        deviceProp.maxBlocksPerMultiProcessor * deviceProp.multiProcessorCount;

    if (total_num_blocks > num_device_blocks) {
      printf("using blockfactor \n");
      int block_factor =
          (total_num_blocks + num_device_blocks - 1) / num_device_blocks;
      num_threads *= block_factor;
      smem_size *= block_factor;
    }
    int seq_len_per_block = num_threads / 128;
    // Grid: one block per (batch, head, seq_pos) combination
    dim3 block(num_threads);
    dim3 grid(batch_size * num_heads,
              (seq_len + seq_len_per_block - 1) / seq_len_per_block);

    rotate_half_rope_kernel<T><<<grid, block, smem_size, stream>>>(
        A, rope_theta, seq_len, head_dim, half_dim, seq_len_per_block);
    CUDA_SYNC_DEBUG();
  } else {
    num_threads = 128;
    if (seq_ind < 0) {
      throw std::runtime_error("rope.cu, rope: seq_ind must be >= 0");
    }
    dim3 block(num_threads);
    dim3 grid(batch_size * num_heads);
    rotate_half_rope_kernel_seq_one<T><<<grid, block, smem_size, stream>>>(
        A, rope_theta, head_dim, half_dim, seq_ind);
    CUDA_SYNC_DEBUG();
  }
}

/*
Rotary Positional Embedding implementation

Tensor A, shape: (B, H, N, D)
  B: batch_size
  H : num_heads
  N : seq_len
  D: head_dim

Uses SPLIT-HALF rotation (HuggingFace/Qwen compatible)
*/
void RoPE(custom::Tensor &A, float rope_theta, bool interleaved, int seq_ind,
          cudaStream_t stream) {
  size_t batch_size = A.shape[0];
  size_t num_heads = A.shape[1];
  size_t seq_len = A.shape[2];
  size_t head_dim = A.shape[3];

  if (A.dtype == TensorDType::FP32) {
    if (interleaved) {
      RoPE_interleaved<float>(A.get_data<float>(), rope_theta, batch_size,
                              num_heads, seq_len, head_dim, seq_ind, stream);
    } else {
      RoPE<float>(A.get_data<float>(), rope_theta, batch_size, num_heads,
                  seq_len, head_dim, seq_ind, stream);
    }
  } else if (A.dtype == TensorDType::BF16) {
    if (interleaved) {
      RoPE_interleaved<__nv_bfloat16>(A.get_data<__nv_bfloat16>(), rope_theta,
                                      batch_size, num_heads, seq_len, head_dim,
                                      seq_ind, stream);
    } else {
      RoPE<__nv_bfloat16>(A.get_data<__nv_bfloat16>(), rope_theta, batch_size,
                          num_heads, seq_len, head_dim, seq_ind, stream);
    }
  } else {
    throw std::runtime_error(
        "rope.cu: RoPE only supports FP32 or BF16 tensors");
  }
  CUDA_CHECK(cudaGetLastError());
}

/*
Interleaved RoPE (original RoFormer style)
Use this if your weights were trained with interleaved pairing.
*/
