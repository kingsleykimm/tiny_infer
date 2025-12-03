#include "kernel.h"
#include <stdexcept>

template <typename T>
__global__ void rope_kernel(T *A, float rope_theta, size_t batch_size,
                            size_t num_heads, size_t seq_len, size_t head_dim,
                            int BN, int BD) {
  using compute_T = compute_t_t<T>;

  size_t batch_index = blockIdx.z / num_heads;
  size_t head_index = blockIdx.z % num_heads;
  A += batch_index * seq_len * head_dim * num_heads +
       head_index * seq_len * head_dim + blockIdx.y * BN * head_dim +
       blockIdx.x * BD; // push A pointer to appropriate starting tile
  int blockRow = threadIdx.x / BD;
  int blockCol = threadIdx.x % BD;
  int row = blockIdx.y * BN + blockRow;
  int col = blockIdx.x * BD + blockCol;
  int lane = threadIdx.x % 32; // needed for when BD < warpSize

  compute_T exponent = -1 * (compute_T)(col - col % 2) / (compute_T)head_dim;
  compute_T log_omega = logf(rope_theta) * exponent;
  compute_T omega = expf(log_omega) * (compute_T)row;
  compute_T threadVal = (row < seq_len && col < head_dim)
                            ? to_compute<T>(A[blockRow * head_dim + blockCol])
                            : 0;
  compute_T receiveVal;
  if (lane % 2 == 0) { // evens receive one up
    receiveVal = __shfl_sync(uint32_t(-1), threadVal, lane + 1) * -1;
  } else { // odds receive one down
    receiveVal = __shfl_sync(uint32_t(-1), threadVal, lane - 1);
  }

  if (row < seq_len && col < head_dim) {
    A[blockRow * head_dim + blockCol] =
        from_compute<T>(threadVal * cosf(omega) + receiveVal * sinf(omega));
  }
}

template <typename T>
void RoPE(T *A, float rope_theta, size_t batch_size, size_t num_heads,
          size_t seq_len, size_t head_dim, cudaStream_t stream) {
  if (head_dim % 2 != 0) {
    throw std::runtime_error("rope.cu: RoPE head_dim must be even");
  }

  const int num_threads = 128;
  const int BD = 32;
  const int BN = 4;

  dim3 block(num_threads);
  dim3 grid((head_dim + BD - 1) / BD, (seq_len + BN - 1) / BN,
            batch_size *
                num_heads); // num_elements is BS * NUM_HEADS, so we use this to
                            // locate our current head dimension

  rope_kernel<T><<<grid, block, 0, stream>>>(
      A, rope_theta, batch_size, num_heads, seq_len, head_dim, BN, BD);
}

/*
Rotary Positional Embedding implementation

Tensor A, shape: (B, H, N, D)
  B: batch_size
  H : num_heads
  N : seq_len
  D: head_dim
*/
void RoPE(custom::Tensor &A, float rope_theta, cudaStream_t stream) {
  size_t batch_size = A.shape[0];
  size_t num_heads = A.shape[1];
  size_t seq_len = A.shape[2];
  size_t head_dim = A.shape[3];
  // printf("Problem params: batch_size: %zu, num_heads: %zu, seq_len: %zu, "
  //        "head_dim: %zu\n",
  //  batch_size, num_heads, seq_len, head_dim);
  if (A.dtype == TensorDType::FP32) {
    RoPE<float>(A.get_data<float>(), rope_theta, batch_size, num_heads, seq_len,
                head_dim, stream);
  } else if (A.dtype == TensorDType::BF16) {
    RoPE<__nv_bfloat16>(A.get_data<__nv_bfloat16>(), rope_theta, batch_size,
                        num_heads, seq_len, head_dim, stream);
  } else {
    throw std::runtime_error("rope.cu: RoPE only supports FP32 or BF16 tensors");
  }
  CUDA_CHECK(cudaGetLastError());
}
