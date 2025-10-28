#include "kernel.h"

template <typename T>
__global__ void rope_kernel(T *A, float rope_theta, size_t N, int D, int BN,
                            int BD) {
  using compute_T = compute_t_t<T>;

  A +=
      blockIdx.y * N * D + // get into the current (bs, num_heads) index section
      blockIdx.x * BN * D; // push A pointer to appropriate starting tile
  int blockRow = threadIdx.x / BD;
  int blockCol = threadIdx.x % BD;
  int row = blockIdx.x * BN + blockRow;

  int lane = threadIdx.x % warpSize; // needed for when BD < warpSize
  for (int i = 0; i < D; i += BD) {
    int col = i + blockCol;
    compute_T omega =
        row * powf(rope_theta, -1 * (compute_T)(col - col % 2) / (compute_T)D);
    uint per_row_lane = __ballot_sync(0xffffffff, lane < BD);
    compute_T threadVal =
        (row < N && col < D) ? to_compute<T>(A[blockRow * D + blockCol]) : 0;
    compute_T receiveVal;
    if (lane < BD) {
      if (lane % 2 == 0) { // evens receive one up
        receiveVal = __shfl_sync(per_row_lane, threadVal, lane + 1) * -1;
      } else { // odds receive one down
        receiveVal = __shfl_sync(per_row_lane, threadVal, lane - 1);
      }
      if (row < N && col < D) {
        A[blockRow * D + blockCol] =
            from_compute<T>(threadVal * cosf(omega) + receiveVal * sinf(omega));
      }
    }
    __syncwarp();
    A += BD;
  }
}

template <typename T>
void RoPE(T *A, float rope_theta, size_t num_elements, int N, int D,
          cudaStream_t stream) {

  const int num_threads = 512;
  const int BD = std::min(32, D);
  const int BN = num_threads / BD;

  dim3 block(num_threads);
  dim3 grid((N + BN - 1) / BN,
            num_elements); // num_elements is BS * NUM_HEADS, so we use this to
                           // locate our current head dimension

  rope_kernel<T><<<grid, block, 0, stream>>>(A, rope_theta, N, D, BN, BD);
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
  int N = A.shape[A.ndim - 2];
  int D = A.shape[A.ndim - 1];
  size_t num_elements = A.nelem() / (N * D);
  if (A.dtype == TensorDType::FP32) {
    RoPE<float>(A.get_data<float>(), rope_theta, num_elements, N, D, stream);
  } else if (A.dtype == TensorDType::BF16) {
    RoPE<__nv_bfloat16>(A.get_data<__nv_bfloat16>(), rope_theta, num_elements,
                        N, D, stream);
  } else {
    assert(false);
  }
}
