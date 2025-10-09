#include "kernel.h"
#include <cuda_runtime.h>

__global__ void naive_attention() {}

// TODO: more optimizations
// register / warp tiling, vectorized loads, warp shuffles in matmul as well
template <typename T>
__global__ void flash_attention(T *Q, T *K, T *V, T *lse, int BN, int BD, int N,
                                int D) {
  using compute_T = compute_t_t<T>;
  extern __shared__ compute_T sMem[];

  compute_T *Q_s = sMem;
  compute_T *K_s = sMem * BN * BD;
  compute_T *tile = sMem + 2 * BN * BD;
  compute_T *rowSums = sMem + 2 * BN * BD + BN * BN;
  compute_T *rowMaxes = sMem + 2 * BN * BD + BN + BN * BN;

  int qGridRowIdx = blockIdx.y;
  int kGridRowIdx = blockIdx.x;

  Q += qGridRowIdx * blockDim.y * D;
  // we use blockIdx.x for K since it is technically transposed, even though we
  // are going down the row dimension
  K += kGridRowIdx * blockDim.x * D;

  int blockRow = threadIdx.x / BD;
  int blockCol = threadIdx.x % BD;
  int innerTileRow = threadIdx.x % BN;
  int innerTileCol = threadIdx.x / BN;
  // both Q K and go row wise
  // how should we tile? in the naive case, we tile across the d dimension
  int qRow = qGridRowIdx * blockDim.y + blockRow;
  int kRow = kGridRowIdx * blockDim.x + blockRow;

  for (int i = 0; i < D; i += BD) {
    int qCol = i + blockCol;
    int kCol = i + blockCol;
    // load in Q tile into shared memory
    // load in K tile into shared memory
    compute_T qVal = (qRow < N && qCol < D)
                         ? from_compute<T>(Q[blockRow * D + blockCol])
                         : 0;
    compute_T kVal =
        (kRow < N && kCol < D) ? from_compute(K[blockRow * D + blockCol]) : 0;
    Q_s[blockRow * BD + i + blockCol] = qVal;
    K_s[blockRow * BD + i + blockCol] = kVal;
    // outer product of QK^T
    Q += BD;
    K += BD;
    for (int inner = 0; inner < BD; ++inner) {
      tile[innerTileRow * BN + innerTileCol] +=
          Q[innerTileRow * BD + inner] * K[innerTileCol * BD + inner];
    }
    __syncthreads();
    // strided warp shuffle
    // want to have BN >= WARPSIZE and be a multiple of
    compute_T sum = tile[blockRow * BD + blockCol];
    for (int offset = BN >> 1; offset > 0; offset >>= 1) {
      sum += __shfl_down_sync(0xffffffff, sum, offset);
    }
    compute_T old_max = rowMaxes[blockRow];

    // then we need to perform online softmax
    // get old max and update using warp shuffles with the new max

    // before updating old log sums, need to multiply this onto the value - we
    // could also store this in register how should we keep the running tile
    // matrix? we
  }

  // save logsumexp at the end
}

__global__ void flash_gqa() {}
template <typename T>
void attention(T *Q, T *K, T *V, T *O, std::string type, int num_heads,
               int num_kv_heads) {

  // notes: to make sure memory is coalesced
  // to ensure correct warp shuffles, BN % 32 == 0, BN >= 32
}

void attention(Tensor &Q, Tensor &K, Tensor &V, Tensor &O, std::string type,
               int num_heads, int num_kv_heads) {
  // couple of asserts
  assert(Q.device >= 0 && K.device >= 0 && V.device >= 0 && O.device >= 0);
  // check shapes
  assert(Q.ndim == K.ndim && K.ndim == V.ndim && V.ndim == O.ndim);
  size_t N = Q.shape[Q.ndim - 2];
  size_t D = Q.shape[Q.ndim - 2];
  // qwen implements GQA

  if (type == "vanilla") {
    assert(num_heads == num_kv_heads);

  } else if (type == "gqa") {
    // last two dimensions of K, V will be of size (num_kv_heads, dim), so we
    // need to replicate it

  } else if (type == "mha") {
    // to do
  }
}
