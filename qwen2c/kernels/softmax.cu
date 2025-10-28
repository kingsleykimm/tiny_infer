#include "kernel.h"
#include <cassert>
#include <cuda_runtime.h>
#include <cuda_runtime_api.h>

template <typename T>
__global__ void softmax_last_dim_2d(T *A, size_t B, size_t D, size_t BB,
                                    size_t BD) {
  extern __shared__ compute_t_t<T> sMem[];
  compute_t_t<T> *denoms = sMem;
  compute_t_t<T> *maxes = sMem + BB;

  int cBatch = blockIdx.x;

  int blockRow = threadIdx.x / BD;
  int blockCol = threadIdx.x % warpSize;
  if (blockCol == 0) {
    denoms[blockRow] = 0.0f;
    maxes[blockRow] = std::numeric_limits<compute_t_t<T>>::lowest();
  }
  __syncthreads();
  A += (cBatch * BB) * D;
  // structure - use warp reductions instead of shared memory
  // online softmax - old max and new max
  size_t row = cBatch * BB + blockRow;

  int lane = threadIdx.x % warpSize;
  for (int i = 0; i < D; i += BD) {
    int col = i + blockCol;
    // unsigned col_lanes = __ballot_sync(0xffffffff, col < D);
    // if (col_lanes) {
    compute_t_t<T> threadVal =
        (row < B && col < D) ? to_compute<T>(A[blockRow * D + blockCol + i])
                             : std::numeric_limits<compute_t_t<T>>::lowest();

    compute_t_t<T> max_val = threadVal;

    for (int offset = BD >> 1; offset > 0; offset >>= 1) {
      compute_t_t<T> other = __shfl_down_sync(0xffffffff, max_val, offset);
      max_val = max(other, max_val);
    }
    // so only thread 0 contains max_val

    compute_t_t<T> old_max = maxes[blockRow];
    compute_t_t<T> new_max = max(max_val, old_max);
    new_max = __shfl_sync(0xffffffff, new_max, 0);
    float sum = (row < B && col < D) ? expf(threadVal - new_max) : 0;
    for (int offset = BD >> 1; offset > 0; offset >>= 1) {
      sum += __shfl_down_sync(0xffffffff, sum, offset);
    }
    if (lane == 0) { // only one thread shuold update the denoms / maxes
      denoms[blockRow] = denoms[blockRow] * expf(old_max - new_max) + sum;
      maxes[blockRow] = new_max;
      // }
    }
    __syncwarp();
  }
  __syncthreads();

  for (int i = 0; i < D; i += BD) {
    if (row < B && blockCol + i < D) {
      A[blockRow * D + blockCol + i] = from_compute<T>(
          (expf(to_compute(A[blockRow * D + blockCol + i]) - maxes[blockRow]) /
           denoms[blockRow]));
    }
  }
}

inline __device__ size_t out_idx_to_in_idx(size_t out_idx, const size_t *shape,
                                           const size_t *strides, int dim,
                                           int ndim) {
  size_t in_idx = 0;

  for (int i = ndim - 1; i >= 0; --i) {
    if (i == dim)
      continue;
    size_t offset = out_idx % shape[i];
    in_idx += offset * strides[i];
    out_idx /= shape[i];
  }
  return in_idx;
}

template <typename T, const int B1, const int B2>
__global__ void softmax_last_dim(T *A, const size_t *shape,
                                 const size_t *strides, int dim, int ndim) {
  // slightly different approach
  // set block y dimension across the reduce_dim
  T denoms[B1] = {0};
  T maxes[B1] = {-INFINITY};
  size_t reduce_dim = shape[dim];
  size_t outIdx =
      blockIdx.x; // from the blockIdx, we get the current output dimension -
                  // all threads in a block will work together to reduce
  size_t inIdx = out_idx_to_in_idx(outIdx, shape, strides, dim, ndim);
  int tx = threadIdx.x;

  int blockRow = tx / B2;
  int blockCol = tx % B2;

  for (size_t i = 0; i < reduce_dim; i += B2) {
  }
}

// 2D Softmax (B, D) dimensions
template <typename T>
void softmax(T *A, int dim, int ndim, const size_t *shape,
             const size_t *strides, int device, cudaStream_t stream) {

  // for general n-dim approach, to ensure accesses are coalesced, make a mini
  // kernel that performs a transpose first perform a hybrid approach that will
  // use heuristics to use transpose on a case by case basis, accounting for
  // bandwidth
  // when the reduce_size can fit into shared memory, we can perform online
  // softmax with a fused transpose
  NvtxRange range("softmax");
  if (dim == ndim - 1) {
    // dimension padding as well
    size_t B = 1;
    for (int i = 0; i < ndim - 1; ++i) {
      B *= shape[i];
    }
    const size_t D = shape[ndim - 1];
    const size_t BB = std::min<size_t>(B, static_cast<size_t>(16));
    const size_t BD = std::min<size_t>(D, static_cast<size_t>(WARPSIZE));
    size_t sMemSize = BB * 2 * sizeof(compute_t_t<T>);
    dim3 block(BB * BD);
    dim3 grid((B + BB - 1) / BB);
    // printf("Softmax launch config === \n");
    // printf("B : %zu, D: %zu, BB: %zu, BD: %zu \n", B, D, BB, BD);
    // printf("sMemSize: %zu \n", sMemSize);
    // printf("Kernel launched \n");
    softmax_last_dim_2d<T><<<grid, block, sMemSize, stream>>>(A, B, D, BB, BD);
    // printf("Kernel finished");
  } else if (ndim > 2) {
    if (dim == ndim - 1) {
      // perform strided 1 direct softmax
    } else {
      // perform a transpose fused kernel
    }
  }
}

/*
For softmax, tensor should already be on device at this point, throw error if
not
*/
void softmax(custom::Tensor &inp, int dim, cudaStream_t stream) {
  assert(inp.device > -1);
  if (dim < 0) {
    dim += inp.ndim;
  }
  assert(dim >= 0 && dim <= inp.ndim - 1);
  if (inp.dtype == TensorDType::FP32) {
    softmax<float>(inp.get_data<float>(), dim, inp.ndim, &(inp.shape[0]),
                   &(inp.strides[0]), inp.device, stream);
  } else if (inp.dtype == TensorDType::BF16) {
    softmax<__nv_bfloat16>(inp.get_data<__nv_bfloat16>(), dim, inp.ndim,
                           &(inp.shape[0]), &(inp.strides[0]), inp.device,
                           stream);
  }
}
