#include "kernel.h"
#include <cuda_runtime.h>
#include <cuda_runtime_api.h>
#include <cute/tensor.hpp>
#include <cutlass/cutlass.h>
#include <stdexcept>

using namespace cute;
using namespace cutlass;

// this is the for (B, N, C) with larger C - cast this last softmax to float for
// precision

template <typename T>
__global__ void greedy_decode_kernel(T *input, uint32_t *output, int C,
                                     int total_batch_size) {
  using compute_T = compute_t_t<T>;
  int tid = threadIdx.x;
  extern __shared__ char sharedMem[];
  float *maxes = reinterpret_cast<float *>(sharedMem);
  int *indices =
      reinterpret_cast<int *>(sharedMem + (blockDim.x / 32) * sizeof(float));

  if (tid < blockDim.x / 32) {
    maxes[tid] = -INFINITY;
  }
  __syncthreads();
  int start = blockIdx.x;
  int warpIdx = threadIdx.x / 32;
  if (start < total_batch_size) {
    input += C * start;
    output += start;
    float threadMax = -INFINITY;
    int threadInd = -1;
    while (tid < C) {
      float val = to_compute(input[tid]);
      if (val > threadMax) {
        threadMax = val;
        threadInd = tid;
      }
      tid += blockDim.x;
    }
    for (int off = 1; off < blockDim.x / 32; off *= 2) {
      int other_ind = __shfl_xor_sync(uint32_t(-1), threadInd, off);
      float other_max = __shfl_xor_sync(uint32_t(-1), threadMax, off);
      if (other_max > threadMax) {
        threadInd = other_ind;
        threadMax = other_max;
      }
    }
    int inWarpIdx = threadIdx.x % 32;
    // now all threads in a warp have each other
    if (inWarpIdx == 0) {
      maxes[warpIdx] = threadMax;
      indices[warpIdx] = threadInd;
    }
    __syncthreads();
    if (warpIdx == 0) {
      for (int i = 1; i < blockDim.x / 32; i++) {
        int other_ind = indices[i];
        float other_max = maxes[i];
        if (other_max > threadMax) {
          threadMax = other_max;
          threadInd = other_ind;
        }
      }
      if (inWarpIdx == 0) {
        output[0] = threadInd;
      }
    }
  }
}

template <typename T>
__global__ void softmax_argmax_kernel(T *input, float *output, int C,
                                      int total_batch_size,
                                      float temperature = 1.0f) {
  using compute_T = compute_t_t<T>;
  extern __shared__ float sMem[];
  float *rowSums = sMem;
  float *rowMaxes = sMem + blockDim.x / 32;
  if (threadIdx.x < blockDim.x / 32) {
    rowSums[threadIdx.x] = 0;
    rowMaxes[threadIdx.x] = -INFINITY;
  }
  __syncthreads();
  int tid = threadIdx.x;
  int start = blockIdx.x; // (out of batch_idx * seq_len)
  int warpIdx = tid / 32;
  int inWarpIdx = tid % 32;
  float threadMax = -INFINITY;
  float threadSum = 0;
  if (start < total_batch_size) {
    input += C * start;
    output += (C * start);
    while (tid < C) {
      threadMax = fmaxf(threadMax, to_compute<T>(input[tid]));
      tid += blockDim.x;
    }
    for (int offset = 1; offset < 32; offset *= 2) {
      threadMax =
          fmaxf(threadMax, __shfl_xor_sync(uint32_t(-1), threadMax, offset));
    }
    // each thread now contains the max across this warp
    if (inWarpIdx == 0) {
      rowMaxes[warpIdx] = threadMax;
    }
    __syncthreads();
    /// let one warp perform the reduction and then sync so that all other warp
    if (warpIdx == 0) {
      float maxVal = rowMaxes[threadIdx.x];
      for (int offset = 1; offset < blockDim.x / 32; offset *= 2) {
        maxVal = fmaxf(maxVal, __shfl_xor_sync(uint32_t(-1), maxVal, offset));
      }
      rowMaxes[threadIdx.x] = maxVal;
    }
    // so now rowMaxes[0] contains the max across the block, we perform softmax
    // to get the output, which is actually just the token
    __syncthreads();
    float rowMax;
    if (inWarpIdx == 0) {
      rowMax = rowMaxes[warpIdx];
    }
    rowMax = __shfl_sync(uint32_t(-1), rowMax, 0);
    tid = threadIdx.x;
    while (tid < C) {
      float norm_val = expf((to_compute<T>(input[tid]) - rowMax) / temperature);
      threadSum += norm_val;
      tid += blockDim.x;
    }
    for (int offset = 1; offset < blockDim.x / 32; offset *= 2) {
      threadSum += __shfl_xor_sync(uint32_t(-1), threadSum, offset);
    }
    if (inWarpIdx == 0) {
      rowSums[warpIdx] = threadSum;
    }
    __syncthreads();

    if (warpIdx == 0) {
      float sumVal = rowSums[threadIdx.x];
      for (int offset = 1; offset < blockDim.x / 32; offset *= 2) {
        sumVal += __shfl_xor_sync(uint32_t(-1), sumVal, offset);
      }
      rowSums[threadIdx.x] = sumVal;
    }
    __syncthreads();
    float rowSum;
    if (inWarpIdx == 0) {
      rowSum = rowSums[warpIdx];
    }
    rowSum = __shfl_sync(uint32_t(-1), rowSum, 0);
    tid = threadIdx.x;
    while (tid < C) {
      output[tid] =
          expf((to_compute<T>(input[tid]) - rowMax) / temperature) / rowSum;
      tid += blockDim.x;
    }
  }
}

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

template <typename T>
void vocab_softmax(T *input, float *output, int C, int total_batch_size,
                   float temperature = 1.0f, cudaStream_t stream = nullptr) {

  dim3 block(1024);
  dim3 grid(total_batch_size);
  using compute_T = compute_t_t<T>;
  int sMemSize = sizeof(float) * (1024 / 32) * 2;
  printf("Softmax launch config === \n");
  printf("C: %d, total_batch_size: %d, temperature: %f \n", C, total_batch_size,
         temperature);
  printf("Kernel launched \n");
  softmax_argmax_kernel<T><<<grid, block, sMemSize, stream>>>(
      input, output, C, total_batch_size, temperature);
  CUDA_CHECK(cudaPeekAtLastError());
}

template <typename T>
void greedy_decode(T *input, uint32_t *output, int C, int total_batch_size,
                   cudaStream_t stream = nullptr) {

  dim3 block(1024);
  dim3 grid(total_batch_size);
  int sMemSize = sizeof(float) * 1024 / 32 + sizeof(int) * 1024 / 32;
  greedy_decode_kernel<T>
      <<<grid, block, sMemSize, stream>>>(input, output, C, total_batch_size);
  CUDA_CHECK(cudaPeekAtLastError());
}

/*
For softmax, tensor should already be on device at this point, throw error if
not
*/
void softmax(custom::Tensor &inp, int dim, cudaStream_t stream) {
  if (inp.device <= -1) {
    throw std::runtime_error("softmax expects a tensor on device memory");
  }
  if (dim < 0) {
    dim += inp.ndim;
  }
  if (dim < 0 || dim > inp.ndim - 1) {
    throw std::runtime_error("softmax dimension out of range");
  }
  if (inp.dtype == TensorDType::FP32) {
    softmax<float>(inp.get_data<float>(), dim, inp.ndim, &(inp.shape[0]),
                   &(inp.strides[0]), inp.device, stream);
  } else if (inp.dtype == TensorDType::BF16) {
    softmax<__nv_bfloat16>(inp.get_data<__nv_bfloat16>(), dim, inp.ndim,
                           &(inp.shape[0]), &(inp.strides[0]), inp.device,
                           stream);
  }
}

void vocab_softmax(custom::Tensor &inp, custom::Tensor &out, float temperature,
                   bool greedy, cudaStream_t stream) {
  if (inp.device <= -1 || out.device <= -1) {
    throw std::runtime_error("vocab_softmax expects tensors on device memory");
  }
  int C = inp.shape[inp.ndim - 1];
  int total_batch_size = 1;
  for (int i = 0; i < inp.ndim - 1; ++i) {
    total_batch_size *= inp.shape[i];
  }

  if (inp.dtype == TensorDType::FP32) {
    if (greedy) {
      if (out.dtype != TensorDType::INT32) {
        throw std::runtime_error(
            "greedy vocab_softmax expects INT32 output tensors");
      }
      greedy_decode(inp.get_data<float>(), out.get_data<uint32_t>(), C,
                    total_batch_size, stream);
    } else {
      vocab_softmax<float>(inp.get_data<float>(), out.get_data<float>(), C,
                           total_batch_size, temperature, stream);
    }
  } else if (inp.dtype == TensorDType::BF16) {
    if (greedy) {
      if (out.dtype != TensorDType::INT32) {
        throw std::runtime_error(
            "greedy vocab_softmax expects INT32 output tensors");
      }
      greedy_decode(inp.get_data<__nv_bfloat16>(), out.get_data<uint32_t>(), C,
                    total_batch_size, stream);
    } else {
      vocab_softmax<__nv_bfloat16>(inp.get_data<__nv_bfloat16>(),
                                   out.get_data<float>(), C, total_batch_size,
                                   temperature, stream);
    }
  } else {
    throw std::runtime_error(
        "vocab_softmax only supports FP32 or BF16 input tensors");
  }
  CUDA_CHECK(cudaDeviceSynchronize());
}