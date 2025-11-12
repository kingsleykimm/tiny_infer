#include <optional>

#include "../utils/dtype.h"

#include "kernel.h"
#include <cuda_runtime.h>
#include <cuda_runtime_api.h>

template <typename T>
__global__ void rms_norm_kernel(T *A, T *affines, T *residual, int dim,
                                int ndim, size_t *shape, size_t *strides,
                                size_t BB, size_t BD, size_t B, size_t D,
                                compute_t_t<T> eps) {
  using compute_T = compute_t_t<T>;
  extern __shared__ compute_T sMem[];
  compute_T *square_sums = sMem;
  int blockRow = threadIdx.x / BD;
  int blockCol = threadIdx.x % BD;
  if (blockCol == 0) {
    square_sums[blockRow] = 0;
  }
  __syncthreads();
  int cB = blockIdx.x;

  A += (cB * BB) * D;
  residual += (cB * BB) * D;
  int row = blockRow + cB * BB;

  for (int i = 0; i < D; i += BD) {
    int col = i + blockCol;
    compute_T tVal =
        (row < B && col < D) ? to_compute<T>(A[blockRow * D + col]) : 0;
    compute_T square = tVal * tVal;
    for (int offset = BD >> 1; offset > 0; offset >>= 1) {
      int lane = threadIdx.x % warpSize;
      int col_lanes = __ballot_sync(0xffffffff, lane < BD);
      // if (lane < BD) { // Only participate if within BD range
      square += __shfl_down_sync(col_lanes, square, offset);
    }
    if (blockCol == 0) {
      square_sums[blockRow] += square;
    }
    __syncwarp(0xffffffff);
  }
  __syncthreads();

  for (int i = 0; i < D; i += BD) {
    int col = i + blockCol;
    if (row < B && col < D) {
      compute_T val = to_compute<T>(A[blockRow * D + col]);
      compute_T affine = to_compute<T>(affines[col]);
      val = val / (sqrtf(square_sums[blockRow] / D + eps));
      A[blockRow * D + col] =
          from_compute<T>(val * affine) + residual[blockRow * D + col];
    }
  }
}

// largely the same to softmax, since these are both normalization kernels
template <typename T>
void RMSNorm(T *inp, T *affines, T *residual, int dim, int ndim, size_t *shape,
             size_t *strides, cudaStream_t stream) {
  NvtxRange range("RMSNorm");
  compute_t_t<T> eps = get_finfo_from_typename<compute_t_t<T>>().eps;
  if (dim == ndim - 1) {
    size_t B = 1;
    for (int i = 0; i < ndim - 1; i++) {
      B *= shape[i];
    }
    const size_t D = shape[ndim - 1];
    const int BB = std::min(B, (size_t)4);
    const int BD = std::min(D, (size_t)32);

    size_t sMemSize = sizeof(compute_t_t<T>) * BB;
    dim3 block(BB * BD);
    dim3 grid((B + BB - 1) / BB);
    printf("RMS Norm launch params ==== \n");
    printf("B : %zu, D: %zu, BB: %d, BD : %d \n", B, D, BB, BD);
    rms_norm_kernel<T><<<grid, block, sMemSize, stream>>>(
        inp, affines, residual, dim, ndim, shape, strides, BB, BD, B, D, eps);
    CUDA_CHECK(cudaGetLastError());
  }
}

void RMSNorm(custom::Tensor &inp, int dim, cudaStream_t stream,
             std::optional<custom::Tensor> &residual,
             std::optional<custom::Tensor> &affines) {
  assert(inp.device > -1 && inp.ndim < 5);
  custom::Tensor affine_tensor;
  custom::Tensor residual_tensor;
  if (std::is_same<decltype(affines), std::nullopt_t>::value) {
    affines = custom::ones({inp.shape[inp.ndim - 1]}, inp.dtype, inp.device);
    affines->to(inp.device);
  }
  if (std::is_same<decltype(residual), std::nullopt_t>::value) {
    residual = custom::zeros({inp.shape[inp.ndim - 1]}, inp.dtype, inp.device);
    residual->to(inp.device);
  }
  if (dim < 0) {
    dim += inp.ndim;
  }
  assert(dim >= 0 && dim <= inp.ndim - 1);
  if (inp.dtype == TensorDType::FP32) {
    RMSNorm<float>(inp.get_data<float>(), affines->get_data<float>(),
                   residual->get_data<float>(), dim, inp.ndim, &(inp.shape[0]),
                   &(inp.strides[0]), stream);
  } else if (inp.dtype == TensorDType::BF16) {
    RMSNorm<__nv_bfloat16>(inp.get_data<__nv_bfloat16>(),
                           affines->get_data<__nv_bfloat16>(),
                           residual->get_data<__nv_bfloat16>(), dim, inp.ndim,
                           &(inp.shape[0]), &(inp.strides[0]), stream);
  }
}
