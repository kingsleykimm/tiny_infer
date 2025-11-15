#include <optional>

#include "../utils/dtype.h"

#include "kernel.h"
#include <cuda_runtime.h>
#include <cuda_runtime_api.h>

template <typename T>
__global__ void rms_norm_kernel(T *A, T *affines, T *residual, bool is_prenorm,
                                int dim, int ndim, size_t *shape,
                                size_t *strides, size_t BB, size_t BD, size_t B,
                                size_t D, float eps) {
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
    if (is_prenorm) {
      A[blockRow * D + col] += residual[blockRow * D + col];
    }
    compute_T tVal = to_compute<T>(A[blockRow * D + col]);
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

      if (!is_prenorm) {
        A[blockRow * D + col] =
            from_compute<T>(val * affine) + residual[blockRow * D + col];
      } else {
        A[blockRow * D + col] = from_compute<T>(val * affine);
      }
    }
  }
}

template <typename T>
__global__ void rms_norm_no_affine_kernel(T *A, T *residual, bool is_prenorm,
                                          int dim, int ndim, size_t *shape,
                                          size_t *strides, size_t BB, size_t BD,
                                          size_t B, size_t D, float eps) {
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
    if (is_prenorm) {
      A[blockRow * D + col] += residual[blockRow * D + col];
    }
    compute_T tVal = to_compute<T>(A[blockRow * D + col]);
    compute_T square = tVal * tVal;
    for (int offset = BD >> 1; offset > 0; offset >>= 1) {
      int lane = threadIdx.x % warpSize;
      int col_lanes = __ballot_sync(0xffffffff, lane < BD);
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
      val = val / (sqrtf(square_sums[blockRow] / D + eps));
      if (!is_prenorm) {
        A[blockRow * D + col] =
            from_compute<T>(val) + residual[blockRow * D + col];
      } else {
        A[blockRow * D + col] = from_compute<T>(val);
      }
    }
  }
}

template <typename T>
__global__ void
rms_norm_affine_no_residual_kernel(T *A, T *affines, int dim, int ndim,
                                   size_t *shape, size_t *strides, size_t BB,
                                   size_t BD, size_t B, size_t D, float eps) {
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
  int row = blockRow + cB * BB;

  for (int i = 0; i < D; i += BD) {
    int col = i + blockCol;
    compute_T tVal =
        (row < B && col < D) ? to_compute<T>(A[blockRow * D + col]) : 0;
    compute_T square = tVal * tVal;
    for (int offset = BD >> 1; offset > 0; offset >>= 1) {
      int lane = threadIdx.x % warpSize;
      int col_lanes = __ballot_sync(0xffffffff, lane < BD);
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
      A[blockRow * D + col] = from_compute<T>(val * affine);
    }
  }
}

template <typename T>
__global__ void
rms_norm_no_affine_no_residual_kernel(T *A, int dim, int ndim, size_t *shape,
                                      size_t *strides, size_t BB, size_t BD,
                                      size_t B, size_t D, float eps) {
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
  int row = blockRow + cB * BB;

  for (int i = 0; i < D; i += BD) {
    int col = i + blockCol;
    compute_T tVal =
        (row < B && col < D) ? to_compute<T>(A[blockRow * D + col]) : 0;
    compute_T square = tVal * tVal;
    for (int offset = BD >> 1; offset > 0; offset >>= 1) {
      int lane = threadIdx.x % warpSize;
      int col_lanes = __ballot_sync(0xffffffff, lane < BD);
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
      val = val / (sqrtf(square_sums[blockRow] / D + eps));
      A[blockRow * D + col] = from_compute<T>(val);
    }
  }
}

// largely the same to softmax, since these are both normalization kernels
template <typename T>
void RMSNorm(T *inp, T *affines, T *residual, bool is_prenorm, bool has_affines,
             bool has_residual, int dim, int ndim, size_t *shape,
             size_t *strides, float eps, cudaStream_t stream) {
  NvtxRange range("RMSNorm");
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

    if (has_affines && has_residual) {
      rms_norm_kernel<T><<<grid, block, sMemSize, stream>>>(
          inp, affines, residual, is_prenorm, dim, ndim, shape, strides, BB, BD,
          B, D, eps);
    } else if (has_affines) {
      rms_norm_affine_no_residual_kernel<T><<<grid, block, sMemSize, stream>>>(
          inp, affines, dim, ndim, shape, strides, BB, BD, B, D, eps);
    } else if (has_residual) {
      rms_norm_no_affine_kernel<T><<<grid, block, sMemSize, stream>>>(
          inp, residual, is_prenorm, dim, ndim, shape, strides, BB, BD, B, D,
          eps);
    } else {
      rms_norm_no_affine_no_residual_kernel<T>
          <<<grid, block, sMemSize, stream>>>(inp, dim, ndim, shape, strides,
                                              BB, BD, B, D, eps);
    }
    // CUDA_CHECK(cudaGetLastError());
    // CUDA_CHECK(cudaDeviceSynchronize());
  }
}

void rmsnorm(custom::Tensor &inp, int dim, cudaStream_t stream,
             std::optional<custom::Tensor> &residual,
             std::optional<custom::Tensor> &affines, bool is_prenorm,
             float eps) {
  assert(inp.device > -1 && inp.ndim < 5);
  custom::Tensor affine_tensor;
  custom::Tensor residual_tensor;
  bool has_affines = affines.has_value();
  bool has_residual = residual.has_value();
  if (dim < 0) {
    dim += inp.ndim;
  }
  assert(dim >= 0 && dim <= inp.ndim - 1);
  if (inp.dtype == TensorDType::FP32) {
    RMSNorm<float>(inp.get_data<float>(),
                   has_affines ? affines->get_data<float>() : nullptr,
                   has_residual ? residual->get_data<float>() : nullptr,
                   is_prenorm, has_affines, has_residual, dim, inp.ndim,
                   &(inp.shape[0]), &(inp.strides[0]), eps, stream);
  } else if (inp.dtype == TensorDType::BF16) {
    RMSNorm<__nv_bfloat16>(
        inp.get_data<__nv_bfloat16>(),
        has_affines ? affines->get_data<__nv_bfloat16>() : nullptr,
        has_residual ? residual->get_data<__nv_bfloat16>() : nullptr,
        is_prenorm, has_affines, has_residual, dim, inp.ndim, &(inp.shape[0]),
        &(inp.strides[0]), eps, stream);
  }
}
