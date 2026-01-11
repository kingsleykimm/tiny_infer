#pragma once
#include <tiny_infer/kernels/hopper_softmax.hpp>
#include <tiny_infer/utils/dtype.h>
#include <tiny_infer/utils/error.hpp>
#include <tiny_infer/utils/tensor.h>
#include <tiny_infer/utils/utils.h>

#include <algorithm>
#include <cstddef>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cute/arch/copy_sm90_desc.hpp>
#include <cute/container/array_aligned.hpp>
#include <cute/layout.hpp>
#include <cutlass/arch/barrier.h>

template <class SMemLayoutA> struct RMSNormSharedStorage {
  cute::array_aligned<float, cute::cosize_v<SMemLayoutA>, 128> A_arr;
  alignas(16) uint64_t tma_barrier;
};

template <typename T>
__global__ inline void rms_norm_kernel(T *A, float *affines, T *residual, bool is_prenorm, int dim, int ndim,
                                       size_t *shape, size_t *strides, size_t BB, size_t BD, size_t B, size_t D,
                                       float eps) {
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
        (row < B && col < D)
            ? (is_prenorm ? to_compute<T>(A[blockRow * D + col]) + to_compute<T>(residual[blockRow * D + col])
                          : to_compute<T>(A[blockRow * D + col]))
            : 0;
    compute_T square = tVal * tVal;
    for (int offset = 1; offset < BD; offset *= 2) {
      square += __shfl_xor_sync(uint32_t(-1), square, offset);
    }
    int blockCol = threadIdx.x % BD;
    if (blockCol == 0) {
      square_sums[blockRow] += square;
    }
    __syncwarp(uint32_t(-1));
  }
  __syncthreads();

  if (row < B) {
    for (int i = 0; i < D; i += BD) {
      int col = i + blockCol;
      if (col < D) {
        compute_T affine = affines[col];
        compute_T val = is_prenorm ? to_compute<T>(A[blockRow * D + col] + residual[blockRow * D + col])
                                   : to_compute<T>(A[blockRow * D + col]);
        compute_T variance = square_sums[blockRow] / D;
        val = val * rsqrtf(variance + eps);
        A[blockRow * D + col] =
            is_prenorm ? from_compute<T>(val * affine) : from_compute<T>(val * affine) + residual[blockRow * D + col];
      }
    }
  }
}

template <typename T>
__global__ inline void rms_norm_no_affine_kernel(T *A, T *residual, bool is_prenorm, int dim, int ndim, size_t *shape,
                                                 size_t *strides, size_t BB, size_t BD, size_t B, size_t D, float eps) {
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
    compute_T tVal = (row < B && col < D)
                         ? (is_prenorm ? to_compute<T>(A[blockRow * D + col] + residual[blockRow * D + col])
                                       : to_compute<T>(A[blockRow * D + col]))
                         : 0;
    compute_T square = tVal * tVal;
    for (int offset = 1; offset < BD; offset *= 2) {
      square += __shfl_xor_sync(uint32_t(-1), square, offset);
    }
    int blockCol = threadIdx.x % BD;
    if (blockCol == 0) {
      square_sums[blockRow] += square;
    }
    __syncwarp(uint32_t(-1));
  }
  __syncthreads();

  if (row < B) {
    for (int i = 0; i < D; i += BD) {
      int col = i + blockCol;
      if (col < D) {
        compute_T val = is_prenorm ? to_compute<T>(A[blockRow * D + col]) + to_compute<T>(residual[blockRow * D + col])
                                   : to_compute<T>(A[blockRow * D + col]);
        compute_T variance = square_sums[blockRow] / D;
        val = val * rsqrtf(variance + eps);
        A[blockRow * D + col] = is_prenorm ? from_compute<T>(val) : from_compute<T>(val) + residual[blockRow * D + col];
      }
    }
  }
}

template <typename T>
__global__ inline void rms_norm_affine_no_residual_kernel(T *A, float *affines, int dim, int ndim, size_t *shape,
                                                          size_t *strides, size_t BB, size_t BD, size_t B, size_t D,
                                                          float eps) {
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
    compute_T tVal = (row < B && col < D) ? to_compute<T>(A[blockRow * D + col]) : 0;
    compute_T square = tVal * tVal;
    for (int offset = 1; offset < BD; offset *= 2) {
      square += __shfl_xor_sync(uint32_t(-1), square, offset);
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
      compute_T affine = affines[col];
      compute_T variance = square_sums[blockRow] / D;
      val = val * rsqrtf(variance + eps);
      A[blockRow * D + col] = from_compute<T>(val * affine);
    }
  }
}

template <typename T>
__global__ inline void rms_norm_no_affine_no_residual_kernel(T *A, int dim, int ndim, size_t *shape, size_t *strides,
                                                             size_t BB, size_t BD, size_t B, size_t D, float eps) {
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
    compute_T tVal = (row < B && col < D) ? to_compute<T>(A[blockRow * D + col]) : 0;
    compute_T square = tVal * tVal;
    for (int offset = 1; offset < BD; offset *= 2) {
      square += __shfl_xor_sync(uint32_t(-1), square, offset);
    }
    if (blockCol == 0) {
      square_sums[blockRow] += square;
    }
    __syncwarp(uint32_t(-1));
  }
  __syncthreads();

  for (int i = 0; i < D; i += BD) {
    int col = i + blockCol;
    if (row < B && col < D) {
      compute_T val = to_compute<T>(A[blockRow * D + col]);
      compute_T variance = square_sums[blockRow] / D;
      val = val * rsqrtf(variance + eps);
      A[blockRow * D + col] = from_compute<T>(val);
    }
  }
}

template <typename T>
inline void RMSNorm_impl(T *inp, float *affines, T *residual, bool is_prenorm, bool has_affines, bool has_residual,
                         int dim, int ndim, size_t *shape, size_t *strides, float eps, cudaStream_t stream) {
  NvtxRange range("RMSNorm");
  if (dim == ndim - 1) {
    size_t B = 1;
    for (int i = 0; i < ndim - 1; i++) {
      B *= shape[i];
    }
    const size_t D = shape[ndim - 1];
    int BB = 1;
    if (B > 2)
      BB = 2;
    if (B > 4)
      BB = 4;
    if (B > 8)
      BB = 8;
    if (B > 16)
      BB = 16;
    if (B > 32)
      BB = 32;
    const int BD = std::min(D, (size_t)32);

    size_t sMemSize = sizeof(compute_t_t<T>) * BB;
    dim3 block(BB * BD);
    dim3 grid((B + BB - 1) / BB);

    if (has_affines && has_residual) {
      rms_norm_kernel<T><<<grid, block, sMemSize, stream>>>(inp, affines, residual, is_prenorm, dim, ndim, shape,
                                                            strides, BB, BD, B, D, eps);
      CUDA_SYNC_DEBUG();
    } else if (has_affines) {
      rms_norm_affine_no_residual_kernel<T>
          <<<grid, block, sMemSize, stream>>>(inp, affines, dim, ndim, shape, strides, BB, BD, B, D, eps);
      CUDA_SYNC_DEBUG();
    } else if (has_residual) {
      rms_norm_no_affine_kernel<T>
          <<<grid, block, sMemSize, stream>>>(inp, residual, is_prenorm, dim, ndim, shape, strides, BB, BD, B, D, eps);
      CUDA_SYNC_DEBUG();
    } else {
      rms_norm_no_affine_no_residual_kernel<T>
          <<<grid, block, sMemSize, stream>>>(inp, dim, ndim, shape, strides, BB, BD, B, D, eps);
      CUDA_SYNC_DEBUG();
    }
  }
}

inline void rmsnorm(custom::Tensor &inp, int dim, cudaStream_t stream, std::optional<custom::Tensor> &residual,
                    std::optional<custom::Tensor> &affines, bool is_prenorm, float eps) {
  HOST_ASSERT(inp.device > -1 && inp.ndim < 5, "rmsnorm.cu: rmsnorm expects a GPU tensor with ndim < 5");
  bool has_affines = affines.has_value();
  bool has_residual = residual.has_value();
  if (dim < 0) {
    dim += inp.ndim;
  }
  HOST_ASSERT(dim >= 0 && dim <= inp.ndim - 1, "rmsnorm.cu: rmsnorm dimension out of range");

  if (inp.dtype == TensorDType::FP32) {
    RMSNorm_impl<float>(inp.get_data<float>(), has_affines ? affines->get_data<float>() : nullptr,
                        has_residual ? residual->get_data<float>() : nullptr, is_prenorm, has_affines, has_residual,
                        dim, inp.ndim, &(inp.shape[0]), &(inp.strides[0]), eps, stream);
  } else if (inp.dtype == TensorDType::BF16) {
    RMSNorm_impl<__nv_bfloat16>(inp.get_data<__nv_bfloat16>(), has_affines ? affines->get_data<float>() : nullptr,
                                has_residual ? residual->get_data<__nv_bfloat16>() : nullptr, is_prenorm, has_affines,
                                has_residual, dim, inp.ndim, &(inp.shape[0]), &(inp.strides[0]), eps, stream);
  } else {
    HOST_ERROR("rmsnorm.cu: Unsupported dtype for rmsnorm");
  }
  CUDA_CHECK(cudaGetLastError());
}
