#include "kernel.h"
#include "cute/arch/copy_sm90_desc.hpp"
#include "cutlass/arch/barrier.h"
#include "hopper_softmax.hpp"
#include <cute/layout.hpp>
#include <cute/tensor.hpp>
#include <cutlass/cutlass.h>

template <class TiledCopy>
CUTE_DEVICE auto constexpr reduction_target_n(TiledCopy copy_atom) {}

template <class SMemLayoutA> struct SharedStorage {
  array_aligned<float, cute::cosize_v<SMemLayoutA>, 128> A_arr;

  alignas(16) uint64_t tma_barrier;
};

template <class ProblemShape, class CTATiler, class TiledCopyA,
          class TiledCopyStore, class TA, class AStride, class SMemLayoutA>
inline __global__ void __launch_bounds__(decltype(size(TiledCopyA{}))::value)
    cutlass_rmsnorm_kernel(ProblemShape shape_BD, CTATiler cta_tiler,
                           TiledCopyA tma_copy_a, TiledCopyStore tma_copy_store,
                           TA *A_ptr, AStride dA, SMemLayoutA sA_layout) {

  auto [B, D] = shape_BD;
  auto [bB, bD] = cta_tiler;

  cute::Tensor mA = tma_copy_a.get_tma_tensor(make_shape(bB, bD));

  cute::Tensor gA_d =
      local_tile(mA, make_tile(get<0>(cta_tiler), get<1>(cta_tiler)),
                 make_coord(blockIdx.x, _)); // shape (bB, bD, d_tile)

  using SS = SharedStorage<SMemLayoutA>;
  extern __shared__ char sharedMem[];
  SS &shared_storage = *reinterpret_cast<SS *>(sharedMem);

  cute::Tensor sA =
      make_tensor(make_smem_ptr(shared_storage.A_arr.data()), sA_layout);

  constexpr int transactionBytes =
      cutlass::bits_to_bytes(size(sA) * cutlass::sizeof_bits<TA>::value);
  using copy_barrier = cutlass::arch::ClusterTransactionBarrier;
  copy_barrier::init(&shared_storage.tma_barrier, 1);
  cute::cluster_sync();

  for (int d_tile = 0; d_tile < ceil_div(D, bD); d_tile++) {

    cute::Tensor gA = gA_d(_, _, d_tile);           // shape (bB, bD)
    cute::Tensor tAgA = tma_copy_a.partition_S(gA); // (CPY, CPY_B, CPY_D)
    cute::Tensor tAsA = tma_copy_a.partition_D(gA);

    copy_barrier::arrive_and_expect_tx(&shared_storage.tma_barrier,
                                       transactionBytes);
    copy(tma_copy_a.with(shared_storage.tma_barrier), tAgA, tAsA);
    copy_barrier::wait(&shared_storage.tma_barrier);

    // tma_copy_a will have shape (VALS, COPY_M, COPY_N), so we extract the n
    // part
  }
}

template <typename T>
__global__ void rms_norm_kernel(T *A, float *affines, T *residual,
                                bool is_prenorm, int dim, int ndim,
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
  residual += (cB * BB) * D;
  int row = blockRow + cB * BB;

  for (int i = 0; i < D; i += BD) {
    int col = i + blockCol;
    compute_T tVal =
        (row < B && col < D) // in bounds check
            ? (is_prenorm ? to_compute<T>(A[blockRow * D + col]) +
                                to_compute<T>(residual[blockRow * D + col])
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

        compute_T val = is_prenorm ? to_compute<T>(A[blockRow * D + col] +
                                                   residual[blockRow * D + col])
                                   : to_compute<T>(A[blockRow * D + col]);
        compute_T variance = square_sums[blockRow] / D;
        val = val * rsqrtf(variance + eps); // normalization step using rsqrt
        A[blockRow * D + col] = is_prenorm ? from_compute<T>(val * affine)
                                           : from_compute<T>(val * affine) +
                                                 residual[blockRow * D + col];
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
    compute_T tVal =
        (row < B && col < D) // in bounds check
            ? (is_prenorm ? to_compute<T>(A[blockRow * D + col] +
                                          residual[blockRow * D + col])
                          : to_compute<T>(A[blockRow * D + col]))
            : 0;
    compute_T square = tVal * tVal;
    for (int offset = 1; offset < BD; offset *= 2) {
      square += __shfl_xor_sync(uint32_t(-1), square, offset);
    }
    int blockCol = threadIdx.x % BD; // in the case that D < 32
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
        compute_T val = is_prenorm
                            ? to_compute<T>(A[blockRow * D + col]) +
                                  to_compute<T>(residual[blockRow * D + col])
                            : to_compute<T>(A[blockRow * D + col]);
        compute_T variance = square_sums[blockRow] / D;
        val = val * rsqrtf(variance + eps); // normalization step using rsqrt
        A[blockRow * D + col] =
            is_prenorm ? from_compute<T>(val)
                       : from_compute<T>(val) + residual[blockRow * D + col];
      }
    }
  }
}

template <typename T>
__global__ void
rms_norm_affine_no_residual_kernel(T *A, float *affines, int dim, int ndim,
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
      // if (__isnan(square_sums[blockRow] && blockCol == 0)) {
      //   printf("squares sums is nan, row %d, col %d\n", blockRow, blockCol);
      // }
      compute_T val = to_compute<T>(A[blockRow * D + col]);
      compute_T variance = square_sums[blockRow] / D;
      val = val * rsqrtf(variance + eps);
      A[blockRow * D + col] = from_compute<T>(val);
    }
  }
}

// largely the same to softmax, since these are both normalization kernels
template <typename T>
void RMSNorm(T *inp, float *affines, T *residual, bool is_prenorm,
             bool has_affines, bool has_residual, int dim, int ndim,
             size_t *shape, size_t *strides, float eps, cudaStream_t stream) {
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
      rms_norm_kernel<T><<<grid, block, sMemSize, stream>>>(
          inp, affines, residual, is_prenorm, dim, ndim, shape, strides, BB, BD,
          B, D, eps);
      CUDA_SYNC_DEBUG();
    } else if (has_affines) {
      rms_norm_affine_no_residual_kernel<T><<<grid, block, sMemSize, stream>>>(
          inp, affines, dim, ndim, shape, strides, BB, BD, B, D, eps);
      CUDA_SYNC_DEBUG();
    } else if (has_residual) {
      rms_norm_no_affine_kernel<T><<<grid, block, sMemSize, stream>>>(
          inp, residual, is_prenorm, dim, ndim, shape, strides, BB, BD, B, D,
          eps);
      CUDA_SYNC_DEBUG();
    } else {
      rms_norm_no_affine_no_residual_kernel<T>
          <<<grid, block, sMemSize, stream>>>(inp, dim, ndim, shape, strides,
                                              BB, BD, B, D, eps);
      CUDA_SYNC_DEBUG();
    }
  }
}

void rmsnorm(custom::Tensor &inp, int dim, cudaStream_t stream,
             std::optional<custom::Tensor> &residual,
             std::optional<custom::Tensor> &affines, bool is_prenorm,
             float eps) {
  if (!(inp.device > -1 && inp.ndim < 5)) {
    throw std::runtime_error(
        "rmsnorm.cu: rmsnorm expects a GPU tensor with ndim < 5");
  }
  bool has_affines = affines.has_value();
  bool has_residual = residual.has_value();
  if (dim < 0) {
    dim += inp.ndim;
  }
  if (dim < 0 || dim > inp.ndim - 1) {
    throw std::runtime_error("rmsnorm.cu: rmsnorm dimension out of range");
  }
  if (inp.dtype == TensorDType::FP32) {
    RMSNorm<float>(inp.get_data<float>(),
                   has_affines ? affines->get_data<float>() : nullptr,
                   has_residual ? residual->get_data<float>() : nullptr,
                   is_prenorm, has_affines, has_residual, dim, inp.ndim,
                   &(inp.shape[0]), &(inp.strides[0]), eps, stream);
  } else if (inp.dtype == TensorDType::BF16) {
    RMSNorm<__nv_bfloat16>(inp.get_data<__nv_bfloat16>(),
                           has_affines ? affines->get_data<float>() : nullptr,
                           has_residual ? residual->get_data<__nv_bfloat16>()
                                        : nullptr,
                           is_prenorm, has_affines, has_residual, dim, inp.ndim,
                           &(inp.shape[0]), &(inp.strides[0]), eps, stream);
  } else {
    throw std::runtime_error("rmsnorm.cu: Unsupported dtype for rmsnorm");
  }
  CUDA_CHECK(cudaGetLastError());
}
