#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cute/pointer.hpp>
#include <cute/stride.hpp>
#include <cute/swizzle.hpp>
#include <cute/tensor.hpp>
#include <cutlass/cutlass.h>
#include <tiny_infer/kernels/common/common.hpp>
#include <tiny_infer/kernels/common/sm90_utils.cuh>
#include <tiny_infer/utils/dtype.h>
#include <tiny_infer/utils/error.hpp>
#include <tiny_infer/utils/utils.h>
#include <vector>
#define MAX_DIM 5

using namespace cute;
using namespace cutlass;

namespace tiny_infer {
namespace kernels {
namespace layout_impl {

// incomplete
template <class TA, class ProblemShape, class CTA_Tiler, class TMACopy, class TMAStore>
__global__ void __launch_bounds__(decltype(size<0, 2>(CTA_Tiler{}))::value)
    cutlass_permute(ProblemShape p_shape, CTA_Tiler cta_tiler, TA *in_ptr, TA *out_ptr, TMACopy a_copy,
                    TMAStore a_store, int dim1, int dim2) {

  // strategy - load in fastest dimension with chunks of size<0>, size<1> of
  // cta_tiler, and thne we can transpose according to the blockIdx.x,
  // blockIdx.y, where we load into the flipped dimensions for the tma store
  // through another indexing

  auto [batch_size, seq_len, num_heads, head_dim] = p_shape;
  auto [bM, bN] = cta_tiler;

  cute::Layout mIn_layout = cute::compact_row_major(make_shape(batch_size, seq_len, num_heads, head_dim));
  cute::Tensor mIn = make_tensor(make_gmem_ptr(in_ptr), mIn_layout);
  cute::Tensor mOut = make_tensor(make_gmem_ptr(out_ptr),
                                  cute::compact_row_major(make_shape(batch_size, num_heads, seq_len, head_dim)));
}
// the transpose method here is defined specifically for the attention mechanism
// and is not general perform 2d transpose of head_dim and seq_len

// transpose on matrix of size (seq_len, num_heads) -> (num_heads, seq_len)
template <typename T>
__global__ void permute_kernel(T *inp, T *out, int dim1, int dim2, size_t *strides, size_t *new_strides, size_t *shape,
                               size_t nelem, int B1, int B2) {
  int batch_ind = blockIdx.z;
  int dim_1_ind = blockIdx.y;
  int dim_2_ind = blockIdx.x;
  // if (dim_1_ind * B1 >= shape[dim1] || dim_2_ind * B2 >= shape[dim2])
  //   return;
  size_t inp_offset = batch_ind * strides[0] + B1 * dim_1_ind * strides[dim1] + B2 * dim_2_ind * strides[dim2];
  inp += inp_offset;
  size_t out_offset =
      batch_ind * new_strides[0] + B2 * dim_2_ind * new_strides[dim1] + B1 * dim_1_ind * new_strides[dim2];
  out += out_offset;

  // each thread in the grid does a vectorized load of four bytes into the sMem
  extern __shared__ char sMem_raw[];
  T *sMem = reinterpret_cast<T *>(sMem_raw);
  // each thread loads contiguous block of D
  for (int b1 = 0; b1 < B1; ++b1) {
    for (int b2 = 0; b2 < B2; ++b2) {
      if (dim_1_ind * B1 + b1 >= shape[dim1] || dim_2_ind * B2 + b2 >= shape[dim2])
        continue;
      size_t global_idx = inp_offset + b1 * strides[dim1] + b2 * strides[dim2] + threadIdx.x;
      if (global_idx < nelem) {
        sMem[threadIdx.x] = inp[b1 * strides[dim1] + b2 * strides[dim2] + threadIdx.x];
      }
      __syncthreads();
      size_t global_out_idx = out_offset + b2 * new_strides[dim1] + b1 * new_strides[dim2] + threadIdx.x;
      if (global_out_idx < nelem) {
        out[b2 * new_strides[dim1] + b1 * new_strides[dim2] + threadIdx.x] = sMem[threadIdx.x];
      }
      __syncthreads();
    }
  }
}

// transpose will be used when reshaping from (B, S, D) -> (B, S, H, D_h) -> (B,
// H, S, D)
template <typename T>
void permute(T *inp, T *out, int dim1, int dim2, size_t *strides, size_t *new_strides, size_t *shape, int ndim,
             size_t nelem, cudaStream_t stream) {
  NvtxRange range("permute");
  HOST_ASSERT(shape[ndim - 1] <= 1024, "transpose.cu: permute requires the last dimension to be <= 1024");
  // temporary allocation of strides
  size_t *d_strides = nullptr;
  size_t *d_new_strides = nullptr;
  size_t *d_shape = nullptr;
  CUDA_CHECK(cudaMallocAsync(&d_strides, ndim * sizeof(size_t), stream));
  CUDA_CHECK(cudaMallocAsync(&d_new_strides, ndim * sizeof(size_t), stream));
  CUDA_CHECK(cudaMallocAsync(&d_shape, ndim * sizeof(size_t), stream));
  CUDA_CHECK(cudaMemcpyAsync(d_strides, strides, ndim * sizeof(size_t), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_new_strides, new_strides, ndim * sizeof(size_t), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaMemcpyAsync(d_shape, shape, ndim * sizeof(size_t), cudaMemcpyHostToDevice, stream));
  int B2 = std::min((size_t)2, shape[dim2]); // each thread will fetch 4
  int B1 = std::min((size_t)2, shape[dim1]);
  dim3 block(shape[ndim - 1]);
  // shape[dim1] is the sequence length, shape[dim2] is the number of heads
  dim3 grid((shape[dim2] + B2 - 1) / B2, (shape[dim1] + B1 - 1) / B1, shape[0]);
  size_t sMemsize = sizeof(T) * block.x;
  permute_kernel<T>
      <<<grid, block, sMemsize, stream>>>(inp, out, dim1, dim2, d_strides, d_new_strides, d_shape, nelem, B1, B2);
  CUDA_SYNC_DEBUG();
  CUDA_CHECK(cudaGetLastError());
  // CUDA_CHECK(cudaDeviceSynchronize());
  CUDA_CHECK(cudaFreeAsync(d_strides, stream));
  CUDA_CHECK(cudaFreeAsync(d_new_strides, stream));
  CUDA_CHECK(cudaFreeAsync(d_shape, stream));
}

inline void permute(at::Tensor &inp, at::Tensor &out, int dim1, int dim2, cudaStream_t stream) {
  HOST_ASSERT(dtype_of(inp) == dtype_of(out), "transpose.cu: permute requires the input and output to have the same dtype");
  std::vector<size_t> strides(static_cast<size_t>(inp.dim()));
  std::vector<size_t> out_strides(static_cast<size_t>(out.dim()));
  std::vector<size_t> shape(static_cast<size_t>(inp.dim()));
  for (int i = 0; i < inp.dim(); ++i) {
    strides[static_cast<size_t>(i)] = static_cast<size_t>(inp.stride(i));
    out_strides[static_cast<size_t>(i)] = static_cast<size_t>(out.stride(i));
    shape[static_cast<size_t>(i)] = static_cast<size_t>(inp.size(i));
  }
  if (dtype_of(inp) == c10::ScalarType::Float) {
    permute<float>(inp.data_ptr<float>(), out.data_ptr<float>(), dim1, dim2, strides.data(), out_strides.data(), shape.data(),
                   inp.dim(), inp.numel(), stream);
  } else if (dtype_of(inp) == c10::ScalarType::BFloat16) {
    permute<__nv_bfloat16>(inp.data_ptr<__nv_bfloat16>(), out.data_ptr<__nv_bfloat16>(), dim1, dim2, strides.data(),
                           out_strides.data(), shape.data(), inp.dim(), inp.numel(), stream);
  }
}

/*
For a given K-major SF tensor with shape (..., MN, K) we want to keep the shape (..., aligned MN, K),
aligned with the tma load/store requirements. The gridDimY will go over the ... dimensions, and the
gridDimX dimension will go over the

*/

}  // namespace layout_impl
}  // namespace kernels
}  // namespace tiny_infer
