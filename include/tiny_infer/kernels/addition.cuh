#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <tiny_infer/utils/error.hpp>
#include <tiny_infer/utils/tensor.h>
#include <tiny_infer/utils/utils.h>

namespace tiny_infer {
namespace kernels {
namespace addition_impl {

// Float32 kernel
__global__ void add_kernel(float *A, float *B, float *C, int N) {
  if (N % 4 == 0) {
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (idx + 4 <= N) {
      float4 *a = reinterpret_cast<float4 *>(A + idx);
      float4 *b = reinterpret_cast<float4 *>(B + idx);
      float4 *c = reinterpret_cast<float4 *>(C + idx);
      c->x = a->x + b->x;
      c->y = a->y + b->y;
      c->z = a->z + b->z;
      c->w = a->w + b->w;
    }
  } else if (N % 2 == 0) {
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (idx + 2 <= N) {
      float2 *a = reinterpret_cast<float2 *>(A + idx);
      float2 *b = reinterpret_cast<float2 *>(B + idx);
      float2 *c = reinterpret_cast<float2 *>(C + idx);
      c->x = a->x + b->x;
      c->y = a->y + b->y;
    }
  }
}

// 16-bit template kernel (bfloat16/half)
template <typename T> __global__ void add_kernel_16(T *A, T *B, T *C, int N) {
  if (N % 8 == 0) {
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (idx + 8 <= N) {
      int4 *a = reinterpret_cast<int4 *>(A + idx);
      int4 *b = reinterpret_cast<int4 *>(B + idx);
      int4 *c = reinterpret_cast<int4 *>(C + idx);
      __nv_bfloat162 *cast_a = reinterpret_cast<__nv_bfloat162 *>(a);
      __nv_bfloat162 *cast_b = reinterpret_cast<__nv_bfloat162 *>(b);
      __nv_bfloat162 *cast_c = reinterpret_cast<__nv_bfloat162 *>(c);
      cast_c[0] = __hadd2(cast_a[0], cast_b[0]);
      cast_c[1] = __hadd2(cast_a[1], cast_b[1]);
      cast_c[2] = __hadd2(cast_a[2], cast_b[2]);
      cast_c[3] = __hadd2(cast_a[3], cast_b[3]);
    }
  } else if (N % 4 == 0) {
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (idx + 4 <= N) {
      int2 *a = reinterpret_cast<int2 *>(A + idx);
      int2 *b = reinterpret_cast<int2 *>(B + idx);
      int2 *c = reinterpret_cast<int2 *>(C + idx);
      __nv_bfloat162 *cast_a = reinterpret_cast<__nv_bfloat162 *>(a);
      __nv_bfloat162 *cast_b = reinterpret_cast<__nv_bfloat162 *>(b);
      __nv_bfloat162 *cast_c = reinterpret_cast<__nv_bfloat162 *>(c);
      cast_c[0] = __hadd2(cast_a[0], cast_b[0]);
      cast_c[1] = __hadd2(cast_a[1], cast_b[1]);
    }
  } else if (N % 2 == 0) {
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    __nv_bfloat162 *cast_a = reinterpret_cast<__nv_bfloat162 *>(A + idx);
    __nv_bfloat162 *cast_b = reinterpret_cast<__nv_bfloat162 *>(B + idx);
    __nv_bfloat162 *cast_c = reinterpret_cast<__nv_bfloat162 *>(C + idx);
    cast_c[0] = __hadd2(cast_a[0], cast_b[0]);
  }
}

// Launcher functions
inline void add_kernel_f32(float *A, float *B, float *C, int N, dim3 grid, dim3 block, cudaStream_t stream) {
  add_kernel<<<grid, block, 0, stream>>>(A, B, C, N);
}

template <typename T>
inline void add_kernel_16bit(T *A, T *B, T *C, int N, dim3 grid, dim3 block, cudaStream_t stream) {
  add_kernel_16<T><<<grid, block, 0, stream>>>(A, B, C, N);
}

// Unified API
inline void add(custom::Tensor &A, custom::Tensor &B, custom::Tensor &C, cudaStream_t stream) {
  NvtxRange range("add");
  HOST_ASSERT(A.nelem() == B.nelem() && A.nelem() == C.nelem(),
              "addition.cu: A, B, C must have the same number of elements");
  HOST_ASSERT(A.nelem() % 2 == 0, "addition.cu: A.nelem() must be divisible by 2");

  dim3 block(1024);
  dim3 grid;

  if (A.dtype == TensorDType::FP32) {
    if (A.nelem() % 4 == 0) {
      grid = dim3(((A.nelem() / 4) + 1024 - 1) / 1024);
    } else if (A.nelem() % 2 == 0) {
      grid = dim3(((A.nelem() / 2) + 1024 - 1) / 1024);
    }
    add_kernel_f32(A.get_data<float>(), B.get_data<float>(), C.get_data<float>(), A.nelem(), grid, block, stream);
    CUDA_SYNC_DEBUG();
  } else if (A.dtype == TensorDType::FP16) {
    if (A.nelem() % 8 == 0) {
      grid = dim3(((A.nelem() / 8) + 1024 - 1) / 1024);
    } else if (A.nelem() % 4 == 0) {
      grid = dim3(((A.nelem() / 4) + 1024 - 1) / 1024);
    } else if (A.nelem() % 2 == 0) {
      grid = dim3(((A.nelem() / 2) + 1024 - 1) / 1024);
    }
    add_kernel_16bit<__half>(A.get_data<__half>(), B.get_data<__half>(), C.get_data<__half>(), A.nelem(), grid, block,
                             stream);
    CUDA_SYNC_DEBUG();
  } else if (A.dtype == TensorDType::BF16) {
    if (A.nelem() % 8 == 0) {
      grid = dim3(((A.nelem() / 8) + 1024 - 1) / 1024);
    } else if (A.nelem() % 4 == 0) {
      grid = dim3(((A.nelem() / 4) + 1024 - 1) / 1024);
    } else if (A.nelem() % 2 == 0) {
      grid = dim3(((A.nelem() / 2) + 1024 - 1) / 1024);
    }
    add_kernel_16bit<__nv_bfloat16>(A.get_data<__nv_bfloat16>(), B.get_data<__nv_bfloat16>(),
                                    C.get_data<__nv_bfloat16>(), A.nelem(), grid, block, stream);
    CUDA_SYNC_DEBUG();
  } else {
    HOST_ERROR("addition.cu: Unsupported data type");
  }
}

}  // namespace addition
}  // namespace kernels
}  // namespace tiny_infer
