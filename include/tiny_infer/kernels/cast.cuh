#pragma once
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <tiny_infer/utils/device.hpp>
#include <tiny_infer/utils/tensor.h>

namespace tiny_infer {
namespace kernels {
namespace cast_impl {

// BF16 to F32
__global__ inline void cast_kernel_bf16_f32(__nv_bfloat16 *inp, float *out, size_t n) {
  size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  size_t stride = blockDim.x * gridDim.x;

  while (idx < n) {
    out[idx] = __bfloat162float(inp[idx]);
    idx += stride;
  }
}

// F32 to BF16
__global__ inline void cast_kernel_f32_bf16(float *inp, __nv_bfloat16 *out, size_t n) {
  size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
  size_t stride = blockDim.x * gridDim.x;
  while (idx < n) {
    out[idx] = __float2bfloat16(inp[idx]);
    idx += stride;
  }
}

// BF16 to FP8 with block scaling
__global__ inline void cast_bf16_to_e4m3_blkscaled_128_kernel(__nv_bfloat16 *inp, __nv_fp8_e4m3 *out, float *scale,
                                                              size_t nelem, int quant_block_size, float fp8_e4m3_max) {
  extern __shared__ float sMem[];
  float *block_max = sMem;

  int tid = threadIdx.x;
  int in_quant_block_idx = tid % quant_block_size;
  int num_warps = blockDim.x / warpSize;
  int inWarpIdx = tid & 0x1f;
  int warpIdx = tid / warpSize;
  size_t grid_stride = static_cast<size_t>(blockDim.x) * gridDim.x;
  size_t global_ind = static_cast<size_t>(blockIdx.x) * blockDim.x + tid;

  while (global_ind < nelem) {
    if (tid < num_warps) {
      block_max[tid] = -INFINITY;
    }
    __syncthreads();

    __nv_bfloat16 val = inp[global_ind];
    __nv_bfloat16 warpMax = val;
    for (int i = 1; i < warpSize; i *= 2) {
      __nv_bfloat16 shfl_val = __shfl_xor_sync(uint32_t(-1), warpMax, i);
      if (warpMax < shfl_val)
        warpMax = shfl_val;
    }

    if (inWarpIdx == 0) {
      block_max[warpIdx] = __bfloat162float(warpMax);
    }
    __syncthreads();

    if (in_quant_block_idx == 0) {
      int start_warp_idx = warpIdx;
      int end_warp_idx = warpIdx + quant_block_size / warpSize;
      __nv_bfloat16 blockMax = -INFINITY;
      for (int warp_idx = start_warp_idx; warp_idx < end_warp_idx; warp_idx++) {
        blockMax = max(blockMax, block_max[warp_idx]);
      }
      for (int warp_idx = start_warp_idx; warp_idx < end_warp_idx; warp_idx++) {
        block_max[warp_idx] = blockMax;
      }
    }
    __syncthreads();

    float block_max_val = block_max[warpIdx];
    float S = block_max_val / fp8_e4m3_max;
    out[global_ind] = __nv_fp8_e4m3(__bfloat162float(val) / S);

    size_t global_quant_block_idx = global_ind / quant_block_size;
    if (in_quant_block_idx == 0) {
      scale[global_quant_block_idx] = S;
    }
    global_ind += grid_stride;
  }
}

// Launcher functions
inline void cast_bf16_to_f32(const __nv_bfloat16 *inp, float *out, size_t n, dim3 grid, dim3 block,
                             cudaStream_t stream) {
  cast_kernel_bf16_f32<<<grid, block, 0, stream>>>(const_cast<__nv_bfloat16 *>(inp), out, n);
}

inline void cast_f32_to_bf16(const float *inp, __nv_bfloat16 *out, size_t n, dim3 grid, dim3 block,
                             cudaStream_t stream) {
  cast_kernel_f32_bf16<<<grid, block, 0, stream>>>(const_cast<float *>(inp), out, n);
}

inline void cast_bf16_to_fp8_blkscaled(const __nv_bfloat16 *inp, __nv_fp8_e4m3 *out, float *scale, size_t nelem,
                                       int quant_block_size, float fp8_e4m3_max, dim3 grid, dim3 block,
                                       size_t smem_size, cudaStream_t stream) {
  cast_bf16_to_e4m3_blkscaled_128_kernel<<<grid, block, smem_size, stream>>>(
      const_cast<__nv_bfloat16 *>(inp), out, scale, nelem, quant_block_size, fp8_e4m3_max);
}

inline void cast_(custom::Tensor &inp, custom::Tensor &out, std::optional<custom::Tensor> &scale, cudaStream_t stream) {
  NvtxRange range("cast");
  if (inp.dtype == out.dtype) {
    printf("inp and out are the same dtype\n");
    out = std::move(inp);
    return;
  }
  HOST_ASSERT(inp.ndim == out.ndim, "cast.cu: cast input and output must have matching dimensions");
  for (int i = 0; i < inp.ndim; ++i) {
    HOST_ASSERT(inp.shape[i] == out.shape[i], "cast.cu: cast input and output must have matching sizes");
  }

  const int block_size = 128;
  size_t nelem = inp.nelem();

  // Get number of SMs for grid limiting
  int num_sms = device_prop->get_num_sms();
  int maxThreadsPerSM = device_prop->get_prop()->maxThreadsPerMultiProcessor;

  // Calculate grid size, capped to avoid launching too many blocks
  int max_blocks = num_sms * maxThreadsPerSM / block_size; // 512
  int needed_blocks = (nelem + block_size - 1) / block_size;
  int grid_size = (needed_blocks > max_blocks) ? max_blocks : needed_blocks;

  dim3 grid(grid_size);
  dim3 block(block_size);

  if (inp.dtype == TensorDType::BF16 && out.dtype == TensorDType::FP32) {
    cast_bf16_to_f32(inp.get_data<__nv_bfloat16>(), out.get_data<float>(), nelem, grid, block, stream);
    CUDA_SYNC_DEBUG();
  } else if (inp.dtype == TensorDType::FP32 && out.dtype == TensorDType::BF16) {
    cast_f32_to_bf16(inp.get_data<float>(), out.get_data<__nv_bfloat16>(), nelem, grid, block, stream);
    CUDA_SYNC_DEBUG();
  } else if (inp.dtype == TensorDType::BF16 && out.dtype == TensorDType::FP8) {
    HOST_ASSERT(scale.has_value(), "cast.cu, bf16 to fp8 requires an additional scale tensor to be passed in");
    HOST_ASSERT(scale->dtype == TensorDType::FP32, "cast.cu: scale tensor for fp8 must be fp32");
    float e4m3_max = get_finfo_from_TDType(TensorDType::FP8).max;
    int quant_block_size = 128;
    size_t smem_size = sizeof(float) * block.x / 32;
    cast_bf16_to_fp8_blkscaled(inp.get_data<__nv_bfloat16>(), out.get_data<__nv_fp8_e4m3>(), scale->get_data<float>(),
                               nelem, quant_block_size, e4m3_max, grid, block, smem_size, stream);
    CUDA_SYNC_DEBUG();
  } else {
    printf("inp dtype: %d, out dtype: %d\n", static_cast<int>(inp.dtype), static_cast<int>(out.dtype));
    HOST_ERROR("cast.cu: Unsupported cast operation");
  }
  CUDA_CHECK(cudaGetLastError());
}

} // namespace cast_impl_impl
} // namespace kernels
} // namespace tiny_infer
