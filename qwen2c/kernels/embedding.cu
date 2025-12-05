#include "kernel.h"
#include <cuda_runtime.h>
#include <stdexcept>
#include <vector>

template <typename TO, typename TW>
__global__ void embed_tokens_kernel(const uint32_t *tokens, TO *output,
                                    const TW *weights, size_t problem_size,
                                    size_t hidden_dim) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < problem_size) {
    output += idx * hidden_dim;
    weights += tokens[idx] * hidden_dim;
    if (sizeof(TO) == 2) {
      if (hidden_dim % 8 == 0) { // we can use float4 loads
        for (int i = 0; i < (int)hidden_dim; i += 8) {
          const float4 *w_f4 = reinterpret_cast<const float4 *>(weights + i);
          float4 *o_f4 = reinterpret_cast<float4 *>(output + i);
          o_f4->x = w_f4->x;
          o_f4->y = w_f4->y;
          o_f4->z = w_f4->z;
          o_f4->w = w_f4->w;
        }
      } else if (hidden_dim % 4 == 0) {
        for (size_t i = 0; i < hidden_dim; i += 4) {
          const float2 *w_f2 = reinterpret_cast<const float2 *>(weights + i);
          float2 *o_f2 = reinterpret_cast<float2 *>(output + i);
          o_f2->x = w_f2->x;
          o_f2->y = w_f2->y;
        }
      } else {
        for (size_t i = 0; i < hidden_dim; i++) {
          output[i] = weights[i];
        }
      }
    }
  } else if (sizeof(TO) == 4) {
    if (hidden_dim % 4 == 0) { // we can use float4 loads
      for (size_t i = 0; i < hidden_dim; i += 4) {
        const float4 *w_f4 = reinterpret_cast<const float4 *>(weights + i);
        float4 *o_f4 = reinterpret_cast<float4 *>(output + i);
        o_f4->x = w_f4->x;
      }
    } else if (hidden_dim % 2 == 0) {
      for (size_t i = 0; i < hidden_dim; i += 2) {
        const float2 *w_f2 = reinterpret_cast<const float2 *>(weights + i);
        float2 *o_f2 = reinterpret_cast<float2 *>(output + i);
        o_f2->x = w_f2->x;
        o_f2->y = w_f2->y;
      }
    } else {
      for (size_t i = 0; i < hidden_dim; i++) {
        output[i] = weights[i];
      }
    }
  }
}

void embed_tokens(custom::Tensor &tokens, custom::Tensor &output,
                  custom::Tensor &weights, cudaStream_t stream) {

  if (tokens.device != weights.device) {
    throw std::runtime_error(
        "embedding.cu: embed_tokens expects tokens and weights on same device");
  }
  size_t problem_size = tokens.nelem(); // (batch_size * seq_len)
  int block_size = 256;
  dim3 blockDim(block_size);
  dim3 gridDim((problem_size + block_size - 1) / block_size);

  size_t hidden_dim = output.shape[2];
  // Verify that all pointers are on CUDA device
  cudaPointerAttributes tokens_attr, weights_attr, output_attr;
  CUDA_CHECK(cudaPointerGetAttributes(&tokens_attr, tokens.data));
  CUDA_CHECK(cudaPointerGetAttributes(&weights_attr, weights.data));
  CUDA_CHECK(cudaPointerGetAttributes(&output_attr, output.data));

  if (tokens_attr.type != cudaMemoryTypeDevice) {
    throw std::runtime_error(
        "embedding.cu: embed_tokens expects tokens to reside on device memory");
  }
  if (weights_attr.type != cudaMemoryTypeDevice) {
    throw std::runtime_error("embedding.cu: embed_tokens expects weights to "
                             "reside on device memory");
  }
  if (output_attr.type != cudaMemoryTypeDevice) {
    throw std::runtime_error(
        "embedding.cu: embed_tokens expects output to reside on device memory");
  }
  NvtxRange range("embed_tokens");
  if (weights.dtype == TensorDType::FP32) {
    embed_tokens_kernel<float, float><<<gridDim, blockDim, 0, stream>>>(
        reinterpret_cast<uint32_t *>(tokens.data),
        reinterpret_cast<float *>(output.data),
        reinterpret_cast<float *>(weights.data), problem_size, hidden_dim);
    CUDA_SYNC_DEBUG();
  } else if (weights.dtype == TensorDType::BF16) {
    embed_tokens_kernel<__nv_bfloat16, __nv_bfloat16>
        <<<gridDim, blockDim, 0, stream>>>(
            reinterpret_cast<uint32_t *>(tokens.data),
            reinterpret_cast<__nv_bfloat16 *>(output.data),
            reinterpret_cast<__nv_bfloat16 *>(weights.data), problem_size,
            hidden_dim);
    CUDA_SYNC_DEBUG();
  }

  else if (weights.dtype == TensorDType::FP16) {
    embed_tokens_kernel<__half, __half><<<gridDim, blockDim, 0, stream>>>(
        reinterpret_cast<uint32_t *>(tokens.data),
        reinterpret_cast<__half *>(output.data),
        reinterpret_cast<__half *>(weights.data), problem_size, hidden_dim);
    CUDA_SYNC_DEBUG();
  }
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());
}