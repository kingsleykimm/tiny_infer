#pragma once
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace tiny_infer {
namespace kernels {
namespace embedding_impl {

template <typename TO, typename TW>
__global__ inline void embed_tokens_kernel(const uint32_t *tokens, TO *output, const TW *weights, size_t problem_size,
                                           size_t hidden_dim) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < problem_size) {
    output += idx * hidden_dim;
    weights += tokens[idx] * hidden_dim;
    if (sizeof(TO) == 2) {
      if (hidden_dim % 8 == 0) {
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
    if (hidden_dim % 4 == 0) {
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

// Launcher function
template <typename TO, typename TW>
inline void embed_tokens_launch(const uint32_t *tokens, TO *output, const TW *weights, size_t problem_size,
                                size_t hidden_dim, dim3 grid, dim3 block, cudaStream_t stream) {
  embed_tokens_kernel<TO, TW><<<grid, block, 0, stream>>>(tokens, output, weights, problem_size, hidden_dim);
}

inline void embed_tokens(custom::Tensor &tokens, custom::Tensor &output, custom::Tensor &weights, cudaStream_t stream) {
    size_t problem_size = tokens.nelem();
    size_t hidden_dim = weights.shape[1];
    
    dim3 block(256);
    dim3 grid((problem_size + block.x - 1) / block.x);
    
    if (output.dtype == TensorDType::FP32) {
        if (weights.dtype == TensorDType::FP32) {
            embed_tokens_launch<float, float>(tokens.get_data<uint32_t>(), output.get_data<float>(),
                                              weights.get_data<float>(), problem_size, hidden_dim, grid, block, stream);
        } else if (weights.dtype == TensorDType::BF16) {
            embed_tokens_launch<float, __nv_bfloat16>(tokens.get_data<uint32_t>(), output.get_data<float>(),
                                                      weights.get_data<__nv_bfloat16>(), problem_size, hidden_dim, grid, block, stream);
        }
    } else if (output.dtype == TensorDType::BF16) {
        if (weights.dtype == TensorDType::BF16) {
            embed_tokens_launch<__nv_bfloat16, __nv_bfloat16>(tokens.get_data<uint32_t>(), output.get_data<__nv_bfloat16>(),
                                                              weights.get_data<__nv_bfloat16>(), problem_size, hidden_dim, grid, block, stream);
        } else if (weights.dtype == TensorDType::FP32) {
            embed_tokens_launch<__nv_bfloat16, float>(tokens.get_data<uint32_t>(), output.get_data<__nv_bfloat16>(),
                                                      weights.get_data<float>(), problem_size, hidden_dim, grid, block, stream);
        }
    } else if (output.dtype == TensorDType::FP16) {
        if (weights.dtype == TensorDType::FP16) {
            embed_tokens_launch<__half, __half>(tokens.get_data<uint32_t>(), output.get_data<__half>(),
                                                weights.get_data<__half>(), problem_size, hidden_dim, grid, block, stream);
        }
    }
}

}  // namespace embedding
}  // namespace kernels
}  // namespace tiny_infer
