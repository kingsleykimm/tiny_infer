#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace tiny_infer {
namespace kernels {
namespace mark_seen_impl {

__global__ inline void mark_seen_kernel(const int32_t *token_inds, bool *seen_tokens, 
                                        size_t vocab_size, size_t batch_size) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= batch_size)
    return;
  int token = token_inds[idx];
  if (token >= 0 && static_cast<size_t>(token) < vocab_size) {
    seen_tokens[idx * vocab_size + token] = true;
  }
}

// Launcher function
inline void mark_seen_kernel_launch(const int32_t *token_inds, bool *seen_tokens,
                                    size_t vocab_size, size_t batch_size,
                                    dim3 grid, dim3 block, cudaStream_t stream) {
  mark_seen_kernel<<<grid, block, 0, stream>>>(token_inds, seen_tokens, vocab_size, batch_size);
}

inline void mark_seen_tokens(custom::Tensor &seen_tokens, custom::Tensor &token_inds, cudaStream_t stream) {
  NvtxRange range("mark_seen_tokens");

  HOST_ASSERT(seen_tokens.device >= 0 && token_inds.device >= 0,
              "mark_seen_tokens: only GPU tensors are supported for this path");
  HOST_ASSERT(seen_tokens.dtype == TensorDType::BOOL, "mark_seen_tokens: seen_tokens must have BOOL dtype");
  HOST_ASSERT(token_inds.dtype == TensorDType::INT32, "mark_seen_tokens: token_inds must have INT32 dtype");

  size_t batch = seen_tokens.shape[0];
  size_t vocab = seen_tokens.shape[1];
  HOST_ASSERT(token_inds.shape[0] == batch, "mark_seen_tokens: token_inds length must match batch dimension");

  dim3 block(256);
  dim3 grid((batch + block.x - 1) / block.x);
  mark_seen_kernel_launch(token_inds.get_data<int32_t>(), seen_tokens.get_data<bool>(), vocab, batch, grid, block, stream);
  CUDA_SYNC_DEBUG();
}

}  // namespace mark_seen
}  // namespace kernels
}  // namespace tiny_infer
