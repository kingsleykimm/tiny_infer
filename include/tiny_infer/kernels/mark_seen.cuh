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

inline void mark_seen_tokens(at::Tensor &seen_tokens, at::Tensor &token_inds, cudaStream_t stream) {
  NvtxRange range("mark_seen_tokens");

  HOST_ASSERT(to_int_device(seen_tokens) >= 0 && to_int_device(token_inds) >= 0,
              "mark_seen_tokens: only GPU tensors are supported for this path");
  HOST_ASSERT(dtype_of(seen_tokens) == c10::ScalarType::Bool, "mark_seen_tokens: seen_tokens must have BOOL dtype");
  HOST_ASSERT(dtype_of(token_inds) == c10::ScalarType::Int, "mark_seen_tokens: token_inds must have INT32 dtype");

  size_t batch = seen_tokens.size(0);
  size_t vocab = seen_tokens.size(1);
  HOST_ASSERT(token_inds.size(0) == batch, "mark_seen_tokens: token_inds length must match batch dimension");

  dim3 block(256);
  dim3 grid((batch + block.x - 1) / block.x);
  mark_seen_kernel_launch(token_inds.data_ptr<int32_t>(), seen_tokens.data_ptr<bool>(), vocab, batch, grid, block, stream);
  CUDA_SYNC_DEBUG();
}

}  // namespace mark_seen
}  // namespace kernels
}  // namespace tiny_infer
