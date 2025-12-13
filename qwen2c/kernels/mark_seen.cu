#include "kernel.h"

namespace {

__global__ void mark_seen_kernel(const int32_t *token_inds, bool *seen_tokens,
                                 size_t vocab_size, size_t batch_size) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= batch_size)
    return;
  int token = token_inds[idx];
  if (token >= 0 && static_cast<size_t>(token) < vocab_size) {
    seen_tokens[idx * vocab_size + token] = true;
  }
}

} // namespace

void mark_seen_tokens(custom::Tensor &seen_tokens, custom::Tensor &token_inds,
                      cudaStream_t stream) {
  NvtxRange range("mark_seen_tokens");

  if (seen_tokens.device < 0 || token_inds.device < 0) {
    throw std::runtime_error(
        "mark_seen_tokens: only GPU tensors are supported for this path");
  }
  if (seen_tokens.dtype != TensorDType::BOOL) {
    throw std::runtime_error(
        "mark_seen_tokens: seen_tokens must have BOOL dtype");
  }
  if (token_inds.dtype != TensorDType::INT32) {
    throw std::runtime_error(
        "mark_seen_tokens: token_inds must have INT32 dtype");
  }
  // if (seen_tokens.ndim != 2 || token_inds.ndim != 1) {
  //   throw std::runtime_error(
  //       "mark_seen_tokens: expected seen_tokens [batch, vocab] and token_inds
  //       "
  //       "[batch]");
  // }

  size_t batch = seen_tokens.shape[0];
  size_t vocab = seen_tokens.shape[1];
  if (token_inds.shape[0] != batch) {
    throw std::runtime_error(
        "mark_seen_tokens: token_inds length must match batch dimension");
  }

  dim3 block(256);
  dim3 grid((batch + block.x - 1) / block.x);
  mark_seen_kernel<<<grid, block, 0, stream>>>(token_inds.get_data<int32_t>(),
                                               seen_tokens.get_data<bool>(),
                                               vocab, batch);
  CUDA_SYNC_DEBUG();
}
