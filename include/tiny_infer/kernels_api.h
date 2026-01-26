#pragma once

// This header provides forward declarations for kernel wrapper functions
// that can be safely included from .cpp files without requiring CUDA compilation.
// The actual implementations are provided by kernels_impl.cu which is compiled by nvcc.
//
// Usage:
// - .cpp files should include this header instead of kernels.h
// - .cu files can include kernels.h directly for full access to all kernel internals

#include <tiny_infer/utils/tensor.h>
#include <tiny_infer/utils/cublas_common.h>
#include <cuda_runtime.h>
#include <optional>

namespace kernel_api {

// ============================================================================
// Cast operations (from cast.cuh)
// ============================================================================
void cast(custom::Tensor &inp, custom::Tensor &out, std::optional<custom::Tensor> scale, cudaStream_t stream);
// Overload without scale parameter
void cast(custom::Tensor &inp, custom::Tensor &out, cudaStream_t stream);

// ============================================================================
// Addition operations (from addition.cuh)
// ============================================================================
void add(custom::Tensor &a, custom::Tensor &b, custom::Tensor &out, cudaStream_t stream);

// ============================================================================
// Softmax operations (from softmax.cuh)
// ============================================================================
void softmax(custom::Tensor &inp, int dim, cudaStream_t stream);

void vocab_softmax(custom::Tensor &inp, custom::Tensor &out, custom::Tensor &seen_tokens, size_t cur_token,
                   std::optional<custom::Tensor> &logprobs, float temperature, bool greedy, int top_k,
                   float top_p, float repetition_penalty, cudaStream_t stream);

// ============================================================================
// RMSNorm operations (from rmsnorm.cuh)
// ============================================================================
void rmsnorm(custom::Tensor &inp, int dim, cudaStream_t stream, std::optional<custom::Tensor> &residual,
             std::optional<custom::Tensor> &affines, bool is_prenorm, float eps);

// ============================================================================
// RoPE operations (from rope.cuh)
// ============================================================================
void RoPE(custom::Tensor &A, float rope_theta, bool interleaved, int seq_ind, cudaStream_t stream);

// ============================================================================
// Embedding operations (from embedding.cuh)
// ============================================================================
void embed_tokens(custom::Tensor &tokens, custom::Tensor &output, custom::Tensor &weights, cudaStream_t stream);

// ============================================================================
// Mark seen tokens (from mark_seen.cuh)
// ============================================================================
void mark_seen_tokens(custom::Tensor &seen_tokens, custom::Tensor &token_inds, cudaStream_t stream);

// ============================================================================
// Matrix multiplication (from matmul.cuh)
// ============================================================================
void matmul(cublasLtHandle_t handle, custom::Tensor &A, custom::Tensor &B, std::optional<custom::Tensor> &C,
            custom::Tensor &D, void *alpha, void *beta, void *bias, cudaStream_t stream, bool rowMajorA,
            bool rowMajorB, bool transA, bool transB, int m, int n, int k, int batch_size_A, int batch_size_B,
            std::byte *workspace, size_t workspace_size);

// ============================================================================
// SwiGLU operations (from swiglu.cuh)
// ============================================================================
void swiglu(custom::Tensor &input, custom::Tensor &gate_weight, custom::Tensor &linear_weight,
            custom::Tensor &output, std::optional<custom::Tensor> &residual, cudaStream_t stream);

// ============================================================================
// Attention operations (from hopper_attention.cuh)
// ============================================================================
void cutlass_attention_bf16_fp32(custom::Tensor &Query, custom::Tensor &Key, custom::Tensor &Value,
                                  custom::Tensor &Output, custom::Tensor &lse, cudaStream_t stream);

// ============================================================================
// Layout operations (from layout.cuh)
// ============================================================================
void permute(custom::Tensor &inp, custom::Tensor &out, int dim1, int dim2, cudaStream_t stream);

// ============================================================================
// Conv1d operations (from conv1d.cuh)
// Based on Tri Dao's causal-conv1d implementation
// ============================================================================
void conv1d_channellast_fwd(custom::Tensor &input, custom::Tensor &weight,
                            std::optional<custom::Tensor> &bias, custom::Tensor &output,
                            std::optional<custom::Tensor> &initial_states,
                            std::optional<custom::Tensor> &final_states,
                            std::optional<custom::Tensor> &seq_idx,
                            int width, bool silu_activation, cudaStream_t stream);

void conv1d_update(custom::Tensor &input, custom::Tensor &conv_state,
                   custom::Tensor &weight, std::optional<custom::Tensor> &bias,
                   custom::Tensor &output, std::optional<custom::Tensor> &conv_state_indices,
                   std::optional<custom::Tensor> &cache_seqlens,
                   int width, bool silu_activation, cudaStream_t stream);

void conv1d_varlen_fwd(custom::Tensor &input, custom::Tensor &weight,
                       std::optional<custom::Tensor> &bias, custom::Tensor &output,
                       custom::Tensor &cu_seqlens,
                       std::optional<custom::Tensor> &initial_states,
                       std::optional<custom::Tensor> &final_states,
                       int width, bool silu_activation, cudaStream_t stream);

} // namespace kernel_api
