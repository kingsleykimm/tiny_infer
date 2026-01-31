// This file provides implementations for kernel wrapper functions that need to be
// compiled by nvcc. These are the functions declared in kernels_api.h
//
// .cpp files include kernels_api.h and link against this compiled .cu file

#include <tiny_infer/kernels.h>
#include <tiny_infer/kernels_api.h>

namespace kernel_api {

// ============================================================================
// Cast operations
// ============================================================================
void cast(custom::Tensor &inp, custom::Tensor &out, std::optional<custom::Tensor> scale, cudaStream_t stream) {
  ::cast(inp, out, scale, stream);
}

void cast(custom::Tensor &inp, custom::Tensor &out, cudaStream_t stream) {
  std::optional<custom::Tensor> no_scale = std::nullopt;
  ::cast(inp, out, no_scale, stream);
}

// ============================================================================
// Addition operations
// ============================================================================
void add(custom::Tensor &a, custom::Tensor &b, custom::Tensor &out, cudaStream_t stream) { ::add(a, b, out, stream); }

// ============================================================================
// Softmax operations
// ============================================================================
void softmax(custom::Tensor &inp, int dim, cudaStream_t stream) { ::softmax(inp, dim, stream); }

void vocab_softmax(custom::Tensor &inp, custom::Tensor &out, custom::Tensor &seen_tokens, size_t cur_token,
                   std::optional<custom::Tensor> &logprobs, float temperature, bool greedy, int top_k, float top_p,
                   float repetition_penalty, cudaStream_t stream) {
  ::vocab_softmax(inp, out, seen_tokens, cur_token, logprobs, temperature, greedy, top_k, top_p, repetition_penalty,
                  stream);
}

// ============================================================================
// RMSNorm operations
// ============================================================================
void rmsnorm(custom::Tensor &inp, int dim, cudaStream_t stream, std::optional<custom::Tensor> &residual,
             std::optional<custom::Tensor> &affines, bool is_prenorm, float eps) {
  ::rmsnorm(inp, dim, stream, residual, affines, is_prenorm, eps);
}

// ============================================================================
// RoPE operations
// ============================================================================
void RoPE(custom::Tensor &A, float rope_theta, bool interleaved, int seq_ind, cudaStream_t stream) {
  ::RoPE(A, rope_theta, interleaved, seq_ind, stream);
}

// ============================================================================
// Embedding operations
// ============================================================================
void embed_tokens(custom::Tensor &tokens, custom::Tensor &output, custom::Tensor &weights, cudaStream_t stream) {
  ::embed_tokens(tokens, output, weights, stream);
}

// ============================================================================
// Mark seen tokens
// ============================================================================
void mark_seen_tokens(custom::Tensor &seen_tokens, custom::Tensor &token_inds, cudaStream_t stream) {
  ::mark_seen_tokens(seen_tokens, token_inds, stream);
}

// ============================================================================
// Matrix multiplication
// ============================================================================
void matmul(cublasLtHandle_t handle, custom::Tensor &A, custom::Tensor &B, std::optional<custom::Tensor> &C,
            custom::Tensor &D, void *alpha, void *beta, void *bias, cudaStream_t stream, bool rowMajorA, bool rowMajorB,
            bool transA, bool transB, int m, int n, int k, int batch_size_A, int batch_size_B, std::byte *workspace,
            size_t workspace_size) {
  ::matmul(handle, A, B, C, D, alpha, beta, bias, stream, rowMajorA, rowMajorB, transA, transB, m, n, k, batch_size_A,
           batch_size_B, workspace, workspace_size);
}

// ============================================================================
// SwiGLU operations
// ============================================================================
void swiglu(custom::Tensor &input, custom::Tensor &gate_weight, custom::Tensor &linear_weight, custom::Tensor &output,
            std::optional<custom::Tensor> &residual, cudaStream_t stream) {
  ::swiglu(input, gate_weight, linear_weight, output, residual, stream);
}

// ============================================================================
// Attention operations
// ============================================================================
void cutlass_attention_bf16_fp32(custom::Tensor &Query, custom::Tensor &Key, custom::Tensor &Value,
                                 custom::Tensor &Output, custom::Tensor &lse, cudaStream_t stream) {
  ::cutlass_attention_bf16_fp32(Query, Key, Value, Output, lse, stream);
}

// ============================================================================
// Layout operations
// ============================================================================
void permute(custom::Tensor &inp, custom::Tensor &out, int dim1, int dim2, cudaStream_t stream) {
  ::permute(inp, out, dim1, dim2, stream);
}

// ============================================================================
// GDN Gating operations
// ============================================================================
template <typename input_t, typename output_t>
void gdn_gating(custom::Tensor &A_log, custom::Tensor &a, custom::Tensor &b, custom::Tensor &beta, custom::Tensor &g,
                int num_v_heads, int batch_size, int seqlen, cudaStream_t stream) {
  ::fused_gdn_gating_kernel_launch<input_t, output_t>(A_log.data, a.data, b.data, beta.data, g.data, num_v_heads,
                                                      batch_size, seqlen, stream);
}

} // namespace kernel_api
