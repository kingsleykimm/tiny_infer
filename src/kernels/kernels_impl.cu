// This file provides implementations for kernel wrapper functions that need to be
// compiled by nvcc. These are the functions declared in kernels_api.h
//
// .cpp files include kernels_api.h and link against this compiled .cu file

#include "tiny_infer/jit/utils/common.hpp"
#include <tiny_infer/jit/api.hpp>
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
void gdn_gating(custom::Tensor &A_log, custom::Tensor &dt_bias, custom::Tensor &a, custom::Tensor &b,
                custom::Tensor &beta, custom::Tensor &g, int num_v_heads, int batch_size, int seqlen,
                cudaStream_t stream, float threshold) {
  ::fused_gdn_gating_kernel_launch<input_t, output_t>(
      reinterpret_cast<input_t *>(A_log.data), reinterpret_cast<input_t *>(dt_bias.data),
      reinterpret_cast<input_t *>(a.data), reinterpret_cast<input_t *>(b.data), reinterpret_cast<output_t *>(beta.data),
      reinterpret_cast<output_t *>(g.data), num_v_heads, batch_size, seqlen, stream, threshold);
}

template void gdn_gating<__nv_bfloat16, __nv_bfloat16>(custom::Tensor &A_log, custom::Tensor &dt_bias,
                                                       custom::Tensor &a, custom::Tensor &b, custom::Tensor &beta,
                                                       custom::Tensor &g, int num_v_heads, int batch_size, int seqlen,
                                                       cudaStream_t stream, float threshold);
template void gdn_gating<__nv_bfloat16, float>(custom::Tensor &A_log, custom::Tensor &dt_bias, custom::Tensor &a,
                                               custom::Tensor &b, custom::Tensor &beta, custom::Tensor &g,
                                               int num_v_heads, int batch_size, int seqlen, cudaStream_t stream,
                                               float threshold);
template void gdn_gating<float, float>(custom::Tensor &A_log, custom::Tensor &dt_bias, custom::Tensor &a,
                                       custom::Tensor &b, custom::Tensor &beta, custom::Tensor &g, int num_v_heads,
                                       int batch_size, int seqlen, cudaStream_t stream, float threshold);

template <typename input_t>
void chunk_local_cumsum(custom::Tensor &input, custom::Tensor &output, int batch_size, int seq_len, int num_heads,
                        std::optional<custom::Tensor> &cu_seqlens, std::vector<int> &chunk_indices,
                        cudaStream_t stream) {

  ::chunk_local_cumsum_kernel_launch<input_t>(input.get_data<input_t>(), output.get_data<float>(), batch_size, seq_len,
                                              num_heads, cu_seqlens->get_data<int>(), chunk_indices.data(),
                                              chunk_indices.size() / 2, stream);
}

template void chunk_local_cumsum<__nv_bfloat16>(custom::Tensor &input, custom::Tensor &output, int batch_size,
                                                int seq_len, int num_heads, std::optional<custom::Tensor> &cu_seqlens,
                                                std::vector<int> &chunk_indices, cudaStream_t stream);
template void chunk_local_cumsum<float>(custom::Tensor &input, custom::Tensor &output, int batch_size, int seq_len,
                                        int num_heads, std::optional<custom::Tensor> &cu_seqlens,
                                        std::vector<int> &chunk_indices, cudaStream_t stream);

// ============================================================================
// JIT-compiled operations
// ============================================================================

// FP8 GEMM operations
void fp8_gemm(std::pair<custom::Tensor &, custom::Tensor &> act, std::pair<custom::Tensor &, custom::Tensor &> weight,
              custom::Tensor &output, GemmType gemm_type, const std::string &compiled_dims, int *grouped_layout,
              cudaStream_t &stream) {
  ::fp8_gemm(act, weight, output, gemm_type, compiled_dims, grouped_layout, stream);
}

// GDN compute U and W
void bf16_gdn_compute_u_w(custom::Tensor &k, custom::Tensor &v, custom::Tensor &u, custom::Tensor &w,
                          custom::Tensor &beta, const std::string &compiled_dims, cudaStream_t &stream,
                          std::optional<custom::Tensor> &cu_seqlens) {
  ::bf16_gdn_compute_u_w(k, v, u, w, beta, compiled_dims, stream, cu_seqlens);
}

// GDN recurrent forward
void bf16_gdn_recurrent(custom::Tensor &q, custom::Tensor &k, custom::Tensor &v, custom::Tensor &state,
                        custom::Tensor &final_state, custom::Tensor &out, std::optional<custom::Tensor> &gate,
                        custom::Tensor &beta, const std::string &compiled_dims, cudaStream_t stream,
                        std::optional<custom::Tensor> &cu_seqlens, std::optional<custom::Tensor> &num_accepted_tokens,
                        bool is_initial_state, bool store_step_state, bool is_qk_norm) {
  ::bf16_gdn_recurrent(q, k, v, state, final_state, out, gate, beta, compiled_dims, stream, cu_seqlens,
                       num_accepted_tokens, is_initial_state, store_step_state, is_qk_norm);
}

// Chunked sequence state update
void bf16_chunked_seq_state_update(custom::Tensor &k, custom::Tensor &u, custom::Tensor &w, custom::Tensor &state,
                                   custom::Tensor &final_state, std::optional<custom::Tensor> &gate,
                                   bool is_initial_state, bool output_final_state, const std::string &compiled_dims,
                                   cudaStream_t stream, std::optional<custom::Tensor> &cu_seqlens,
                                   const uint32_t chunk_size) {
  ::bf16_chunked_seq_state_update(k, u, w, state, final_state, gate, is_initial_state, output_final_state,
                                  compiled_dims, stream, cu_seqlens, chunk_size);
}

// GDN chunked compute O
void bf16_gdn_chunked_compute_O(custom::Tensor &q, custom::Tensor &state, custom::Tensor &k, custom::Tensor &u,
                                custom::Tensor &o, const std::string &compiled_dims, cudaStream_t stream,
                                std::optional<custom::Tensor> &cu_seqlens, const uint32_t chunk_size) {
  ::bf16_gdn_chunked_compute_O(q, state, k, u, o, compiled_dims, stream, cu_seqlens, chunk_size);
}

// Conv1d operations
custom::Tensor causal_conv1d_channellast_fwd(custom::Tensor &input, custom::Tensor &weight,
                                             std::optional<custom::Tensor> &bias,
                                             std::optional<custom::Tensor> &initial_states,
                                             std::optional<custom::Tensor> &final_states,
                                             std::optional<custom::Tensor> &seq_idx, int width, bool silu_activation,
                                             cudaStream_t stream) {
  return ::causal_conv1d_channellast_fwd(input, weight, bias, initial_states, final_states, seq_idx, width,
                                         silu_activation, stream);
}

custom::Tensor causal_conv1d_varlen_fwd(custom::Tensor &input, custom::Tensor &weight,
                                        std::optional<custom::Tensor> &bias, custom::Tensor &cu_seqlens,
                                        std::optional<custom::Tensor> &initial_states,
                                        std::optional<custom::Tensor> &final_states, int width, bool silu_activation,
                                        cudaStream_t stream) {
  return ::causal_conv1d_varlen_fwd(input, weight, bias, cu_seqlens, initial_states, final_states, width,
                                    silu_activation, stream);
}

void causal_conv1d_update(custom::Tensor &input, custom::Tensor &conv_state, custom::Tensor &weight,
                          custom::Tensor &output, std::optional<custom::Tensor> &bias,
                          std::optional<custom::Tensor> &conv_state_indices,
                          std::optional<custom::Tensor> &cache_seqlens,
                          std::optional<custom::Tensor> &num_accepted_tokens, std::optional<custom::Tensor> &cu_seqlens,
                          int width, bool silu_activation, cudaStream_t stream) {
  ::causal_conv1d_update(input, conv_state, weight, output, bias, conv_state_indices, cache_seqlens,
                         num_accepted_tokens, cu_seqlens, width, silu_activation, stream);
}

void transpose_sf(custom::Tensor &sf, custom::Tensor &transposed_sf, cudaStream_t &stream) {
  ::transpose_sf(sf, transposed_sf, stream);
}

void a2a_dispatch(All2All &all2all, custom::Tensor &out_expert_num_tokens, custom::Tensor &out_expert_x,
                  std::optional<custom::Tensor> &out_expert_x_scale, custom::Tensor &dp_x,
                  std::optional<custom::Tensor> &dp_x_scale, custom::Tensor &indices, custom::Tensor &weights,
                  std::optional<custom::Tensor> &bound_m, bool do_send, bool do_recv, cudaStream_t stream) {
  all2all.dispatch(out_expert_num_tokens, out_expert_x, out_expert_x_scale, dp_x, dp_x_scale, indices, weights, bound_m,
                   do_send, do_recv, stream);
}

void a2a_combine(All2All &all2all, custom::Tensor &out_tokens, custom::Tensor &indices, custom::Tensor &weights,
                 custom::Tensor &expert_y, std::optional<custom::Tensor> &bound_m, bool do_send, bool do_recv,
                 bool accumulate, cudaStream_t stream) {
  all2all.combine(out_tokens, indices, weights, expert_y, bound_m, do_send, do_recv, accumulate, stream);
}

} // namespace kernel_api
