// This file provides implementations for kernel wrapper functions that need to be
// compiled by nvcc. These are the functions declared in kernels_api.h
//
// .cpp files include kernels_api.h and link against this compiled .cu file

#include "tiny_infer/jit/utils/common.hpp"
#include <tiny_infer/jit/api.hpp>
#include <tiny_infer/kernels.h>
#include <tiny_infer/kernels_api.h>

namespace tiny_infer {
namespace kernels {

// ============================================================================
// Cast operations
// ============================================================================
void cast(custom::Tensor &inp, custom::Tensor &out, std::optional<custom::Tensor> &scale, cudaStream_t stream) {
  tiny_infer::kernels::cast_impl::cast_(inp, out, scale, stream);
}

// Overload without scale parameter
void cast(custom::Tensor &inp, custom::Tensor &out, cudaStream_t stream) {
  std::optional<custom::Tensor> scale = std::nullopt;
  tiny_infer::kernels::cast_impl::cast_(inp, out, scale, stream);
}

// post fp8 gate + up proj in Moe, fused silu mul quant for down proj
void fused_silu_mul_quant(custom::Tensor &gemm_out, custom::Tensor &swiglu_out, custom::Tensor &scale,
                          cudaStream_t stream) {
  size_t num_rows = 1;
  for (int i = 0; i < gemm_out.ndim - 1; i++) {
    num_rows *= gemm_out.size(i);
  }
  size_t hidden_dim = gemm_out.size(-1) / 2;
  tiny_infer::kernels::cast_impl::fused_silu_mul_quant(gemm_out.get_data<__nv_bfloat16>(),
                                                       swiglu_out.get_data<__nv_fp8_e4m3>(), scale.get_data<float>(),
                                                       num_rows, hidden_dim, stream);
}

// ============================================================================
// Addition operations
// ============================================================================
void add(custom::Tensor &a, custom::Tensor &b, custom::Tensor &out, cudaStream_t stream) {
  tiny_infer::kernels::addition_impl::add(a, b, out, stream);
}

// ============================================================================
// Softmax operations
// ============================================================================
void softmax(custom::Tensor &inp, int dim, cudaStream_t stream) {
  tiny_infer::kernels::softmax_impl::softmax(inp, dim, stream);
}

void vocab_softmax(custom::Tensor &inp, custom::Tensor &out, custom::Tensor &seen_tokens, size_t cur_token,
                   std::optional<custom::Tensor> &logprobs, float temperature, bool greedy, int top_k, float top_p,
                   float repetition_penalty, cudaStream_t stream) {
  tiny_infer::kernels::softmax_impl::vocab_softmax(inp, out, seen_tokens, cur_token, logprobs, temperature, greedy,
                                                   top_k, top_p, repetition_penalty, stream);
}

// ============================================================================
// RMSNorm operations (JIT path)
// ============================================================================
void zc_rmsnorm(custom::Tensor &inp, std::optional<custom::Tensor> &out, int dim, cudaStream_t stream,
                std::optional<custom::Tensor> &residual, std::optional<custom::Tensor> &affines, bool is_postnorm,
                float eps) {
  tiny_infer::jit::zc_rmsnorm(inp, out, dim, stream, residual, affines, is_postnorm, eps);
}

void last_dim_l2_norm(custom::Tensor &inp, std::optional<custom::Tensor> &out, float eps, cudaStream_t stream) {
  size_t num_rows = 1;
  for (int i = 0; i < inp.ndim - 1; i++) {
    num_rows *= inp.size(i);
  }
  size_t hidden_dim = inp.size(-1);
  if (inp.dtype == TensorDType::FP32) {
    tiny_infer::kernels::l2norm_impl::last_dim_l2_norm<float>(
        inp.get_data<float>(), out.has_value() ? out->get_data<float>() : nullptr, num_rows, hidden_dim, stream, eps);
  } else if (inp.dtype == TensorDType::BF16) {
    tiny_infer::kernels::l2norm_impl::last_dim_l2_norm<__nv_bfloat16>(
        inp.get_data<__nv_bfloat16>(), out.has_value() ? out->get_data<__nv_bfloat16>() : nullptr, num_rows, hidden_dim,
        stream, eps);
  } else {
    HOST_ERROR("last_dim_l2_norm.cu: Unsupported dtype for last_dim_l2_norm");
    CUDA_CHECK(cudaGetLastError());
  }
}

// ============================================================================
// RoPE operations
// ============================================================================
void RoPE(custom::Tensor &A, float rope_theta, bool interleaved, int seq_ind, cudaStream_t stream) {
  tiny_infer::kernels::rope_impl::RoPE(A, rope_theta, interleaved, seq_ind, stream);
}

// ============================================================================
// Embedding operations
// ============================================================================
void embed_tokens(custom::Tensor &tokens, custom::Tensor &output, custom::Tensor &weights, cudaStream_t stream) {
  tiny_infer::kernels::embedding_impl::embed_tokens(tokens, output, weights, stream);
}

// ============================================================================
// Mark seen tokens
// ============================================================================
void mark_seen_tokens(custom::Tensor &seen_tokens, custom::Tensor &token_inds, cudaStream_t stream) {
  tiny_infer::kernels::mark_seen_impl::mark_seen_tokens(seen_tokens, token_inds, stream);
}

// ============================================================================
// Matrix multiplication
// ============================================================================
void matmul(cublasLtHandle_t handle, custom::Tensor &A, custom::Tensor &B, std::optional<custom::Tensor> &C,
            custom::Tensor &D, void *alpha, void *beta, void *bias, cudaStream_t stream, bool rowMajorA, bool rowMajorB,
            bool transA, bool transB, int m, int n, int k, int batch_size_A, int batch_size_B, std::byte *workspace,
            size_t workspace_size) {
  tiny_infer::kernels::cublas_matmul::matmul(handle, A, B, C, D, alpha, beta, bias, stream, rowMajorA, rowMajorB,
                                             transA, transB, m, n, k, batch_size_A, batch_size_B, workspace,
                                             workspace_size);
}

// ============================================================================
// SwiGLU operations
// ============================================================================
void swiglu(custom::Tensor &input, custom::Tensor &gate_weight, custom::Tensor &linear_weight, custom::Tensor &output,
            std::optional<custom::Tensor> &residual, cudaStream_t stream) {
  tiny_infer::kernels::swiglu_impl::swiglu(input, gate_weight, linear_weight, output, residual, stream);
}

// ============================================================================
// Attention operations
// ============================================================================
void cutlass_attention_bf16_fp32(custom::Tensor &Query, custom::Tensor &Key, custom::Tensor &Value,
                                 custom::Tensor &Output, custom::Tensor &lse, cudaStream_t stream) {
  tiny_infer::kernels::hopper_attention_impl::cutlass_attention_bf16_fp32(Query, Key, Value, Output, lse, stream);
}

// ============================================================================
// Layout operations
// ============================================================================
void permute(custom::Tensor &inp, custom::Tensor &out, int dim1, int dim2, cudaStream_t stream) {
  tiny_infer::kernels::layout_impl::permute(inp, out, dim1, dim2, stream);
}

// ============================================================================
// GDN Gating operations
// ============================================================================
template <typename input_t, typename output_t>
void gdn_gating(custom::Tensor &A_log, custom::Tensor &dt_bias, custom::Tensor &a, custom::Tensor &b,
                custom::Tensor &beta, custom::Tensor &g, int num_v_heads, int batch_size, int seqlen,
                cudaStream_t stream, float threshold) {
  tiny_infer::kernels::gdn_helpers_impl::fused_gdn_gating_kernel_launch<input_t, output_t>(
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
                        bool head_first, std::optional<custom::Tensor> &cu_seqlens,
                        std::optional<custom::Tensor> &chunk_indices, cudaStream_t stream) {

  if (head_first) {
    tiny_infer::kernels::gdn_helpers_impl::chunk_local_cumsum_kernel_launch_headfirst<input_t>(
        input.get_data<input_t>(), output.get_data<float>(), batch_size, seq_len, num_heads,
        cu_seqlens.has_value() ? cu_seqlens.value().get_data<int>() : nullptr,
        chunk_indices.has_value() ? chunk_indices.value().get_data<int>() : nullptr,
        chunk_indices.has_value() ? chunk_indices->size(0) / 2 : 0, stream);
  } else {
    tiny_infer::kernels::gdn_helpers_impl::chunk_local_cumsum_kernel_launch_seqfirst<input_t>(
        input.get_data<input_t>(), output.get_data<float>(), batch_size, seq_len, num_heads,
        cu_seqlens.has_value() ? cu_seqlens.value().get_data<int>() : nullptr,
        chunk_indices.has_value() ? chunk_indices.value().get_data<int>() : nullptr,
        chunk_indices.has_value() ? chunk_indices->size(0) / 2 : 0, stream);
  }
}

template void chunk_local_cumsum<__nv_bfloat16>(custom::Tensor &input, custom::Tensor &output, int batch_size,
                                                int seq_len, int num_heads, bool head_first,
                                                std::optional<custom::Tensor> &cu_seqlens,
                                                std::optional<custom::Tensor> &chunk_indices, cudaStream_t stream);
template void chunk_local_cumsum<float>(custom::Tensor &input, custom::Tensor &output, int batch_size, int seq_len,
                                        int num_heads, bool head_first, std::optional<custom::Tensor> &cu_seqlens,
                                        std::optional<custom::Tensor> &chunk_indices, cudaStream_t stream);

// ============================================================================
// JIT-compiled operations
// ============================================================================

// FP8 GEMM operations
void fp8_gemm(std::pair<custom::Tensor &, custom::Tensor &> act, std::pair<custom::Tensor &, custom::Tensor &> weight,
              custom::Tensor &output, GemmType gemm_type, const std::string &compiled_dims, int *grouped_layout,
              cudaStream_t &stream) {
  tiny_infer::jit::fp8_gemm(act, weight, output, gemm_type, compiled_dims, grouped_layout, stream);
}

// GDN compute U and W
void bf16_gdn_compute_u_w(custom::Tensor &k, custom::Tensor &v, custom::Tensor &u, custom::Tensor &w,
                          custom::Tensor &beta, std::optional<custom::Tensor> &gate, const std::string &compiled_dims,
                          cudaStream_t &stream, std::optional<custom::Tensor> &cu_seqlens,
                          std::optional<custom::Tensor> &chunk_indices) {
  tiny_infer::jit::bf16_gdn_compute_u_w(k, v, u, w, beta, gate, compiled_dims, stream, cu_seqlens, chunk_indices);
}

// GDN recurrent forward
void bf16_gdn_recurrent(custom::Tensor &q, custom::Tensor &k, custom::Tensor &v, custom::Tensor &state,
                        custom::Tensor &final_state, custom::Tensor &out, std::optional<custom::Tensor> &gate,
                        custom::Tensor &beta, const std::string &compiled_dims, cudaStream_t stream,
                        std::optional<custom::Tensor> &cu_seqlens, std::optional<custom::Tensor> &num_accepted_tokens,
                        bool is_initial_state, bool store_step_state, bool is_qk_norm) {
  tiny_infer::jit::bf16_gdn_recurrent(q, k, v, state, final_state, out, gate, beta, compiled_dims, stream, cu_seqlens,
                                      num_accepted_tokens, is_initial_state, store_step_state, is_qk_norm);
}

// Chunked sequence state update
void bf16_chunked_seq_state_update(custom::Tensor &k, custom::Tensor &u, custom::Tensor &w, custom::Tensor &state,
                                   custom::Tensor &final_state, std::optional<custom::Tensor> &gate,
                                   bool is_initial_state, bool output_final_state, const std::string &compiled_dims,
                                   cudaStream_t stream, std::optional<custom::Tensor> &cu_seqlens,
                                   const uint32_t chunk_size) {
  tiny_infer::jit::bf16_chunked_seq_state_update(k, u, w, state, final_state, gate, is_initial_state,
                                                 output_final_state, compiled_dims, stream, cu_seqlens, chunk_size);
}

// GDN chunked compute O
void bf16_gdn_chunked_compute_O(custom::Tensor &q, custom::Tensor &state, custom::Tensor &k, custom::Tensor &u,
                                custom::Tensor &o, std::optional<custom::Tensor> &gate,
                                const std::string &compiled_dims, cudaStream_t stream,
                                std::optional<custom::Tensor> &cu_seqlens, std::optional<custom::Tensor> &chunk_indices,
                                std::optional<custom::Tensor> &cu_chunks, const uint32_t chunk_size) {
  tiny_infer::jit::bf16_gdn_chunked_compute_O(q, state, k, u, o, gate, compiled_dims, stream, cu_seqlens, chunk_indices,
                                              cu_chunks, chunk_size);
}

// Conv1d operations
custom::Tensor causal_conv1d_channellast_fwd(custom::Tensor &input, custom::Tensor &weight,
                                             std::optional<custom::Tensor> &bias,
                                             std::optional<custom::Tensor> &initial_states,
                                             std::optional<custom::Tensor> &final_states,
                                             std::optional<custom::Tensor> &seq_idx, int width, bool silu_activation,
                                             cudaStream_t stream) {
  return tiny_infer::jit::causal_conv1d_channellast_fwd(input, weight, bias, initial_states, final_states, seq_idx,
                                                        width, silu_activation, stream);
}

custom::Tensor causal_conv1d_varlen_fwd(custom::Tensor &input, custom::Tensor &weight,
                                        std::optional<custom::Tensor> &bias, custom::Tensor &cu_seqlens,
                                        std::optional<custom::Tensor> &initial_states,
                                        std::optional<custom::Tensor> &final_states, int width, bool silu_activation,
                                        cudaStream_t stream) {
  return tiny_infer::jit::causal_conv1d_varlen_fwd(input, weight, bias, cu_seqlens, initial_states, final_states, width,
                                                   silu_activation, stream);
}

void causal_conv1d_update(custom::Tensor &input, custom::Tensor &conv_state, custom::Tensor &weight,
                          custom::Tensor &output, std::optional<custom::Tensor> &bias,
                          std::optional<custom::Tensor> &conv_state_indices,
                          std::optional<custom::Tensor> &cache_seqlens,
                          std::optional<custom::Tensor> &num_accepted_tokens, std::optional<custom::Tensor> &cu_seqlens,
                          int width, bool silu_activation, cudaStream_t stream) {
  tiny_infer::jit::causal_conv1d_update(input, conv_state, weight, output, bias, conv_state_indices, cache_seqlens,
                                        num_accepted_tokens, cu_seqlens, width, silu_activation, stream);
}

void transpose_sf(custom::Tensor &sf, custom::Tensor &transposed_sf, cudaStream_t &stream) {
  tiny_infer::jit::transpose_sf(sf, transposed_sf, stream);
}

custom::Tensor transpose_to_mn_major(custom::Tensor &input, cudaStream_t stream) {
  return tiny_infer::jit::transpose_to_mn_major(input, stream);
}

void topk_logits(custom::Tensor &logits, custom::Tensor &output_indices, custom::Tensor &output_values,
                 uint32_t *top_k_arr, uint32_t top_k_val, bool renormalize, cudaStream_t stream) {
  size_t num_rows = 1;
  for (int i = 0; i < logits.ndim - 1; i++) {
    num_rows *= logits.size(i);
  }
  size_t hidden_dim = logits.size(-1);
  if (output_indices.dtype == TensorDType::INT32) {
    if (logits.dtype == TensorDType::FP32) {
      tiny_infer::kernels::topk_impl::radix_topkk_unified(logits.get_data<float>(), output_indices.get_data<uint32_t>(),
                                                          output_values.get_data<float>(), top_k_arr, top_k_val,
                                                          renormalize, num_rows, hidden_dim, stream);
    } else if (logits.dtype == TensorDType::BF16) {
      tiny_infer::kernels::topk_impl::radix_topkk_unified(
          logits.get_data<__nv_bfloat16>(), output_indices.get_data<uint32_t>(),
          output_values.get_data<__nv_bfloat16>(), top_k_arr, top_k_val, renormalize, num_rows, hidden_dim, stream);
    } else if (logits.dtype == TensorDType::FP16) {
      tiny_infer::kernels::topk_impl::radix_topkk_unified(
          logits.get_data<__half>(), output_indices.get_data<uint32_t>(), output_values.get_data<__half>(), top_k_arr,
          top_k_val, renormalize, num_rows, hidden_dim, stream);
    } else {
      HOST_ASSERT(false, "Invalid logits dtype");
    }
  } else {
    HOST_ASSERT(false, "Invalid indices type");
  }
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

} // namespace kernels
} // namespace tiny_infer
