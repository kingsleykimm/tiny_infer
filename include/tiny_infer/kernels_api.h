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
#include <tiny_infer/utils/types.h>
#include <cuda_runtime.h>
#include <tiny_infer/all2all/all2all.hpp>
#include <optional>
#include <string>
#include <utility>

namespace tiny_infer {
namespace kernels {

// ============================================================================
// Cast operations (from cast.cuh)
// ============================================================================
void cast(at::Tensor &inp, at::Tensor &out, std::optional<at::Tensor>& scale, cudaStream_t stream);
// Overload without scale parameter
void cast(at::Tensor &inp, at::Tensor &out, cudaStream_t stream);


// post fp8 gate + up proj in Moe, fused silu mul quant for down proj
void fused_silu_mul_quant(at::Tensor &gemm_out, at::Tensor &swiglu_out, at::Tensor &scale, cudaStream_t stream);

// ============================================================================
// Addition operations (from addition.cuh)
// ============================================================================
void add(at::Tensor &a, at::Tensor &b, at::Tensor &out, cudaStream_t stream);

// ============================================================================
// Softmax operations (from softmax.cuh)
// ============================================================================
void softmax(at::Tensor &inp, int dim, cudaStream_t stream);

void vocab_softmax(at::Tensor &inp, at::Tensor &out, at::Tensor &seen_tokens, size_t cur_token,
                   std::optional<at::Tensor> &logprobs, float temperature, bool greedy, int top_k,
                   float top_p, float repetition_penalty, cudaStream_t stream);

// ============================================================================
// RMSNorm operations (from rmsnorm.cuh)
// ============================================================================
void zc_rmsnorm(at::Tensor &inp, std::optional<at::Tensor> &out, int dim, cudaStream_t stream,
    std::optional<at::Tensor> &residual, std::optional<at::Tensor> &affines, bool is_postnorm,
    float eps);


// l2 norm operations (from rmsnorm.cuh)

// ============================================================================
// RoPE operations (from rope.cuh)
// ============================================================================
void RoPE(at::Tensor &A, float rope_theta, bool interleaved, int seq_ind, cudaStream_t stream);

// ============================================================================
// Embedding operations (from embedding.cuh)
// ============================================================================
void embed_tokens(at::Tensor &tokens, at::Tensor &output, at::Tensor &weights, cudaStream_t stream);

// ============================================================================
// Mark seen tokens (from mark_seen.cuh)
// ============================================================================
void mark_seen_tokens(at::Tensor &seen_tokens, at::Tensor &token_inds, cudaStream_t stream);

// ============================================================================
// Matrix multiplication (from matmul.cuh)
// ============================================================================
void matmul(cublasLtHandle_t handle, at::Tensor &A, at::Tensor &B, std::optional<at::Tensor> &C,
            at::Tensor &D, void *alpha, void *beta, void *bias, cudaStream_t stream, bool rowMajorA,
            bool rowMajorB, bool transA, bool transB, int m, int n, int k, int batch_size_A, int batch_size_B,
            std::byte *workspace, size_t workspace_size);

// ============================================================================
// SwiGLU operations (from swiglu.cuh)
// ============================================================================
void swiglu(at::Tensor &input, at::Tensor &gate_weight, at::Tensor &linear_weight,
            at::Tensor &output, std::optional<at::Tensor> &residual, cudaStream_t stream);

// ============================================================================
// Attention operations (from hopper_attention.cuh)
// ============================================================================
void cutlass_attention_bf16_fp32(at::Tensor &Query, at::Tensor &Key, at::Tensor &Value,
                                  at::Tensor &Output, at::Tensor &lse, cudaStream_t stream);

// ============================================================================
// Layout operations (from layout.cuh)
// ============================================================================
void permute(at::Tensor &inp, at::Tensor &out, int dim1, int dim2, cudaStream_t stream);

// ============================================================================

// ============================================================================
// GDN Gating operations
// ============================================================================
template <typename input_t, typename output_t>
void gdn_gating(at::Tensor &A_log, at::Tensor &dt_bias, at::Tensor &a, at::Tensor &b, at::Tensor &beta, at::Tensor &g,
                int num_v_heads, int batch_size, int seqlen, cudaStream_t stream, float threshold = 20.0);



// ============================================================================
// GDN Cumsum
// ============================================================================
template <typename input_t>
void chunk_local_cumsum(at::Tensor &input, at::Tensor &output, int batch_size, int seq_len, int num_heads, bool head_first,
                        std::optional<at::Tensor> &cu_seqlens, std::optional<at::Tensor> &chunk_indices,
                        cudaStream_t stream = nullptr);

// ============================================================================
// JIT-compiled operations (from jit/api.hpp)
// ============================================================================

// FP8 GEMM operations
void fp8_gemm(std::pair<at::Tensor&, at::Tensor&> act,
              std::pair<at::Tensor&, at::Tensor&> weight, 
              at::Tensor& output,
              GemmType gemm_type,
              const std::string& compiled_dims, 
              int* grouped_layout,
              cudaStream_t& stream);

// GDN compute U and W
void bf16_gdn_compute_u_w(
    at::Tensor& k, 
    at::Tensor& v, 
    at::Tensor& u,
    at::Tensor& w,
    at::Tensor& beta,
    std::optional<at::Tensor> &gate,
    const std::string& compiled_dims, 
    cudaStream_t& stream,
    std::optional<at::Tensor>& cu_seqlens,
    std::optional<at::Tensor>& chunk_indices);

// GDN recurrent forward
void bf16_gdn_recurrent(
    at::Tensor& q,
    at::Tensor& k,
    at::Tensor& v,
    at::Tensor& state,
    at::Tensor& final_state,
    at::Tensor& out,
    std::optional<at::Tensor>& gate,
    at::Tensor& beta,
    const std::string& compiled_dims,
    cudaStream_t stream,
    std::optional<at::Tensor>& cu_seqlens,
    std::optional<at::Tensor>& num_accepted_tokens,
    bool is_initial_state,
    bool store_step_state,
    bool is_qk_norm);

// Chunked sequence state update
void bf16_chunked_seq_state_update(
    at::Tensor& k,
    at::Tensor& u,
    at::Tensor& w, 
    at::Tensor & state,
    at::Tensor& final_state,
    std::optional<at::Tensor>& gate,
    bool is_initial_state,
    bool output_final_state,
    const std::string& compiled_dims,
    cudaStream_t stream,
    std::optional<at::Tensor>& cu_seqlens,
    const uint32_t chunk_size = 64);

// GDN chunked compute O
void bf16_gdn_chunked_compute_O(
    at::Tensor& q,
    at::Tensor& state,
    at::Tensor& k,
    at::Tensor& u,
    at::Tensor& o,
    std::optional<at::Tensor>& gate,
    const std::string& compiled_dims,
    cudaStream_t stream,
    std::optional<at::Tensor>& cu_seqlens,
    std::optional<at::Tensor>& chunk_indices,
    std::optional<at::Tensor>& cu_chunks,
    const uint32_t chunk_size = 64);

// Zero-centered RMSNorm (JIT-compiled)
void zc_rmsnorm(at::Tensor &inp, std::optional<at::Tensor> &out, int dim, cudaStream_t stream,
                std::optional<at::Tensor> &residual,
                std::optional<at::Tensor> &affines,
                bool is_postnorm, float eps);


void last_dim_l2_norm(at::Tensor &inp, std::optional<at::Tensor> &out, float eps = 1e-6,
    cudaStream_t stream = nullptr);
// Conv1d operations
at::Tensor causal_conv1d_channellast_fwd(
    at::Tensor &input, 
    at::Tensor &weight,
    std::optional<at::Tensor> &bias,
    std::optional<at::Tensor> &initial_states,
    std::optional<at::Tensor> &final_states,
    std::optional<at::Tensor> &seq_idx, 
    int width,
    bool silu_activation, 
    cudaStream_t stream);

at::Tensor causal_conv1d_varlen_fwd(
    at::Tensor &input,
    at::Tensor &weight,
    std::optional<at::Tensor> &bias,
    at::Tensor &cu_seqlens,
    std::optional<at::Tensor> &initial_states,
    std::optional<at::Tensor> &final_states,
    int width, 
    bool silu_activation, 
    cudaStream_t stream);

void causal_conv1d_update(
    at::Tensor &input, 
    at::Tensor &conv_state, 
    at::Tensor &weight,
    at::Tensor& output,
    std::optional<at::Tensor> &bias,
    std::optional<at::Tensor> &conv_state_indices,
    std::optional<at::Tensor> &cache_seqlens, 
    std::optional<at::Tensor> &num_accepted_tokens,
    std::optional<at::Tensor> &cu_seqlens,
    int width,
    bool silu_activation,
    cudaStream_t stream);


    // prepare fp8 weights
void transpose_sf(at::Tensor &sf, at::Tensor &transposed_sf, cudaStream_t& stream);

at::Tensor transpose_to_mn_major(at::Tensor &input, cudaStream_t stream);

// ============================================================================
// All2All operations (from all2all/all2all.hpp)
// ============================================================================

void topk_logits(at::Tensor& logits, at::Tensor& output_indices, at::Tensor& output_values, 
    uint32_t * top_k_arr, uint32_t top_k_val, bool renormalize, cudaStream_t stream);

void a2a_dispatch(
    All2All& all2all,
    at::Tensor& out_expert_num_tokens,
    at::Tensor& out_expert_x,
    std::optional<at::Tensor>& out_expert_x_scale,
    at::Tensor& dp_x,
    std::optional<at::Tensor>& dp_x_scale,
    at::Tensor& indices,
    at::Tensor& weights,
    std::optional<at::Tensor>& bound_m,
    bool do_send = true,
    bool do_recv = true,
    cudaStream_t stream = nullptr
);

void a2a_combine(
    All2All& all2all,
    at::Tensor& out_tokens,
    at::Tensor& indices,
    at::Tensor& weights,
    at::Tensor& expert_y,
    std::optional<at::Tensor>& bound_m,
    bool do_send = true,
    bool do_recv = true,
    bool accumulate = false,
    cudaStream_t stream = nullptr
);

}  // namespace kernels
}  // namespace tiny_infer
