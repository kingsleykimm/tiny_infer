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
void cast(custom::Tensor &inp, custom::Tensor &out, std::optional<custom::Tensor>& scale, cudaStream_t stream);
// Overload without scale parameter
void cast(custom::Tensor &inp, custom::Tensor &out, cudaStream_t stream);


// post fp8 gate + up proj in Moe, fused silu mul quant for down proj
void fused_silu_mul_quant(custom::Tensor &gemm_out, custom::Tensor &swiglu_out, custom::Tensor &scale, cudaStream_t stream);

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
void zc_rmsnorm(custom::Tensor &inp, std::optional<custom::Tensor> &out, int dim, cudaStream_t stream,
    std::optional<custom::Tensor> &residual, std::optional<custom::Tensor> &affines, bool is_postnorm,
    float eps);


// l2 norm operations (from rmsnorm.cuh)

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

// ============================================================================
// GDN Gating operations
// ============================================================================
template <typename input_t, typename output_t>
void gdn_gating(custom::Tensor &A_log, custom::Tensor &dt_bias, custom::Tensor &a, custom::Tensor &b, custom::Tensor &beta, custom::Tensor &g,
                int num_v_heads, int batch_size, int seqlen, cudaStream_t stream, float threshold = 20.0);



// ============================================================================
// GDN Cumsum
// ============================================================================
template <typename input_t>
void chunk_local_cumsum(custom::Tensor &input, custom::Tensor &output, int batch_size, int seq_len, int num_heads, bool head_first,
                        std::optional<custom::Tensor> &cu_seqlens, std::optional<custom::Tensor> &chunk_indices,
                        cudaStream_t stream = nullptr);

// ============================================================================
// JIT-compiled operations (from jit/api.hpp)
// ============================================================================

// FP8 GEMM operations
void fp8_gemm(std::pair<custom::Tensor&, custom::Tensor&> act,
              std::pair<custom::Tensor&, custom::Tensor&> weight, 
              custom::Tensor& output,
              GemmType gemm_type,
              const std::string& compiled_dims, 
              int* grouped_layout,
              cudaStream_t& stream);

// GDN compute U and W
void bf16_gdn_compute_u_w(
    custom::Tensor& k, 
    custom::Tensor& v, 
    custom::Tensor& u,
    custom::Tensor& w,
    custom::Tensor& beta,
    std::optional<custom::Tensor> &gate,
    const std::string& compiled_dims, 
    cudaStream_t& stream,
    std::optional<custom::Tensor>& cu_seqlens,
    std::optional<custom::Tensor>& chunk_indices);

// GDN recurrent forward
void bf16_gdn_recurrent(
    custom::Tensor& q,
    custom::Tensor& k,
    custom::Tensor& v,
    custom::Tensor& state,
    custom::Tensor& final_state,
    custom::Tensor& out,
    std::optional<custom::Tensor>& gate,
    custom::Tensor& beta,
    const std::string& compiled_dims,
    cudaStream_t stream,
    std::optional<custom::Tensor>& cu_seqlens,
    std::optional<custom::Tensor>& num_accepted_tokens,
    bool is_initial_state,
    bool store_step_state,
    bool is_qk_norm);

// Chunked sequence state update
void bf16_chunked_seq_state_update(
    custom::Tensor& k,
    custom::Tensor& u,
    custom::Tensor& w, 
    custom::Tensor & state,
    custom::Tensor& final_state,
    std::optional<custom::Tensor>& gate,
    bool is_initial_state,
    bool output_final_state,
    const std::string& compiled_dims,
    cudaStream_t stream,
    std::optional<custom::Tensor>& cu_seqlens,
    const uint32_t chunk_size = 64);

// GDN chunked compute O
void bf16_gdn_chunked_compute_O(
    custom::Tensor& q,
    custom::Tensor& state,
    custom::Tensor& k,
    custom::Tensor& u,
    custom::Tensor& o,
    std::optional<custom::Tensor>& gate,
    const std::string& compiled_dims,
    cudaStream_t stream,
    std::optional<custom::Tensor>& cu_seqlens,
    std::optional<custom::Tensor>& chunk_indices,
    std::optional<custom::Tensor>& cu_chunks,
    const uint32_t chunk_size = 64);

// Zero-centered RMSNorm (JIT-compiled)
void zc_rmsnorm(custom::Tensor &inp, std::optional<custom::Tensor> &out, int dim, cudaStream_t stream,
                std::optional<custom::Tensor> &residual,
                std::optional<custom::Tensor> &affines,
                bool is_postnorm, float eps);


void last_dim_l2_norm(custom::Tensor &inp, std::optional<custom::Tensor> &out, float eps = 1e-6,
    cudaStream_t stream = nullptr);
// Conv1d operations
custom::Tensor causal_conv1d_channellast_fwd(
    custom::Tensor &input, 
    custom::Tensor &weight,
    std::optional<custom::Tensor> &bias,
    std::optional<custom::Tensor> &initial_states,
    std::optional<custom::Tensor> &final_states,
    std::optional<custom::Tensor> &seq_idx, 
    int width,
    bool silu_activation, 
    cudaStream_t stream);

custom::Tensor causal_conv1d_varlen_fwd(
    custom::Tensor &input,
    custom::Tensor &weight,
    std::optional<custom::Tensor> &bias,
    custom::Tensor &cu_seqlens,
    std::optional<custom::Tensor> &initial_states,
    std::optional<custom::Tensor> &final_states,
    int width, 
    bool silu_activation, 
    cudaStream_t stream);

void causal_conv1d_update(
    custom::Tensor &input, 
    custom::Tensor &conv_state, 
    custom::Tensor &weight,
    custom::Tensor& output,
    std::optional<custom::Tensor> &bias,
    std::optional<custom::Tensor> &conv_state_indices,
    std::optional<custom::Tensor> &cache_seqlens, 
    std::optional<custom::Tensor> &num_accepted_tokens,
    std::optional<custom::Tensor> &cu_seqlens,
    int width,
    bool silu_activation,
    cudaStream_t stream);


    // prepare fp8 weights
void transpose_sf(custom::Tensor &sf, custom::Tensor &transposed_sf, cudaStream_t& stream);

custom::Tensor transpose_to_mn_major(custom::Tensor &input, cudaStream_t stream);

// ============================================================================
// All2All operations (from all2all/all2all.hpp)
// ============================================================================

void topk_logits(custom::Tensor& logits, custom::Tensor& output_indices, custom::Tensor& output_values, 
    uint32_t * top_k_arr, uint32_t top_k_val, bool renormalize, cudaStream_t stream);

void a2a_dispatch(
    All2All& all2all,
    custom::Tensor& out_expert_num_tokens,
    custom::Tensor& out_expert_x,
    std::optional<custom::Tensor>& out_expert_x_scale,
    custom::Tensor& dp_x,
    std::optional<custom::Tensor>& dp_x_scale,
    custom::Tensor& indices,
    custom::Tensor& weights,
    std::optional<custom::Tensor>& bound_m,
    bool do_send = true,
    bool do_recv = true,
    cudaStream_t stream = nullptr
);

void a2a_combine(
    All2All& all2all,
    custom::Tensor& out_tokens,
    custom::Tensor& indices,
    custom::Tensor& weights,
    custom::Tensor& expert_y,
    std::optional<custom::Tensor>& bound_m,
    bool do_send = true,
    bool do_recv = true,
    bool accumulate = false,
    cudaStream_t stream = nullptr
);

}  // namespace kernels
}  // namespace tiny_infer
