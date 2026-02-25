#pragma once
#include "../jit/impls/sm90_fp8_gemm_1d2d.hpp"
#include "../jit/impls/sm90_bf16_gdn_recurrent.hpp"
#include <tiny_infer/jit/impls/sm90_bf16_gemm.hpp>
#include <tiny_infer/utils/tensor.h>
#include <tiny_infer/jit/impls/sm90_bf16_compute_u_w.hpp>
#include <tiny_infer/jit/impls/sm90_bf16_chunked_seq_state.hpp>
#include <tiny_infer/jit/impls/sm90_bf16_gdn_chunked_compute_O.hpp>
#include <tiny_infer/jit/impls/conv1d.hpp>
#include <tiny_infer/jit/impls/rmsnorm.hpp>
#include "utils/layout.hpp"

// API functions to access underlying jit kernels.

namespace tiny_infer {
namespace jit {

// There is no batched FP8 gemm, i.e act.ndim < 3, since we are grouping tokens together for MoE,
// for non-MOE, batch dimensions can be absorbed into the M dimension anyways

// activation is expected to come already concatenated, need to write a kernel for that
inline void fp8_gemm(std::pair<custom::Tensor&, custom::Tensor&> act,
            std::pair<custom::Tensor&, custom::Tensor&> weight, 
            custom::Tensor& output,
            GemmType gemm_type,
            const std::string& compiled_dims, 
            int * grouped_layout,
            cudaStream_t& stream1) {

        if (gemm_type != GemmType::MGroupedMasked) {
            HOST_ASSERT(act.first.ndim < 3, "A tensor for FP8 GEMM must have less than three dims");
        }

        custom::Tensor sfa_mn_major = transform_sf_layout_mn(act.second, stream1);
        // weight is persistent
        // if we want, we can transform it to MN
        // weight.second = transform_sf_layout(weight.second, stream2);
        
        if (gemm_type == GemmType::Normal) {
            sm90_fp8_gemm_1d2d(act.first, weight.first, 
                sfa_mn_major, weight.second, output, 
                compiled_dims, stream1);
        }

        else if (gemm_type == GemmType::MGroupedContiguous) {
            HOST_ASSERT(grouped_layout != nullptr, "");
            sm90_fp8_grouped_gemm_1d2d_contiguous(act.first, weight.first, 
                sfa_mn_major, weight.second, output, 
                 compiled_dims, grouped_layout, stream1);
        }
        
        else if (gemm_type == GemmType::MGroupedMasked) {
            HOST_ASSERT(grouped_layout != nullptr, "");
            sm90_fp8_grouped_gemm_1d2d_masked(act.first, weight.first, 
                sfa_mn_major, weight.second, output, 
                 compiled_dims, grouped_layout, stream1);
        }
        else if (gemm_type == GemmType::Batched) {
            
        }
}

inline void bf16_gemm(
    custom::Tensor& A, 
    custom::Tensor& B, 
    std::optional<custom::Tensor>& C, 
    custom::Tensor& D, 
    GemmType gemm_type, 
    const std::string& compiled_dims, 
    int * grouped_layout, 
    cudaStream_t& stream) {

    if (gemm_type != GemmType::MGroupedMasked) {
        HOST_ASSERT(A.ndim < 3, "A tensor for BF16 GEMM must have less than three dims");
    }


    if (gemm_type == GemmType::Normal) {
        sm90_bf16_gemm(A, B, C, D, compiled_dims, stream);
    }

    else if (gemm_type == GemmType::MGroupedContiguous) {
        HOST_ASSERT(grouped_layout != nullptr, "");
        sm90_bf16_grouped_gemm_contiguous(A, B, D, compiled_dims, grouped_layout, stream);
    }
    
    else if (gemm_type == GemmType::MGroupedMasked) {
        HOST_ASSERT(grouped_layout != nullptr, "");
        sm90_bf16_grouped_gemm_masked(A, B, D, compiled_dims, grouped_layout, stream);
    }

    else if (gemm_type == GemmType::Batched) {
        HOST_ASSERT(A.ndim == 3, "A tensor for BF16 GEMM must have three dims");
    }
}


inline void bf16_gdn_compute_u_w(
    custom::Tensor& k, 
    custom::Tensor& v, 
    custom::Tensor& u,
    custom::Tensor& w,
    custom::Tensor& beta,
    std::optional<custom::Tensor> & gate,
    const std::string& compiled_dims, 
    cudaStream_t& stream,
    std::optional<custom::Tensor>& cu_seqlens,
    std::optional<custom::Tensor>& chunk_indices) {

        int major = device_prop->get_major_minor().first;
        if (major == 9) {
            sm90_bf16_compute_u_w(k, v, u, w, beta, gate,compiled_dims, stream, cu_seqlens, chunk_indices);
        }
    }

inline void bf16_gdn_recurrent(
    custom::Tensor& q,
    custom::Tensor& k,
    custom::Tensor& v,
    custom::Tensor& state,     // [batch, num_v_heads, shape_k, shape_v] hidden state
    custom::Tensor& final_state,
    custom::Tensor& out,       // [batch, num_v_heads, shape_v] output
    std::optional<custom::Tensor> & gate, // [batch, seq_len, num_v_heads] gating values
    custom::Tensor& beta,
    const std::string& compiled_dims,
    cudaStream_t stream,
    std::optional<custom::Tensor>& cu_seqlens,
    std::optional<custom::Tensor>& num_accepted_tokens,
    bool is_initial_state,
    bool store_step_state,
    bool is_qk_norm
) {
    int major = device_prop->get_major_minor().first;
    if (major == 9) {
        sm90_bf16_gdn_recurrent(q, 
            k, v, state, final_state, 
            out, gate, beta, compiled_dims,
             stream, cu_seqlens, num_accepted_tokens
             , is_initial_state, store_step_state, is_qk_norm);
    }
};
    /*
    q has shape (B, T, H_K, D)
    k : (B, T, H_K, D)
    */

inline void bf16_chunked_seq_state_update(
    custom::Tensor& k, // (batch_size, seq_len, num_k_heads, k_head_dim) or (total_seq_len, num_k_heads, k_head_dim)
    custom::Tensor& u,
    custom::Tensor& w, 
    custom::Tensor& state,
    custom::Tensor& final_state,
    std::optional<custom::Tensor>& gate,
    bool is_initial_state,
    bool output_final_state,
    const std::string& compiled_dims,
    cudaStream_t stream,
    std::optional<custom::Tensor>& cu_seqlens,
    const uint32_t chunk_size = 64
) {
    int major = device_prop->get_major_minor().first;
    HOST_ASSERT(output_final_state, "Final state must be provided if output_final_state is true");
    if (major == 9) {
        sm90_bf16_chunked_seq_state_update(k, u, w, state, final_state, gate, is_initial_state, output_final_state, compiled_dims, stream, cu_seqlens, chunk_size);
    }
};

// Computes chunked output for GDN: O_i = scale * Q_i @ S_i^T + (scale * Q_i @ K_i^T ⊙ M) @ U_i
// where M is a lower triangular mask
// q: (batch, seq_len, num_k_heads, shape_k) or (total_seq_len, num_k_heads, shape_k) for varlen
// state: (batch, num_chunks, num_v_heads, shape_v, shape_k) or (total_chunks, num_v_heads, shape_v, shape_k) for varlen
// k: (batch, seq_len, num_k_heads, shape_k) or (total_seq_len, num_k_heads, shape_k) for varlen
// u: (batch, seq_len, num_v_heads, shape_v) or (total_seq_len, num_v_heads, shape_v) for varlen
// o: (batch, seq_len, num_v_heads, shape_v) or (total_seq_len, num_v_heads, shape_v) for varlen
inline void bf16_gdn_chunked_compute_O(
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
    const uint32_t chunk_size = 64
) {
    int major = device_prop->get_major_minor().first;
    if (major == 9) {
        sm90_bf16_gdn_chunked_compute_O(q, state, k, u, o, gate, compiled_dims, stream, cu_seqlens, chunk_indices, cu_chunks, chunk_size);
    }
}

// ============================================================================
// Conv1d operations (JIT-compiled)
// Based on Tri Dao's causal-conv1d implementation
// ============================================================================

// Channel-last forward conv1d
// input: (batch, seqlen, dim) - channel last
// weight: (dim, width)
// output: (batch, seqlen, dim)
inline custom::Tensor causal_conv1d_channellast_fwd(
    custom::Tensor &input, 
    custom::Tensor &weight,
    std::optional<custom::Tensor> &bias,
    std::optional<custom::Tensor> &initial_states,
    std::optional<custom::Tensor> &final_states,
    std::optional<custom::Tensor> &seq_idx, 
    int width,
    bool silu_activation, 
    cudaStream_t stream) 
{
    return causal_conv1d_channellast_fwd_jit(input, weight, bias, initial_states, 
                                              final_states, seq_idx, width, 
                                              silu_activation, stream);
}

// Varlen forward conv1d for packed sequences
// input: (total_tokens, dim) - packed
// weight: (dim, width)
// cu_seqlens: (num_seqs + 1,) int32
// output: (total_tokens, dim)
inline custom::Tensor causal_conv1d_varlen_fwd(
    custom::Tensor &input,
    custom::Tensor &weight,
    std::optional<custom::Tensor> &bias,
    custom::Tensor &cu_seqlens,
    std::optional<custom::Tensor> &initial_states,
    std::optional<custom::Tensor> &final_states,
    int width, 
    bool silu_activation, 
    cudaStream_t stream) 
{
    return causal_conv1d_varlen_fwd_jit(input, weight, bias, cu_seqlens, 
                                         initial_states, final_states, width, 
                                         silu_activation, stream);
}

// Conv1d update kernel (for decoding)
// input: (batch, seqlen, dim) - channel last
// conv_state: (batch, state_len, dim)
// weight: (dim, width)
// output: (batch, seqlen, dim)
/*
Decode stage update for the causal conv1d state.
If we are in spec decoding, we are also cleaning the state so that each conv_state per batch only has up to the number of accepted tokens, and we are
also computing the next forward pass.
The input will have shape (batch, num_draft_tokens, dim), and the output will be (batch, 1, dim)

If we are in normal decode, we are just updating the state, with seqlen == 1

We also use this in the spec verify stage, where the input is (batch, num_draft_tokens, dim) and the output is (batch, num_draft_tokens, dim)

The typing is void because we want to explicitly set the shape of the output tensor when spec decoding.
*/
inline void causal_conv1d_update(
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
    cudaStream_t stream) 
{
    causal_conv1d_update_jit(input, conv_state, output, weight, bias, 
                                     conv_state_indices, cache_seqlens, 
                                     num_accepted_tokens, cu_seqlens, width, 
                                     silu_activation, stream);
}

inline void transpose_sf(custom::Tensor &sf, custom::Tensor &transposed_sf, cudaStream_t& stream) {
    int major = device_prop->get_major_minor().first;
    if (major == 9) {
        sm90_transpose_sf(sf, transposed_sf, stream);
    }
}

inline custom::Tensor transpose_to_mn_major(custom::Tensor &input, cudaStream_t stream, uint32_t alignment = 16) {
    HOST_ASSERT(input.ndim >= 2, "Input must have at least two dimensions");
    HOST_ASSERT(input.major != Major::MN, "Input must not be in MN major");
    size_t mn = input.size(-2);
    size_t k = input.size(-1);

    size_t aligned_mn = ti_align(mn, alignment / get_type_size(input.dtype));
    size_t num_groups = 1;
    std::vector<size_t> out_shape = std::vector<size_t>(input.shape.begin(), input.shape.begin() + input.ndim - 2);
    for (size_t i = 0; i < input.ndim - 2; i++) {
        num_groups *= input.size(i);
    }
    out_shape.push_back(aligned_mn);
    out_shape.push_back(k);
    custom::Tensor out = custom::empty(out_shape, input.dtype, input.device, stream);
    if (input.dtype == TensorDType::FP32) {
        sm90_transpose_fp32(input.get_data<float>(), out.get_data<float>(), 
        mn, k, num_groups, alignment, stream);
    } else if (input.dtype == TensorDType::BF16) {
        sm90_transpose_bf16(input.get_data<__nv_bfloat16>(), out.get_data<__nv_bfloat16>(), 
        mn, k, num_groups, alignment, stream);
    } else {
        HOST_ERROR("transpose: unsupported dtype (only FP32 and BF16)");
    }

    out.major = Major::MN;

    out.strides[out.ndim - 2] = 1;
    out.strides[out.ndim - 1] = aligned_mn;

    // stride swapping, we don't change shapes
    return out;
}

// ============================================================================
// Zero-centered RMSNorm (JIT-compiled)
// ============================================================================
inline void zc_rmsnorm(custom::Tensor &inp, std::optional<custom::Tensor> &out, int dim, cudaStream_t stream,
                       std::optional<custom::Tensor> &residual,
                       std::optional<custom::Tensor> &affines,
                       bool is_postnorm, float eps = 1e-6) {
    if (dim < 0) dim += inp.ndim;
    size_t num_rows = 1;
    for (size_t i = 0; i < inp.ndim - 1; i++) num_rows *= inp.size(i);
    size_t hidden_dim = inp.size(-1);
    bool has_affines = affines.has_value();
    bool has_residual = residual.has_value();

    std::string input_dtype;
    if (inp.dtype == TensorDType::FP32) {
        input_dtype = "float";
    } else if (inp.dtype == TensorDType::BF16) {
        input_dtype = "__nv_bfloat16";
    } else {
        HOST_ERROR("zc_rmsnorm: unsupported dtype (only FP32 and BF16)");
    }

    std::string output_dtype = input_dtype;
    if (out.has_value()) {
        if (out->dtype == TensorDType::FP32) {
            output_dtype = "float";
        } else if (out->dtype == TensorDType::BF16) {
            output_dtype = "__nv_bfloat16";
        } else {
            HOST_ERROR("zc_rmsnorm: unsupported dtype (only FP32 and BF16)");
        }
    }

    void* inp_ptr = inp.data;
    void* residual_ptr = has_residual ? residual->data : nullptr;
    void* affines_ptr = has_affines ? affines->data : nullptr;

    zc_rmsnorm_jit(inp_ptr, out.has_value() ? out->data : nullptr, residual_ptr, affines_ptr,
                   is_postnorm, has_affines, has_residual,
                   num_rows, hidden_dim, eps,
                   input_dtype, output_dtype,  stream);
}

}  // namespace jit
}  // namespace tiny_infer