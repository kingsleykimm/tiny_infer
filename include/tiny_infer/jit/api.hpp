#include "../jit/impls/sm90_fp8_gemm_1d2d.hpp"
#include "../jit/impls/sm90_bf16_gdn_recurrent.hpp"
#include <tiny_infer/utils/tensor.h>
#include <tiny_infer/jit/impls/sm90_bf16_compute_u_w.hpp>
#include <tiny_infer/jit/impls/sm90_bf16_chunked_seq_state.hpp>
#include <tiny_infer/jit/impls/sm90_bf16_gdn_chunked_compute_O.hpp>
#include "utils/layout.hpp"

// API functions to access underlying jit kernels. 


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

        HOST_ASSERT(act.first.ndim < 3, "A tensor for FP8 GEMM must have less than three dims");

        custom::Tensor sfa_mn_major = transform_sf_layout_mn(act.second, stream1);
        // weight is persistent
        // if we want, we can transform it to MN
        // weight.second = transform_sf_layout(weight.second, stream2);
        
        if (gemm_type == GemmType::Normal) {
            sm90_fp8_gemm_1d2d(act.first, weight.first, 
                sfa_mn_major, weight.second, output, 
                gemm_type, compiled_dims, stream1);
        }

        else if (gemm_type == GemmType::MGroupedContiguous) {
            HOST_ASSERT(grouped_layout != nullptr, "");
            sm90_fp8_grouped_gemm_1d2d_contiguous(act.first, weight.first, 
                sfa_mn_major, weight.second, output, 
                gemm_type, compiled_dims, grouped_layout, stream1);
        }
        
        else if (gemm_type == GemmType::MGroupedMasked) {
            HOST_ASSERT(grouped_layout != nullptr, "");
            sm90_fp8_grouped_gemm_1d2d_masked(act.first, weight.first, 
                sfa_mn_major, weight.second, output, 
                gemm_type, compiled_dims, grouped_layout, stream1);
        }
}


inline void bf16_gdn_compute_u_w(
    custom::Tensor& k, 
    custom::Tensor& v, 
    custom::Tensor& beta,
    const std::string& compiled_dims, 
    cudaStream_t& stream,
    std::vector<int> cu_seqlens = {}) {

        custom::Tensor u = custom::empty_like(v, TensorDType::BF16);
        custom::Tensor w = custom::empty_like(k, TensorDType::BF16);
        int major = device_prop->get_major_minor().first;
        if (major == 9) {
            sm90_bf16_compute_u_w(k, v, u, w, beta, compiled_dims, stream, cu_seqlens);
        }
    }

inline void sm90_bf16_gdn_recurrent(
    custom::Tensor& q,
    custom::Tensor& k,
    custom::Tensor& v,
    custom::Tensor& state,     // [batch, num_v_heads, shape_k, shape_v] hidden state
    custom::Tensor& out,       // [batch, num_v_heads, shape_v] output
    custom::Tensor& beta,
    const std::string& compiled_dims,
    cudaStream_t stream,
    std::vector<int> cu_seqlens,
    bool is_initial_state,
    bool is_qk_norm
);
    /*
    q has shape (B, T, H_K, D)
    k : (B, T, H_K, D)
    */

inline void bf16_chunked_seq_state_update(
    custom::Tensor& k, // (batch_size, seq_len, num_k_heads, k_head_dim) or (total_seq_len, num_k_heads, k_head_dim)
    custom::Tensor& u,
    custom::Tensor& w, 
    custom::Tensor& state,
    bool is_initial_state,
    const std::string& compiled_dims,
    cudaStream_t stream,
    std::vector<int> cu_seqlens = {},
    const uint32_t chunk_size = 64
) {
    bool is_var_len = cu_seqlens.size() > 0;
    int major = device_prop->get_major_minor().first;
    if (major == 9) {
        sm90_bf16_chunked_seq_state_update(k, u, w, state, is_initial_state, compiled_dims, stream, cu_seqlens, chunk_size);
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
    const std::string& compiled_dims,
    cudaStream_t stream,
    std::vector<int> cu_seqlens = {},
    const uint32_t chunk_size = 64
) {
    int major = device_prop->get_major_minor().first;
    if (major == 9) {
        sm90_bf16_gdn_chunked_compute_O(q, state, k, u, o, compiled_dims, stream, cu_seqlens, chunk_size);
    }
}