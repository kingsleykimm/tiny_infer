#pragma once

#include "block.h"
#include "linear.h"
#include "rmsnorm.h"
#include "../kv_cache.h"
#include <utility>
#include <vector>
#include <optional>
#include <cuda_runtime.h>

struct GatedDeltaNet : Block {
    std::vector<int> devices;
    // config information
    size_t k_head_dim;
    size_t v_head_dim;
    size_t num_k_heads;
    size_t num_v_heads;
    size_t group_size;
    // Weights
    custom::Weight A_log;
    custom::Weight conv1d;
    custom::Weight dt_bias;
    RMSNorm input_layernorm;
    Linear qkvz_proj; // this can be split as well, but it looks like Qwen3-Next unifies it
    Linear ba_proj; // alpha beta proj
    custom::Weight qk_norm;
    Linear out_proj;
    RMSNorm post_attention_norm;
    explicit GatedDeltaNet()  = default;

    explicit GatedDeltaNet(
        size_t k_head_dim,
        size_t v_head_dim,
        size_t num_k_heads,
        size_t num_v_heads,
        at::Tensor& A_log,
        at::Tensor& conv1d,
        RMSNorm& input_layernorm,
        Linear& qkvz_proj, Linear& ba_proj, at::Tensor& qk_norm, Linear& out_proj, RMSNorm& post_attention_norm
    )  : A_log(std::move(A_log)), conv1d(std::move(conv1d)), input_layernorm(std::move(input_layernorm)), qkvz_proj(std::move(qkvz_proj)), ba_proj(std::move(ba_proj)), qk_norm(std::move(qk_norm)), out_proj(std::move(out_proj)), post_attention_norm(std::move(post_attention_norm)), k_head_dim(k_head_dim), v_head_dim(v_head_dim), num_k_heads(num_k_heads), num_v_heads(num_v_heads) {
        this->device = this->qkvz_proj.device;
        this->dtype = this->qkvz_proj.dtype;
        this->group_size = num_v_heads / num_k_heads;
        this->dt_bias = custom::Weight(custom::ones({num_v_heads}, from_torch_type(this->dtype), this->device));


    }

    /*
    A_log is of shape (num_v_heads // tp_size)
    a is shape (..., num_v_heads // tp_size)
    b is of shape (..., num_v_heads // tp_size)

    Implements -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
    and beta = b.sigmoid()
    */
    static std::pair<at::Tensor, at::Tensor> fused_gdn_gating(
        at::Tensor& A_log,
        at::Tensor& dt_bias,
        at::Tensor& a,
        at::Tensor& b,
        bool is_var_len,
        cudaStream_t stream
    );

    static std::pair<at::Tensor, at::Tensor> recurrent_forward(
        at::Tensor& query,
        at::Tensor& key,
        at::Tensor& value,
        at::Tensor & state,
        at::Tensor &beta,
        at::Tensor &gate,
        std::optional<at::Tensor> & cu_seqlens, // has to be a device pointer
        std::optional<at::Tensor> & num_accepted_tokens,
        InferenceMode inference_mode,
        cudaStream_t stream,
        bool is_qk_norm = false
    );


    static std::pair<at::Tensor, at::Tensor> chunked_forward(
        at::Tensor& query,
        at::Tensor& key,
        at::Tensor& value,
        at::Tensor &beta,
        at::Tensor &gate,
        std::optional<at::Tensor> & state,
        std::optional<at::Tensor> & cu_seqlens, // has to be a device pointer
        std::optional<at::Tensor> & chunk_indices, // this must be a device pointer
        std::optional<at::Tensor> & cu_chunks,
        cudaStream_t stream) ;
};
