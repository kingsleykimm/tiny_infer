#ifndef MODULE_BLOCKS_H
#define MODULE_BLOCKS_H

#include "../utils/tensor.h"
#include "kernels/kernel.h"
#include <utility>

typedef struct cublasLtContext* cublasLtHandle_t;

struct Linear {
    int device = 0;
    TensorDType dtype;
    std::optional<custom::Weight> bias;
    size_t in_dim;
    size_t out_dim;
    custom::Weight weight; // shoud always have shape (out_dim, in_dim)
    explicit Linear() noexcept = default;       
    
    // delegating constructor
    explicit Linear(custom::Tensor& weight, std::optional<custom::Tensor> bias) noexcept : weight(std::move(weight)), bias(std::move(bias)) {
        this->device = this->weight.storage.device;
        this->in_dim = this->weight.storage.shape[1];
        this->out_dim = this->weight.storage.shape[0];
        this->dtype = this->weight.storage.dtype;
    }
    explicit Linear(custom::Tensor &init) noexcept : Linear(init, std::nullopt)  {};
    explicit Linear(custom::Tensor &weight, custom::Tensor &bias) noexcept : Linear(weight, std::make_optional<custom::Tensor>(std::move(bias))) {};
    custom::Tensor forward(custom::Tensor & input, cublasLtContext* handle, std::byte* workspace, size_t workspace_size, cudaStream_t stream);
};

struct LayerNorm{
    int device = 0;
    TensorDType dtype;
    size_t dim;
    custom::Weight weight;
    custom::Tensor forward(custom::Tensor & input, std::optional<custom::Tensor>&  residual,int dim, cudaStream_t stream);
    explicit LayerNorm() noexcept = default;
    explicit LayerNorm(custom::Tensor& init) noexcept : weight(std::move(init)) {
        this->device = this->weight.storage.device;
        this->dim = this->weight.storage.shape[this->weight.storage.ndim - 1];
        this->dtype = this->weight.storage.dtype;
    };
};

// swiglu version
struct MLP {
    int device = 0;
    TensorDType dtype;
    Linear up_proj;
    Linear down_proj;
    Linear gate_proj;
    custom::Tensor forward(custom::Tensor & input, cudaStream_t stream);
    explicit MLP() noexcept = default;
    explicit MLP(custom::Tensor up_weight, std::optional<custom::Tensor> up_bias, custom::Tensor down_weight, 
        std::optional<custom::Tensor> down_bias, custom::Tensor gate_weight, std::optional<custom::Tensor> gate_bias) noexcept :
        up_proj(up_weight, std::move(up_bias)), down_proj(down_weight, std::move(down_bias)), gate_proj(gate_weight, std::move(gate_bias)) {
            this->device = this->up_proj.device;
            this->dtype = this->up_proj.dtype;
        };
    explicit MLP (Linear& up_proj, Linear& down_proj, Linear& gate_proj) noexcept : up_proj(std::move(up_proj)), down_proj(std::move(down_proj)), gate_proj(std::move(gate_proj)) {};
};


struct Attention {
    int device = 0;
    TensorDType dtype;
    int layer_ind;
    size_t num_heads;
    size_t num_kv_heads;
    bool is_gqa = false;
    Linear q_proj;
    Linear k_proj;
    Linear v_proj;
    Linear o_proj;
    MLP mlp_gate;
    LayerNorm input_layernorm;
    LayerNorm post_attention_norm;
    custom::Tensor forward(custom::Tensor & input, size_t head_dim, cublasLtContext* handle, std::byte* workspace, size_t workspace_size, cudaStream_t stream);
    explicit Attention() noexcept = default;
    explicit Attention(
        Linear& q_proj, Linear& k_proj, Linear& v_proj, Linear& o_proj, MLP& mlp, LayerNorm& input_ln, LayerNorm& post_attn_ln, bool is_gqa,
        int num_q_heads, int num_kv_heads, int layer_ind
    ) noexcept : q_proj(std::move(q_proj)), k_proj(std::move(k_proj)), v_proj(std::move(v_proj)), o_proj(std::move(o_proj)), input_layernorm(std::move(input_ln)),
    post_attention_norm(std::move(post_attn_ln)), mlp_gate(std::move(mlp)), num_heads(num_q_heads), num_kv_heads(num_kv_heads), is_gqa(is_gqa), layer_ind(layer_ind) {
        this->device = this->q_proj.device;
        this->dtype = this->q_proj.dtype;
        if (num_q_heads > num_kv_heads) {
            is_gqa = true;
            assert (num_q_heads % num_kv_heads == 0);
        }
    };
};

#endif