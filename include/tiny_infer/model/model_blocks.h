#pragma once

#include "../utils/tensor.h"
#include "kv_cache.h"
#include <cstddef>
#include <memory>
#include <optional>
#include <string>

typedef struct cublasLtContext* cublasLtHandle_t;


struct Block {
    int device = -1;
    std::string name;
    TensorDType dtype;
    void print();
    explicit Block()  = default;
    void to(int device);
};


struct Embedding : Block {
    custom::Weight weight;
    void print() {
        printf("%s\n, shape: %s, dtype: %s\n", this->name.c_str(), this->weight.storage.shape_to_string().c_str(), type_to_string(this->dtype).c_str());
    }
    custom::Tensor forward(custom::Tensor & input, cudaStream_t stream = nullptr);
    explicit Embedding()  = default;
    explicit Embedding(custom::Tensor& weight)  : weight(std::move(weight)) {
        this->device = this->weight.storage.device;
        this->dtype = this->weight.storage.dtype;
    }
    void to (int device) {
        this->weight.to(device);
        this->device = device;
    }
};

struct Linear : Block {
    std::optional<custom::Weight> bias;
    size_t in_dim;
    size_t out_dim;
    custom::Weight weight; // shoud always have shape (out_dim, in_dim)
    void to (int device) {
        this->weight.to(device);
        if (this->bias.has_value()) {
            this->bias->to(device);
        }
        this->device = device;
    }
    explicit Linear()  = default;       
    void print() {
        printf("%s\n, shape: %s, dtype: %s\n", this->name.c_str(), this->weight.storage.shape_to_string().c_str(), type_to_string(this->dtype).c_str());
    }
    // delegating constructor
    explicit Linear(custom::Tensor& weight, std::optional<custom::Tensor> bias)  : weight(std::move(weight)), bias(std::move(bias)) {
        this->device = this->weight.storage.device;
        this->in_dim = this->weight.storage.shape[1];
        this->out_dim = this->weight.storage.shape[0];
        this->dtype = this->weight.storage.dtype;
    }
    explicit Linear(custom::Tensor &init)  : Linear(init, std::nullopt)  {};
    explicit Linear(custom::Tensor &weight, custom::Tensor &bias)  : Linear(weight, std::make_optional<custom::Tensor>(std::move(bias))) {};
    custom::Tensor forward(custom::Tensor & input, cublasLtContext* handle, std::byte* workspace, size_t workspace_size, cudaStream_t stream, bool cast_back = true );
    custom::Tensor forward(custom::Tensor & input, std::optional<custom::Tensor>& residual, cublasLtContext* handle, std::byte* workspace, size_t workspace_size, cudaStream_t stream, bool cast_back = true);
};

struct RMSNorm : Block {
    size_t dim;
    custom::Weight weight;
    float eps;
    void to (int device) {
        this->weight.to(device);
        this->device = device;
    }
    void print() {
        printf("%s\n, shape: %s, dtype: %s\n", this->name.c_str(), this->weight.storage.shape_to_string().c_str(), type_to_string(this->dtype).c_str());
    }
    custom::Tensor forward(custom::Tensor & input, std::optional<custom::Tensor>&  residual, bool is_prenorm, int dim, float eps, cudaStream_t stream);
    explicit RMSNorm()  = default;
    explicit RMSNorm(custom::Tensor& init, float eps = 1e-6)  : weight(std::move(init)), eps(eps) {
        this->device = this->weight.storage.device;
        this->dim = this->weight.storage.shape[this->weight.storage.ndim - 1];
        this->dtype = this->weight.storage.dtype;
    };
};

// swiglu version
struct MLP : Block {
    Linear up_proj;
    Linear down_proj;
    Linear gate_proj;
    void to (int device) {
        this->up_proj.to(device);
        this->down_proj.to(device);
        this->gate_proj.to(device);
        this->device = device;
    }
    void print() {
        printf("%s\n", this->name.c_str());
        up_proj.print();
        down_proj.print();
        gate_proj.print();
    }
    custom::Tensor forward(custom::Tensor & input, std::optional<custom::Tensor>& residual, cublasLtContext* handle, std::byte* workspace, size_t workspace_size, cudaStream_t stream);
    explicit MLP()  = default;
    explicit MLP(custom::Tensor up_weight, std::optional<custom::Tensor> up_bias, custom::Tensor down_weight, 
        std::optional<custom::Tensor> down_bias, custom::Tensor gate_weight, std::optional<custom::Tensor> gate_bias)  :
        up_proj(up_weight, std::move(up_bias)), down_proj(down_weight, std::move(down_bias)), gate_proj(gate_weight, std::move(gate_bias)) {
            this->device = this->up_proj.device;
            this->dtype = this->up_proj.dtype;
        };
    explicit MLP (Linear& up_proj, Linear& down_proj, Linear& gate_proj)  : up_proj(std::move(up_proj)), down_proj(std::move(down_proj)), gate_proj(std::move(gate_proj)) {};
};

struct SharedExpert : MLP {
    custom::Weight gate_weight;
};


struct Attention : Block {
    bool interleaved = false;
    int layer_ind;
    size_t num_heads;
    size_t num_kv_heads;
    bool is_gqa = false;
    cudaGraph_t graph;
    bool use_graph = false;
    bool graph_created;
    Linear q_proj;
    Linear k_proj;
    Linear v_proj;
    Linear o_proj;
    MLP mlp_gate;
    RMSNorm input_layernorm;
    RMSNorm post_attention_norm;
    void to (int device) {
        this->q_proj.to(device);
        this->k_proj.to(device);
        this->v_proj.to(device);
        this->o_proj.to(device);
        this->input_layernorm.to(device);
        this->post_attention_norm.to(device);
        this->device = device;
    }
    void print() {
        printf("%s\n", this->name.c_str());
        q_proj.print();
        k_proj.print();
        v_proj.print();
        o_proj.print();
        mlp_gate.print();
        input_layernorm.print();
        post_attention_norm.print();
        printf("num_heads: %zu, num_kv_heads: %zu, is_gqa: %s, layer_ind: %d\n", this->num_heads, this->num_kv_heads, this->is_gqa ? "true" : "false", this->layer_ind);
    }
    custom::Tensor forward(custom::Tensor & input, std::shared_ptr<CacheLayer> cache_layer, size_t head_dim, float rope_theta, cublasLtContext* handle, std::byte* workspace, size_t workspace_size, StreamPool& streams);
    explicit Attention()  = default;
    explicit Attention(
        Linear& q_proj, Linear& k_proj, Linear& v_proj, Linear& o_proj, MLP& mlp, RMSNorm& input_ln, RMSNorm& post_attn_ln, bool is_gqa, bool use_graph,
        int num_q_heads, int num_kv_heads, int layer_ind, float rope_theta, float rms_norm_eps = 1e-6
    )  : q_proj(std::move(q_proj)), k_proj(std::move(k_proj)), v_proj(std::move(v_proj)), o_proj(std::move(o_proj)), input_layernorm(std::move(input_ln)),
    post_attention_norm(std::move(post_attn_ln)), mlp_gate(std::move(mlp)), num_heads(num_q_heads), num_kv_heads(num_kv_heads), is_gqa(is_gqa), layer_ind(layer_ind), use_graph(use_graph) {
        this->device = this->q_proj.device;
        this->dtype = this->q_proj.dtype;
        if (num_q_heads > num_kv_heads) {
            is_gqa = true;
            assert (num_q_heads % num_kv_heads == 0);
        }
        this->input_layernorm.eps = rms_norm_eps;
        this->post_attention_norm.eps = rms_norm_eps;
        this->graph_created = false;
    };
};

struct MixtureOfExperts : Block {

    std::vector<int> devices;
    int num_experts;
    int num_shared_experts;
    std::vector<MLP> experts;
    std::vector<MLP> shared_experts;
    explicit MixtureOfExperts()  = default;
};

struct GatedAttention : Attention {
    std::vector<int> devices;
    MixtureOfExperts moe;
    explicit GatedAttention()  = default;
    explicit GatedAttention(
        Linear& q_proj, Linear& k_proj, Linear& v_proj, Linear& o_proj, MLP& mlp, RMSNorm& input_ln, RMSNorm& post_attn_ln, bool is_gqa, bool use_graph,
        int num_q_heads, int num_kv_heads, int layer_ind, float rope_theta, float rms_norm_eps = 1e-6
    )  : Attention(q_proj, k_proj, v_proj, o_proj, mlp, input_ln, post_attn_ln, is_gqa, use_graph, num_q_heads, num_kv_heads, layer_ind, rope_theta, rms_norm_eps) {};
};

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
        custom::Tensor& A_log,
        custom::Tensor& conv1d,
        RMSNorm& input_layernorm,
        Linear& qkvz_proj, Linear& ba_proj, custom::Tensor& qk_norm, Linear& out_proj, RMSNorm& post_attention_norm
    )  : A_log(std::move(A_log)), conv1d(std::move(conv1d)), input_layernorm(std::move(input_layernorm)), qkvz_proj(std::move(qkvz_proj)), ba_proj(std::move(ba_proj)), qk_norm(std::move(qk_norm)), out_proj(std::move(out_proj)), post_attention_norm(std::move(post_attention_norm)), k_head_dim(k_head_dim), v_head_dim(v_head_dim), num_k_heads(num_k_heads), num_v_heads(num_v_heads) {
        this->device = qkvz_proj.device;
        this->dtype = qkvz_proj.dtype;
        this->group_size = num_v_heads / num_k_heads;
        this->dt_bias = custom::Weight(custom::ones({num_v_heads}, this->dtype, this->device));


    }

    /*
    A_log is of shape (num_v_heads // tp_size)
    a is shape (..., num_v_heads // tp_size)
    b is of shape (..., num_v_heads // tp_size)
    
    Implements -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
    and beta = b.sigmoid()
    */
    static std::pair<custom::Tensor, custom::Tensor> fused_gdn_gating(
        custom::Tensor& A_log,
        custom::Tensor& a,
        custom::Tensor& b,
        bool is_var_len,
        cudaStream_t stream
    );

    static std::pair<custom::Tensor, custom::Tensor> recurrent_forward(
        custom::Tensor& query,
        custom::Tensor& key,
        custom::Tensor& value,
        custom::Tensor & state,
        custom::Tensor &beta,
        std::optional<custom::Tensor> &gate,
        std::optional<custom::Tensor> & cu_seqlens, // has to be a device pointer
        std::optional<custom::Tensor> & num_accepted_tokens,
        InferenceMode inference_mode,
        cudaStream_t stream,
        bool is_qk_norm = false
    );


    static custom::Tensor chunked_forward(
        custom::Tensor& query,
        custom::Tensor& key,
        custom::Tensor& value,
        custom::Tensor &beta,
        custom::Tensor &g,
        custom::Tensor & state,
        std::vector<int> cu_seqlens, // has to be a device pointer
        StreamPool& streams);
};