#pragma once

#include "block.h"
#include "linear.h"
#include "mlp.h"
#include "rmsnorm.h"
#include "../kv_cache.h"
#include <memory>
#include <cuda_runtime.h>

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
