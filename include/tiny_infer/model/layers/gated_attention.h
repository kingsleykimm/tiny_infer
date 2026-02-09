#pragma once

#include "attention.h"
#include <vector>

struct GatedAttention : Attention {
    std::vector<int> devices;
    explicit GatedAttention()  = default;
    explicit GatedAttention(
        Linear& q_proj, Linear& k_proj, Linear& v_proj, Linear& o_proj, MLP& mlp, RMSNorm& input_ln, RMSNorm& post_attn_ln, bool is_gqa, bool use_graph,
        int num_q_heads, int num_kv_heads, int layer_ind, float rope_theta, float rms_norm_eps = 1e-6
    )  : Attention(q_proj, k_proj, v_proj, o_proj, mlp, input_ln, post_attn_ln, is_gqa, use_graph, num_q_heads, num_kv_heads, layer_ind, rope_theta, rms_norm_eps) {};
};
