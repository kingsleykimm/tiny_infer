#pragma once

#include <torch/torch.h>

#include <cmath>
#include <optional>

inline const at::Tensor& from_custom_tensor(const at::Tensor& tensor) {
    return tensor;
}

inline at::Tensor torch_rope_implementation(const at::Tensor& q) {
    const int64_t seq_len = q.size(2);
    const int64_t d = q.size(3);

    at::Tensor float_q = q.to(torch::kFloat32);
    at::Tensor indices = torch::arange(d / 2, q.options().dtype(torch::kLong)).repeat_interleave(2, 0) * 2.0f / d;
    at::Tensor denominator = torch::exp(-1 * indices * logf(1000000.0f)).unsqueeze(0);
    at::Tensor positions = torch::arange(seq_len, q.options()).to(torch::kFloat32);
    at::Tensor omegas = positions.unsqueeze(-1) * denominator;
    at::Tensor evens = torch::arange(0, d, 2, q.options().dtype(torch::kLong));
    at::Tensor odds = torch::arange(1, d, 2, q.options().dtype(torch::kLong));

    at::Tensor odds_sel = torch::index_select(float_q, 3, odds);
    at::Tensor evens_sel = torch::index_select(float_q, 3, evens);
    at::Tensor concat_tensors = torch::stack({-odds_sel, evens_sel}, -1).reshape_as(q);
    at::Tensor result =
        float_q * torch::cos(omegas).broadcast_to(q.sizes()) + concat_tensors * torch::sin(omegas).broadcast_to(q.sizes());
    return result.to(q.scalar_type());
}

inline at::Tensor swiglu_forward(
    const at::Tensor& input,
    const at::Tensor& residual,
    const at::Tensor& gate_weight,
    const at::Tensor& up_weight,
    const at::Tensor& down_weight) {
    at::Tensor gate_proj = torch::linear(input, gate_weight);
    at::Tensor up_proj = torch::linear(input, up_weight);
    at::Tensor gate = torch::sigmoid(gate_proj);
    at::Tensor up = torch::mul(up_proj, gate);
    return torch::linear(up, down_weight) + residual;
}

inline at::Tensor attention_forward(
    at::Tensor& input,
    at::Tensor& rms_norm_weight,
    at::Tensor& query_weight,
    at::Tensor& query_bias,
    at::Tensor& key_weight,
    at::Tensor& key_bias,
    at::Tensor& value_weight,
    at::Tensor& value_bias,
    at::Tensor& out_weight) {
    constexpr int head_dim = 64;
    at::Tensor input_tensor = input;
    input_tensor = torch::rms_norm(input_tensor.to(torch::kFloat32), input_tensor.size(-1), rms_norm_weight, 1e-6);
    input_tensor = input_tensor.to(torch::kBFloat16);

    at::Tensor query = torch::linear(input_tensor, query_weight) + query_bias;
    at::Tensor key = torch::linear(input_tensor, key_weight) + key_bias;
    at::Tensor value = torch::linear(input_tensor, value_weight) + value_bias;

    query = query.reshape({query.size(0), query.size(1), query.size(2) / head_dim, head_dim});
    key = key.reshape({key.size(0), key.size(1), key.size(2) / head_dim, head_dim});
    value = value.reshape({value.size(0), value.size(1), value.size(2) / head_dim, head_dim});

    query = query.permute({0, 2, 1, 3});
    key = key.permute({0, 2, 1, 3});
    value = value.permute({0, 2, 1, 3});

    query = torch_rope_implementation(query);
    key = torch_rope_implementation(key);

    at::Tensor attention_output = torch::scaled_dot_product_attention(query, key, value, {}, 0.0, true, std::nullopt, true);
    attention_output = attention_output.permute({0, 2, 1, 3});
    attention_output = attention_output.reshape({attention_output.size(0), attention_output.size(1), attention_output.size(2) * head_dim});
    attention_output = attention_output.to(torch::kBFloat16);
    return torch::linear(attention_output, out_weight);
}
