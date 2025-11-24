#ifdef TORCH_H
#define TORCH_H
#include <torch/torch.h>
#endif
#include <kernels/kernel.h>

// helper function
inline torch::Tensor from_custom_tensor(custom::Tensor & tensor) {

    std::vector<int64_t> shape = std::vector<int64_t>(tensor.shape.begin(), tensor.shape.begin() + tensor.ndim);
    at::IntArrayRef shape_ref(shape);
    torch::TensorOptions options = torch::TensorOptions();
    if (tensor.dtype == TensorDType::BF16) {
        options = options.dtype(torch::kBFloat16);
    } else if (tensor.dtype == TensorDType::FP16) {
        options = options.dtype(torch::kFloat16);
    } else {
        options = options.dtype(torch::kFloat32);
    }

    if (tensor.device >= 0) {
        options = options.device(torch::DeviceType::CUDA, tensor.device);
    }
    else {
        options = options.device(torch::DeviceType::CPU);
    }
    torch::Tensor torch_tensor = torch::from_blob(tensor.data, shape_ref, [](void*){}, options);
    return torch_tensor;
}


inline torch::Tensor torch_rope_implementation(torch::Tensor q) {
    int ndim = q.sizes().size();
    long batch_size = q.size(0);
    long num_heads = q.size(1);
    long seq_len = q.size(2);
    long D = q.size(3);
    torch::Tensor float_q = q.to(torch::kFloat32);
    torch::Tensor indices = torch::arange(D / 2, q.options().dtype(torch::kLong)).repeat_interleave(2, 0) * 2.0f / D;
    // torch::Tensor denominator = torch::pow(torch::tensor(rope_theta).to(float_q.options()), -1 * indices).repeat_interleave(seq_len, 0).reshape({seq_len, D});
    // this commented out version is wrong, since it will repeat denom[0] seq_len times, then denom[1] seq_len times, etc. either use repeat here, or just tile
    torch::Tensor denominator = torch::exp(-1 * indices * logf(1000000.0)).unsqueeze(0); // shape (1, D)
    torch::Tensor positions = torch::arange(seq_len, q.options()).to(torch::kFloat32);
    torch::Tensor omegas = positions.unsqueeze(-1) * denominator; //
    torch::Tensor evens = torch::arange(0, D, 2, q.options().dtype(torch::kLong)); // 10: 0, 2, 4, 6, 8
    torch::Tensor odds = torch::arange(1, D, 2, q.options().dtype(torch::kLong)); // 10 : 1, 3, 5, 7, 9
    // we only want to use the evens / odds as indices along
    // odds and evens are of shape (bs, num_heads, seq_len, D/2), get stacked into shape (bs, num_heads, seq_len, D/2, 2)
    auto odds_sel  = torch::index_select(float_q, 3, odds); 
    auto evens_sel = torch::index_select(float_q, 3, evens);
    torch::Tensor concat_tensors =
        torch::stack({-odds_sel, evens_sel}, -1)   // new dim at the very end, now [-q1, q0, -q3, q2, …]                 // move new dim to the front
        .reshape_as(q);                            // reshape to original shape
    torch::Tensor result = float_q * torch::cos(omegas).broadcast_to(q.sizes()) + concat_tensors * torch::sin(omegas).broadcast_to(q.sizes());
    return result.to(q.dtype());
}
inline custom::Tensor swiglu_forward(custom::Tensor & input, custom::Tensor& residual, custom::Tensor& gate_weight, custom::Tensor & up_weight, custom::Tensor & down_weight) {
    torch::Tensor input_tensor = from_custom_tensor(input);
    torch::Tensor gate_weight_tensor = from_custom_tensor(gate_weight);
    torch::Tensor up_weight_tensor = from_custom_tensor(up_weight);
    torch::Tensor down_weight_tensor = from_custom_tensor(down_weight);
    torch::Tensor residual_tensor = from_custom_tensor(residual);
    torch::Tensor gate_proj = torch::linear(input_tensor, gate_weight_tensor);
    torch::Tensor up_proj = torch::linear(input_tensor, up_weight_tensor);

    torch::Tensor gate = torch::sigmoid(gate_proj);
    torch::Tensor up = torch::mul(up_proj, gate);

    torch::Tensor output = torch::linear(up, down_weight_tensor) + residual_tensor;

    printf("torch cast to custom tensor\n");
    custom::Tensor out = custom::from_torch_tensor(output);
    printf("custom tensor from torch\n");
    return out;
}

inline custom::Tensor attention_forward(
    custom::Tensor& input,
    custom::Tensor& rms_norm_weight,
    custom::Tensor& query_weight,
    custom::Tensor& query_bias,
    custom::Tensor& key_weight,
    custom::Tensor& key_bias,
    custom::Tensor& value_weight,
    custom::Tensor& value_bias,
    custom::Tensor& out_weight
) {
    constexpr int head_dim = 64;
    torch::Tensor input_tensor = from_custom_tensor(input);
    torch::Tensor rms_norm_weight_tensor = from_custom_tensor(rms_norm_weight);
    torch::Tensor residual = input_tensor.clone();

    input_tensor = torch::rms_norm(input_tensor.to(torch::kFloat32), input_tensor.size(-1), rms_norm_weight_tensor, 1e-6);
    input_tensor = input_tensor.to(torch::kBFloat16);
    torch::Tensor query_weight_tensor = from_custom_tensor(query_weight);
    torch::Tensor key_weight_tensor = from_custom_tensor(key_weight);
    torch::Tensor value_weight_tensor = from_custom_tensor(value_weight);
    torch::Tensor query_bias_tensor = from_custom_tensor(query_bias);
    torch::Tensor key_bias_tensor = from_custom_tensor(key_bias);
    torch::Tensor value_bias_tensor = from_custom_tensor(value_bias);
    torch::Tensor out_weight_tensor = from_custom_tensor(out_weight);

    torch::Tensor query = torch::linear(input_tensor, query_weight_tensor );
    torch::Tensor key = torch::linear(input_tensor, key_weight_tensor );
    torch::Tensor value = torch::linear(input_tensor, value_weight_tensor );

    query = query + query_bias_tensor;
    key = key + key_bias_tensor;
    value = value + value_bias_tensor;


    query = query.reshape({query.size(0), query.size(1), query.size(2) / head_dim, head_dim});
    key = key.reshape({key.size(0), key.size(1), key.size(2) / head_dim, head_dim});
    value = value.reshape({value.size(0), value.size(1), value.size(2) / head_dim, head_dim});
    
    query = query.permute({0, 2, 1, 3});
    key = key.permute({0, 2, 1, 3});
    value = value.permute({0, 2, 1, 3});

    query = torch_rope_implementation(query);
    key = torch_rope_implementation(key);
    
    torch::Tensor attention_output = torch::scaled_dot_product_attention(query, key, value, {}, 0.0, true, std::nullopt, true);
    attention_output = attention_output.permute({0, 2, 1, 3});
    attention_output = attention_output.reshape({attention_output.size(0), attention_output.size(1), attention_output.size(2) * head_dim});
    attention_output = attention_output.to(torch::kBFloat16);
    torch::Tensor output = torch::linear(attention_output, out_weight_tensor); // shape (bs, num_heads, seq_len, head_dim)

    return custom::from_torch_tensor(output);
}