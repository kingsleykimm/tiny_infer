#include "kernels/kernel.h"
#include "test_utils.h"
#include "model/model_blocks.h"
#include "../qwen2c/utils/cublas_common.h"
#include <ATen/ops/_cudnn_attention_forward.h>
#include <c10/core/DeviceType.h>
#include <c10/core/Layout.h>
#include <c10/core/ScalarType.h>
#include <c10/core/TensorOptions.h>
#include <torch/nn/functional/linear.h>
#include <torch/nn/functional/normalization.h>
#include <torch/nn/options/normalization.h>
#include <torch/types.h>


#ifndef TORCH_H
#define TORCH_H
#include "torch/torch.h"
#endif
#include <c10/util/BFloat16.h>
#include <vector>

using test_utils::shape_to_string;
using test_utils::to_size_t_dims;

namespace {

struct AttentionResult {
    bool output_pass;
    bool lse_pass;
};
torch::Tensor torch_rope_implementation(torch::Tensor q, float rope_theta) {
    int ndim = q.sizes().size();
    long batch_size = q.size(0);
    long num_heads = q.size(1);
    long seq_len = q.size(2);
    long D = q.size(3);
    torch::Tensor float_q = q.to(torch::kFloat32);
    torch::Tensor indices = torch::arange(D / 2, q.options().dtype(torch::kLong)).repeat_interleave(2, 0) * 2.0f / D;
    // torch::Tensor denominator = torch::pow(torch::tensor(rope_theta).to(float_q.options()), -1 * indices).repeat_interleave(seq_len, 0).reshape({seq_len, D});
    torch::Tensor denominator = torch::exp(-1 * indices * logf(rope_theta)).unsqueeze(0); // shape (1, D)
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
template <typename TorchScalar, typename TensorScalar>
AttentionResult run_attention_case(const std::vector<int64_t> &shape,
                                   torch::ScalarType torch_dtype,
                                   TensorDType tensor_dtype,
                                   bool use_wmma) {
    const auto options =
        torch::TensorOptions().device(torch::kCUDA).dtype(torch_dtype);
    const std::vector<int64_t> lse_shape = {shape[0], shape[1], shape[2]};

    torch::Tensor Q = torch::rand(shape, options);
    torch::Tensor K = torch::rand(shape, options);
    torch::Tensor V = torch::rand(shape, options);
    torch::Tensor O = torch::empty(shape, options);
    torch::Tensor lse = torch::empty(lse_shape, options.dtype(torch::kFloat32));
    
    // qkT = torch::softmax(qkT, -1);
    
    auto torch_result =
        torch::_scaled_dot_product_flash_attention(Q, K, V, /*dropout_p=*/0,
                                                   /*is_causal=*/true);
    torch::Tensor expected_O = std::get<0>(torch_result);
    torch::Tensor expected_lse = std::get<1>(torch_result);

    const std::vector<size_t> dims = to_size_t_dims(shape);
    auto *q_ptr =
        reinterpret_cast<TensorScalar *>(Q.data_ptr<TorchScalar>());
    auto *k_ptr =
        reinterpret_cast<TensorScalar *>(K.data_ptr<TorchScalar>());
    auto *v_ptr =
        reinterpret_cast<TensorScalar *>(V.data_ptr<TorchScalar>());
    auto *o_ptr =
        reinterpret_cast<TensorScalar *>(O.data_ptr<TorchScalar>());

    custom::Tensor tensQ(dims, static_cast<int>(dims.size()),
                 reinterpret_cast<std::byte *>(q_ptr), /*owns_memory=*/false,
                 /*device=*/0, /*rank=*/0, tensor_dtype);
    custom::Tensor tensK(dims, static_cast<int>(dims.size()),
                 reinterpret_cast<std::byte *>(k_ptr), false, 0, 0,
                 tensor_dtype);
    custom::Tensor tensV(dims, static_cast<int>(dims.size()),
                 reinterpret_cast<std::byte *>(v_ptr), false, 0, 0,
                 tensor_dtype);
    custom::Tensor tensO(dims, static_cast<int>(dims.size()),
                 reinterpret_cast<std::byte *>(o_ptr), false, 0, 0,
                 tensor_dtype);
    const std::vector<size_t> lse_dims = to_size_t_dims(lse_shape);
    custom::Tensor tens_lse(lse_dims, static_cast<int>(lse_dims.size()),
                    reinterpret_cast<std::byte *>(lse.data_ptr<float>()), false,
                    0, 0, TensorDType::FP32);

    // attention(tensQ, tensK, tensV, tensO, tens_lse, "vanilla", nullptr, use_wmma);
    cutlass_attention_bf16_fp32(tensQ, tensK, tensV, tensO, tens_lse, NULL);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    
    // test_utils::inspect_tensor(expected_O, 0, 64);
    // test_utils::inspect_tensor(tensO, 0, 64);

    // test_utils::inspect_tensor(expected_O, 64, 80);
    // test_utils::inspect_tensor(tensO, 64, 80);

    constexpr double atol = 1e-2;
    constexpr double rtol = 1e-2;
    bool output_pass = test_utils::check_tensor_close<__nv_bfloat16>(expected_O, tensO, atol, rtol);
    bool lse_pass = test_utils::check_tensor_close<float>(expected_lse, tens_lse, atol, rtol);

    if (!output_pass) {
        const float mean_diff =
            torch::abs(expected_O - O).mean().item().toFloat();
        printf("  Output diff avg abs: %.6f\n", mean_diff);
    }
    else {
        printf("  Output passed\n");
        printf("  Output diff avg abs: %.6f\n", 0.0);
    }
    if (!lse_pass) {
        const float mean_diff =
            torch::abs(expected_lse - lse).mean().item().toFloat();
        printf("  LSE diff avg abs: %.6f\n", mean_diff);
    }

    return {output_pass, lse_pass};
}

auto torch_attention_layer(torch::Tensor &input, 
    torch::Tensor &W_Q, torch::Tensor &bias_Q,
    torch::Tensor &W_K, torch::Tensor &bias_K,
    torch::Tensor &W_V, torch::Tensor &bias_V,
    torch::Tensor &W_O, torch::Tensor &bias_O,
    torch::Tensor &pre_ln_affines, torch::Tensor &post_ln_affines,
    torch::Tensor &up_proj, torch::Tensor &gate_proj, torch::Tensor &down_proj, int num_q_heads, int num_kv_heads, float rms_norm_eps,
float rope_theta) {

    auto residual = input.clone();

    torch::Tensor activation = torch::rms_norm(input, {input.size(-1)}, pre_ln_affines);
    // input is shape (bs, seq_len, num_heads * head_dim), W_q is shape (out_dim, in_dim)
    auto Q = torch::nn::functional::linear(activation, W_Q, bias_Q);
    auto K = torch::nn::functional::linear(activation, W_K, bias_K);
    auto V = torch::nn::functional::linear(activation, W_V, bias_V);
    int batch_size = input.sizes()[0];
    int seq_len = input.sizes()[1];
    int hidden_dim = input.sizes()[2];
    int q_head_dim = Q.sizes()[2] / num_q_heads;
    int kv_head_dim = V.sizes()[2] / num_kv_heads;

    assert (q_head_dim == kv_head_dim);
    Q = Q.view({batch_size, seq_len, num_q_heads, q_head_dim});
    K = K.view({batch_size, seq_len, num_kv_heads, kv_head_dim});
    V = V.view({batch_size, seq_len, num_kv_heads, kv_head_dim});

    Q = Q.permute({0, 2, 1, 3});
    K = K.permute({0, 2, 1, 3});
    V = V.permute({0, 2, 1, 3});

    Q = torch_rope_implementation(Q, rope_theta);
    K = torch_rope_implementation(K, rope_theta);
    // V = torch_rope_implementation(V, rope_theta);
    
    auto attention_result = torch::_scaled_dot_product_flash_attention(Q, K, V, /*dropout_p=*/0,
                                                                       /*is_causal=*/true);
    auto O = std::get<0>(attention_result);
    auto lse = std::get<1>(attention_result);
    O = O.permute({0, 2, 1, 3}).reshape({batch_size, seq_len, hidden_dim}).contiguous();
    O = torch::nn::functional::linear(O, W_O);
    O = O + residual;
    residual = O.clone();
    O = torch::rms_norm(O, {O.size(-1)}, post_ln_affines);
    auto gate_result = torch::nn::functional::linear(O, gate_proj);
    auto up_result = torch::nn::functional::linear(O, up_proj);
    O = up_result * torch::silu(gate_result);
    O = torch::nn::functional::linear(O, down_proj);
    O = O + residual;
    test_utils::inspect_tensor(O, 0, 10);
    return std::make_tuple(O);
}

void test_attention_forward_bf16() {    
    constexpr float rms_norm_eps = 1e-6;
    constexpr float rope_theta = 1e7;
    torch::TensorOptions options = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kBFloat16);
    torch::Tensor W_q = torch::normal(0.0, 0.02, {896, 896}, std::nullopt, options);
    torch::Tensor bias_q = torch::normal(0.0, 0.02, {896}, std::nullopt,options.dtype(torch::kFloat32));

    torch::Tensor W_k = torch::normal(0.0, 0.02, {128, 896}, std::nullopt, options);
    torch::Tensor bias_k = torch::normal(0.0, 0.02, {128}, std::nullopt, options.dtype(torch::kFloat32));
    torch::Tensor W_v = torch::normal(0.0, 0.02, {128, 896}, std::nullopt, options);
    torch::Tensor bias_v = torch::normal(0.0, 0.02, {128}, std::nullopt, options.dtype(torch::kFloat32));
    torch::Tensor W_o = torch::normal(0.0, 0.02, {896, 896}, std::nullopt, options);
    torch::Tensor bias_o = torch::normal(0.0, 0.02, {896}, std::nullopt, options.dtype(torch::kFloat32));

    torch::Tensor pre_ln_affines = torch::normal(0.0, 0.02, {896}, std::nullopt, options.dtype(torch::kFloat32));
    torch::Tensor post_ln_affines = torch::normal(0.0, 0.02, {896}, std::nullopt, options.dtype(torch::kFloat32));

    torch::Tensor up_proj = torch::normal(0.0, 0.02, {4864, 896}, std::nullopt, options);
    torch::Tensor gate_proj = torch::normal(0.0, 0.02, {4864, 896}, std::nullopt, options);
    torch::Tensor down_proj = torch::normal(0.0, 0.02, {896, 4864}, std::nullopt, options);
    torch::Tensor input = torch::rand({1, 256, 896}, options);
    torch::Tensor starting_input = input.clone();
    auto output_tensors = torch_attention_layer(input, W_q, bias_q, W_k, bias_k, 
        W_v, bias_v, W_o, bias_o, 
        pre_ln_affines, post_ln_affines, up_proj, gate_proj, down_proj, 14, 2, rms_norm_eps, rope_theta);

    // torch::Tensor expected_output = output.clone();
    printf("Torch run complete\n");
    // now for our turn
    // convert all the tensors to custom tenors

    custom::Tensor tens_input = custom::from_torch_tensor(starting_input);
    custom::Tensor tens_W_q = custom::from_torch_tensor(W_q);
    custom::Tensor tens_bias_q = custom::from_torch_tensor(bias_q);
    custom::Tensor tens_W_k = custom::from_torch_tensor(W_k);
    custom::Tensor tens_bias_k = custom::from_torch_tensor(bias_k);
    custom::Tensor tens_W_v = custom::from_torch_tensor(W_v);
    custom::Tensor tens_bias_v = custom::from_torch_tensor(bias_v);
    custom::Tensor tens_W_o = custom::from_torch_tensor(W_o);
    custom::Tensor tens_bias_o = custom::from_torch_tensor(bias_o);
    custom::Tensor tens_pre_ln_affines = custom::from_torch_tensor(pre_ln_affines);
    custom::Tensor tens_post_ln_affines = custom::from_torch_tensor(post_ln_affines);

    custom::Tensor tens_up_proj = custom::from_torch_tensor(up_proj);
    custom::Tensor tens_gate_proj = custom::from_torch_tensor(gate_proj);
    custom::Tensor tens_down_proj = custom::from_torch_tensor(down_proj);
    
    // Verify that data pointers are actually CUDA memory
    printf("Custom tensors created\n");
    Linear q_proj(tens_W_q, tens_bias_q);
    Linear k_proj(tens_W_k, tens_bias_k);
    Linear v_proj(tens_W_v, tens_bias_v);
    Linear o_proj(tens_W_o);

    Linear mlp_up_proj(tens_up_proj);
    Linear mlp_down_proj(tens_down_proj);
    Linear mlp_gate_proj(tens_gate_proj);

    RMSNorm pre_ln(tens_pre_ln_affines);
    RMSNorm post_ln(tens_post_ln_affines);
    MLP mlp_gate(mlp_up_proj, mlp_down_proj, mlp_gate_proj);
    Attention attention(q_proj, k_proj, v_proj, o_proj, mlp_gate, 
        pre_ln, post_ln, true, 14, 2, 0, rms_norm_eps);
    
    printf("Blocks created\n");

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));
    cublasLtHandle_t handle;
    std::byte * cublaslt_workspace = nullptr;
    CUBLAS_CHECK(cublasLtCreate(&handle));
    CUDA_CHECK(cudaMalloc(&cublaslt_workspace, cublaslt_workspace_size));
    printf("Attention forward call\n");
    // custom::Tensor tens_output = attention.forward(tens_input, 64, handle, cublaslt_workspace, cublaslt_workspace_size, NULL);

    auto attention_result = attention.forward(tens_input, 64, rope_theta, handle, cublaslt_workspace, cublaslt_workspace_size, NULL);
    // tens_input = std::move(attention_result);
    printf("tensor dtype %d\n", attention_result.dtype);
    test_utils::check_tensor_close<__nv_bfloat16>(std::get<0>(output_tensors), attention_result, 1e-2, 1e-2);
    CUDA_CHECK(cudaGetLastError());
    CUBLAS_CHECK(cublasLtDestroy(handle));
    CUDA_CHECK(cudaFree(cublaslt_workspace));
    CUDA_CHECK(cudaStreamDestroy(stream));
}

void test_flash_attention_fp32() {
    const std::vector<std::vector<int64_t>> shapes = {
        {1, 8, 32, 128},
        {2, 8, 64, 128},
        {1, 4, 16, 64},
        {2, 2, 32, 256},
    };

    bool all_output_pass = true;
    bool all_lse_pass = true;

    for (const auto &shape : shapes) {
        const std::string shape_str = shape_to_string(shape);
        printf("Running FP32 flash attention on shape %s\n", shape_str.c_str());
        const auto result = run_attention_case<float, float>(
            shape, torch::kFloat32, TensorDType::FP32, false);

        if (result.output_pass && result.lse_pass) {
            printf("\033[0;32m  shape %s passed\033[0m\n", shape_str.c_str());
        } else {
            printf("\033[0;31m  shape %s failed (O:%s, LSE:%s)\033[0m\n",
                   shape_str.c_str(), result.output_pass ? "y" : "n",
                   result.lse_pass ? "y" : "n");
        }
        all_output_pass &= result.output_pass;
        all_lse_pass &= result.lse_pass;
    }

    if (all_output_pass && all_lse_pass) {
        printf("\033[0;32mtest_flash_attention_fp32 passed!\033[0m\n");
    } else {
        printf("\033[0;31mtest_flash_attention_fp32 failed!\033[0m\n");
    }
}

void test_flash_attention_bf16() {
    const std::vector<std::vector<int64_t>> shapes = {
        {1, 8, 64, 128},
        {2, 8, 64, 128},
        {1, 14, 8, 64},
        {2, 2, 32, 256},
    };

    bool all_output_pass = true;
    bool all_lse_pass = true;

    for (const auto &shape : shapes) {
        const std::string shape_str = shape_to_string(shape);
        printf("Running BF16 flash attention on shape %s\n", shape_str.c_str());
        const auto result = run_attention_case<c10::BFloat16, __nv_bfloat16>(
            shape, torch::kBFloat16, TensorDType::BF16, false);

        if (result.output_pass && result.lse_pass) {
            printf("\033[0;32m  shape %s passed\033[0m\n", shape_str.c_str());
        } else {
            printf("\033[0;31m  shape %s failed (O:%s, LSE:%s)\033[0m\n",
                   shape_str.c_str(), result.output_pass ? "y" : "n",
                   result.lse_pass ? "y" : "n");
        }
        all_output_pass &= result.output_pass;
        all_lse_pass &= result.lse_pass;
    }

    if (all_output_pass && all_lse_pass) {
        printf("\033[0;32mtest_flash_attention_bf16 passed!\033[0m\n");
    } else {
        printf("\033[0;31mtest_flash_attention_bf16 failed!\033[0m\n");
    }
}

void test_flash_attention_wmma_bf16() {
    const std::vector<std::vector<int64_t>> shapes = {
        {1, 8, 32, 128},
        {2, 8, 64, 128},
        {1, 4, 16, 64},
        {2, 2, 32, 256},
    };
    bool all_output_pass = true;
    bool all_lse_pass = true;

    for (const auto &shape : shapes) {
        const std::string shape_str = shape_to_string(shape);
        printf("Running BF16 wmma flash attention on shape %s\n", shape_str.c_str());
        const auto result = run_attention_case<c10::BFloat16, __nv_bfloat16>(
            shape, torch::kBFloat16, TensorDType::BF16, true);

        if (result.output_pass && result.lse_pass) {
            printf("\033[0;32m  shape %s passed\033[0m\n", shape_str.c_str());
        } else {
            printf("\033[0;31m  shape %s failed (O:%s, LSE:%s)\033[0m\n",
                   shape_str.c_str(), result.output_pass ? "y" : "n",
                   result.lse_pass ? "y" : "n");
        }
        all_output_pass &= result.output_pass;
        all_lse_pass &= result.lse_pass;
    }

    if (all_output_pass && all_lse_pass) {
        printf("\033[0;32mtest_flash_attention_wmma_bf16 passed!\033[0m\n");
    } else {
        printf("\033[0;31mtest_flash_attention_wmma_bf16 failed!\033[0m\n");
    }

}

void test_permute_fp32() {
    const std::vector<std::vector<int64_t>> shapes = {
        {1, 8, 32, 128},
        {2, 8, 64, 128},
        {1, 4, 16, 64},
        {2, 2, 32, 256},
    };
    torch::TensorOptions options = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kFloat32);

    for (const auto& shape : shapes) {
        std::string shape_str = shape_to_string(shape);
        torch::Tensor t = torch::rand(shape, options);
        torch::Tensor permuted_t = torch::permute(t, {0, 2, 1, 3});
        custom::Tensor inp = custom::from_torch_tensor(t);
        std::vector<size_t> out_shape = std::vector<size_t>(permuted_t.sizes().begin(), permuted_t.sizes().end());
        custom::Tensor out = custom::empty(out_shape, inp.dtype, inp.device);
        permute(inp, out, 1, 2, NULL);
        bool pass = test_utils::check_tensor_close<float>(permuted_t, out, 1e-3, 1e-5);
        if (pass) {
            printf("\033[0;32m  shape %s passed\033[0m\n", shape_str.c_str());
        } else {
            printf("\033[0;31m  shape %s failed (O:%s)\033[0m\n",
                   shape_str.c_str(), pass ? "y" : "n");
        }
    }
}

void test_permute_bf16() {
    const std::vector<std::vector<int64_t>> shapes = {
        {1, 32, 8, 128},
        {2, 64, 8, 128},
        {1, 16, 4, 64},
            {2, 32, 4, 256},
        };

    torch::TensorOptions options = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kBFloat16);
    for (const auto& shape : shapes) {
        std::string shape_str = shape_to_string(shape);
        torch::Tensor t = torch::rand(shape, options);
        custom::Tensor inp = custom::from_torch_tensor(t);
        torch::Tensor permuted_t = torch::permute(t, {0, 2, 1, 3});
        // perform manual permute here
        std::vector<size_t> out_shape = std::vector<size_t>(permuted_t.sizes().begin(), permuted_t.sizes().end());
        custom::Tensor out = custom::empty(out_shape, inp.dtype, inp.device);
        permute(inp, out, 1, 2, NULL);
        bool pass = test_utils::check_tensor_close<__nv_bfloat16>(permuted_t, out, 1e-3, 1e-5);
        if (pass) {
            printf("\033[0;32m  shape %s passed\033[0m\n", shape_str.c_str());
        } else {
            printf("\033[0;31m  shape %s failed (O:%s,)\033[0m\n",
                   shape_str.c_str(), pass ? "y" : "n");
        }
    }
}


} // namespace

int main() {
    // test_flash_attention_fp32();
    // test_flash_attention_bf16();
    test_attention_forward_bf16();
    // test_flash_attention_wmma_bf16();
    // test_permute_bf16();
    // test_permute_fp32();
    return 0;
}
