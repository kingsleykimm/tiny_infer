#include "test_utils.h"
#include <tiny_infer/kernels_api.h>
#include <ATen/Context.h>
#include <torch/nn/modules/activation.h>
#ifndef TORCH_H
#define TORCH_H
#include "torch/torch.h"
#endif
#include <c10/util/BFloat16.h>
#include <vector>

namespace {

struct TestResult {
    bool pass;
};

template <typename TorchScalar, typename TensorScalar>
TestResult run_swiglu_case(const std::vector<int64_t>& shape, const std::vector<int64_t>& weight_shape,
                           torch::ScalarType torch_dtype,
                           TensorDType tensor_dtype) {
    // shape is in format (B, M, K), weight_shape is in format (N, K)
    auto b = shape[0];
    auto m = shape[1];
    auto k = shape[2];
    auto n = weight_shape[0];
    std::vector<size_t> out_shape = {static_cast<size_t>(b), static_cast<size_t>(m), static_cast<size_t>(n)};
    const auto options = torch::TensorOptions().device(torch::kCUDA).dtype(torch_dtype);
    at::IntArrayRef shape_ref = shape;
    at::IntArrayRef weight_shape_ref = weight_shape;
    torch::Tensor s = torch::normal(0, 1.0f, shape_ref, std::nullopt, options);
    torch::Tensor gate = torch::normal(0, 0.02f, weight_shape_ref, std::nullopt, options);
    torch::Tensor linear = torch::normal(0, 0.02f, weight_shape_ref, std::nullopt, options);
    torch::Tensor gate_output = torch::linear(s, gate);
    torch::Tensor linear_output = torch::linear(s, linear);
    torch::Tensor gate_activation = torch::nn::functional::silu(gate_output);
    torch::Tensor expected = linear_output * gate_activation;
    // if (std::is_same<TorchScalar, c10::BFloat16>::value) {
    //     expected = expected.to(torch::kBFloat16);
    // }
    expected = expected.to(torch::kFloat32);
    // Now strides are (N, 1, M*N) which matches your dC = {1, m, m*n} after accounting for (M,N,B) indexing


    custom::Tensor s_t = custom::from_torch_tensor(s);
    custom::Tensor g_t = custom::from_torch_tensor(gate);
    custom::Tensor o_t = custom::empty(out_shape, TensorDType::FP32, 0);
    custom::Tensor weight = custom::from_torch_tensor(linear);
    // std::optional<custom::Tensor> residual = custom::ones(out_shape, TensorDType::FP32, o_t.device);
    std::optional<custom::Tensor> residual = std::nullopt;
    tiny_infer::kernels::swiglu(s_t, g_t, weight, o_t, residual, NULL);
    const double atol = (torch_dtype == torch::kFloat32) ? 1e-4 : 1e-2;
    const double rtol = (torch_dtype == torch::kFloat32) ? 1e-4 : 1e-2;
    test_utils::inspect_tensor(expected, 4700, 4710);
    test_utils::inspect_tensor(o_t, 4700, 4710);
    
    bool pass = test_utils::check_tensor_close<float>(expected, o_t, atol, rtol);
    return {pass};
}

void test_swiglu_fp32() {
    const std::vector<std::vector<int64_t>> shapes = {
        {1, 20, 896}, {3, 8, 896}, 
    };
    const std::vector<std::vector<int64_t>> weight_shapes = {
        {4864, 896}, {4864, 896}, {4864, 896}
    };
    bool all_pass = true;
    for (size_t i = 0; i < shapes.size(); ++i) {
        const auto& shape = shapes[i];
        const auto& weight_shape = weight_shapes[i];
        const std::string shape_str = test_utils::shape_to_string(shape);
        printf("Running FP32 SwiGLU on shape %s\n", shape_str.c_str());
        auto result = run_swiglu_case<float, float>(shape, weight_shape, torch::kFloat32, TensorDType::FP32);
        if (result.pass) {
            printf("\033[0;32m  shape %s passed\033[0m\n", shape_str.c_str());
        } else {
            printf("\033[0;31m  shape %s failed\033[0m\n", shape_str.c_str());
        }
        all_pass &= result.pass;
    }
    if (all_pass) printf("\033[0;32mtest_swiglu_fp32 passed!\033[0m\n");
    else printf("\033[0;31mtest_swiglu_fp32 failed!\033[0m\n");
}

void test_swiglu_bf16() {
    const std::vector<std::vector<int64_t>> shapes = {
        // {8, 64, 1024},  {4, 4, 256}, {2, 2, 32}
        {1, 256, 1536}, {2, 7, 896}, {1, 68, 1536}
    };
    const std::vector<std::vector<int64_t>> weight_shapes = { // from now on, should store all matrices in (N, K ) shape)
        // {512, 1024}, {64, 256}, {3, 32}
        {8960, 1536}, {4864, 896}, {8960, 1536}    
    };
    bool all_pass = true;
    for (size_t i = 0; i < shapes.size(); ++i) {
        const auto& shape = shapes[i];
        const auto& weight_shape = weight_shapes[i];
        const std::string shape_str = test_utils::shape_to_string(shape);
        printf("Running BF16 SwiGLU on shape %s\n", shape_str.c_str());
        auto result = run_swiglu_case<c10::BFloat16, __nv_bfloat16>(shape, weight_shape, torch::kBFloat16, TensorDType::BF16);
        if (result.pass) {
            printf("\033[0;32m  shape %s passed\033[0m\n", shape_str.c_str());
        } else {
            printf("\033[0;31m  shape %s failed\033[0m\n", shape_str.c_str());
        }
        all_pass &= result.pass;
    }
    if (all_pass) printf("\033[0;32mtest_swiglu_bf16 passed!\033[0m\n");
    else printf("\033[0;31mtest_swiglu_bf16 failed!\033[0m\n");
}

} // namespace

int main() {
    // test_swiglu_fp32();
    test_swiglu_bf16();
    return 0;
}

