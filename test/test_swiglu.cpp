#include "test_utils.h"
#include "../qwen2c/kernels/kernel.h"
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
    std::vector<int64_t> out_shape(shape.begin(), shape.end());
    out_shape[out_shape.size() - 1] = weight_shape[0];
    const auto options = torch::TensorOptions().device(torch::kCUDA).dtype(torch_dtype);

    torch::Tensor s = torch::rand(shape, options) - 0.5;
    torch::Tensor gate = torch::rand(weight_shape, options) - 0.5;
    torch::Tensor linear = torch::rand(weight_shape, options) - 0.5;
    torch::Tensor gate_matmul = torch::matmul(s, gate.transpose(0, 1));
    torch::Tensor linear_matmul = torch::matmul(s, linear.transpose(0, 1));
    torch::Tensor gate_activation = torch::nn::functional::silu(gate_matmul);
    torch::Tensor expected = linear_matmul * gate_activation;
    // test_utils::inspect_tensor(s, 5);
    // test_utils::inspect_tensor(gate, 5);
    // test_utils::inspect_tensor(linear, 5);
    // test_utils::inspect_tensor(expected, 5);
    // auto expected_clone = expected.permute({1, 2, 0}).clone();
    auto expected_clone = expected.clone();
    // auto expected_clone = expected.as_strided({m, n, b}, {1, m, n * m});
    // auto expected_clone = expected.reshape({m, n, b}).contiguous();
    torch::Tensor out = torch::empty({b, m, n}, options);
    // Now strides are (N, 1, M*N) which matches your dC = {1, m, m*n} after accounting for (M,N,B) indexing

    const std::vector<size_t> dims = test_utils::to_size_t_dims(shape);
    const std::vector<size_t> weight_dims = test_utils::to_size_t_dims(weight_shape);
    const std::vector<size_t> out_dims = test_utils::to_size_t_dims(out_shape);
    auto* s_ptr = reinterpret_cast<TensorScalar*>(s.data_ptr<TorchScalar>());
    auto* g_ptr = reinterpret_cast<TensorScalar*>(gate.data_ptr<TorchScalar>());
    auto* o_ptr = reinterpret_cast<TensorScalar*>(out.data_ptr<TorchScalar>());
    auto* linear_ptr = reinterpret_cast<TensorScalar*>(linear.data_ptr<TorchScalar>());

    custom::Tensor s_t(dims, static_cast<int>(dims.size()),
                       reinterpret_cast<std::byte*>(s_ptr), /*owns_memory=*/false,
                       /*device=*/0, /*rank=*/0, tensor_dtype);
    custom::Tensor g_t(weight_dims, static_cast<int>(weight_dims.size()),
                       reinterpret_cast<std::byte*>(g_ptr), false, 0, 0, tensor_dtype);
    custom::Tensor o_t({static_cast<size_t>(b), static_cast<size_t>(m), static_cast<size_t>(n)}, static_cast<int>(out_dims.size()),
                       reinterpret_cast<std::byte*>(o_ptr), false, 0, 0, tensor_dtype);
    // o_t.strides = {static_cast<size_t>(n), static_cast<size_t>(1), static_cast<size_t>(m * n)};
    custom::Tensor weight(weight_dims, static_cast<int>(weight_dims.size()), reinterpret_cast<std::byte*>(linear_ptr), 
    false, 0, 0, tensor_dtype);
    std::optional<custom::Tensor> residual = std::nullopt;
    swiglu(s_t, g_t, weight, o_t, residual, NULL);
    // printf("Expected:\n");
    // test_utils::inspect_tensor(expected_clone, 0, std::min((size_t)expected_clone.numel(), (size_t)265));
    // printf("Actual:\n");
    // test_utils::inspect_tensor(o_t, 0, std::min(o_t.nelem(), (size_t)265));

    
    // printf("Expected \n");
    // test_utils::inspect_tensor(expected, 6);


    // Tolerances similar to other tests
    const double atol = (torch_dtype == torch::kFloat32) ? 1e-4 : 1e-2;
    const double rtol = (torch_dtype == torch::kFloat32) ? 1e-4 : 1e-2;
    
    bool pass = test_utils::check_tensor_close<__nv_bfloat16>(expected_clone, o_t, atol, rtol);
    // if (!pass) {
    //     const float mean_diff = torch::abs(expected_clone - out).mean().item().toFloat();
    //     printf("  avg abs diff: %.6f\n", mean_diff);
    // }
    return {pass};
}

void test_swiglu_fp32() {
    const std::vector<std::vector<int64_t>> shapes = {
        {4, 128, 1024}, {2, 16, 513}, {1, 8, 64}
    };
    const std::vector<std::vector<int64_t>> weight_shapes = {
        {1024, 1024}, {513, 513}, {256, 64}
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
        {8, 64, 1024},  {4, 4, 256}, {2, 2, 32}
    };
    const std::vector<std::vector<int64_t>> weight_shapes = { // from now on, should store all matrices in (N, K ) shape)
        {512, 1024}, {64, 256}, {3, 32}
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
    torch::manual_seed(2);
    test_swiglu_bf16();
    return 0;
}

