#include "test_utils.h"
#include "../qwen2c/kernels/kernel.h"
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
TestResult run_swiglu_case(const std::vector<int64_t>& shape,
                           torch::ScalarType torch_dtype,
                           TensorDType tensor_dtype) {
    const auto options = torch::TensorOptions().device(torch::kCUDA).dtype(torch_dtype);

    torch::Tensor s = torch::rand(shape, options);
    torch::Tensor gate = torch::rand(shape, options);
    torch::Tensor linear = torch::rand(shape, options);
    torch::Tensor expected = s * torch::sigmoid(gate) * linear;

    torch::Tensor out = torch::empty(shape, options);

    const std::vector<size_t> dims = test_utils::to_size_t_dims(shape);
    auto* s_ptr = reinterpret_cast<TensorScalar*>(s.data_ptr<TorchScalar>());
    auto* g_ptr = reinterpret_cast<TensorScalar*>(gate.data_ptr<TorchScalar>());
    auto* o_ptr = reinterpret_cast<TensorScalar*>(out.data_ptr<TorchScalar>());
    auto* linear_ptr = reinterpret_cast<TensorScalar*>(linear.data_ptr<TorchScalar>());

    custom::Tensor s_t(dims, static_cast<int>(dims.size()),
                       reinterpret_cast<std::byte*>(s_ptr), /*owns_memory=*/false,
                       /*device=*/0, /*rank=*/0, tensor_dtype);
    custom::Tensor g_t(dims, static_cast<int>(dims.size()),
                       reinterpret_cast<std::byte*>(g_ptr), false, 0, 0, tensor_dtype);
    custom::Tensor o_t(dims, static_cast<int>(dims.size()),
                       reinterpret_cast<std::byte*>(o_ptr), false, 0, 0, tensor_dtype);
    custom::Tensor weight(dims, static_cast<int>(dims.size()), reinterpret_cast<std::byte*>(linear_ptr), 
    false, 0, 0, tensor_dtype);

    swiglu(s_t, g_t, weight, o_t, NULL);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // Tolerances similar to other tests
    const double atol = (torch_dtype == torch::kFloat32) ? 1e-4 : 1e-2;
    const double rtol = (torch_dtype == torch::kFloat32) ? 1e-4 : 1e-2;
    bool pass = torch::allclose(expected, out, atol, rtol);
    if (!pass) {
        const float mean_diff = torch::abs(expected - out).mean().item().toFloat();
        printf("  avg abs diff: %.6f\n", mean_diff);
    }
    return {pass};
}

void test_swiglu_fp32() {
    const std::vector<std::vector<int64_t>> shapes = {
        {4, 32, 1024}, {2, 16, 513}, {1, 8, 64}
    };
    bool all_pass = true;
    for (const auto& shape : shapes) {
        const std::string shape_str = test_utils::shape_to_string(shape);
        printf("Running FP32 SwiGLU on shape %s\n", shape_str.c_str());
        auto result = run_swiglu_case<float, float>(shape, torch::kFloat32, TensorDType::FP32);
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
        {4, 32, 1024}, {2, 16, 513}, {1, 8, 64}
    };
    bool all_pass = true;
    for (const auto& shape : shapes) {
        const std::string shape_str = test_utils::shape_to_string(shape);
        printf("Running BF16 SwiGLU on shape %s\n", shape_str.c_str());
        auto result = run_swiglu_case<c10::BFloat16, __nv_bfloat16>(shape, torch::kBFloat16, TensorDType::BF16);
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

