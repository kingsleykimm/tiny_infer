#include <cstdio>
#include <optional>
#include <string>
#ifndef TORCH_H
#define TORCH_H
#include "torch/torch.h"
#endif
#include <utility>
#include <vector>

#include "test_utils.h"
#include "../qwen2c/kernels/kernel.h"

namespace {

void log_result(const std::string &dtype_label, const std::string &shape_str,
                bool use_affine, bool pass) {
    const char *mode = use_affine ? "affine" : "no_affine";
    if (pass) {
        printf("\033[0;32m  %s %s %s passed\033[0m\n", dtype_label.c_str(),
               shape_str.c_str(), mode);
    } else {
        printf("\033[0;31m  %s %s %s failed\033[0m\n", dtype_label.c_str(),
               shape_str.c_str(), mode);
    }
}

} // namespace

void test_rms_norm_last_dim_fp32() {
    const auto options =
        torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    const std::vector<std::vector<int64_t>> shapes = {
        {4, 32, 1024}, {4, 32, 2048}, {4, 32, 513}, {4, 32, 16}, {4, 32, 1}};

    bool all_pass = true;
    for (const auto &shape : shapes) {
        const std::string shape_str = test_utils::shape_to_string(shape);
        for (bool use_affine : {false, true}) {
            printf("Running FP32 RMSNorm on shape %s (%s)\n", shape_str.c_str(),
                   use_affine ? "affine" : "no affine");

            torch::Tensor input = torch::rand(shape, options);
            torch::Tensor expected;
            std::optional<custom::Tensor> affines;

            const auto normalized_shape =
                std::vector<int64_t>{shape.back()};

            if (use_affine) {
                torch::Tensor weights =
                    torch::randn({shape.back()}, options);
                expected = torch::rms_norm(input, normalized_shape, weights);

                std::vector<size_t> affine_dims =
                    {static_cast<size_t>(shape.back())};
                custom::Tensor weight_tensor(
                    affine_dims, 1,
                    reinterpret_cast<std::byte *>(weights.data_ptr<float>()),
                    false, 0, 0, TensorDType::FP32);
                affines.emplace(std::move(weight_tensor));
            } else {
                expected = torch::rms_norm(input, normalized_shape);
            }

            std::vector<size_t> dims = test_utils::to_size_t_dims(shape);
            custom::Tensor wrapped(
                dims, static_cast<int>(shape.size()),
                reinterpret_cast<std::byte *>(input.data_ptr<float>()), false, 0,
                0, TensorDType::FP32);

            std::optional<custom::Tensor> residual = std::nullopt;
            rmsnorm(wrapped, -1, 0, residual, affines, false, 1e-6);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());

            bool pass = torch::allclose(expected, input, 1e-05, 1e-05);
            log_result("FP32", shape_str, use_affine, pass);

            if (!pass) {
                torch::Tensor diff = input - expected;
                float avg_diff =
                    torch::mean(diff, torch::kFloat32).item().toFloat();
                printf("    average difference %f\n", avg_diff);
            }
            all_pass &= pass;
        }
    }

    if (all_pass) {
        printf("\033[0;32mtest_rms_norm_last_dim_fp32 passed!\033[0m\n");
    } else {
        printf("\033[0;31mtest_rms_norm_last_dim_fp32 failed!\033[0m\n");
    }
}

void test_rms_norm_last_dim_bf16() {
    const auto options =
        torch::TensorOptions().dtype(torch::kBFloat16).device(torch::kCUDA);
    const std::vector<std::vector<int64_t>> shapes = {
        {4, 32, 1024}, {4, 32, 2048}, {4, 32, 513}, {4, 32, 16}, {4, 32, 1}};

    bool all_pass = true;
    for (const auto &shape : shapes) {
        const std::string shape_str = test_utils::shape_to_string(shape);
        for (bool use_affine : {false, true}) {
            printf("Running BF16 RMSNorm on shape %s (%s)\n", shape_str.c_str(),
                   use_affine ? "affine" : "no affine");

            torch::Tensor input = torch::rand(shape, options);
            torch::Tensor expected;
            std::optional<custom::Tensor> affines;

            const auto normalized_shape =
                std::vector<int64_t>{shape.back()};

            if (use_affine) {
                torch::Tensor weights =
                    torch::randn({shape.back()}, options);
                expected = torch::rms_norm(input, normalized_shape, weights);

                std::vector<size_t> affine_dims =
                    {static_cast<size_t>(shape.back())};
                auto *weight_ptr =
                    reinterpret_cast<__nv_bfloat16 *>(weights.data_ptr<c10::BFloat16>());
                custom::Tensor weight_tensor(
                    affine_dims, 1,
                    reinterpret_cast<std::byte *>(weight_ptr), false, 0, 0,
                    TensorDType::BF16);
                weight_tensor.to(0);
                affines.emplace(std::move(weight_tensor));
            } else {
                expected = torch::rms_norm(input, normalized_shape);
            }

            std::vector<size_t> dims = test_utils::to_size_t_dims(shape);
            auto *data_ptr = reinterpret_cast<__nv_bfloat16 *>(
                input.data_ptr<c10::BFloat16>());
            custom::Tensor wrapped(
                dims, static_cast<int>(shape.size()),
                reinterpret_cast<std::byte *>(data_ptr), false, 0, 0,
                TensorDType::BF16);
            wrapped.to(0);
            std::optional<custom::Tensor> residual = std::nullopt;
            rmsnorm(wrapped, -1, 0, residual, affines, false, 1e-6);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());

            bool pass = torch::allclose(expected, input, 1e-02, 1e-02);
            log_result("BF16", shape_str, use_affine, pass);

            if (!pass) {
                torch::Tensor diff = (input - expected).to(torch::kFloat32);
                float avg_diff =
                    torch::mean(diff, torch::kFloat32).item().toFloat();
                printf("    average difference %f\n", avg_diff);
            }
            all_pass &= pass;
        }
    }

    if (all_pass) {
        printf("\033[0;32mtest_rms_norm_last_dim_bf16 passed!\033[0m\n");
    } else {
        printf("\033[0;31mtest_rms_norm_last_dim_bf16 failed!\033[0m\n");
    }
}

int main() {
    test_rms_norm_last_dim_fp32();
    test_rms_norm_last_dim_bf16();
    return 0;
}
