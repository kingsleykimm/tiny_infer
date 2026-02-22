/*
 * TopK Kernel Testing Harness
 *
 * Tests the topk_logits kernel across various configurations:
 * - Different data types (FP32, BF16)
 * - Different k values
 * - Different hidden dimensions (from 128 to very large values exceeding single CTA capacity)
 * - Batched and non-batched inputs
 * - With and without softmax renormalization
 *
 * Usage:
 *   ./test_topk
 */

#include <tiny_infer/utils/tensor.h>
#include <ATen/core/ATen_fwd.h>
#include <c10/core/ScalarType.h>
#include <cstdio>
#ifndef TORCH_H
#define TORCH_H
#include "torch/torch.h"
#endif
#include <vector>
#include <algorithm>

#include "test_utils.h"
#include <tiny_infer/kernels_api.h>

using test_utils::check_tensor_close;
using test_utils::from_torch_tensor;
using test_utils::shape_to_string;

// ============================================================================
// Test Configuration
// ============================================================================

struct TopKTestConfig {
    uint32_t hidden_dim;
    uint32_t k;
    uint32_t batch_size;  // 0 for non-batched, >0 for batched
    TensorDType dtype;
    bool renormalize;
    const char* description;
};

// Test configurations covering various scenarios
static const std::vector<TopKTestConfig> test_configs = {
    // ========== FP32 Basic Tests ==========
    // Small hidden dims (fit in single CTA)
    // {128, 1, 0, TensorDType::FP32, false, "FP32: k=1, hidden=128 (argmax)"},
    // {128, 4, 0, TensorDType::FP32, false, "FP32: k=4, hidden=128"},
    // {128, 8, 0, TensorDType::FP32, false, "FP32: k=8, hidden=128"},
    // {128, 16, 0, TensorDType::FP32, false, "FP32: k=16, hidden=128"},
    // {128, 32, 0, TensorDType::FP32, false, "FP32: k=32, hidden=128"},
    // {256, 8, 0, TensorDType::FP32, false, "FP32: k=8, hidden=256"},
    // {256, 16, 0, TensorDType::FP32, false, "FP32: k=16, hidden=256"},

    // // Medium hidden dims (multiple CTAs needed)
    // {512, 16, 0, TensorDType::FP32, false, "FP32: k=16, hidden=512"},
    // {1024, 16, 0, TensorDType::FP32, false, "FP32: k=16, hidden=1024"},
    // {1024, 32, 0, TensorDType::FP32, false, "FP32: k=32, hidden=1024"},
    // {2048, 16, 0, TensorDType::FP32, false, "FP32: k=16, hidden=2048"},
    // {2048, 64, 0, TensorDType::FP32, false, "FP32: k=64, hidden=2048"},

    // // Large hidden dims (definitely exceed single CTA capacity)
    // {4096, 32, 0, TensorDType::FP32, false, "FP32: k=32, hidden=4096"},
    // {8192, 32, 0, TensorDType::FP32, false, "FP32: k=32, hidden=8192"},
    {16384, 64, 0, TensorDType::FP32, false, "FP32: k=64, hidden=16384"},
    {32768, 64, 0, TensorDType::FP32, false, "FP32: k=64, hidden=32768"},
    {65536, 128, 0, TensorDType::FP32, false, "FP32: k=128, hidden=65536 (very large)"},
    {131072, 128, 0, TensorDType::FP32, false, "FP32: k=128, hidden=131072 (very large)"},

    // Large k values (close to hidden_dim)
    {256, 200, 0, TensorDType::FP32, false, "FP32: k=200, hidden=256 (k close to hidden_dim)"},
    {512, 200, 0, TensorDType::FP32, false, "FP32: k=400, hidden=512 (k close to hidden_dim)"},

    // ========== BF16 Tests ==========
    {128, 1, 0, TensorDType::BF16, false, "BF16: k=1, hidden=128"},
    {128, 4, 0, TensorDType::BF16, false, "BF16: k=4, hidden=128"},
    {128, 10, 0, TensorDType::BF16, false, "BF16: k=10, hidden=128"},
    {256, 16, 0, TensorDType::BF16, false, "BF16: k=16, hidden=256"},
    {1024, 32, 0, TensorDType::BF16, false, "BF16: k=32, hidden=1024"},
    {4096, 32, 0, TensorDType::BF16, false, "BF16: k=32, hidden=4096"},
    {16384, 64, 0, TensorDType::BF16, false, "BF16: k=64, hidden=16384"},
    {65536, 128, 0, TensorDType::BF16, false, "BF16: k=128, hidden=65536 (very large)"},

    // ========== Softmax Renormalization Tests (for MoE gating) ==========
    {64, 2, 0, TensorDType::FP32, true, "FP32 Renorm: k=2, hidden=64"},
    {64, 4, 0, TensorDType::FP32, true, "FP32 Renorm: k=4, hidden=64"},
    {64, 8, 0, TensorDType::FP32, true, "FP32 Renorm: k=8, hidden=64"},
    {128, 8, 0, TensorDType::FP32, true, "FP32 Renorm: k=8, hidden=128"},
    {256, 16, 0, TensorDType::FP32, true, "FP32 Renorm: k=16, hidden=256"},
    {1024, 32, 0, TensorDType::FP32, true, "FP32 Renorm: k=32, hidden=1024"},
    {8192, 64, 0, TensorDType::FP32, true, "FP32 Renorm: k=64, hidden=8192"},

    // ========== Batched Tests ==========
    {128, 8, 2, TensorDType::FP32, false, "FP32 Batched: batch=2, k=8, hidden=128"},
    {128, 8, 4, TensorDType::FP32, false, "FP32 Batched: batch=4, k=8, hidden=128"},
    {128, 16, 8, TensorDType::FP32, false, "FP32 Batched: batch=8, k=16, hidden=128"},
    {512, 16, 4, TensorDType::FP32, false, "FP32 Batched: batch=4, k=16, hidden=512"},
    {1024, 32, 4, TensorDType::FP32, false, "FP32 Batched: batch=4, k=32, hidden=1024"},
    {4096, 32, 2, TensorDType::FP32, false, "FP32 Batched: batch=2, k=32, hidden=4096"},
    {16384, 64, 2, TensorDType::FP32, false, "FP32 Batched: batch=2, k=64, hidden=16384"},

    {128, 8, 4, TensorDType::BF16, false, "BF16 Batched: batch=4, k=8, hidden=128"},
    {1024, 16, 4, TensorDType::BF16, false, "BF16 Batched: batch=4, k=16, hidden=1024"},
    {8192, 32, 2, TensorDType::BF16, false, "BF16 Batched: batch=2, k=32, hidden=8192"},
};

// ============================================================================
// Test Execution
// ============================================================================

template<typename TorchScalar, typename TensorScalar>
bool run_topk_test(const TopKTestConfig& config) {
    // Determine torch dtype
    torch::ScalarType torch_dtype = (config.dtype == TensorDType::FP32) ? torch::kFloat32 : torch::kBFloat16;
    const auto options = torch::TensorOptions().dtype(torch_dtype).device(torch::kCUDA);

    bool is_batched = (config.batch_size > 0);

    try {
        // Create input tensor
        torch::Tensor logits;
        if (is_batched) {
            logits = torch::randn({(int64_t)config.batch_size, (int64_t)config.hidden_dim}, options);
        } else {
            logits = torch::randn({(int64_t)config.hidden_dim}, options);
        }

        // Compute PyTorch reference
        torch::Tensor expected_values, expected_indices;
        if (is_batched) {
            // For batched, we'll verify each batch separately
            // Just create the output tensors here, verification happens per batch below
        } else {
            auto topk_result = torch::topk(logits, config.k, -1, true, true);
            expected_values = std::get<0>(topk_result);
            expected_indices = std::get<1>(topk_result).to(torch::kInt32);

            if (config.renormalize) {
                // Apply softmax to top-k values for renormalization test
                expected_values = torch::softmax(expected_values, 0);
            }
        }

        // Build custom tensors
        custom::Tensor logits_custom = from_torch_tensor(logits);
        logits_custom.dtype = config.dtype;

        std::vector<size_t> output_dims;
        if (is_batched) {
            output_dims = {config.batch_size, config.k};
        } else {
            output_dims = {config.k};
        }

        custom::Tensor output_indices = custom::empty(output_dims, TensorDType::INT32, 0);
        custom::Tensor output_values = custom::empty(output_dims, config.dtype, 0);

        // Run kernel
        tiny_infer::kernels::topk_logits(logits_custom, output_indices, output_values,
                                         nullptr, config.k, config.renormalize, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());


        // Verify results
        bool pass = true;

        if (is_batched) {
            // Verify each batch separately
            for (uint32_t b = 0; b < config.batch_size; b++) {
                auto topk_result = torch::topk(logits[b], config.k, -1, true, true);
                torch::Tensor batch_expected_values = std::get<0>(topk_result);

                if (config.renormalize) {
                    batch_expected_values = torch::softmax(batch_expected_values, 0);
                }

                // Extract this batch's output
                torch::Tensor batch_actual_values = torch::from_blob(
                    output_values.get_data<TensorScalar>() + b * config.k,
                    {static_cast<int64_t>(config.k)},
                    torch::TensorOptions().device(torch::kCUDA).dtype(torch_dtype)
                ).clone();

                // For BF16, convert to FP32 for comparison
                if (config.dtype == TensorDType::BF16) {
                    batch_expected_values = batch_expected_values.to(torch::kFloat32);
                    batch_actual_values = batch_actual_values.to(torch::kFloat32);
                }

                auto out = torch::sort(batch_actual_values, -1, true);
                auto expected_out = torch::sort(batch_expected_values, -1, true);
                batch_actual_values = std::get<0>(out);
                batch_expected_values = std::get<0>(expected_out);

               
                float atol = (config.dtype == TensorDType::FP32) ? 1e-4f : 1e-2f;
                float rtol = (config.dtype == TensorDType::FP32) ? 1e-4f : 1e-2f;

                bool batch_pass = check_tensor_close(batch_expected_values, batch_actual_values, atol, rtol);
                if (!batch_pass) {
                    printf("  \033[0;31mBatch %d failed\033[0m\n", b);
                    pass = false;
                }
            }
        } else {
            // Non-batched verification
            if (config.dtype == TensorDType::BF16) {
                // Convert both to FP32 for comparison
                expected_values = expected_values.to(torch::kFloat32);
                test_utils::inspect_tensor(output_indices, 15);
                test_utils::inspect_tensor(output_values, 15);
                torch::Tensor actual_values_torch = torch::from_blob(
                    output_values.get_data<__nv_bfloat16>(),
                    {static_cast<int64_t>(config.k)},
                    torch::TensorOptions().device(torch::kCUDA).dtype(torch::kBFloat16)
                ).clone().to(torch::kFloat32);

                auto out = torch::sort(actual_values_torch, -1, true);

                actual_values_torch = std::get<0>(out);
                // auto permuted_indices = std::get<1>(out); // might be used later to check indices as well
                auto expected_out = torch::sort(expected_values, -1, true);
                expected_values = std::get<0>(expected_out);

                pass = check_tensor_close(expected_values, actual_values_torch, 1e-2f, 1e-2f);
            } else {
                // FP32 comparison
                torch::Tensor actual_values_torch = torch::from_blob(
                    output_values.get_data<TensorScalar>(),
                    {static_cast<int64_t>(config.k)},
                    torch::TensorOptions().device(torch::kCUDA).dtype(torch_dtype)
                ).clone();

                auto out = torch::sort(actual_values_torch, -1, true);
                actual_values_torch = std::get<0>(out);
                auto expected_out = torch::sort(expected_values, -1, true);
                expected_values = std::get<0>(expected_out);

                pass = check_tensor_close(expected_values, actual_values_torch, 1e-4f, 1e-4f);
            }

            // Additional check for renormalization: values should sum to ~1.0
            if (config.renormalize && pass) {
                torch::Tensor actual_values_torch = torch::from_blob(
                    output_values.get_data<TensorScalar>(),
                    {static_cast<int64_t>(config.k)},
                    torch::TensorOptions().device(torch::kCUDA).dtype(torch_dtype)
                ).clone();

                float sum = actual_values_torch.sum().item<float>();
                bool sum_correct = std::abs(sum - 1.0f) < 1e-5;

                if (!sum_correct) {
                    printf("  \033[0;31mRenormalization failed: sum=%.6f (expected 1.0)\033[0m\n", sum);
                    pass = false;
                }
            }
        }

        return pass;

    } catch (const std::exception& e) {
        std::cerr << "\033[0;31mError: " << e.what() << "\033[0m\n";
        return false;
    }
}

// ============================================================================
// Main
// ============================================================================

int main() {
    printf("\n");
    printf("========================================\n");
    printf("       TopK Kernel Test Suite          \n");
    printf("========================================\n\n");

    int passed = 0, failed = 0;

    for (const auto& config : test_configs) {
        printf("Testing: %s\n", config.description);

        bool result = false;
        if (config.dtype == TensorDType::FP32) {
            result = run_topk_test<float, float>(config);
        } else if (config.dtype == TensorDType::BF16) {
            result = run_topk_test<c10::BFloat16, __nv_bfloat16>(config);
        }

        if (result) {
            printf("\033[0;32m  ✓ PASSED\033[0m\n\n");
            passed++;
        } else {
            printf("\033[0;31m  ✗ FAILED\033[0m\n\n");
            failed++;
        }
    }

    printf("========================================\n");
    printf("       Test Suite Summary               \n");
    printf("========================================\n");
    printf("Passed: %d\n", passed);
    printf("Failed: %d\n", failed);
    printf("Total:  %d\n", passed + failed);

    if (failed > 0) {
        printf("\n\033[0;31mSome tests FAILED\033[0m\n\n");
        return 1;
    } else {
        printf("\n\033[0;32mAll tests PASSED\033[0m\n\n");
        return 0;
    }
}
