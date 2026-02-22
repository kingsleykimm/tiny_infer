/*
 * Normalization Kernel Testing Harness
 *
 * Tests both RMSNorm and L2 norm kernels across various configurations:
 * - Different data types (FP32, BF16)
 * - Different shapes (various batch sizes and hidden dimensions)
 * - With and without affine transformation (weight) - RMSNorm only
 * - With and without residual connection - RMSNorm only
 * - Pre-norm and post-norm modes - RMSNorm only
 * - In-place and out-of-place operations - L2 norm
 *
 * Usage:
 *   ./test_norm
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

#include "test_utils.h"
#include <tiny_infer/jit/compiler.hpp>
#include <tiny_infer/kernels_api.h>
// RMSNorm: kernels::zc_rmsnorm(inp, out, dim, stream, ...) with optional out for in-place vs out-of-place

using test_utils::check_tensor_close;
using test_utils::from_torch_tensor;
using test_utils::shape_to_string;

// ============================================================================
// Test Configuration
// ============================================================================

struct RMSNormTestConfig {
    std::vector<int64_t> shape;
    TensorDType dtype;
    bool is_postnorm;
    bool is_residual;
    bool is_affine;
    bool has_output;  // true = out-of-place, false = in-place (overwrite input)
    const char* description;
};

// Test shapes covering various scenarios
static const std::vector<std::vector<int64_t>> test_shapes = {
    {4, 32, 2048},
    {4, 32, 16},
    {4, 32, 1024},
    {4, 32, 513},
    {3, 7, 896},
    {1, 1, 4096},
    {8, 128, 768},
};

// Generate test configurations from shapes and boolean combinations
static std::vector<RMSNormTestConfig> generate_test_configs() {
    std::vector<RMSNormTestConfig> configs;
    
    // FP32 tests
    for (const auto& shape : test_shapes) {
        for (bool is_postnorm : {false, true}) {
            for (bool is_residual : {false, true}) {
                for (bool is_affine : {false, true}) {
                    for (bool has_output : {false, true}) {
                        std::string desc = "FP32: " + shape_to_string(shape);
                        if (is_postnorm) desc += " [postnorm]";
                        else desc += " [prenorm]";
                        if (is_residual) desc += " [+residual]";
                        if (is_affine) desc += " [affine]";
                        if (has_output) desc += " [out-of-place]";
                        else desc += " [in-place]";
                        
                        configs.push_back({
                            shape,
                            TensorDType::FP32,
                            is_postnorm,
                            is_residual,
                            is_affine,
                            has_output,
                            strdup(desc.c_str())
                        });
                    }
                }
            }
        }
    }
    
    // BF16 tests
    for (const auto& shape : test_shapes) {
        for (bool is_postnorm : {false, true}) {
            for (bool is_residual : {false, true}) {
                for (bool is_affine : {false, true}) {
                    for (bool has_output : {false, true}) {
                        std::string desc = "BF16: " + shape_to_string(shape);
                        if (is_postnorm) desc += " [postnorm]";
                        else desc += " [prenorm]";
                        if (is_residual) desc += " [+residual]";
                        if (is_affine) desc += " [affine]";
                        if (has_output) desc += " [out-of-place]";
                        else desc += " [in-place]";
                        
                        configs.push_back({
                            shape,
                            TensorDType::BF16,
                            is_postnorm,
                            is_residual,
                            is_affine,
                            has_output,
                            strdup(desc.c_str())
                        });
                    }
                }
            }
        }
    }
    
    return configs;
}

static const std::vector<RMSNormTestConfig> test_configs = generate_test_configs();

// ============================================================================
// L2 Norm Test Configuration
// ============================================================================

struct L2NormTestConfig {
    std::vector<int64_t> shape;
    TensorDType dtype;
    bool has_output;  // true = out-of-place, false = in-place
    const char* description;
};

// Generate L2 norm test configurations
static std::vector<L2NormTestConfig> generate_l2norm_test_configs() {
    std::vector<L2NormTestConfig> configs;
    
    // FP32 tests
    for (const auto& shape : test_shapes) {
        for (bool has_output : {false, true}) {
            std::string desc = "L2Norm FP32: " + shape_to_string(shape);
            if (has_output) desc += " [out-of-place]";
            else desc += " [in-place]";
            
            configs.push_back({
                shape,
                TensorDType::FP32,
                has_output,
                strdup(desc.c_str())
            });
        }
    }
    
    // BF16 tests
    for (const auto& shape : test_shapes) {
        for (bool has_output : {false, true}) {
            std::string desc = "L2Norm BF16: " + shape_to_string(shape);
            if (has_output) desc += " [out-of-place]";
            else desc += " [in-place]";
            
            configs.push_back({
                shape,
                TensorDType::BF16,
                has_output,
                strdup(desc.c_str())
            });
        }
    }
    
    return configs;
}

static const std::vector<L2NormTestConfig> l2norm_test_configs = generate_l2norm_test_configs();

// ============================================================================
// Test Execution
// ============================================================================

template<typename TorchScalar, typename TensorScalar>
bool run_rmsnorm_test(const RMSNormTestConfig& config) {
    // Determine torch dtype
    torch::ScalarType torch_dtype = (config.dtype == TensorDType::FP32) ? torch::kFloat32 : torch::kBFloat16;
    const auto options = torch::TensorOptions().dtype(torch_dtype).device(torch::kCUDA);
    
    try {
        // Create input tensor
        torch::Tensor input = torch::normal(0, 1, config.shape, std::nullopt, options);
        torch::Tensor residual;
        torch::Tensor expected;
        
        // Setup normalized shape (last dimension)
        const auto normalized_shape = std::vector<int64_t>{config.shape.back()};
        
        // Create residual if needed
        torch::Tensor pre_input = input.clone();
        if (config.is_residual) {
            residual = torch::normal(0, 1, config.shape, std::nullopt, options);
            input += residual;
        }
        
        // Create affine weights if needed
        std::optional<custom::Tensor> affines = std::nullopt;
        if (config.is_affine) {
            // Weights should be FP32 for BF16 computation
            auto weight_dtype = (config.dtype == TensorDType::BF16) ? torch::kFloat32 : torch_dtype;
            torch::Tensor weights = torch::normal(0, 1, {config.shape.back()}, std::nullopt, 
                                                  torch::TensorOptions().dtype(weight_dtype).device(torch::kCUDA));
            
            // Compute reference using libtorch
            expected = torch::rms_norm(input, normalized_shape, weights, 1e-6);
            
            custom::Tensor weight_tensor = from_torch_tensor(weights);
            affines.emplace(std::move(weight_tensor));
        } else {
            // Compute reference using libtorch without affine
            expected = torch::rms_norm(input, normalized_shape, std::nullopt, 1e-6);
        }
        
        // Build custom tensors for kernel
        custom::Tensor input_tensor = from_torch_tensor(pre_input);
        std::optional<custom::Tensor> residual_tensor = std::nullopt;
        if (config.is_residual) {
            residual_tensor.emplace(from_torch_tensor(residual));
        }
        
        std::optional<custom::Tensor> output_tensor = std::nullopt;
        if (config.has_output) {
            custom::Tensor out = custom::empty_like(input_tensor);
            output_tensor.emplace(std::move(out));
        }
        
        // Run kernel (JIT path: kernels::zc_rmsnorm -> jit::zc_rmsnorm)
        tiny_infer::kernels::zc_rmsnorm(input_tensor, output_tensor, -1, nullptr, residual_tensor, affines, config.is_postnorm, 1e-6);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        
        // Verify results
        float atol = (config.dtype == TensorDType::FP32) ? 1e-4f : 1e-2f;
        float rtol = (config.dtype == TensorDType::FP32) ? 1e-4f : 1e-2f;
        
        bool pass = false;
        custom::Tensor& result_tensor = config.has_output ? output_tensor.value() : input_tensor;
        if (config.dtype == TensorDType::FP32) {
            pass = check_tensor_close<float>(expected, result_tensor, atol, rtol);
        } else {
            pass = check_tensor_close<__nv_bfloat16>(expected, result_tensor, atol, rtol);
        }
        
        return pass;
        
    } catch (const std::exception& e) {
        std::cerr << "\033[0;31mError: " << e.what() << "\033[0m\n";
        return false;
    }
}

template<typename TorchScalar, typename TensorScalar>
bool run_l2norm_test(const L2NormTestConfig& config) {
    // Determine torch dtype
    torch::ScalarType torch_dtype = (config.dtype == TensorDType::FP32) ? torch::kFloat32 : torch::kBFloat16;
    const auto options = torch::TensorOptions().dtype(torch_dtype).device(torch::kCUDA);
    
    try {
        // Create input tensor
        torch::Tensor input = torch::normal(0, 1, config.shape, std::nullopt, options);
        torch::Tensor input_copy = input.clone();  // Keep original for in-place tests
        
        // Compute reference: L2 norm divides by (sum of squares + eps)
        // The kernel computes: output = input / (sum(input^2) + eps)
        torch::Tensor square_sum = torch::sum(input * input, {-1}, true);  // Keep dims for broadcasting
        torch::Tensor expected = input / (square_sum + 1e-6f);
        
        // Build custom tensors for kernel
        custom::Tensor input_tensor = from_torch_tensor(input_copy);
        std::optional<custom::Tensor> output_tensor = std::nullopt;
        
        if (config.has_output) {
            // Out-of-place: create output tensor
            custom::Tensor out = custom::empty_like(input_tensor);
            output_tensor.emplace(std::move(out));
        }
        
        // Run kernel
        tiny_infer::kernels::last_dim_l2_norm(input_tensor, output_tensor, 1e-6f, nullptr);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        
        // Verify results
        float atol = (config.dtype == TensorDType::FP32) ? 1e-4f : 1e-2f;
        float rtol = (config.dtype == TensorDType::FP32) ? 1e-4f : 1e-2f;
        
        bool pass = false;
        custom::Tensor& result_tensor = config.has_output ? output_tensor.value() : input_tensor;
        
        if (config.dtype == TensorDType::FP32) {
            pass = check_tensor_close<float>(expected, result_tensor, atol, rtol);
        } else {
            pass = check_tensor_close<__nv_bfloat16>(expected, result_tensor, atol, rtol);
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
    printf("     Normalization Kernel Test Suite    \n");
    printf("========================================\n\n");
    
    int passed = 0, failed = 0;
    
    // Run RMSNorm tests
    printf("----------------------------------------\n");
    printf("  RMSNorm Tests\n");
    printf("----------------------------------------\n\n");
    Compiler::init_static_vars(get_env<std::string>("LIBRARY_ROOT_PATH", ""), get_env<std::string>("CUDA_HOME_PATH", ""));
    for (const auto& config : test_configs) {
        printf("Testing: %s\n", config.description);
        
        bool result = false;
        if (config.dtype == TensorDType::FP32) {
            result = run_rmsnorm_test<float, float>(config);
        } else if (config.dtype == TensorDType::BF16) {
            result = run_rmsnorm_test<c10::BFloat16, __nv_bfloat16>(config);
        }
        
        if (result) {
            printf("\033[0;32m  ✓ PASSED\033[0m\n\n");
            passed++;
        } else {
            printf("\033[0;31m  ✗ FAILED\033[0m\n\n");
            failed++;
        }
    }
    
    // Run L2 Norm tests
    printf("----------------------------------------\n");
    printf("  L2 Norm Tests\n");
    printf("----------------------------------------\n\n");
    
    for (const auto& config : l2norm_test_configs) {
        printf("Testing: %s\n", config.description);
        
        bool result = false;
        if (config.dtype == TensorDType::FP32) {
            result = run_l2norm_test<float, float>(config);
        } else if (config.dtype == TensorDType::BF16) {
            result = run_l2norm_test<c10::BFloat16, __nv_bfloat16>(config);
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
