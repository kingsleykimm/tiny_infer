#include "kernels/kernel.h"
#include "test_utils.h"
#include <c10/core/DeviceType.h>
#include <c10/core/TensorOptions.h>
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

    attention(tensQ, tensK, tensV, tensO, tens_lse, "vanilla", nullptr, use_wmma);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    constexpr double atol = 1e-4;
    constexpr double rtol = 1e-2;
    bool output_pass = torch::allclose(expected_O, O, atol, rtol);
    bool lse_pass = torch::allclose(expected_lse, lse, atol, rtol);

    if (!output_pass) {
        const float mean_diff =
            torch::abs(expected_O - O).mean().item().toFloat();
        printf("  Output diff avg abs: %.6f\n", mean_diff);
    }
    if (!lse_pass) {
        const float mean_diff =
            torch::abs(expected_lse - lse).mean().item().toFloat();
        printf("  LSE diff avg abs: %.6f\n", mean_diff);
    }

    return {output_pass, lse_pass};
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
        {1, 8, 32, 128},
        {2, 8, 64, 128},
        {1, 4, 16, 64},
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
        t = torch::transpose(t, 2, 3).contiguous();
        custom::Tensor inp = custom::from_torch_tensor(t);
        custom::Tensor out = custom::empty(std::vector<size_t>(shape.begin(), shape.end()), inp.dtype, inp.device);
        permute(inp, out, 2, 3, NULL);
        bool pass = test_utils::check_tensor_close<float>(t, out, 1e-3, 1e-5);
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
        t = torch::transpose(t, 1, 2).contiguous();
        // perform manual permute here
        std::vector<size_t> out_shape = std::vector<size_t>(shape.begin(), shape.end());
        std::swap(out_shape[1], out_shape[2]);        
        custom::Tensor out = custom::empty(out_shape, inp.dtype, inp.device);
        test_utils::inspect_tensor(out, 10);
        permute(inp, out, 1, 2, NULL);
        test_utils::inspect_tensor(out, 10);
        bool pass = test_utils::check_tensor_close<__nv_bfloat16>(t, out, 1e-3, 1e-5);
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
    // test_flash_attention_wmma_bf16();
    test_permute_bf16();
    // test_permute_fp32();
    return 0;
}
