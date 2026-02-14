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
#include <tiny_infer/kernels_api.h>

void test_softmax_last_dim_fp32() {
    const auto options =
        torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    const std::vector<std::vector<int64_t>> shapes = {
        {4, 32, 1024}, {4, 32, 2048}, {4, 32, 513}, {4, 32, 1}};

    bool all_pass = true;
    for (const auto &shape : shapes) {
        const std::string shape_str = test_utils::shape_to_string(shape);
        printf("Running FP32 softmax on shape %s\n", shape_str.c_str());

        torch::Tensor A = torch::rand(shape, options);
        torch::Tensor expected = torch::softmax(A, -1);

        std::vector<size_t> dims = test_utils::to_size_t_dims(shape);
        custom::Tensor myT(dims, static_cast<int>(shape.size()),
                   reinterpret_cast<std::byte *>(A.data_ptr<float>()),
                   /*owns_memory=*/false, /*device=*/0, /*rank=*/0,
                   TensorDType::FP32);
        tiny_infer::kernels::softmax(myT, -1, NULL);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        bool pass = torch::allclose(expected, A, 1e-04, 1e-04);
        if (pass) {
            printf("\033[0;32m  shape %s passed\033[0m\n", shape_str.c_str());
        } else {
            printf("\033[0;31m  shape %s failed\033[0m\n", shape_str.c_str());
        }
        all_pass &= pass;
    }

    if (all_pass) {
        printf("\033[0;32mtest_softmax_last_dim_fp32 passed!\033[0m\n");
    } else {
        printf("\033[0;31mtest_softmax_last_dim_fp32 failed!\033[0m\n");
    }
}

// these tests are outdated and need to be rewritten
// void test_vocab_softmax_bf16() {
//     std::vector<int64_t> shape_vec = {2, 3, 151936};
//     torch::TensorOptions options = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kBFloat16);
//     at::IntArrayRef shape_ref(shape_vec);
//     torch::Tensor inp = torch::normal(0, 1, shape_ref, std::nullopt, options);
//     torch::Tensor expected = torch::softmax(inp, -1).clone().to(torch::kFloat32);
//     custom::Tensor test = custom::from_torch_tensor(inp);
//     custom::Tensor out = custom::empty({test.shape[0], test.shape[1]}, TensorDType::INT32, test.device);
//     custom::Tensor seen_tokens = custom::full({test.shape[0], test.shape[1]}, false, -1);
//     vocab_softmax(test, out, seen_tokens, std::nullopt, 1.0f, false, 20, 0.0f, 1.0f, nullptr);
//     test_utils::inspect_tensor(out, 10);
// }

// void test_vocab_softmax_fp32() {
//     std::vector<int64_t> shape_vec = {2, 3, 151936};
//     torch::TensorOptions options = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kBFloat16);
//     at::IntArrayRef shape_ref(shape_vec);
//     torch::Tensor inp = torch::normal(0, 1, shape_ref, std::nullopt, options);
//     test_utils::inspect_tensor(inp, 32);
//     torch::Tensor expected = torch::softmax(inp, -1).clone().to(torch::kFloat32);
//     custom::Tensor test = custom::from_torch_tensor(inp);
//     torch::Tensor argmax_expected = torch::argmax(expected, -1).clone().to(torch::kInt32);
//     custom::Tensor out = custom::empty({test.shape[0], test.shape[1]}, TensorDType::INT32, test.device);
//     custom::Tensor seen_tokens = custom::full({test.shape[0], test.shape[1]}, false, -1);
//     vocab_softmax(test, out, seen_tokens, std::nullopt, 1.0f, false, 20, 0.8f, 1.0f, nullptr);
//     test_utils::inspect_tensor(out, 10);
// }



void test_softmax_last_dim_bf16() {
    const auto options =
        torch::TensorOptions().dtype(torch::kBFloat16).device(torch::kCUDA);
    const std::vector<std::vector<int64_t>> shapes = {
        {4, 32, 1024}, {4, 32, 2048}, {4, 32, 513}, {4, 32, 1}};

    bool all_pass = true;
    for (const auto &shape : shapes) {
        const std::string shape_str = test_utils::shape_to_string(shape);
        printf("Running BF16 softmax on shape %s\n", shape_str.c_str());

        torch::Tensor A = torch::rand(shape, options);
        torch::Tensor expected = torch::softmax(A, -1);

        std::vector<size_t> dims = test_utils::to_size_t_dims(shape);
        auto *data_ptr =
            reinterpret_cast<__nv_bfloat16 *>(A.data_ptr<c10::BFloat16>());
        custom::Tensor myT(dims, static_cast<int>(shape.size()),
                   reinterpret_cast<std::byte *>(data_ptr), false, 0, 0,
                   TensorDType::BF16);
        myT.to(0);

        tiny_infer::kernels::softmax(myT, -1, NULL);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

        bool pass = torch::allclose(expected, A, 1e-04, 1e-04);
        if (pass) {
            printf("\033[0;32m  shape %s passed\033[0m\n", shape_str.c_str());
        } else {
            printf("\033[0;31m  shape %s failed\033[0m\n", shape_str.c_str());
        }
        all_pass &= pass;
    }

    if (all_pass) {
        printf("\033[0;32mtest_softmax_last_dim_bf16 passed!\033[0m\n");
    } else {
        printf("\033[0;31mtest_softmax_last_dim_bf16 failed!\033[0m\n");
    }
}

int main() {
    // test_softmax_last_dim_fp32();
    // test_softmax_last_dim_bf16();
    // test_vocab_softmax_bf16();
    // test_vocab_softmax_fp32();
    return 0;

}
