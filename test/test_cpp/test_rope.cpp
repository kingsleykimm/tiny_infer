#include "test_utils.h"
#include <tiny_infer/kernels_api.h>
#include <tiny_infer/utils/tensor.h>
#include <c10/core/ScalarType.h>
#include <c10/util/BFloat16.h>
#ifndef TORCH_H
#include "torch/torch.h"
#define TORCH_H
#endif

const std::vector<std::vector<int64_t>> shapes = {
    // {1, 1, 4, 32},
    {1, 8, 256, 128},
    {2, 8, 64, 128},
    {1, 4, 16, 64},
    {2, 2, 32, 256},
};
const float rope_theta = 1000000.0;
torch::Tensor torch_rope_implementation(torch::Tensor q) {
    int ndim = q.sizes().size();
    long batch_size = q.size(0);
    long num_heads = q.size(1);
    long seq_len = q.size(2);
    long D = q.size(3);
    torch::Tensor float_q = q.to(torch::kFloat32);
    torch::Tensor indices = torch::arange(D / 2, q.options().dtype(torch::kLong)).repeat_interleave(2, 0) * 2.0f / D;
    // torch::Tensor denominator = torch::pow(torch::tensor(rope_theta).to(float_q.options()), -1 * indices).repeat_interleave(seq_len, 0).reshape({seq_len, D});
    // this commented out version is wrong, since it will repeat denom[0] seq_len times, then denom[1] seq_len times, etc. either use repeat here, or just tile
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


template<typename TorchType, typename ScalarType>
bool run_rope_test(std::vector<int64_t> shape, int device, c10::ScalarType torch_dtype, TensorDType tensor_dtype){ 
    torch::TensorOptions options;
    if (device < 0) {
        options = torch::TensorOptions().device(torch::kCPU).dtype(torch_dtype);
    }
    else {
        options = torch::TensorOptions().device(torch::kCUDA).dtype(torch_dtype);
    }

    torch::Tensor A = torch::rand(shape, options);
    torch::Tensor expected = torch_rope_implementation(A);
    custom::Tensor myA = custom::from_torch_tensor(A);
    tiny_infer::kernels::RoPE(myA, rope_theta, false, -1, NULL);
    CUDA_CHECK(cudaDeviceSynchronize());
    // test_utils::inspect_tensor(expected, 96, 128);
    // test_utils::inspect_tensor(myA, 96, 128);
    return test_utils::check_tensor_close<ScalarType>(expected, myA, 1e-2, 1e-2);
}



void test_rope_fp32() {
    bool all_pass = true;
    // cpu tests
    for (auto& shape : shapes) {
        const std::string shape_str = test_utils::shape_to_string(shape);
        printf("Running FP32 RoPE on shape %s\n", shape_str.c_str());
        bool pass = run_rope_test<float, float>(shape, 0, torch::kFloat32, TensorDType::FP32);
        if (pass) {
            printf("\033[0;32m  shape %s passed\033[0m\n", shape_str.c_str());
        } else {
            printf("\033[0;31m  shape %s failed\033[0m\n", shape_str.c_str());
        }
        all_pass &= pass;
    }
    if (all_pass) {
        printf("\033[0;32mtest_rope_fp32 passed!\033[0m\n");
    } else {
        printf("\033[0;31mtest_rope_fp32 failed!\033[0m\n");
    }
}

void test_rope_bf16() {
    bool all_pass = true;
    for (auto& shape : shapes) {
        const std::string shape_str = test_utils::shape_to_string(shape);
        printf("Running BF16 RoPE on shape %s\n", shape_str.c_str());
        bool pass = run_rope_test<c10::BFloat16, __nv_bfloat16>(shape, 0, torch::kBFloat16, TensorDType::BF16);
        if (pass) {
            printf("\033[0;32m  shape %s passed\033[0m\n", shape_str.c_str());
        } else {
            printf("\033[0;31m  shape %s failed\033[0m\n", shape_str.c_str());
        }
        all_pass &= pass;
    }
    if (all_pass) {
        printf("\033[0;32mtest_rope_bf16 passed!\033[0m\n");
    } else {
        printf("\033[0;31mtest_rope_bf16 failed!\033[0m\n");
    }
}


int main() {
    test_rope_fp32();
    test_rope_bf16();
    return 0;   
}
