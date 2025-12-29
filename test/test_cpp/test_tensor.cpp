#include <tiny_infer/utils/tensor.h>
#include <ATen/ops/pad_sequence.h>
#ifndef TORCH_H
#define TORCH_H
#include "torch/torch.h"
#endif
#include "./test_utils.h"
#include <tiny_infer/utils/dtype.h>
#include <cassert>

namespace {
const std::vector<std::vector<int64_t>> repeat_interleave_shapes = {
    {8},
    {2, 3},
    {2, 3, 4},
    {1, 2, 3, 2}
};

const std::vector<int> repeat_interleave_dims = {0, 1, 2, 3};
const std::vector<size_t> repeat_interleave_num_repeats = {2, 3, 2, 4};

// ANSI color codes
const char* GREEN = "\033[32m";
const char* RED = "\033[31m";
const char* RESET = "\033[0m";
} // namespace

template<typename TensorType, typename ScalarType>
bool test_repeat_interleave(const std::vector<int64_t>& shape, int dim, size_t num_repeats, int device, torch::ScalarType torch_dtype, TensorDType tensor_dtype) {
    torch::TensorOptions options;
    if (device < 0) {
        options = torch::TensorOptions().device(torch::kCPU).dtype(torch_dtype);
    }
    else {
        if (!torch::cuda::is_available()) {
            std::cout << "CUDA not available, skipping repeat_interleave test on CUDA device." << std::endl;
            return true;
        }
        options = torch::TensorOptions().device(torch::kCUDA).dtype(torch_dtype);
    }
    torch::Tensor t = torch::rand(shape, options);
    // shape conversion
    std::vector<size_t> conv_shape(shape.begin(), shape.end());
    custom::Tensor myT(conv_shape,
               reinterpret_cast<void *>(t.data_ptr<TensorType>()),
               false,
               device,
               tensor_dtype);
    custom::Tensor repeated = custom::repeat_interleave(myT, dim, num_repeats);
    torch::Tensor expected_repeated = torch::repeat_interleave(t, num_repeats, dim);
    return test_utils::check_tensor_close<ScalarType>(expected_repeated, repeated, 1e-04f, 1e-02f);
}

void test_repeat_interleave_fp32() {
    assert(repeat_interleave_shapes.size() == repeat_interleave_dims.size());
    assert(repeat_interleave_shapes.size() == repeat_interleave_num_repeats.size());

    for (size_t i = 0; i < repeat_interleave_shapes.size(); ++i) {
        printf("FP32 repeat_interleave -> shape: %s, dim: %d, num_repeats: %zu\n",
               test_utils::shape_to_string(repeat_interleave_shapes[i]).c_str(),
               repeat_interleave_dims[i],
               repeat_interleave_num_repeats[i]);
        bool cpu_pass = test_repeat_interleave<float, float>(
            repeat_interleave_shapes[i],
            repeat_interleave_dims[i],
            repeat_interleave_num_repeats[i],
            -1,
            torch::kFloat32,
            TensorDType::FP32);
        bool cuda_pass = test_repeat_interleave<float, float>(
            repeat_interleave_shapes[i],
            repeat_interleave_dims[i],
            repeat_interleave_num_repeats[i],
            0,
            torch::kFloat32,
            TensorDType::FP32);
        if (cuda_pass & cpu_pass) {
            printf("%sFP32 tests passed!%s\n", GREEN, RESET);
        }
        else {
            printf("%sFP32 tests failed (CUDA: %s, CPU: %s)%s\n", RED, cuda_pass ? "y" : "n", cpu_pass ? "y" : "n", RESET);
        }
    }
}

void test_repeat_interleave_bf16() {
    assert(repeat_interleave_shapes.size() == repeat_interleave_dims.size());
    assert(repeat_interleave_shapes.size() == repeat_interleave_num_repeats.size());

    for (size_t i = 0; i < repeat_interleave_shapes.size(); ++i) {
        printf("BF16 repeat_interleave -> shape: %s, dim: %d, num_repeats: %zu\n",
               test_utils::shape_to_string(repeat_interleave_shapes[i]).c_str(),
               repeat_interleave_dims[i],
               repeat_interleave_num_repeats[i]);
        bool cuda_pass = test_repeat_interleave<at::BFloat16, __nv_bfloat16>(
            repeat_interleave_shapes[i],
            repeat_interleave_dims[i],
            repeat_interleave_num_repeats[i],
            0,
            torch::kBFloat16,
            TensorDType::BF16);
        bool cpu_pass = test_repeat_interleave<at::BFloat16, at::BFloat16>(
            repeat_interleave_shapes[i],
            repeat_interleave_dims[i],
            repeat_interleave_num_repeats[i],
            -1,
            torch::kBFloat16,
            TensorDType::BF16);
        if (cuda_pass & cpu_pass) {
            printf("%sBF16 tests passed!%s\n", GREEN, RESET);
        }
        else {
            printf("%sBF16 tests failed (CUDA: %s, CPU: %s)%s\n", RED, cuda_pass ? "y" : "n", cpu_pass ? "y" : "n", RESET);
        }
    }

}

void test_stack_fp32(StreamPool& streams) {
    const std::vector<std::vector<size_t>> shapes = {
        {2, 3, 4}
    };

    const std::vector<int> devices = {-1, 0};
    int stack_size = 4;

    for (auto shape : shapes) {
        for (int device : devices) {
            std::vector<custom::Tensor*> tensor_list;
            std::vector<custom::Tensor> temp_tensor_list;
            std::vector<torch::Tensor> torch_tensor_list;
            torch::TensorOptions options;
            std::vector<int64_t> shape_vec(shape.begin(), shape.end());
            at::IntArrayRef at_shape(shape_vec);
            if (device < 0) {
                options = torch::TensorOptions().device(torch::kCPU).dtype(torch::kFloat32);
            }
            else {
                options = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kFloat32);
            }
            for (int i = 0; i < stack_size; i++) {
                torch::Tensor t = torch::rand(at_shape, options);
                custom::Tensor t_custom = custom::from_torch_tensor(t);
                torch_tensor_list.push_back(t);
                temp_tensor_list.push_back(custom::deepcopy(t_custom));
            }

            for (int i = 0; i < temp_tensor_list.size(); i++) {
                tensor_list.push_back(&temp_tensor_list[i]);
            }
            custom::Tensor stacked = custom::stack(tensor_list, 3, streams);
            torch::Tensor stacked_torch = torch::stack(torch_tensor_list, 3);
            test_utils::check_tensor_close<float>(stacked_torch, stacked, 1e-04f, 1e-02f);
        }
        
    }
}
void test_stack_bf16(StreamPool& streams) {
    const std::vector<std::vector<size_t>> shapes = {
        {2, 3, 4}
    };

    const std::vector<int> devices = {-1, 0};
    int stack_size = 4;

    for (auto shape : shapes) {
        for (int device : devices) {
            std::vector<custom::Tensor*> tensor_list;
            std::vector<custom::Tensor> temp_tensor_list;
            std::vector<torch::Tensor> torch_tensor_list;
            torch::TensorOptions options;
            std::vector<int64_t> shape_vec(shape.begin(), shape.end());
            at::IntArrayRef at_shape(shape_vec);
            if (device < 0) {
                options = torch::TensorOptions().device(torch::kCPU).dtype(torch::kBFloat16);
            }
            else {
                options = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kBFloat16);
            }
            for (int i = 0; i < stack_size; i++) {
                torch::Tensor t = torch::rand(at_shape, options);
                custom::Tensor t_custom = custom::from_torch_tensor(t);
                torch_tensor_list.push_back(t);
                temp_tensor_list.push_back(custom::deepcopy(t_custom));
            }

            for (int i = 0; i < temp_tensor_list.size(); i++) {
                tensor_list.push_back(&temp_tensor_list[i]);
            }
            custom::Tensor stacked = custom::stack(tensor_list, 3, streams);
            torch::Tensor stacked_torch = torch::stack(torch_tensor_list, 3);
            test_utils::check_tensor_close<__nv_bfloat16>(stacked_torch, stacked, 1e-02f, 1e-02f);
        }
        
    }
}

void test_concat_fp32(StreamPool& streams) {
    const std::vector<std::vector<size_t>> shapes = {
        {35, 32, 158},
        {35, 80, 158},
        {35, 40, 158},
    };

    const std::vector<int> devices = {-1, 0};

    for (int device : devices) {
        std::vector<custom::Tensor*> tensor_list;
        std::vector<custom::Tensor> temp_tensor_list;
        std::vector<torch::Tensor> torch_tensor_list;
        torch::TensorOptions options;
        if (device < 0) {
            options = torch::TensorOptions().device(torch::kCPU).dtype(torch::kFloat32);
        }
        else {
            options = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kFloat32);
        }
        for (auto shape : shapes) {
            std::vector<int64_t> shape_vec(shape.begin(), shape.end());
            at::IntArrayRef at_shape(shape_vec);
            torch::Tensor t = torch::rand(at_shape, options);
            custom::Tensor t_custom = custom::from_torch_tensor(t);
            torch_tensor_list.push_back(t);
            temp_tensor_list.push_back(custom::deepcopy(t_custom));
        }
        for (int i = 0; i < temp_tensor_list.size(); i++) {
            tensor_list.push_back(&temp_tensor_list[i]);
        }

        custom::Tensor concatenated = custom::concat(tensor_list, 1, streams);
        torch::Tensor concatenated_torch = torch::cat(torch_tensor_list, 1);
        test_utils::check_tensor_close<float>(concatenated_torch, concatenated, 1e-04f, 1e-02f);
    }       
}
void test_concat_bf16(StreamPool& streams) {
    const std::vector<std::vector<size_t>> shapes = {
        {35, 32, 158},
        {35, 80, 158},
        {35, 40, 158},
    };

    const std::vector<int> devices = {-1, 0};

    for (int device : devices) {
        std::vector<custom::Tensor*> tensor_list;
        std::vector<torch::Tensor> torch_tensor_list;
        std::vector<custom::Tensor> temp_tensor_list;
        torch::TensorOptions options;
        if (device < 0) {
            options = torch::TensorOptions().device(torch::kCPU).dtype(torch::kBFloat16);
        }
        else {
            options = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kBFloat16);
        }
        for (auto shape : shapes) {
            std::vector<int64_t> shape_vec(shape.begin(), shape.end());
            at::IntArrayRef at_shape(shape_vec);
            torch::Tensor t = torch::rand(at_shape, options);
            custom::Tensor t_custom = custom::from_torch_tensor(t);
            torch_tensor_list.push_back(t);
            temp_tensor_list.push_back(custom::deepcopy(t_custom));
        }
        for (int i = 0; i < temp_tensor_list.size(); i++) {
            tensor_list.push_back(&temp_tensor_list[i]);
        }

        custom::Tensor concatenated = custom::concat(tensor_list, 1, streams);
        torch::Tensor concatenated_torch = torch::cat(torch_tensor_list, 1);
        test_utils::check_tensor_close<__nv_bfloat16>(concatenated_torch, concatenated, 1e-04f, 1e-02f);
    }       
}

void test_pad_sequence() {

    std::vector<size_t> shapes = {
        42, 32, 50, 810, 98
    };
    const std::vector<int> devices = {-1, 0};
    StreamPool streams = StreamPool(10, 1);
    for (int device : devices) {
        std::vector<custom::Tensor*> tensor_list;
        std::vector<custom::Tensor> temp_tensor_list;
        std::vector<torch::Tensor> torch_tensor_list;
        torch::TensorOptions options;
        if (device < 0) {
            options = torch::TensorOptions().device(torch::kCPU).dtype(torch::kInt32);
        }
        else {
            options = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kInt32);
        }
        for (auto shape : shapes) {
            torch::Tensor t = torch::arange(shape, options);
            custom::Tensor t_custom = custom::from_torch_tensor(t);
            torch_tensor_list.push_back(t);
            temp_tensor_list.push_back(custom::deepcopy(t_custom));
        }
        for (int i = 0; i < temp_tensor_list.size(); i++) {
            tensor_list.push_back(&temp_tensor_list[i]);
        }
        custom::Tensor padded = custom::pad_sequence<int32_t>(tensor_list, true, int32_t(0), "right", streams);
        torch::Tensor padded_torch = torch::pad_sequence(torch_tensor_list, true, int32_t(0), "right");
        test_utils::check_tensor_close<int32_t>(padded_torch, padded, 0.0f, 0.0f);
    }
}
void simple_test_add() {

    torch::TensorOptions options = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kFloat32);
    torch::Tensor t1 = torch::rand({2, 3, 8, 64}, options);
    torch::Tensor t2 = torch::rand({2, 3, 8, 64}, options);
    torch::Tensor t3 = t1 + t2;
    custom::Tensor t1_custom = custom::from_torch_tensor(t1);
    custom::Tensor t2_custom = custom::from_torch_tensor(t2);
    custom::Tensor t3_custom = t1_custom + t2_custom;

    test_utils::check_tensor_close<float>(t3, t3_custom, 1e-04f, 1e-02f);

    torch::TensorOptions options_bf = torch::TensorOptions().device(torch::kCUDA).dtype(torch::kBFloat16);
    torch::Tensor t1_bf = torch::rand({2, 3, 8, 64}, options_bf);
    torch::Tensor t2_bf = torch::rand({2, 3, 8, 64}, options_bf);
    torch::Tensor t3_bf = t1_bf + t2_bf;
    custom::Tensor t1_bf_custom = custom::from_torch_tensor(t1_bf);
    custom::Tensor t2_bf_custom = custom::from_torch_tensor(t2_bf);
    custom::Tensor t3_bf_custom = t1_bf_custom + t2_bf_custom;
    test_utils::check_tensor_close<__nv_bfloat16>(t3_bf, t3_bf_custom, 1e-04f, 1e-02f);
}


int main() {
    // test_repeat_interleave_fp32();
    // test_repeat_interleave_bf16();

    test_pad_sequence();
    return 0;
}
