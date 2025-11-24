#ifndef TEST_TEST_UTILS_H
#define TEST_TEST_UTILS_H

#include "../qwen2c/utils/dtype.h"
#include <c10/core/Device.h>
#include <iostream>
#include <cstdint>
#include <sstream>
#include <string>
#include <vector>
#ifndef TORCH_H
#define TORCH_H
#include "torch/torch.h"
#endif
#include "../qwen2c/utils/tensor.h"

namespace test_utils {

inline std::string shape_to_string(const std::array<size_t, 5> &shape) {
    std::ostringstream stream;
    stream << "(";
    for (size_t i = 0; i < shape.size(); ++i) {
        stream << shape[i];
        if (i + 1 < shape.size()) {
            stream << ", ";
        }
    }
    stream << ")";
    return stream.str();
}
inline std::string shape_to_string(const std::vector<int64_t> &shape) {
    std::ostringstream stream;
    stream << "(";
    for (size_t i = 0; i < shape.size(); ++i) {
        stream << shape[i];
        if (i + 1 < shape.size()) {
            stream << ", ";
        }
    }
    stream << ")";
    return stream.str();
}

inline std::vector<size_t> to_size_t_dims(const std::vector<int64_t> &shape) {
    std::vector<size_t> dims;
    dims.reserve(shape.size());
    for (const auto dim : shape) {
        dims.push_back(static_cast<size_t>(dim));
    }
    return dims;
}

inline void inspect_tensor(const torch::Tensor &tensor, int n) {
    std::cout << tensor.flatten().slice(0, 0, n) << std::endl;
}

inline void inspect_tensor(custom::Tensor &tensor, int n) {
    std::cout << tensor.to_string(n, 0, -1) << std::endl;
}

inline void inspect_tensor(const torch::Tensor &tensor, int s, int e) {
    std::cout << tensor.flatten().slice(0, s, e) << std::endl;
}


inline void inspect_tensor(custom::Tensor &tensor, int s, int e) {
    std::cout << tensor.to_string(e - s, s, e) << std::endl;
}



inline bool check_tensor_close(const torch::Tensor &tensor1, const torch::Tensor &tensor2, float atol, float rtol) {
    bool pass = torch::allclose(tensor1, tensor2, atol, rtol);
    if (!pass) {
        std::cout << "Tensor mismatch" << std::endl;
        std::cout << "Diff: " << torch::abs(tensor1 - tensor2).mean().item().toFloat() << std::endl;
    }
    else {
        std::cout << "Tensor passed" << std::endl;
    }
    return pass;
}

// overloaded method to check between two custom class tensors
template <typename ScalarType>
inline bool check_tensor_close(torch::Tensor& tensor1, custom::Tensor& tensor2, float atol, float rtol) {
    // load tensor2 data into 
    tensor1 = tensor1.contiguous();
    std::vector<int64_t> shape_ref_vec(tensor2.shape.begin(), tensor2.shape.begin() + tensor2.ndim);
    at::IntArrayRef arr(shape_ref_vec);
    std::vector<int64_t> strides_vec(tensor2.strides.begin(), tensor2.strides.begin() + tensor2.ndim);
    at::IntArrayRef strides(strides_vec);
    torch::TensorOptions options;
    options = torch::TensorOptions().device(tensor1.device()).dtype(tensor1.dtype());
    // Check if tensor2 data is on CUDA device

    torch::Tensor tens2 = torch::from_blob(tensor2.get_data<ScalarType>(), arr, strides,options);
    tens2 = tens2.contiguous();

    
    // std::cout << "Expected: \n";
    // std::cout << tensor1.flatten().slice(0, 255, std::min(355, (int)tensor1.numel())) << "\n";
    // std::cout << "Actual: \n";
    // std::cout << tens2.flatten().slice(0, 255, std::min(355, (int)tens2.numel())) << "\n";
    bool pass = torch::allclose(tensor1, tens2, rtol, atol);
    if (!pass) {
        int argmax_ind = torch::abs(tensor1 - tens2).argmax().item().toInt();
        std::cout << "\033[0;31mTensor mismatch\033[0m" << std::endl;
        printf("\033[0;31mTorch shape: %s, Strides: %s\033[0m\n", shape_to_string(tensor1.sizes().vec()).c_str(), shape_to_string(tensor1.strides().vec()).c_str());
        printf("\033[0;31mShape: %s, Strides: %s\033[0m\n", shape_to_string(tens2.sizes().vec()).c_str(), shape_to_string(tens2.strides().vec()).c_str());
        std::cout << "\033[0;31mInd Diff: " << torch::abs(tensor1 - tens2).argmax().item() << "\033[0m" << std::endl;
        std::cout << "\033[0;31mDiff: " << torch::abs(tensor1 - tens2).max().item() << "\033[0m" << std::endl;
        std::cout << "\033[0;31mAvg Diff : " << torch::abs(tensor1 - tens2).mean().item() << "\033[0m" << std::endl;
        std::cout << "\033[0;31mTensor 1 : " << tensor1.flatten()[argmax_ind].item() << "\033[0m" << std::endl;
        std::cout << "\033[0;31mTensor 2 : " << tens2.flatten()[argmax_ind].item() << "\033[0m" << std::endl;
    }
    else {
        int argmax_ind = torch::abs(tensor1 - tens2).argmax().item().toInt();
        std::cout << "\033[0;32mTensor passed\033[0m" << std::endl;
        printf("\033[0;32mTorch shape: %s, Strides: %s\033[0m\n", shape_to_string(tensor1.sizes().vec()).c_str(), shape_to_string(tensor1.strides().vec()).c_str());
        printf("\033[0;32mShape: %s, Strides: %s\033[0m\n", shape_to_string(tens2.sizes().vec()).c_str(), shape_to_string(tens2.strides().vec()).c_str());
        std::cout << "\033[0;32mInd Diff: " << torch::abs(tensor1 - tens2).argmax().item().toFloat() << "\033[0m" << std::endl;
        std::cout << "\033[0;32mDiff: " << torch::abs(tensor1 - tens2).max().item().toFloat() << "\033[0m" << std::endl;
        std::cout << "\033[0;32mTensor 1 : " << tensor1.flatten()[argmax_ind].item() << "\033[0m" << std::endl;
        std::cout << "\033[0;32mTensor 2 : " << tens2.flatten()[argmax_ind].item() << "\033[0m" << std::endl;
    }
    return pass;
}

inline custom::Tensor from_torch_tensor(const torch::Tensor &tensor) {
    std::vector<size_t> shape_ref_vec(tensor.sizes().vec().begin(), tensor.sizes().vec().end());
    std::vector<size_t> strides_vec(tensor.strides().vec().begin(), tensor.strides().vec().end());

    TensorDType dtype;

    switch (tensor.scalar_type()) {
        case torch::kFloat32:
            dtype = TensorDType::FP32;
            break;
        case torch::kFloat16:
            dtype = TensorDType::FP16;
            break;
        case torch::kBFloat16:
            dtype = TensorDType::BF16;
            break;
    }

    int device;
    torch::Device dev = tensor.device();
    switch (dev.type()) {
        case torch::DeviceType::CPU:
            device = -1;
            break;
        case torch::DeviceType::CUDA:
            device = dev.index();
            break;
    }
    

    custom::Tensor custom_tensor(shape_ref_vec, static_cast<int>(shape_ref_vec.size()), reinterpret_cast<std::byte *>(tensor.data_ptr()), false, device, device, dtype);
    return std::move(custom_tensor);
}


} // namespace test_utils

#endif // TEST_TEST_UTILS_H
