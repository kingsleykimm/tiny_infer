#pragma once

#include "ATen/TensorIndexing.h"
#include "ATen/core/ivalue_inl.h"
#include "c10/core/TensorOptions.h"
#include "tiny_infer/utils/error.hpp"
#include <tiny_infer/utils/dtype.h>
#include <c10/core/Device.h>
#include <iostream>
#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

#include <tiny_infer/utils/tensor.h>

namespace test_utils {

    static constexpr float float8_e4m3_amax = 448.0;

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
    auto sizes = tensor.sizes();
    std::vector<size_t> shape_ref_vec(sizes.begin(), sizes.end());
    auto strides = tensor.strides();
    std::vector<size_t> strides_ref_vec(strides.begin(), strides.end());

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
        case torch::kInt32:
            dtype = TensorDType::INT32;
            break;
        case torch::kInt64:
            dtype = TensorDType::INT64;
            break;
        case torch::kBool:
            dtype = TensorDType::BOOL;
            break;
        default:
            throw std::runtime_error("Unsupported tensor type");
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

    for (int i = 0; i < custom_tensor.ndim; i++){ 
        custom_tensor.strides[i] = strides_ref_vec[i];
    }
    return std::move(custom_tensor);
}


// Quantize a 2D tensor to FP8 with 1D block scaling (per-row, 128-element blocks)
// Returns a tuple of (quantized_tensor, scale_factors)
// Scale factors have shape (num_rows, num_k_blocks) where num_k_blocks = K / 128
inline std::tuple<torch::Tensor, torch::Tensor> quantize_fp8_1d_block(
    const torch::Tensor& t,
    Major sf_major,
    torch::Device device = torch::kCUDA
) {
    HOST_ASSERT(t.ndimension() == 2, "quantizing tensor must be 2 dimensions");
    auto t_float = t.to(torch::kFloat32).contiguous().cpu();
    const auto shapes = t_float.sizes().vec();
    const int64_t num_rows = shapes[0];
    const int64_t k_dim = shapes[1];
    HOST_ASSERT(k_dim % 128 == 0, "K dimension must be divisible by 128 for FP8 block scaling");

    int num_k_blocks = k_dim / 128;

    torch::TensorOptions sf_options = torch::TensorOptions().dtype(torch::kFloat32);
    torch::Tensor sf;
    if (sf_major == Major::K) {
        sf = torch::empty({num_rows, num_k_blocks}, sf_options);
    }
    else {
        sf = torch::empty({num_k_blocks, num_rows}, sf_options).t().contiguous();
    }
    torch::Tensor quantized = torch::empty({num_rows, k_dim}, sf_options);

    auto t_accessor = t_float.accessor<float, 2>();
    auto sf_accessor = sf.accessor<float, 2>();
    auto q_accessor = quantized.accessor<float, 2>();

    for (int64_t row = 0; row < num_rows; row++) {
        for (int chunk = 0; chunk < num_k_blocks; chunk++) {
            float max_abs = 0.0f;
            for (int i = 0; i < 128; i++) {
                float val = std::abs(t_accessor[row][chunk * 128 + i]);
                max_abs = std::max(max_abs, val);
            }
            float scale = max_abs > 0.0f ? float8_e4m3_amax / max_abs : 1.0f;
            float inv_scale = max_abs > 0.0f ? max_abs / float8_e4m3_amax : 1.0f;
            sf_accessor[row][chunk] = inv_scale;

            for (int i = 0; i < 128; i++) {
                float val = t_accessor[row][chunk * 128 + i] * scale;
                val = std::max(-float8_e4m3_amax, std::min(float8_e4m3_amax, val));
                q_accessor[row][chunk * 128 + i] = val;
            }
        }
    }

    torch::Tensor quantized_fp8 = quantized.to(torch::kFloat8_e4m3fn).to(device);
    torch::Tensor sf_device = sf.to(device);

    return std::make_tuple(quantized_fp8, sf_device);
}

// Quantize a 2D tensor to FP8 with 2D block scaling (128x128 blocks)
// Returns a tuple of (quantized_tensor, scale_factors)
// Scale factors have shape (num_k_blocks, num_n_blocks) in K-major layout
inline std::tuple<torch::Tensor, torch::Tensor> quantize_fp8_2d_block(
    const torch::Tensor& t,
    torch::Device device = torch::kCUDA
) {
    HOST_ASSERT(t.ndimension() == 2, "quantizing tensor must be 2 dimensions");
    auto t_float = t.to(torch::kFloat32).contiguous().cpu();
    const auto shapes = t_float.sizes().vec();
    const int64_t n_dim = shapes[0];
    const int64_t k_dim = shapes[1];
    HOST_ASSERT(k_dim % 128 == 0, "K dimension must be divisible by 128 for FP8 block scaling");
    HOST_ASSERT(n_dim % 128 == 0, "N dimension must be divisible by 128 for 2D FP8 block scaling");

    int num_n_blocks = n_dim / 128;
    int num_k_blocks = k_dim / 128;

    torch::TensorOptions sf_options = torch::TensorOptions().dtype(torch::kFloat32);
    torch::Tensor sf = torch::empty({num_k_blocks, num_n_blocks}, sf_options);
    torch::Tensor quantized = torch::empty({n_dim, k_dim}, sf_options);

    auto t_accessor = t_float.accessor<float, 2>();
    auto sf_accessor = sf.accessor<float, 2>();
    auto q_accessor = quantized.accessor<float, 2>();

    for (int n_block = 0; n_block < num_n_blocks; n_block++) {
        for (int k_block = 0; k_block < num_k_blocks; k_block++) {
            float max_abs = 0.0f;
            for (int ni = 0; ni < 128; ni++) {
                for (int ki = 0; ki < 128; ki++) {
                    int64_t n_idx = n_block * 128 + ni;
                    int64_t k_idx = k_block * 128 + ki;
                    float val = std::abs(t_accessor[n_idx][k_idx]);
                    max_abs = std::max(max_abs, val);
                }
            }
            float scale = max_abs > 0.0f ? float8_e4m3_amax / max_abs : 1.0f;
            float inv_scale = max_abs > 0.0f ? max_abs / float8_e4m3_amax : 1.0f;
            sf_accessor[k_block][n_block] = inv_scale;

            for (int ni = 0; ni < 128; ni++) {
                for (int ki = 0; ki < 128; ki++) {
                    int64_t n_idx = n_block * 128 + ni;
                    int64_t k_idx = k_block * 128 + ki;
                    float val = t_accessor[n_idx][k_idx] * scale;
                    val = std::max(-float8_e4m3_amax, std::min(float8_e4m3_amax, val));
                    q_accessor[n_idx][k_idx] = val;
                }
            }
        }
    }

    torch::Tensor quantized_fp8 = quantized.to(torch::kFloat8_e4m3fn).to(device);
    torch::Tensor sf_device = sf.to(device);

    return std::make_tuple(quantized_fp8, sf_device);
}

// Generate grouped layout for MGroupedContiguous
// Returns a tensor where each element indicates the group index for that row
inline torch::Tensor generate_contiguous_grouped_layout(
    int64_t total_rows,
    int num_groups,
    torch::Device device = torch::kCUDA
) {
    torch::Tensor layout = torch::empty({total_rows}, torch::TensorOptions().dtype(torch::kInt32));
    auto accessor = layout.accessor<int32_t, 1>();

    int64_t rows_per_group = total_rows / num_groups;
    for (int64_t i = 0; i < total_rows; i++) {
        accessor[i] = static_cast<int32_t>(i / rows_per_group);
    }
    return layout.to(device);
}

// Generate grouped layout for MGroupedMasked
// Returns a tensor of shape (num_groups,) containing the number of valid rows per group
inline torch::Tensor generate_masked_grouped_layout(
    int64_t max_rows_per_group,
    int num_groups,
    torch::Device device = torch::kCUDA
) {
    torch::Tensor layout = torch::empty({num_groups}, torch::TensorOptions().dtype(torch::kInt32));
    auto accessor = layout.accessor<int32_t, 1>();

    // For testing, use varying row counts per group
    for (int g = 0; g < num_groups; g++) {
        // Use a deterministic pattern: each group gets slightly different row count
        int64_t rows = max_rows_per_group - (g % 4) * 32;
        rows = std::max(rows, (int64_t)128);  // Minimum 128 rows
        accessor[g] = static_cast<int32_t>(rows);
    }
    return layout.to(device);
}

}