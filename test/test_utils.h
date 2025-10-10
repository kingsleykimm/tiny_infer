#ifndef TEST_TEST_UTILS_H
#define TEST_TEST_UTILS_H

#include <iostream>
#include <cstdint>
#include <sstream>
#include <string>
#include <vector>
#include "torch/torch.h"

namespace test_utils {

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
    std::cout <<tensor.flatten().slice(0, 0, n) << std::endl;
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

} // namespace test_utils

#endif // TEST_TEST_UTILS_H

