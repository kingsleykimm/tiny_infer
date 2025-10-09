#ifndef TEST_TEST_UTILS_H
#define TEST_TEST_UTILS_H

#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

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

} // namespace test_utils

#endif // TEST_TEST_UTILS_H

