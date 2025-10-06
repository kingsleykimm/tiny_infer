#ifndef QWEN2C_DTYPE_H
#define QWEN2C_DTYPE_H

// utilities for cuda / cpu dtypes


#include "cuda_common.h"
#include <cstddef>
#include <string>
enum class TensorDType : int {
    FP32,
    FP16,
    BF16,
    INT64,
    INT32,
    INT16,
    INT8,
};
size_t get_type_size(TensorDType type);
std::string type_to_string(TensorDType type);

#endif  // QWEN2C_DTYPE_H
