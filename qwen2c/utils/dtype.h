#ifndef QWEN2C_DTYPE_H
#define QWEN2C_DTYPE_H

// utilities for cuda / cpu dtypes


#include "cuda_common.h"
#include <cstddef>
#include <string>
#include <c10/core/ScalarType.h>
enum class TensorDType : int {
    FP32,
    FP16,
    BF16,
    Q4_0,
    INT64,
    INT32,
    INT16,
    INT8,
    BOOL,
};
size_t get_type_size(TensorDType type);
std::string type_to_string(TensorDType type);
TensorDType from_torch_type(c10::ScalarType type);
c10::ScalarType to_torch_type(TensorDType type);
// Table of finfo attributes for FP32 and BF16
// These are the same as torch.finfo(torch.float32) and torch.finfo(torch.bfloat16)
struct DTypeFInfo {
    float eps;
    float min;
    float max;
};

constexpr DTypeFInfo finfo_table[] = {

    // this can be expanded later, mainly for testing
    // FP32
    {1.1920928955078125e-07f, -3.4028234663852886e+38f, 3.4028234663852886e+38f},
    // FP16 (not used here, but could be added)
    // {6.103515625e-05f, -65504.0f, 65504.0f},
    // BF16
    {0.0078125f, -3.38953139e+38f, 3.38953139e+38f}
};



// Helper to get finfo for a dtype
inline const DTypeFInfo& get_finfo_from_TDType(TensorDType dtype) {
    switch (dtype) {
        case TensorDType::FP32:
            return finfo_table[0];
        case TensorDType::BF16:
            return finfo_table[1];
        default:
            // For unsupported types, fallback to FP32
            return finfo_table[0];
    }
}
template<typename T>
inline const DTypeFInfo& get_finfo_from_typename() {
    if (std::is_same<T, float>::value) {
        return finfo_table[0];
    }
    else if (std::is_same<T, __nv_bfloat16>::value) {
        return finfo_table[1];
    }
    else {
        printf("DType is not supported yet");
        assert (false);
        return finfo_table[0];
    }
}
template<typename T>
inline bool tensordtype_match(TensorDType dtype) {
    if (dtype == TensorDType::FP32) {
        return std::is_same<T, float>::value;
    }
    else if (dtype == TensorDType::BF16) {
        return std::is_same<T, __nv_bfloat16>::value;
    }
    else if (dtype == TensorDType::FP16) {
        return std::is_same<T, __half>::value;
    }
    else if (dtype == TensorDType::BOOL) {
        return std::is_same<T, bool>::value;
    }
    else if (dtype == TensorDType::INT32) {
        return std::is_same<T, int32_t>::value;
    }
    else if (dtype == TensorDType::INT64) {
        return std::is_same<T, int64_t>::value;
    }
    else if (dtype == TensorDType::INT16) {
        return std::is_same<T, int16_t>::value;
    }
    else if (dtype == TensorDType::INT8) {
        return std::is_same<T, int8_t>::value;
    }
    else {
        return false;
    }
}

void * dtype_cast_ptr(TensorDType dtype, void * data);

#endif  // QWEN2C_DTYPE_H
