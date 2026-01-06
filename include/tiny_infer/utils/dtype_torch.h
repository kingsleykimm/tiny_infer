#pragma once
// Torch-specific dtype conversion functions
// Separated from dtype.h to avoid pulling in c10 headers for files that don't need torch interop

#include "dtype.h"
#include "error.hpp"
#include <c10/core/ScalarType.h>

inline TensorDType from_torch_type(c10::ScalarType type) {
    switch(type) {
        case c10::ScalarType::Float:
            return TensorDType::FP32;
        case c10::ScalarType::Half:
            return TensorDType::FP16;
        case c10::ScalarType::BFloat16:
            return TensorDType::BF16;
        case c10::ScalarType::Long:
            return TensorDType::INT64;
        case c10::ScalarType::Int:
            return TensorDType::INT32;
        case c10::ScalarType::Short:
            return TensorDType::INT16;
        case c10::ScalarType::Char:
            return TensorDType::INT8;
        case c10::ScalarType::Bool:
            return TensorDType::BOOL;
        case c10::ScalarType::Float8_e4m3fn:
            return TensorDType::FP8;
        default:
            return TensorDType::FP32;
    }
}

inline c10::ScalarType to_torch_type(TensorDType type) {
    switch(type) {
        case TensorDType::FP32:
            return c10::ScalarType::Float;
        case TensorDType::FP16:
            return c10::ScalarType::Half;
        case TensorDType::BF16:
            return c10::ScalarType::BFloat16;
        case TensorDType::INT64:
            return c10::ScalarType::Long;
        case TensorDType::INT32:
            return c10::ScalarType::Int;
        case TensorDType::INT16:
            return c10::ScalarType::Short;
        case TensorDType::INT8:
            return c10::ScalarType::Char;
        case TensorDType::BOOL:
            return c10::ScalarType::Bool;
        case TensorDType::FP8:
            return c10::ScalarType::Float8_e4m3fn;
        default:
            HOST_ERROR("dtype_torch.h: to_torch_type: Invalid TensorDType");
    }
}
