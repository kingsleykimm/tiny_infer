#include <tiny_infer/utils/dtype.h>
#include <tiny_infer/utils/error.hpp>

size_t get_type_size(TensorDType type) {

    switch (type) {
        case TensorDType::INT64:
            return 8;
        case TensorDType::FP32:
        case TensorDType::INT32:
            return 4;
        case TensorDType::FP16:
        case TensorDType::BF16:
        case TensorDType::INT16:
            return 2;
        case TensorDType::INT8:
        case TensorDType::FP8:
            return 1;
        case TensorDType::BOOL:
            return 1;
    }
    return 0;
}

std::string type_to_string(TensorDType type) {
    switch (type) {
        case TensorDType::INT64:
            return "INT64";
        case TensorDType::FP32:
            return "FP32";
        case TensorDType::INT32:
            return "INT32";
        case TensorDType::FP16:
            return "FP16";
        case TensorDType::BF16:
            return "BF16";
        case TensorDType::INT16:
            return "INT16";
        case TensorDType::INT8:
            return "INT8";
        case TensorDType::BOOL:
            return "BOOL";
        case TensorDType::FP8:
            return "FP8";
    }
    return "";
}



void * dtype_cast_ptr(TensorDType dtype, void * data) {
    switch (dtype) {
        case TensorDType::FP32:
            return reinterpret_cast<float *>(data);
        case TensorDType::BF16:
            return reinterpret_cast<__nv_bfloat16 *>(data);
        case TensorDType::FP16:
            return reinterpret_cast<__half *>(data);
        case TensorDType::INT64:
            return reinterpret_cast<int64_t *>(data);
        case TensorDType::INT32:
            return reinterpret_cast<int32_t *>(data);
        case TensorDType::INT16:
            return reinterpret_cast<int16_t *>(data);
        case TensorDType::INT8:
            return reinterpret_cast<int8_t *>(data);
        case TensorDType::BOOL:
            return reinterpret_cast<bool *>(data);
        case TensorDType::FP8:
            return reinterpret_cast<__nv_fp8_e4m3 *>(data);
        default:
            return reinterpret_cast<float *>(data);
    }
}

TensorDType from_torch_type(c10::ScalarType type) {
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

c10::ScalarType to_torch_type(TensorDType type) {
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
            HOST_ERROR("dtype.cpp: to_torch_type: Invalid TensorDType");
    }
}