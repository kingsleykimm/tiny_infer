#include "dtype.h"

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
        default:
            return reinterpret_cast<float *>(data);
    }
}
