// based off llm.c
#ifndef CUDA_UTILS_H
#define CUDA_UTILS_H
#include <cuda_runtime.h>
#include "dtype.h"
#include "tensor.h"

inline cudaDataType_t tensorDType_to_cudaDType(
    TensorDType type
) {
    switch (type) {
        case TensorDType::FP32:
            return CUDA_R_32F;
        case TensorDType::FP16:
            return CUDA_R_16F;
        case TensorDType::BF16:
            return CUDA_R_16BF;
        case TensorDType::INT32:
            return CUDA_R_32I;
        default:
            // You may want to handle error cases more gracefully
            return CUDA_R_32F;
    }
}

#endif