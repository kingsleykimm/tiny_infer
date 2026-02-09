#pragma once

#include "block.h"
#include <optional>
#include <cuda_runtime.h>

struct RMSNorm : Block {
    size_t dim;
    custom::Weight weight;
    float eps;
    void to (int device) {
        this->weight.to(device);
        this->device = device;
    }
    void print() {
        printf("%s\n, shape: %s, dtype: %s\n", this->name.c_str(), this->weight.storage.shape_to_string().c_str(), type_to_string(this->dtype).c_str());
    }
    custom::Tensor forward(custom::Tensor & input, std::optional<custom::Tensor>&  residual, bool is_prenorm, int dim, float eps, cudaStream_t stream);
    explicit RMSNorm()  = default;
    explicit RMSNorm(custom::Tensor& init, float eps = 1e-6)  : weight(std::move(init)), eps(eps) {
        this->device = this->weight.storage.device;
        this->dim = this->weight.storage.shape[this->weight.storage.ndim - 1];
        this->dtype = this->weight.storage.dtype;
    };
};
