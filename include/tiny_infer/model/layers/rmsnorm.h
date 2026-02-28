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
        printf("%s\n, shape: %s, dtype: %s\n", this->name.c_str(),
            c10::str(this->weight.storage.sizes()).c_str(), c10::toString(this->dtype));
    }
    at::Tensor forward(at::Tensor & input, std::optional<at::Tensor>&  residual, bool is_prenorm, int dim, float eps, cudaStream_t stream);
    explicit RMSNorm()  = default;
    explicit RMSNorm(at::Tensor& init, float eps = 1e-6)  : weight(std::move(init)), eps(eps) {
        this->device = to_int_device(this->weight.storage);
        this->dim = this->weight.storage.size(this->weight.storage.dim() - 1);
        this->dtype = this->weight.storage.scalar_type();
    };
};
