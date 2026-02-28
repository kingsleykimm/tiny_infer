#pragma once

#include "block.h"
#include <cuda_runtime.h>

struct Embedding : Block {
    custom::Weight weight;
    void print() {
        printf("%s\n, shape: %s, dtype: %s\n", this->name.c_str(),
            c10::str(this->weight.storage.sizes()).c_str(), c10::toString(this->dtype));
    }
    at::Tensor forward(at::Tensor & input, cudaStream_t stream = nullptr);
    explicit Embedding()  = default;
    explicit Embedding(at::Tensor& weight)  : weight(std::move(weight)) {
        this->device = to_int_device(this->weight.storage);
        this->dtype = this->weight.storage.scalar_type();
    }
    void to (int device) {
        this->weight.to(device);
        this->device = device;
    }
};
