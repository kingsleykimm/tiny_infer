#pragma once

#include "block.h"
#include <cuda_runtime.h>

struct Embedding : Block {
    custom::Weight weight;
    void print() {
        printf("%s\n, shape: %s, dtype: %s\n", this->name.c_str(), this->weight.storage.shape_to_string().c_str(), type_to_string(this->dtype).c_str());
    }
    custom::Tensor forward(custom::Tensor & input, cudaStream_t stream = nullptr);
    explicit Embedding()  = default;
    explicit Embedding(custom::Tensor& weight)  : weight(std::move(weight)) {
        this->device = this->weight.storage.device;
        this->dtype = this->weight.storage.dtype;
    }
    void to (int device) {
        this->weight.to(device);
        this->device = device;
    }
};
