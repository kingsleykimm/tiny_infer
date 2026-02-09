#pragma once

#include "block.h"
#include <optional>
#include <cstddef>
#include <cuda_runtime.h>

typedef struct cublasLtContext* cublasLtHandle_t;

struct Linear : Block {
    std::optional<custom::Weight> bias;
    size_t in_dim;
    size_t out_dim;
    custom::Weight weight; // shoud always have shape (out_dim, in_dim)
    void to (int device) {
        this->weight.to(device);
        if (this->bias.has_value()) {
            this->bias->to(device);
        }
        this->device = device;
    }
    explicit Linear()  = default;
    void print() {
        printf("%s\n, shape: %s, dtype: %s\n", this->name.c_str(), this->weight.storage.shape_to_string().c_str(), type_to_string(this->dtype).c_str());
    }
    // delegating constructor
    explicit Linear(custom::Tensor& weight, std::optional<custom::Tensor> bias)  : weight(std::move(weight)), bias(std::move(bias)) {
        this->device = this->weight.storage.device;
        this->in_dim = this->weight.storage.shape[1];
        this->out_dim = this->weight.storage.shape[0];
        this->dtype = this->weight.storage.dtype;
    }
    explicit Linear(custom::Tensor &init)  : Linear(init, std::nullopt)  {};
    explicit Linear(custom::Tensor &weight, custom::Tensor &bias)  : Linear(weight, std::make_optional<custom::Tensor>(std::move(bias))) {};
    custom::Tensor forward(custom::Tensor & input, cublasLtContext* handle, std::byte* workspace, size_t workspace_size, cudaStream_t stream, bool cast_back = true );
    custom::Tensor forward(custom::Tensor & input, std::optional<custom::Tensor>& residual, cublasLtContext* handle, std::byte* workspace, size_t workspace_size, cudaStream_t stream, bool cast_back = true);
};
