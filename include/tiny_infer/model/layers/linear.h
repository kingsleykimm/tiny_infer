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
        printf("%s\n, shape: %s, dtype: %s\n", this->name.c_str(),
            c10::str(this->weight.storage.sizes()).c_str(), c10::toString(this->dtype));
    }
    // delegating constructor
    explicit Linear(at::Tensor& weight, std::optional<at::Tensor> bias)  : weight(std::move(weight)), bias(std::move(bias)) {
        this->device = to_int_device(this->weight.storage);
        this->in_dim = this->weight.storage.size(1);
        this->out_dim = this->weight.storage.size(0);
        this->dtype = this->weight.storage.scalar_type();
    }
    explicit Linear(at::Tensor &init)  : Linear(init, std::nullopt)  {};
    explicit Linear(at::Tensor &weight, at::Tensor &bias)  : Linear(weight, std::make_optional<at::Tensor>(std::move(bias))) {};
    at::Tensor forward(at::Tensor & input, cublasLtContext* handle, std::byte* workspace, size_t workspace_size, cudaStream_t stream, bool cast_back = true );
    at::Tensor forward(at::Tensor & input, std::optional<at::Tensor>& residual, cublasLtContext* handle, std::byte* workspace, size_t workspace_size, cudaStream_t stream, bool cast_back = true);
};
