#pragma once

#include "block.h"
#include "linear.h"
#include <optional>
#include <cuda_runtime.h>

// swiglu version
struct MLP : Block {
    Linear up_proj;
    Linear down_proj;
    Linear gate_proj;
    void to (int device) {
        this->up_proj.to(device);
        this->down_proj.to(device);
        this->gate_proj.to(device);
        this->device = device;
    }
    void print() {
        printf("%s\n", this->name.c_str());
        up_proj.print();
        down_proj.print();
        gate_proj.print();
    }
    at::Tensor forward(at::Tensor & input, std::optional<at::Tensor>& residual, cublasLtContext* handle, std::byte* workspace, size_t workspace_size, cudaStream_t stream);
    explicit MLP()  = default;
    explicit MLP(at::Tensor up_weight, std::optional<at::Tensor> up_bias, at::Tensor down_weight,
        std::optional<at::Tensor> down_bias, at::Tensor gate_weight, std::optional<at::Tensor> gate_bias)  :
        up_proj(up_weight, std::move(up_bias)), down_proj(down_weight, std::move(down_bias)), gate_proj(gate_weight, std::move(gate_bias)) {
            this->device = this->up_proj.device;
            this->dtype = this->up_proj.dtype;
        };
    explicit MLP (Linear& up_proj, Linear& down_proj, Linear& gate_proj)  : up_proj(std::move(up_proj)), down_proj(std::move(down_proj)), gate_proj(std::move(gate_proj)) {};
};
