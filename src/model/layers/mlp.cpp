#include <tiny_infer/model/layers/mlp.h>
#include <tiny_infer/kernels_api.h>
#include <cuda_runtime_api.h>

custom::Tensor MLP::forward(custom::Tensor & input, std::optional<custom::Tensor>& residual, cublasLtContext* handle, std::byte* workspace, size_t workspace_size, cudaStream_t stream) {
    assert (input.device == this->device);
    // put reference to entire swiglu kernel call, or non-fused matmuls + kernel
    custom::Tensor output = custom::empty({
        input.shape[0], input.shape[1], this->up_proj.out_dim
    }, input.dtype, input.device);
    std::optional<custom::Tensor> null_residual = std::nullopt;
    tiny_infer::kernels::swiglu(input, this->gate_proj.weight.storage, this->up_proj.weight.storage, output, null_residual, stream);
    output = this->down_proj.forward(output, residual, handle, workspace, workspace_size, stream);
    output.name = this->name + "_mlp_output";
    // CUDA_CHECK(cudaGetLastError());
    // CUDA_CHECK(cudaStreamSynchronize(stream));
    // output is in model dtype here
    return std::move(output);
}

