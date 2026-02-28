#include <tiny_infer/model/layers/mlp.h>
#include <tiny_infer/kernels_api.h>
#include <cuda_runtime_api.h>

at::Tensor MLP::forward(at::Tensor & input, std::optional<at::Tensor>& residual, cublasLtContext* handle, std::byte* workspace, size_t workspace_size, cudaStream_t stream) {
    assert (to_int_device(input) == this->device);
    // put reference to entire swiglu kernel call, or non-fused matmuls + kernel
    at::Tensor output = custom::empty({
        input.size(0), input.size(1), this->up_proj.out_dim
    }, dtype_of(input), to_int_device(input));
    std::optional<at::Tensor> null_residual = std::nullopt;
    tiny_infer::kernels::swiglu(input, this->gate_proj.weight.storage, this->up_proj.weight.storage, output, null_residual, stream);
    output = this->down_proj.forward(output, residual, handle, workspace, workspace_size, stream);
    // CUDA_CHECK(cudaGetLastError());
    // CUDA_CHECK(cudaStreamSynchronize(stream));
    // output is in model dtype here
    return std::move(output);
}
