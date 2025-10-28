#include "model_blocks.h"
#include "kernels/kernel.h"
#include "utils/cublas_common.h"
/*
Linear layer forward pass, input should be of shape (batch_size, seq_len, in_dim)
*/
custom::Tensor Linear::forward(custom::Tensor & input,cublasLtContext* handle, cudaStream_t stream) {
    // matmul always goes WX
    assert (input.ndim == 3);
    size_t batch_size = input.shape[0];
    size_t seq_len = input.shape[1];
    size_t out_dim = this->out_dim;
    size_t in_dim = input.shape[2];
    custom::Tensor output_tensor({batch_size, seq_len, out_dim}, input.dtype);
    float alpha = 1;
    float beta = 0;
    std::optional<custom::Tensor> null_tensor = std::nullopt;
    matmul(handle, this->weight.storage, input, null_tensor, 
        output_tensor, dtype_cast_ptr(input.dtype, &alpha), 
        dtype_cast_ptr(input.dtype, &beta), (this->bias != std::nullopt) ?this->bias.value().get_data<float>() : nullptr, stream, false, 
        false, seq_len, in_dim, out_dim, batch_size, workspace, workspaceSize);
    return output_tensor;
}

custom::Tensor LayerNorm::forward(custom::Tensor & input, int dim, cudaStream_t stream) {
    assert (input.ndim == 3);
    custom::Tensor input_copy = custom::deepcopy(input);
    std::optional<custom::Tensor> affines = std::move(this->weight.storage);
    // pass in a deepcopy to RMSNorm because we almost always use a residual as well, and we mutate in-place so we want to make a deepcopy
    RMSNorm(input_copy, dim, stream, affines); 
    return input_copy;
}

custom::Tensor MLP::forward(custom::Tensor & input, cublasLtContext* handle, cudaStream_t stream) {
    // put reference to entire swiglu kernel call, or non-fused matmuls + kernel
}

custom::Tensor Attention::forward(custom::Tensor & input, cublasLtContext* handle, cudaStream_t stream) {
    // matmuls first

    // transpose

    // attention kernel call

    // output multiply

    // layer norm apply
}
