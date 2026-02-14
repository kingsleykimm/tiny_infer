#include <tiny_infer/model/layers/linear.h>
#include <tiny_infer/kernels_api.h>
#include <cuda_runtime_api.h>

/*
Linear layer forward pass, input should be of shape (batch_size, seq_len, in_dim)
weights are stored with shape (out_dim, in_dim) -> (N, K)
*/
custom::Tensor Linear::forward(custom::Tensor & input,cublasLtContext* handle,
    std::byte* workspace,size_t workspace_size, cudaStream_t stream, bool cast_back) {
    // matmul always goes WX
    // unless otherwise specified, always assume that input is row major, and the weight is store in (N, K) column major format or (K, N) transposed row major
    assert (input.device == this->device);
    assert (input.ndim == 3);
    size_t batch_size_A = input.shape[0];
    size_t batch_size_B = (this->weight.storage.ndim == 3) ? this->weight.storage.shape[0] : 0;
    size_t seq_len = input.shape[1];
    size_t out_dim = this->out_dim;
    size_t in_dim = input.shape[2];
    // Allocate output on the same device as input
    custom::Tensor output_tensor_accum = custom::empty({batch_size_A, seq_len, out_dim}, TensorDType::FP32, input.device);
    custom::Tensor output_tensor = custom::empty({batch_size_A, seq_len, out_dim}, this->weight.storage.dtype, input.device);
    output_tensor_accum.name = this->name + "_linear_output_accum";
    output_tensor.name = this->name + "_linear_output";
    float alpha = 1.0f;
    float beta = 0.0f;
    std::optional<custom::Tensor> null_tensor = std::nullopt;

    if (this->bias.has_value()) {
        if (this->bias->storage.dtype == TensorDType::FP32) {
            // then we need to cast the C and D tensors to the same type a
            tiny_infer::kernels::matmul(handle, input, this->weight.storage, null_tensor,
                output_tensor_accum, &alpha,
              &beta, this->bias->storage.data, stream,
              true, false, false, false,
               seq_len, out_dim, in_dim, batch_size_A, batch_size_B, workspace, workspace_size);
               if (cast_back) {
                tiny_infer::kernels::cast(output_tensor_accum, output_tensor, stream);
               }
               else {
                output_tensor = std::move(output_tensor_accum);
               }
            }
        else {
            // if bias is in bf16 / fp16, then we just use the same type, where the C/D type also matches everything else
            if (this->weight.storage.dtype == TensorDType::FP8) {
                HOST_ASSERT(input.dtype == TensorDType::FP8, "model_blocks.cpp, linear::forward: FP8 Linear matmul must have input type as FP8");


            }
            else {
                tiny_infer::kernels::matmul(handle, input, this->weight.storage, null_tensor,
                    output_tensor, &alpha,
                    &beta, this->bias->storage.data, stream,
                    true, false, false, false,
                    seq_len, out_dim, in_dim, batch_size_A, batch_size_B, workspace, workspace_size);
            }
            }
        }
    else {
        tiny_infer::kernels::matmul(handle, input, this->weight.storage, null_tensor,
            output_tensor_accum, &alpha,
            &beta,
            nullptr, stream,
            true, false, false, false,
            seq_len, out_dim, in_dim, batch_size_A, batch_size_B, workspace, workspace_size);
        if (cast_back) {
            tiny_infer::kernels::cast(output_tensor_accum, output_tensor, stream);
        }
        else {
            output_tensor = std::move(output_tensor_accum);
        }
    }
    CUDA_CHECK(cudaGetLastError());
    return output_tensor;
}

custom::Tensor Linear::forward(custom::Tensor & input, std::optional<custom::Tensor>& residual,
    cublasLtContext* handle, std::byte* workspace, size_t workspace_size, cudaStream_t stream, bool cast_back) {
    assert (input.device == this->device);
    assert (input.ndim == 3);
    assert (!this->bias.has_value());
    size_t batch_size_A = input.shape[0];
    size_t batch_size_B = (this->weight.storage.ndim == 3) ? this->weight.storage.shape[0] : 0;
    size_t seq_len = input.shape[1];
    size_t out_dim = this->out_dim;
    size_t in_dim = input.shape[2];
    // Allocate output on the same device as input
    custom::Tensor output_tensor_accum = custom::empty({batch_size_A, seq_len, out_dim}, TensorDType::FP32, input.device);
    output_tensor_accum.name = this->name + "_linear_output_accum";
    custom::Tensor output_tensor = custom::empty({batch_size_A, seq_len, out_dim}, input.dtype, input.device);
    output_tensor.name = this->name + "_linear_output";
    std::optional<custom::Tensor> residual_input;
    float alpha = 1.0f;
    float beta = 0.0f;
    if (residual.has_value()) {
        beta = 1.0f;
        if (residual->dtype != TensorDType::FP32) {
            custom::Tensor residual_casted = custom::empty_like(residual.value(), TensorDType::FP32);
            tiny_infer::kernels::cast(residual.value(), residual_casted, stream);
            residual_input = std::make_optional(std::move(residual_casted));
        }
        else {
            residual_input = std::move(residual);
        }
        tiny_infer::kernels::matmul(handle, input, this->weight.storage, residual_input,
            output_tensor_accum, &alpha,
            &beta,
            nullptr, stream,
            true, false,false, false,
            seq_len, out_dim, in_dim, batch_size_A, batch_size_B, workspace, workspace_size);
        if (cast_back) {
            tiny_infer::kernels::cast(output_tensor_accum, output_tensor, stream);
        }
        else {
            output_tensor = std::move(output_tensor_accum);
        }
    }
    else {
        residual_input = std::nullopt;
        tiny_infer::kernels::matmul(handle, input, this->weight.storage, residual_input,
            output_tensor_accum, &alpha,
            &beta,
            nullptr, stream,
            true, false,false, false,
            seq_len, out_dim, in_dim, batch_size_A, batch_size_B, workspace, workspace_size);
        if (cast_back) {
            tiny_infer::kernels::cast(output_tensor_accum, output_tensor, stream);
        }
        else {
            output_tensor = std::move(output_tensor_accum);
        }
    }
    CUDA_CHECK(cudaGetLastError());
    // CUDA_CHECK(cudaStreamSynchronize(stream));
    return output_tensor;
}
