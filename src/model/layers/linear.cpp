#include <tiny_infer/model/layers/linear.h>
#include <tiny_infer/kernels_api.h>
#include <cuda_runtime_api.h>

/*
Linear layer forward pass, input should be of shape (batch_size, seq_len, in_dim)
weights are stored with shape (out_dim, in_dim) -> (N, K)
*/
at::Tensor Linear::forward(at::Tensor & input,cublasLtContext* handle,
    std::byte* workspace,size_t workspace_size, cudaStream_t stream, bool cast_back) {
    // matmul always goes WX
    // unless otherwise specified, always assume that input is row major, and the weight is store in (N, K) column major format or (K, N) transposed row major
    assert (to_int_device(input) == this->device);
    assert (input.dim() == 3);
    size_t batch_size_A = input.size(0);
    size_t batch_size_B = (this->weight.storage.dim() == 3) ? this->weight.storage.size(0) : 0;
    size_t seq_len = input.size(1);
    size_t out_dim = this->out_dim;
    size_t in_dim = input.size(2);
    // Allocate output on the same device as input
    at::Tensor output_tensor_accum =
        custom::empty({batch_size_A, seq_len, out_dim}, from_torch_type(torch::kFloat32), to_int_device(input));
    at::Tensor output_tensor = custom::empty({batch_size_A, seq_len, out_dim}, dtype_of(this->weight.storage), to_int_device(input));
    float alpha = 1.0f;
    float beta = 0.0f;
    std::optional<at::Tensor> null_tensor = std::nullopt;

    if (this->bias.has_value()) {
        if (this->bias->storage.scalar_type() == torch::kFloat32) {
            // then we need to cast the C and D tensors to the same type a
            tiny_infer::kernels::matmul(handle, input, this->weight.storage, null_tensor,
                output_tensor_accum, &alpha,
              &beta, this->bias->storage.data_ptr(), stream,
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
            if (this->weight.storage.scalar_type() == torch::kFloat8_e4m3fn) {
                HOST_ASSERT(input.scalar_type() == torch::kFloat8_e4m3fn,
                            "model_blocks.cpp, linear::forward: FP8 Linear matmul must have input type as FP8");


            }
            else {
                tiny_infer::kernels::matmul(handle, input, this->weight.storage, null_tensor,
                    output_tensor, &alpha,
                    &beta, this->bias->storage.data_ptr(), stream,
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

at::Tensor Linear::forward(at::Tensor & input, std::optional<at::Tensor>& residual,
    cublasLtContext* handle, std::byte* workspace, size_t workspace_size, cudaStream_t stream, bool cast_back) {
    assert (to_int_device(input) == this->device);
    assert (input.dim() == 3);
    assert (!this->bias.has_value());
    size_t batch_size_A = input.size(0);
    size_t batch_size_B = (this->weight.storage.dim() == 3) ? this->weight.storage.size(0) : 0;
    size_t seq_len = input.size(1);
    size_t out_dim = this->out_dim;
    size_t in_dim = input.size(2);
    // Allocate output on the same device as input
    at::Tensor output_tensor_accum =
        custom::empty({batch_size_A, seq_len, out_dim}, from_torch_type(torch::kFloat32), to_int_device(input));
    at::Tensor output_tensor = custom::empty({batch_size_A, seq_len, out_dim}, dtype_of(input), to_int_device(input));
    std::optional<at::Tensor> residual_input;
    float alpha = 1.0f;
    float beta = 0.0f;
    if (residual.has_value()) {
        beta = 1.0f;
        if (residual->scalar_type() != torch::kFloat32) {
            at::Tensor residual_casted = custom::empty_like(residual.value(), from_torch_type(torch::kFloat32));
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
