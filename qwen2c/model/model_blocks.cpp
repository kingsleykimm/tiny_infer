#include "model_blocks.h"
#include "kernels/kernel.h"
#include "utils/cublas_common.h"
#include "utils/dtype.h"
#include "utils/utils.h"
#include <driver_types.h>
// for the forward functions, we should be consistent about how we are going to use pass references and std::moves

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
            matmul(handle, input, this->weight.storage, null_tensor, 
                output_tensor_accum, &alpha, 
              &beta, this->bias->storage.data, stream, 
              true, false, false, false,
               seq_len, out_dim, in_dim, batch_size_A, batch_size_B, workspace, workspace_size);
               if (cast_back) {
                cast(output_tensor_accum, output_tensor, stream);
               }
               else {
                output_tensor = std::move(output_tensor_accum);
               }
            }
        else {
            // if bias is in bf16 / fp16, then we just use the same type, where the C/D type also matches everything else
            matmul(handle, input, this->weight.storage, null_tensor, 
                output_tensor, &alpha, 
                &beta, this->bias->storage.data, stream, 
                true, false, false, false,
                seq_len, out_dim, in_dim, batch_size_A, batch_size_B, workspace, workspace_size);
            }
        }
    else {
        matmul(handle, input, this->weight.storage, null_tensor, 
            output_tensor_accum, &alpha, 
            &beta, 
            nullptr, stream, 
            true, false, false, false,
            seq_len, out_dim, in_dim, batch_size_A, batch_size_B, workspace, workspace_size);
        if (cast_back) {
            cast(output_tensor_accum, output_tensor, stream);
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
            cast(residual.value(), residual_casted, stream);
            residual_input = std::make_optional(std::move(residual_casted));
        }
        else {
            residual_input = std::move(residual);
        }
        matmul(handle, input, this->weight.storage, residual_input, 
            output_tensor_accum, &alpha, 
            &beta, 
            nullptr, stream, 
            true, false,false, false, 
            seq_len, out_dim, in_dim, batch_size_A, batch_size_B, workspace, workspace_size);
        cast(output_tensor_accum, output_tensor, stream);
    }
    else {
        residual_input = std::nullopt;
        matmul(handle, input, this->weight.storage, residual_input, 
            output_tensor_accum, &alpha, 
            &beta, 
            nullptr, stream, 
            true, false,false, false, 
            seq_len, out_dim, in_dim, batch_size_A, batch_size_B, workspace, workspace_size);
        cast(output_tensor_accum, output_tensor, stream);
    }
    CUDA_CHECK(cudaGetLastError());
    // CUDA_CHECK(cudaStreamSynchronize(stream));
    return output_tensor;
}

// always returns in FP32
custom::Tensor RMSNorm::forward(custom::Tensor & input, std::optional<custom::Tensor>& residual, bool is_prenorm, int dim, float eps, cudaStream_t stream) {
    assert (input.ndim == 3);
    std::optional<custom::Tensor> affines = custom::shallow_copy(this->weight.storage);
    custom::Tensor casted_input;
    if (input.dtype != TensorDType::FP32) {
        casted_input = custom::empty_like(input, TensorDType::FP32);
        cast(input, casted_input, stream);
    }
    else {
        casted_input = std::move(input);
    }
    // residual should always be casted to FP32 as well
    if (residual.has_value()) {
        if (residual->dtype != TensorDType::FP32) {
        custom::Tensor residual_casted = custom::empty_like(residual.value(), TensorDType::FP32);
        cast(residual.value(), residual_casted, stream);
        residual = std::make_optional(std::move(residual_casted));
        }
    }
    // pass in a deepcopy to RMSNorm because we almost always use a residual as well, and we mutate in-place so we want to make a deepcopy
    // printf("rms norm eps %f\n", eps);
    rmsnorm(casted_input, dim, stream, residual, affines, is_prenorm, eps); 
    // CUDA_CHECK(cudaDeviceSynchronize());
    // if (!casted_input.is_finite()) {
    //     printf("casted input is not finite\n");
    // }

    // casted_input.name = this->name + "_rmsnorm_output";
    casted_input.name = this->name + "_rmsnorm_output";
    // note here - what if we make RMSNorm always return a fp32 tensor and then handle casting separately? could work
    return casted_input;
}

custom::Tensor MLP::forward(custom::Tensor & input, std::optional<custom::Tensor>& residual, cublasLtContext* handle, std::byte* workspace, size_t workspace_size, cudaStream_t stream) {
    assert (input.device == this->device);
    // put reference to entire swiglu kernel call, or non-fused matmuls + kernel
    custom::Tensor output = custom::empty({
        input.shape[0], input.shape[1], this->up_proj.out_dim
    }, input.dtype, input.device);
    std::optional<custom::Tensor> null_residual = std::nullopt;
    swiglu(input, this->gate_proj.weight.storage, this->up_proj.weight.storage, output, null_residual, stream);
    output = this->down_proj.forward(output, residual, handle, workspace, workspace_size, stream);
    output.name = this->name + "_mlp_output";
    // CUDA_CHECK(cudaGetLastError());
    // CUDA_CHECK(cudaStreamSynchronize(stream));
    return std::move(output);
}

custom::Tensor Attention::forward(custom::Tensor & input, size_t head_dim, float rope_theta, cublasLtContext* handle, std::byte* workspace, size_t workspace_size, cudaStream_t stream) {
    // matmuls first
    assert (input.device == this->device);
    cudaStream_t deepcopy_stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&deepcopy_stream));
    std::optional<custom::Tensor> residual = custom::deepcopy(input, deepcopy_stream);
    std::optional<custom::Tensor> null_residual = std::nullopt;
    input = this->input_layernorm.forward(input, null_residual, false, input.ndim - 1, this->input_layernorm.eps, stream);
    custom::Tensor input_bf16 = custom::empty_like(input, TensorDType::BF16);
    cast(input, input_bf16, stream);
    if (!input_bf16.is_finite()) {
        printf("input layernorm is not finite\n");
    }
    custom::Tensor q = this->q_proj.forward(input_bf16, handle, workspace, workspace_size, stream, false); // (bs, seq_len, num_q_heads * head_dim)
    custom::Tensor k = this->k_proj.forward(input_bf16, handle, workspace, workspace_size, stream, false); // (bs, seq_len, num_k_heads * head_dim)
    custom::Tensor v = this->v_proj.forward(input_bf16, handle, workspace, workspace_size, stream); // (bs, seq_len, num_v_heads * head_dim)
    size_t batch_size = q.shape[0];
    size_t seq_len = q.shape[1];
    size_t num_q_heads = q.shape[2] / head_dim;
    size_t num_kv_heads = v.shape[2] / head_dim;
    // reshape first, since the kernels expect a 4D tensor
    q.reshape({batch_size, seq_len, num_q_heads, head_dim});
    k.reshape({batch_size, seq_len, num_kv_heads, head_dim});
    v.reshape({batch_size, seq_len, num_kv_heads, head_dim});

    custom::Tensor q_permute = custom::empty({batch_size, num_q_heads, seq_len, head_dim}, q.dtype, q.device);
    custom::Tensor k_permute = custom::empty({batch_size, num_kv_heads, seq_len, head_dim}, k.dtype, k.device);
    custom::Tensor v_permute = custom::empty({batch_size, num_kv_heads, seq_len, head_dim}, v.dtype, v.device);
    custom::Tensor lse = custom::empty({q.shape[0], num_q_heads, q.shape[1]}, TensorDType::FP32, q.device);
    custom::Tensor output_permute = custom::empty({batch_size, num_q_heads, seq_len, head_dim}, v.dtype, q.device);
    q_permute.name = this->name + "_q_permute";
    k_permute.name = this->name + "_k_permute";
    v_permute.name = this->name + "_v_permute";
    lse.name = this->name + "_lse";
    output_permute.name = this->name + "_attention_output_permute";
    // attention kernel call

    
    permute(q, q_permute, 1, 2, stream); // size (bs, num-q_heads, seq_len, head_dim)
    permute(k, k_permute, 1, 2, stream); // size (bs, num-kv_heads, seq_len, head_dim)
    permute(v, v_permute, 1, 2, stream);   
    RoPE(q_permute, rope_theta, this->interleaved, stream);
    RoPE(k_permute, rope_theta, this->interleaved, stream);
    // attention kernel call
    custom::Tensor q_permute_bf16 = custom::empty_like(q_permute, TensorDType::BF16);
    custom::Tensor k_permute_bf16 = custom::empty_like(k_permute, TensorDType::BF16);
    cast(q_permute, q_permute_bf16, stream);
    cast(k_permute, k_permute_bf16, stream);

    cutlass_attention_bf16_fp32(q_permute_bf16, k_permute_bf16, v_permute, output_permute, lse, stream);
    if (!output_permute.is_finite()) {
        printf("attention output is not finite\n");
    }
    custom::Tensor output = custom::empty({batch_size, seq_len, num_q_heads, head_dim}, output_permute.dtype, q.device);
    output.name = this->name + "_attention_output";
    permute(output_permute, output, 1, 2, stream);
    // return output;
    // // output multiply
    output.reshape({batch_size, seq_len, num_q_heads * head_dim});
    if (!output.is_finite()) {
        printf("output is not finite\n");
    }
    output = this->o_proj.forward(output, handle, workspace, workspace_size, stream, false);
    // // layer norm apply
    // custom::Tensor output = attention_forward(input, this->input_layernorm.weight.storage, 
    //     this->q_proj.weight.storage, this->q_proj.bias->storage, 
    //     this->k_proj.weight.storage, this->k_proj.bias->storage, this->v_proj.weight.storage, this->v_proj.bias->storage, this->o_proj.weight.storage);
    // (output + residual) normalized 
    // we need to save the output + residual value here
    CUDA_CHECK(cudaStreamSynchronize(deepcopy_stream));
    custom::Tensor residual_casted = residual->to(output.dtype);
    output = output + residual_casted;
    
    std::optional<custom::Tensor> post_mlp_residual = std::make_optional(custom::deepcopy(output, deepcopy_stream));
    // std::optional<custom::Tensor> post_mlp_residual = std::nullopt;
    // custom::Tensor post_mlp_residual = output + residual_casted;
    
    if (!output.is_finite()) {
        printf("output proj is not finite\n");
    }
    // norm(output + residual)
    output = this->post_attention_norm.forward(output, null_residual, false, input.ndim - 1, this->post_attention_norm.eps, stream);
    if (!output.is_finite()) {
        printf("post attention norm is not finite \n");
    }
    custom::Tensor output_bf16 = output.to(TensorDType::BF16);
    // // if (!output_bf16.is_finite()) {
    // //     printf("output bf16 is not finite\n");
    // // }
    CUDA_CHECK(cudaStreamSynchronize(deepcopy_stream));
    output = this->mlp_gate.forward(output_bf16, post_mlp_residual, handle, workspace, workspace_size, stream);
    // // if (!output.is_finite()) {
    // //     printf("mlp gate is not finite\n");
    // // }
    // custom::Tensor post_mlp_residual_casted = post_mlp_residual->to(output.dtype);
    // output = output + post_mlp_residual_casted;
    // output = swiglu_forward(output_bf16, post_mlp_residual, this->mlp_gate.gate_proj.weight.storage, 
    //     this->mlp_gate.up_proj.weight.storage, this->mlp_gate.down_proj.weight.storage);
    CUDA_CHECK(cudaStreamDestroy(deepcopy_stream));
    return std::move(output); // always in bf16, from swiglu
}

custom::Tensor Embedding::forward(custom::Tensor &input, cudaStream_t stream) {
    assert (input.device == this->device);
    // if we assume shape is (batch_size, seq_len)
    size_t hidden_dim = this->weight.storage.shape[1];
    custom::Tensor output = custom::empty({input.shape[0], input.shape[1], this->weight.storage.shape[1]}, this->weight.storage.dtype, this->weight.storage.device);
    output.name = this->name + "_embedding_output";
    embed_tokens(input, output, this->weight.storage, stream);
    return std::move(output);
}