#include "model_blocks.h"
#include "kernels/kernel.h"
#include "utils/cublas_common.h"
#include "utils/dtype.h"
#include "utils/utils.h"


// for the forward functions, we should be consistent about how we are going to use pass references and std::moves

/*
Linear layer forward pass, input should be of shape (batch_size, seq_len, in_dim)
weights are stored with shape (out_dim, in_dim) -> (N, K)
*/
custom::Tensor Linear::forward(custom::Tensor & input,cublasLtContext* handle, std::byte* workspace,size_t workspace_size, cudaStream_t stream) {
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
    custom::Tensor output_tensor = custom::empty({batch_size_A, seq_len, out_dim}, input.dtype, input.device);
    output_tensor.name = this->name + "_linear_output";
    float alpha = 1.0f;
    float beta = 0.0f;
    std::optional<custom::Tensor> null_tensor = std::nullopt;
    matmul(handle, input, this->weight.storage, null_tensor, 
        output_tensor, &alpha, 
        &beta, 
        (!this->bias.has_value()) ? nullptr : dtype_cast_ptr(input.dtype, this->bias->storage.data),stream, true, false,
         seq_len, out_dim, in_dim, batch_size_A, batch_size_B, workspace, workspace_size);
    
    return output_tensor;
}

custom::Tensor Linear::forward(custom::Tensor & input, std::optional<custom::Tensor>& residual, cublasLtContext* handle, std::byte* workspace, size_t workspace_size, cudaStream_t stream) {
    assert (input.device == this->device);
    assert (input.ndim == 3);
    size_t batch_size_A = input.shape[0];
    size_t batch_size_B = (this->weight.storage.ndim == 3) ? this->weight.storage.shape[0] : 0;
    size_t seq_len = input.shape[1];
    size_t out_dim = this->out_dim;
    size_t in_dim = input.shape[2];
    // Allocate output on the same device as input
    custom::Tensor output_tensor = custom::empty({batch_size_A, seq_len, out_dim}, input.dtype, input.device);
    output_tensor.name = this->name + "_linear_output";
    float alpha = 1.0f;
    float beta = 1.0f;
    // printf("m %zu, n : %zu, k : %zu\n", seq_len, out_dim, in_dim);
    matmul(handle, input, this->weight.storage, residual, 
        output_tensor, &alpha, 
        &beta, 
        (!this->bias.has_value()) ? nullptr : dtype_cast_ptr(input.dtype, this->bias->storage.data),stream, true, false,
         seq_len, out_dim, in_dim, batch_size_A, batch_size_B, workspace, workspace_size);
    // CUDA_CHECK(cudaGetLastError());
    // CUDA_CHECK(cudaStreamSynchronize(stream));
    return output_tensor;
}

custom::Tensor RMSNorm::forward(custom::Tensor & input, std::optional<custom::Tensor>& residual, bool is_prenorm, int dim, float eps, cudaStream_t stream) {
    assert (input.ndim == 3);
    std::optional<custom::Tensor> affines = custom::shallow_copy(this->weight.storage);
    // pass in a deepcopy to RMSNorm because we almost always use a residual as well, and we mutate in-place so we want to make a deepcopy
    rmsnorm(input, dim, stream, residual, affines, is_prenorm, eps); 
    input.name = this->name + "_rmsnorm_output";
    return std::move(input);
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
    
    std::optional<custom::Tensor> residual = custom::deepcopy(input);
    std::optional<custom::Tensor> null_residual = std::nullopt;
    input = this->input_layernorm.forward(input, null_residual, false, -1, this->input_layernorm.eps, stream);
    custom::Tensor q = this->q_proj.forward(input, handle, workspace, workspace_size, stream); // (bs, seq_len, num_q_heads * head_dim)
    custom::Tensor k = this->k_proj.forward(input, handle, workspace, workspace_size, stream); // (bs, seq_len, num_k_heads * head_dim)
    custom::Tensor v = this->v_proj.forward(input, handle, workspace, workspace_size, stream); // (bs, seq_len, num_v_heads * head_dim)
    // transpose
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
    custom::Tensor output_permute = custom::empty({batch_size, num_q_heads, seq_len, head_dim}, q.dtype, q.device);
    q_permute.name = this->name + "_q_permute";
    k_permute.name = this->name + "_k_permute";
    v_permute.name = this->name + "_v_permute";
    lse.name = this->name + "_lse";
    output_permute.name = this->name + "_attention_output_permute";
    // attention kernel call

    RoPE(q_permute, rope_theta, stream);

    permute(q, q_permute, 1, 2, stream); // size (bs, num-q_heads, seq_len, head_dim)
    permute(k, k_permute, 1, 2, stream); // size (bs, num-kv_heads, seq_len, head_dim)
    permute(v, v_permute, 1, 2, stream);

    // attention kernel call

    cutlass_attention_bf16_fp32(q_permute, k_permute, v_permute, output_permute, lse, stream);
    custom::Tensor output = custom::empty({batch_size, seq_len, num_q_heads, head_dim}, q.dtype, q.device);
    output.name = this->name + "_attention_output";
    permute(output_permute, output, 1, 2, stream);
    // return output;
    // // output multiply
    output.reshape({batch_size, seq_len, num_q_heads * head_dim});
    output = this->o_proj.forward(output, handle, workspace, workspace_size, stream);
    // // layer norm apply
    output = this->post_attention_norm.forward(output, residual, true, -1, this->post_attention_norm.eps, stream);
    residual = custom::deepcopy(output);
    output = this->mlp_gate.forward(output, residual, handle, workspace, workspace_size, stream);
    return std::move(output);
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