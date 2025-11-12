#include "model_blocks.h"
#include "kernels/kernel.h"
#include "utils/cublas_common.h"
#include "utils/dtype.h"


// for the forward functions, we should be consistent about how we are going to use pass references and std::moves

/*
Linear layer forward pass, input should be of shape (batch_size, seq_len, in_dim)
weights are stored with shape (out_dim, in_dim) -> (N, K)
*/
custom::Tensor Linear::forward(custom::Tensor & input,cublasLtContext* handle, std::byte* workspace,size_t workspace_size, cudaStream_t stream) {
    // matmul always goes WX
    assert (input.device == this->device);
    assert (input.ndim == 3);
    size_t batch_size = input.shape[0];
    size_t seq_len = input.shape[1];
    size_t out_dim = this->out_dim;
    size_t in_dim = input.shape[2];
    custom::Tensor output_tensor({batch_size, seq_len, out_dim}, input.dtype);
    float alpha = 1;
    float beta = 0;
    std::optional<custom::Tensor> null_tensor = std::nullopt;
    matmul(handle, input, this->weight.storage, null_tensor, 
        output_tensor, dtype_cast_ptr(input.dtype, &alpha), 
        dtype_cast_ptr(input.dtype, &beta), 
        (this->bias != std::nullopt) ? dtype_cast_ptr(input.dtype, this->bias->storage.data) : nullptr, stream, false, 
        false, seq_len, out_dim, in_dim, batch_size, workspace, workspace_size);
    return output_tensor;
}

custom::Tensor LayerNorm::forward(custom::Tensor & input, std::optional<custom::Tensor>& residual,int dim, cudaStream_t stream) {
    assert (input.ndim == 3);
    std::optional<custom::Tensor> affines = std::move(this->weight.storage);
    // pass in a deepcopy to RMSNorm because we almost always use a residual as well, and we mutate in-place so we want to make a deepcopy
    RMSNorm(input, dim, stream, residual, affines); 
    return std::move(input);
}

custom::Tensor MLP::forward(custom::Tensor & input, cudaStream_t stream) {
    assert (input.device == this->device);
    // put reference to entire swiglu kernel call, or non-fused matmuls + kernel
    custom::Tensor output = custom::Tensor({
        input.shape[0], input.shape[1], this->down_proj.out_dim
    }, input.dtype);
    swiglu(input, this->gate_proj.weight.storage, this->up_proj.weight.storage, output, stream);
    return std::move(output);
}

custom::Tensor Attention::forward(custom::Tensor & input, size_t head_dim, cublasLtContext* handle, std::byte* workspace, size_t workspace_size, cudaStream_t stream) {
    // matmuls first
    assert (input.device == this->device);
    
    std::optional<custom::Tensor> residual = custom::deepcopy(input);
    std::optional<custom::Tensor> null_residual = std::nullopt;
    input = this->input_layernorm.forward(input, null_residual, -1, stream);
    custom::Tensor q = this->q_proj.forward(input, handle, workspace, workspace_size, stream); // (bs, seq_len, num_q_heads * head_dim)
    custom::Tensor k = this->k_proj.forward(input, handle, workspace, workspace_size, stream); // (bs, seq_len, num_k_heads * head_dim)
    custom::Tensor v = this->v_proj.forward(input, handle, workspace, workspace_size, stream); // (bs, seq_len, num_v_heads * head_dim)
    // transpose
    size_t batch_size = q.shape[0];
    size_t seq_len = q.shape[1];
    size_t num_q_heads = q.shape[2] / head_dim;
    size_t num_kv_heads = v.shape[2] / head_dim;
    // reshape first, since the kernels expect a 4D tensor
    q.shape = {batch_size, seq_len, num_q_heads, head_dim};
    k.shape = {batch_size, seq_len, num_kv_heads, head_dim};
    v.shape = {batch_size, seq_len, num_kv_heads, head_dim};

    custom::Tensor q_permute = custom::Tensor({batch_size, num_q_heads, seq_len, head_dim}, dtype_cast_ptr(q.dtype, q.get_data<float>()), false, q.device, q.dtype);
    custom::Tensor k_permute = custom::Tensor({batch_size, num_kv_heads, seq_len, head_dim}, dtype_cast_ptr(k.dtype, k.get_data<float>()), false, k.device, k.dtype);
    custom::Tensor v_permute = custom::Tensor({batch_size, num_kv_heads, seq_len, head_dim}, dtype_cast_ptr(v.dtype, v.get_data<float>()), false, v.device, v.dtype);
    custom::Tensor lse = custom::Tensor{{q.shape[0], num_q_heads, q.shape[1]}, TensorDType::FP32, q.device};
    custom::Tensor output_permute = custom::Tensor({batch_size, num_q_heads, seq_len, head_dim}, dtype_cast_ptr(q.dtype, q.get_data<float>()), false, q.device, q.dtype);
    // attention kernel call

    permute(q, q_permute, 1, 2, stream); // size (bs, num-q_heads, seq_len, head_dim)
    permute(k, k_permute, 1, 2, stream); // size (bs, num-kv_heads, seq_len, head_dim)
    permute(v, v_permute, 1, 2, stream);

    // attention kernel call

    cutlass_attention_bf16_fp32(q_permute, k_permute, v_permute, output_permute, lse, stream);
    custom::Tensor output = custom::Tensor{{batch_size, seq_len, num_q_heads, head_dim}, q.dtype, q.device};
    
    permute(output_permute, output, 1, 2, stream);
    // output multiply
    output.shape = {batch_size, seq_len, num_q_heads * head_dim};
    input = this->o_proj.forward(output, handle, workspace, workspace_size, stream);
    // layer norm apply
    input =this->post_attention_norm.forward(input, residual, -1, stream);
    return std::move(input);
}
