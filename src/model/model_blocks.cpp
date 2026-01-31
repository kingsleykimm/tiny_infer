#include "tiny_infer/jit/api.hpp"
#include <tiny_infer/model/model_blocks.h>
#include <tiny_infer/kernels_api.h>
#include <tiny_infer/kernels.h>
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
            kernel_api::matmul(handle, input, this->weight.storage, null_tensor, 
                output_tensor_accum, &alpha, 
              &beta, this->bias->storage.data, stream, 
              true, false, false, false,
               seq_len, out_dim, in_dim, batch_size_A, batch_size_B, workspace, workspace_size);
               if (cast_back) {
                kernel_api::cast(output_tensor_accum, output_tensor, stream);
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
                kernel_api::matmul(handle, input, this->weight.storage, null_tensor, 
                    output_tensor, &alpha, 
                    &beta, this->bias->storage.data, stream, 
                    true, false, false, false,
                    seq_len, out_dim, in_dim, batch_size_A, batch_size_B, workspace, workspace_size);
            }
            }
        }
    else {
        kernel_api::matmul(handle, input, this->weight.storage, null_tensor, 
            output_tensor_accum, &alpha, 
            &beta, 
            nullptr, stream, 
            true, false, false, false,
            seq_len, out_dim, in_dim, batch_size_A, batch_size_B, workspace, workspace_size);
        if (cast_back) {
            kernel_api::cast(output_tensor_accum, output_tensor, stream);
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
            kernel_api::cast(residual.value(), residual_casted, stream);
            residual_input = std::make_optional(std::move(residual_casted));
        }
        else {
            residual_input = std::move(residual);
        }
        kernel_api::matmul(handle, input, this->weight.storage, residual_input, 
            output_tensor_accum, &alpha, 
            &beta, 
            nullptr, stream, 
            true, false,false, false, 
            seq_len, out_dim, in_dim, batch_size_A, batch_size_B, workspace, workspace_size);
        if (cast_back) {
            kernel_api::cast(output_tensor_accum, output_tensor, stream);
        }
        else {
            output_tensor = std::move(output_tensor_accum);
        }
    }
    else {
        residual_input = std::nullopt;
        kernel_api::matmul(handle, input, this->weight.storage, residual_input, 
            output_tensor_accum, &alpha, 
            &beta, 
            nullptr, stream, 
            true, false,false, false, 
            seq_len, out_dim, in_dim, batch_size_A, batch_size_B, workspace, workspace_size);
        if (cast_back) {
            kernel_api::cast(output_tensor_accum, output_tensor, stream);
        }
        else {
            output_tensor = std::move(output_tensor_accum);
        }
    }
    CUDA_CHECK(cudaGetLastError());
    // CUDA_CHECK(cudaStreamSynchronize(stream));
    return output_tensor;
}

// always returns in FP32
custom::Tensor RMSNorm::forward(custom::Tensor & input, std::optional<custom::Tensor>& residual, bool is_prenorm, int dim, float eps, cudaStream_t stream) {
    assert (input.ndim == 3);
    std::optional<custom::Tensor> affines = custom::shallow_copy(this->weight.storage);
    // residual should always be casted to FP32 as well
    // if (residual.has_value()) {
    //     if (residual->dtype != TensorDType::FP32) {
    //     custom::Tensor residual_casted = custom::empty_like(residual.value(), TensorDType::FP32);
    //     kernel_api::cast(residual.value(), residual_casted, stream);
    //     residual = std::make_optional(std::move(residual_casted));
    //     }
    // }
    // pass in a deepcopy to RMSNorm because we almost always use a residual as well, and we mutate in-place so we want to make a deepcopy
    // printf("rms norm eps %f\n", eps);
    kernel_api::rmsnorm(input, dim, stream, residual, affines, is_prenorm, eps); 
    // CUDA_CHECK(cudaDeviceSynchronize());
    // if (!casted_input.is_finite()) {
    //     printf("casted input is not finite\n");
    // }

    // casted_input.name = this->name + "_rmsnorm_output";
    // note here - what if we make RMSNorm always return a fp32 tensor and then handle casting separately? could work
    return std::move(input);
}

custom::Tensor MLP::forward(custom::Tensor & input, std::optional<custom::Tensor>& residual, cublasLtContext* handle, std::byte* workspace, size_t workspace_size, cudaStream_t stream) {
    assert (input.device == this->device);
    // put reference to entire swiglu kernel call, or non-fused matmuls + kernel
    custom::Tensor output = custom::empty({
        input.shape[0], input.shape[1], this->up_proj.out_dim
    }, input.dtype, input.device);
    std::optional<custom::Tensor> null_residual = std::nullopt;
    kernel_api::swiglu(input, this->gate_proj.weight.storage, this->up_proj.weight.storage, output, null_residual, stream);
    output = this->down_proj.forward(output, residual, handle, workspace, workspace_size, stream);
    output.name = this->name + "_mlp_output";
    // CUDA_CHECK(cudaGetLastError());
    // CUDA_CHECK(cudaStreamSynchronize(stream));
    // output is in model dtype here
    return std::move(output);
}

custom::Tensor Attention::forward(custom::Tensor & input, std::shared_ptr<CacheLayer> cache_layer, size_t head_dim, float rope_theta, 
    cublasLtContext* handle, std::byte* workspace, size_t workspace_size, StreamPool& streams) {
    // matmuls first
    assert (input.device == this->device);

    size_t seq_size = input.shape[1];
    // if (use_graph && cache_layer != nullptr && seq_size == 1) {
    //     cudaStream_t deepcopy_stream;
    //     cudaEvent_t deepcopy_event;
    //     cudaStream_t q_stream;
    //     cudaEvent_t q_event;
    //     cudaStream_t k_stream;
    //     cudaEvent_t k_event;
    //     cudaStream_t v_stream;
    //     cudaEvent_t v_event;
    //     custom::Tensor output;

    //     int deepcopy_stream_ind = streams.fetchStream(deepcopy_stream);
    //     int q_stream_ind = streams.fetchStream(q_stream);
    //     int k_stream_ind = streams.fetchStream(k_stream);
    //     int v_stream_ind = streams.fetchStream(v_stream);
    //     CUDA_CHECK(cudaEventCreateWithFlags(&q_event, cudaEventDisableTiming));
    //     CUDA_CHECK(cudaEventCreateWithFlags(&k_event, cudaEventDisableTiming));
    //     CUDA_CHECK(cudaEventCreateWithFlags(&v_event, cudaEventDisableTiming));
    //     CUDA_CHECK(cudaEventCreateWithFlags(&deepcopy_event, cudaEventDisableTiming));
    //     if (!this->graph_created ) { // decode stage, cudaGraph is only on for KV-cached paths for now
    //         this->graph_created = true;
    //         // create the graph
    //         CUDA_CHECK(cudaGraphCreate(&this->graph, 0));
    
            
    //         // initialize all the streams and events

    //         CUDA_CHECK(cudaStreamBeginCapture(deepcopy_stream, cudaStreamCaptureModeGlobal));
    //         std::optional<custom::Tensor> residual = custom::deepcopy(input, deepcopy_stream);
    //         std::optional<custom::Tensor> null_residual = std::nullopt;
    //         input = this->input_layernorm.forward(input, null_residual, false, input.ndim - 1, this->input_layernorm.eps, nullptr);
    //         custom::Tensor q = this->q_proj.forward(input, handle, workspace, workspace_size, q_stream, false); 
    //         custom::Tensor k = this->k_proj.forward(input, handle, workspace, workspace_size, k_stream, false); // (bs, seq_len, num_k_heads * head_dim)
    //         custom::Tensor v = this->v_proj.forward(input, handle, workspace, workspace_size, v_stream); // (bs, seq_len, num_v_heads * head_dim)
    //         size_t batch_size = q.shape[0];
    //         size_t seq_len = q.shape[1];
    //         size_t num_q_heads = q.shape[2] / head_dim;
    //         size_t num_kv_heads = v.shape[2] / head_dim;
    //         // Capture device and dtype before any moves invalidate the tensors
    //         TensorDType output_dtype = q.dtype;
    //         // reshape first, since the kernels expect a 4D tensor

    //         custom::Tensor q_permute;
    //         custom::Tensor k_permute;
    //         custom::Tensor v_permute;
    //         q.reshape({batch_size, num_q_heads, seq_len, head_dim});
    //         k.reshape({batch_size, num_kv_heads, seq_len, head_dim});
    //         v.reshape({batch_size, num_kv_heads, seq_len, head_dim});
    //         q_permute = std::move(q);
    //         k_permute = std::move(k);
    //         v_permute = std::move(v);
    //         kernel_api::RoPE(q_permute, rope_theta, this->interleaved, cache_layer->seq_ind, q_stream);
    //         kernel_api::RoPE(k_permute, rope_theta, this->interleaved, cache_layer->seq_ind, k_stream);
    //         custom::Tensor q_permute_bf16 = custom::empty_like(q_permute, TensorDType::BF16, q_stream);
    //         custom::Tensor k_permute_bf16 = custom::empty_like(k_permute, TensorDType::BF16, k_stream);
    //         kernel_api::cast(q_permute, q_permute_bf16, q_stream);
    //         kernel_api::cast(k_permute, k_permute_bf16, k_stream);
    //         // ok at this point, q_perm and k_perm are bf16 tensors with shape (bs, num_q/k_heads, seq_len, head_dim), where it doesn't matter if seq_len > 1
    //         // now k_permute and v_permute are in bf16, attention-ready format
    //         cache_layer->update_cache(std::move(k_permute_bf16), std::move(v_permute), 2, k_stream, v_stream);
    //         k_permute_bf16 = custom::shallow_copy(cache_layer->key_cache);
    //         v_permute = custom::shallow_copy(cache_layer->value_cache);
    //         // kind of need the kv_cache streams to sync here
    //         custom::Tensor output_permute = custom::empty({batch_size, num_q_heads, seq_len, head_dim}, q_permute_bf16.dtype, q_permute_bf16.device, q_stream);
    //         custom::Tensor lse = custom::empty({batch_size, num_q_heads, seq_len}, TensorDType::FP32, q_permute_bf16.device, k_stream);
    //         q_permute.name = this->name + "_q_permute";
    //         k_permute.name = this->name + "_k_permute";
    //         v_permute.name = this->name + "_v_permute";
    //         output_permute.name = this->name + "_attention_output_permute";
    //         CUDA_CHECK(cudaEventRecord(q_event, q_stream));
    //         CUDA_CHECK(cudaEventRecord(k_event, k_stream));
    //         CUDA_CHECK(cudaEventRecord(v_event, v_stream));
    //         CUDA_CHECK(cudaStreamWaitEvent(q_stream, k_event));
    //         CUDA_CHECK(cudaStreamWaitEvent(q_stream, v_event));
    //         streams.returnStream(k_stream_ind);
    //         streams.returnStream(v_stream_ind);
    //         kernel_api::cutlass_attention_bf16_fp32(q_permute_bf16, k_permute_bf16, v_permute, output_permute, lse , q_stream);
    //         output = custom::empty({batch_size, seq_len, num_q_heads, head_dim}, output_permute.dtype, output_permute.device);
    //         output.name = this->name + "_attention_output";
    //         kernel_api::permute(output_permute, output, 1, 2, nullptr);
    //         output.reshape({batch_size, seq_len, num_q_heads * head_dim});
    //         output = this->o_proj.forward(output, handle, workspace, workspace_size, nullptr, false);
    //         custom::Tensor residual_casted = custom::empty_like(residual.value(), output.dtype);
    //         CUDA_CHECK(cudaEventRecord(deepcopy_event, q_stream));
    //         CUDA_CHECK(cudaStreamWaitEvent(deepcopy_stream, deepcopy_event));
    //         kernel_api::cast(residual.value(), residual_casted, deepcopy_stream); // so this is forced to sychronize
    //         streams.returnStream(q_stream_ind);
    //         output = output + residual_casted;
    //         std::optional<custom::Tensor> post_mlp_residual = std::make_optional(custom::deepcopy(output, deepcopy_stream));
    //         output = this->post_attention_norm.forward(output, null_residual, false, input.ndim - 1, this->post_attention_norm.eps, nullptr);
    //         custom::Tensor output_bf16 = output.to(TensorDType::BF16);
    //         output = this->mlp_gate.forward(output_bf16, post_mlp_residual, handle, workspace, workspace_size, deepcopy_stream);
    //         streams.returnStream(deepcopy_stream_ind);
    //         CUDA_CHECK(cudaStreamEndCapture(deepcopy_stream, &this->graph));
    //         return std::move(output); // always in bf16, from swiglu

    //     }
    //     else {
    //         // graph has already been created
    //         cudaGraphExec_t graph_exec;
    //         CUDA_CHECK(cudaGraphInstantiate(&graph_exec, this->graph, nullptr, nullptr, 0));
    //         CUDA_CHECK(cudaGraphLaunch(graph_exec, deepcopy_stream));
    //         return std::move(output);
            
    //     }
    // }
    cudaStream_t deepcopy_stream;
    int deepcopy_stream_ind = streams.fetchStream(deepcopy_stream);

    std::optional<custom::Tensor> residual = custom::deepcopy(input, deepcopy_stream);
    std::optional<custom::Tensor> null_residual = std::nullopt;
    input = this->input_layernorm.forward(input, null_residual, false, input.ndim - 1, this->input_layernorm.eps, nullptr);
    // custom::Tensor input_bf16 = custom::empty_like(input, TensorDType::BF16);
    // kernel_api::cast(input, input_bf16, nullptr);
    #ifdef DEBUG
    if (!input.is_finite()) {
        printf("input layernorm is not finite\n");
    }
    #endif

    cudaStream_t q_stream;
    cudaEvent_t q_event;
    cudaStream_t k_stream;
    cudaEvent_t k_event;
    cudaStream_t v_stream;
    cudaEvent_t v_event;
    CUDA_CHECK(cudaEventCreate(&q_event));
    CUDA_CHECK(cudaEventCreate(&k_event));
    CUDA_CHECK(cudaEventCreate(&v_event));
    int q_stream_ind = streams.fetchStream(q_stream);
    int k_stream_ind = streams.fetchStream(k_stream);
    int v_stream_ind = streams.fetchStream(v_stream);
    custom::Tensor q = this->q_proj.forward(input, handle, workspace, workspace_size, q_stream, false); 
    custom::Tensor k = this->k_proj.forward(input, handle, workspace, workspace_size, k_stream, false); // (bs, seq_len, num_k_heads * head_dim)
    custom::Tensor v = this->v_proj.forward(input, handle, workspace, workspace_size, v_stream); // (bs, seq_len, num_v_heads * head_dim)
    size_t batch_size = q.shape[0];
    size_t seq_len = q.shape[1];
    size_t num_q_heads = q.shape[2] / head_dim;
    size_t num_kv_heads = v.shape[2] / head_dim;
    TensorDType output_dtype = q.dtype;
    custom::Tensor q_permute;
    custom::Tensor k_permute;
    custom::Tensor v_permute;
    if (seq_len > 1) {
        q.reshape({batch_size, seq_len, num_q_heads, head_dim});
        k.reshape({batch_size, seq_len, num_kv_heads, head_dim});
        v.reshape({batch_size, seq_len, num_kv_heads, head_dim});
        q_permute = custom::empty({batch_size, num_q_heads, seq_len, head_dim}, q.dtype, q.device, q_stream);
        k_permute = custom::empty({batch_size, num_kv_heads, seq_len, head_dim}, k.dtype, k.device, k_stream);
        v_permute = custom::empty({batch_size, num_kv_heads, seq_len, head_dim}, v.dtype, v.device, v_stream);
        kernel_api::permute(q, q_permute, 1, 2, q_stream); // size (bs, num-q_heads, seq_len, head_dim)
        kernel_api::permute(k, k_permute, 1, 2, k_stream); // size (bs, num-kv_heads, seq_len, head_dim)
        kernel_api::permute(v, v_permute, 1, 2, v_stream);   
        kernel_api::RoPE(q_permute, rope_theta, this->interleaved, -1, q_stream);
        kernel_api::RoPE(k_permute, rope_theta, this->interleaved, -1, k_stream);
    }
    else {
        q.reshape({batch_size, num_q_heads, seq_len, head_dim});
        k.reshape({batch_size, num_kv_heads, seq_len, head_dim});
        v.reshape({batch_size, num_kv_heads, seq_len, head_dim});
        q_permute = std::move(q);
        k_permute = std::move(k);
        v_permute = std::move(v);
        kernel_api::RoPE(q_permute, rope_theta, this->interleaved, cache_layer->seq_ind, q_stream);
        kernel_api::RoPE(k_permute, rope_theta, this->interleaved, cache_layer->seq_ind, k_stream);
    }
    custom::Tensor q_permute_bf16 = custom::empty_like(q_permute, TensorDType::BF16, q_stream);
    custom::Tensor k_permute_bf16 = custom::empty_like(k_permute, TensorDType::BF16, k_stream);
    kernel_api::cast(q_permute, q_permute_bf16, q_stream);
    kernel_api::cast(k_permute, k_permute_bf16, k_stream);
    if (cache_layer != nullptr) {
        bool is_prefill = cache_layer->prefill_stage;
        if (is_prefill) {
            cache_layer->prefill_cache(std::move(k_permute_bf16), std::move(v_permute), 2, k_stream, v_stream);
        }
        else {
            cache_layer->update_cache(std::move(k_permute_bf16), std::move(v_permute), 2, k_stream, v_stream);
        }
        k_permute_bf16 = custom::shallow_copy(cache_layer->key_cache);
        v_permute = custom::shallow_copy(cache_layer->value_cache);
    } 
    custom::Tensor output_permute = custom::empty({batch_size, num_q_heads, seq_len, head_dim}, q_permute_bf16.dtype, q_permute_bf16.device, q_stream);
    custom::Tensor lse = custom::empty({batch_size, num_q_heads, seq_len}, TensorDType::FP32, q_permute_bf16.device, k_stream);
    q_permute.name = this->name + "_q_permute";
    k_permute.name = this->name + "_k_permute";
    v_permute.name = this->name + "_v_permute";
    output_permute.name = this->name + "_attention_output_permute";
    CUDA_CHECK(cudaEventRecord(q_event, q_stream));
    CUDA_CHECK(cudaEventRecord(k_event, k_stream));
    CUDA_CHECK(cudaEventRecord(v_event, v_stream));
    CUDA_CHECK(cudaStreamWaitEvent(q_stream, k_event));
    CUDA_CHECK(cudaStreamWaitEvent(q_stream, v_event));
    streams.returnStream(k_stream_ind);
    streams.returnStream(v_stream_ind);
    kernel_api::cutlass_attention_bf16_fp32(q_permute_bf16, k_permute_bf16, v_permute, output_permute, lse , q_stream);
    streams.returnStream(q_stream_ind);
    #ifdef DEBUG
    if (!output_permute.is_finite()) {
        printf("attention output is not finite\n");
    }
    #endif
    custom::Tensor output = custom::empty({batch_size, seq_len, num_q_heads, head_dim}, output_permute.dtype, output_permute.device);
    output.name = this->name + "_attention_output";
    kernel_api::permute(output_permute, output, 1, 2, nullptr);
    // return output;
    // // output multiply
    output.reshape({batch_size, seq_len, num_q_heads * head_dim});
    #ifdef DEBUG
    if (!output.is_finite()) {
        printf("output is not finite\n");
    }
    #endif
    output = this->o_proj.forward(output, handle, workspace, workspace_size, nullptr, false);
    custom::Tensor residual_casted = custom::empty_like(residual.value(), output.dtype);
    kernel_api::cast(residual.value(), residual_casted, deepcopy_stream); // so this is forced to sychronize
    output = output + residual_casted;
    std::optional<custom::Tensor> post_mlp_residual = std::make_optional(custom::deepcopy(output, deepcopy_stream));
    #ifdef DEBUG
    if (!output.is_finite()) {
        printf("output proj is not finite\n");
    }
    #endif
    output = this->post_attention_norm.forward(output, null_residual, false, input.ndim - 1, this->post_attention_norm.eps, nullptr);
    #ifdef DEBUG
    if (!output.is_finite()) {
        printf("post attention norm is not finite \n");
    }
    #endif
    custom::Tensor output_bf16 = output.to(TensorDType::BF16);
    output = this->mlp_gate.forward(output_bf16, post_mlp_residual, handle, workspace, workspace_size, deepcopy_stream);
    streams.returnStream(deepcopy_stream_ind);
    return std::move(output); // always in bf16, from swiglu
}

custom::Tensor Embedding::forward(custom::Tensor &input, cudaStream_t stream) {
    assert (input.device == this->device);
    // if we assume shape is (batch_size, seq_len)
    size_t hidden_dim = this->weight.storage.shape[1];
    custom::Tensor output = custom::empty({input.shape[0], input.shape[1], this->weight.storage.shape[1]}, this->weight.storage.dtype, this->weight.storage.device, stream);
    output.name = this->name + "_embedding_output";
    kernel_api::embed_tokens(input, output, this->weight.storage, stream);
    return std::move(output);
}


static std::pair<custom::Tensor, custom::Tensor> recurrent_forward(
    custom::Tensor& query,
    custom::Tensor& key,
    custom::Tensor& value,
    custom::Tensor & state,
    custom::Tensor &beta,
    std::optional<custom::Tensor> &gate,
    std::optional<custom::Tensor> & cu_seqlens, // has to be a device pointer
    std::optional<custom::Tensor> & num_accepted_tokens,
    InferenceMode inference_mode,
    cudaStream_t stream,
    bool is_qk_norm = false
) {

        // inference mode is mostly Decode, SpecVerify, or SpecDecode
        // in rare cases when the prefill size is less than 32, we can have it be prefill as well, and initial_state is false
        // for normal decode, we do not store step state
        // for spec verify we store per step state
        // for spec decode we do not store step state, but we need to pass the number of accepted tokens so we know how many times to do the recurrent

        // we return the final state

        bool store_step_state = inference_mode == InferenceMode::SpecVerify;
        bool is_varlen = cu_seqlens.has_value();
        custom::Tensor final_state;
        if (store_step_state) {
            if (is_varlen) {
                // (total_tokens, num_v_heads, shape_v, shape_k)
                final_state = custom::empty({
                    value.size(0), value.size(1), value.size(2), query.size(2);
                }, state.dtype, state.device);
            }
            else {
                // size (batch_size, seq_len, num_v_heads, shape_v, shape_k)
                final_state = custom::empty({
                    query.size(0), query.size(1), value.size(2), value.size(-1), query.size(-1)
                }, state.dtype, state.device);
            }
        }
        else {
           final_state = custom::empty_like(state);
        }
        custom::Tensor out = custom::empty_like(value);
        bf16_gdn_recurrent(query, key, value, state, 
            final_state, out, gate,
             beta, "kv", stream, cu_seqlens, num_accepted_tokens, 
             inference_mode == InferenceMode::Prefill ? false : true, store_step_state, is_qk_norm);
        return std::make_pair(std::move(out), std::move(final_state));
    }


static custom::Tensor chunked_forward(
    custom::Tensor& query,
    custom::Tensor& key,
    custom::Tensor& value,
    custom::Tensor &beta,
    std::optional<custom::Tensor> &gate,
    custom::Tensor & state,
    std::optional<custom::Tensor> & cu_seqlens, // has to be a device pointer
    cudaStream_t stream) {

        // I don't think there is a case where InferenceMode != Prefill
        custom::Tensor u = custom::empty_like(value);
        custom::Tensor w = custom::empty_like(key);
        bf16_gdn_compute_u_w(key, value, u, w, beta, "t", stream, cu_seqlens);



    }

std::pair<custom::Tensor, custom::Tensor> GatedDeltaNet::fused_gdn_gating(
    custom::Tensor& A_log,
    custom::Tensor& a,
    custom::Tensor& b,
    bool is_var_len,
    cudaStream_t stream
) {
    custom::Tensor beta = custom::empty_like(b);
    custom::Tensor g = custom::empty_like(A_log);

    size_t seqlen = is_var_len ? 1 : A_log.size(1); // (batch_size, seq_len)
    size_t batch_size = A_log.size(0);
    size_t num_v_heads = A_log.size(-1);

    if (A_log.dtype == TensorDType::FP32) {

        kernel_api::gdn_gating<float, float>(A_log, a, b, beta, g, num_v_heads, batch_size, seqlen, stream);
    }
    else if (A_log.dtype == TensorDType::BF16) {
        kernel_api::gdn_gating<__nv_bfloat16, __nv_bfloat16>(A_log, a, b, beta, g, num_v_heads, batch_size, seqlen, stream);
    }
    else {
        HOST_ASSERT(false, "Unsupported dtype for GDN Gating");
    }


}