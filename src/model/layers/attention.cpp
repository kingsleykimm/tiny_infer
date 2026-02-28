#include <tiny_infer/model/layers/attention.h>
#include <tiny_infer/kernels_api.h>
#include <cuda_runtime_api.h>

at::Tensor Attention::forward(at::Tensor & input, std::shared_ptr<CacheLayer> cache_layer, size_t head_dim, float rope_theta,
    cublasLtContext* handle, std::byte* workspace, size_t workspace_size, StreamPool& streams) {
    // matmuls first
    assert (to_int_device(input) == this->device);

    size_t seq_size = input.size(1);
    // if (use_graph && cache_layer != nullptr && seq_size == 1) {
    //     cudaStream_t deepcopy_stream;
    //     cudaEvent_t deepcopy_event;
    //     cudaStream_t q_stream;
    //     cudaEvent_t q_event;
    //     cudaStream_t k_stream;
    //     cudaEvent_t k_event;
    //     cudaStream_t v_stream;
    //     cudaEvent_t v_event;
    //     at::Tensor output;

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
    //         std::optional<at::Tensor> residual = custom::deepcopy(input, deepcopy_stream);
    //         std::optional<at::Tensor> null_residual = std::nullopt;
    //         input = this->input_layernorm.forward(input, null_residual, false, input.dim() - 1, this->input_layernorm.eps, nullptr);
    //         at::Tensor q = this->q_proj.forward(input, handle, workspace, workspace_size, q_stream, false);
    //         at::Tensor k = this->k_proj.forward(input, handle, workspace, workspace_size, k_stream, false); // (bs, seq_len, num_k_heads * head_dim)
    //         at::Tensor v = this->v_proj.forward(input, handle, workspace, workspace_size, v_stream); // (bs, seq_len, num_v_heads * head_dim)
    //         size_t batch_size = q.size(0);
    //         size_t seq_len = q.size(1);
    //         size_t num_q_heads = q.size(2) / head_dim;
    //         size_t num_kv_heads = v.size(2) / head_dim;
    //         // Capture device and dtype before any moves invalidate the tensors
    //         c10::ScalarType output_dtype = dtype_of(q);
    //         // reshape first, since the kernels expect a 4D tensor

    //         at::Tensor q_permute;
    //         at::Tensor k_permute;
    //         at::Tensor v_permute;
    //         q.reshape({batch_size, num_q_heads, seq_len, head_dim});
    //         k.reshape({batch_size, num_kv_heads, seq_len, head_dim});
    //         v.reshape({batch_size, num_kv_heads, seq_len, head_dim});
    //         q_permute = std::move(q);
    //         k_permute = std::move(k);
    //         v_permute = std::move(v);
    //         tiny_infer::kernels::RoPE(q_permute, rope_theta, this->interleaved, cache_layer->seq_ind, q_stream);
    //         tiny_infer::kernels::RoPE(k_permute, rope_theta, this->interleaved, cache_layer->seq_ind, k_stream);
    //         at::Tensor q_permute_bf16 = custom::empty_like(q_permute, c10::ScalarType::BFloat16, q_stream);
    //         at::Tensor k_permute_bf16 = custom::empty_like(k_permute, c10::ScalarType::BFloat16, k_stream);
    //         tiny_infer::kernels::cast(q_permute, q_permute_bf16, q_stream);
    //         tiny_infer::kernels::cast(k_permute, k_permute_bf16, k_stream);
    //         // ok at this point, q_perm and k_perm are bf16 tensors with shape (bs, num_q/k_heads, seq_len, head_dim), where it doesn't matter if seq_len > 1
    //         // now k_permute and v_permute are in bf16, attention-ready format
    //         cache_layer->update_cache(std::move(k_permute_bf16), std::move(v_permute), 2, k_stream, v_stream);
    //         k_permute_bf16 = custom::shallow_copy(cache_layer->key_cache);
    //         v_permute = custom::shallow_copy(cache_layer->value_cache);
    //         // kind of need the kv_cache streams to sync here
    //         at::Tensor output_permute = custom::empty({batch_size, num_q_heads, seq_len, head_dim}, dtype_of(q_permute_bf16), to_int_device(q_permute_bf16), q_stream);
    //         at::Tensor lse = custom::empty({batch_size, num_q_heads, seq_len}, c10::ScalarType::Float, to_int_device(q_permute_bf16), k_stream);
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
    //         tiny_infer::kernels::cutlass_attention_bf16_fp32(q_permute_bf16, k_permute_bf16, v_permute, output_permute, lse , q_stream);
    //         output = custom::empty({batch_size, seq_len, num_q_heads, head_dim}, dtype_of(output_permute), to_int_device(output_permute));
    //         output.name = this->name + "_attention_output";
    //         tiny_infer::kernels::permute(output_permute, output, 1, 2, nullptr);
    //         output.reshape({batch_size, seq_len, num_q_heads * head_dim});
    //         output = this->o_proj.forward(output, handle, workspace, workspace_size, nullptr, false);
    //         at::Tensor residual_casted = custom::empty_like(residual.value(), dtype_of(output));
    //         CUDA_CHECK(cudaEventRecord(deepcopy_event, q_stream));
    //         CUDA_CHECK(cudaStreamWaitEvent(deepcopy_stream, deepcopy_event));
    //         tiny_infer::kernels::cast(residual.value(), residual_casted, deepcopy_stream); // so this is forced to sychronize
    //         streams.returnStream(q_stream_ind);
    //         output = output + residual_casted;
    //         std::optional<at::Tensor> post_mlp_residual = std::make_optional(custom::deepcopy(output, deepcopy_stream));
    //         output = this->post_attention_norm.forward(output, null_residual, false, input.dim() - 1, this->post_attention_norm.eps, nullptr);
    //         at::Tensor output_bf16 = output.to(c10::ScalarType::BFloat16);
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

    std::optional<at::Tensor> residual = custom::deepcopy(input, deepcopy_stream);
    std::optional<at::Tensor> null_residual = std::nullopt;
    input = this->input_layernorm.forward(input, null_residual, false, input.dim() - 1, this->input_layernorm.eps, nullptr);
    // at::Tensor input_bf16 = custom::empty_like(input, c10::ScalarType::BFloat16);
    // tiny_infer::kernels::cast(input, input_bf16, nullptr);
    #ifdef DEBUG
    if (!tensor_is_finite(input)) {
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
    at::Tensor q = this->q_proj.forward(input, handle, workspace, workspace_size, q_stream, false);
    at::Tensor k = this->k_proj.forward(input, handle, workspace, workspace_size, k_stream, false); // (bs, seq_len, num_k_heads * head_dim)
    at::Tensor v = this->v_proj.forward(input, handle, workspace, workspace_size, v_stream); // (bs, seq_len, num_v_heads * head_dim)
    size_t batch_size = q.size(0);
    size_t seq_len = q.size(1);
    size_t num_q_heads = q.size(2) / head_dim;
    size_t num_kv_heads = v.size(2) / head_dim;
    at::Tensor q_permute;
    at::Tensor k_permute;
    at::Tensor v_permute;
    if (seq_len > 1) {
        q = q.reshape({batch_size, seq_len, num_q_heads, head_dim});
        k = k.reshape({batch_size, seq_len, num_kv_heads, head_dim});
        v = v.reshape({batch_size, seq_len, num_kv_heads, head_dim});
        q_permute = custom::empty({batch_size, num_q_heads, seq_len, head_dim}, dtype_of(q), to_int_device(q), q_stream);
        k_permute = custom::empty({batch_size, num_kv_heads, seq_len, head_dim}, dtype_of(k), to_int_device(k), k_stream);
        v_permute = custom::empty({batch_size, num_kv_heads, seq_len, head_dim}, dtype_of(v), to_int_device(v), v_stream);
        tiny_infer::kernels::permute(q, q_permute, 1, 2, q_stream); // size (bs, num-q_heads, seq_len, head_dim)
        tiny_infer::kernels::permute(k, k_permute, 1, 2, k_stream); // size (bs, num-kv_heads, seq_len, head_dim)
        tiny_infer::kernels::permute(v, v_permute, 1, 2, v_stream);
        tiny_infer::kernels::RoPE(q_permute, rope_theta, this->interleaved, -1, q_stream);
        tiny_infer::kernels::RoPE(k_permute, rope_theta, this->interleaved, -1, k_stream);
    }
    else {
        q = q.reshape({batch_size, num_q_heads, seq_len, head_dim});
        k = k.reshape({batch_size, num_kv_heads, seq_len, head_dim});
        v = v.reshape({batch_size, num_kv_heads, seq_len, head_dim});
        q_permute = std::move(q);
        k_permute = std::move(k);
        v_permute = std::move(v);
        tiny_infer::kernels::RoPE(q_permute, rope_theta, this->interleaved, cache_layer->seq_ind, q_stream);
        tiny_infer::kernels::RoPE(k_permute, rope_theta, this->interleaved, cache_layer->seq_ind, k_stream);
    }
    at::Tensor q_permute_bf16 = custom::empty_like(q_permute, from_torch_type(torch::kBFloat16), q_stream);
    at::Tensor k_permute_bf16 = custom::empty_like(k_permute, from_torch_type(torch::kBFloat16), k_stream);
    tiny_infer::kernels::cast(q_permute, q_permute_bf16, q_stream);
    tiny_infer::kernels::cast(k_permute, k_permute_bf16, k_stream);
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
    at::Tensor output_permute = custom::empty({batch_size, num_q_heads, seq_len, head_dim}, dtype_of(q_permute_bf16), to_int_device(q_permute_bf16), q_stream);
    at::Tensor lse =
        custom::empty({batch_size, num_q_heads, seq_len}, from_torch_type(torch::kFloat32), to_int_device(q_permute_bf16), k_stream);
    CUDA_CHECK(cudaEventRecord(q_event, q_stream));
    CUDA_CHECK(cudaEventRecord(k_event, k_stream));
    CUDA_CHECK(cudaEventRecord(v_event, v_stream));
    CUDA_CHECK(cudaStreamWaitEvent(q_stream, k_event));
    CUDA_CHECK(cudaStreamWaitEvent(q_stream, v_event));
    streams.returnStream(k_stream_ind);
    streams.returnStream(v_stream_ind);
    tiny_infer::kernels::cutlass_attention_bf16_fp32(q_permute_bf16, k_permute_bf16, v_permute, output_permute, lse , q_stream);
    streams.returnStream(q_stream_ind);
    #ifdef DEBUG
    if (!tensor_is_finite(output_permute)) {
        printf("attention output is not finite\n");
    }
    #endif
    at::Tensor output = custom::empty({batch_size, seq_len, num_q_heads, head_dim}, dtype_of(output_permute), to_int_device(output_permute));
    tiny_infer::kernels::permute(output_permute, output, 1, 2, nullptr);
    // return output;
    // // output multiply
    output = output.reshape({batch_size, seq_len, num_q_heads * head_dim});
    #ifdef DEBUG
    if (!tensor_is_finite(output)) {
        printf("output is not finite\n");
    }
    #endif
    output = this->o_proj.forward(output, handle, workspace, workspace_size, nullptr, false);
    at::Tensor residual_casted = custom::empty_like(residual.value(), dtype_of(output));
    tiny_infer::kernels::cast(residual.value(), residual_casted, deepcopy_stream); // so this is forced to sychronize
    output = output + residual_casted;
    std::optional<at::Tensor> post_mlp_residual = std::make_optional(custom::deepcopy(output, deepcopy_stream));
    #ifdef DEBUG
    if (!tensor_is_finite(output)) {
        printf("output proj is not finite\n");
    }
    #endif
    output = this->post_attention_norm.forward(output, null_residual, false, input.dim() - 1, this->post_attention_norm.eps, nullptr);
    #ifdef DEBUG
    if (!tensor_is_finite(output)) {
        printf("post attention norm is not finite \n");
    }
    #endif
    at::Tensor output_bf16 = output.to(torch::kBFloat16);
    output = this->mlp_gate.forward(output_bf16, post_mlp_residual, handle, workspace, workspace_size, deepcopy_stream);
    streams.returnStream(deepcopy_stream_ind);
    return std::move(output); // always in bf16, from swiglu
}
