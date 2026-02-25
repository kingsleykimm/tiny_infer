#include <tiny_infer/model/layers/gated_delta_net.h>
#include <tiny_infer/kernels_api.h>
#include <cuda_runtime_api.h>
#include <tiny_infer/jit/utils/common.hpp>

std::pair<custom::Tensor, custom::Tensor> GatedDeltaNet::recurrent_forward(
    custom::Tensor& query,
    custom::Tensor& key,
    custom::Tensor& value,
    custom::Tensor & state,
    custom::Tensor &beta,
    custom::Tensor &gate,
    std::optional<custom::Tensor> & cu_seqlens, // has to be a device pointer
    std::optional<custom::Tensor> & num_accepted_tokens,
    InferenceMode inference_mode,
    cudaStream_t stream,
    bool is_qk_norm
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
                    value.size(0), value.size(1), value.size(2), query.size(2)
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

        std::optional<custom::Tensor> gate_opt;
        gate_opt.emplace(std::move(gate));
        custom::Tensor out = custom::empty_like(value);
        tiny_infer::kernels::bf16_gdn_recurrent(query, key, value, state,
            final_state, out, gate_opt,
             beta, "kv", stream, cu_seqlens, num_accepted_tokens,
             inference_mode == InferenceMode::Prefill ? false : true, store_step_state, is_qk_norm);
        return std::make_pair(std::move(out), std::move(final_state));
    }


std::pair<custom::Tensor, custom::Tensor> GatedDeltaNet::chunked_forward(
    custom::Tensor& query,
    custom::Tensor& key,
    custom::Tensor& value,
    custom::Tensor &beta,
    custom::Tensor &gate,
    std::optional<custom::Tensor> & state,
    std::optional<custom::Tensor> & cu_seqlens, // has to be a device pointer
    std::optional<custom::Tensor> & chunk_indices, // this must be a device pointer
    std::optional<custom::Tensor> & cu_chunks,
    cudaStream_t stream) {

        // metadata setup
        // l2 norm on query and key
        // we'll assume that both beta and gate come in head-first layout: (..., seq_len, num_heads)

        beta = tiny_infer::kernels::transpose_to_mn_major(beta, stream);
        gate = tiny_infer::kernels::transpose_to_mn_major(gate, stream);

        bool is_varlen = cu_seqlens != std::nullopt;
        int batch_size = is_varlen ? 1 : query.size(0);
        int seq_len = is_varlen ? query.size(0) : query.size(1);
        int num_heads = value.size(-2);
        HOST_ASSERT(gate.dtype == TensorDType::FP32, "Gate must be in FP32");
        tiny_infer::kernels::chunk_local_cumsum<float>(gate, gate, batch_size, seq_len,
                                    num_heads, false, cu_seqlens, chunk_indices, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        // I don't think there is a case where InferenceMode != Prefill
        custom::Tensor u = custom::empty_like(value);
        // we need to account for the case where k_dim != v_dim, unlikely but possible
        // custom::Tensor w = is_varlen
        //     ? custom::empty({value.size(0), value.size(1), key.size(2)}, key.dtype, key.device)
        //     : custom::empty({key.size(0), key.size(1), value.size(2), key.size(3)}, key.dtype, key.device);
        custom::Tensor w = custom::empty_like(value);
        bool is_initial_state = state.has_value();
        custom::Tensor final_state;
        if (is_varlen) {
            if (!is_initial_state) {
                auto state_tensor = custom::zeros({
                    chunk_indices->size(0) / 2, value.size(-2), value.size(-1), key.size(-1)
                }, value.dtype, value.device, stream);
                state.emplace(std::move(state_tensor));
            }
            final_state = custom::empty({
                cu_seqlens->size(0) - 1, value.size(-2), value.size(-1), key.size(-1)
            }, value.dtype, value.device, stream);
        }
        else {
            // state is shape (num_chunks, num_v_heads, shape_v, shape_k)
            // final state is shape (batch_size, num_v_heads, shape_v, shape_k)

            // chunk size is always 64
            int num_chunks = (query.size(1) + 63) / 64;
            if (!is_initial_state) {
                auto state_tensor = custom::zeros({
                    static_cast<size_t>(batch_size), static_cast<size_t>(num_chunks), value.size(-2), value.size(-1), key.size(-1)
                }, value.dtype, value.device, stream, true);
                state.emplace(std::move(state_tensor));
            }
            final_state = custom::empty({
                query.size(0), value.size(-2), value.size(-1), key.size(-1)
            }, value.dtype, value.device, stream);
        }

        HOST_ASSERT(state.has_value(), "State must now be initialized");

        std::optional<custom::Tensor> gate_opt;
        gate_opt.emplace(std::move(gate));

        printf("launching compute u w\n");
        tiny_infer::kernels::bf16_gdn_compute_u_w(key, value, u, w, beta, gate_opt, "t", stream, cu_seqlens, chunk_indices);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        printf("launching seq state update, with initial state: %d\n", is_initial_state);
        tiny_infer::kernels::bf16_chunked_seq_state_update(key, u, w, state.value(), final_state, gate_opt, is_initial_state, true, "t", stream, cu_seqlens);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        custom::Tensor out = custom::empty_like(value);
        printf("launching compute o\n");
        tiny_infer::kernels::bf16_gdn_chunked_compute_O(query, state.value(), key, u, out, gate_opt, "t", stream, cu_seqlens, chunk_indices, cu_chunks);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return std::make_pair(std::move(out), std::move(final_state));
    }

std::pair<custom::Tensor, custom::Tensor> GatedDeltaNet::fused_gdn_gating(
    custom::Tensor& A_log,
    custom::Tensor & dt_bias,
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

        tiny_infer::kernels::gdn_gating<float, float>(A_log, dt_bias, a, b, beta, g, num_v_heads, batch_size, seqlen, stream);
    }
    else if (A_log.dtype == TensorDType::BF16) {
        tiny_infer::kernels::gdn_gating<__nv_bfloat16, __nv_bfloat16>(A_log, dt_bias, a, b, beta, g, num_v_heads, batch_size, seqlen, stream);
    }
    else {
        HOST_ASSERT(false, "Unsupported dtype for GDN Gating");
    }


}
