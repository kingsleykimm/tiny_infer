
/*

some quick notes - remember that threads must be at least warpgroup-sized for tma loads and stores

remember that the minimum tma payload size is 128 bytes - this should be accounted for when loading any of the QKV
1d vectors which are small and may not fit that requirement - this also plays in tandem with the shared memory size
*/

#pragma once
#include "tiny_infer/jit/utils/sm90_arch.hpp"
#include <tiny_infer/utils/format.hpp>
#include <tiny_infer/utils/device.hpp>
#include <tiny_infer/jit/runtime.hpp>
#include <tiny_infer/jit/compiler.hpp>
#include <tiny_infer/jit/utils/common.hpp>
#include <tiny_infer/utils/tensor.h>
#include <tiny_infer/jit/utils/heuristics.hpp>
#include <tiny_infer/jit/utils/culib.hpp>

// Heuristic for recurrent GDN kernel configuration

class SM90_BF16_GDN_Recurrent_Runtime : public LaunchRuntime<SM90_BF16_GDN_Recurrent_Runtime> {

    public:
        struct Args {
            // Template parameters
            uint32_t shape_k;
            uint32_t shape_v;
            uint32_t num_v_heads;
            uint32_t num_k_heads;
            uint32_t block_v;
            uint32_t num_blocks;
            GDNType gdn_type;
            uint32_t num_tma_threads;
            uint32_t num_math_threads;
            uint32_t seq_len;
            bool is_var_len;
            bool is_initial_state;
            bool store_step_state;
            bool is_qk_norm;
            bool use_gate;

            // Runtime arguments (passed to kernel)
            CUtensorMap q_tensor_map;
            CUtensorMap k_tensor_map;
            CUtensorMap v_tensor_map;
            CUtensorMap state_tensor_map;
            CUtensorMap final_state_tensor_map;
            __nv_bfloat16* out;
            __nv_bfloat16* beta;
            __nv_bfloat16 * gate;
            int * num_accepted_tokens;
            int batch_size;
            int* cu_seqlens;

            // JIT compile settings
            std::string compiled_dims;
            LaunchConfig launch_config;
        };

        static std::string generate_impl(const Args& args) {
            const std::string code = fmt::format(R"(
#include <tiny_infer/kernels/sm90_bf16_gdn_recurrent.cuh>

using namespace tiny_infer::kernels::sm90_gdn_recurrent_impl;

static void __instantiate_kernel() {{
    auto kernel_ptr = reinterpret_cast<void *>(&fused_recurrent_gated_delta_rule_bf16<
        {}, {}, {}, {},
        {}, {},
        {}, {}, {},
        {}, {}, {}, {}, {}, {}
    >);
}}
            )",
                get_compiled_dim(args.compiled_dims, 'k', args.shape_k),
                get_compiled_dim(args.compiled_dims, 'v', args.shape_v),
                args.num_v_heads,
                args.num_k_heads,
                args.block_v,
                args.num_blocks,
                args.launch_config.num_multicast,
                args.num_tma_threads,
                args.num_math_threads,
                get_compiled_dim(args.compiled_dims, 't', args.seq_len),
                args.is_var_len ? "true" : "false",
                args.is_initial_state ? "true" : "false",
                args.store_step_state ? "true" : "false",
                args.is_qk_norm ? "true" : "false",
                args.use_gate ? "true" : "false");
            return code;
        }

        static void launch_impl(KernelHandle& kernel, const LaunchConfigHandle& launch_config, const Args& args) {
            // printf("Grid: %d, Cluster: %d, Grid %% Cluster: %d, Smem: %d\n",
            //     args.launch_config.gridDim.x, args.launch_config.num_multicast, args.launch_config.gridDim.x % args.launch_config.num_multicast, args.launch_config.smem_size);
            printf("Launching kernel\n"); fflush(stdout);
            CUDA_CHECK(launch_kernel(kernel, launch_config,
                args.q_tensor_map,
                args.k_tensor_map,
                args.v_tensor_map,
                args.state_tensor_map,
                args.final_state_tensor_map,
                args.out,
                args.beta,
                args.gate,
                args.num_accepted_tokens,
                args.batch_size,
                static_cast<int>(args.shape_k),
                static_cast<int>(args.shape_v),
                args.cu_seqlens));
            CUDA_CHECK(cudaDeviceSynchronize());
            printf("Kernel launched successfully\n"); fflush(stdout);
        }
};

inline void sm90_bf16_gdn_recurrent(
    custom::Tensor& q,          // [batch, seq_len, num_k_heads, shape_v]
    custom::Tensor& k,
    custom::Tensor& v,
    custom::Tensor& state,     // [batch, num_v_heads, shape_k, shape_v] hidden state
    custom::Tensor & final_state,
    custom::Tensor& out,       // [batch, num_v_heads, shape_v] output
    std::optional<custom::Tensor> & gate, // [batch, seq_len, num_v_heads] gating values
    custom::Tensor& beta,
    const std::string& compiled_dims,
    cudaStream_t stream,
    std::optional<custom::Tensor>& cu_seqlens,
    std::optional<custom::Tensor>& num_accepted_tokens,
    bool is_initial_state = false,
    bool store_step_state = false,
    bool is_qk_norm = false
) {
    bool is_var_len = cu_seqlens.has_value();
    if (is_var_len) {
        // Variable length: tensors are (total_seq_len, num_heads, head_dim)
        HOST_ASSERT(q.ndim == 3 && k.ndim == 3 && v.ndim == 3,
            "Variable length expects 3D tensors (total_seq, heads, dim)");
        HOST_ASSERT(state.ndim == 4, "State should be 4D (batch, heads, v_dim, k_dim)");

        custom::Tensor& cu_seqlens_tensor = cu_seqlens.value();
        HOST_ASSERT(cu_seqlens_tensor.ndim == 1, "cu_seqlens must be a 1D tensor");
        
        const uint32_t batch_size = static_cast<uint32_t>(cu_seqlens_tensor.size(0) - 1);
        const uint32_t total_seq_len = static_cast<uint32_t>(q.size(0));
        const uint32_t num_k_heads = static_cast<uint32_t>(q.size(1));
        const uint32_t num_v_heads = static_cast<uint32_t>(v.size(1));
        const uint32_t shape_k = static_cast<uint32_t>(q.size(2));
        const uint32_t shape_v = static_cast<uint32_t>(v.size(2));

        uint32_t state_size = batch_size;
        if (store_step_state) {
            state_size = total_seq_len;
        }
        // Get kernel configuration
        GDNConfig gdn_config = get_recurrent_config(shape_k, shape_v, num_v_heads, num_k_heads, batch_size);
        // Create TMA descriptors
        // Q: (total_seq_len, num_k_heads, shape_k) - load 1D vectors of shape_k
        CUtensorMap q_tensor_map = make_tma_2d_desc(q, shape_k, num_k_heads * total_seq_len,
            q.stride(1), shape_k, 1, 0, 0);
        // K: (total_seq_len, num_k_heads, shape_k)
        CUtensorMap k_tensor_map = make_tma_2d_desc(k, shape_k, num_k_heads * total_seq_len,
            k.stride(1), shape_k, 1, 0, ti_align(shape_k * 2, 64));
        // V: (total_seq_len, num_v_heads, shape_v) - load 1D vectors of block_v
        CUtensorMap v_tensor_map = make_tma_2d_desc(v, shape_v, num_v_heads * total_seq_len,
            v.stride(1), gdn_config.block_v, 1, 0, ti_align(gdn_config.block_v * 2, 64));
        // State: (batch, num_v_heads, shape_v, shape_k) - load 2D blocks, no swizzle or (total_tokens, num-v_heads, shape_v, shape_k)
        CUtensorMap state_tensor_map = make_tma_4d_desc(state, shape_k, shape_v, num_v_heads, batch_size,
            state.stride(-2), state.stride(-3), state.stride(-4) ,shape_k, gdn_config.block_v, 1,  1, 0, ti_align(shape_k * 2, 64));
        // Step State: (batch, num_v_heads, shape_v, shape_k) - load 2D blocks, no swizzle
        CUtensorMap final_state_tensor_map = make_tma_4d_desc(final_state, shape_k, shape_v, num_v_heads, state_size,
            final_state.stride(-2), final_state.stride(-3), final_state.stride(-4), shape_k, gdn_config.block_v, 1,  1, 0, ti_align(shape_k * 2, 64));
        // Launch configuration
        LaunchConfig launch_config;
        launch_config.blockDim = dim3(gdn_config.num_math_threads + gdn_config.num_tma_threads, 1, 1);
        launch_config.gridDim = dim3(gdn_config.num_blocks, 1, 1);
        launch_config.stream = stream;
        launch_config.smem_size = static_cast<int>(gdn_config.smem_size);
        launch_config.num_multicast = 1;

        // cu_seqlens is already on device as a tensor
        int* d_cu_seqlens = cu_seqlens_tensor.get_data<int>();

        // Build Args
        SM90_BF16_GDN_Recurrent_Runtime::Args args;
        args.shape_k = shape_k;
        args.shape_v = shape_v;
        args.num_v_heads = num_v_heads;
        args.num_k_heads = num_k_heads;
        args.block_v = gdn_config.block_v;
        args.num_blocks = gdn_config.num_blocks;
        args.gdn_type = GDNType::Recurrent;
        args.num_tma_threads = gdn_config.num_tma_threads;
        args.num_math_threads = gdn_config.num_math_threads;
        args.seq_len = 0; // varlen doesn't use fixed seq_len
        args.is_var_len = true;
        args.is_initial_state = is_initial_state;
        args.is_qk_norm = is_qk_norm;
        args.store_step_state = store_step_state;
        args.use_gate = gate.has_value();
        args.q_tensor_map = q_tensor_map;
        args.k_tensor_map = k_tensor_map;
        args.v_tensor_map = v_tensor_map;
        args.state_tensor_map = state_tensor_map;
        args.final_state_tensor_map = final_state_tensor_map;
        args.out = out.get_data<__nv_bfloat16>();
        args.beta = beta.get_data<__nv_bfloat16>();
        args.gate = gate.has_value() ? gate->get_data<__nv_bfloat16>() : nullptr;
        args.num_accepted_tokens = num_accepted_tokens.has_value() ? num_accepted_tokens->get_data<int>() : nullptr;
        args.batch_size = static_cast<int>(batch_size);
        args.cu_seqlens = d_cu_seqlens;
        args.compiled_dims = compiled_dims;
        args.launch_config = launch_config;

        // Generate, build, and launch
        const std::string code = LaunchRuntime<SM90_BF16_GDN_Recurrent_Runtime>::generate(args);
        std::shared_ptr<KernelRuntime> runtime = compiler->build("sm90_bf16_gdn_recurrent_varlen", code);
        LaunchRuntime<SM90_BF16_GDN_Recurrent_Runtime>::launch(runtime, args);
    }
    else {
        // Fixed length: tensors are (batch, seq_len, num_heads, head_dim)
        HOST_ASSERT(q.ndim == 4 && k.ndim == 4 && v.ndim == 4,
            "Fixed length expects 4D tensors (batch, seq, heads, dim)");
        HOST_ASSERT(state.ndim == 4, "State should be 4D (batch, heads, k_dim, v_dim)");

        const uint32_t batch_size = static_cast<uint32_t>(q.size(0));
        const uint32_t seq_len = static_cast<uint32_t>(q.size(1));
        const uint32_t num_k_heads = static_cast<uint32_t>(q.size(2));
        const uint32_t num_v_heads = static_cast<uint32_t>(v.size(2));
        const uint32_t shape_k = static_cast<uint32_t>(q.size(3));
        const uint32_t shape_v = static_cast<uint32_t>(v.size(3));

        const uint32_t total_seq_len = batch_size * seq_len;
        uint32_t state_size = batch_size;
        if (store_step_state) {
            state_size = total_seq_len;
        }
        // Get kernel configuration

        GDNConfig gdn_config = get_recurrent_config(shape_k, shape_v, num_v_heads, num_k_heads, batch_size);

        // Create TMA descriptors - reshape 4D to 3D view for TMA
        // Q: viewed as (batch*seq, num_k_heads, shape_k)
        CUtensorMap q_tensor_map = make_tma_2d_desc(q, shape_k, num_k_heads * total_seq_len,
            q.stride(2), shape_k, 1, 0, 0);
        // K: (total_seq_len, num_k_heads, shape_k)
        CUtensorMap k_tensor_map = make_tma_2d_desc(k, shape_k, num_k_heads * total_seq_len,
            k.stride(2), shape_k, 1, 0, ti_align(shape_k * 2, 64));
        // V: (total_seq_len, num_v_heads, shape_v) - load 1D vectors of block_v
        CUtensorMap v_tensor_map = make_tma_2d_desc(v, shape_v, num_v_heads * total_seq_len,
            v.stride(2), gdn_config.block_v, 1, 0, ti_align(gdn_config.block_v * 2, 64));
        // State: (batch, num_v_heads, shape_v, shape_k) - load 2D blocks, no swizzle
        CUtensorMap state_tensor_map = make_tma_4d_desc(state, shape_k, shape_v, num_v_heads, batch_size,
            state.stride(-2), state.stride(-3), state.stride(-4) ,shape_k, gdn_config.block_v, 1,  1, 0, ti_align(shape_k * 2, 64));
        // Step State: (batch, num_v_heads, shape_v, shape_k) - load 2D blocks, no swizzle
        CUtensorMap final_state_tensor_map = make_tma_4d_desc(final_state, shape_k, shape_v, num_v_heads, state_size,
            final_state.stride(-2), final_state.stride(-3), final_state.stride(-4), shape_k, gdn_config.block_v, 1,  1, 0, ti_align(shape_k * 2, 64));


        uint32_t total_work = ti_ceil_div(shape_v, gdn_config.block_v) * num_v_heads * batch_size;

        // Verify grid divisibility by cluster
        HOST_ASSERT(gdn_config.num_blocks % gdn_config.num_tma_multicast == 0,
            "Grid dimension must be divisible by cluster dimension!");
        
        // Launch configuration
        LaunchConfig launch_config;
        launch_config.blockDim = dim3(gdn_config.num_math_threads + gdn_config.num_tma_threads, 1, 1);
        launch_config.gridDim = dim3(gdn_config.num_blocks, 1, 1);
        launch_config.stream = stream;
        launch_config.smem_size = static_cast<int>(gdn_config.smem_size);
        launch_config.num_multicast = 1;

        // Build Args
        SM90_BF16_GDN_Recurrent_Runtime::Args args;
        args.shape_k = shape_k;
        args.shape_v = shape_v;
        args.num_v_heads = num_v_heads;
        args.num_k_heads = num_k_heads;
        args.block_v = gdn_config.block_v;
        args.num_blocks = gdn_config.num_blocks;
        args.gdn_type = GDNType::Recurrent;
        args.num_tma_threads = gdn_config.num_tma_threads;
        args.num_math_threads = gdn_config.num_math_threads;
        args.seq_len = seq_len;
        args.is_var_len = false;
        args.is_initial_state = is_initial_state;
        args.is_qk_norm = is_qk_norm;
        args.store_step_state = store_step_state;
        args.use_gate = gate.has_value();
        args.q_tensor_map = q_tensor_map;
        args.k_tensor_map = k_tensor_map;
        args.v_tensor_map = v_tensor_map;
        args.state_tensor_map = state_tensor_map;
        args.final_state_tensor_map = final_state_tensor_map;
        args.out = out.get_data<__nv_bfloat16>();
        args.beta = beta.get_data<__nv_bfloat16>();
        args.gate = gate.has_value() ? gate->get_data<__nv_bfloat16>() : nullptr;
        args.num_accepted_tokens = num_accepted_tokens.has_value() ? num_accepted_tokens->get_data<int>() : nullptr;
        args.batch_size = static_cast<int>(batch_size);
        args.cu_seqlens = nullptr;
        args.compiled_dims = compiled_dims;
        args.launch_config = launch_config;

        // Generate, build, and launch
        const std::string code = LaunchRuntime<SM90_BF16_GDN_Recurrent_Runtime>::generate(args);
        std::shared_ptr<KernelRuntime> runtime = compiler->build("sm90_bf16_gdn_recurrent_padded", code);
        LaunchRuntime<SM90_BF16_GDN_Recurrent_Runtime>::launch(runtime, args);
    }
}
