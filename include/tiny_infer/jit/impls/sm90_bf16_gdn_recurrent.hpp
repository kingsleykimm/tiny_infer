
/*

some quick notes - remember that threads must be at least warpgroup-sized for tma loads and stores

remember that the minimum tma payload size is 128 bytes - this should be accounted for when loading any of the QKV
1d vectors which are small and may not fit that requirement - this also plays in tandem with the shared memory size
*/

#pragma once
#include "tiny_infer/jit/utils/sm90_arch.hpp"
#include <fmt/format.h>
#include <cute/tensor.hpp>
#include <tiny_infer/utils/device.hpp>
#include <tiny_infer/jit/runtime.hpp>
#include <tiny_infer/jit/compiler.hpp>
#include <tiny_infer/jit/utils/common.hpp>
#include <tiny_infer/utils/tensor.h>
#include <tiny_infer/jit/utils/heuristics.hpp>
#include <tiny_infer/jit/utils/culib.hpp>

// Heuristic for recurrent GDN kernel configuration
inline GDNConfig get_recurrent_config(
    const uint32_t& shape_k,
    const uint32_t& shape_v,
    const uint32_t& num_v_heads,
    const uint32_t& batch_size,
    const uint32_t& num_sms = SM90Arch::kMaxSMs
) {
    constexpr size_t bf16_size = 2;
    constexpr int smem_capacity = SM90Arch::kMaxSharedMemoryPerBlock;

    // Block V should tile the V dimension - use full shape_v if it fits
    HOST_ASSERT(shape_v >= 64 && shape_v % 64 == 0, "Shape_v doesn't fit minimum TMA load requirements");
    HOST_ASSERT(shape_k >= 64 && shape_k % 64 == 0, "Shape_k doesn't fit minimum TMA load requirements");
    const uint32_t block_v = std::min(shape_v, (uint32_t)64);
    const uint32_t num_blocks = ti_ceil_div(shape_v, block_v);

    // Calculate shared memory requirements matching kernel layout:
    // state: SHAPE_K * BLOCK_V
    // query: SHAPE_K
    // key: SHAPE_K
    // value: BLOCK_V
    // output: BLOCK_V
    // barriers
    const uint32_t smem_hidden_size = ti_align(bf16_size * shape_k * block_v, 128);
    const uint32_t smem_q_size = ti_align(bf16_size * shape_k, 128);
    const uint32_t smem_k_size = ti_align(bf16_size * shape_k, 128);
    const uint32_t smem_v_size = ti_align(bf16_size * block_v, 128);
    const uint32_t smem_o_size = ti_align(bf16_size * block_v, 128);
    const uint32_t smem_barrier_size = ti_align(SM90Arch::get_barrier_size() * 2, 128);

    const uint32_t total_smem_size = smem_hidden_size + smem_q_size + smem_k_size +
                                     smem_v_size + smem_o_size + smem_barrier_size;

    if (total_smem_size > static_cast<uint32_t>(smem_capacity)) {
        std::string msg = "GDN recurrent kernel shared memory exceeds capacity: " +
            std::to_string(total_smem_size) + " > " + std::to_string(smem_capacity);
        HOST_ERROR(msg.c_str());
    }

    // Thread configuration: TMA threads for loading, math threads for compute
    // Math warps should equal BLOCK_V for 1-warp-per-row processing
    const uint32_t num_math_warps = std::min(block_v, (uint32_t)8); // up to 8 warps = 256 threads
    const uint32_t num_math_threads = num_math_warps * 32;
    const uint32_t num_tma_threads = 128; // One wg for TMA

    const uint32_t smem_constrained_blocks = smem_capacity / total_smem_size;
    const uint32_t thread_constrained_num_blocks = SM90Arch::kMaxThreadsPerSM / (num_math_threads + num_tma_threads);
    uint32_t total_blocks = num_blocks * num_v_heads * batch_size;

    const uint32_t per_sm_blocks = std::min(smem_constrained_blocks, thread_constrained_num_blocks);
    const uint32_t total_waves = ti_ceil_div(total_blocks, per_sm_blocks * num_sms);
    uint32_t min_sms = num_sms;
    if (SM90Arch::should_minimize_sms()) {
        if (total_waves == 1) {
            min_sms = cute::min(min_sms, total_blocks / per_sm_blocks);
        }
    }

    GDNConfig config;
    config.gdn_type = GDNType::Recurrent;
    config.block_v = block_v;
    config.block_k = shape_k;  // For recurrent, we use full SHAPE_K
    config.swizzle_state_mode = 0;  // No swizzle for recurrent kernel
    config.num_tma_threads = num_tma_threads;
    config.num_math_threads = num_math_threads;
    config.num_blocks = num_blocks;
    config.swizzle_k_mode = 0;  // Q/K are 1D vectors, no swizzle needed
    config.swizzle_v_mode = 0;  // V is 1D vector, no swizzle needed
    config.swizzle_a_mode = 0;
    config.smem_size = total_smem_size;
    config.num_sms = min_sms;
    config.num_tma_multicast = 1;
    return config;
}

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
            bool is_qk_norm;

            // Runtime arguments (passed to kernel)
            CUtensorMap q_tensor_map;
            CUtensorMap k_tensor_map;
            CUtensorMap v_tensor_map;
            CUtensorMap state_tensor_map;
            __nv_bfloat16* out;
            __nv_bfloat16* beta;
            int batch_size;
            int* cu_seqlens;

            // JIT compile settings
            std::string compiled_dims;
            LaunchConfig launch_config;
        };

        static std::string generate_impl(const Args& args) {
            const std::string code = fmt::format(R"(
#include <tiny_infer/kernels/sm90_bf16_gdn_recurrent.cuh>

static void __instantiate_kernel() {{
    auto kernel_ptr = reinterpret_cast<void *>(&fused_recurrent_gated_delta_rule_bf16<
        {}, {}, {}, {},
        {}, {},
        {}, {}, {},
        {}, {}, {}
    >);
}}
            )",
                get_compiled_dim(args.compiled_dims, 'k', args.shape_k),
                get_compiled_dim(args.compiled_dims, 'v', args.shape_v),
                args.num_v_heads,
                args.num_k_heads,
                args.block_v,
                args.num_blocks,
                args.num_tma_threads,
                args.num_math_threads,
                get_compiled_dim(args.compiled_dims, 't', args.seq_len),
                args.is_var_len ? "true" : "false",
                args.is_initial_state ? "true" : "false",
                args.is_qk_norm ? "true" : "false");
            return code;
        }

        static void launch_impl(KernelHandle& kernel, const LaunchConfigHandle& launch_config, const Args& args) {
            CUDA_CHECK(launch_kernel(kernel, launch_config,
                args.q_tensor_map,
                args.k_tensor_map,
                args.v_tensor_map,
                args.state_tensor_map,
                args.out,
                args.beta,
                args.batch_size,
                static_cast<int>(args.shape_k),
                static_cast<int>(args.shape_v),
                args.cu_seqlens));
        }
};

inline void sm90_bf16_gdn_recurrent(
    custom::Tensor& q,
    custom::Tensor& k,
    custom::Tensor& v,
    custom::Tensor& state,     // [batch, num_v_heads, shape_k, shape_v] hidden state
    custom::Tensor& out,       // [batch, num_v_heads, shape_v] output
    custom::Tensor& beta,
    const std::string& compiled_dims,
    cudaStream_t stream,
    std::vector<int> cu_seqlens = {},
    bool is_initial_state = false,
    bool is_qk_norm = false
) {
    bool is_var_len = cu_seqlens.size() > 0;

    if (is_var_len) {
        // Variable length: tensors are (total_seq_len, num_heads, head_dim)
        HOST_ASSERT(q.ndim == 3 && k.ndim == 3 && v.ndim == 3,
            "Variable length expects 3D tensors (total_seq, heads, dim)");
        HOST_ASSERT(state.ndim == 4, "State should be 4D (batch, heads, v_dim, k_dim)");

        const uint32_t batch_size = static_cast<uint32_t>(cu_seqlens.size() - 1);
        const uint32_t total_seq_len = static_cast<uint32_t>(q.size(0));
        const uint32_t num_k_heads = static_cast<uint32_t>(q.size(1));
        const uint32_t num_v_heads = static_cast<uint32_t>(v.size(1));
        const uint32_t shape_k = static_cast<uint32_t>(q.size(2));
        const uint32_t shape_v = static_cast<uint32_t>(v.size(2));

        // Get kernel configuration
        GDNConfig gdn_config = get_recurrent_config(shape_k, shape_v, num_v_heads, batch_size);

        // Create TMA descriptors
        // Q: (total_seq_len, num_k_heads, shape_k) - load 1D vectors of shape_k
        CUtensorMap q_tensor_map = make_tma_2d_desc(q, shape_k, num_k_heads * total_seq_len,
            q.stride(1), shape_k, 1, 0);
        // K: (total_seq_len, num_k_heads, shape_k)
        CUtensorMap k_tensor_map = make_tma_2d_desc(k, shape_k, num_k_heads * total_seq_len,
            k.stride(1), shape_k, 1, 0);
        // V: (total_seq_len, num_v_heads, shape_v) - load 1D vectors of block_v
        CUtensorMap v_tensor_map = make_tma_2d_desc(v, shape_v, num_v_heads * total_seq_len,
            v.stride(1), gdn_config.block_v, 1, 0);
        // State: (batch, num_v_heads, shape_v, shape_k) - load 2D blocks, no swizzle
        CUtensorMap state_tensor_map = make_tma_2d_desc(state, shape_k, shape_v * num_v_heads * batch_size,
            state.stride(2), shape_k, gdn_config.block_v, 0);

        // Launch configuration
        LaunchConfig launch_config;
        launch_config.blockDim = dim3(gdn_config.num_math_threads + gdn_config.num_tma_threads, 1, 1);
        launch_config.gridDim = dim3(gdn_config.num_blocks, 1, 1);
        launch_config.stream = stream;
        launch_config.smem_size = static_cast<int>(gdn_config.smem_size);
        launch_config.num_multicast = 1;

        // Copy cu_seqlens to device
        int* d_cu_seqlens = nullptr;
        CUDA_CHECK(cudaMallocAsync(&d_cu_seqlens, cu_seqlens.size() * sizeof(int), stream));
        CUDA_CHECK(cudaMemcpyAsync(d_cu_seqlens, cu_seqlens.data(),
            cu_seqlens.size() * sizeof(int), cudaMemcpyHostToDevice, stream));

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
        args.q_tensor_map = q_tensor_map;
        args.k_tensor_map = k_tensor_map;
        args.v_tensor_map = v_tensor_map;
        args.state_tensor_map = state_tensor_map;
        args.out = out.get_data<__nv_bfloat16>();
        args.beta = beta.get_data<__nv_bfloat16>();
        args.batch_size = static_cast<int>(batch_size);
        args.cu_seqlens = d_cu_seqlens;
        args.compiled_dims = compiled_dims;
        args.launch_config = launch_config;

        // Generate, build, and launch
        const std::string code = LaunchRuntime<SM90_BF16_GDN_Recurrent_Runtime>::generate(args);
        std::shared_ptr<KernelRuntime> runtime = compiler->build("sm90_bf16_gdn_recurrent_varlen", code);
        LaunchRuntime<SM90_BF16_GDN_Recurrent_Runtime>::launch(runtime, args);

        CUDA_CHECK(cudaFreeAsync(d_cu_seqlens, stream));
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

        // Get kernel configuration
        GDNConfig gdn_config = get_recurrent_config(shape_k, shape_v, num_v_heads, batch_size);

        // Create TMA descriptors - reshape 4D to 3D view for TMA
        // Q: viewed as (batch*seq, num_k_heads, shape_k)
        CUtensorMap q_tensor_map = make_tma_2d_desc(q, shape_k, num_k_heads * total_seq_len,
            q.stride(1), shape_k, 1, 0);
        // K: (total_seq_len, num_k_heads, shape_k)
        CUtensorMap k_tensor_map = make_tma_2d_desc(k, shape_k, num_k_heads * total_seq_len,
            k.stride(1), shape_k, 1, 0);
        // V: (total_seq_len, num_v_heads, shape_v) - load 1D vectors of block_v
        CUtensorMap v_tensor_map = make_tma_2d_desc(v, shape_v, num_v_heads * total_seq_len,
            v.stride(1), gdn_config.block_v, 1, 0);
        // State: (batch, num_v_heads, shape_v, shape_k) - load 2D blocks, no swizzle
        CUtensorMap state_tensor_map = make_tma_2d_desc(state, shape_k, shape_v * num_v_heads * batch_size,
            state.stride(2), shape_k, gdn_config.block_v, 0);

        // Launch configuration
        LaunchConfig launch_config;
        launch_config.blockDim = dim3(gdn_config.num_math_threads + gdn_config.num_tma_threads, 1, 1);
        launch_config.gridDim = dim3(gdn_config.num_sms, 1, 1);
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
        args.q_tensor_map = q_tensor_map;
        args.k_tensor_map = k_tensor_map;
        args.v_tensor_map = v_tensor_map;
        args.state_tensor_map = state_tensor_map;
        args.out = out.get_data<__nv_bfloat16>();
        args.beta = beta.get_data<__nv_bfloat16>();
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
