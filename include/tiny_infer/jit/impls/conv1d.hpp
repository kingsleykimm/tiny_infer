#pragma once

#include <tiny_infer/utils/format.hpp>
#include <tiny_infer/utils/device.hpp>
#include <tiny_infer/jit/runtime.hpp>
#include <tiny_infer/jit/compiler.hpp>
#include <tiny_infer/jit/utils/common.hpp>
#include <tiny_infer/utils/tensor.h>
#include <tiny_infer/jit/utils/heuristics.hpp>
#include <tiny_infer/jit/utils/culib.hpp>
#include <tiny_infer/kernels/conv1d.cuh>

// ============================================================================
// Channellast Forward Runtime (Normal, non-varlen)
// ============================================================================

class Conv1d_Channellast_Fwd_Runtime : public LaunchRuntime<Conv1d_Channellast_Fwd_Runtime> {
public:
    struct Args {
        void *x_ptr;
        void *weight_ptr;
        void *bias_ptr;
        void *out_ptr;
        void *initial_states_ptr;
        void *final_states_ptr;
        int *seq_idx_ptr;

        uint32_t batch;
        uint32_t dim;
        uint32_t seqlen;
        uint32_t width;

        uint32_t x_batch_stride;
        uint32_t x_c_stride;
        uint32_t x_l_stride;

        uint32_t weight_c_stride;
        uint32_t weight_width_stride;

        uint32_t out_batch_stride;
        uint32_t out_c_stride;
        uint32_t out_l_stride;

        uint32_t initial_states_batch_stride;
        uint32_t initial_states_l_stride;

        uint32_t final_states_batch_stride;
        uint32_t final_states_l_stride;

        bool silu_activation;
        bool has_seq_idx;

        // JIT compilation parameters
        int kNThreads;
        int kWidth;
        std::string input_dtype;
        std::string weight_dtype;

        LaunchConfig launch_config;
    };

    static std::string generate_impl(const Args& args) {
        return fmt::format(R"(
#include <tiny_infer/kernels/conv1d.cuh>

using namespace tiny_infer::kernels::conv1d_impl;
static void __instantiate_kernel() {{
    using Ktraits = Causal_conv1d_channellast_fwd_kernel_traits<{}, {}, 64, true, {}, {}>;
    auto kernel_ptr = reinterpret_cast<void *>(&causal_conv1d_channellast_fwd_kernel<Ktraits, {}>);
}}
)",
            args.kNThreads, args.kWidth, args.input_dtype, args.weight_dtype,
            args.has_seq_idx ? "true" : "false");
    }

    static void launch_impl(KernelHandle& kernel, const LaunchConfigHandle& launch_config, const Args& args) {
        tiny_infer::kernels::conv1d_impl::Conv1dParamsBase params = {};
        params.x_ptr = args.x_ptr;
        params.weight_ptr = args.weight_ptr;
        params.bias_ptr = args.bias_ptr;
        params.out_ptr = args.out_ptr;
        params.initial_states_ptr = args.initial_states_ptr;
        params.final_states_ptr = args.final_states_ptr;
        params.seq_idx_ptr = args.seq_idx_ptr;
        params.conv_state_ptr = nullptr;
        params.conv_state_indices_ptr = nullptr;
        params.cache_seqlens = nullptr;

        params.batch = args.batch;
        params.dim = args.dim;
        params.seqlen = args.seqlen;
        params.width = args.width;

        // Populate stride fields (must match template parameters!)
        params.x_batch_stride = args.x_batch_stride;
        params.x_c_stride = args.x_c_stride;
        params.x_l_stride = args.x_l_stride;
        params.weight_c_stride = args.weight_c_stride;
        params.weight_width_stride = args.weight_width_stride;
        params.out_batch_stride = args.out_batch_stride;
        params.out_c_stride = args.out_c_stride;
        params.out_l_stride = args.out_l_stride;
        params.initial_states_batch_stride = args.initial_states_batch_stride;
        params.initial_states_l_stride = args.initial_states_l_stride;
        params.final_states_batch_stride = args.final_states_batch_stride;
        params.final_states_l_stride = args.final_states_l_stride;
        params.silu_activation = args.silu_activation;

        CUDA_CHECK(launch_kernel(kernel, launch_config, params));
    }
};

// ============================================================================
// Varlen Forward Runtime
// ============================================================================

class Conv1d_Varlen_Fwd_Runtime : public LaunchRuntime<Conv1d_Varlen_Fwd_Runtime> {
public:
    struct Args {
        void *x_ptr;
        void *weight_ptr;
        void *bias_ptr;
        void *out_ptr;
        void *initial_states_ptr;
        void *final_states_ptr;

        int *cu_seqlens;
        int *chunk_indices;
        int *chunk_offsets;

        uint32_t total_tokens;
        uint32_t num_seqs;
        uint32_t dim;
        uint32_t width;

        uint32_t weight_c_stride;
        uint32_t weight_width_stride;

        uint32_t states_seq_stride;
        uint32_t states_l_stride;

        bool silu_activation;

        // JIT compilation parameters
        int kNThreads;
        int kWidth;
        std::string input_dtype;
        std::string weight_dtype;
        int total_L_chunks;

        LaunchConfig launch_config;
    };

    static std::string generate_impl(const Args& args) {
        return fmt::format(R"(
#include <tiny_infer/kernels/conv1d.cuh>

static void __instantiate_kernel() {{
    using Ktraits = Causal_conv1d_channellast_fwd_kernel_traits<{}, {}, 64, true, {}, {}>;
    auto kernel_ptr = reinterpret_cast<void *>(&causal_conv1d_varlen_fwd_kernel<Ktraits>);
}}
)",
            args.kNThreads, args.kWidth, args.input_dtype, args.weight_dtype);
    }

    static void launch_impl(KernelHandle& kernel, const LaunchConfigHandle& launch_config, const Args& args) {
        tiny_infer::kernels::conv1d_impl::Conv1dVarlenParams params = {};
        params.x_ptr = args.x_ptr;
        params.weight_ptr = args.weight_ptr;
        params.bias_ptr = args.bias_ptr;
        params.out_ptr = args.out_ptr;
        params.initial_states_ptr = args.initial_states_ptr;
        params.final_states_ptr = args.final_states_ptr;
        params.cu_seqlens = args.cu_seqlens;
        params.chunk_indices = args.chunk_indices;
        params.chunk_offsets = args.chunk_offsets;

        params.total_tokens = args.total_tokens;
        params.num_seqs = args.num_seqs;
        params.dim = args.dim;
        params.width = args.width;

        // Populate stride fields
        params.weight_c_stride = args.weight_c_stride;
        params.weight_width_stride = args.weight_width_stride;
        params.states_seq_stride = args.states_seq_stride;
        params.states_l_stride = args.states_l_stride;
        params.silu_activation = args.silu_activation;

        CUDA_CHECK(launch_kernel(kernel, launch_config, params));
    }
};

// ============================================================================
// Update Kernel Runtime
// ============================================================================

class Conv1d_Update_Runtime : public LaunchRuntime<Conv1d_Update_Runtime> {
public:
    struct Args {
        void *x_ptr;
        void *conv_state_ptr;
        void *weight_ptr;
        void *bias_ptr;
        void *out_ptr;
        int *conv_state_indices_ptr;
        int *cache_seqlens;
        int *num_accepted_tokens_ptr;
        int *cu_seqlens;

        uint32_t batch;
        uint32_t dim;
        uint32_t seqlen;
        uint32_t width;
        uint32_t conv_state_len;

        uint32_t x_batch_stride;
        uint32_t x_c_stride;
        uint32_t x_l_stride;

        uint32_t conv_state_batch_stride;
        uint32_t conv_state_c_stride;
        uint32_t conv_state_l_stride;

        uint32_t weight_c_stride;
        uint32_t weight_width_stride;

        uint32_t out_batch_stride;
        uint32_t out_c_stride;
        uint32_t out_l_stride;

        bool silu_activation;
        bool is_circular_buffer;
        bool is_spec_decoding;
        bool is_varlen;

        // JIT compilation parameters
        int kNThreads;
        int kWidth;
        std::string input_dtype;
        std::string weight_dtype;

        LaunchConfig launch_config;
    };

    static std::string generate_impl(const Args& args) {
        return fmt::format(R"(
#include <tiny_infer/kernels/conv1d.cuh>

static void __instantiate_kernel() {{
    using Ktraits = Causal_conv1d_update_kernel_traits<{}, {}, {}, {}>;
    auto kernel_ptr = reinterpret_cast<void *>(&causal_conv1d_update_kernel<Ktraits, {}, {}>);
}}
)",
            args.kNThreads, args.kWidth, args.input_dtype, args.weight_dtype,
            args.is_circular_buffer ? 1 : 0, args.is_spec_decoding ? 1 : 0);
    }

    static void launch_impl(KernelHandle& kernel, const LaunchConfigHandle& launch_config, const Args& args) {
        tiny_infer::kernels::conv1d_impl::Conv1dParamsBase params = {};
        params.x_ptr = args.x_ptr;
        params.conv_state_ptr = args.conv_state_ptr;
        params.weight_ptr = args.weight_ptr;
        params.bias_ptr = args.bias_ptr;
        params.out_ptr = args.out_ptr;
        params.conv_state_indices_ptr = args.conv_state_indices_ptr;
        params.cache_seqlens = args.cache_seqlens;
        params.initial_states_ptr = nullptr;
        params.final_states_ptr = nullptr;
        params.seq_idx_ptr = nullptr;
        params.num_accepted_tokens_ptr = args.num_accepted_tokens_ptr;
        params.cu_seqlens = args.cu_seqlens;

        params.batch = args.batch;
        params.dim = args.dim;
        params.seqlen = args.seqlen;
        params.width = args.width;
        params.conv_state_len = args.conv_state_len;

        // Populate stride fields
        params.x_batch_stride = args.x_batch_stride;
        params.x_c_stride = args.x_c_stride;
        params.x_l_stride = args.x_l_stride;
        params.conv_state_batch_stride = args.conv_state_batch_stride;
        params.conv_state_c_stride = args.conv_state_c_stride;
        params.conv_state_l_stride = args.conv_state_l_stride;
        params.weight_c_stride = args.weight_c_stride;
        params.weight_width_stride = args.weight_width_stride;
        params.out_batch_stride = args.out_batch_stride;
        params.out_c_stride = args.out_c_stride;
        params.out_l_stride = args.out_l_stride;
        params.silu_activation = args.silu_activation;

        CUDA_CHECK(launch_kernel(kernel, launch_config, params));
    }
};

// ============================================================================
// Helper function to get dtype string
// ============================================================================

inline std::string get_dtype_string(c10::ScalarType dtype) {
    switch (dtype) {
        case c10::ScalarType::Float: return "float";
        case c10::ScalarType::Half: return "__half";
        case c10::ScalarType::BFloat16: return "__nv_bfloat16";
        default: HOST_ERROR("Unsupported dtype for conv1d");
    }
    return "";
}

// ============================================================================
// API Functions
// ============================================================================

inline at::Tensor causal_conv1d_channellast_fwd_jit(
    at::Tensor &input, 
    at::Tensor &weight,
    std::optional<at::Tensor> &bias,
    std::optional<at::Tensor> &initial_states,
    std::optional<at::Tensor> &final_states,
    std::optional<at::Tensor> &seq_idx, 
    int width,
    bool silu_activation, 
    cudaStream_t stream) 
{
    // Input shape: (batch, seqlen, dim) - channel last
    // Weight shape: (dim, width)
    // Output shape: (batch, seqlen, dim)
    at::Tensor output = custom::empty_like(input);
    HOST_ASSERT(input.dim() == 3, "conv1d.hpp: input must be 3D (batch, seqlen, dim)");
    HOST_ASSERT(weight.dim() == 2, "conv1d.hpp: weight must be 2D (dim, width)");
    HOST_ASSERT(width >= 2 && width <= 4, "conv1d.hpp: width must be 2, 3, or 4");

    const bool has_seq_idx = seq_idx.has_value();
    const int kNThreads = 128;
    constexpr int kChunkSizeL = 64;

    // Calculate grid dimensions
    using Ktraits_temp = tiny_infer::kernels::conv1d_impl::Causal_conv1d_channellast_fwd_kernel_traits<128, 2, 64, true, float, float>;
    constexpr int kChunkSizeC = Ktraits_temp::kNEltsPerRow;
    const int n_chunks_L = (input.size(1) + kChunkSizeL - 1) / kChunkSizeL;
    const int n_chunks_C = (input.size(2) + kChunkSizeC - 1) / kChunkSizeC;

    LaunchConfig launch_config = {
        dim3(kNThreads, 1, 1),
        dim3(input.size(0), n_chunks_L, n_chunks_C),
        stream,
        0,
        1
    };

    // Build Args struct
    Conv1d_Channellast_Fwd_Runtime::Args args;
    args.x_ptr = input.data_ptr();
    args.weight_ptr = weight.data_ptr();
    args.bias_ptr = bias.has_value() ? reinterpret_cast<void*>(bias.value().data_ptr()) : nullptr;
    args.out_ptr = output.data_ptr();
    args.initial_states_ptr = initial_states.has_value() ? reinterpret_cast<void*>(initial_states.value().data_ptr()) : nullptr;
    args.final_states_ptr = final_states.has_value() ? reinterpret_cast<void*>(final_states.value().data_ptr()) : nullptr;
    args.seq_idx_ptr = seq_idx.has_value() ? const_cast<int*>(seq_idx.value().data_ptr<int>()) : nullptr;

    args.batch = input.size(0);
    args.dim = input.size(2);
    args.seqlen = input.size(1);
    args.width = width;

    args.x_batch_stride = input.stride(0);
    args.x_l_stride = input.stride(1);
    args.x_c_stride = input.stride(2);

    args.weight_c_stride = weight.stride(0);
    args.weight_width_stride = weight.stride(1);

    args.out_batch_stride = output.stride(0);
    args.out_l_stride = output.stride(1);
    args.out_c_stride = output.stride(2);

    args.initial_states_batch_stride = initial_states.has_value() ? initial_states.value().stride(0) : 0;
    args.initial_states_l_stride = initial_states.has_value() ? initial_states.value().stride(1) : 0;
    args.final_states_batch_stride = final_states.has_value() ? final_states.value().stride(0) : 0;
    args.final_states_l_stride = final_states.has_value() ? final_states.value().stride(1) : 0;

    args.silu_activation = silu_activation;
    args.has_seq_idx = has_seq_idx;
    args.kNThreads = kNThreads;
    args.kWidth = width;
    args.input_dtype = get_dtype_string(dtype_of(input));
    args.weight_dtype = get_dtype_string(dtype_of(weight));
    args.launch_config = launch_config;

    // Generate, build, and launch kernel
    const std::string kernel_name = fmt::format("conv1d_channellast_fwd_w{}_{}_{}_seq{}", 
        width, args.input_dtype, args.weight_dtype, has_seq_idx ? "1" : "0");
    const std::string code = LaunchRuntime<Conv1d_Channellast_Fwd_Runtime>::generate(args);
    std::shared_ptr<KernelRuntime> runtime = compiler->build(kernel_name, code);
    LaunchRuntime<Conv1d_Channellast_Fwd_Runtime>::launch(runtime, args);

    return output;
}

inline at::Tensor causal_conv1d_varlen_fwd_jit(
    at::Tensor &input,  // (total_tokens, dim) - packed
    at::Tensor &weight, // (dim, width)
    std::optional<at::Tensor> &bias,
    at::Tensor &cu_seqlens,                    // (num_seqs + 1,) int32
    std::optional<at::Tensor> &initial_states, // (num_seqs, width-1, dim) or nullopt
    std::optional<at::Tensor> &final_states,   // (num_seqs, width-1, dim) or nullopt
    int width, 
    bool silu_activation, 
    cudaStream_t stream) 
{
    // Varlen conv1d for packed sequences
    at::Tensor output = custom::empty_like(input);

    HOST_ASSERT(input.dim() == 2, "conv1d.hpp: varlen input must be 2D (total_tokens, dim)");
    HOST_ASSERT(weight.dim() == 2, "conv1d.hpp: weight must be 2D (dim, width)");
    HOST_ASSERT(cu_seqlens.dim() == 1, "conv1d.hpp: cu_seqlens must be 1D (num_seqs + 1)");
    HOST_ASSERT(dtype_of(cu_seqlens) == c10::ScalarType::Int, "conv1d.hpp: cu_seqlens must be INT32");
    HOST_ASSERT(width >= 2 && width <= 4, "conv1d.hpp: width must be 2, 3, or 4");

    const uint32_t total_tokens = input.size(0);
    const uint32_t dim = input.size(1);
    const uint32_t num_seqs = cu_seqlens.size(0) - 1;
    constexpr int kChunkSizeL = 64;
    const int kNThreads = 128;

    // Copy cu_seqlens to host to compute chunk mapping
    std::vector<int> h_cu_seqlens(num_seqs + 1);
    CUDA_CHECK(cudaMemcpyAsync(h_cu_seqlens.data(), cu_seqlens.data_ptr(), (num_seqs + 1) * sizeof(int), 
                              cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    // Count total chunks and build mapping
    int total_L_chunks = 0;
    for (uint32_t i = 0; i < num_seqs; ++i) {
        int seq_len = h_cu_seqlens[i + 1] - h_cu_seqlens[i];
        total_L_chunks += (seq_len + kChunkSizeL - 1) / kChunkSizeL;
    }

    // Build chunk_indices and chunk_offsets
    std::vector<int> h_chunk_indices(total_L_chunks);
    std::vector<int> h_chunk_offsets(total_L_chunks);

    int chunk_idx = 0;
    for (uint32_t seq_id = 0; seq_id < num_seqs; ++seq_id) {
        int seq_len = h_cu_seqlens[seq_id + 1] - h_cu_seqlens[seq_id];
        int num_chunks_for_seq = (seq_len + kChunkSizeL - 1) / kChunkSizeL;
        for (int c = 0; c < num_chunks_for_seq; ++c) {
            h_chunk_indices[chunk_idx] = seq_id;
            h_chunk_offsets[chunk_idx] = c * kChunkSizeL;
            ++chunk_idx;
        }
    }

    // Allocate and copy chunk mapping to device
    int *d_chunk_indices = nullptr;
    int *d_chunk_offsets = nullptr;
    CUDA_CHECK(cudaMallocAsync(&d_chunk_indices, total_L_chunks * sizeof(int), stream));
    CUDA_CHECK(cudaMallocAsync(&d_chunk_offsets, total_L_chunks * sizeof(int), stream));
    CUDA_CHECK(cudaMemcpyAsync(d_chunk_indices, h_chunk_indices.data(), 
                              total_L_chunks * sizeof(int), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_chunk_offsets, h_chunk_offsets.data(), 
                              total_L_chunks * sizeof(int), cudaMemcpyHostToDevice, stream));

    // Calculate grid dimensions
    using Ktraits_temp = tiny_infer::kernels::conv1d_impl::Causal_conv1d_channellast_fwd_kernel_traits<128, 2, 64, true, float, float>;
    constexpr int kChunkSizeC = Ktraits_temp::kNEltsPerRow;
    const int n_chunks_C = (dim + kChunkSizeC - 1) / kChunkSizeC;

    LaunchConfig launch_config = {
        dim3(kNThreads, 1, 1),
        dim3(total_L_chunks, n_chunks_C),
        stream,
        0,
        1
    };

    // Build Args struct
    Conv1d_Varlen_Fwd_Runtime::Args args;
    args.x_ptr = input.data_ptr();
    args.weight_ptr = weight.data_ptr();
    args.bias_ptr = bias.has_value() ? reinterpret_cast<void*>(bias.value().data_ptr()) : nullptr;
    args.out_ptr = output.data_ptr();
    args.initial_states_ptr = initial_states.has_value() ? reinterpret_cast<void*>(initial_states.value().data_ptr()) : nullptr;
    args.final_states_ptr = final_states.has_value() ? reinterpret_cast<void*>(final_states.value().data_ptr()) : nullptr;
    args.cu_seqlens = cu_seqlens.data_ptr<int>();
    args.chunk_indices = d_chunk_indices;
    args.chunk_offsets = d_chunk_offsets;

    args.total_tokens = total_tokens;
    args.num_seqs = num_seqs;
    args.dim = dim;
    args.width = width;

    args.weight_c_stride = weight.stride(0);
    args.weight_width_stride = weight.stride(1);

    if (initial_states.has_value()) {
        args.states_seq_stride = initial_states.value().stride(0);
        args.states_l_stride = initial_states.value().stride(1);
    } else if (final_states.has_value()) {
        args.states_seq_stride = final_states.value().stride(0);
        args.states_l_stride = final_states.value().stride(1);
    } else {
        args.states_seq_stride = 0;
        args.states_l_stride = 0;
    }

    args.silu_activation = silu_activation;
    args.kNThreads = kNThreads;
    args.kWidth = width;
    args.input_dtype = get_dtype_string(dtype_of(input));
    args.weight_dtype = get_dtype_string(dtype_of(weight));
    args.total_L_chunks = total_L_chunks;
    args.launch_config = launch_config;

    // Generate, build, and launch kernel
    const std::string kernel_name = fmt::format("conv1d_varlen_fwd_w{}_{}_{}",
        width, args.input_dtype, args.weight_dtype);
    const std::string code = LaunchRuntime<Conv1d_Varlen_Fwd_Runtime>::generate(args);
    std::shared_ptr<KernelRuntime> runtime = compiler->build(kernel_name, code);
    LaunchRuntime<Conv1d_Varlen_Fwd_Runtime>::launch(runtime, args);

    // Free temporary allocations
    CUDA_CHECK(cudaFreeAsync(d_chunk_indices, stream));
    CUDA_CHECK(cudaFreeAsync(d_chunk_offsets, stream));

    return output;
}

inline void causal_conv1d_update_jit(
    at::Tensor &input, 
    at::Tensor &conv_state, 
    at::Tensor &output,
    at::Tensor &weight,
    std::optional<at::Tensor> &bias,
    std::optional<at::Tensor> &conv_state_indices,
    std::optional<at::Tensor> &cache_seqlens, 
    std::optional<at::Tensor> &num_accepted_tokens,
    std::optional<at::Tensor> & cu_seqlens,
    int width,
    bool silu_activation,
    cudaStream_t stream) 
{
    const bool is_circular_buffer = cache_seqlens.has_value();
    const bool is_spec_decoding = num_accepted_tokens.has_value();
    const bool is_varlen = cu_seqlens.has_value();
    const int kNThreads = 64;

    // Input: (batch, seqlen, dim) channel-last, or (total_tokens, dim) for varlen
    // Conv state: (batch, state_len, dim)
    // Weight: (dim, width)
    // Output: same as input, or (batch, 1, dim) for spec decoding
    if (is_varlen) {
        HOST_ASSERT(input.dim() == 2, "conv1d.hpp: varlen input must be 2D (total_tokens, dim)");
    } else {
        HOST_ASSERT(input.dim() == 3, "conv1d.hpp: input must be 3D (batch, seqlen, dim)");
    }
    HOST_ASSERT(conv_state.dim() == 3, "conv1d.hpp: conv_state must be 3D (batch, state_len, dim)");
    HOST_ASSERT(weight.dim() == 2, "conv1d.hpp: weight must be 2D (dim, width)");
    HOST_ASSERT(width >= 2 && width <= 4, "conv1d.hpp: width must be 2, 3, or 4");


 

    // Build Args struct
    Conv1d_Update_Runtime::Args args;
    args.is_varlen = cu_seqlens.has_value();
    HOST_ASSERT(!is_varlen, "conv1d.hpp : update does not support varlen yet");
    args.cu_seqlens = cu_seqlens.has_value() ? const_cast<int*>(cu_seqlens.value().data_ptr<int>()) : nullptr;
    args.x_ptr = input.data_ptr();
    args.conv_state_ptr = conv_state.data_ptr();
    args.weight_ptr = weight.data_ptr();
    args.bias_ptr = bias.has_value() ? reinterpret_cast<void*>(bias.value().data_ptr<void*>()) : nullptr;
    args.out_ptr = output.data_ptr();
    args.conv_state_indices_ptr = conv_state_indices.has_value() ? const_cast<int*>(conv_state_indices.value().data_ptr<int>()) : nullptr;
    args.cache_seqlens = cache_seqlens.has_value() ? const_cast<int*>(cache_seqlens.value().data_ptr<int>()) : nullptr;
    args.num_accepted_tokens_ptr = num_accepted_tokens.has_value() ? const_cast<int*>(num_accepted_tokens.value().data_ptr<int>()) : nullptr;
    
    args.width = width;
    args.conv_state_len = conv_state.size(1); // channel-last: (batch, state_len, dim)
    
    args.conv_state_batch_stride = conv_state.stride(0);
    args.conv_state_l_stride = conv_state.stride(1);
    args.conv_state_c_stride = conv_state.stride(2);

    args.weight_c_stride = weight.stride(0);
    args.weight_width_stride = weight.stride(1);
    if (args.is_varlen) {
        args.batch = cu_seqlens->size(0) - 1;
        args.dim = input.size(1);
        args.seqlen = 1; // varlen update: 1 token per sequence. even though the input may have multiple tokens, we're only updating one

        args.x_batch_stride = 0;
        args.x_l_stride = input.stride(0);
        args.x_c_stride = input.stride(1);

        args.out_batch_stride = 0;
        args.out_l_stride = output.stride(0);
        args.out_c_stride = output.stride(1);
    }
    else {
        args.batch = input.size(0);
        args.seqlen = is_spec_decoding ? 1 : input.size(1); // spec decoding - same as normal decode, but we're updating the state
        args.dim = input.size(2);

        args.x_batch_stride = input.stride(0);
        args.x_l_stride = input.stride(1);
        args.x_c_stride = input.stride(2);

        args.out_batch_stride = output.stride(0);
        args.out_l_stride = output.stride(1);
        args.out_c_stride = output.stride(2);
    }

    
    LaunchConfig launch_config = {
        dim3(kNThreads, 1, 1),
        dim3(args.batch , (args.dim + kNThreads - 1) / kNThreads),
        stream,
        0,
        1
    };

    args.silu_activation = silu_activation;
    args.is_circular_buffer = is_circular_buffer;
    args.is_spec_decoding = is_spec_decoding;
    args.kNThreads = kNThreads;
    args.kWidth = width;
    args.input_dtype = get_dtype_string(dtype_of(input));
    args.weight_dtype = get_dtype_string(dtype_of(weight));
    args.launch_config = launch_config;

    // Generate, build, and launch kernel
    const std::string kernel_name = fmt::format("conv1d_update_b{}_d{}_s{}_w{}_csl{}_{}_{}_circ{}_spec{}_vl{}",
        args.batch, args.dim, args.seqlen, args.width, args.conv_state_len,
        args.input_dtype, args.weight_dtype, is_circular_buffer ? "1" : "0", is_spec_decoding ? "1" : "0",
        args.is_varlen ? "1" : "0");
    const std::string code = LaunchRuntime<Conv1d_Update_Runtime>::generate(args);
    std::shared_ptr<KernelRuntime> runtime = compiler->build(kernel_name, code);
    LaunchRuntime<Conv1d_Update_Runtime>::launch(runtime, args);

}
