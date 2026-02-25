/*
 * GDN Chunked Seq State Passing Testing Harness
 *
 * Tests the sm90_bf16_chunked_seq_state_update kernel which performs the
 * recurrent state update for the chunked GDN algorithm.
 *
 * The kernel computes per chunk:
 *   U_i -= W_i @ S_i^T
 *   S_{i+1} = S_i + U_i^T @ K_i
 *
 * Where:
 *   K_i: (chunk_size, shape_k) - keys for chunk i
 *   U_i: (chunk_size, shape_v) - transformed values (modified in place)
 *   W_i: (chunk_size, shape_k) - transformed keys
 *   S_i: (shape_v, shape_k) - recurrent state
 *
 * Tests both:
 * - Variable length (varlen) mode: 3D tensors (total_tokens, num_heads, head_dim)
 * - Padded (fixed length) mode: 4D tensors (batch, seq_len, num_heads, head_dim)
 *
 * Usage:
 *   ./test_gdn_seq_state_passing [--mode <varlen|padded|all>] [--verbose]
 */

#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include <c10/core/ScalarType.h>
#include <c10/core/TensorOptions.h>
#include <torch/torch.h>

#include "test_utils.h"
#include "tiny_infer/jit/api.hpp"
#include <tiny_infer/jit/compiler.hpp>
#include <tiny_infer/jit/impls/sm90_bf16_chunked_seq_state.hpp>
#include <tiny_infer/utils/dtype.h>
#include <tiny_infer/utils/tensor.h>
#include <tiny_infer/utils/utils.h>

using test_utils::check_tensor_close;
using test_utils::from_torch_tensor;
using test_utils::shape_to_string;

// Test configuration for different shapes
struct StatePassingTestShape {
    int64_t batch_size;
    int64_t seq_len;        // Can be non-multiple of chunk_size (handles partial chunks)
    int64_t num_k_heads;
    int64_t num_v_heads;
    int64_t shape_k;        // Key head dimension
    int64_t shape_v;        // Value head dimension
    int64_t chunk_size;     // Typically 64
    const char* description;
};

// Test shapes covering various configurations
static const std::vector<StatePassingTestShape> test_shapes = {
    // Small shapes for quick testing
    {2, 320, 4, 8, 128, 128, 64, "Small (B=2, T=64, KH=4, VH=8, K=128, V=128, C=64)"},
    // {1, 128, 4, 8, 128, 128, 64, "Single batch (B=1, T=64, KH=4, VH=8, K=128, V=128, C=64)"},

    // Multiple chunks
    {1, 128, 4, 16, 128, 128, 64, "2 chunks (B=1, T=128, KH=4, VH=16, K=128, V=128, C=64)"},
    {2, 128, 8, 16, 128, 128, 64, "2 chunks batch (B=2, T=128, KH=8, VH=16, K=128, V=128, C=64)"},

    // Larger sequences
    {1, 256, 4, 16, 128, 128, 64, "4 chunks (B=1, T=256, KH=4, VH=16, K=128, V=128, C=64)"},
    {2, 256, 8, 16, 128, 128, 64, "4 chunks batch (B=2, T=256, KH=8, VH=16, K=128, V=128, C=64)"},

    // Partial chunks (seq_len not multiple of chunk_size)
    {1, 100, 4, 8, 128, 128, 64, "Partial chunk (B=1, T=100, KH=4, VH=8, K=128, V=128, C=64)"},
    {2, 150, 4, 8, 128, 128, 64, "Partial chunks (B=2, T=150, KH=4, VH=8, K=128, V=128, C=64)"},
    {2, 250, 4, 8, 128, 128, 64, "Partial chunks (B=2, T=250, KH=4, VH=8, K=128, V=128, C=64)"},

    // very large batch size (multiple scheduler iterations)
    {256, 128, 8, 16, 128, 128, 64, "Large batch (B=256, T=128, KH=8, VH=16, K=128, V=128, C=64)"},
    // GQA configurations (num_k_heads != num_v_heads)
    {1, 128, 4, 16, 128, 128, 64, "GQA 4:1 (B=1, T=128, KH=4, VH=16, K=128, V=128, C=64)"},
    {2, 192, 8, 32, 128, 128, 64, "GQA 4:1 larger (B=2, T=192, KH=8, VH=32, K=128, V=128, C=64)"},
};

struct TestConfig {
    bool test_varlen = true;
    bool test_padded = true;
    bool test_initial_state = false;
    bool output_final_state = true;  // Test final state output
    bool use_gate = false;           // Test gating functionality
    bool verbose = false;
    float atol = 0.01f;   // Absolute tolerance - allows for bf16 precision loss at larger magnitudes
    float rtol = 0.01f;  // 2% relative tolerance
};

void print_usage(const char* program_name) {
    std::cout << "GDN Chunked Seq State Passing Testing Harness\n\n";
    std::cout << "Usage: " << program_name << " [options]\n\n";
    std::cout << "Options:\n";
    std::cout << "  --mode <varlen|padded|all>  Test mode (default: all)\n";
    std::cout << "  --gate                       Enable gating tests\n";
    std::cout << "  --verbose                    Print detailed output\n";
    std::cout << "  --atol <tol>                Absolute tolerance (default: 1.0)\n";
    std::cout << "  --rtol <tol>                Relative tolerance (default: 0.02)\n";
    std::cout << "  --initial-state              Test initial state\n";
    std::cout << "  --help                      Show this help message\n";
}

bool parse_args(int argc, char** argv, TestConfig& config) {
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];

        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return false;
        } else if (arg == "--mode" && i + 1 < argc) {
            std::string mode = argv[++i];
            if (mode == "varlen") {
                config.test_varlen = true;
                config.test_padded = false;
            } else if (mode == "padded") {
                config.test_varlen = false;
                config.test_padded = true;
            } else if (mode == "all") {
                config.test_varlen = true;
                config.test_padded = true;
            } else {
                std::cerr << "Error: Invalid mode '" << mode << "'\n";
                return false;
            }
        } else if (arg == "--gate") {
            config.use_gate = true;
        } else if (arg == "--verbose") {
            config.verbose = true;
        } else if (arg == "--initial-state") {
            config.test_initial_state = true;
        } else if (arg == "--atol" && i + 1 < argc) {
            config.atol = std::stof(argv[++i]);
        } else if (arg == "--rtol" && i + 1 < argc) {
            config.rtol = std::stof(argv[++i]);
        } else {
            std::cerr << "Error: Unknown argument '" << arg << "'\n";
            print_usage(argv[0]);
            return false;
        }
    }
    return true;
}

// Reference implementation for state passing for a single chunk
// K: (chunk_size, shape_k)
// U: (chunk_size, shape_v) - will be modified in place
// W: (chunk_size, shape_k)
// S: (shape_v, shape_k) - current state (should be float32)
// gate_chunk: optional (actual_chunk_size,) float32 cumsum gate values
// gate_last: gate value at last valid position in chunk
// Returns: updated S (shape_v, shape_k) in float32
torch::Tensor state_passing_chunk_reference(
    const torch::Tensor& K,
    torch::Tensor& U,  // Modified in place (pre-gating value stored)
    const torch::Tensor& W,
    const torch::Tensor& S,  // Should be float32
    const torch::Tensor* gate_chunk = nullptr,
    float gate_last = 0.f
) {
    // Step 1: Update U: U -= W @ S^T
    auto W_St = torch::mm(W, S.t());  // (chunk_size, shape_v)
    auto U_updated = U - W_St;

    // Update U in place with pre-gating value (matches kernel: TMA store happens before gating)
    U.copy_(U_updated.to(U.dtype()));

    if (gate_chunk != nullptr) {
        // Gated path (FLA chunk_delta_h semantics)
        // V row decay: v_new *= exp(g_last - g[row])
        auto gate_decay = torch::exp(gate_last - *gate_chunk).unsqueeze(1);  // (chunk_size, 1)
        auto U_gated = U_updated * gate_decay;
        // State decay: h *= exp(g_last)
        auto S_gated = S * std::exp(gate_last);
        return S_gated + torch::mm(U_gated.t().to(K.dtype()), K);
    } else {
        return S + torch::mm(U_updated.t(), K);
    }
}

// Reference implementation for full sequence state passing (padded mode)
// K: (batch, seq_len, num_k_heads, shape_k)
// U: (batch, seq_len, num_v_heads, shape_v) - modified in place'
// W: (batch, seq_len, num_v_heads, shape_k)
// Returns: state tensor (batch, num_chunks, num_v_heads, shape_v, shape_k)
// Also fills final_state (batch, num_v_heads, shape_v, shape_k) if output_final_state is true
torch::Tensor state_passing_reference_padded(
    const torch::Tensor& K,
    torch::Tensor& U,  // Modified in place
    const torch::Tensor& W,
    torch::Tensor& state,
    torch::Tensor& final_state,  // Output: (batch, num_v_heads, shape_v, shape_k)
    bool output_final_state,
    int64_t chunk_size,
    const torch::Tensor* gate = nullptr  // (batch*seq_len, num_v_heads) float32
) {
    int64_t batch_size = K.size(0);
    int64_t seq_len = K.size(1);
    int64_t num_k_heads = K.size(2);
    int64_t num_v_heads = U.size(2);
    int64_t shape_k = K.size(3);
    int64_t shape_v = U.size(3);
    int64_t num_chunks = (seq_len + chunk_size - 1) / chunk_size;

    torch::Tensor ret_state = torch::empty_like(state);

    // State tensor: (batch, num_chunks, num_v_heads, shape_v, shape_k)
    auto options = U.options();

    for (int64_t b = 0; b < batch_size; b++) {
        for (int64_t h = 0; h < num_v_heads; h++) {
            // Map K head index for GQA (many V heads share fewer K heads)
            int64_t k_head = (h * num_k_heads) / num_v_heads;

            // initialize current state v head and batch index to the appropriate slice
            ret_state[b][0][h].copy_(state[b][0][h]);
            torch::Tensor cur_S = ret_state[b][0][h];
            for (int64_t c = 0; c < num_chunks; c++) {
                int64_t chunk_start = c * chunk_size;
                int64_t chunk_end = std::min(chunk_start + chunk_size, seq_len);
                int64_t actual_end = chunk_start + chunk_size;

                // Extract chunk data as views
                auto K_chunk = K[b].slice(0, chunk_start, chunk_end).select(1, k_head);  // (actual_chunk_size, shape_k)
                auto U_chunk = U[b].slice(0, chunk_start, chunk_end).select(1, h);       // (actual_chunk_size, shape_v)
                auto W_chunk = W[b].slice(0, chunk_start, chunk_end).select(1, h);       // (actual_chunk_size, shape_k)
                
                // Perform state passing for this chunk (modifies U_chunk in place, S stays float32)
                if (gate != nullptr) {
                    int64_t flat_start = b * seq_len + chunk_start;
                    int64_t flat_end = b * seq_len + chunk_end;
                    auto gate_slice = (*gate)[b].slice(0, chunk_start, chunk_end).select(1, h).contiguous();
                    float gate_last_val = gate_slice[-1].item<float>();
                    cur_S = state_passing_chunk_reference(K_chunk, U_chunk, W_chunk, cur_S, &gate_slice, gate_last_val);
                } else {
                    cur_S = state_passing_chunk_reference(K_chunk, U_chunk, W_chunk, cur_S);
                }

                // Store state after this chunk (convert to output dtype)
                if (c < num_chunks - 1) {
                    ret_state[b][c+1][h].copy_(cur_S.to(options.dtype()));
                }

                // If this is the final chunk and we need to output final state
                if (output_final_state && c == num_chunks - 1) {
                    final_state[b][h].copy_(cur_S.to(options.dtype()));
                }
            }
        }
    }
    return ret_state;
}

// Calculate total chunks across all sequences (for matching kernel allocation)
int64_t calculate_total_chunks(const std::vector<int>& cu_seqlens, int64_t chunk_size) {
    int64_t total = 0;
    for (size_t b = 0; b < cu_seqlens.size() - 1; b++) {
        int64_t seq_len = cu_seqlens[b + 1] - cu_seqlens[b];
        total += (seq_len + chunk_size - 1) / chunk_size;
    }
    return total;
}

// Reference implementation for full sequence state passing (varlen mode)
// K: (total_tokens, num_k_heads, shape_k)
// U: (total_tokens, num_v_heads, shape_v) - modified in place
// W: (total_tokens, num_v_heads, shape_k)
// Returns: state tensor (batch, total_chunks, num_v_heads, shape_v, shape_k)
// Also fills final_state (batch, num_v_heads, shape_v, shape_k) if output_final_state is true
// Note: The kernel allocates state with total_chunks as 2nd dim (matching prepare_chunk_indices)
torch::Tensor state_passing_reference_varlen(
    const torch::Tensor& K,
    torch::Tensor& U,  // Modified in place
    const torch::Tensor& W,
    torch::Tensor& S,
    torch::Tensor& final_state,  // Output: (batch, num_v_heads, shape_v, shape_k)
    bool output_final_state,
    int64_t chunk_size,
    const std::vector<int>& cu_seqlens,
    const torch::Tensor* gate = nullptr  // (total_tokens, num_v_heads) float32
) {
    int64_t num_k_heads = K.size(1);
    int64_t num_v_heads = U.size(1);
    int64_t shape_k = K.size(2);
    int64_t shape_v = U.size(2);
    int64_t batch_size = static_cast<int64_t>(cu_seqlens.size() - 1);

    // Calculate total chunks (matching kernel's chunk_indices.size() / 2)
    int64_t total_chunks = calculate_total_chunks(cu_seqlens, chunk_size);

    torch::Tensor ret_state = torch::empty_like(S);
    // State tensor: (batch, total_chunks, num_v_heads, shape_v, shape_k)
    // Note: This matches the kernel's allocation which uses total_chunks as 2nd dim
    auto options = U.options();
    int chunk_offset = 0;
    

    for (int64_t b = 0; b < batch_size; b++) {
        int64_t seq_start = cu_seqlens[b];
        int64_t seq_end = cu_seqlens[b + 1];
        int64_t seq_len = seq_end - seq_start;
        int64_t num_chunks = (seq_len + chunk_size - 1) / chunk_size;
        
        for (int64_t h = 0; h < num_v_heads; h++) {
            // Map K head index for GQA
            int64_t k_head = (h * num_k_heads) / num_v_heads;

            // Initialize state for this batch/head to zeros (float32 for precision)
            ret_state[chunk_offset][h].copy_(S[chunk_offset][h]);
            torch::Tensor cur_S = ret_state[chunk_offset][h];

            for (int64_t c = 0; c < num_chunks; c++) {
                int64_t chunk_start = seq_start + c * chunk_size;
                int64_t chunk_end = std::min(chunk_start + chunk_size, seq_end);
                int64_t actual_end = chunk_start + chunk_size;
                // Extract chunk data as views
                auto K_chunk = K.slice(0, chunk_start, chunk_end).select(1, k_head);  // (actual_chunk_size, shape_k)
                auto U_chunk = U.slice(0, chunk_start, chunk_end).select(1, h);       // (actual_chunk_size, shape_v)
                auto W_chunk = W.slice(0, chunk_start, chunk_end).select(1, h);       // (actual_chunk_size, shape_k)

                // Perform state passing for this chunk (modifies U_chunk in place, S stays float32)
                if (gate != nullptr) {
                    auto gate_slice = gate->slice(0, chunk_start, chunk_end).select(1, h).contiguous();
                    float gate_last_val = gate_slice[-1].item<float>();
                    cur_S = state_passing_chunk_reference(K_chunk, U_chunk, W_chunk, cur_S, &gate_slice, gate_last_val);
                } else {
                    cur_S = state_passing_chunk_reference(K_chunk, U_chunk, W_chunk, cur_S);
                }

                // Store state after this chunk (convert to output dtype)
                if ( c < num_chunks - 1) {
                    ret_state[chunk_offset + c + 1][h].copy_(cur_S.to(options.dtype()));
                }
                
                // If this is the final chunk and we need to output final state
                if (output_final_state && c == num_chunks - 1) {
                    // final_state shape: (batch, num_v_heads, shape_v, shape_k)
                    final_state[b][h].copy_(cur_S.to(options.dtype()));
                }
            }
        }
        chunk_offset += num_chunks;
    }
    return ret_state;
}

// Test padded (fixed length) mode
bool test_padded_mode(const StatePassingTestShape& shape, const TestConfig& config) {
    std::cout << "\n--- Testing Padded Mode: " << shape.description << " ---\n";

    try {
        torch::Device device = torch::kCUDA;
        torch::TensorOptions bf16_opts = torch::TensorOptions().dtype(torch::kBFloat16).device(device);

        cudaStream_t stream;
        CUDA_CHECK(cudaStreamCreate(&stream));

        // Create input tensors - 4D for padded mode: (batch, seq_len, num_heads, head_dim)
        // Scale by 1/sqrt(dim) to ensure numerical stability of the recurrence
        // Without scaling, the spectral radius of W^T @ K >> 1, causing exponential blowup
        float scale_k = 1.0f / std::sqrt(static_cast<float>(shape.shape_k));
        float scale_v = 1.0f / std::sqrt(static_cast<float>(shape.shape_v));
        torch::Tensor K = torch::normal(0, scale_k, {shape.batch_size, shape.seq_len, shape.num_k_heads, shape.shape_k}, std::nullopt, bf16_opts);
        torch::Tensor U = torch::normal(0, scale_v, {shape.batch_size, shape.seq_len, shape.num_v_heads, shape.shape_v}, std::nullopt, bf16_opts);
        torch::Tensor W = torch::normal(0, scale_k, {shape.batch_size, shape.seq_len, shape.num_v_heads, shape.shape_k}, std::nullopt, bf16_opts);
        torch::Tensor ref_state;
        custom::Tensor state_custom;  // Will be allocated by the kernel

        if (config.test_initial_state){
            // Scale initial state similarly to maintain stability
            float state_scale = scale_k * scale_v;
            ref_state = torch::normal(0, state_scale, {shape.batch_size, ti_ceil_div(shape.seq_len, shape.chunk_size), shape.num_v_heads, shape.shape_v, shape.shape_k}, std::nullopt, bf16_opts);
        }
        else {
            ref_state = torch::zeros({shape.batch_size, ti_ceil_div(shape.seq_len, shape.chunk_size), shape.num_v_heads, shape.shape_v, shape.shape_k}, bf16_opts);
        }
        auto ref_state_copy = ref_state.clone();
        state_custom = custom::from_torch_tensor(ref_state_copy);

        // Create final_state tensors for both reference and kernel
        // Shape: (batch_size, num_v_heads, shape_v, shape_k)
        torch::Tensor final_state_ref = torch::zeros({shape.batch_size, shape.num_v_heads, shape.shape_v, shape.shape_k}, bf16_opts);
        torch::Tensor final_state_kernel = torch::zeros({shape.batch_size, shape.num_v_heads, shape.shape_v, shape.shape_k}, bf16_opts);
        custom::Tensor final_state_custom = from_torch_tensor(final_state_kernel);

        // Create gate tensor if gating is enabled
        torch::Tensor gate_tensor;
        custom::Tensor gate_custom;
        std::optional<custom::Tensor> gate_opt;
        if (config.use_gate) {
            auto float_opts = torch::TensorOptions().dtype(torch::kFloat32).device(device);
            gate_tensor = torch::randn({shape.batch_size, shape.seq_len, shape.num_v_heads}, float_opts) * 0.05f;
            gate_custom = from_torch_tensor(gate_tensor);

            custom::Tensor gate_custom_mn = tiny_infer::jit::transpose_to_mn_major(gate_custom, stream, 128);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            gate_opt.emplace(std::move(gate_custom_mn));
        }
        else {
            gate_opt = std::nullopt;
        }

        // Clone U for reference computation (since it will be modified in place)
        torch::Tensor U_ref = U.clone();
        torch::Tensor U_kernel = U.clone();

        if (config.verbose) {
            std::cout << "K shape: " << shape_to_string(K.sizes().vec()) << "\n";
            std::cout << "U shape: " << shape_to_string(U.sizes().vec()) << "\n";
            std::cout << "W shape: " << shape_to_string(W.sizes().vec()) << "\n";
            std::cout << "Final state shape: " << shape_to_string(final_state_ref.sizes().vec()) << "\n";
            if (config.use_gate) {std::cout << "Gate enabled\n";
                std::cout << "Transposed gate shape: " << gate_opt->shape_to_string() << "\n";
            }
        }

        // Compute reference (modifies U_ref in place, fills final_state_ref if output_final_state)
        torch::Tensor intermediate_state = state_passing_reference_padded(
            K, U_ref, W, ref_state, final_state_ref, config.output_final_state, shape.chunk_size,
            config.use_gate ? &gate_tensor : nullptr);

        if (config.verbose) {
            std::cout << "Reference state shape: " << shape_to_string(ref_state.sizes().vec()) << "\n";
        }

        // Create custom tensors for kernel
        custom::Tensor k_custom = from_torch_tensor(K);
        custom::Tensor u_custom = from_torch_tensor(U_kernel);
        custom::Tensor w_custom = from_torch_tensor(W);


        // Run kernel
        printf("Beginning kernel launch : from test file \n");
        auto start = std::chrono::high_resolution_clock::now();
        std::optional<custom::Tensor> cu_seqlens_opt = std::nullopt;  // empty for padded
        sm90_bf16_chunked_seq_state_update(
            k_custom, u_custom, w_custom, state_custom, final_state_custom,
            gate_opt,
            config.test_initial_state,
            config.output_final_state,
            "t",  // compiled_dims
            stream,
            cu_seqlens_opt,
            static_cast<uint32_t>(shape.chunk_size)
        );

        CUDA_CHECK(cudaStreamSynchronize(stream));

        auto end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);

        std::cout << "Kernel execution time: " << duration.count() << " us\n";

        if (config.verbose) {
            std::cout << "Kernel state shape: [" << state_custom.size(0) << ", " 
                      << state_custom.size(1) << ", " << state_custom.size(2) << ", "
                      << state_custom.size(3) << ", " << state_custom.size(4) << "]\n";
        }



        printf("u reference inspection");
        test_utils::inspect_tensor(U_ref, shape.shape_v *  shape.num_v_heads * (shape.seq_len), shape.shape_v * shape.num_v_heads * (shape.seq_len) + 10);
        printf("u custom inspection");
        test_utils::inspect_tensor(u_custom, shape.shape_v * shape.num_v_heads * (shape.seq_len), shape.shape_v * shape.num_v_heads * (shape.seq_len) + 10);
        // Compare state tensors
        std::cout << "Checking State:\n";
        bool state_passed = check_tensor_close<__nv_bfloat16>(intermediate_state, state_custom, config.atol, config.rtol);

        // Compare U tensors
        std::cout << "Checking U (updated):\n";
        bool u_passed = check_tensor_close<__nv_bfloat16>(U_ref, u_custom, config.atol, config.rtol);

        // Compare final state tensors if output_final_state is enabled
        bool final_state_passed = true;
        if (config.output_final_state) {
            std::cout << "Checking Final State:\n";
            final_state_passed = check_tensor_close<__nv_bfloat16>(final_state_ref, final_state_custom, config.atol, config.rtol);
            
            if (config.verbose) {
                std::cout << "\nSample final state values (first 10 elements):\n";
                std::cout << "Reference:\n";
                test_utils::inspect_tensor(final_state_ref, 10);
                std::cout << "Kernel:\n";
                test_utils::inspect_tensor(final_state_custom, 10);
            }
        }

        if (config.verbose) {
            // Inspect some values for debugging
            std::cout << "\nSample state values (first 10 elements):\n";
            std::cout << "Reference:\n";
            test_utils::inspect_tensor(ref_state, 10);
            std::cout << "Kernel:\n";
            test_utils::inspect_tensor(state_custom, 10);

            std::cout << "\nSample U values (first 10 elements):\n";
            std::cout << "Reference:\n";
            test_utils::inspect_tensor(U_ref, 10);
            std::cout << "Kernel:\n";
            test_utils::inspect_tensor(u_custom, 10);
        }

        CUDA_CHECK(cudaStreamDestroy(stream));

        return state_passed && u_passed && final_state_passed;

    } catch (const std::exception& e) {
        std::cerr << "\033[0;31mError: " << e.what() << "\033[0m\n";
        return false;
    }
}

// Varlen-specific test configurations with more batches for proper jagged testing
struct VarlenTestShape {
    int64_t batch_size;         // Number of sequences
    int64_t min_chunks;         // Minimum chunks per sequence
    int64_t max_chunks;         // Maximum chunks per sequence
    int64_t num_k_heads;
    int64_t num_v_heads;
    int64_t shape_k;
    int64_t shape_v;
    int64_t chunk_size;
    const char* description;
};

static const std::vector<VarlenTestShape> varlen_test_shapes = {
    // Highly jagged sequences (full chunks only)
    {2, 2, 6, 4, 8, 128, 128, 64, "Jagged 8 seqs (1-6 chunks each)"},
    {16, 2, 8, 4, 8, 128, 128, 64, "Jagged 16 seqs (1-8 chunks each)"},
    {32, 2, 4, 4, 8, 128, 128, 64, "Many short jagged (32 seqs, 1-4 chunks)"},

    // GQA with jagged
    {8, 2, 5, 8, 16, 128, 128, 64, "GQA 2:1 jagged (8 seqs)"},
    {12, 2, 6, 4, 16, 128, 128, 64, "GQA 4:1 jagged (12 seqs, 2-6 chunks)"},

    // Stress test with many sequences
    {64, 2, 3, 4, 16, 128, 128, 64, "Stress test (64 seqs, 1-3 chunks)"},
};

// Varlen test shapes with partial chunks (seq_len not multiple of chunk_size)
struct VarlenPartialTestShape {
    std::vector<int> seq_lengths;  // Explicit sequence lengths
    int64_t num_k_heads;
    int64_t num_v_heads;
    int64_t shape_k;
    int64_t shape_v;
    int64_t chunk_size;
    const char* description;
};

static const std::vector<VarlenPartialTestShape> varlen_partial_test_shapes = {
    {{100, 64, 150, 80}, 4, 8, 128, 128, 64, "Partial chunks (lengths: 100, 64, 150, 80)"},
    {{33, 64, 97, 128, 45}, 4, 16, 128, 128, 64, "Mixed partial (lengths: 33, 64, 97, 128, 45)"},
    {{70, 130, 200}, 8, 16, 128, 128, 64, "GQA partial (lengths: 70, 130, 200)"},
};

// Test varlen (variable length) mode
bool test_varlen_mode(const VarlenTestShape& shape, const TestConfig& config) {
    std::cout << "\n--- Testing Varlen Mode: " << shape.description << " ---\n";

    try {
        torch::Device device = torch::kCUDA;
        torch::TensorOptions bf16_opts = torch::TensorOptions().dtype(torch::kBFloat16).device(device);

        cudaStream_t stream;
        CUDA_CHECK(cudaStreamCreate(&stream));

        // Generate random, jagged sequence lengths
        std::vector<int> seq_lens(shape.batch_size);
        std::vector<int> cu_seqlens(shape.batch_size + 1);
        cu_seqlens[0] = 0;

        // Use a seeded RNG for reproducibility
        std::mt19937 rng(42);
        std::uniform_int_distribution<int> chunk_dist(
            static_cast<int>(shape.min_chunks),
            static_cast<int>(shape.max_chunks)
        );

        int64_t total_tokens = 0;
        int64_t total_chunks = 0;
        for (int64_t b = 0; b < shape.batch_size; b++) {
            int num_chunks = chunk_dist(rng);
            seq_lens[b] = num_chunks * static_cast<int>(shape.chunk_size);
            total_tokens += seq_lens[b];
            cu_seqlens[b + 1] = static_cast<int>(total_tokens);
            total_chunks += num_chunks;
        }

        if (config.verbose) {
            std::cout << "Sequence lengths: [";
            for (int64_t b = 0; b < std::min(shape.batch_size, (int64_t)10); b++) {
                std::cout << seq_lens[b];
                if (b < std::min(shape.batch_size, (int64_t)10) - 1) std::cout << ", ";
            }
            if (shape.batch_size > 10) std::cout << ", ...";
            std::cout << "]\n";
            std::cout << "Total tokens: " << total_tokens << "\n";
        }

        // Create input tensors - 3D for varlen mode: (total_tokens, num_heads, head_dim)
        // Scale by 1/sqrt(dim) to ensure numerical stability of the recurrence
        float scale_k = 1.0f / std::sqrt(static_cast<float>(shape.shape_k));
        float scale_v = 1.0f / std::sqrt(static_cast<float>(shape.shape_v));
        torch::Tensor K = torch::normal(0, scale_k, {total_tokens, shape.num_k_heads, shape.shape_k}, std::nullopt, bf16_opts);
        torch::Tensor U = torch::normal(0, scale_v, {total_tokens, shape.num_v_heads, shape.shape_v}, std::nullopt, bf16_opts);
        torch::Tensor W = torch::normal(0, scale_k, {total_tokens, shape.num_v_heads, shape.shape_k}, std::nullopt, bf16_opts);
        torch::Tensor ref_state, ref_state_copy;
        custom::Tensor state_custom; 

        if (config.test_initial_state){
            float state_scale = scale_k * scale_v;
            ref_state = torch::normal(0, state_scale, {total_chunks, shape.num_v_heads, shape.shape_v, shape.shape_k}, std::nullopt, bf16_opts);
            ref_state_copy = ref_state.clone();
            state_custom = custom::from_torch_tensor(ref_state_copy);
        }
        else {
            ref_state = torch::zeros({total_chunks, shape.num_v_heads, shape.shape_v, shape.shape_k}, bf16_opts);
            ref_state_copy = ref_state.clone();
            state_custom = custom::from_torch_tensor(ref_state_copy);
        }

        // Create final_state tensors for both reference and kernel
        // Shape: (batch_size, num_v_heads, shape_v, shape_k)
        torch::Tensor final_state_ref = torch::zeros({shape.batch_size, shape.num_v_heads, shape.shape_v, shape.shape_k}, bf16_opts);
        torch::Tensor final_state_kernel = torch::zeros({shape.batch_size, shape.num_v_heads, shape.shape_v, shape.shape_k}, bf16_opts);
        custom::Tensor final_state_custom = from_torch_tensor(final_state_kernel);

        // Create gate tensor if gating is enabled
        torch::Tensor gate_tensor;
        std::optional<custom::Tensor> gate_opt = std::nullopt;
        if (config.use_gate) {
            auto float_opts = torch::TensorOptions().dtype(torch::kFloat32).device(device);
            gate_tensor = torch::randn({total_tokens, shape.num_v_heads}, float_opts) * 0.05;
            custom::Tensor gate_custom = from_torch_tensor(gate_tensor);
            custom::Tensor gate_custom_mn = tiny_infer::jit::transpose_to_mn_major(gate_custom, stream, 128);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            gate_opt.emplace(std::move(gate_custom_mn));
        }

        // Clone U for reference computation (since it will be modified in place)
        torch::Tensor U_ref = U.clone();
        torch::Tensor U_kernel = U.clone();

     
        if (config.verbose) {
            std::cout << "K shape: " << shape_to_string(K.sizes().vec()) << "\n";
            std::cout << "U shape: " << shape_to_string(U.sizes().vec()) << "\n";
            std::cout << "W shape: " << shape_to_string(W.sizes().vec()) << "\n";
            std::cout << "Final state shape: " << shape_to_string(final_state_ref.sizes().vec()) << "\n";
            if (config.use_gate) {std::cout << "Gate enabled\n";
                std::cout << "Transposed gate shape: " << gate_opt->shape_to_string() << "\n";
            }
        }

        // Compute reference (modifies U_ref in place, fills final_state_ref if output_final_state)
        torch::Tensor intermediate_state = state_passing_reference_varlen(
            K, U_ref, W, ref_state, final_state_ref, config.output_final_state, shape.chunk_size, cu_seqlens,
            config.use_gate ? &gate_tensor : nullptr);

        if (config.verbose) {
            int64_t total_chunks_computed = calculate_total_chunks(cu_seqlens, shape.chunk_size);
            std::cout << "Total chunks across all sequences: " << total_chunks_computed << "\n";
            std::cout << "Reference state shape: " << shape_to_string(ref_state.sizes().vec()) << "\n";
        }

        // Create custom tensors for kernel
        custom::Tensor k_custom = from_torch_tensor(K);
        custom::Tensor u_custom = from_torch_tensor(U_kernel);
        custom::Tensor w_custom = from_torch_tensor(W);

        // Run kernel
        auto start = std::chrono::high_resolution_clock::now();

        printf("beginning function call \n");
        // Create cu_seqlens tensor on device
        torch::Tensor cu_seqlens_torch = torch::tensor(cu_seqlens, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
        custom::Tensor cu_seqlens_custom = from_torch_tensor(cu_seqlens_torch);
        std::optional<custom::Tensor> cu_seqlens_opt;
        cu_seqlens_opt.emplace(std::move(cu_seqlens_custom));

        std::optional<custom::Tensor> state_opt;

        sm90_bf16_chunked_seq_state_update(
            k_custom, u_custom, w_custom, state_custom, final_state_custom,
            gate_opt,
            config.test_initial_state,
            config.output_final_state,
            "t",  // compiled_dims for varlen
            stream,
            cu_seqlens_opt,
            static_cast<uint32_t>(shape.chunk_size)
        );

        CUDA_CHECK(cudaStreamSynchronize(stream));

        auto end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);

        std::cout << "Kernel execution time: " << duration.count() << " us\n";

        if (config.verbose) {
            std::cout << "Kernel state shape: " << test_utils::shape_to_string(state_custom.shape) << "\n";
        }

        // Compare state tensors
        std::cout << "Checking State:\n";
        bool state_passed = check_tensor_close<__nv_bfloat16>(intermediate_state, state_custom, config.atol, config.rtol);

        // Compare U tensors
        std::cout << "Checking U (updated):\n";
        bool u_passed = check_tensor_close<__nv_bfloat16>(U_ref, u_custom, config.atol, config.rtol);

        // Compare final state tensors if output_final_state is enabled
        bool final_state_passed = true;
        if (config.output_final_state) {
            std::cout << "Checking Final State:\n";
            final_state_passed = check_tensor_close<__nv_bfloat16>(final_state_ref, final_state_custom, config.atol, config.rtol);
            
            if (config.verbose) {
                std::cout << "\nSample final state values (first 10 elements):\n";
                std::cout << "Reference:\n";
                test_utils::inspect_tensor(final_state_ref, 10);
                std::cout << "Kernel:\n";
                test_utils::inspect_tensor(final_state_custom, 10);
            }
        }

        if (config.verbose) {
            // Inspect some values for debugging
            std::cout << "\nSample state values (first 10 elements):\n";
            std::cout << "Reference:\n";
            test_utils::inspect_tensor(ref_state, 10);
            std::cout << "Kernel:\n";
            test_utils::inspect_tensor(state_custom, 10);

            std::cout << "\nSample U values (first 10 elements):\n";
            std::cout << "Reference:\n";
            test_utils::inspect_tensor(U_ref, 510 * shape.num_v_heads * shape.shape_v, 510 * shape.num_v_heads * shape.shape_v + 10);
            std::cout << "Kernel:\n";
            test_utils::inspect_tensor(u_custom, 510 * shape.num_v_heads * shape.shape_v, 510 * shape.num_v_heads * shape.shape_v + 10);
        }

        CUDA_CHECK(cudaStreamDestroy(stream));

        return state_passed && u_passed && final_state_passed;

    } catch (const std::exception& e) {
        std::cerr << "\033[0;31mError: " << e.what() << "\033[0m\n";
        return false;
    }
}

// Test varlen mode with explicit sequence lengths (including partial chunks)
bool test_varlen_partial_mode(const VarlenPartialTestShape& shape, const TestConfig& config) {
    std::cout << "\n--- Testing Varlen Partial Mode: " << shape.description << " ---\n";

    try {
        torch::Device device = torch::kCUDA;
        torch::TensorOptions bf16_opts = torch::TensorOptions().dtype(torch::kBFloat16).device(device);

        cudaStream_t stream;
        CUDA_CHECK(cudaStreamCreate(&stream));

        // Build cu_seqlens from explicit sequence lengths
        int64_t batch_size = static_cast<int64_t>(shape.seq_lengths.size());
        std::vector<int> cu_seqlens(batch_size + 1);
        cu_seqlens[0] = 0;
        int64_t total_tokens = 0;
        int64_t total_chunks = 0;
        for (int64_t b = 0; b < batch_size; b++) {
            total_tokens += shape.seq_lengths[b];
            cu_seqlens[b + 1] = static_cast<int>(total_tokens);
            total_chunks += ti_ceil_div(shape.seq_lengths[b], shape.chunk_size);
        }

        if (config.verbose) {
            std::cout << "Sequence lengths: [";
            for (size_t b = 0; b < shape.seq_lengths.size(); b++) {
                std::cout << shape.seq_lengths[b];
                if (b < shape.seq_lengths.size() - 1) std::cout << ", ";
            }
            std::cout << "]\n";
            std::cout << "Total tokens: " << total_tokens << "\n";
        }

        // Create input tensors - 3D for varlen mode: (total_tokens, num_heads, head_dim)
        // Scale by 1/sqrt(dim) to ensure numerical stability of the recurrence
        float scale_k = 1.0f / std::sqrt(static_cast<float>(shape.shape_k));
        float scale_v = 1.0f / std::sqrt(static_cast<float>(shape.shape_v));
        torch::Tensor K = torch::normal(0, scale_k, {total_tokens, shape.num_k_heads, shape.shape_k}, std::nullopt, bf16_opts);
        torch::Tensor U = torch::normal(0, scale_v, {total_tokens, shape.num_v_heads, shape.shape_v}, std::nullopt, bf16_opts);
        torch::Tensor W = torch::normal(0, scale_k, {total_tokens, shape.num_v_heads, shape.shape_k}, std::nullopt, bf16_opts);
        torch::Tensor ref_state, ref_state_copy;
        custom::Tensor state_custom;
        if (config.test_initial_state){
            float state_scale = scale_k * scale_v;
            ref_state = torch::normal(0, state_scale, {total_chunks, shape.num_v_heads, shape.shape_v, shape.shape_k}, std::nullopt, bf16_opts);
            ref_state_copy = ref_state.clone();
            state_custom = custom::from_torch_tensor(ref_state_copy);
        }
        else {
            ref_state = torch::zeros({total_chunks, shape.num_v_heads, shape.shape_v, shape.shape_k}, bf16_opts);
            ref_state_copy = ref_state.clone();
            state_custom = custom::from_torch_tensor(ref_state_copy);
        }

        // Create final_state tensors for both reference and kernel
        // Shape: (batch_size, num_v_heads, shape_v, shape_k)
        torch::Tensor final_state_ref = torch::zeros({batch_size, shape.num_v_heads, shape.shape_v, shape.shape_k}, bf16_opts);
        torch::Tensor final_state_kernel = torch::zeros({batch_size, shape.num_v_heads, shape.shape_v, shape.shape_k}, bf16_opts);
        custom::Tensor final_state_custom = from_torch_tensor(final_state_kernel);

        // Create gate tensor if gating is enabled
        torch::Tensor gate_tensor;
        std::optional<custom::Tensor> gate_opt = std::nullopt;
        if (config.use_gate) {
            auto float_opts = torch::TensorOptions().dtype(torch::kFloat32).device(device);
            gate_tensor = torch::randn({total_tokens, shape.num_v_heads}, float_opts) * 0.05f;
            custom::Tensor gate_custom = from_torch_tensor(gate_tensor);
            custom::Tensor gate_custom_mn = tiny_infer::jit::transpose_to_mn_major(gate_custom, stream, 128);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            gate_opt.emplace(std::move(gate_custom_mn));
        }

        // Clone U for reference computation (since it will be modified in place)
        torch::Tensor U_ref = U.clone();
        torch::Tensor U_kernel = U.clone();

        
        if (config.verbose) {
            std::cout << "K shape: " << shape_to_string(K.sizes().vec()) << "\n";
            std::cout << "U shape: " << shape_to_string(U.sizes().vec()) << "\n";
            std::cout << "W shape: " << shape_to_string(W.sizes().vec()) << "\n";
            std::cout << "Final state shape: " << shape_to_string(final_state_ref.sizes().vec()) << "\n";
            if (config.use_gate) {std::cout << "Gate enabled\n";
                std::cout << "Transposed gate shape: " << gate_opt->shape_to_string() << "\n";
            }
        }

        // Compute reference (modifies U_ref in place, fills final_state_ref if output_final_state)
        torch::Tensor intermediate_state = state_passing_reference_varlen(
            K, U_ref, W, ref_state, final_state_ref, config.output_final_state, shape.chunk_size, cu_seqlens,
            config.use_gate ? &gate_tensor : nullptr);

        if (config.verbose) {
            int64_t total_chunks_computed = calculate_total_chunks(cu_seqlens, shape.chunk_size);
            std::cout << "Total chunks across all sequences: " << total_chunks_computed << "\n";
            std::cout << "Reference state shape: " << shape_to_string(ref_state.sizes().vec()) << "\n";
        }

        // Create custom tensors for kernel
        custom::Tensor k_custom = from_torch_tensor(K);
        custom::Tensor u_custom = from_torch_tensor(U_kernel);
        custom::Tensor w_custom = from_torch_tensor(W);

        // Run kernel
        auto start = std::chrono::high_resolution_clock::now();

        // Create cu_seqlens tensor on device
        torch::Tensor cu_seqlens_torch = torch::tensor(cu_seqlens, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
        custom::Tensor cu_seqlens_custom = from_torch_tensor(cu_seqlens_torch);
        std::optional<custom::Tensor> cu_seqlens_opt;
        cu_seqlens_opt.emplace(std::move(cu_seqlens_custom));

        sm90_bf16_chunked_seq_state_update(
            k_custom, u_custom, w_custom, state_custom, final_state_custom,
            gate_opt,
            config.test_initial_state,
            config.output_final_state,
            "",  // compiled_dims for varlen
            stream,
            cu_seqlens_opt,
            static_cast<uint32_t>(shape.chunk_size)
        );

        CUDA_CHECK(cudaStreamSynchronize(stream));

        auto end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);

        std::cout << "Kernel execution time: " << duration.count() << " us\n";

        if (config.verbose) {
            std::cout << "Kernel state shape: [" << test_utils::shape_to_string(state_custom.shape) << "]\n";
        }

        // Compare state tensors
        std::cout << "Checking State:\n";
        bool state_passed = check_tensor_close<__nv_bfloat16>(intermediate_state, state_custom, config.atol, config.rtol);

        // Compare U tensors
        std::cout << "Checking U (updated):\n";
        bool u_passed = check_tensor_close<__nv_bfloat16>(U_ref, u_custom, config.atol, config.rtol);

        // Compare final state tensors if output_final_state is enabled
        bool final_state_passed = true;
        if (config.output_final_state) {
            std::cout << "Checking Final State:\n";
            final_state_passed = check_tensor_close<__nv_bfloat16>(final_state_ref, final_state_custom, config.atol, config.rtol);
            
            if (config.verbose) {
                std::cout << "\nSample final state values (first 10 elements):\n";
                std::cout << "Reference:\n";
                test_utils::inspect_tensor(final_state_ref, 10);
                std::cout << "Kernel:\n";
                test_utils::inspect_tensor(final_state_custom, 10);
            }
        }

        if (config.verbose) {
            // Inspect some values for debugging
            std::cout << "\nSample state values (first 10 elements):\n";
            std::cout << "Reference:\n";
            test_utils::inspect_tensor(ref_state, 10);
            std::cout << "Kernel:\n";
            test_utils::inspect_tensor(state_custom, 10);

            std::cout << "\nSample U values (first 10 elements):\n";
            std::cout << "Reference:\n";
            test_utils::inspect_tensor(U_ref, 10);
            std::cout << "Kernel:\n";
            test_utils::inspect_tensor(u_custom, 10);
        }

        CUDA_CHECK(cudaStreamDestroy(stream));

        return state_passed && u_passed && final_state_passed;

    } catch (const std::exception& e) {
        std::cerr << "\033[0;31mError: " << e.what() << "\033[0m\n";
        return false;
    }
}

int main(int argc, char** argv) {
    TestConfig config;

    if (!parse_args(argc, argv, config)) {
        return 1;
    }

    // Check CUDA availability
    if (!torch::cuda::is_available()) {
        std::cerr << "Error: CUDA is not available\n";
        return 1;
    }

    // Initialize JIT compiler
    Compiler::init_static_vars(get_env<std::string>("LIBRARY_ROOT_PATH", ""), get_env<std::string>("CUDA_HOME_PATH"));

    std::cout << "============================================\n";
    std::cout << "GDN Chunked Seq State Passing Testing Harness\n";
    std::cout << "(sm90_bf16_chunked_seq_state_update kernel)\n";
    std::cout << "============================================\n";
    std::cout << "Test varlen mode: " << (config.test_varlen ? "yes" : "no") << "\n";
    std::cout << "Test padded mode: " << (config.test_padded ? "yes" : "no") << "\n";
    std::cout << "Test gating: " << (config.use_gate ? "yes" : "no") << "\n";

    int passed = 0, failed = 0;

    // Run padded mode tests
    if (config.test_padded) {
        std::cout << "\n=== Padded Mode Tests ===\n";
        for (const auto& shape : test_shapes) {
            bool result = test_padded_mode(shape, config);
            if (result) {
                std::cout << "\033[0;32m[PASSED] Padded: " << shape.description << "\033[0m\n";
                passed++;
            } else {
                std::cout << "\033[0;31m[FAILED] Padded: " << shape.description << "\033[0m\n";
                failed++;
            }
        }
    }

    // Run varlen mode tests with dedicated jagged test shapes
    if (config.test_varlen) {
        std::cout << "\n=== Varlen Mode Tests (Jagged Sequences) ===\n";
        for (const auto& shape : varlen_test_shapes) {
            bool result = test_varlen_mode(shape, config);
            if (result) {
                std::cout << "\033[0;32m[PASSED] Varlen: " << shape.description << "\033[0m\n";
                passed++;
            } else {
                std::cout << "\033[0;31m[FAILED] Varlen: " << shape.description << "\033[0m\n";
                failed++;
            }
        }

        std::cout << "\n=== Varlen Mode Tests (Partial Chunks) ===\n";
        for (const auto& shape : varlen_partial_test_shapes) {
            bool result = test_varlen_partial_mode(shape, config);
            if (result) {
                std::cout << "\033[0;32m[PASSED] Varlen Partial: " << shape.description << "\033[0m\n";
                passed++;
            } else {
                std::cout << "\033[0;31m[FAILED] Varlen Partial: " << shape.description << "\033[0m\n";
                failed++;
            }
        }
    }

    // Run gated tests (opt-in with --gate)
    if (config.use_gate) {
        TestConfig gated_config = config;
        gated_config.use_gate = true;

        if (config.test_padded) {
            std::cout << "\n=== Padded Mode Tests (Gated) ===\n";
            for (const auto& shape : test_shapes) {
                bool result = test_padded_mode(shape, gated_config);
                if (result) {
                    std::cout << "\033[0;32m[PASSED] Padded Gated: " << shape.description << "\033[0m\n";
                    passed++;
                } else {
                    std::cout << "\033[0;31m[FAILED] Padded Gated: " << shape.description << "\033[0m\n";
                    failed++;
                }
            }
        }

        if (config.test_varlen) {
            std::cout << "\n=== Varlen Mode Tests (Gated, Jagged) ===\n";
            for (const auto& shape : varlen_test_shapes) {
                bool result = test_varlen_mode(shape, gated_config);
                if (result) {
                    std::cout << "\033[0;32m[PASSED] Varlen Gated: " << shape.description << "\033[0m\n";
                    passed++;
                } else {
                    std::cout << "\033[0;31m[FAILED] Varlen Gated: " << shape.description << "\033[0m\n";
                    failed++;
                }
            }

            std::cout << "\n=== Varlen Mode Tests (Gated, Partial Chunks) ===\n";
            for (const auto& shape : varlen_partial_test_shapes) {
                bool result = test_varlen_partial_mode(shape, gated_config);
                if (result) {
                    std::cout << "\033[0;32m[PASSED] Varlen Partial Gated: " << shape.description << "\033[0m\n";
                    passed++;
                } else {
                    std::cout << "\033[0;31m[FAILED] Varlen Partial Gated: " << shape.description << "\033[0m\n";
                    failed++;
                }
            }
        }
    }

    std::cout << "\n============================================\n";
    std::cout << "Test Summary\n";
    std::cout << "============================================\n";
    std::cout << "Passed: " << passed << "\n";
    std::cout << "Failed: " << failed << "\n";

    if (failed > 0) {
        std::cout << "\033[0;31mSome tests FAILED\033[0m\n";
        return 1;
    } else {
        std::cout << "\033[0;32mAll tests PASSED\033[0m\n";
        return 0;
    }
}
