/*
 * GDN Chunked Compute O Testing Harness
 *
 * Tests the sm90_bf16_gdn_chunked_compute_O kernel which computes the
 * chunked output for the GDN algorithm.
 *
 * The kernel computes per chunk:
 *   O_i = scale * Q_i @ S_i^T + (scale * Q_i @ K_i^T ⊙ M) @ U_i
 *
 * Where:
 *   Q_i: (chunk_size, shape_k) - queries for chunk i
 *   S_i: (shape_v, shape_k) - recurrent state for chunk i
 *   K_i: (chunk_size, shape_k) - keys for chunk i
 *   U_i: (chunk_size, shape_v) - transformed values for chunk i
 *   M: lower triangular mask (row_idx >= col_idx)
 *   O_i: (chunk_size, shape_v) - output for chunk i
 *   scale: 1/sqrt(shape_k) scaling factor
 *
 * Tests both:
 * - Variable length (varlen) mode: 3D tensors (total_tokens, num_heads, head_dim)
 * - Padded (fixed length) mode: 4D tensors (batch, seq_len, num_heads, head_dim)
 *
 * Usage:
 *   ./test_gdn_chunked_compute_O [--mode <varlen|padded|all>] [--verbose]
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
#include <tiny_infer/jit/compiler.hpp>
#include <tiny_infer/jit/api.hpp>
#include <tiny_infer/utils/dtype.h>
#include <tiny_infer/utils/tensor.h>
#include <tiny_infer/utils/utils.h>

using test_utils::check_tensor_close;
using test_utils::from_torch_tensor;
using test_utils::shape_to_string;

// Test configuration for different shapes
struct ComputeOTestShape {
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
static const std::vector<ComputeOTestShape> test_shapes = {
    // Small shapes for quick testing
    {1, 64, 4, 8, 128, 128, 64, "Single chunk (B=1, T=64, KH=4, VH=8, K=128, V=128, C=64)"},
    {2, 128, 4, 8, 128, 128, 64, "Small (B=2, T=128, KH=4, VH=8, K=128, V=128, C=64)"},

    // // Multiple chunks
    {1, 256, 4, 16, 128, 128, 64, "4 chunks (B=1, T=256, KH=4, VH=16, K=128, V=128, C=64)"},
    {2, 192, 8, 16, 128, 128, 64, "3 chunks batch (B=2, T=192, KH=8, VH=16, K=128, V=128, C=64)"},

    // // Partial chunks (seq_len not multiple of chunk_size)
    {1, 100, 4, 8, 128, 128, 64, "Partial chunk (B=1, T=100, KH=4, VH=8, K=128, V=128, C=64)"},
    {2, 150, 4, 8, 128, 128, 64, "Partial chunks (B=2, T=150, KH=4, VH=8, K=128, V=128, C=64)"},

    // // GQA configurations (num_k_heads != num_v_heads)
    {1, 128, 4, 16, 128, 128, 64, "GQA 4:1 (B=1, T=128, KH=4, VH=16, K=128, V=128, C=64)"},
    {2, 192, 8, 32, 128, 128, 64, "GQA 4:1 larger (B=2, T=192, KH=8, VH=32, K=128, V=128, C=64)"},
};

struct TestConfig {
    bool test_varlen = true;
    bool test_padded = true;
    bool use_gate = false;
    bool verbose = false;
    float atol = 0.01f;   // Absolute tolerance - allows for bf16 precision loss
    float rtol = 0.01f;   // 2% relative tolerance
};

void print_usage(const char* program_name) {
    std::cout << "GDN Chunked Compute O Testing Harness\n\n";
    std::cout << "Usage: " << program_name << " [options]\n\n";
    std::cout << "Options:\n";
    std::cout << "  --mode <varlen|padded|all>  Test mode (default: all)\n";
    std::cout << "  --gate                      Enable gating tensor in tests\n";
    std::cout << "  --verbose                    Print detailed output\n";
    std::cout << "  --atol <tol>                Absolute tolerance (default: 0.05)\n";
    std::cout << "  --rtol <tol>                Relative tolerance (default: 0.02)\n";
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
        } else if (arg == "--verbose") {
            config.verbose = true;
        } else if (arg == "--gate") {
            config.use_gate = true;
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

// Reference implementation for compute O for a single chunk
// Q: (chunk_size, shape_k)
// S: (shape_v, shape_k) - state matrix
// K: (chunk_size, shape_k)
// U: (chunk_size, shape_v)
// Returns: O (chunk_size, shape_v)
std::tuple<torch::Tensor, torch::Tensor> compute_O_chunk_reference(
    const torch::Tensor& Q,
    const torch::Tensor& S,
    const torch::Tensor& K,
    const torch::Tensor& U,
    float scale_factor,
    const std::optional<torch::Tensor>& gate_chunk = std::nullopt
) {
    int64_t chunk_size = Q.size(0);

    // Step 1: Compute Q @ S^T -> (chunk_size, shape_v)
    auto QS = torch::mm(Q.to(torch::kFloat32), S.to(torch::kFloat32).t());  // (chunk_size, shape_v)

    // Step 2: Compute Q @ K^T -> (chunk_size, chunk_size)
    auto QKT = torch::mm(Q.to(torch::kFloat32), K.to(torch::kFloat32).t());  // (chunk_size, chunk_size)

    // Step 3: Apply lower triangular mask and scale
    // M[i,j] = 1 if i >= j, else 0 (lower triangular including diagonal)
    auto mask = torch::tril(torch::ones({chunk_size, chunk_size}, QKT.options()));
    auto P = QKT * scale_factor * mask;  // (chunk_size, chunk_size)

    // Apply gating: P[i,j] *= (gate[i] - gate[j])
    if (gate_chunk.has_value()) {
        auto g = gate_chunk->to(torch::kFloat32);
        auto gate_diff = g.unsqueeze(1) - g.unsqueeze(0);  // (chunk_size, chunk_size)
        P = P * torch::exp(gate_diff);
    }

    // Step 4: Compute P @ U -> (chunk_size, shape_v)
    auto PU = torch::mm(P, U.to(torch::kFloat32));  // (chunk_size, shape_v)

    return std::make_tuple(QS, PU);
}

// Reference implementation for full sequence compute O (padded mode)
// Q: (batch, seq_len, num_k_heads, shape_k)
// S: (batch, num_chunks, num_v_heads, shape_v, shape_k) - state per chunk
// K: (batch, seq_len, num_k_heads, shape_k)
// U: (batch, seq_len, num_v_heads, shape_v)
// Returns: O tensor (batch, seq_len, num_v_heads, shape_v)
torch::Tensor compute_O_reference_padded(
    const torch::Tensor& Q,
    const torch::Tensor& S,
    const torch::Tensor& K,
    const torch::Tensor& U,
    int64_t chunk_size,
    const std::optional<torch::Tensor>& gate = std::nullopt
) {
    int64_t batch_size = Q.size(0);
    int64_t seq_len = Q.size(1);
    int64_t num_k_heads = Q.size(2);
    int64_t num_v_heads = U.size(2);
    int64_t shape_k = Q.size(3);
    int64_t shape_v = U.size(3);
    int64_t num_chunks = (seq_len + chunk_size - 1) / chunk_size;

    float scale_factor = 1.0f / std::sqrt(static_cast<float>(shape_k));

    // Output tensor: (batch, seq_len, num_v_heads, shape_v)
    auto options = U.options();
    torch::Tensor O = torch::zeros({batch_size, seq_len, num_v_heads, shape_v}, options);

    for (int64_t b = 0; b < batch_size; b++) {
        for (int64_t h = 0; h < num_v_heads; h++) {
            // Map K head index for GQA (many V heads share fewer K heads)
            int64_t k_head = (h * num_k_heads) / num_v_heads;

            for (int64_t c = 0; c < num_chunks; c++) {
                int64_t chunk_start = c * chunk_size;
                int64_t chunk_end = std::min(chunk_start + chunk_size, seq_len);
                int64_t actual_chunk_size = chunk_end - chunk_start;

                // Extract chunk data as views
                auto Q_chunk = Q[b].slice(0, chunk_start, chunk_end).select(1, k_head);  // (actual_chunk_size, shape_k)
                auto K_chunk = K[b].slice(0, chunk_start, chunk_end).select(1, k_head);  // (actual_chunk_size, shape_k)
                auto U_chunk = U[b].slice(0, chunk_start, chunk_end).select(1, h);       // (actual_chunk_size, shape_v)
                auto S_chunk = S[b][c][h];  // (shape_v, shape_k)

                // Extract gate chunk for this (b, h, c)
                std::optional<torch::Tensor> gate_chunk_opt = std::nullopt;
                if (gate.has_value()) {
                    gate_chunk_opt = gate.value()[b].slice(0, chunk_start, chunk_end).select(1, h).to(torch::kFloat32);
                }

                // Compute O for this chunk
                auto [QS_chunk, PU_chunk] = compute_O_chunk_reference(Q_chunk, S_chunk, K_chunk, U_chunk, scale_factor, gate_chunk_opt);

                torch::Tensor O_chunk;
                if (gate.has_value()) {
                    auto g = gate_chunk_opt->to(torch::kFloat32);
                    O_chunk = QS_chunk * scale_factor * torch::exp(g.unsqueeze(-1)) + PU_chunk;
                } else {
                    O_chunk = QS_chunk * scale_factor + PU_chunk;
                }
                // Store result (convert back to output dtype)
                O[b].slice(0, chunk_start, chunk_end).select(1, h).copy_(O_chunk.to(options.dtype()));
            }
        }
    }

    return O;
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

// Reference implementation for full sequence compute O (varlen mode)
// Q: (total_tokens, num_k_heads, shape_k)
// S: (total_chunks, num_v_heads, shape_v, shape_k) - state per chunk
// K: (total_tokens, num_k_heads, shape_k)
// U: (total_tokens, num_v_heads, shape_v)
// Returns: O tensor (total_tokens, num_v_heads, shape_v)
torch::Tensor compute_O_reference_varlen(
    const torch::Tensor& Q,
    const torch::Tensor& S,
    const torch::Tensor& K,
    const torch::Tensor& U,
    int64_t chunk_size,
    const std::vector<int>& cu_seqlens,
    const std::optional<torch::Tensor>& gate = std::nullopt
) {
    int64_t total_tokens = Q.size(0);
    int64_t num_k_heads = Q.size(1);
    int64_t num_v_heads = U.size(1);
    int64_t shape_k = Q.size(2);
    int64_t shape_v = U.size(2);
    int64_t batch_size = static_cast<int64_t>(cu_seqlens.size() - 1);

    float scale_factor = 1.0f / std::sqrt(static_cast<float>(shape_k));

    // Output tensor: (total_tokens, num_v_heads, shape_v)
    auto options = U.options();
    torch::Tensor O = torch::zeros({total_tokens, num_v_heads, shape_v}, options);

    int64_t chunk_offset = 0;

    for (int64_t b = 0; b < batch_size; b++) {
        int64_t seq_start = cu_seqlens[b];
        int64_t seq_end = cu_seqlens[b + 1];
        int64_t seq_len = seq_end - seq_start;
        int64_t num_chunks = (seq_len + chunk_size - 1) / chunk_size;

        for (int64_t h = 0; h < num_v_heads; h++) {
            // Map K head index for GQA
            int64_t k_head = (h * num_k_heads) / num_v_heads;

            for (int64_t c = 0; c < num_chunks; c++) {
                int64_t chunk_start = seq_start + c * chunk_size;
                int64_t chunk_end = std::min(chunk_start + chunk_size, seq_end);
                int64_t actual_chunk_size = chunk_end - chunk_start;

                // Extract chunk data as views
                auto Q_chunk = Q.slice(0, chunk_start, chunk_end).select(1, k_head);  // (actual_chunk_size, shape_k)
                auto K_chunk = K.slice(0, chunk_start, chunk_end).select(1, k_head);  // (actual_chunk_size, shape_k)
                auto U_chunk = U.slice(0, chunk_start, chunk_end).select(1, h);       // (actual_chunk_size, shape_v)
                auto S_chunk = S[chunk_offset + c][h];  // (shape_v, shape_k)

                // Extract gate chunk for this (b, h, c)
                std::optional<torch::Tensor> gate_chunk_opt = std::nullopt;
                if (gate.has_value()) {
                    gate_chunk_opt = gate.value().slice(0, chunk_start, chunk_end).select(1, h).to(torch::kFloat32);
                }

                // Compute O for this chunk
                auto [QS_chunk, PU_chunk] = compute_O_chunk_reference(Q_chunk, S_chunk, K_chunk, U_chunk, scale_factor, gate_chunk_opt);

                torch::Tensor O_chunk;
                if (gate.has_value()) {
                    auto g = gate_chunk_opt->to(torch::kFloat32);
                    O_chunk = QS_chunk * scale_factor * torch::exp(g.unsqueeze(-1)) + PU_chunk;
                } else {
                    O_chunk = QS_chunk * scale_factor + PU_chunk;
                }

                // Store result (convert back to output dtype)
                O.slice(0, chunk_start, chunk_end).select(1, h).copy_(O_chunk.to(options.dtype()));
            }
        }

        chunk_offset += num_chunks;
    }

    return O;
}

// Test padded (fixed length) mode
bool test_padded_mode(const ComputeOTestShape& shape, const TestConfig& config) {
    std::cout << "\n--- Testing Padded Mode: " << shape.description << " ---\n";

    try {
        torch::Device device = torch::kCUDA;
        torch::TensorOptions bf16_opts = torch::TensorOptions().dtype(torch::kBFloat16).device(device);

        cudaStream_t stream;
        CUDA_CHECK(cudaStreamCreate(&stream));

        int64_t num_chunks = ti_ceil_div(shape.seq_len, shape.chunk_size);

        // Create input tensors - 4D for padded mode: (batch, seq_len, num_heads, head_dim)
        // Scale inputs for numerical stability
        // float scale_k = 1.0f / std::sqrt(static_cast<float>(shape.shape_k));
        // float scale_v = 1.0f / std::sqrt(static_cast<float>(shape.shape_v));

        float scale_k = 0.1f;
        float scale_v = 0.1;
        torch::Tensor Q = torch::normal(0, scale_k, {shape.batch_size, shape.seq_len, shape.num_k_heads, shape.shape_k}, std::nullopt, bf16_opts);
        torch::Tensor K = torch::normal(0, scale_k, {shape.batch_size, shape.seq_len, shape.num_k_heads, shape.shape_k}, std::nullopt, bf16_opts);
        torch::Tensor U = torch::normal(0, scale_v, {shape.batch_size, shape.seq_len, shape.num_v_heads, shape.shape_v}, std::nullopt, bf16_opts);

        // State tensor: (batch, num_chunks, num_v_heads, shape_v, shape_k)
        float state_scale = scale_k * scale_v;
        torch::Tensor S = torch::normal(0, state_scale, {shape.batch_size, num_chunks, shape.num_v_heads, shape.shape_v, shape.shape_k}, std::nullopt, bf16_opts);

        if (config.verbose) {
            std::cout << "Q shape: " << shape_to_string(Q.sizes().vec()) << "\n";
            std::cout << "K shape: " << shape_to_string(K.sizes().vec()) << "\n";
            std::cout << "U shape: " << shape_to_string(U.sizes().vec()) << "\n";
            std::cout << "S shape: " << shape_to_string(S.sizes().vec()) << "\n";
        }

        // Create gate tensor: (batch, seq_len, num_v_heads), float32
        torch::Tensor gate_tensor = torch::normal(0, 0.3,
            {shape.batch_size, shape.seq_len, shape.num_v_heads},
            std::nullopt, torch::TensorOptions().dtype(torch::kFloat32).device(device));

        std::optional<torch::Tensor> gate_ref_opt = config.use_gate ?
            std::optional<torch::Tensor>(gate_tensor) : std::nullopt;

        // Compute reference
        torch::Tensor O_ref = compute_O_reference_padded(Q, S, K, U, shape.chunk_size, gate_ref_opt);

        if (config.verbose) {
            std::cout << "Reference O shape: " << shape_to_string(O_ref.sizes().vec()) << "\n";
        }

        // Create custom tensors for kernel
        custom::Tensor q_custom = from_torch_tensor(Q);
        custom::Tensor k_custom = from_torch_tensor(K);
        custom::Tensor u_custom = from_torch_tensor(U);
        custom::Tensor s_custom = from_torch_tensor(S);

        // Prepare gate for kernel (transpose to mn-major)
        custom::Tensor gate_custom = from_torch_tensor(gate_tensor);
        std::optional<custom::Tensor> gate_kernel_opt = std::nullopt;
        if (config.use_gate) {
            custom::Tensor gate_mn = tiny_infer::jit::transpose_to_mn_major(gate_custom, stream, 128);
            gate_kernel_opt.emplace(std::move(gate_mn));
        }

        // Allocate output tensor
        torch::Tensor O_kernel = torch::zeros({shape.batch_size, shape.seq_len, shape.num_v_heads, shape.shape_v}, bf16_opts);
        custom::Tensor o_custom = from_torch_tensor(O_kernel);

        // Run kernel
        std::cout << "Beginning kernel launch...\n";
        auto start = std::chrono::high_resolution_clock::now();

        std::optional<custom::Tensor> cu_seqlens_opt = std::nullopt;  // empty for padded
        std::optional<custom::Tensor> chunk_indices_opt = std::nullopt;
        std::optional<custom::Tensor> cu_chunks_opt = std::nullopt;
        tiny_infer::jit::bf16_gdn_chunked_compute_O(
            q_custom, s_custom, k_custom, u_custom, o_custom,
            gate_kernel_opt,
            "t",  // compiled_dims
            stream,
            cu_seqlens_opt,
            chunk_indices_opt,
            cu_chunks_opt,
            static_cast<uint32_t>(shape.chunk_size)
        );

        CUDA_CHECK(cudaStreamSynchronize(stream));

        auto end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);

        std::cout << "Kernel execution time: " << duration.count() << " us\n";

        // Compare kernel output with reference
        std::cout << "Checking O:\n";

        // Print stats for both
        auto O_ref_min = O_ref.min().item<float>();
        auto O_ref_max = O_ref.max().item<float>();
        auto O_ref_mean = O_ref.mean().item<float>();
        std::cout << "  Reference stats: min=" << O_ref_min << ", max=" << O_ref_max << ", mean=" << O_ref_mean << "\n";

        auto O_kernel_min = O_kernel.min().item<float>();
        auto O_kernel_max = O_kernel.max().item<float>();
        auto O_kernel_mean = O_kernel.mean().item<float>();
        std::cout << "  Kernel stats:    min=" << O_kernel_min << ", max=" << O_kernel_max << ", mean=" << O_kernel_mean << "\n";

        if (config.verbose) {
            std::cout << "\nSample O values (first 10 elements):\n";
            std::cout << "Reference:\n";
            test_utils::inspect_tensor(O_ref, 10);
            std::cout << "Kernel:\n";
            test_utils::inspect_tensor(O_kernel, 10);
        }

        CUDA_CHECK(cudaStreamDestroy(stream));

        return check_tensor_close<__nv_bfloat16>(O_ref, o_custom, config.atol, config.rtol);

    } catch (const std::exception& e) {
        std::cerr << "\033[0;31mError: " << e.what() << "\033[0m\n";
        return false;
    }
}

// Varlen-specific test configurations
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
    // Jagged sequences (full chunks only)
    {8, 1, 4, 4, 8, 128, 128, 64, "Jagged 8 seqs (1-4 chunks each)"},
    {16, 2, 6, 4, 8, 128, 128, 64, "Jagged 16 seqs (2-6 chunks each)"},

    // GQA with jagged
    {8, 2, 5, 8, 16, 128, 128, 64, "GQA 2:1 jagged (8 seqs)"},
    {12, 2, 6, 4, 16, 128, 128, 64, "GQA 4:1 jagged (12 seqs, 2-6 chunks)"},
};

// Varlen test shapes with partial chunks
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

        // Generate random, jagged sequence lengths (full chunks only)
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
            std::cout << "Total chunks: " << total_chunks << "\n";
        }

        // Create input tensors - 3D for varlen mode: (total_tokens, num_heads, head_dim)
        float scale_k = 1.0f / std::sqrt(static_cast<float>(shape.shape_k));
        float scale_v = 1.0f / std::sqrt(static_cast<float>(shape.shape_v));

        torch::Tensor Q = torch::normal(0, scale_k, {total_tokens, shape.num_k_heads, shape.shape_k}, std::nullopt, bf16_opts);
        torch::Tensor K = torch::normal(0, scale_k, {total_tokens, shape.num_k_heads, shape.shape_k}, std::nullopt, bf16_opts);
        torch::Tensor U = torch::normal(0, scale_v, {total_tokens, shape.num_v_heads, shape.shape_v}, std::nullopt, bf16_opts);

        // State tensor: (total_chunks, num_v_heads, shape_v, shape_k)
        float state_scale = scale_k * scale_v;
        torch::Tensor S = torch::normal(0, state_scale, {total_chunks, shape.num_v_heads, shape.shape_v, shape.shape_k}, std::nullopt, bf16_opts);

        if (config.verbose) {
            std::cout << "Q shape: " << shape_to_string(Q.sizes().vec()) << "\n";
            std::cout << "K shape: " << shape_to_string(K.sizes().vec()) << "\n";
            std::cout << "U shape: " << shape_to_string(U.sizes().vec()) << "\n";
            std::cout << "S shape: " << shape_to_string(S.sizes().vec()) << "\n";
        }

        // Create gate tensor: (total_tokens, num_v_heads), float32
        torch::Tensor gate_tensor = torch::normal(0, 0.3,
            {total_tokens, shape.num_v_heads},
            std::nullopt, torch::TensorOptions().dtype(torch::kFloat32).device(device));

        std::optional<torch::Tensor> gate_ref_opt = config.use_gate ?
            std::optional<torch::Tensor>(gate_tensor) : std::nullopt;

        // Compute reference
        torch::Tensor O_ref = compute_O_reference_varlen(Q, S, K, U, shape.chunk_size, cu_seqlens, gate_ref_opt);

        if (config.verbose) {
            std::cout << "Reference O shape: " << shape_to_string(O_ref.sizes().vec()) << "\n";
        }

        // Create custom tensors for kernel
        custom::Tensor q_custom = from_torch_tensor(Q);
        custom::Tensor k_custom = from_torch_tensor(K);
        custom::Tensor u_custom = from_torch_tensor(U);
        custom::Tensor s_custom = from_torch_tensor(S);

        // Prepare gate for kernel (transpose to mn-major)
        custom::Tensor gate_custom = from_torch_tensor(gate_tensor);
        std::optional<custom::Tensor> gate_kernel_opt = std::nullopt;
        if (config.use_gate) {
            custom::Tensor gate_mn = tiny_infer::jit::transpose_to_mn_major(gate_custom, stream, 128);
            gate_kernel_opt.emplace(std::move(gate_mn));
        }

        // Allocate output tensor
        torch::Tensor O_kernel = torch::zeros({total_tokens, shape.num_v_heads, shape.shape_v}, bf16_opts);
        custom::Tensor o_custom = from_torch_tensor(O_kernel);

        // Run kernel
        std::cout << "Beginning kernel launch...\n";
        auto start = std::chrono::high_resolution_clock::now();

        // Create cu_seqlens tensor on device
        torch::Tensor cu_seqlens_torch = torch::tensor(cu_seqlens, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
        custom::Tensor cu_seqlens_custom = from_torch_tensor(cu_seqlens_torch);
        std::optional<custom::Tensor> cu_seqlens_opt;
        cu_seqlens_opt.emplace(std::move(cu_seqlens_custom));

        std::vector<int> chunk_indices = prepare_chunk_indices(cu_seqlens, static_cast<int>(shape.chunk_size));
        std::vector<int> cu_chunks_vec = prepare_cu_chunks(cu_seqlens, static_cast<int>(shape.chunk_size));
        custom::Tensor d_chunk_indices = custom::Tensor({chunk_indices.size()}, chunk_indices.data(), true, 0, TensorDType::INT32, Major::K);
        custom::Tensor d_cu_chunks = custom::Tensor({cu_chunks_vec.size()}, cu_chunks_vec.data(), true, 0, TensorDType::INT32, Major::K);
        std::optional<custom::Tensor> chunk_indices_opt;
        chunk_indices_opt.emplace(std::move(d_chunk_indices));
        std::optional<custom::Tensor> cu_chunks_opt;
        cu_chunks_opt.emplace(std::move(d_cu_chunks));

        tiny_infer::jit::bf16_gdn_chunked_compute_O(
            q_custom, s_custom, k_custom, u_custom, o_custom,
            gate_kernel_opt,
            "t",  // compiled_dims for varlen
            stream,
            cu_seqlens_opt,
            chunk_indices_opt,
            cu_chunks_opt,
            static_cast<uint32_t>(shape.chunk_size)
        );

        CUDA_CHECK(cudaStreamSynchronize(stream));

        auto end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);

        std::cout << "Kernel execution time: " << duration.count() << " us\n";

        // Compare kernel output with reference
        std::cout << "Checking O:\n";

        // Print stats for both
        auto O_ref_min = O_ref.min().item<float>();
        auto O_ref_max = O_ref.max().item<float>();
        auto O_ref_mean = O_ref.mean().item<float>();
        std::cout << "  Reference stats: min=" << O_ref_min << ", max=" << O_ref_max << ", mean=" << O_ref_mean << "\n";

        auto O_kernel_min = O_kernel.min().item<float>();
        auto O_kernel_max = O_kernel.max().item<float>();
        auto O_kernel_mean = O_kernel.mean().item<float>();
        std::cout << "  Kernel stats:    min=" << O_kernel_min << ", max=" << O_kernel_max << ", mean=" << O_kernel_mean << "\n";

        if (config.verbose) {
            std::cout << "\nSample O values (first 10 elements):\n";
            std::cout << "Reference:\n";
            test_utils::inspect_tensor(O_ref, 10);
            std::cout << "Kernel:\n";
            test_utils::inspect_tensor(O_kernel, 10);
        }

        CUDA_CHECK(cudaStreamDestroy(stream));

        return check_tensor_close<__nv_bfloat16>(O_ref, o_custom, config.atol, config.rtol);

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
            std::cout << "Total chunks: " << total_chunks << "\n";
        }

        // Create input tensors - 3D for varlen mode: (total_tokens, num_heads, head_dim)
        float scale_k = 1.0f / std::sqrt(static_cast<float>(shape.shape_k));
        float scale_v = 1.0f / std::sqrt(static_cast<float>(shape.shape_v));

        torch::Tensor Q = torch::normal(0, scale_k, {total_tokens, shape.num_k_heads, shape.shape_k}, std::nullopt, bf16_opts);
        torch::Tensor K = torch::normal(0, scale_k, {total_tokens, shape.num_k_heads, shape.shape_k}, std::nullopt, bf16_opts);
        torch::Tensor U = torch::normal(0, scale_v, {total_tokens, shape.num_v_heads, shape.shape_v}, std::nullopt, bf16_opts);

        // State tensor: (total_chunks, num_v_heads, shape_v, shape_k)
        float state_scale = scale_k * scale_v;
        torch::Tensor S = torch::normal(0, state_scale, {total_chunks, shape.num_v_heads, shape.shape_v, shape.shape_k}, std::nullopt, bf16_opts);

        if (config.verbose) {
            std::cout << "Q shape: " << shape_to_string(Q.sizes().vec()) << "\n";
            std::cout << "K shape: " << shape_to_string(K.sizes().vec()) << "\n";
            std::cout << "U shape: " << shape_to_string(U.sizes().vec()) << "\n";
            std::cout << "S shape: " << shape_to_string(S.sizes().vec()) << "\n";
        }

        // Create gate tensor: (total_tokens, num_v_heads), float32
        torch::Tensor gate_tensor = torch::normal(0, 0.3,
            {total_tokens, shape.num_v_heads},
            std::nullopt, torch::TensorOptions().dtype(torch::kFloat32).device(device));

        std::optional<torch::Tensor> gate_ref_opt = config.use_gate ?
            std::optional<torch::Tensor>(gate_tensor) : std::nullopt;

        // Compute reference
        torch::Tensor O_ref = compute_O_reference_varlen(Q, S, K, U, shape.chunk_size, cu_seqlens, gate_ref_opt);

        if (config.verbose) {
            std::cout << "Reference O shape: " << shape_to_string(O_ref.sizes().vec()) << "\n";
        }

        // Create custom tensors for kernel
        custom::Tensor q_custom = from_torch_tensor(Q);
        custom::Tensor k_custom = from_torch_tensor(K);
        custom::Tensor u_custom = from_torch_tensor(U);
        custom::Tensor s_custom = from_torch_tensor(S);

        // Prepare gate for kernel (transpose to mn-major)
        custom::Tensor gate_custom = from_torch_tensor(gate_tensor);
        std::optional<custom::Tensor> gate_kernel_opt = std::nullopt;
        if (config.use_gate) {
            custom::Tensor gate_mn = tiny_infer::jit::transpose_to_mn_major(gate_custom, stream, 128);
            gate_kernel_opt.emplace(std::move(gate_mn));
        }

        // Allocate output tensor
        torch::Tensor O_kernel = torch::zeros({total_tokens, shape.num_v_heads, shape.shape_v}, bf16_opts);
        custom::Tensor o_custom = from_torch_tensor(O_kernel);

        // Run kernel
        std::cout << "Beginning kernel launch...\n";
        auto start = std::chrono::high_resolution_clock::now();

        // Create cu_seqlens tensor on device
        torch::Tensor cu_seqlens_torch = torch::tensor(cu_seqlens, torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
        custom::Tensor cu_seqlens_custom = from_torch_tensor(cu_seqlens_torch);
        std::optional<custom::Tensor> cu_seqlens_opt;
        cu_seqlens_opt.emplace(std::move(cu_seqlens_custom));

        std::vector<int> chunk_indices = prepare_chunk_indices(cu_seqlens, static_cast<int>(shape.chunk_size));
        std::vector<int> cu_chunks_vec = prepare_cu_chunks(cu_seqlens, static_cast<int>(shape.chunk_size));
        custom::Tensor d_chunk_indices = custom::Tensor({chunk_indices.size()}, chunk_indices.data(), true, 0, TensorDType::INT32, Major::K);
        custom::Tensor d_cu_chunks = custom::Tensor({cu_chunks_vec.size()}, cu_chunks_vec.data(), true, 0, TensorDType::INT32, Major::K);
        std::optional<custom::Tensor> chunk_indices_opt;
        chunk_indices_opt.emplace(std::move(d_chunk_indices));
        std::optional<custom::Tensor> cu_chunks_opt;
        cu_chunks_opt.emplace(std::move(d_cu_chunks));

        tiny_infer::jit::bf16_gdn_chunked_compute_O(
            q_custom, s_custom, k_custom, u_custom, o_custom,
            gate_kernel_opt,
            "t",  // compiled_dims for varlen
            stream,
            cu_seqlens_opt,
            chunk_indices_opt,
            cu_chunks_opt,
            static_cast<uint32_t>(shape.chunk_size)
        );

        CUDA_CHECK(cudaStreamSynchronize(stream));

        auto end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);

        std::cout << "Kernel execution time: " << duration.count() << " us\n";

        // Compare kernel output with reference
        std::cout << "Checking O:\n";

        // Print stats for both
        auto O_ref_min = O_ref.min().item<float>();
        auto O_ref_max = O_ref.max().item<float>();
        auto O_ref_mean = O_ref.mean().item<float>();
        std::cout << "  Reference stats: min=" << O_ref_min << ", max=" << O_ref_max << ", mean=" << O_ref_mean << "\n";

        auto O_kernel_min = O_kernel.min().item<float>();
        auto O_kernel_max = O_kernel.max().item<float>();
        auto O_kernel_mean = O_kernel.mean().item<float>();
        std::cout << "  Kernel stats:    min=" << O_kernel_min << ", max=" << O_kernel_max << ", mean=" << O_kernel_mean << "\n";

        if (config.verbose) {
            std::cout << "\nSample O values (first 10 elements):\n";
            std::cout << "Reference:\n";
            test_utils::inspect_tensor(O_ref, 10);
            std::cout << "Kernel:\n";
            test_utils::inspect_tensor(O_kernel, 10);
        }

        CUDA_CHECK(cudaStreamDestroy(stream));

        return check_tensor_close<__nv_bfloat16>(O_ref, o_custom, config.atol, config.rtol);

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
    std::cout << "GDN Chunked Compute O Testing Harness\n";
    std::cout << "(sm90_bf16_gdn_chunked_compute_O kernel)\n";
    std::cout << "============================================\n";
    std::cout << "Test varlen mode: " << (config.test_varlen ? "yes" : "no") << "\n";
    std::cout << "Test padded mode: " << (config.test_padded ? "yes" : "no") << "\n";
    std::cout << "Use gate tensor: " << (config.use_gate ? "yes" : "no") << "\n";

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
