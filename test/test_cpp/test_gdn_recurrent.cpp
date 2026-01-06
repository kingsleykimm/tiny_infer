/*
 * GDN Recurrent Kernel Testing Harness
 *
 * Tests the sm90_bf16_gdn_recurrent kernel for both:
 * - Variable length (varlen) mode: 3D tensors (total_tokens, num_heads, head_dim)
 * - Padded (fixed length) mode: 4D tensors (batch, seq_len, num_heads, head_dim)
 *
 * Usage:
 *   ./test_gdn_recurrent [--mode <varlen|padded|all>] [--verbose]
 */

#include <chrono>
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
#include <tiny_infer/jit/impls/sm90_bf16_gdn_recurrent.hpp>
#include <tiny_infer/utils/dtype.h>
#include <tiny_infer/utils/tensor.h>

using test_utils::check_tensor_close;
using test_utils::from_torch_tensor;
using test_utils::shape_to_string;

// Test configuration for different shapes
struct GDNTestShape {
    int64_t batch_size;
    int64_t seq_len;        // For padded mode, or max seq_len for varlen
    int64_t num_k_heads;
    int64_t num_v_heads;
    int64_t shape_k;        // Key/Query head dimension
    int64_t shape_v;        // Value head dimension
    const char* description;
};

// Test shapes covering various configurations
static const std::vector<GDNTestShape> test_shapes = {
    // Small shapes for quick testing
    {1, 32, 4, 4, 64, 64, "Small (B=1, T=64, H=4, K=64, V=64)"},
    {2, 32, 4, 4, 64, 64, "Small batch (B=2, T=64, H=4, K=64, V=64)"},

    // Medium shapes
    {1, 16, 8, 8, 128, 128, "Medium (B=1, T=128, H=8, K=128, V=128)"},
    {2, 16, 8, 8, 128, 128, "Medium batch (B=2, T=128, H=8, K=128, V=128)"},

    // GQA configurations (num_k_heads != num_v_heads)
    {1, 32, 8, 32, 64, 64, "GQA 4:1 (B=1, T=64, KH=8, VH=2, K=64, V=64)"},
    {2, 16, 16, 32, 128, 128, "GQA 4:1 larger (B=2, T=128, KH=16, VH=4, K=128, V=128)"},

    // Qwen3-like shapes
    {1, 1, 14, 28, 64, 64, "Qwen3-like (B=1, T=256, KH=14, VH=2, K=64, V=64)"},
};

struct TestConfig {
    bool test_varlen = true;
    bool test_padded = true;
    bool verbose = false;
    bool test_initial_state = true;
    bool test_qk_norm = false;
    float atol = 1e-2f;
    float rtol = 1e-2f;
};

void print_usage(const char* program_name) {
    std::cout << "GDN Recurrent Kernel Testing Harness\n\n";
    std::cout << "Usage: " << program_name << " [options]\n\n";
    std::cout << "Options:\n";
    std::cout << "  --mode <varlen|padded|all>  Test mode (default: all)\n";
    std::cout << "  --verbose                    Print detailed output\n";
    std::cout << "  --atol <tol>                Absolute tolerance (default: 0.01)\n";
    std::cout << "  --rtol <tol>                Relative tolerance (default: 0.01)\n";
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

// Reference implementation of recurrent GDN update
// state_t = state_{t-1} - beta * (state_{t-1} @ k - v) * k^T / ||k||^2
// output = state_T @ q / ||q||^2 (if qk_norm) or state_T @ q
torch::Tensor gdn_recurrent_reference(
    const torch::Tensor& Q,      // (batch, seq_len, num_k_heads, shape_k) or (total_tokens, num_k_heads, shape_k)
    const torch::Tensor& K,      // same shape as Q
    const torch::Tensor& V,      // (batch, seq_len, num_v_heads, shape_v) or (total_tokens, num_v_heads, shape_v)
    torch::Tensor& state,        // (batch, num_v_heads, shape_v, shape_k) - modified in place
    const torch::Tensor& beta,   // (batch, seq_len, num_v_heads) or (total_tokens, num_v_heads)
    bool is_qk_norm,
    const std::vector<int>& cu_seqlens = {}  // For varlen mode
) {
    auto options = Q.options().dtype(torch::kFloat32);
    bool is_varlen = !cu_seqlens.empty();

    int64_t batch_size = is_varlen ? (int64_t)(cu_seqlens.size() - 1) : Q.size(0);
    int64_t num_k_heads = is_varlen ? Q.size(1) : Q.size(2);
    int64_t num_v_heads = is_varlen ? V.size(1) : V.size(2);
    int64_t shape_k = is_varlen ? Q.size(2) : Q.size(3);
    int64_t shape_v = is_varlen ? V.size(2) : V.size(3);

    // Output tensor
    torch::Tensor output = torch::zeros({batch_size, num_v_heads, shape_v}, options);

    // Convert to float32 for precision
    auto Q_f = Q.to(torch::kFloat32);
    auto K_f = K.to(torch::kFloat32);
    auto V_f = V.to(torch::kFloat32);
    auto state_f = state.to(torch::kFloat32);
    auto beta_f = beta.to(torch::kFloat32);

    for (int64_t b = 0; b < batch_size; b++) {
        int64_t seq_start = is_varlen ? cu_seqlens[b] : 0;
        int64_t seq_end = is_varlen ? cu_seqlens[b + 1] : Q.size(1);
        int64_t seq_len = seq_end - seq_start;

        for (int64_t h = 0; h < num_v_heads; h++) {
            // Get state for this batch/head: (shape_v, shape_k)
            auto S = state_f[b][h].clone();  // (shape_v, shape_k)

            // Map K head index for GQA
            int64_t k_head = h * (num_k_heads / num_v_heads);

            for (int64_t t = 0; t < seq_len; t++) {
                // Get q, k, v, beta for this timestep
                torch::Tensor q, k, v;
                float beta_t;

                if (is_varlen) {
                    q = Q_f[seq_start + t][k_head];  // (shape_k,)
                    k = K_f[seq_start + t][k_head];  // (shape_k,)
                    v = V_f[seq_start + t][h];       // (shape_v,)
                    beta_t = beta_f[seq_start + t][h].item<float>();  // beta is (total_tokens, num_v_heads)
                } else {
                    q = Q_f[b][t][k_head];           // (shape_k,)
                    k = K_f[b][t][k_head];           // (shape_k,)
                    v = V_f[b][t][h];                // (shape_v,)
                    beta_t = beta_f[b][t][h].item<float>();  // beta is (batch, seq_len, num_v_heads)
                }

                // Compute k norm for normalization
                float k_norm_sq = torch::dot(k, k).item<float>();
                float inv_k_norm = is_qk_norm ? (1.0f / std::sqrt(k_norm_sq + 1e-6f)) : 1.0f;

                // S @ k -> (shape_v,)
                auto Sk = torch::mv(S, k);  // (shape_v,)

                // (S @ k) * inv_k_norm - v
                auto diff = Sk * inv_k_norm - v;  // (shape_v,)

                // State update: S = S - beta * diff * k^T * inv_k_norm
                // diff is (shape_v,), k is (shape_k,)
                auto outer = torch::outer(diff, k);  // (shape_v, shape_k)
                S = S - beta_t * outer * inv_k_norm;
            }

            // Final output: S @ q (with optional q normalization)
            torch::Tensor q_final;
            if (is_varlen) {
                q_final = Q_f[seq_end - 1][k_head];
            } else {
                q_final = Q_f[b][seq_len - 1][k_head];
            }

            float q_norm_sq = torch::dot(q_final, q_final).item<float>();
            float inv_q_norm = is_qk_norm ? (1.0f / std::sqrt(q_norm_sq + 1e-6f)) : 1.0f;

            auto out = torch::mv(S, q_final) * inv_q_norm;  // (shape_v,)
            output[b][h] = out;

            // Update state
            state_f[b][h] = S;
        }
    }

    // Copy state back
    state.copy_(state_f.to(state.dtype()));

    return output.to(Q.dtype());
}

// Test padded (fixed length) mode
bool test_padded_mode(const GDNTestShape& shape, const TestConfig& config) {
    std::cout << "\n--- Testing Padded Mode: " << shape.description << " ---\n";

    torch::Device device = torch::kCUDA;
    torch::TensorOptions bf16_opts = torch::TensorOptions().dtype(torch::kBFloat16).device(device);
    torch::TensorOptions f32_opts = torch::TensorOptions().dtype(torch::kFloat32).device(device);

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

        // Create input tensors - 4D for padded mode: (batch, seq_len, num_heads, head_dim)
        torch::Tensor Q = torch::randn({shape.batch_size, shape.seq_len, shape.num_k_heads, shape.shape_k}, bf16_opts);
        torch::Tensor K = torch::randn({shape.batch_size, shape.seq_len, shape.num_k_heads, shape.shape_k}, bf16_opts);
        torch::Tensor V = torch::randn({shape.batch_size, shape.seq_len, shape.num_v_heads, shape.shape_v}, bf16_opts);

        // State tensor: (batch, num_v_heads, shape_v, shape_k)
        torch::Tensor state = config.test_initial_state
            ? torch::randn({shape.batch_size, shape.num_v_heads, shape.shape_v, shape.shape_k}, bf16_opts)
            : torch::zeros({shape.batch_size, shape.num_v_heads, shape.shape_v, shape.shape_k}, bf16_opts);
        torch::Tensor state_ref = state.clone();

        // Beta tensor: (batch, seq_len, num_v_heads) - per-head scalar
        torch::Tensor beta = torch::rand({shape.batch_size, shape.seq_len, shape.num_v_heads}, bf16_opts) * 0.1f;

        // Output tensor: (batch, num_v_heads, shape_v)
        torch::Tensor out = torch::zeros({shape.batch_size, shape.num_v_heads, shape.shape_v}, bf16_opts);

        if (config.verbose) {
            std::cout << "Q shape: " << shape_to_string(Q.sizes().vec()) << "\n";
            std::cout << "K shape: " << shape_to_string(K.sizes().vec()) << "\n";
            std::cout << "V shape: " << shape_to_string(V.sizes().vec()) << "\n";
            std::cout << "State shape: " << shape_to_string(state.sizes().vec()) << "\n";
            std::cout << "Beta shape: " << shape_to_string(beta.sizes().vec()) << "\n";
            std::cout << "Output shape: " << shape_to_string(out.sizes().vec()) << "\n";
        }

        // Compute reference
        auto ref_output = gdn_recurrent_reference(Q, K, V, state_ref, beta, config.test_qk_norm);

        // Create custom tensors
        custom::Tensor q_custom = from_torch_tensor(Q);
        custom::Tensor k_custom = from_torch_tensor(K);
        custom::Tensor v_custom = from_torch_tensor(V);
        custom::Tensor state_custom = from_torch_tensor(state);
        custom::Tensor out_custom = from_torch_tensor(out);
        custom::Tensor beta_custom = from_torch_tensor(beta);

        // Run kernel
        auto start = std::chrono::high_resolution_clock::now();

        sm90_bf16_gdn_recurrent(
            q_custom, k_custom, v_custom, state_custom, out_custom, beta_custom,
            "kv",  // compiled_dims
            stream,
            {},  // cu_seqlens empty for padded
            config.test_initial_state,
            config.test_qk_norm
        );

        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaStreamSynchronize(stream));
        auto end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);

        std::cout << "Kernel execution time: " << duration.count() << " us\n";

        // Compare results
    bool passed = check_tensor_close<__nv_bfloat16>(ref_output, out_custom, config.atol, config.rtol);

    CUDA_CHECK(cudaStreamDestroy(stream));

    return passed;
}

// Varlen-specific test configurations with more batches for proper jagged testing
struct VarlenTestShape {
    int64_t batch_size;         // Number of sequences (should be larger to test scheduling)
    int64_t min_seq_len;        // Minimum sequence length
    int64_t max_seq_len;        // Maximum sequence length
    int64_t num_k_heads;
    int64_t num_v_heads;
    int64_t shape_k;
    int64_t shape_v;
    const char* description;
};

static const std::vector<VarlenTestShape> varlen_test_shapes = {
    // Highly jagged sequences
    {8, 16, 256, 4, 4, 64, 64, "Jagged 8 seqs (16-256 tokens)"},
    {16, 32, 512, 4, 4, 64, 64, "Jagged 16 seqs (32-512 tokens)"},
    {32, 16, 128, 4, 4, 64, 64, "Many short jagged (32 seqs, 16-128 tokens)"},

    // GQA with jagged
    {8, 32, 256, 8, 2, 64, 64, "GQA 4:1 jagged (8 seqs)"},
    {12, 64, 384, 16, 4, 128, 128, "GQA 4:1 jagged (12 seqs, 64-384 tokens)"},

    // Stress test with many sequences
    {64, 16, 96, 4, 4, 64, 64, "Stress test (64 seqs, 16-96 tokens)"},

    // Qwen3-like with jagged
    {8, 32, 512, 14, 2, 64, 64, "Qwen3-like jagged (8 seqs)"},
};

// Test varlen (variable length) mode
bool test_varlen_mode(const VarlenTestShape& shape, const TestConfig& config) {
    std::cout << "\n--- Testing Varlen Mode: " << shape.description << " ---\n";

    torch::Device device = torch::kCUDA;
    torch::TensorOptions bf16_opts = torch::TensorOptions().dtype(torch::kBFloat16).device(device);

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

        // Generate truly random, jagged sequence lengths
        std::vector<int> seq_lens(shape.batch_size);
        std::vector<int> cu_seqlens(shape.batch_size + 1);
        cu_seqlens[0] = 0;

        // Use a seeded RNG for reproducibility
        std::mt19937 rng(42);
        std::uniform_int_distribution<int> len_dist(
            static_cast<int>(shape.min_seq_len),
            static_cast<int>(shape.max_seq_len)
        );

        int64_t total_tokens = 0;
        for (int64_t b = 0; b < shape.batch_size; b++) {
            seq_lens[b] = len_dist(rng);
            total_tokens += seq_lens[b];
            cu_seqlens[b + 1] = static_cast<int>(total_tokens);
        }

        if (config.verbose) {
            std::cout << "Sequence lengths: [";
            for (int64_t b = 0; b < shape.batch_size; b++) {
                std::cout << seq_lens[b];
                if (b < shape.batch_size - 1) std::cout << ", ";
            }
            std::cout << "]\n";
            std::cout << "Total tokens: " << total_tokens << "\n";
        }

        // Create input tensors - 3D for varlen mode: (total_tokens, num_heads, head_dim)
        torch::Tensor Q = torch::randn({total_tokens, shape.num_k_heads, shape.shape_k}, bf16_opts);
        torch::Tensor K = torch::randn({total_tokens, shape.num_k_heads, shape.shape_k}, bf16_opts);
        torch::Tensor V = torch::randn({total_tokens, shape.num_v_heads, shape.shape_v}, bf16_opts);

        // State tensor: (batch, num_v_heads, shape_v, shape_k)
        torch::Tensor state = config.test_initial_state
            ? torch::randn({shape.batch_size, shape.num_v_heads, shape.shape_v, shape.shape_k}, bf16_opts)
            : torch::zeros({shape.batch_size, shape.num_v_heads, shape.shape_v, shape.shape_k}, bf16_opts);
        torch::Tensor state_ref = state.clone();

        // Beta tensor: (total_tokens, num_v_heads) - per-token, per-head scalar
        torch::Tensor beta = torch::rand({total_tokens, shape.num_v_heads}, bf16_opts) * 0.1f;

        // Output tensor: (batch, num_v_heads, shape_v)
        torch::Tensor out = torch::zeros({shape.batch_size, shape.num_v_heads, shape.shape_v}, bf16_opts);

        if (config.verbose) {
            std::cout << "Q shape: " << shape_to_string(Q.sizes().vec()) << "\n";
            std::cout << "K shape: " << shape_to_string(K.sizes().vec()) << "\n";
            std::cout << "V shape: " << shape_to_string(V.sizes().vec()) << "\n";
            std::cout << "State shape: " << shape_to_string(state.sizes().vec()) << "\n";
            std::cout << "Beta shape: " << shape_to_string(beta.sizes().vec()) << "\n";
            std::cout << "Output shape: " << shape_to_string(out.sizes().vec()) << "\n";
        }

        // Compute reference
        auto ref_output = gdn_recurrent_reference(Q, K, V, state_ref, beta, config.test_qk_norm, cu_seqlens);

        // Create custom tensors
        custom::Tensor q_custom = from_torch_tensor(Q);
        custom::Tensor k_custom = from_torch_tensor(K);
        custom::Tensor v_custom = from_torch_tensor(V);
        custom::Tensor state_custom = from_torch_tensor(state);
        custom::Tensor out_custom = from_torch_tensor(out);
        custom::Tensor beta_custom = from_torch_tensor(beta);

        // Run kernel
        auto start = std::chrono::high_resolution_clock::now();

        sm90_bf16_gdn_recurrent(
            q_custom, k_custom, v_custom, state_custom, out_custom, beta_custom,
            "kv",  // compiled_dims
            stream,
            cu_seqlens,
            config.test_initial_state,
            config.test_qk_norm
        );

        CUDA_CHECK(cudaStreamSynchronize(stream));
        auto end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);

        std::cout << "Kernel execution time: " << duration.count() << " us\n";

        // Compare results
    bool passed = check_tensor_close<__nv_bfloat16>(ref_output, out_custom, config.atol, config.rtol);

    CUDA_CHECK(cudaStreamDestroy(stream));

    return passed;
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
    printf("Library root path: %s", Compiler::library_root_path.c_str());
    std::cout << "============================================\n";
    std::cout << "GDN Recurrent Kernel Testing Harness\n";
    std::cout << "============================================\n";
    std::cout << "Test varlen mode: " << (config.test_varlen ? "yes" : "no") << "\n";
    std::cout << "Test padded mode: " << (config.test_padded ? "yes" : "no") << "\n";
    std::cout << "Test initial state: " << (config.test_initial_state ? "yes" : "no") << "\n";
    std::cout << "Test QK norm: " << (config.test_qk_norm ? "yes" : "no") << "\n";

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
