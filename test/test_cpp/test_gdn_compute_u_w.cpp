/*
 * GDN Chunked Kernel Testing Harness
 *
 * Tests the sm90_bf16_compute_u_w kernel which computes the U and W matrices
 * for the chunked GDN algorithm using the WY representation of Householder matrices.
 *
 * The kernel computes per chunk:
 *   A = tril(diag(beta) * K * K^T)
 *   T = (I - A)^{-1}  via forward substitution
 *   U = T * V
 *   W = T * K
 *
 * Tests both:
 * - Variable length (varlen) mode: 3D tensors (total_tokens, num_heads, head_dim)
 * - Padded (fixed length) mode: 4D tensors (batch, seq_len, num_heads, head_dim)
 *
 * Usage:
 *   ./test_gdn_chunked [--mode <varlen|padded|all>] [--verbose]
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
#include <tiny_infer/jit/api.hpp>
#include <tiny_infer/jit/compiler.hpp>
#include <tiny_infer/jit/impls/sm90_bf16_compute_u_w.hpp>
#include <tiny_infer/utils/dtype.h>
#include <tiny_infer/utils/tensor.h>
#include <tiny_infer/utils/utils.h>

using test_utils::check_tensor_close;
using test_utils::from_torch_tensor;
using test_utils::shape_to_string;

// Test configuration for different shapes
struct ChunkedTestShape {
    int64_t batch_size;
    int64_t seq_len;        // Must be multiple of chunk_size
    int64_t num_k_heads;
    int64_t num_v_heads;
    int64_t shape_k;        // Key head dimension
    int64_t shape_v;        // Value head dimension
    int64_t chunk_size;     // Typically 64
    const char* description;
};

// Test shapes covering various configurations
static const std::vector<ChunkedTestShape> test_shapes = {
    // Small shapes for quick testing
    {78, 64, 4, 8, 128, 128, 64, "Small (B=78, T=64, H=4, K=128, V=128, C=64)"},
    {2, 64, 4, 8, 128, 128, 64, "Small batch (B=2, T=64, H=4, K=128, V=128, C=64)"},

    // // Multiple chunks
    {1, 128, 4, 16, 128, 128, 64, "2 chunks (B=1, T=128, H=4, K=128, V=128, C=64)"},
    {2, 128, 8, 16, 128, 128, 64, "2 chunks batch (B=2, T=128, H=8, K=128, V=128, C=64)"},

    // // Larger sequences
    {1, 256, 4, 16, 128, 128, 64, "4 chunks (B=1, T=256, H=4, K=128, V=128, C=64)"},

    // // GQA configurations (num_k_heads != num_v_heads)
    {1, 568, 8, 16, 128, 128, 64, "GQA 4:1 (B=1, T=64, KH=8, VH=2, K=128, V=128, C=64)"},
};

struct TestConfig {
    bool test_varlen = true;
    bool test_padded = true;
    bool use_gate = false;
    bool verbose = false;
    float atol = 1e-1f;  // BF16 has limited precision, especially with matrix inversions
    float rtol = 1e-1f;
};

void print_usage(const char* program_name) {
    std::cout << "GDN Chunked Kernel Testing Harness (compute_u_w)\n\n";
    std::cout << "Usage: " << program_name << " [options]\n\n";
    std::cout << "Options:\n";
    std::cout << "  --mode <varlen|padded|all>  Test mode (default: all)\n";
    std::cout << "  --use-gate                  Enable gate tensor in tests (default: enabled)\n";
    std::cout << "  --no-gate                   Disable gate tensor in tests\n";
    std::cout << "  --verbose                    Print detailed output\n";
    std::cout << "  --atol <tol>                Absolute tolerance (default: 0.1)\n";
    std::cout << "  --rtol <tol>                Relative tolerance (default: 0.1)\n";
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

// Forward substitution to solve (I - A) * T = I for lower triangular A
// Returns T = (I - A)^{-1}
torch::Tensor forward_substitution_reference(const torch::Tensor& A, const torch::Tensor& beta) {
    // A is (chunk_size, chunk_size), strictly lower triangular (diagonal is 0)
    // beta is (chunk_size,)
    // We solve: T[i,:] = (I[i,:] + sum_{j<i} beta[i] * A[i,j] * T[j,:]) for each row i

    int64_t chunk_size = A.size(0);
    auto options = A.options();

    // Start with identity
    torch::Tensor T = torch::eye(chunk_size, options);

    // Forward substitution row by row
    for (int64_t i = 1; i < chunk_size; i++) {
        float beta_i = beta[i].item<float>();
        for (int64_t j = 0; j < i; j++) {
            float A_ij = A[i][j].item<float>();
            // T[i,:] += beta_i * A_ij * T[j,:]
            T[i] = T[i] + beta_i * A_ij * T[j];
        }
    }

    return T;
}

// Reference implementation of compute_u_w for a single chunk
// K: (chunk_size, shape_k)
// V: (chunk_size, shape_v)
// beta: (chunk_size,)
// gate: optional (chunk_size,) - when provided, applies gating: A *= exp(gate[:,None]-gate[None,:]) for off-diag,
//       and W *= exp(gate)[:,None]
// Returns: (U, W, T) where U is (chunk_size, shape_v), W is (chunk_size, shape_k), T is the transformed matrix
// Note: W depends on beta (V head), so in the full sequence version, W has num_v_heads (not num_k_heads)
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> compute_u_w_chunk_reference(
    const torch::Tensor& K,
    const torch::Tensor& V,
    const torch::Tensor& beta,
    const std::optional<torch::Tensor>& gate = std::nullopt
) {
    auto options = K.options().dtype(torch::kFloat32);
    int64_t chunk_size = K.size(0);

    // Convert to float32 for precision
    auto K_f = K.to(torch::kFloat32);
    auto V_f = V.to(torch::kFloat32);
    auto beta_f = beta.to(torch::kFloat32);

    // Step 1: Compute A = tril(K @ K^T), strictly lower triangular
    auto KKT = torch::mm(K_f, K_f.t());
    auto A = torch::tril(KKT, -1);

    // Apply gating on A: A *= exp(gate[:,None] - gate[None,:]) - vectorized (diagonal is exp(0)=1)
    if (gate.has_value()) {
        auto gate_f = gate->to(torch::kFloat32);
        A = A * torch::exp(gate_f.unsqueeze(1) - gate_f.unsqueeze(0));
    }

    // Step 2: Scale rows by beta, then T = (I - A)^{-1}
    A = A * beta_f.unsqueeze(1);
    auto T = torch::inverse(A + torch::eye(chunk_size, options));

    HOST_ASSERT(!torch::isnan(T).any().item<bool>(), "inverse matrix T is nan");

    // Scale columns of T by beta - vectorized
    T = T * beta_f.unsqueeze(0);

    // Step 3: U = T @ V, W = T @ K
    auto U = torch::mm(T, V_f);
    auto W = torch::mm(T, K_f);

    // Apply gating on W: multiply each row by exp(gate[row]) - vectorized
    if (gate.has_value()) {
        auto gate_f = gate->to(torch::kFloat32);
        W = W * torch::exp(gate_f).unsqueeze(1);
    }

    return std::make_tuple(U.to(K.dtype()), W.to(K.dtype()), T.to(K.dtype()));
}



// Reference implementation for full sequence (handles multiple chunks)
std::tuple<torch::Tensor, torch::Tensor> compute_u_w_reference(
    const torch::Tensor& K,      // (batch, seq_len, num_k_heads, shape_k) or (total_tokens, num_k_heads, shape_k)
    const torch::Tensor& V,      // (batch, seq_len, num_v_heads, shape_v) or (total_tokens, num_v_heads, shape_v)
    const torch::Tensor& beta,   // (batch, seq_len, num_v_heads) or (total_tokens, num_v_heads)
    int64_t chunk_size,
    const std::vector<int>& cu_seqlens = {},  // For varlen mode
    const std::optional<torch::Tensor>& gate = std::nullopt  // Same shape as beta, float32
) {
    bool is_varlen = !cu_seqlens.empty();

    // Output tensors - both U and W have num_v_heads since beta depends on V head
    torch::Tensor U = torch::zeros_like(V);  // (batch, seq_len, num_v_heads, shape_v) or (total_tokens, num_v_heads, shape_v)
    // W has same batch/seq/head dims as V, but uses K's feature dim (shape_k)
    torch::Tensor W;
    if (is_varlen) {
        // Varlen: (total_tokens, num_v_heads, shape_k)
        W = torch::zeros({V.size(0), V.size(1), K.size(2)}, V.options());
    } else {
        // Padded: (batch, seq_len, num_v_heads, shape_k)
        W = torch::zeros({V.size(0), V.size(1), V.size(2), K.size(3)}, V.options());
    }

    if (is_varlen) {
        // Varlen: K is (total_tokens, num_k_heads, shape_k)
        int64_t num_k_heads = K.size(1);
        int64_t num_v_heads = V.size(1);
        int64_t batch_size = static_cast<int64_t>(cu_seqlens.size() - 1);

        for (int64_t b = 0; b < batch_size; b++) {
            int64_t seq_start = cu_seqlens[b];
            int64_t seq_end = cu_seqlens[b + 1];
            int64_t seq_len = seq_end - seq_start;
            int64_t num_chunks = seq_len / chunk_size;

            for (int64_t h = 0; h < num_v_heads; h++) {
                // Map K head index for GQA
                int64_t k_head = (h * num_k_heads) / num_v_heads;

                for (int64_t c = 0; c < num_chunks; c++) {
                    int64_t chunk_start = seq_start + c * chunk_size;
                    int64_t chunk_end = std::min(chunk_start + chunk_size, seq_end);


                    // Extract chunk data
                    auto K_chunk = K.slice(0, chunk_start, chunk_end).select(1, k_head);  // (chunk_size, shape_k)
                    auto V_chunk = V.slice(0, chunk_start, chunk_end).select(1, h);  // (chunk_size, shape_v)
                    // beta/gate: (total_tokens, num_v_heads) -> slice seq, then select head
                    auto beta_chunk = beta.slice(0, chunk_start, chunk_end).select(1, h);  // (chunk_size,)
                    std::optional<torch::Tensor> gate_chunk = gate.has_value()
                        ? std::optional<torch::Tensor>(gate->slice(0, chunk_start, chunk_end).select(1, h).to(torch::kFloat32))
                        : std::nullopt;

                    // Compute U and W for this chunk
                    auto [U_chunk, W_chunk, T_chunk] = compute_u_w_chunk_reference(K_chunk, V_chunk, beta_chunk, gate_chunk);

                    // Store results - W uses h (V head index) since beta depends on V head
                    U.slice(0, chunk_start, chunk_end).select(1, h).copy_(U_chunk);
                    W.slice(0, chunk_start, chunk_end).select(1, h).copy_(W_chunk);
                }

            if (seq_len % chunk_size != 0) {
                int64_t last_chunk_start = num_chunks * chunk_size;
                int64_t last_chunk_global_start = seq_start + last_chunk_start;

                auto K_chunk = K.slice(0, last_chunk_global_start, seq_end).select(1, k_head);  // (chunk_size, shape_k)
                auto V_chunk = V.slice(0, last_chunk_global_start, seq_end).select(1, h);  // (chunk_size, shape_v)
                // beta/gate: (total_tokens, num_v_heads) -> slice last chunk, select head
                auto beta_chunk = beta.slice(0, last_chunk_global_start, seq_end).select(1, h);  // (chunk_size,)
                std::optional<torch::Tensor> gate_chunk = gate.has_value()
                    ? std::optional<torch::Tensor>(gate->slice(0, last_chunk_global_start, seq_end).select(1, h).to(torch::kFloat32))
                    : std::nullopt;

                // Compute U and W for this chunk
                auto [U_chunk, W_chunk, T_chunk] = compute_u_w_chunk_reference(K_chunk, V_chunk, beta_chunk, gate_chunk);
                // Store results - W uses h (V head index) since beta depends on V head
                U.slice(0, last_chunk_global_start, seq_end).select(1, h).copy_(U_chunk);
                W.slice(0, last_chunk_global_start, seq_end).select(1, h).copy_(W_chunk);
            }
            }
        }
    } else {
        // Padded: K is (batch, seq_len, num_k_heads, shape_k)
        int64_t batch_size = K.size(0);
        int64_t seq_len = K.size(1);
        int64_t num_k_heads = K.size(2);
        int64_t num_v_heads = V.size(2);
        int64_t num_chunks = seq_len / chunk_size;

        for (int64_t b = 0; b < batch_size; b++) {
            for (int64_t h = 0; h < num_v_heads; h++) {
                // Map K head index for GQA
                int64_t k_head = (h * num_k_heads) / num_v_heads;

                for (int64_t c = 0; c < num_chunks; c++) {
                    int64_t chunk_start = c * chunk_size;
                    int64_t chunk_end = chunk_start + chunk_size;

                    // Extract chunk data
                    auto K_chunk = K[b].slice(0, chunk_start, chunk_end).select(1, k_head);  // (chunk_size, shape_k)
                    auto V_chunk = V[b].slice(0, chunk_start, chunk_end).select(1, h);  // (chunk_size, shape_v)
                    // beta/gate: (batch, seq_len, num_v_heads) -> slice seq, then select head
                    auto beta_chunk = beta[b].slice(0, chunk_start, chunk_end).select(1, h);  // (chunk_size,)
                    std::optional<torch::Tensor> gate_chunk = gate.has_value()
                        ? std::optional<torch::Tensor>((*gate)[b].slice(0, chunk_start, chunk_end).select(1, h).to(torch::kFloat32))
                        : std::nullopt;

                    // Compute U and W for this chunk
                    auto [U_chunk, W_chunk, T_chunk] = compute_u_w_chunk_reference(K_chunk, V_chunk, beta_chunk, gate_chunk);

                    // if (c == 0 && h == 0 && b == 0) {
                    //     test_utils::inspect_tensor(U_chunk, 63 * 128, 63 * 128 + 8);
                    // }
                    // Store results - W uses h (V head index) since beta depends on V head
                    U[b].slice(0, chunk_start, chunk_end).select(1, h).copy_(U_chunk);
                    W[b].slice(0, chunk_start, chunk_end).select(1, h).copy_(W_chunk);
                }

                if (seq_len % chunk_size != 0) {
                    int64_t last_chunk_start = num_chunks * chunk_size;

                    auto K_chunk = K[b].slice(0, last_chunk_start, seq_len).select(1, k_head);  // (chunk_size, shape_k)
                    auto V_chunk = V[b].slice(0, last_chunk_start, seq_len).select(1, h);  // (chunk_size, shape_v)
                    auto beta_chunk = beta[b].slice(0, last_chunk_start, seq_len).select(1, h);  // (chunk_size,)
                    std::optional<torch::Tensor> gate_chunk = gate.has_value()
                        ? std::optional<torch::Tensor>((*gate)[b].slice(0, last_chunk_start, seq_len).select(1, h).to(torch::kFloat32))
                        : std::nullopt;

                    // Compute U and W for this chunk
                    auto [U_chunk, W_chunk, T_chunk] = compute_u_w_chunk_reference(K_chunk, V_chunk, beta_chunk, gate_chunk);

                    // Store results - W uses h (V head index) since beta depends on V head
                    U[b].slice(0, last_chunk_start, seq_len).select(1, h).copy_(U_chunk);
                    W[b].slice(0, last_chunk_start, seq_len).select(1, h).copy_(W_chunk);
                }
            }
        }
    }

    return std::make_tuple(U, W);
}

// Test padded (fixed length) mode
bool test_padded_mode(const ChunkedTestShape& shape, const TestConfig& config) {
    std::cout << "\n--- Testing Padded Mode: " << shape.description << " ---\n";

    try {
        torch::Device device = torch::kCUDA;
        torch::TensorOptions bf16_opts = torch::TensorOptions().dtype(torch::kBFloat16).device(device);

        cudaStream_t stream;
        CUDA_CHECK(cudaStreamCreate(&stream));

        // Create input tensors - 4D for padded mode: (batch, seq_len, num_heads, head_dim)
        torch::Tensor K = torch::normal(0, 0.3, {shape.batch_size, shape.seq_len, shape.num_k_heads, shape.shape_k}, std::nullopt, bf16_opts);
        // test_utils::inspect_tensor(K, 15);
        torch::Tensor V = torch::normal(0, 0.3, {shape.batch_size, shape.seq_len, shape.num_v_heads, shape.shape_v}, std::nullopt, bf16_opts);

        // Beta tensor: init as (batch, seq_len, num_v_heads), transpose in place for kernel
        torch::Tensor beta = torch::normal(0, 0.3, {shape.batch_size, shape.seq_len, shape.num_v_heads}, std::nullopt, bf16_opts);
        torch::Tensor beta_ref = beta.clone().transpose(1, 2).contiguous();
        
        // Gate tensor: (batch, seq_len, num_v_heads), float32 - transpose in place for kernel
        torch::Tensor gate = torch::normal(0, 0.2, {shape.batch_size, shape.seq_len, shape.num_v_heads}, std::nullopt, torch::TensorOptions().dtype(torch::kFloat32).device(device));
        // Output tensors - both U and W have num_v_heads since beta depends on V head
        torch::Tensor U = torch::zeros({shape.batch_size, shape.seq_len, shape.num_v_heads, shape.shape_v}, bf16_opts);
        torch::Tensor W = torch::zeros({shape.batch_size, shape.seq_len, shape.num_v_heads, shape.shape_k}, bf16_opts);

        

        std::optional<torch::Tensor> gate_ref =
            config.use_gate ? std::optional<torch::Tensor>(gate) : std::nullopt;
        // Compute reference - reference expects (batch, seq_len, num_v_heads)
        auto [ref_U, ref_W] = compute_u_w_reference(K, V, beta, shape.chunk_size, {}, gate_ref);

        // Create custom tensors - beta and gate start as (batch, seq_len, num_v_heads)
        custom::Tensor k_custom = from_torch_tensor(K);
        custom::Tensor v_custom = from_torch_tensor(V);
        custom::Tensor u_custom = from_torch_tensor(U);
        custom::Tensor w_custom = from_torch_tensor(W);
        custom::Tensor beta_custom = from_torch_tensor(beta);
        custom::Tensor gate_custom = from_torch_tensor(gate);


        // Transpose beta and gate in place to (batch, num_v_heads, seq_len) for TMA layout
        custom::Tensor beta_custom_mn = tiny_infer::jit::transpose_to_mn_major(beta_custom, stream, 128);
        std::optional<custom::Tensor> gate_opt;
        if (config.use_gate) {
            custom::Tensor gate_custom_mn = tiny_infer::jit::transpose_to_mn_major(gate_custom, stream, 128);
            gate_opt.emplace(std::move(gate_custom_mn));
        }

        // Run kernel
        if (config.verbose) {
            std::cout << "K shape: " << shape_to_string(K.sizes().vec()) << "\n";
            std::cout << "V shape: " << shape_to_string(V.sizes().vec()) << "\n";
            std::cout << "Beta shape: " << shape_to_string(beta.sizes().vec()) << "\n";
            std::cout << "U shape: " << shape_to_string(U.sizes().vec()) << "\n";
            std::cout << "W shape: " << shape_to_string(W.sizes().vec()) << "\n";
            if (gate_opt.has_value()) {
                std::cout << "Gate shape: " << shape_to_string(gate.sizes().vec()) << "\n";
                std::cout << " gate strides :" << gate.stride(0) << ", " << gate.stride(1) << ", " <<gate.stride(2) << "\n";
            }
        }
        auto start = std::chrono::high_resolution_clock::now();

        // beta is (batch_size, num_v_heads, seq_len)
        std::optional<custom::Tensor> cu_seqlens_opt = std::nullopt;
        std::optional<custom::Tensor> chunk_indices_opt = std::nullopt;
        sm90_bf16_compute_u_w(
            k_custom, v_custom, u_custom, w_custom, beta_custom_mn, gate_opt,
            "kvt",  // compiled_dims
            stream,
            cu_seqlens_opt,  // cu_seqlens empty for padded
            chunk_indices_opt,
            static_cast<uint32_t>(shape.chunk_size)
        );

        CUDA_CHECK(cudaStreamSynchronize(stream));

        auto end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);

        std::cout << "Kernel execution time: " << duration.count() << " us\n";

        test_utils::inspect_tensor(u_custom, 63 * shape.num_v_heads * shape.shape_v + 64, 63 * shape.num_v_heads * shape.shape_v + 74);
        test_utils::inspect_tensor(ref_U, 63 * shape.num_v_heads * shape.shape_v + 64, 63 * shape.num_v_heads * shape.shape_v + 74);
        // Compare results
        std::cout << "Checking U:\n";
        bool u_passed = check_tensor_close<__nv_bfloat16>(ref_U, u_custom, config.atol, config.rtol);

        std::cout << "Checking W:\n";
        bool w_passed = check_tensor_close<__nv_bfloat16>(ref_W, w_custom, config.atol, config.rtol);

        

        CUDA_CHECK(cudaStreamDestroy(stream));

        return u_passed && w_passed;

    } catch (const std::exception& e) {
        std::cerr << "\033[0;31mError: " << e.what() << "\033[0m\n";
        return false;
    }
}

// Varlen-specific test configurations with more batches for proper jagged testing
struct VarlenTestShape {
    int64_t batch_size;         // Number of sequences (should be larger to test scheduling)
    int64_t min_chunks;         // Minimum chunks per sequence
    int64_t max_chunks;         // Maximum chunks per sequence
    int64_t num_k_heads;
    int64_t num_v_heads;
    int64_t shape_k;
    int64_t shape_v;
    int64_t chunk_size;
    const char* description;
};

// Varlen test shape with explicit sequence lengths (supports partial chunks)
struct VarlenPartialTestShape {
    std::vector<int> seq_lengths;
    int64_t num_k_heads;
    int64_t num_v_heads;
    int64_t shape_k;
    int64_t shape_v;
    int64_t chunk_size;
    const char* description;
};

static const std::vector<VarlenTestShape> varlen_test_shapes = {
    // Highly jagged sequences
    {8, 1, 6, 4, 8, 128, 128, 64, "Jagged 8 seqs (1-6 chunks each)"},
    {16, 1, 8, 4, 8, 128, 128, 64, "Jagged 16 seqs (1-8 chunks each)"},
    {32, 1, 4, 4, 8, 128, 128, 64, "Many short jagged (32 seqs, 1-4 chunks)"},

    // GQA with jagged
    {8, 1, 5, 8, 16, 128, 128, 64, "GQA 4:1 jagged (8 seqs)"},
    {12, 2, 6, 16, 32, 128, 128, 64, "GQA 4:1 jagged (12 seqs, 2-6 chunks)"},

    // Stress test with many sequences
    {64, 1, 3, 4, 16, 128, 128, 64, "Stress test (64 seqs, 1-3 chunks)"},
};

// Varlen test shapes with partial chunks (seq_len not multiple of chunk_size)
static const std::vector<VarlenPartialTestShape> varlen_partial_test_shapes = {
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

        // Generate truly random, jagged sequence lengths
        // Each sequence gets a random number of chunks between min_chunks and max_chunks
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
        for (int64_t b = 0; b < shape.batch_size; b++) {
            int num_chunks = chunk_dist(rng);
            seq_lens[b] = num_chunks * static_cast<int>(shape.chunk_size);
            total_tokens += seq_lens[b];
            cu_seqlens[b + 1] = static_cast<int>(total_tokens);
        }

        auto cu_seqlens_tensor = custom::Tensor({cu_seqlens.size()}, cu_seqlens.data(), true, 0, TensorDType::INT32);
        cu_seqlens_tensor.device = -1;
        cu_seqlens_tensor = cu_seqlens_tensor.to(0);
        std::optional<custom::Tensor> cu_seqlens_opt;
        cu_seqlens_opt.emplace(std::move(cu_seqlens_tensor));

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
        torch::Tensor K = torch::normal(0, 0.3, {total_tokens, shape.num_k_heads, shape.shape_k}, std::nullopt, bf16_opts);
        torch::Tensor V = torch::normal(0, 0.3, {total_tokens, shape.num_v_heads, shape.shape_v}, std::nullopt, bf16_opts);

        // Beta tensor: (total_tokens, num_v_heads) - layout expected by kernel
        torch::Tensor beta = torch::normal(0, 0.3, {total_tokens, shape.num_v_heads}, std::nullopt, bf16_opts);
        // Gate tensor: (total_tokens, num_v_heads), float32 - layout expected by kernel
        torch::Tensor gate = torch::normal(0, 0.2, {total_tokens, shape.num_v_heads}, std::nullopt, torch::TensorOptions().dtype(torch::kFloat32).device(device));

        // Output tensors - both U and W have num_v_heads since beta depends on V head
        torch::Tensor U = torch::zeros({total_tokens, shape.num_v_heads, shape.shape_v}, bf16_opts);
        torch::Tensor W = torch::zeros({total_tokens, shape.num_v_heads, shape.shape_k}, bf16_opts);


        std::optional<torch::Tensor> gate_ref =
            config.use_gate ? std::optional<torch::Tensor>(gate) : std::nullopt;
        // Compute reference
        auto [ref_U, ref_W] = compute_u_w_reference(K, V, beta, shape.chunk_size, cu_seqlens, gate_ref);

        // Create custom tensors
        custom::Tensor k_custom = from_torch_tensor(K);
        custom::Tensor v_custom = from_torch_tensor(V);
        custom::Tensor u_custom = from_torch_tensor(U);
        custom::Tensor w_custom = from_torch_tensor(W);
        custom::Tensor beta_custom = from_torch_tensor(beta);
        custom::Tensor gate_custom = from_torch_tensor(gate);
        std::optional<custom::Tensor> gate_opt = std::nullopt;
        
        if (config.use_gate) {
            custom::Tensor gate_custom_mn = tiny_infer::jit::transpose_to_mn_major(gate_custom, stream, 128);
            gate_opt.emplace(std::move(gate_custom_mn));
        }
        custom::Tensor beta_custom_mn = tiny_infer::jit::transpose_to_mn_major(beta_custom, stream, 128);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (config.verbose) {
            std::cout << "K shape: " << shape_to_string(K.sizes().vec()) << "\n";
            std::cout << "V shape: " << shape_to_string(V.sizes().vec()) << "\n";
            std::cout << "Beta^T shape: " << beta_custom_mn.shape_to_string() << "\n";
            std::cout << "U shape: " << shape_to_string(U.sizes().vec()) << "\n";
            std::cout << "W shape: " << shape_to_string(W.sizes().vec()) << "\n";
            if (gate_opt.has_value()) {
                std::cout << "Gate^T shape: " << gate_opt->shape_to_string() << "\n";
            }
        }
        // Run kernel
        auto start = std::chrono::high_resolution_clock::now();

        std::vector<int> chunk_indices = prepare_chunk_indices(cu_seqlens, static_cast<int>(shape.chunk_size));
        custom::Tensor d_chunk_indices = custom::Tensor({chunk_indices.size()}, chunk_indices.data(), true, 0, TensorDType::INT32, Major::K);
        std::optional<custom::Tensor> chunk_indices_opt;
        chunk_indices_opt.emplace(std::move(d_chunk_indices));

        sm90_bf16_compute_u_w(
            k_custom, v_custom, u_custom, w_custom, beta_custom_mn, gate_opt,
            "kv",  // compiled_dims
            stream,
            cu_seqlens_opt,
            chunk_indices_opt,
            static_cast<uint32_t>(shape.chunk_size)
        );

        CUDA_CHECK(cudaStreamSynchronize(stream));
        auto end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);

        std::cout << "Kernel execution time: " << duration.count() << " us\n";

        // Compare results

        test_utils::inspect_tensor(u_custom, 63 * shape.shape_v, 63 * shape.shape_v + 8);
        test_utils::inspect_tensor(ref_U, 63 * shape.shape_k, 63 * shape.shape_k + 8);
        std::cout << "Checking U:\n";
        bool u_passed = check_tensor_close<__nv_bfloat16>(ref_U, u_custom, config.atol, config.rtol);

        std::cout << "Checking W:\n";
        bool w_passed = check_tensor_close<__nv_bfloat16>(ref_W, w_custom, config.atol, config.rtol);

        CUDA_CHECK(cudaStreamDestroy(stream));

        return u_passed && w_passed;

    } catch (const std::exception& e) {
        std::cerr << "\033[0;31mError: " << e.what() << "\033[0m\n";
        return false;
    }
}

// Test varlen mode with explicit sequence lengths (including partial chunks)
bool test_varlen_partial_function(const VarlenPartialTestShape& shape, const TestConfig& config) {
    std::cout << "\n--- Testing Varlen Partial Function: " << shape.description << " ---\n";

    try {
        torch::Device device = torch::kCUDA;
        torch::TensorOptions bf16_opts = torch::TensorOptions().dtype(torch::kBFloat16).device(device);

        cudaStream_t stream;
        CUDA_CHECK(cudaStreamCreate(&stream));

        const int64_t batch_size = static_cast<int64_t>(shape.seq_lengths.size());
        std::vector<int> cu_seqlens(batch_size + 1);
        cu_seqlens[0] = 0;

        int64_t total_tokens = 0;
        for (int64_t b = 0; b < batch_size; b++) {
            total_tokens += shape.seq_lengths[b];
            cu_seqlens[b + 1] = static_cast<int>(total_tokens);
        }

        auto cu_seqlens_tensor = custom::Tensor({cu_seqlens.size()}, cu_seqlens.data(), true, 0, TensorDType::INT32);
        cu_seqlens_tensor.device = -1;
        cu_seqlens_tensor = cu_seqlens_tensor.to(0);
        std::optional<custom::Tensor> cu_seqlens_opt;
        cu_seqlens_opt.emplace(std::move(cu_seqlens_tensor));

        if (config.verbose) {
            std::cout << "Sequence lengths: [";
            for (size_t i = 0; i < shape.seq_lengths.size(); i++) {
                std::cout << shape.seq_lengths[i];
                if (i + 1 < shape.seq_lengths.size()) std::cout << ", ";
            }
            std::cout << "]\n";
            std::cout << "Total tokens: " << total_tokens << "\n";
        }

        torch::Tensor K = torch::normal(0, 0.3, {total_tokens, shape.num_k_heads, shape.shape_k}, std::nullopt, bf16_opts);
        torch::Tensor V = torch::normal(0, 0.3, {total_tokens, shape.num_v_heads, shape.shape_v}, std::nullopt, bf16_opts);
        torch::Tensor beta = torch::normal(0, 0.3, {total_tokens, shape.num_v_heads}, std::nullopt, bf16_opts);
        torch::Tensor gate = torch::normal(0, 0.2, {total_tokens, shape.num_v_heads}, std::nullopt,
                                           torch::TensorOptions().dtype(torch::kFloat32).device(device));

        torch::Tensor U = torch::zeros({total_tokens, shape.num_v_heads, shape.shape_v}, bf16_opts);
        torch::Tensor W = torch::zeros({total_tokens, shape.num_v_heads, shape.shape_k}, bf16_opts);

        std::optional<torch::Tensor> gate_ref =
            config.use_gate ? std::optional<torch::Tensor>(gate) : std::nullopt;
        auto [ref_U, ref_W] = compute_u_w_reference(K, V, beta, shape.chunk_size, cu_seqlens, gate_ref);

        custom::Tensor k_custom = from_torch_tensor(K);
        custom::Tensor v_custom = from_torch_tensor(V);
        custom::Tensor u_custom = from_torch_tensor(U);
        custom::Tensor w_custom = from_torch_tensor(W);
        custom::Tensor beta_custom = from_torch_tensor(beta);
        custom::Tensor gate_custom = from_torch_tensor(gate);
        std::optional<custom::Tensor> gate_opt = std::nullopt;

        custom::Tensor beta_custom_mn = tiny_infer::jit::transpose_to_mn_major(beta_custom, stream, 128);
        if (config.use_gate) {
            custom::Tensor gate_custom_mn = tiny_infer::jit::transpose_to_mn_major(gate_custom, stream, 128);
            gate_opt.emplace(std::move(gate_custom_mn));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        if (config.verbose) {
            std::cout << "K shape: " << shape_to_string(K.sizes().vec()) << "\n";
            std::cout << "V shape: " << shape_to_string(V.sizes().vec()) << "\n";
            std::cout << "Beta^T shape: " << beta_custom_mn.shape_to_string() << "\n";
            std::cout << "U shape: " << shape_to_string(U.sizes().vec()) << "\n";
            std::cout << "W shape: " << shape_to_string(W.sizes().vec()) << "\n";
            if (gate_opt.has_value()) {
                std::cout << "Gate^T shape: " << gate_opt->shape_to_string() << "\n";
            }
        }
        auto start = std::chrono::high_resolution_clock::now();
        std::vector<int> chunk_indices = prepare_chunk_indices(cu_seqlens, static_cast<int>(shape.chunk_size));
        custom::Tensor d_chunk_indices = custom::Tensor({chunk_indices.size()}, chunk_indices.data(), true, 0, TensorDType::INT32, Major::K);
        std::optional<custom::Tensor> chunk_indices_opt;
        chunk_indices_opt.emplace(std::move(d_chunk_indices));
        sm90_bf16_compute_u_w(
            k_custom, v_custom, u_custom, w_custom, beta_custom_mn, gate_opt,
            "kv",
            stream,
            cu_seqlens_opt,
            chunk_indices_opt,
            static_cast<uint32_t>(shape.chunk_size)
        );
        CUDA_CHECK(cudaStreamSynchronize(stream));
        auto end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
        std::cout << "Kernel execution time: " << duration.count() << " us\n";

        std::cout << "Checking U:\n";
        bool u_passed = check_tensor_close<__nv_bfloat16>(ref_U, u_custom, config.atol, config.rtol);
        std::cout << "Checking W:\n";
        bool w_passed = check_tensor_close<__nv_bfloat16>(ref_W, w_custom, config.atol, config.rtol);

        CUDA_CHECK(cudaStreamDestroy(stream));
        return u_passed && w_passed;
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
    std::cout << "GDN Chunked Kernel Testing Harness\n";
    std::cout << "(compute_u_w kernel)\n";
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

        std::cout << "\n=== Varlen Partial Chunk Tests ===\n";
        for (const auto& shape : varlen_partial_test_shapes) {
            bool result = test_varlen_partial_function(shape, config);
            if (result) {
                std::cout << "\033[0;32m[PASSED] Varlen partial: " << shape.description << "\033[0m\n";
                passed++;
            } else {
                std::cout << "\033[0;31m[FAILED] Varlen partial: " << shape.description << "\033[0m\n";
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