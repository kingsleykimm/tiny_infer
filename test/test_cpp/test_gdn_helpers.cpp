/*
 * GDN Helper Kernels Testing Harness
 *
 * Tests:
 *   1. chunk_local_cumsum kernel (fixed length and varlen modes, headfirst and seqfirst)
 *   2. fused_gdn_gating_kernel
 *
 * Usage:
 *   ./test_gdn_helpers [--verbose]
 */

#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <torch/torch.h>

#include "test_utils.h"
#include <tiny_infer/kernels/gdn_helpers.cuh>
#include <tiny_infer/jit/utils/common.hpp>
#include <tiny_infer/kernels_api.h>

using test_utils::check_tensor_close;
using test_utils::shape_to_string;
using test_utils::from_torch_tensor;

struct HelperTestConfig {
    bool verbose = false;
    float atol = 1e-4f;
    float rtol = 1e-3f;
};

// ============================================================================
// chunk_local_cumsum tests
// ============================================================================

// CPU reference for chunk-local inclusive cumsum
// Input: (total_seq, num_heads) bf16 -> Output: (total_seq, num_heads) float32
// Within each chunk of chunk_size, compute inclusive prefix sum independently
torch::Tensor chunk_local_cumsum_reference(
    const torch::Tensor& g,       // (total_seq, num_heads) bf16
    int64_t chunk_size,
    const std::vector<int>* cu_seqlens = nullptr  // nullptr for fixed length
) {
    auto g_float = g.to(torch::kFloat32).cpu();
    auto output = torch::zeros_like(g_float);
    
    
    if (cu_seqlens != nullptr) {
        int64_t total_seq = g.size(0);
        int64_t num_heads = g.size(1);
        auto g_acc = g_float.accessor<float, 2>();
        auto out_acc = output.accessor<float, 2>();
        // Varlen: each sequence has its own chunks
        int64_t batch_size = static_cast<int64_t>(cu_seqlens->size() - 1);
        for (int64_t b = 0; b < batch_size; b++) {
            int64_t seq_start = (*cu_seqlens)[b];
            int64_t seq_end = (*cu_seqlens)[b + 1];
            int64_t seq_len = seq_end - seq_start;
            int64_t num_chunks = (seq_len + chunk_size - 1) / chunk_size;

            for (int64_t h = 0; h < num_heads; h++) {
                for (int64_t c = 0; c < num_chunks; c++) {
                    int64_t chunk_start = seq_start + c * chunk_size;
                    int64_t chunk_end = std::min(chunk_start + chunk_size, seq_end);
                    float cumsum = 0.f;
                    for (int64_t t = chunk_start; t < chunk_end; t++) {
                        cumsum += g_acc[t][h];
                        out_acc[t][h] = cumsum;
                    }
                }
            }
        }
    } else {
        size_t batch_size = g.size(0);
        size_t seq_len = g.size(1);
        size_t num_heads = g.size(2);
        auto g_acc = g_float.accessor<float, 3>();
        auto out_acc = output.accessor<float, 3>();
        // Fixed length: treat as one long sequence per batch
        const int64_t num_chunks = (seq_len + chunk_size - 1) / chunk_size;

        for (int64_t b = 0; b < batch_size; b++) {
        for (int64_t h = 0; h < num_heads; h++) {
            for (int64_t c = 0; c < num_chunks; c++) {
                int64_t chunk_start = c * chunk_size;
                int64_t chunk_end = std::min<int64_t>(chunk_start + chunk_size, seq_len);
                float cumsum = 0.f;
                for (int64_t t = chunk_start; t < chunk_end; t++) {
                    cumsum += g_acc[b][t][h];
                    out_acc[b][t][h] = cumsum;
                }
            }
        }
    }
    }
    return output.to(g.device());
}

// Helper: transpose (batch, seq_len, num_heads) -> (batch * num_heads, seq_len) for seqfirst tests
torch::Tensor to_seqfirst_layout(const torch::Tensor& g_headfirst, int batch_size, int seq_len, int num_heads) {
    // g_headfirst: (batch_size, seq_len, num_heads)
    // permute to (batch_size, num_heads, seq_len) then reshape to (batch_size * num_heads, seq_len)
    return g_headfirst.permute({0, 2, 1}).contiguous();
}

// Helper: convert seqfirst (batch * num_heads, seq_len) -> headfirst (batch, seq_len, num_heads)
torch::Tensor from_seqfirst_layout(const torch::Tensor& g_seqfirst, int batch_size, int seq_len, int num_heads) {
    return g_seqfirst.view({batch_size, num_heads, seq_len}).permute({0, 2, 1}).contiguous();
}

// For varlen: seqfirst layout is (num_heads, total_tokens) -- head is outer dim, tokens are contiguous
torch::Tensor to_seqfirst_layout_varlen(const torch::Tensor& g_headfirst) {
    // g_headfirst: (total_tokens, num_heads)
    // seqfirst: (num_heads, total_tokens)
    return g_headfirst.t().contiguous();
}

// For varlen: convert seqfirst (num_heads, total_tokens) -> headfirst (total_tokens, num_heads)
torch::Tensor from_seqfirst_layout_varlen(const torch::Tensor& g_seqfirst) {
    return g_seqfirst.t().contiguous();
}

// --------------------------------------------------------------------------
// Headfirst tests (original layout)
// --------------------------------------------------------------------------

bool test_cumsum_headfirst_fixed_length(const HelperTestConfig& config) {
    std::cout << "\n--- Testing chunk_local_cumsum headfirst (fixed length) ---\n";
    try {
        int batch_size = 2;
        int seq_len = 256;
        int num_heads = 8;
        int chunk_size = 64;
        int total_seq = batch_size * seq_len;

        torch::Device device = torch::kCUDA;
        auto f32_opts = torch::TensorOptions().dtype(torch::kFloat32).device(device);

        // Input gate values in headfirst layout: (total_seq, num_heads)
        torch::Tensor g = torch::randn({batch_size, seq_len, num_heads}, f32_opts) * 0.3f;

        // Reference
        torch::Tensor ref_output = chunk_local_cumsum_reference(g, chunk_size);

        // Kernel output
        auto g_custom = test_utils::from_torch_tensor(g);
        cudaStream_t stream;
        CUDA_CHECK(cudaStreamCreate(&stream));

        tiny_infer::kernels::gdn_helpers_impl::chunk_local_cumsum_kernel_launch_headfirst<float>(
            g.data_ptr<float>(), g_custom.get_data<float>(), batch_size, seq_len, num_heads, nullptr, nullptr, 0, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        bool passed = check_tensor_close<float>(ref_output, g_custom, config.atol, config.rtol);

        if (config.verbose) {
            std::cout << "Reference (first 10): ";
            test_utils::inspect_tensor(ref_output, 10);
            std::cout << "Kernel (first 10): ";
            test_utils::inspect_tensor(g_custom, 10);
        }

        CUDA_CHECK(cudaStreamDestroy(stream));
        return passed;
    } catch (const std::exception& e) {
        std::cerr << "\033[0;31mError: " << e.what() << "\033[0m\n";
        return false;
    }
}

bool test_cumsum_headfirst_varlen(const HelperTestConfig& config) {
    std::cout << "\n--- Testing chunk_local_cumsum headfirst (varlen) ---\n";
    try {
        std::vector<int> seq_lengths = {128, 64, 192, 96};
        int num_heads = 8;
        int chunk_size = 64;

        std::vector<int> cu_seqlens(seq_lengths.size() + 1);
        cu_seqlens[0] = 0;
        int total_tokens = 0;
        for (size_t i = 0; i < seq_lengths.size(); i++) {
            total_tokens += seq_lengths[i];
            cu_seqlens[i + 1] = total_tokens;
        }
        int batch_size = static_cast<int>(seq_lengths.size());

        torch::Device device = torch::kCUDA;
        auto bf16_opts = torch::TensorOptions().dtype(torch::kBFloat16).device(device);
        auto f32_opts = torch::TensorOptions().dtype(torch::kFloat32).device(device);

        torch::Tensor g = torch::randn({total_tokens, num_heads}, bf16_opts) * 0.3f;
        torch::Tensor ref_output = chunk_local_cumsum_reference(g, chunk_size, &cu_seqlens);

        std::vector<int> chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size);
        int num_chunks = static_cast<int>(chunk_indices.size() / 2);

        int* d_cu_seqlens = nullptr;
        int* d_chunk_indices = nullptr;
        CUDA_CHECK(cudaMalloc(&d_cu_seqlens, cu_seqlens.size() * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_chunk_indices, chunk_indices.size() * sizeof(int)));
        CUDA_CHECK(cudaMemcpy(d_cu_seqlens, cu_seqlens.data(), cu_seqlens.size() * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_chunk_indices, chunk_indices.data(), chunk_indices.size() * sizeof(int), cudaMemcpyHostToDevice));

        torch::Tensor kernel_output = torch::zeros({total_tokens, num_heads}, f32_opts);

        cudaStream_t stream;
        CUDA_CHECK(cudaStreamCreate(&stream));

        tiny_infer::kernels::gdn_helpers_impl::chunk_local_cumsum_kernel_launch_headfirst<__nv_bfloat16>(
            reinterpret_cast<__nv_bfloat16*>(g.data_ptr<at::BFloat16>()),
            kernel_output.data_ptr<float>(),
            batch_size, 0, num_heads,
            d_cu_seqlens, d_chunk_indices, num_chunks,
            stream
        );
        CUDA_CHECK(cudaStreamSynchronize(stream));

        bool passed = check_tensor_close(ref_output, kernel_output, config.atol, config.rtol);

        if (config.verbose) {
            std::cout << "Sequence lengths: [";
            for (size_t i = 0; i < seq_lengths.size(); i++) {
                std::cout << seq_lengths[i];
                if (i < seq_lengths.size() - 1) std::cout << ", ";
            }
            std::cout << "]\n";
            std::cout << "Reference (first 10): ";
            test_utils::inspect_tensor(ref_output, 10);
            std::cout << "Kernel (first 10): ";
            test_utils::inspect_tensor(kernel_output, 10);
        }

        CUDA_CHECK(cudaFree(d_cu_seqlens));
        CUDA_CHECK(cudaFree(d_chunk_indices));
        CUDA_CHECK(cudaStreamDestroy(stream));
        return passed;
    } catch (const std::exception& e) {
        std::cerr << "\033[0;31mError: " << e.what() << "\033[0m\n";
        return false;
    }
}

bool test_cumsum_headfirst_partial_chunks(const HelperTestConfig& config) {
    std::cout << "\n--- Testing chunk_local_cumsum headfirst (partial chunks, varlen) ---\n";
    try {
        std::vector<int> seq_lengths = {100, 45, 130, 70};
        int num_heads = 4;
        int chunk_size = 64;

        std::vector<int> cu_seqlens(seq_lengths.size() + 1);
        cu_seqlens[0] = 0;
        int total_tokens = 0;
        for (size_t i = 0; i < seq_lengths.size(); i++) {
            total_tokens += seq_lengths[i];
            cu_seqlens[i + 1] = total_tokens;
        }
        int batch_size = static_cast<int>(seq_lengths.size());

        torch::Device device = torch::kCUDA;
        auto bf16_opts = torch::TensorOptions().dtype(torch::kBFloat16).device(device);
        auto f32_opts = torch::TensorOptions().dtype(torch::kFloat32).device(device);

        torch::Tensor g = torch::randn({total_tokens, num_heads}, bf16_opts) * 0.3f;
        torch::Tensor ref_output = chunk_local_cumsum_reference(g, chunk_size, &cu_seqlens);

        std::vector<int> chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size);
        int num_chunks = static_cast<int>(chunk_indices.size() / 2);

        int* d_cu_seqlens = nullptr;
        int* d_chunk_indices = nullptr;
        CUDA_CHECK(cudaMalloc(&d_cu_seqlens, cu_seqlens.size() * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_chunk_indices, chunk_indices.size() * sizeof(int)));
        CUDA_CHECK(cudaMemcpy(d_cu_seqlens, cu_seqlens.data(), cu_seqlens.size() * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_chunk_indices, chunk_indices.data(), chunk_indices.size() * sizeof(int), cudaMemcpyHostToDevice));

        torch::Tensor kernel_output = torch::zeros({total_tokens, num_heads}, f32_opts);

        cudaStream_t stream;
        CUDA_CHECK(cudaStreamCreate(&stream));

        tiny_infer::kernels::gdn_helpers_impl::chunk_local_cumsum_kernel_launch_headfirst<__nv_bfloat16>(
            reinterpret_cast<__nv_bfloat16*>(g.data_ptr<at::BFloat16>()),
            kernel_output.data_ptr<float>(),
            batch_size, 0, num_heads,
            d_cu_seqlens, d_chunk_indices, num_chunks,
            stream
        );
        CUDA_CHECK(cudaStreamSynchronize(stream));

        bool passed = check_tensor_close(ref_output, kernel_output, config.atol, config.rtol);

        if (config.verbose) {
            std::cout << "Sequence lengths (partial): [";
            for (size_t i = 0; i < seq_lengths.size(); i++) {
                std::cout << seq_lengths[i];
                if (i < seq_lengths.size() - 1) std::cout << ", ";
            }
            std::cout << "]\n";
        }

        CUDA_CHECK(cudaFree(d_cu_seqlens));
        CUDA_CHECK(cudaFree(d_chunk_indices));
        CUDA_CHECK(cudaStreamDestroy(stream));
        return passed;
    } catch (const std::exception& e) {
        std::cerr << "\033[0;31mError: " << e.what() << "\033[0m\n";
        return false;
    }
}

// --------------------------------------------------------------------------
// Seqfirst tests (MN-major input layout)
// --------------------------------------------------------------------------

bool test_cumsum_seqfirst_fixed_length(const HelperTestConfig& config) {
    std::cout << "\n--- Testing chunk_local_cumsum seqfirst (fixed length) ---\n";
    try {
        int batch_size = 2;
        int seq_len = 256;
        int num_heads = 8;
        int chunk_size = 64;
        int total_seq = batch_size * seq_len;

        torch::Device device = torch::kCUDA;
        auto bf16_opts = torch::TensorOptions().dtype(torch::kBFloat16).device(device);
        auto f32_opts = torch::TensorOptions().dtype(torch::kFloat32).device(device);

        // Generate gate in headfirst layout for reference
        torch::Tensor g_headfirst = torch::randn({batch_size, seq_len, num_heads}, f32_opts) * 0.3f;

        // Reference output is always headfirst: (total_seq, num_heads)
        torch::Tensor ref_output = chunk_local_cumsum_reference(g_headfirst, chunk_size);

        // Convert input to seqfirst (MN-major) layout: (batch * num_heads, seq_len)
        torch::Tensor g_seqfirst = to_seqfirst_layout(g_headfirst, batch_size, seq_len, num_heads);

        // Kernel output in headfirst layout: (total_seq, num_heads)
        auto g_custom = test_utils::from_torch_tensor(g_seqfirst);

        cudaStream_t stream;
        CUDA_CHECK(cudaStreamCreate(&stream));

        std::optional<custom::Tensor> cu_seqlens = std::nullopt;
        std::optional<custom::Tensor> chunk_indices_opt = std::nullopt;

        tiny_infer::kernels::chunk_local_cumsum<float>(
            g_custom, g_custom,
            batch_size, seq_len, num_heads, false,
            cu_seqlens, chunk_indices_opt, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        // Convert reference to seqfirst layout to match kernel output
        torch::Tensor ref_seqfirst = to_seqfirst_layout(ref_output, batch_size, seq_len, num_heads);
        bool passed = check_tensor_close<float>(ref_seqfirst, g_custom, config.atol, config.rtol);

        if (config.verbose) {
            std::cout << "g_headfirst shape: " << shape_to_string(g_headfirst.sizes().vec()) << "\n";
            std::cout << "g_seqfirst shape: " << shape_to_string(g_seqfirst.sizes().vec()) << "\n";
            std::cout << "Reference (first 10): ";
            test_utils::inspect_tensor(ref_output, 10);
            std::cout << "Kernel (first 10): ";
            test_utils::inspect_tensor(g_custom, 10);
        }

        CUDA_CHECK(cudaStreamDestroy(stream));
        return passed;
    } catch (const std::exception& e) {
        std::cerr << "\033[0;31mError: " << e.what() << "\033[0m\n";
        return false;
    }
}

bool test_cumsum_seqfirst_varlen(const HelperTestConfig& config) {
    std::cout << "\n--- Testing chunk_local_cumsum seqfirst (varlen) ---\n";
    try {
        std::vector<int> seq_lengths = {128, 64, 192, 96};
        int num_heads = 8;
        int chunk_size = 64;

        std::vector<int> cu_seqlens(seq_lengths.size() + 1);
        cu_seqlens[0] = 0;
        int total_tokens = 0;
        for (size_t i = 0; i < seq_lengths.size(); i++) {
            total_tokens += seq_lengths[i];
            cu_seqlens[i + 1] = total_tokens;
        }
        int batch_size = static_cast<int>(seq_lengths.size());

        torch::Device device = torch::kCUDA;

        auto f32_opts = torch::TensorOptions().dtype(torch::kFloat32).device(device);

        // Generate in headfirst layout for reference
        torch::Tensor g_headfirst = torch::randn({total_tokens, num_heads}, f32_opts) * 0.3f;
        torch::Tensor ref_output = chunk_local_cumsum_reference(g_headfirst, chunk_size, &cu_seqlens);

        // Convert to seqfirst (MN-major) layout: (num_heads, total_tokens)
        torch::Tensor g_seqfirst = to_seqfirst_layout_varlen(g_headfirst);

        std::vector<int> chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size);
        int num_chunks = static_cast<int>(chunk_indices.size() / 2);

        int* d_cu_seqlens = nullptr;
        int* d_chunk_indices = nullptr;
        CUDA_CHECK(cudaMalloc(&d_cu_seqlens, cu_seqlens.size() * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_chunk_indices, chunk_indices.size() * sizeof(int)));
        CUDA_CHECK(cudaMemcpy(d_cu_seqlens, cu_seqlens.data(), cu_seqlens.size() * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_chunk_indices, chunk_indices.data(), chunk_indices.size() * sizeof(int), cudaMemcpyHostToDevice));

        // Output is always headfirst: (total_tokens, num_heads)

        cudaStream_t stream;
        CUDA_CHECK(cudaStreamCreate(&stream));

        auto g_custom = test_utils::from_torch_tensor(g_seqfirst);

        tiny_infer::kernels::gdn_helpers_impl::chunk_local_cumsum_kernel_launch_seqfirst<float>(
            g_custom.get_data<float>(), g_custom.get_data<float>(),
            batch_size, total_tokens, num_heads,
            d_cu_seqlens, d_chunk_indices, num_chunks, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        // Convert reference to seqfirst layout to match kernel output
        torch::Tensor ref_seqfirst = to_seqfirst_layout_varlen(ref_output);
        bool passed = check_tensor_close<float>(ref_seqfirst, g_custom, config.atol, config.rtol);

        if (config.verbose) {
            std::cout << "Sequence lengths: [";
            for (size_t i = 0; i < seq_lengths.size(); i++) {
                std::cout << seq_lengths[i];
                if (i < seq_lengths.size() - 1) std::cout << ", ";
            }
            std::cout << "]\n";
            std::cout << "g_headfirst shape: " << shape_to_string(g_headfirst.sizes().vec()) << "\n";
            std::cout << "g_seqfirst shape: " << shape_to_string(g_seqfirst.sizes().vec()) << "\n";
            std::cout << "Reference (first 10): ";
            test_utils::inspect_tensor(ref_output, 10);
            std::cout << "Kernel (first 10): ";
            test_utils::inspect_tensor(g_custom, 10);
        }

        CUDA_CHECK(cudaFree(d_cu_seqlens));
        CUDA_CHECK(cudaFree(d_chunk_indices));
        CUDA_CHECK(cudaStreamDestroy(stream));
        return passed;
    } catch (const std::exception& e) {
        std::cerr << "\033[0;31mError: " << e.what() << "\033[0m\n";
        return false;
    }
}

bool test_cumsum_seqfirst_partial_chunks(const HelperTestConfig& config) {
    std::cout << "\n--- Testing chunk_local_cumsum seqfirst (partial chunks, varlen) ---\n";
    try {
        std::vector<int> seq_lengths = {100, 45, 130, 70};
        int num_heads = 4;
        int chunk_size = 64;

        std::vector<int> cu_seqlens(seq_lengths.size() + 1);
        cu_seqlens[0] = 0;
        int total_tokens = 0;
        for (size_t i = 0; i < seq_lengths.size(); i++) {
            total_tokens += seq_lengths[i];
            cu_seqlens[i + 1] = total_tokens;
        }
        int batch_size = static_cast<int>(seq_lengths.size());

        torch::Device device = torch::kCUDA;
        auto bf16_opts = torch::TensorOptions().dtype(torch::kBFloat16).device(device);
        auto f32_opts = torch::TensorOptions().dtype(torch::kFloat32).device(device);

        torch::Tensor g_headfirst = torch::randn({total_tokens, num_heads}, f32_opts) * 0.3f;
        torch::Tensor ref_output = chunk_local_cumsum_reference(g_headfirst, chunk_size, &cu_seqlens);

        torch::Tensor g_seqfirst = to_seqfirst_layout_varlen(g_headfirst);

        std::vector<int> chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size);
        int num_chunks = static_cast<int>(chunk_indices.size() / 2);

        int* d_cu_seqlens = nullptr;
        int* d_chunk_indices = nullptr;
        CUDA_CHECK(cudaMalloc(&d_cu_seqlens, cu_seqlens.size() * sizeof(int)));
        CUDA_CHECK(cudaMalloc(&d_chunk_indices, chunk_indices.size() * sizeof(int)));
        CUDA_CHECK(cudaMemcpy(d_cu_seqlens, cu_seqlens.data(), cu_seqlens.size() * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_chunk_indices, chunk_indices.data(), chunk_indices.size() * sizeof(int), cudaMemcpyHostToDevice));

        auto g_custom = test_utils::from_torch_tensor(g_seqfirst);

        cudaStream_t stream;
        CUDA_CHECK(cudaStreamCreate(&stream));

        tiny_infer::kernels::gdn_helpers_impl::chunk_local_cumsum_kernel_launch_seqfirst<float>(
            g_custom.get_data<float>(),
            g_custom.get_data<float>(),
            batch_size, total_tokens, num_heads,
            d_cu_seqlens, d_chunk_indices, num_chunks,
            stream
        );
        CUDA_CHECK(cudaStreamSynchronize(stream));

        // Convert reference to seqfirst layout to match kernel output
        torch::Tensor ref_seqfirst = to_seqfirst_layout_varlen(ref_output);
        bool passed = check_tensor_close<float>(ref_seqfirst, g_custom, config.atol, config.rtol);

        if (config.verbose) {
            std::cout << "Sequence lengths (partial): [";
            for (size_t i = 0; i < seq_lengths.size(); i++) {
                std::cout << seq_lengths[i];
                if (i < seq_lengths.size() - 1) std::cout << ", ";
            }

            test_utils::inspect_tensor(ref_seqfirst, 10);
            test_utils::inspect_tensor(g_custom, 10);
            std::cout << "]\n";
        }

        CUDA_CHECK(cudaFree(d_cu_seqlens));
        CUDA_CHECK(cudaFree(d_chunk_indices));
        CUDA_CHECK(cudaStreamDestroy(stream));
        return passed;
    } catch (const std::exception& e) {
        std::cerr << "\033[0;31mError: " << e.what() << "\033[0m\n";
        return false;
    }
}

// ============================================================================
// gdn_gating_kernel tests
// ============================================================================

// CPU reference for the GDN gating kernel
// Computes:
//   g[s,h] = -exp(A_log[h]) * softplus(a[s,h] + 1)
//   beta[s,h] = sigmoid(b[s,h])
// where softplus(x) = (1/beta_param) * log(1 + exp(beta_param * x)) if beta_param*x <= threshold, else x
// Tensor layout: A_log (num_v_heads, block_head_size=8), a/b/g/beta (seqlen, num_v_heads, block_head_size=8)
torch::Tensor gating_reference_g(
    const torch::Tensor& A_log,  // (num_v_heads, 8) bf16
    const torch::Tensor& a,      // (seqlen, num_v_heads, 8) bf16
    float beta_param = 1.0f,
    float threshold = 20.0f
) {
    auto A_f = A_log.to(torch::kFloat32).cpu();
    auto a_f = a.to(torch::kFloat32).cpu();

    int64_t seqlen = a.size(0);
    int64_t num_v_heads = a.size(1);

    auto output = torch::zeros({seqlen, num_v_heads}, torch::kFloat32);
    auto A_acc = A_f.accessor<float, 1>();
    auto a_acc = a_f.accessor<float, 2>();
    auto out_acc = output.accessor<float, 2>();

    for (int64_t s = 0; s < seqlen; s++) {
        for (int64_t h = 0; h < num_v_heads; h++) {
                float x = a_acc[s][h] + 1.0f;
                float softplus_x = (beta_param * x <= threshold)
                    ? (1.0f / beta_param) * std::log(1.0f + std::exp(beta_param * x))
                    : x;
                out_acc[s][h] = -std::exp(A_acc[h]) * softplus_x;
        }
    }
    return output.to(a.device());
}

torch::Tensor gating_reference_beta(
    const torch::Tensor& b  // (seqlen, num_v_heads, 8) bf16
) {
    auto b_f = b.to(torch::kFloat32).cpu();
    int64_t seqlen = b.size(0);
    int64_t num_v_heads = b.size(1);

    auto output = torch::zeros({seqlen, num_v_heads}, torch::kFloat32);
    auto b_acc = b_f.accessor<float, 2>();
    auto out_acc = output.accessor<float, 2>();

    for (int64_t s = 0; s < seqlen; s++) {
        for (int64_t h = 0; h < num_v_heads; h++) {
                out_acc[s][h] = 1.0f / (1.0f + std::exp(-b_acc[s][h]));
        }
    }
    return output.to(b.device());
}

bool test_gdn_gating(const HelperTestConfig& config) {
    std::cout << "\n--- Testing fused_gdn_gating_kernel ---\n";
    try {
        int batch_size = 2;
        int seqlen = 64;
        int num_v_heads = 16;
        constexpr int block_head_size = 8;
        int total_seqlen = batch_size * seqlen;
        float threshold = 20.0f;

        torch::Device device = torch::kCUDA;
        auto bf16_opts = torch::TensorOptions().dtype(torch::kBFloat16).device(device);
        auto f32_opts = torch::TensorOptions().dtype(torch::kFloat32).device(device);

        // Create inputs
        torch::Tensor A_log = torch::randn({num_v_heads}, bf16_opts) * 0.5f - 1.0f;
        torch::Tensor a = torch::randn({total_seqlen, num_v_heads}, bf16_opts) * 0.5f;
        torch::Tensor b = torch::randn({total_seqlen, num_v_heads}, bf16_opts);
        torch::Tensor dt_bias = torch::ones({num_v_heads}, bf16_opts);

        // Reference
        torch::Tensor ref_g = gating_reference_g(A_log, a, 1.0f, threshold);
        torch::Tensor ref_beta = gating_reference_beta(b);

        // Kernel outputs (float32)
        torch::Tensor kernel_g = torch::zeros({total_seqlen, num_v_heads}, f32_opts);
        torch::Tensor kernel_beta = torch::zeros({total_seqlen, num_v_heads}, f32_opts);

        cudaStream_t stream;
        CUDA_CHECK(cudaStreamCreate(&stream));


        tiny_infer::kernels::gdn_helpers_impl::fused_gdn_gating_kernel_launch<__nv_bfloat16, float>(
            reinterpret_cast<__nv_bfloat16*>(A_log.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(dt_bias.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(a.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(b.data_ptr<at::BFloat16>()),
            kernel_beta.data_ptr<float>(),
            kernel_g.data_ptr<float>(),
            num_v_heads, batch_size, seqlen,
            stream, threshold
        );
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::cout << "Checking g (gate values):\n";
        bool g_passed = check_tensor_close(ref_g, kernel_g, 0.01f, 0.01f);

        std::cout << "Checking beta (sigmoid values):\n";
        bool beta_passed = check_tensor_close(ref_beta, kernel_beta, 0.01f, 0.01f);

        if (config.verbose) {
            std::cout << "Reference g (first 10): ";
            test_utils::inspect_tensor(ref_g, 10);
            std::cout << "Kernel g (first 10): ";
            test_utils::inspect_tensor(kernel_g, 10);
            std::cout << "Reference beta (first 10): ";
            test_utils::inspect_tensor(ref_beta, 10);
            std::cout << "Kernel beta (first 10): ";
            test_utils::inspect_tensor(kernel_beta, 10);
        }

        CUDA_CHECK(cudaStreamDestroy(stream));
        return g_passed && beta_passed;
    } catch (const std::exception& e) {
        std::cerr << "\033[0;31mError: " << e.what() << "\033[0m\n";
        return false;
    }
}

// ============================================================================
// Main
// ============================================================================

int main(int argc, char** argv) {
    HelperTestConfig config;
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "--verbose") config.verbose = true;
        else if (arg == "--help" || arg == "-h") {
            std::cout << "GDN Helper Kernels Test\n";
            std::cout << "Usage: " << argv[0] << " [--verbose] [--help]\n";
            return 0;
        }
    }

    if (!torch::cuda::is_available()) {
        std::cerr << "Error: CUDA is not available\n";
        return 1;
    }

    std::cout << "============================================\n";
    std::cout << "GDN Helper Kernels Testing Harness\n";
    std::cout << "(chunk_local_cumsum + gdn_gating_kernel)\n";
    std::cout << "============================================\n";

    int passed = 0, failed = 0;

    auto run = [&](bool result, const char* name) {
        if (result) {
            std::cout << "\033[0;32m[PASSED] " << name << "\033[0m\n";
            passed++;
        } else {
            std::cout << "\033[0;31m[FAILED] " << name << "\033[0m\n";
            failed++;
        }
    };

    std::cout << "\n=== chunk_local_cumsum Tests (headfirst) ===\n";
    run(test_cumsum_headfirst_fixed_length(config), "cumsum headfirst fixed length");
    run(test_cumsum_headfirst_varlen(config), "cumsum headfirst varlen");
    run(test_cumsum_headfirst_partial_chunks(config), "cumsum headfirst partial chunks (varlen)");

    std::cout << "\n=== chunk_local_cumsum Tests (seqfirst) ===\n";
    run(test_cumsum_seqfirst_fixed_length(config), "cumsum seqfirst fixed length");
    run(test_cumsum_seqfirst_varlen(config), "cumsum seqfirst varlen");
    run(test_cumsum_seqfirst_partial_chunks(config), "cumsum seqfirst partial chunks (varlen)");

    std::cout << "\n=== gdn_gating_kernel Tests ===\n";
    run(test_gdn_gating(config), "gdn gating kernel");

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
