/*
 * GDN Chunked Forward End-to-End Testing Harness
 *
 * Validates GatedDeltaNet::chunked_forward against a composed reference
 * implementation built from the existing U/W, seq-state, and compute-O
 * reference paths used in the lower-level kernel tests.
 *
 * Reference pipeline:
 *   1. U/W:      compute_u_w_reference
 *   2. State:    state_passing_reference_padded / state_passing_reference_varlen
 *   3. Outputs:  compute_O_reference_padded / compute_O_reference_varlen
 *
 * The kernel path invokes:
 *   GatedDeltaNet::chunked_forward(query, key, value, beta, gate, cu_seqlens, chunk_indices, stream)
 *
 * We compare:
 *   - O_ref vs O_kernel
 *   - final_state_ref vs final_state_kernel
 *
 * for both padded and varlen configurations.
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

#include <c10/core/ScalarType.h>
#include <c10/core/TensorOptions.h>
#include <torch/torch.h>

#include "test_utils.h"
#include "tiny_infer/jit/utils/common.hpp"
#include "tiny_infer/kernels_api.h"

#include <tiny_infer/jit/compiler.hpp>
#include <tiny_infer/utils/dtype.h>
#include <tiny_infer/utils/tensor.h>
#include <tiny_infer/utils/utils.h>
#include <tiny_infer/model/layers/gated_delta_net.h>

using test_utils::check_tensor_close;
using test_utils::from_torch_tensor;
using test_utils::shape_to_string;

// ----------------------------------------------------------------------------- 
// Small helpers
// -----------------------------------------------------------------------------

namespace {

inline int64_t ceil_div_int64(int64_t a, int64_t b) {
    return (a + b - 1) / b;
}

// ----------------------------------------------------------------------------- 
// Shapes / config
// -----------------------------------------------------------------------------

struct GdnFwdTestShape {
    int64_t batch_size;
    int64_t seq_len;
    int64_t num_k_heads;
    int64_t num_v_heads;
    int64_t shape_k;
    int64_t shape_v;
    int64_t chunk_size;
    const char* description;
};

struct GdnFwdVarlenShape {
    int64_t batch_size;
    int64_t min_chunks;
    int64_t max_chunks;
    int64_t num_k_heads;
    int64_t num_v_heads;
    int64_t shape_k;
    int64_t shape_v;
    int64_t chunk_size;
    const char* description;
};

struct TestConfig {
    bool test_varlen = true;
    bool test_padded = true;
    bool verbose = false;
    bool test_initial_state = false;
    float atol = 0.01f;
    float rtol = 0.01f;
};

static const std::vector<GdnFwdTestShape> padded_shapes = {
    {2, 128, 4, 8, 128, 128, 64,
     "Padded: B=2, T=128, KH=4, VH=8, K=128, V=128, C=64"},
    {1, 256, 4, 16, 128, 128, 64,
     "Padded: B=1, T=256, KH=4, VH=16, K=128, V=128, C=64"},
    {32, 256, 4, 16, 128, 128, 64,
     "Padded: B=32, T=256, KH=4, VH=16, K=128, V=128, C=64"},
    {32, 3000, 8, 16, 128, 128, 64,
     "Padded: B=32, T=3000, KH=8, VH=16, K=128, V=128, C=64"},
};

static const std::vector<GdnFwdVarlenShape> varlen_shapes = {
    {8, 1, 4, 4, 8, 128, 128, 64,
     "Varlen: B=8, chunks [1,4], KH=4, VH=8, K=128, V=128, C=64"},
    {8, 2, 5, 8, 16, 128, 128, 64,
     "Varlen: B=8, chunks [2,5], KH=8, VH=16, K=128, V=128, C=64"},
    {32, 10, 15, 8, 16, 128, 128, 64,
     "Varlen: B=32, chunks [10,15], KH=8, VH=16, K=128, V=128, C=64"}, 
};

// ----------------------------------------------------------------------------- 
// CLI helpers
// -----------------------------------------------------------------------------

void print_usage(const char* program_name) {
    std::cout << "GDN Chunked Forward End-to-End Testing Harness\n\n";
    std::cout << "Usage: " << program_name << " [options]\n\n";
    std::cout << "Options:\n";
    std::cout << "  --mode <varlen|padded|all>  Test mode (default: all)\n";
    std::cout << "  --verbose                    Print detailed output\n";
    std::cout << "  --atol <tol>                Absolute tolerance (default: 0.01)\n";
    std::cout << "  --rtol <tol>                Relative tolerance (default: 0.01)\n";
    std::cout << "  --help                      Show this help message\n";
}

bool parse_args(int argc, char** argv, TestConfig& config) {
    for (int i = 1; i < argc; ++i) {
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
        } else if (arg == "--initial-state") {
            config.test_initial_state = true;
        }
        else {
            std::cerr << "Error: Unknown argument '" << arg << "'\n";
            print_usage(argv[0]);
            return false;
        }
    }
    return true;
}

// ----------------------------------------------------------------------------- 
// Gate cumsum reference (copied from test_gdn_helpers.cpp with minor tweaks)
// -----------------------------------------------------------------------------

// CPU reference for chunk-local inclusive cumsum
// Input: (total_seq, num_heads) bf16 -> Output: (total_seq, num_heads) float32
// Within each chunk of chunk_size, compute inclusive prefix sum independently.
torch::Tensor chunk_local_cumsum_reference(
    const torch::Tensor& g,       // (total_seq, num_heads) bf16
    int64_t chunk_size,
    const std::vector<int>* cu_seqlens = nullptr  // nullptr for fixed length
) {
    auto g_float = g.to(torch::kFloat32).cpu();
    int64_t total_seq = g.size(0);
    int64_t num_heads = g.size(1);
    auto output = torch::zeros_like(g_float);

    auto g_acc = g_float.accessor<float, 2>();
    auto out_acc = output.accessor<float, 2>();

    if (cu_seqlens != nullptr) {
        int64_t batch_size = static_cast<int64_t>(cu_seqlens->size() - 1);
        for (int64_t b = 0; b < batch_size; ++b) {
            int64_t seq_start = (*cu_seqlens)[b];
            int64_t seq_end = (*cu_seqlens)[b + 1];
            int64_t seq_len = seq_end - seq_start;
            int64_t num_chunks = ceil_div_int64(seq_len, chunk_size);

            for (int64_t h = 0; h < num_heads; ++h) {
                for (int64_t c = 0; c < num_chunks; ++c) {
                    int64_t chunk_start = seq_start + c * chunk_size;
                    int64_t chunk_end = std::min(chunk_start + chunk_size, seq_end);
                    float cumsum = 0.f;
                    for (int64_t t = chunk_start; t < chunk_end; ++t) {
                        cumsum += g_acc[t][h];
                        out_acc[t][h] = cumsum;
                    }
                }
            }
        }
    } else {
        int64_t num_chunks = ceil_div_int64(total_seq, chunk_size);
        for (int64_t h = 0; h < num_heads; ++h) {
            for (int64_t c = 0; c < num_chunks; ++c) {
                int64_t chunk_start = c * chunk_size;
                int64_t chunk_end = std::min(chunk_start + chunk_size, total_seq);
                float cumsum = 0.f;
                for (int64_t t = chunk_start; t < chunk_end; ++t) {
                    cumsum += g_acc[t][h];
                    out_acc[t][h] = cumsum;
                }
            }
        }
    }
    return output.to(g.device());
}


// Reference implementation of compute_u_w for a single chunk
// K: (chunk_size, shape_k)
// V: (chunk_size, shape_v)
// beta: (chunk_size,)
// gate: optional (chunk_size,) - applies exp(gate[i]-gate[j]) decay to A and exp(gate) to W
// Returns: (U, W, T) where U is (chunk_size, shape_v), W is (chunk_size, shape_k)
std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> compute_u_w_chunk_reference(
    const torch::Tensor& K,
    const torch::Tensor& V,
    const torch::Tensor& beta,
    const std::optional<torch::Tensor>& gate = std::nullopt
) {
    auto options = K.options().dtype(torch::kFloat32);
    int64_t chunk_size = K.size(0);

    auto K_f = K.to(torch::kFloat32);
    auto V_f = V.to(torch::kFloat32);
    auto beta_f = beta.to(torch::kFloat32);

    auto KKT = torch::mm(K_f, K_f.t());  // (chunk_size, chunk_size)
    auto A = torch::tril(KKT, -1);

    if (gate.has_value()) {
        auto gate_f = gate->to(torch::kFloat32);
        A = A * torch::exp(gate_f.unsqueeze(1) - gate_f.unsqueeze(0));
    }

    A = A * beta_f.unsqueeze(1);

    auto T = torch::inverse(A + torch::eye(chunk_size, options));
    HOST_ASSERT(!torch::isnan(T).any().item<bool>(), "inverse matrix T is nan");

    T = T * beta_f.unsqueeze(0);

    auto U = torch::mm(T, V_f);
    auto W = torch::mm(T, K_f);

    if (gate.has_value()) {
        auto gate_f = gate->to(torch::kFloat32);
        W = W * torch::exp(gate_f).unsqueeze(1);
    }

    return std::make_tuple(U.to(K.dtype()), W.to(K.dtype()), T.to(K.dtype()));
}

// Full sequence U/W reference (padded or varlen)
std::tuple<torch::Tensor, torch::Tensor> compute_u_w_reference(
    const torch::Tensor& K,
    const torch::Tensor& V,
    const torch::Tensor& beta,
    int64_t chunk_size,
    const std::vector<int>& cu_seqlens = {},
    const std::optional<torch::Tensor>& gate = std::nullopt
) {
    bool is_varlen = !cu_seqlens.empty();

    torch::Tensor U = torch::zeros_like(V);
    torch::Tensor W;

    if (is_varlen) {
        W = torch::zeros({V.size(0), V.size(1), K.size(2)}, V.options());
    } else {
        W = torch::zeros({V.size(0), V.size(1), V.size(2), K.size(3)}, V.options());
    }

    if (is_varlen) {
        int64_t num_k_heads = K.size(1);
        int64_t num_v_heads = V.size(1);
        int64_t batch_size = static_cast<int64_t>(cu_seqlens.size() - 1);

        for (int64_t b = 0; b < batch_size; ++b) {
            int64_t seq_start = cu_seqlens[b];
            int64_t seq_end = cu_seqlens[b + 1];
            int64_t seq_len = seq_end - seq_start;
            int64_t num_chunks = seq_len / chunk_size;

            for (int64_t h = 0; h < num_v_heads; ++h) {
                int64_t k_head = (h * num_k_heads) / num_v_heads;

                for (int64_t c = 0; c < num_chunks; ++c) {
                    int64_t chunk_start = seq_start + c * chunk_size;
                    int64_t chunk_end = std::min(chunk_start + chunk_size, seq_end);

                    auto K_chunk = K.slice(0, chunk_start, chunk_end).select(1, k_head);
                    auto V_chunk = V.slice(0, chunk_start, chunk_end).select(1, h);
                    auto beta_chunk = beta.slice(0, chunk_start, chunk_end).select(1, h);
                    std::optional<torch::Tensor> gate_chunk = gate.has_value()
                        ? std::optional<torch::Tensor>(gate->slice(0, chunk_start, chunk_end).select(1, h).to(torch::kFloat32))
                        : std::nullopt;

                    auto [U_chunk, W_chunk, _] =
                        compute_u_w_chunk_reference(K_chunk, V_chunk, beta_chunk, gate_chunk);

                    U.slice(0, chunk_start, chunk_end).select(1, h).copy_(U_chunk);
                    W.slice(0, chunk_start, chunk_end).select(1, h).copy_(W_chunk);
                }

                if (seq_len % chunk_size != 0) {
                    int64_t last_chunk_start = num_chunks * chunk_size;

                    auto K_chunk = K.slice(0, last_chunk_start, seq_len).select(1, k_head);
                    auto V_chunk = V.slice(0, last_chunk_start, seq_len).select(1, h);
                    auto beta_chunk = beta.slice(0, last_chunk_start, seq_len).select(1, h);
                    std::optional<torch::Tensor> gate_chunk = gate.has_value()
                        ? std::optional<torch::Tensor>(gate->slice(0, last_chunk_start, seq_len).select(1, h).to(torch::kFloat32))
                        : std::nullopt;

                    auto [U_chunk, W_chunk, _] =
                        compute_u_w_chunk_reference(K_chunk, V_chunk, beta_chunk, gate_chunk);

                    U.slice(0, last_chunk_start, seq_len).select(1, h).copy_(U_chunk);
                    W.slice(0, last_chunk_start, seq_len).select(1, h).copy_(W_chunk);
                }
            }
        }
    } else {
        int64_t batch_size = K.size(0);
        int64_t seq_len = K.size(1);
        int64_t num_k_heads = K.size(2);
        int64_t num_v_heads = V.size(2);
        int64_t num_chunks = seq_len / chunk_size;

        for (int64_t b = 0; b < batch_size; ++b) {
            for (int64_t h = 0; h < num_v_heads; ++h) {
                int64_t k_head = (h * num_k_heads) / num_v_heads;

                for (int64_t c = 0; c < num_chunks; ++c) {
                    int64_t chunk_start = c * chunk_size;
                    int64_t chunk_end = chunk_start + chunk_size;

                    auto K_chunk = K[b].slice(0, chunk_start, chunk_end).select(1, k_head);
                    auto V_chunk = V[b].slice(0, chunk_start, chunk_end).select(1, h);
                    auto beta_chunk =
                        beta[b].slice(0, chunk_start, chunk_end).select(1, h);
                    std::optional<torch::Tensor> gate_chunk = gate.has_value()
                        ? std::optional<torch::Tensor>((*gate)[b].slice(0, chunk_start, chunk_end).select(1, h).to(torch::kFloat32))
                        : std::nullopt;

                    auto [U_chunk, W_chunk, _] =
                        compute_u_w_chunk_reference(K_chunk, V_chunk, beta_chunk, gate_chunk);

                    U[b].slice(0, chunk_start, chunk_end).select(1, h).copy_(U_chunk);
                    W[b].slice(0, chunk_start, chunk_end).select(1, h).copy_(W_chunk);
                }

                if (seq_len % chunk_size != 0) {
                    int64_t last_chunk_start = num_chunks * chunk_size;

                    auto K_chunk = K[b].slice(0, last_chunk_start, seq_len).select(1, k_head);
                    auto V_chunk = V[b].slice(0, last_chunk_start, seq_len).select(1, h);
                    auto beta_chunk =
                        beta[b].slice(0, last_chunk_start, seq_len).select(1, h);
                    std::optional<torch::Tensor> gate_chunk = gate.has_value()
                        ? std::optional<torch::Tensor>((*gate)[b].slice(0, last_chunk_start, seq_len).select(1, h).to(torch::kFloat32))
                        : std::nullopt;

                    auto [U_chunk, W_chunk, _] =
                        compute_u_w_chunk_reference(K_chunk, V_chunk, beta_chunk, gate_chunk);

                    U[b].slice(0, last_chunk_start, seq_len).select(1, h).copy_(U_chunk);
                    W[b].slice(0, last_chunk_start, seq_len).select(1, h).copy_(W_chunk);
                }
            }
        }
    }

    return std::make_tuple(U, W);
}

// ----------------------------------------------------------------------------- 
// State passing reference (copied/simplified from test_gdn_seq_state_passing.cpp)
// -----------------------------------------------------------------------------

torch::Tensor state_passing_chunk_reference(
    const torch::Tensor& K,
    torch::Tensor& U,
    const torch::Tensor& W,
    const torch::Tensor& S,
    const torch::Tensor* gate_chunk = nullptr,
    float gate_last = 0.f
) {
    auto W_St = torch::mm(W, S.t());
    auto U_updated = U - W_St;

    U.copy_(U_updated.to(U.dtype()));

    if (gate_chunk != nullptr) {
        auto gate_decay =
            torch::exp(gate_last - *gate_chunk).unsqueeze(1);
        auto U_gated = U_updated * gate_decay;
        auto S_gated = S * std::exp(gate_last);
        return S_gated + torch::mm(U_gated.t().to(K.dtype()), K);
    } else {
        return S + torch::mm(U_updated.t(), K);
    }
}

// Padded full sequence state passing reference
torch::Tensor state_passing_reference_padded(
    const torch::Tensor& K,
    torch::Tensor& U,
    const torch::Tensor& W,
    torch::Tensor& state,
    torch::Tensor& final_state,
    bool output_final_state,
    int64_t chunk_size,
    const torch::Tensor* gate = nullptr
) {
    int64_t batch_size = K.size(0);
    int64_t seq_len = K.size(1);
    int64_t num_k_heads = K.size(2);
    int64_t num_v_heads = U.size(2);
    int64_t shape_k = K.size(3);
    int64_t shape_v = U.size(3);
    int64_t num_chunks = ceil_div_int64(seq_len, chunk_size);

    torch::Tensor ret_state = torch::empty_like(state);
    auto options = U.options();

    for (int64_t b = 0; b < batch_size; ++b) {
        for (int64_t h = 0; h < num_v_heads; ++h) {
            int64_t k_head = (h * num_k_heads) / num_v_heads;

            ret_state[b][0][h].copy_(state[b][0][h]);
            torch::Tensor cur_S = ret_state[b][0][h];

            for (int64_t c = 0; c < num_chunks; ++c) {
                int64_t chunk_start = c * chunk_size;
                int64_t chunk_end = std::min(chunk_start + chunk_size, seq_len);

                auto K_chunk =
                    K[b].slice(0, chunk_start, chunk_end).select(1, k_head);
                auto U_chunk =
                    U[b].slice(0, chunk_start, chunk_end).select(1, h);
                auto W_chunk =
                    W[b].slice(0, chunk_start, chunk_end).select(1, h);

                if (gate != nullptr) {
                    int64_t flat_start = b * seq_len + chunk_start;
                    int64_t flat_end = b * seq_len + chunk_end;
                    auto gate_slice =
                        gate->slice(0, flat_start, flat_end).select(1, h).contiguous();
                    float gate_last_val = gate_slice[-1].item<float>();
                    cur_S = state_passing_chunk_reference(
                        K_chunk, U_chunk, W_chunk, cur_S, &gate_slice, gate_last_val);
                } else {
                    cur_S = state_passing_chunk_reference(
                        K_chunk, U_chunk, W_chunk, cur_S);
                }

                if (c < num_chunks - 1) {
                    ret_state[b][c + 1][h].copy_(cur_S.to(options.dtype()));
                }

                if (output_final_state && c == num_chunks - 1) {
                    final_state[b][h].copy_(cur_S.to(options.dtype()));
                }
            }
        }
    }
    (void)shape_k;
    (void)shape_v;
    return ret_state;
}

int64_t calculate_total_chunks(const std::vector<int>& cu_seqlens,
                               int64_t chunk_size) {
    int64_t total = 0;
    for (size_t b = 0; b < cu_seqlens.size() - 1; ++b) {
        int64_t seq_len = cu_seqlens[b + 1] - cu_seqlens[b];
        total += ceil_div_int64(seq_len, chunk_size);
    }
    return total;
}

// Varlen full sequence state passing reference
torch::Tensor state_passing_reference_varlen(
    const torch::Tensor& K,
    torch::Tensor& U,
    const torch::Tensor& W,
    torch::Tensor& S,
    torch::Tensor& final_state,
    bool output_final_state,
    int64_t chunk_size,
    const std::vector<int>& cu_seqlens,
    const torch::Tensor* gate = nullptr
) {
    int64_t num_k_heads = K.size(1);
    int64_t num_v_heads = U.size(1);
    int64_t shape_k = K.size(2);
    int64_t shape_v = U.size(2);
    int64_t batch_size = static_cast<int64_t>(cu_seqlens.size() - 1);

    int64_t total_chunks = calculate_total_chunks(cu_seqlens, chunk_size);
    (void)total_chunks;

    torch::Tensor ret_state = torch::empty_like(S);
    auto options = U.options();
    int64_t chunk_offset = 0;

    for (int64_t b = 0; b < batch_size; ++b) {
        int64_t seq_start = cu_seqlens[b];
        int64_t seq_end = cu_seqlens[b + 1];
        int64_t seq_len = seq_end - seq_start;
        int64_t num_chunks = ceil_div_int64(seq_len, chunk_size);

        for (int64_t h = 0; h < num_v_heads; ++h) {
            int64_t k_head = (h * num_k_heads) / num_v_heads;

            ret_state[chunk_offset][h].copy_(S[chunk_offset][h]);
            torch::Tensor cur_S = ret_state[chunk_offset][h];

            for (int64_t c = 0; c < num_chunks; ++c) {
                int64_t chunk_start = seq_start + c * chunk_size;
                int64_t chunk_end = std::min(chunk_start + chunk_size, seq_end);

                auto K_chunk =
                    K.slice(0, chunk_start, chunk_end).select(1, k_head);
                auto U_chunk =
                    U.slice(0, chunk_start, chunk_end).select(1, h);
                auto W_chunk =
                    W.slice(0, chunk_start, chunk_end).select(1, h);

                if (gate != nullptr) {
                    auto gate_slice =
                        gate->slice(0, chunk_start, chunk_end).select(1, h).contiguous();
                    float gate_last_val = gate_slice[-1].item<float>();
                    cur_S = state_passing_chunk_reference(
                        K_chunk, U_chunk, W_chunk, cur_S, &gate_slice, gate_last_val);
                } else {
                    cur_S = state_passing_chunk_reference(
                        K_chunk, U_chunk, W_chunk, cur_S);
                }

                if (c < num_chunks - 1) {
                    ret_state[chunk_offset + c + 1][h].copy_(cur_S.to(options.dtype()));
                }

                if (output_final_state && c == num_chunks - 1) {
                    final_state[b][h].copy_(cur_S.to(options.dtype()));
                }
            }
        }

        chunk_offset += num_chunks;
    }

    (void)shape_k;
    (void)shape_v;
    return ret_state;
}

// ----------------------------------------------------------------------------- 
// Compute O reference (copied/simplified from test_gdn_chunked_compute_O.cpp)
// -----------------------------------------------------------------------------

std::tuple<torch::Tensor, torch::Tensor> compute_O_chunk_reference(
    const torch::Tensor& Q,
    const torch::Tensor& S,
    const torch::Tensor& K,
    const torch::Tensor& U,
    float scale_factor,
    const std::optional<torch::Tensor>& gate_chunk = std::nullopt
) {
    int64_t chunk_size = Q.size(0);
    (void)chunk_size;

    auto QS = torch::mm(Q.to(torch::kFloat32), S.to(torch::kFloat32).t());
    auto QKT = torch::mm(Q.to(torch::kFloat32), K.to(torch::kFloat32).t());

    auto mask = torch::tril(torch::ones({QKT.size(0), QKT.size(1)}, QKT.options()));
    auto P = QKT * scale_factor * mask;

    if (gate_chunk.has_value()) {
        auto g = gate_chunk->to(torch::kFloat32);
        auto gate_diff = g.unsqueeze(1) - g.unsqueeze(0);
        P = P * torch::exp(gate_diff);
    }

    auto PU = torch::mm(P, U.to(torch::kFloat32));

    return std::make_tuple(QS, PU);
}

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
    int64_t num_chunks = ceil_div_int64(seq_len, chunk_size);

    float scale_factor = 1.0f / std::sqrt(static_cast<float>(shape_k));

    auto options = U.options();
    torch::Tensor O =
        torch::zeros({batch_size, seq_len, num_v_heads, shape_v}, options);

    for (int64_t b = 0; b < batch_size; ++b) {
        for (int64_t h = 0; h < num_v_heads; ++h) {
            int64_t k_head = (h * num_k_heads) / num_v_heads;

            for (int64_t c = 0; c < num_chunks; ++c) {
                int64_t chunk_start = c * chunk_size;
                int64_t chunk_end = std::min(chunk_start + chunk_size, seq_len);

                auto Q_chunk =
                    Q[b].slice(0, chunk_start, chunk_end).select(1, k_head);
                auto K_chunk =
                    K[b].slice(0, chunk_start, chunk_end).select(1, k_head);
                auto U_chunk =
                    U[b].slice(0, chunk_start, chunk_end).select(1, h);
                auto S_chunk = S[b][c][h];

                std::optional<torch::Tensor> gate_chunk_opt = std::nullopt;
                if (gate.has_value()) {
                    gate_chunk_opt = gate.value()[b].slice(0, chunk_start, chunk_end).select(1, h).to(torch::kFloat32);
                }
                auto [QS_chunk, PU_chunk] = compute_O_chunk_reference(
                    Q_chunk, S_chunk, K_chunk, U_chunk, scale_factor, gate_chunk_opt);
                torch::Tensor O_chunk;
                if (gate.has_value()) {
                    auto g = gate_chunk_opt->to(torch::kFloat32);
                    O_chunk = QS_chunk * scale_factor * torch::exp(g.unsqueeze(-1)) + PU_chunk;
                } else {
                    O_chunk = QS_chunk * scale_factor + PU_chunk;
                }
                O[b]
                    .slice(0, chunk_start, chunk_end)
                    .select(1, h)
                    .copy_(O_chunk.to(options.dtype()));
            }
        }
    }

    return O;
}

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

    auto options = U.options();
    torch::Tensor O =
        torch::zeros({total_tokens, num_v_heads, shape_v}, options);

    int64_t chunk_offset = 0;

    for (int64_t b = 0; b < batch_size; ++b) {
        int64_t seq_start = cu_seqlens[b];
        int64_t seq_end = cu_seqlens[b + 1];
        int64_t seq_len = seq_end - seq_start;
        int64_t num_chunks = ceil_div_int64(seq_len, chunk_size);

        for (int64_t h = 0; h < num_v_heads; ++h) {
            int64_t k_head = (h * num_k_heads) / num_v_heads;

            for (int64_t c = 0; c < num_chunks; ++c) {
                int64_t chunk_start = seq_start + c * chunk_size;
                int64_t chunk_end = std::min(chunk_start + chunk_size, seq_end);

                auto Q_chunk =
                    Q.slice(0, chunk_start, chunk_end).select(1, k_head);
                auto K_chunk =
                    K.slice(0, chunk_start, chunk_end).select(1, k_head);
                auto U_chunk =
                    U.slice(0, chunk_start, chunk_end).select(1, h);
                auto S_chunk = S[chunk_offset + c][h];

                std::optional<torch::Tensor> gate_chunk_opt = std::nullopt;
                if (gate.has_value()) {
                    gate_chunk_opt = gate.value().slice(0, chunk_start, chunk_end).select(1, h).to(torch::kFloat32);
                }
                auto [QS_chunk, PU_chunk] = compute_O_chunk_reference(
                    Q_chunk, S_chunk, K_chunk, U_chunk, scale_factor, gate_chunk_opt);
                torch::Tensor O_chunk;
                if (gate.has_value()) {
                    auto g = gate_chunk_opt->to(torch::kFloat32);
                    O_chunk = QS_chunk * scale_factor * torch::exp(g.unsqueeze(-1)) + PU_chunk;
                } else {
                    O_chunk = QS_chunk * scale_factor + PU_chunk;
                }

                O.slice(0, chunk_start, chunk_end)
                    .select(1, h)
                    .copy_(O_chunk.to(options.dtype()));
            }
        }

        chunk_offset += num_chunks;
    }

    return O;
}

// ----------------------------------------------------------------------------- 
// Varlen helpers
// -----------------------------------------------------------------------------

void build_cu_seqlens(
    const GdnFwdVarlenShape& shape,
    std::vector<int>& seq_lens,
    std::vector<int>& cu_seqlens,
    int64_t& total_tokens,
    int64_t& total_chunks
) {
    seq_lens.resize(shape.batch_size);
    cu_seqlens.resize(shape.batch_size + 1);
    cu_seqlens[0] = 0;
    total_tokens = 0;
    total_chunks = 0;

    std::mt19937 rng(42);
    std::uniform_int_distribution<int> chunk_dist(
        static_cast<int>(shape.min_chunks),
        static_cast<int>(shape.max_chunks));

    for (int64_t b = 0; b < shape.batch_size; ++b) {
        int num_chunks_b = chunk_dist(rng);
        int64_t seq_len_b = static_cast<int64_t>(num_chunks_b) * shape.chunk_size;
        seq_lens[b] = static_cast<int>(seq_len_b);
        total_tokens += seq_len_b;
        cu_seqlens[b + 1] = static_cast<int>(total_tokens);
        total_chunks += num_chunks_b;
    }
}

// ----------------------------------------------------------------------------- 
// Padded-mode test
// -----------------------------------------------------------------------------

bool test_padded_mode(const GdnFwdTestShape& shape, const TestConfig& config) {
    std::cout << "\n--- Testing Padded Mode: " << shape.description << " ---\n";

    try {
        torch::Device device = torch::kCUDA;
        auto bf16_opts =
            torch::TensorOptions().dtype(torch::kBFloat16).device(device);

        int64_t B = shape.batch_size;
        int64_t T = shape.seq_len;
        int64_t num_k_heads = shape.num_k_heads;
        int64_t num_v_heads = shape.num_v_heads;
        int64_t shape_k = shape.shape_k;
        int64_t shape_v = shape.shape_v;
        int64_t chunk_size = shape.chunk_size;

        float scale_k = 1.0f / std::sqrt(static_cast<float>(shape_k));
        float scale_v = 1.0f / std::sqrt(static_cast<float>(shape_v));

        torch::Tensor Q = torch::normal(
            0, scale_k,
            {B, T, num_k_heads, shape_k},
            std::nullopt, bf16_opts);
        torch::Tensor K = torch::normal(
            0, scale_k,
            {B, T, num_k_heads, shape_k},
            std::nullopt, bf16_opts);
        torch::Tensor V = torch::normal(
            0, scale_v,
            {B, T, num_v_heads, shape_v},
            std::nullopt, bf16_opts);
        torch::Tensor beta = torch::normal(
            0, 0.3f,
            {B, T, num_v_heads},
            std::nullopt, bf16_opts);

        beta = torch::sigmoid(beta);
        torch::Tensor gate_raw = torch::normal(
            0, 0.1f,
            {B * T, num_v_heads},
            std::nullopt, bf16_opts);

        if (config.verbose) {
            std::cout << "Q shape: " << shape_to_string(Q.sizes().vec()) << "\n";
            std::cout << "K shape: " << shape_to_string(K.sizes().vec()) << "\n";
            std::cout << "V shape: " << shape_to_string(V.sizes().vec()) << "\n";
            std::cout << "beta shape: " << shape_to_string(beta.sizes().vec())
                      << "\n";
            std::cout << "gate_raw shape: "
                      << shape_to_string(gate_raw.sizes().vec()) << "\n";
        }

        torch::Tensor gate_cumsum =
            chunk_local_cumsum_reference(gate_raw, chunk_size);
        auto gate_cumsum_reshaped = gate_cumsum.view({B, T, num_v_heads});
        auto [U_ref, W_ref] =
            compute_u_w_reference(K, V, beta, chunk_size, {}, gate_cumsum_reshaped);

        int64_t num_chunks = ceil_div_int64(T, chunk_size);
        float state_scale = scale_k * scale_v;
        torch::Tensor state_init;
        if (config.test_initial_state) {
            state_init = torch::normal(
                0, state_scale,
                {B, num_chunks, num_v_heads, shape_v, shape_k},
                std::nullopt, bf16_opts);
        }
        else {
            state_init = torch::zeros(
                {B, num_chunks, num_v_heads, shape_v, shape_k},
                bf16_opts);
        }
        torch::Tensor final_state_ref = torch::zeros(
            {B, num_v_heads, shape_v, shape_k}, bf16_opts);

        torch::Tensor U_state_ref = U_ref.clone();
        (void)U_state_ref;

        

        torch::Tensor state_per_chunk_ref =
            state_passing_reference_padded(
                K, U_ref, W_ref, state_init, final_state_ref,
                /*output_final_state=*/true,
                chunk_size,
                &gate_cumsum);
        

        torch::Tensor O_ref =
            compute_O_reference_padded(Q, state_per_chunk_ref, K, U_ref,
                                       chunk_size, gate_cumsum_reshaped);

        custom::Tensor q_custom = from_torch_tensor(Q);
        custom::Tensor k_custom = from_torch_tensor(K);
        custom::Tensor v_custom = from_torch_tensor(V);
        custom::Tensor beta_custom = from_torch_tensor(beta);

        torch::Tensor gate_raw_f32 = gate_raw.to(torch::kFloat32).reshape({B, T, num_v_heads});
        custom::Tensor gate_custom = from_torch_tensor(gate_raw_f32);

        cudaStream_t stream;
        CUDA_CHECK(cudaStreamCreate(&stream));
        

        std::optional<custom::Tensor> cu_seqlens_opt = std::nullopt;
        std::vector<int> chunk_indices;



        auto start = std::chrono::high_resolution_clock::now();

        
        std::optional<custom::Tensor> initial_state_opt;
        if (config.test_initial_state) {
            initial_state_opt.emplace(std::move(from_torch_tensor(state_init)));
        } else {
            initial_state_opt = std::nullopt;
        }
        auto result = GatedDeltaNet::chunked_forward(
            q_custom, k_custom, v_custom,
            beta_custom, gate_custom,
            initial_state_opt,
            cu_seqlens_opt, cu_seqlens_opt, cu_seqlens_opt,
            stream);

        CUDA_CHECK(cudaStreamSynchronize(stream));
        auto end = std::chrono::high_resolution_clock::now();
        auto duration =
            std::chrono::duration_cast<std::chrono::microseconds>(end - start);
        std::cout << "chunked_forward (padded) time: "
                  << duration.count() << " us\n";

        custom::Tensor& O_custom = result.first;
        custom::Tensor& final_state_custom = result.second;

        bool o_passed =
            check_tensor_close<__nv_bfloat16>(O_ref, O_custom,
                                              config.atol, config.rtol);
        bool state_passed =
            check_tensor_close<__nv_bfloat16>(final_state_ref,
                                              final_state_custom,
                                              config.atol, config.rtol);
        bool state_per_chunk_passed = check_tensor_close<__nv_bfloat16>(state_per_chunk_ref, initial_state_opt.value(), config.atol, config.rtol);
                                        if (config.verbose) {
                                            test_utils::inspect_tensor(O_ref, 10);
                                            test_utils::inspect_tensor(O_custom, 10);
                                            test_utils::inspect_tensor(final_state_ref, 10);
                                            test_utils::inspect_tensor(final_state_custom, 10);
                                            test_utils::inspect_tensor(state_per_chunk_ref, 10);
                                            test_utils::inspect_tensor(initial_state_opt.value(), 10);
                                        }
        CUDA_CHECK(cudaStreamDestroy(stream));

        return o_passed && state_passed;
    } catch (const std::exception& e) {
        std::cerr << "\033[0;31mError: " << e.what() << "\033[0m\n";
        return false;
    }
}

// ----------------------------------------------------------------------------- 
// Varlen-mode test
// -----------------------------------------------------------------------------

bool test_varlen_mode(const GdnFwdVarlenShape& shape, const TestConfig& config) {
    std::cout << "\n--- Testing Varlen Mode: " << shape.description << " ---\n";

    try {
        torch::Device device = torch::kCUDA;
        auto bf16_opts =
            torch::TensorOptions().dtype(torch::kBFloat16).device(device);

        int64_t total_tokens = 0;
        int64_t total_chunks = 0;
        std::vector<int> seq_lens;
        std::vector<int> cu_seqlens;
        build_cu_seqlens(shape, seq_lens, cu_seqlens, total_tokens, total_chunks);

        if (config.verbose) {
            std::cout << "Sequence lengths: [";
            for (size_t i = 0; i < seq_lens.size(); ++i) {
                std::cout << seq_lens[i];
                if (i + 1 < seq_lens.size()) {
                    std::cout << ", ";
                }
            }
            std::cout << "]\n";
            std::cout << "Total tokens: " << total_tokens << "\n";
            std::cout << "Total chunks: " << total_chunks << "\n";
        }

        float scale_k = 1.0f / std::sqrt(static_cast<float>(shape.shape_k));
        float scale_v = 1.0f / std::sqrt(static_cast<float>(shape.shape_v));

        torch::Tensor Q = torch::normal(
            0, scale_k,
            {total_tokens, shape.num_k_heads, shape.shape_k},
            std::nullopt, bf16_opts);
        torch::Tensor K = torch::normal(
            0, scale_k,
            {total_tokens, shape.num_k_heads, shape.shape_k},
            std::nullopt, bf16_opts);
        torch::Tensor V = torch::normal(
            0, scale_v,
            {total_tokens, shape.num_v_heads, shape.shape_v},
            std::nullopt, bf16_opts);
        torch::Tensor beta = torch::normal(
            0, 0.3f,
            {total_tokens, shape.num_v_heads},
            std::nullopt, bf16_opts);
        
        beta = torch::sigmoid(beta);


        torch::Tensor gate_raw = torch::normal(
            0, 0.1f,
            {total_tokens, shape.num_v_heads},
            std::nullopt, bf16_opts);

        if (config.verbose) {
            std::cout << "Q shape: " << shape_to_string(Q.sizes().vec()) << "\n";
            std::cout << "K shape: " << shape_to_string(K.sizes().vec()) << "\n";
            std::cout << "V shape: " << shape_to_string(V.sizes().vec()) << "\n";
            std::cout << "beta shape: " << shape_to_string(beta.sizes().vec())
                      << "\n";
            std::cout << "gate_raw shape: "
                      << shape_to_string(gate_raw.sizes().vec()) << "\n";
        }

        torch::Tensor gate_cumsum =
            chunk_local_cumsum_reference(gate_raw, shape.chunk_size, &cu_seqlens);

        auto [U_ref, W_ref] =
            compute_u_w_reference(K, V, beta, shape.chunk_size, cu_seqlens, gate_cumsum);

        float state_scale = scale_k * scale_v;
        torch::Tensor state_init;
        if (config.test_initial_state) {
            state_init = torch::normal(
                0, state_scale,
                {total_chunks, shape.num_v_heads, shape.shape_v, shape.shape_k},
                std::nullopt, bf16_opts);
        }
        else {
            state_init = torch::zeros(
                {total_chunks, shape.num_v_heads, shape.shape_v, shape.shape_k},
                bf16_opts);
        }
        torch::Tensor final_state_ref = torch::zeros(
            {shape.batch_size, shape.num_v_heads, shape.shape_v, shape.shape_k},
            bf16_opts);

        torch::Tensor U_state_ref = U_ref.clone();
        (void)U_state_ref;

        torch::Tensor state_per_chunk_ref =
            state_passing_reference_varlen(
                K, U_ref, W_ref, state_init, final_state_ref,
                /*output_final_state=*/true,
                shape.chunk_size,
                cu_seqlens,
                &gate_cumsum);

        torch::Tensor O_ref =
            compute_O_reference_varlen(Q, state_per_chunk_ref, K, U_ref,
                                       shape.chunk_size, cu_seqlens, gate_cumsum);

        custom::Tensor q_custom = from_torch_tensor(Q);
        custom::Tensor k_custom = from_torch_tensor(K);
        custom::Tensor v_custom = from_torch_tensor(V);
        custom::Tensor beta_custom = from_torch_tensor(beta);

        torch::Tensor gate_raw_f32 = gate_raw.to(torch::kFloat32);
        custom::Tensor gate_custom = from_torch_tensor(gate_raw_f32);

        torch::Tensor cu_seqlens_torch = torch::tensor(
            cu_seqlens,
            torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA));
        custom::Tensor cu_seqlens_custom = from_torch_tensor(cu_seqlens_torch);
        std::optional<custom::Tensor> cu_seqlens_opt;
        cu_seqlens_opt.emplace(std::move(cu_seqlens_custom));

        std::vector<int> chunk_indices = prepare_chunk_indices(cu_seqlens,
                                                               shape.chunk_size);
        std::vector<int> cu_chunks = prepare_cu_chunks(cu_seqlens, shape.chunk_size);

        custom::Tensor d_chunk_indices = custom::Tensor({chunk_indices.size()}, chunk_indices.data(), true, 0,  TensorDType::INT32, Major::K);
        custom::Tensor d_cu_chunks = custom::Tensor({cu_chunks.size()}, cu_chunks.data(), true, 0, TensorDType::INT32, Major::K);

        printf("d_chunk_indices.size(): %zu\n", d_chunk_indices.size(0));
        printf("d_cu_chunks.size(): %zu\n", d_cu_chunks.size(0));

        std::optional<custom::Tensor> chunk_indices_opt;
        chunk_indices_opt.emplace(std::move(d_chunk_indices));
        std::optional<custom::Tensor> cu_chunks_opt;
        cu_chunks_opt.emplace(std::move(d_cu_chunks));
        if (config.verbose) {
            std::cout << "chunk_indices.size(): " << chunk_indices.size() << "\n";
        }

        
        cudaStream_t stream;
        CUDA_CHECK(cudaStreamCreate(&stream));
        auto start = std::chrono::high_resolution_clock::now();

        std::optional<custom::Tensor> initial_state_opt;
        if (config.test_initial_state) {
            initial_state_opt.emplace(std::move(from_torch_tensor(state_init)));
        } else {
            initial_state_opt = std::nullopt;
        }
        auto result = GatedDeltaNet::chunked_forward(
            q_custom, k_custom, v_custom,
            beta_custom, gate_custom,
            initial_state_opt,
            cu_seqlens_opt, chunk_indices_opt, cu_chunks_opt,
            stream);

        CUDA_CHECK(cudaStreamSynchronize(stream));
        auto end = std::chrono::high_resolution_clock::now();
        auto duration =
            std::chrono::duration_cast<std::chrono::microseconds>(end - start);
        std::cout << "chunked_forward (varlen) time: "
                  << duration.count() << " us\n";

        custom::Tensor& O_custom = result.first;
        custom::Tensor& final_state_custom = result.second;

        bool o_passed =
            check_tensor_close<__nv_bfloat16>(O_ref, O_custom,
                                              config.atol, config.rtol);
        bool state_passed =
            check_tensor_close<__nv_bfloat16>(final_state_ref,
                                              final_state_custom,
                                              config.atol, config.rtol);


        CUDA_CHECK(cudaStreamDestroy(stream));

        return o_passed && state_passed;
    } catch (const std::exception& e) {
        std::cerr << "\033[0;31mError: " << e.what() << "\033[0m\n";
        return false;
    }
}

} // anonymous namespace

// ----------------------------------------------------------------------------- 
// Main
// -----------------------------------------------------------------------------

int main(int argc, char** argv) {
    TestConfig config;

    if (!parse_args(argc, argv, config)) {
        return 1;
    }

    if (!torch::cuda::is_available()) {
        std::cerr << "Error: CUDA is not available\n";
        return 1;
    }

    Compiler::init_static_vars(
        get_env<std::string>("LIBRARY_ROOT_PATH", ""),
        get_env<std::string>("CUDA_HOME_PATH"));

    std::cout << "============================================\n";
    std::cout << "GDN Chunked Forward End-to-End Testing Harness\n";
    std::cout << "============================================\n";
    std::cout << "Test varlen mode: " << (config.test_varlen ? "yes" : "no") << "\n";
    std::cout << "Test padded mode: " << (config.test_padded ? "yes" : "no") << "\n";

    int passed = 0;
    int failed = 0;

    if (config.test_padded) {
        std::cout << "\n=== Padded Mode Tests ===\n";
        for (const auto& shape : padded_shapes) {
            bool result = test_padded_mode(shape, config);
            if (result) {
                std::cout << "\033[0;32m[PASSED] " << shape.description
                          << "\033[0m\n";
                ++passed;
            } else {
                std::cout << "\033[0;31m[FAILED] " << shape.description
                          << "\033[0m\n";
                ++failed;
            }
        }
    }

    if (config.test_varlen) {
        std::cout << "\n=== Varlen Mode Tests ===\n";
        for (const auto& shape : varlen_shapes) {
            bool result = test_varlen_mode(shape, config);
            if (result) {
                std::cout << "\033[0;32m[PASSED] " << shape.description
                          << "\033[0m\n";
                ++passed;
            } else {
                std::cout << "\033[0;31m[FAILED] " << shape.description
                          << "\033[0m\n";
                ++failed;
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
    }

    std::cout << "\033[0;32mAll tests PASSED\033[0m\n";
    return 0;
}

