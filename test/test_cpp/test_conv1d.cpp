/*
 * Conv1D CUDA Kernels Testing Harness
 *
 * Tests the causal conv1d kernels for inference:
 *   1. conv1d_channellast_fwd: Batched sequences (batch, seqlen, dim) - prefill/prompt
 *   2. conv1d_varlen_fwd: Packed sequences (total_tokens, dim) with cu_seqlens - varlen prefill
 *   3. conv1d_update: Decode stage state update (seq_len == 1)
 *
 * The conv1d operation is causal: output[t] = sum_{i=0}^{width-1} weight[i] * x[t-width+1+i] + bias
 * This is used in Mamba/SSM architectures for local feature mixing.
 *
 * Usage:
 *   ./test_conv1d [--mode <channellast|varlen|update|all>] [--verbose] [--width <2|3|4>]
 */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include <c10/core/ScalarType.h>
#include <c10/core/TensorOptions.h>
#include <torch/torch.h>

#include "c10/core/DeviceType.h"
#include "test_utils.h"
#include <tiny_infer/kernels/conv1d.cuh>
#include <tiny_infer/utils/dtype.h>
#include <tiny_infer/utils/tensor.h>
#include <tiny_infer/utils/utils.h>
#include <tiny_infer/jit/api.hpp>
using test_utils::check_tensor_close;
using test_utils::from_torch_tensor;
using test_utils::shape_to_string;

// ============================================================================
// Test Configuration
// ============================================================================

struct Conv1dTestShape {
    int64_t batch_size;
    int64_t seq_len;
    int64_t dim;          // Number of channels
    int width;            // Conv kernel width (2, 3, or 4)
    bool silu_activation;
    const char* description;
};

// Test shapes for channellast forward
static const std::vector<Conv1dTestShape> channellast_test_shapes = {
    // Basic shapes
    {1, 64, 8192, 4, true, "Small (B=1, L=64, D=128, W=4, silu)"},
    {2, 128, 1024, 4, true, "Medium (B=2, L=128, D=256, W=4, silu)"},
    {4, 256, 512, 4, true, "Large (B=4, L=256, D=512, W=4, silu)"},

    // Different widths
    {2, 128, 2048, 2, true, "Width 2 (B=2, L=128, D=256, W=2, silu)"},
    {2, 128, 2048, 3, true, "Width 3 (B=2, L=128, D=256, W=3, silu)"},

    // Without silu activation
    {2, 128, 8192, 4, false, "No silu (B=2, L=128, D=256, W=4, no silu)"},

    // Larger batch
    {8, 64, 128, 4, true, "Batch 8 (B=8, L=64, D=128, W=4, silu)"},

    // Non-aligned dimensions (not multiple of 64/128)
    {2, 100, 200, 4, true, "Non-aligned (B=2, L=100, D=200, W=4, silu)"},
    {1, 77, 192, 3, true, "Odd seqlen (B=1, L=77, D=192, W=3, silu)"},
};

// Test shapes for varlen forward
struct VarlenTestShape {
    std::vector<int> seq_lengths;  // Explicit sequence lengths
    int64_t dim;
    int width;
    bool silu_activation;
    const char* description;
};

static const std::vector<VarlenTestShape> varlen_test_shapes = {
    {{64, 128, 96}, 256, 4, true, "3 seqs (64, 128, 96), D=256, W=4"},
    {{32, 64, 48, 80}, 128, 4, true, "4 seqs (32, 64, 48, 80), D=128, W=4"},
    {{100, 50, 75}, 192, 3, true, "Non-aligned (100, 50, 75), D=192, W=3"},
    {{256}, 512, 4, true, "Single seq (256), D=512, W=4"},
    {{64, 64, 64, 64, 64, 64, 64, 64}, 128, 4, true, "8 equal seqs (64 each), D=128, W=4"},
    {{128, 64}, 256, 2, false, "Width 2 no silu (128, 64), D=256, W=2"},
};

// Test shapes for update kernel (decode stage)
struct UpdateTestShape {
    int64_t batch_size;
    int64_t seq_len;      // Number of new tokens to process (1 for pure decode)
    int64_t dim;
    int64_t state_len;    // Conv state buffer length (usually width or slightly larger)
    int width;
    bool silu_activation;
    const char* description;
};

static const std::vector<UpdateTestShape> update_test_shapes = {
    // seqlen == 1 (pure decode)
    {1, 1, 8192, 4, 4, true, "Single decode (B=1, L=1, D=256, state=4, W=4)"},
    {8, 1, 4096, 4, 4, true, "Batch decode (B=8, L=1, D=256, state=4, W=4)"},
    {4, 1, 512, 4, 4, true, "Large dim (B=4, L=1, D=512, state=4, W=4)"},
    {8, 1, 1024, 3, 3, true, "Width 3 (B=8, L=1, D=256, state=3, W=3)"},
    {4, 1, 512, 2, 2, true, "Width 2 (B=4, L=1, D=256, state=2, W=2)"},
    {4, 1, 1024, 4, 4, false, "No silu (B=4, L=1, D=256, state=4, W=4, no silu)"},

    // seqlen > 1 (draft verification / multi-token decode)
    {2, 4, 8192, 8, 4, true, "Multi-token (B=2, L=4, D=256, state=4, W=4)"},
    {4, 8, 4096, 10, 4, true, "Longer multi (B=4, L=8, D=128, state=4, W=4)"},
    {2, 3, 8192, 4, 4, true, "L=3 (B=2, L=3, D=256, state=4, W=4)"},
    {1, 16, 4096, 20, 4, true, "Single batch multi (B=1, L=16, D=128, state=4, W=4)"},
    {4, 2, 512, 3, 3, true, "Multi W=3 (B=4, L=2, D=256, state=3, W=3)"},
    {2, 4, 1024, 4, 4, false, "Multi no silu (B=2, L=4, D=256, state=4, W=4, no silu)"},
};

// Test shapes for speculative decoding update
// After a draft pass, K tokens are accepted. We need to update the conv state
// with those K accepted tokens and compute the output for 1 new token.
// Input: (batch, 1+max_accepted, dim) — accepted tokens followed by the new token
struct SpecDecodingTestShape {
    int64_t batch_size;
    int64_t dim;
    int64_t state_len;
    int width;
    std::vector<int> num_accepted; // per-batch accepted token counts
    bool silu_activation;
    const char* description;
};

static const std::vector<SpecDecodingTestShape> spec_decoding_test_shapes = {
    {1, 256, 8, 4, {2}, true, "Single batch, 2 accepted (B=1, D=256, state=8, W=4)"},
    {4, 256, 8, 4, {1, 3, 2, 0}, true, "Varying accepted (B=4, D=256, state=8, W=4)"},
    {2, 128, 6, 3, {2, 1}, true, "W=3 (B=2, D=128, state=6, W=3)"},
    {4, 256, 8, 4, {3, 3, 3, 3}, false, "No silu, equal accepted (B=4, D=256, state=8, W=4)"},
    {8, 128, 8, 4, {0, 1, 2, 3, 0, 1, 2, 3}, true, "Large batch mixed (B=8, D=128, state=8, W=4)"},
};

// Test shapes for varlen update (packed decode)
// Each sequence gets 1 new token. Input is packed as (total_tokens, dim).
struct VarlenUpdateTestShape {
    int64_t num_seqs;
    int64_t dim;
    int64_t state_len;
    int width;
    bool silu_activation;
    const char* description;
};

static const std::vector<VarlenUpdateTestShape> varlen_update_test_shapes = {
    {4, 256, 8, 4, true, "4 seqs (D=256, state=8, W=4)"},
    {8, 128, 6, 3, true, "8 seqs W=3 (D=128, state=6, W=3)"},
    {1, 256, 8, 4, true, "Single seq (D=256, state=8, W=4)"},
    {16, 128, 8, 4, true, "16 seqs (D=128, state=8, W=4)"},
    {4, 256, 8, 4, false, "No silu (D=256, state=8, W=4)"},
};

struct TestConfig {
    bool test_channellast = true;
    bool test_varlen = true;
    bool test_update = true;
    bool test_spec_decoding = true;
    bool test_varlen_update = true;
    bool test_initial_states = true;
    bool test_final_states = true;
    bool verbose = false;
    float atol = 0.01f;
    float rtol = 0.01f;
    int filter_width = -1;  // -1 means test all widths
};

// ============================================================================
// Reference Implementation
// ============================================================================

// Reference causal conv1d implementation using PyTorch
// Input: (batch, seqlen, dim) - channel last
// Weight: (dim, width)
// Bias: (dim,) or empty
// Initial states: (batch, width-1, dim) - the last (width-1) inputs before this sequence
// Output: (batch, seqlen, dim)
// Final states: (batch, width-1, dim) - the last (width-1) inputs of this sequence
torch::Tensor conv1d_reference(
    const torch::Tensor& input,           // (batch, seqlen, dim)
    const torch::Tensor& weight,          // (dim, width)
    const torch::Tensor& bias,            // (dim,) or empty
    torch::Tensor* initial_states,        // (batch, width-1, dim) or nullptr
    torch::Tensor* final_states,          // (batch, width-1, dim) or nullptr - output
    int width,
    bool silu_activation
) {
    auto options = input.options();
    int64_t batch = input.size(0);
    int64_t seqlen = input.size(1);
    int64_t dim = input.size(2);

    // Pad input with initial states or zeros
    torch::Tensor padded;
    if (initial_states != nullptr) {
        // Prepend initial states: (batch, width-1, dim)
        padded = torch::cat({*initial_states, input}, /*dim=*/1);  // (batch, width-1+seqlen, dim)
    } else {
        // Zero pad at the beginning
        auto zeros = torch::zeros({batch, width - 1, dim}, options);
        padded = torch::cat({zeros, input}, /*dim=*/1);
    }

    // Store final states if requested
    if (final_states != nullptr) {
        // Last (width-1) elements of input
        *final_states = input.slice(1, seqlen - (width - 1), seqlen).clone();
    }

    // Compute conv1d output
    auto output = torch::zeros({batch, seqlen, dim}, options);

    // For each output position
    for (int64_t t = 0; t < seqlen; t++) {
        // Sum over conv window
        auto acc = bias.numel() > 0 ? bias.unsqueeze(0).expand({batch, dim}).clone()
                                     : torch::zeros({batch, dim}, options);

        for (int w = 0; w < width; w++) {
            // x[t - (width-1) + w] in the original input = padded[t + w]
            auto x_val = padded.select(1, t + w);  // (batch, dim)
            auto w_val = weight.select(1, w);       // (dim,)
            acc = acc + x_val * w_val.unsqueeze(0);
        }

        if (silu_activation) {
            acc = acc * torch::sigmoid(acc);  // SiLU = x * sigmoid(x)
        }

        output.select(1, t) = acc;
    }

    return output;
}

// Reference for varlen: processes each sequence independently
torch::Tensor conv1d_varlen_reference(
    const torch::Tensor& input,            // (total_tokens, dim)
    const torch::Tensor& weight,           // (dim, width)
    const torch::Tensor& bias,             // (dim,) or empty
    const std::vector<int>& cu_seqlens,
    torch::Tensor* initial_states,         // (num_seqs, width-1, dim) or nullptr
    torch::Tensor* final_states,           // (num_seqs, width-1, dim) or nullptr
    int width,
    bool silu_activation
) {
    auto options = input.options();
    int64_t dim = input.size(1);
    int64_t num_seqs = cu_seqlens.size() - 1;

    auto output = torch::zeros_like(input);

    for (int64_t seq_id = 0; seq_id < num_seqs; seq_id++) {
        int64_t start = cu_seqlens[seq_id];
        int64_t end = cu_seqlens[seq_id + 1];
        int64_t seq_len = end - start;

        // Extract this sequence
        auto seq_input = input.slice(0, start, end).unsqueeze(0);  // (1, seq_len, dim)

        // Get initial/final states for this sequence
        torch::Tensor seq_init;
        torch::Tensor seq_final;
        torch::Tensor* seq_init_ptr = nullptr;
        torch::Tensor* seq_final_ptr = nullptr;

        if (initial_states != nullptr) {
            seq_init = initial_states->select(0, seq_id).unsqueeze(0);  // (1, width-1, dim)
            seq_init_ptr = &seq_init;
        }
        if (final_states != nullptr) {
            seq_final_ptr = &seq_final;
        }

        // Run reference conv1d
        auto seq_output = conv1d_reference(
            seq_input, weight, bias, seq_init_ptr, seq_final_ptr, width, silu_activation
        );

        // Store output
        output.slice(0, start, end) = seq_output.squeeze(0);

        // Store final state
        if (final_states != nullptr) {
            final_states->select(0, seq_id) = seq_final.squeeze(0);
        }
    }

    return output;
}

// Reference for update kernel (decode stage)
// Processes seqlen new tokens per batch element, updating the conv state
// after each token and producing one output per token.
//
// The conv_state is a channel-last buffer (batch, state_len, dim) that caches
// the last state_len input tokens. On each call, new tokens shift old ones out
// and the convolution window slides forward. state_len >= width so that the
// boundary (the last width-1 entries) is always available for the next call.
//
// Input: (batch, seqlen, dim) - channel last
// Conv state: (batch, state_len, dim) - channel last, modified in place
// Weight: (dim, width)
// Output: (batch, seqlen, dim) - channel last
torch::Tensor conv1d_update_reference(
    const torch::Tensor& input,      // (batch, seqlen, dim) - channel last
    torch::Tensor& conv_state,       // (batch, state_len, dim) - channel last, modified in place
    const torch::Tensor& weight,     // (dim, width)
    const torch::Tensor& bias,       // (dim,) or empty
    int width,
    bool silu_activation
) {
    auto options = input.options();
    int64_t batch = input.size(0);
    int64_t seqlen = input.size(1);
    int64_t dim = input.size(2);
    int64_t state_len = conv_state.size(1);

    auto output = torch::zeros({batch, seqlen, dim}, options);

    for (int64_t b = 0; b < batch; b++) {
        for (int64_t c = 0; c < dim; c++) {
            // Initialize sliding window from last (width-1) entries in state
            // conv_state is (batch, state_len, dim), so index as [b][pos][c]
            std::vector<float> x_vals(width, 0.0f);
            for (int w = 0; w < width - 1; w++) {
                x_vals[w] = conv_state[b][state_len - (width - 1) + w][c].item<float>();
            }

            float bias_val = bias.numel() > 0 ? bias[c].item<float>() : 0.0f;

            // Process each new token sequentially
            for (int64_t t = 0; t < seqlen; t++) {
                float x_new = input[b][t][c].item<float>();
                x_vals[width - 1] = x_new;

                // Compute convolution over the window
                float acc = bias_val;
                for (int w = 0; w < width; w++) {
                    acc += x_vals[w] * weight[c][w].item<float>();
                }

                if (silu_activation) {
                    acc = acc / (1.0f + std::exp(-acc));
                }
                output[b][t][c] = acc;

                // Shift window left by 1
                for (int w = 0; w < width - 1; w++) {
                    x_vals[w] = x_vals[w + 1];
                }
            }

            // Update conv_state: shift left by seqlen, append new tokens
            // After update, state holds the last state_len inputs in order
            int64_t keep = state_len - seqlen;
            if (keep > 0) {
                for (int64_t i = 0; i < keep; i++) {
                    conv_state[b][i][c] = conv_state[b][i + seqlen][c];
                }
            }
            for (int64_t t = 0; t < seqlen; t++) {
                int64_t dst = keep + t;
                if (dst >= 0 && dst < state_len) {
                    conv_state[b][dst][c] = input[b][t][c].item<float>();
                }
            }
        }
    }

    return output;
}

// Build the expected conv_state from a forward pass.
// After processing a sequence (with optional initial_states prepended),
// the conv_state should contain the last state_len input tokens.
// This is what gets cached and fed into the update kernel on the next call.
//
// Input: (batch, seqlen, dim) - the input sequence
// Initial states: (batch, width-1, dim) or nullptr - prepended history
// Returns: (batch, state_len, dim) - the conv state to cache
torch::Tensor build_conv_state_from_fwd(
    const torch::Tensor& input,            // (batch, seqlen, dim)
    const torch::Tensor* initial_states,   // (batch, width-1, dim) or nullptr
    int64_t state_len,
    int width
) {
    auto options = input.options();
    int64_t batch = input.size(0);
    int64_t seqlen = input.size(1);
    int64_t dim = input.size(2);

    // Build the full token history: [initial_states | input]
    torch::Tensor history;
    if (initial_states != nullptr) {
        history = torch::cat({*initial_states, input}, /*dim=*/1); // (batch, width-1+seqlen, dim)
    } else {
        auto zeros = torch::zeros({batch, width - 1, dim}, options);
        history = torch::cat({zeros, input}, /*dim=*/1);
    }

    int64_t history_len = history.size(1);

    // Conv state = last state_len tokens from history
    int64_t start = history_len - state_len;
    if (start < 0) start = 0;
    return history.slice(1, start, history_len).clone();
}

// Reference for speculative decoding update.
// After a draft pass, K tokens were accepted per batch element.
// Input contains K+1 tokens: the K accepted draft tokens followed by 1 new token.
// The conv state is updated with all K+1 tokens, but only the output for the
// new token (position after the accepted ones) is returned.
//
// Input: (batch, 1+max_accepted, dim) - channel last
// Conv state: (batch, state_len, dim) - channel last, modified in place
// num_accepted: (batch,) int32 - how many tokens were accepted per batch
// Output: (batch, 1, dim) - just the new token's convolution output
torch::Tensor conv1d_spec_decoding_reference(
    const torch::Tensor& input,           // (batch, 1+max_accepted, dim)
    torch::Tensor& conv_state,            // (batch, state_len, dim)
    const torch::Tensor& weight,          // (dim, width)
    const torch::Tensor& bias,            // (dim,) or empty
    const torch::Tensor& num_accepted,    // (batch,) int32
    int width,
    bool silu_activation
) {
    auto options = input.options();
    int64_t batch = input.size(0);
    int64_t dim = input.size(2);
    int64_t state_len = conv_state.size(1);

    auto output = torch::zeros({batch, 1, dim}, options);

    for (int64_t b = 0; b < batch; b++) {
        int K = num_accepted[b].item<int>();
        int total = 1 + K;

        for (int64_t c = 0; c < dim; c++) {
            std::vector<float> x_vals(width, 0.0f);
            for (int w = 0; w < width - 1; w++) {
                x_vals[w] = conv_state[b][state_len - (width - 1) + w][c].item<float>();
            }
            float bias_val = bias.numel() > 0 ? bias[c].item<float>() : 0.0f;

            for (int t = 0; t < total; t++) {
                float x_new = input[b][t][c].item<float>();
                x_vals[width - 1] = x_new;

                float acc = bias_val;
                for (int w = 0; w < width; w++) {
                    acc += x_vals[w] * weight[c][w].item<float>();
                }
                if (silu_activation) {
                    acc = acc / (1.0f + std::exp(-acc));
                }

                // Output only for the token after all accepted ones
                if (t >= K) {
                    output[b][0][c] = acc;
                }

                for (int w = 0; w < width - 1; w++) {
                    x_vals[w] = x_vals[w + 1];
                }
            }

            // Update conv_state: shift left by total, fill with input tokens
            int64_t keep = state_len - total;
            if (keep > 0) {
                for (int64_t i = 0; i < keep; i++) {
                    conv_state[b][i][c] = conv_state[b][i + total][c];
                }
            }
            for (int t = 0; t < total; t++) {
                int64_t dst = keep + t;
                if (dst >= 0 && dst < state_len) {
                    conv_state[b][dst][c] = input[b][t][c].item<float>();
                }
            }
        }
    }

    return output;
}

// Reference for varlen update (packed decode).
// Each sequence gets 1 token. Input is packed as (total_tokens, dim).
// Processes each sequence independently through its conv state.
//
// Input: (total_tokens, dim) - packed
// Conv state: (num_seqs, state_len, dim) - modified in place
// cu_seqlens: (num_seqs + 1,)
// Output: (total_tokens, dim)
torch::Tensor conv1d_varlen_update_reference(
    const torch::Tensor& input,           // (total_tokens, dim)
    torch::Tensor& conv_state,            // (num_seqs, state_len, dim)
    const torch::Tensor& weight,          // (dim, width)
    const torch::Tensor& bias,            // (dim,) or empty
    const std::vector<int>& cu_seqlens,   // (num_seqs + 1,)
    int width,
    bool silu_activation
) {
    int64_t num_seqs = cu_seqlens.size() - 1;
    auto output = torch::zeros_like(input);

    for (int64_t s = 0; s < num_seqs; s++) {
        int start = cu_seqlens[s];
        int end = cu_seqlens[s + 1];

        // Extract this sequence's tokens: (seq_len, dim) -> (1, seq_len, dim)
        auto seq_input = input.slice(0, start, end).unsqueeze(0);

        // View into this sequence's conv state: (1, state_len, dim)
        auto seq_state = conv_state.slice(0, s, s + 1);

        // Run regular update reference (modifies seq_state in place via the view)
        auto seq_output = conv1d_update_reference(
            seq_input, seq_state, weight, bias, width, silu_activation
        );

        output.slice(0, start, end) = seq_output.squeeze(0);
    }

    return output;
}

// ============================================================================
// Test Functions
// ============================================================================

void print_usage(const char* program_name) {
    std::cout << "Conv1D CUDA Kernels Testing Harness\n\n";
    std::cout << "Usage: " << program_name << " [options]\n\n";
    std::cout << "Options:\n";
    std::cout << "  --mode <channellast|varlen|update|spec_decoding|varlen_update|all>  Test mode (default: all)\n";
    std::cout << "  --verbose                                Print detailed output\n";
    std::cout << "  --width <2|3|4>                         Filter by conv width (default: all)\n";
    std::cout << "  --atol <tol>                            Absolute tolerance (default: 0.01)\n";
    std::cout << "  --rtol <tol>                            Relative tolerance (default: 0.01)\n";
    std::cout << "  --help                                  Show this help message\n";
}

bool parse_args(int argc, char** argv, TestConfig& config) {
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];

        if (arg == "--help" || arg == "-h") {
            print_usage(argv[0]);
            return false;
        } else if (arg == "--mode" && i + 1 < argc) {
            std::string mode = argv[++i];
            // Reset all modes first
            config.test_channellast = false;
            config.test_varlen = false;
            config.test_update = false;
            config.test_spec_decoding = false;
            config.test_varlen_update = false;

            if (mode == "channellast") {
                config.test_channellast = true;
            } else if (mode == "varlen") {
                config.test_varlen = true;
            } else if (mode == "update") {
                config.test_update = true;
            } else if (mode == "spec_decoding") {
                config.test_spec_decoding = true;
            } else if (mode == "varlen_update") {
                config.test_varlen_update = true;
            } else if (mode == "all") {
                config.test_channellast = true;
                config.test_varlen = true;
                config.test_update = true;
                config.test_spec_decoding = true;
                config.test_varlen_update = true;
            } else {
                std::cerr << "Error: Invalid mode '" << mode << "'\n";
                return false;
            }
        } else if (arg == "--verbose") {
            config.verbose = true;
        } else if (arg == "--width" && i + 1 < argc) {
            config.filter_width = std::stoi(argv[++i]);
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

// Test channel-last forward kernel
bool test_channellast_fwd(const Conv1dTestShape& shape, const TestConfig& config) {
    std::cout << "\n--- Testing Channel-Last Fwd: " << shape.description << " ---\n";

    if (config.filter_width > 0 && shape.width != config.filter_width) {
        std::cout << "Skipped (width filter)\n";
        return true;
    }

    try {
        torch::Device device = torch::kCUDA;
        torch::TensorOptions bf16_opts = torch::TensorOptions().dtype(torch::kBFloat16).device(device);
        torch::TensorOptions fp32_opts = torch::TensorOptions().dtype(torch::kFloat32).device(device);

        cudaStream_t stream;
        CUDA_CHECK(cudaStreamCreate(&stream));

        // Create input tensors
        torch::Tensor input = torch::randn({shape.batch_size, shape.seq_len, shape.dim}, bf16_opts);
        torch::Tensor weight = torch::randn({shape.dim, shape.width}, bf16_opts);
        torch::Tensor bias = torch::randn({shape.dim}, bf16_opts);
        // Initial and final states
        torch::Tensor initial_states, final_states_ref, final_states_kernel;
        if (config.test_initial_states) {
            initial_states = torch::randn({shape.batch_size, shape.width - 1, shape.dim}, bf16_opts);
        }
        if (config.test_final_states) {
            final_states_ref = torch::zeros({shape.batch_size, shape.width - 1, shape.dim}, bf16_opts);
            final_states_kernel = torch::zeros({shape.batch_size, shape.width - 1, shape.dim}, bf16_opts);
        }

        // Compute reference (use fp32 for reference computation)
        auto input_f32 = input.to(torch::kFloat32);
        auto weight_f32 = weight.to(torch::kFloat32);
        auto bias_f32 = bias.to(torch::kFloat32);
        torch::Tensor init_f32 = config.test_initial_states ? initial_states.to(torch::kFloat32) : torch::Tensor();
        torch::Tensor final_f32;

        auto input_clone = input.clone();
        // Create custom tensors
        custom::Tensor input_c = from_torch_tensor(input_clone);
        custom::Tensor weight_c = from_torch_tensor(weight);

        std::optional<custom::Tensor> bias_c = custom::Tensor();
        bias_c = from_torch_tensor(bias);

        torch::Tensor* init_ptr = config.test_initial_states ? &init_f32 : nullptr;
        torch::Tensor* final_ptr = config.test_final_states ? &final_f32 : nullptr;

        std::optional<custom::Tensor> init_c = std::nullopt;
        std::optional<custom::Tensor> final_c = std::nullopt;
        std::optional<custom::Tensor> seq_idx_c = std::nullopt;

        if (config.test_initial_states) {
            init_c = from_torch_tensor(initial_states);
        }
        if (config.test_final_states) {
            final_c = from_torch_tensor(final_states_kernel);
        }
        auto output_ref = conv1d_reference(
            input_f32, weight_f32, bias_f32, init_ptr, final_ptr, shape.width, shape.silu_activation
        ).to(torch::kBFloat16);

        if (config.test_final_states) {
            final_states_ref = final_f32.to(torch::kBFloat16);
        }

        if (config.verbose) {
            std::cout << "Input shape: " << shape_to_string(input.sizes().vec()) << "\n";
            std::cout << "Weight shape: " << shape_to_string(weight.sizes().vec()) << "\n";
            std::cout << "Output shape: " << shape_to_string(output_ref.sizes().vec()) << "\n";
        }



        // Run kernel (returns output)
        auto start = std::chrono::high_resolution_clock::now();

        custom::Tensor output_c = tiny_infer::jit::causal_conv1d_channellast_fwd(
            input_c, weight_c, bias_c, init_c, final_c, seq_idx_c,
            shape.width, shape.silu_activation, stream);

        CUDA_CHECK(cudaStreamSynchronize(stream));

        auto end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
        std::cout << "Kernel execution time: " << duration.count() << " us\n";

        // Compare outputs
        std::cout << "Checking Output:\n";
        bool output_passed = check_tensor_close<__nv_bfloat16>(output_ref, output_c, config.atol, config.rtol);

        bool final_passed = true;
        if (config.test_final_states) {
            std::cout << "Checking Final States:\n";
            final_passed = check_tensor_close<__nv_bfloat16>(final_states_ref, *final_c, config.atol, config.rtol);
        }

        if (config.verbose) {
            std::cout << "\nSample output values (first 10):\n";
            std::cout << "Reference:\n";
            test_utils::inspect_tensor(output_ref, 10);
            std::cout << "Kernel:\n";
            test_utils::inspect_tensor(output_c, 10);
        }

        CUDA_CHECK(cudaStreamDestroy(stream));

        return output_passed && final_passed;

    } catch (const std::exception& e) {
        std::cerr << "\033[0;31mError: " << e.what() << "\033[0m\n";
        return false;
    }
}

// Test varlen forward kernel
bool test_varlen_fwd(const VarlenTestShape& shape, const TestConfig& config) {
    std::cout << "\n--- Testing Varlen Fwd: " << shape.description << " ---\n";

    if (config.filter_width > 0 && shape.width != config.filter_width) {
        std::cout << "Skipped (width filter)\n";
        return true;
    }

    try {
        torch::Device device = torch::kCUDA;
        torch::TensorOptions bf16_opts = torch::TensorOptions().dtype(torch::kBFloat16).device(device);
        torch::TensorOptions int32_opts = torch::TensorOptions().dtype(torch::kInt32).device(device);

        cudaStream_t stream;
        CUDA_CHECK(cudaStreamCreate(&stream));

        // Build cu_seqlens
        int64_t num_seqs = shape.seq_lengths.size();
        std::vector<int> cu_seqlens(num_seqs + 1);
        cu_seqlens[0] = 0;
        int64_t total_tokens = 0;
        for (size_t i = 0; i < num_seqs; i++) {
            total_tokens += shape.seq_lengths[i];
            cu_seqlens[i + 1] = static_cast<int>(total_tokens);
        }

        if (config.verbose) {
            std::cout << "Sequence lengths: [";
            for (size_t i = 0; i < shape.seq_lengths.size(); i++) {
                std::cout << shape.seq_lengths[i];
                if (i < shape.seq_lengths.size() - 1) std::cout << ", ";
            }
            std::cout << "]\n";
            std::cout << "Total tokens: " << total_tokens << "\n";
        }

        // Create input tensors
        torch::Tensor input = torch::randn({total_tokens, shape.dim}, bf16_opts);
        torch::Tensor weight = torch::randn({shape.dim, shape.width}, bf16_opts);
        torch::Tensor bias = torch::randn({shape.dim}, bf16_opts);
        // cu_seqlens on device
        torch::Tensor cu_seqlens_tensor = torch::from_blob(
            cu_seqlens.data(), {static_cast<int64_t>(cu_seqlens.size())}, torch::kInt32).to(device);


            // Create custom tensors
        auto input_clone = input.clone();
        custom::Tensor input_c = from_torch_tensor(input_clone);
        custom::Tensor weight_c = from_torch_tensor(weight);
        custom::Tensor cu_seqlens_c = from_torch_tensor(cu_seqlens_tensor);

        auto bias_clone = bias.clone();
        std::optional<custom::Tensor> bias_c = from_torch_tensor(bias_clone);
        // Initial and final states
        torch::Tensor initial_states, final_states_ref, final_states_kernel;
        if (config.test_initial_states) {
            initial_states = torch::randn({num_seqs, shape.width - 1, shape.dim}, bf16_opts);
        }
        if (config.test_final_states) {
            final_states_ref = torch::zeros({num_seqs, shape.width - 1, shape.dim}, bf16_opts);
            final_states_kernel = torch::zeros({num_seqs, shape.width - 1, shape.dim}, bf16_opts);
        }
        std::optional<custom::Tensor> init_c = std::nullopt;
        std::optional<custom::Tensor> final_c = std::nullopt;

        torch::Tensor initial_state_clone, final_states_kernel_clone;
        if (config.test_initial_states) {
            initial_state_clone = initial_states.clone();
            init_c = from_torch_tensor(initial_state_clone);
        }
        if (config.test_final_states) {
            final_states_kernel_clone = final_states_kernel.clone();
            final_c = from_torch_tensor(final_states_kernel_clone);
        }

        // Compute reference
        auto input_f32 = input.to(torch::kFloat32);
        auto weight_f32 = weight.to(torch::kFloat32);
        auto bias_f32 = bias.to(torch::kFloat32);
        torch::Tensor init_f32 = config.test_initial_states ? initial_states.to(torch::kFloat32) : torch::Tensor();
        torch::Tensor final_f32 = config.test_final_states ?
            torch::zeros({num_seqs, shape.width - 1, shape.dim}, torch::kFloat32).to(device) : torch::Tensor();

        torch::Tensor* init_ptr = config.test_initial_states ? &init_f32 : nullptr;
        torch::Tensor* final_ptr = config.test_final_states ? &final_f32 : nullptr;

        auto output_ref = conv1d_varlen_reference(
            input_f32, weight_f32, bias_f32, cu_seqlens, init_ptr, final_ptr,
            shape.width, shape.silu_activation
        ).to(torch::kBFloat16);

        if (config.test_final_states) {
            final_states_ref = final_f32.to(torch::kBFloat16);
        }

        
        

        // Run kernel (returns output)
        auto start = std::chrono::high_resolution_clock::now();

        custom::Tensor output_c = tiny_infer::jit::causal_conv1d_varlen_fwd(
            input_c, weight_c, bias_c, cu_seqlens_c, init_c, final_c,
            shape.width, shape.silu_activation, stream);

        CUDA_CHECK(cudaStreamSynchronize(stream));

        auto end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
        std::cout << "Kernel execution time: " << duration.count() << " us\n";

        // Compare outputs
        std::cout << "Checking Output:\n";
        bool output_passed = check_tensor_close<__nv_bfloat16>(output_ref, output_c, config.atol, config.rtol);

        bool final_passed = true;
        if (config.test_final_states) {
            std::cout << "Checking Final States:\n";
            final_passed = check_tensor_close<__nv_bfloat16>(final_states_ref, *final_c, config.atol, config.rtol);
        }

        if (config.verbose) {
            std::cout << "\nSample output values (first 10):\n";
            std::cout << "Reference:\n";
            test_utils::inspect_tensor(output_ref, 10);
            std::cout << "Kernel:\n";
            test_utils::inspect_tensor(output_c, 10);
        }

        CUDA_CHECK(cudaStreamDestroy(stream));

        return output_passed && final_passed;

    } catch (const std::exception& e) {
        std::cerr << "\033[0;31mError: " << e.what() << "\033[0m\n";
        return false;
    }
}

// Test update kernel (decode stage)
bool test_update(const UpdateTestShape& shape, const TestConfig& config) {
    std::cout << "\n--- Testing Update: " << shape.description << " ---\n";

    if (config.filter_width > 0 && shape.width != config.filter_width) {
        std::cout << "Skipped (width filter)\n";
        return true;
    }

    try {
        torch::Device device = torch::kCUDA;
        torch::TensorOptions bf16_opts = torch::TensorOptions().dtype(torch::kBFloat16).device(device);

        cudaStream_t stream;
        CUDA_CHECK(cudaStreamCreate(&stream));

        // All tensors are channel-last
        // Input/output: (batch, seqlen, dim)
        // Conv state: (batch, state_len, dim) - caches last state_len tokens
        torch::Tensor input = torch::randn({shape.batch_size, shape.seq_len, shape.dim}, bf16_opts);
        torch::Tensor weight = torch::randn({shape.dim, shape.width}, bf16_opts);
        torch::Tensor bias = torch::randn({shape.dim}, bf16_opts);
        torch::Tensor conv_state_ref = torch::randn({shape.batch_size, shape.state_len, shape.dim}, bf16_opts);
        torch::Tensor conv_state_kernel = conv_state_ref.clone();
        // Create custom tensors - all channel-last
        auto input_clone = input.clone();
        custom::Tensor input_c = from_torch_tensor(input_clone);
        custom::Tensor conv_state_c = from_torch_tensor(conv_state_kernel);
        custom::Tensor weight_c = from_torch_tensor(weight);

        std::optional<custom::Tensor> bias_c = from_torch_tensor(bias);

        // Compute reference (fp32, modifies conv_state_f32 in place)
        auto input_f32 = input.to(torch::kFloat32);
        auto conv_state_f32 = conv_state_ref.to(torch::kFloat32);
        auto weight_f32 = weight.to(torch::kFloat32);
        auto bias_f32 = bias.to(torch::kFloat32);

        auto output_ref = conv1d_update_reference(
            input_f32, conv_state_f32, weight_f32, bias_f32,
            shape.width, shape.silu_activation
        ).to(torch::kBFloat16);

        // conv_state_f32 has been updated in place by the reference
        auto conv_state_ref_updated = conv_state_f32.to(torch::kBFloat16);

        if (config.verbose) {
            std::cout << "Input shape: " << shape_to_string(input.sizes().vec()) << "\n";
            std::cout << "Conv state shape: " << shape_to_string(conv_state_ref.sizes().vec()) << "\n";
            std::cout << "Weight shape: " << shape_to_string(weight.sizes().vec()) << "\n";
        }

        std::optional<custom::Tensor> conv_state_indices_c = std::nullopt;
        std::optional<custom::Tensor> cache_seqlens_c = std::nullopt;

        // Run kernel (returns output)
        auto start = std::chrono::high_resolution_clock::now();
        std::optional<custom::Tensor> cu_seqlens_c = std::nullopt;
        custom::Tensor output_c = custom::empty_like(input_c);
        tiny_infer::jit::causal_conv1d_update(
            input_c, conv_state_c, weight_c, output_c, bias_c,
            conv_state_indices_c, cache_seqlens_c,
            cu_seqlens_c, cu_seqlens_c,
            shape.width, shape.silu_activation, stream);

        CUDA_CHECK(cudaStreamSynchronize(stream));

        auto end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
        std::cout << "Kernel execution time: " << duration.count() << " us\n";

        // Compare outputs
        std::cout << "Checking Output:\n";
        bool output_passed = check_tensor_close<__nv_bfloat16>(output_ref, output_c, config.atol, config.rtol);

        std::cout << "Checking Conv State Update:\n";
        bool state_passed = check_tensor_close<__nv_bfloat16>(conv_state_ref_updated, conv_state_c, config.atol, config.rtol);

        if (config.verbose) {
            std::cout << "\nSample output values (first 10):\n";
            std::cout << "Reference:\n";
            test_utils::inspect_tensor(output_ref, 10);
            std::cout << "Kernel:\n";
            test_utils::inspect_tensor(output_c, 10);
        }

        CUDA_CHECK(cudaStreamDestroy(stream));

        return output_passed && state_passed;

    } catch (const std::exception& e) {
        std::cerr << "\033[0;31mError: " << e.what() << "\033[0m\n";
        return false;
    }
}

// Test speculative decoding update
bool test_spec_decoding_update(const SpecDecodingTestShape& shape, const TestConfig& config) {
    std::cout << "\n--- Testing Spec Decoding Update: " << shape.description << " ---\n";

    if (config.filter_width > 0 && shape.width != config.filter_width) {
        std::cout << "Skipped (width filter)\n";
        return true;
    }

    try {
        torch::Device device = torch::kCUDA;
        torch::TensorOptions bf16_opts = torch::TensorOptions().dtype(torch::kBFloat16).device(device);
        torch::TensorOptions int32_opts = torch::TensorOptions().dtype(torch::kInt32).device(device);

        cudaStream_t stream;
        CUDA_CHECK(cudaStreamCreate(&stream));

        // Determine max accepted tokens across batch
        int max_accepted = *std::max_element(shape.num_accepted.begin(), shape.num_accepted.end());

        int num_draft_tokens = max_accepted + 2;
        // Input: (batch, num_draft_tokens, dim) — accepted draft tokens followed by new token
        
        torch::Tensor input = torch::randn({shape.batch_size, num_draft_tokens, shape.dim}, bf16_opts);
        torch::Tensor weight = torch::randn({shape.dim, shape.width}, bf16_opts);
        torch::Tensor bias = torch::randn({shape.dim}, bf16_opts);

        // Conv state
        torch::Tensor conv_state_ref = torch::randn({shape.batch_size, shape.state_len, shape.dim}, bf16_opts);
        torch::Tensor conv_state_kernel = conv_state_ref.clone();

        // num_accepted_tokens tensor
        torch::Tensor num_accepted_tensor = torch::from_blob(
            const_cast<int*>(shape.num_accepted.data()),
            {shape.batch_size}, torch::kInt32).to(device);

        // Compute reference (fp32)
        auto input_f32 = input.to(torch::kFloat32);
        auto conv_state_f32 = conv_state_ref.to(torch::kFloat32);
        auto weight_f32 = weight.to(torch::kFloat32);
        auto bias_f32 = bias.to(torch::kFloat32);
        auto num_accepted_cpu = num_accepted_tensor.to(torch::kCPU);

        auto output_ref = conv1d_spec_decoding_reference(
            input_f32, conv_state_f32, weight_f32, bias_f32,
            num_accepted_cpu, shape.width, shape.silu_activation
        ).to(torch::kBFloat16);

        auto conv_state_ref_updated = conv_state_f32.to(torch::kBFloat16);

        if (config.verbose) {
            std::cout << "Input shape: " << shape_to_string(input.sizes().vec()) << "\n";
            std::cout << "Conv state shape: " << shape_to_string(conv_state_ref.sizes().vec()) << "\n";
            std::cout << "Max accepted: " << max_accepted << "\n";
        }

        // Create custom tensors
        auto input_clone = input.clone();
        custom::Tensor input_c = from_torch_tensor(input_clone);
        custom::Tensor conv_state_c = from_torch_tensor(conv_state_kernel);
        custom::Tensor weight_c = from_torch_tensor(weight);
        auto bias_clone = bias.clone();
        std::optional<custom::Tensor> bias_c = from_torch_tensor(bias_clone);
        std::optional<custom::Tensor> conv_state_indices_c = std::nullopt;
        std::optional<custom::Tensor> cache_seqlens_c = std::nullopt;
        std::optional<custom::Tensor> num_accepted_c = from_torch_tensor(num_accepted_tensor);
        std::optional<custom::Tensor> cu_seqlens_c = std::nullopt;

        // Run kernel
        auto start = std::chrono::high_resolution_clock::now();

        custom::Tensor output_c = custom::empty({static_cast<size_t>(shape.batch_size), 1, static_cast<size_t>(shape.dim)}, input_c.dtype, input_c.device);
        tiny_infer::jit::causal_conv1d_update(
            input_c, conv_state_c, weight_c, output_c, bias_c,
            conv_state_indices_c, cache_seqlens_c,
            num_accepted_c, cu_seqlens_c,
            shape.width, shape.silu_activation, stream);

        CUDA_CHECK(cudaStreamSynchronize(stream));

        auto end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
        std::cout << "Kernel execution time: " << duration.count() << " us\n";

        // The kernel output is (batch, 1+max_accepted, dim) from empty_like(input),
        // but only position 0 has the actual output. Create a view for comparison.
        // We compare against output_ref which is (batch, 1, dim).
        // Build a custom::Tensor view pointing to the first token of each batch.
        custom::Tensor output_view;
        output_view.data = output_c.data;
        output_view.ndim = 3;
        output_view.shape[0] = shape.batch_size;
        output_view.shape[1] = 1;
        output_view.shape[2] = shape.dim;
        output_view.strides[0] = output_c.strides[0]; // batch stride spans full seqlen
        output_view.strides[1] = output_c.strides[1]; // seq stride
        output_view.strides[2] = output_c.strides[2]; // channel stride
        output_view.dtype = output_c.dtype;
        output_view.device = output_c.device;
        output_view.owns_memory = false;

        std::cout << "Checking Output (1 token per batch):\n";
        bool output_passed = check_tensor_close<__nv_bfloat16>(output_ref, output_view, config.atol, config.rtol);

        std::cout << "Checking Conv State Update:\n";
        bool state_passed = check_tensor_close<__nv_bfloat16>(conv_state_ref_updated, conv_state_c, config.atol, config.rtol);

        if (config.verbose) {
            std::cout << "\nSample output values (first 10):\n";
            std::cout << "Reference:\n";
            test_utils::inspect_tensor(output_ref, 10);
            std::cout << "Kernel:\n";
            test_utils::inspect_tensor(output_view, 10);
        }

        CUDA_CHECK(cudaStreamDestroy(stream));

        return output_passed && state_passed;

    } catch (const std::exception& e) {
        std::cerr << "\033[0;31mError: " << e.what() << "\033[0m\n";
        return false;
    }
}

// Test varlen update (packed decode)
bool test_varlen_update(const VarlenUpdateTestShape& shape, const TestConfig& config) {
    std::cout << "\n--- Testing Varlen Update: " << shape.description << " ---\n";

    if (config.filter_width > 0 && shape.width != config.filter_width) {
        std::cout << "Skipped (width filter)\n";
        return true;
    }

    try {
        torch::Device device = torch::kCUDA;
        torch::TensorOptions bf16_opts = torch::TensorOptions().dtype(torch::kBFloat16).device(device);

        cudaStream_t stream;
        CUDA_CHECK(cudaStreamCreate(&stream));

        // Each sequence gets 1 token (decode). total_tokens = num_seqs.
        int64_t total_tokens = shape.num_seqs;

        // Build cu_seqlens: [0, 1, 2, ..., num_seqs] since each seq has 1 token
        std::vector<int> cu_seqlens(shape.num_seqs + 1);
        for (int64_t i = 0; i <= shape.num_seqs; i++) {
            cu_seqlens[i] = static_cast<int>(i);
        }

        // Input: (total_tokens, dim) - packed, 1 token per sequence
        torch::Tensor input = torch::randn({total_tokens, shape.dim}, bf16_opts);
        torch::Tensor weight = torch::randn({shape.dim, shape.width}, bf16_opts);
        torch::Tensor bias = torch::randn({shape.dim}, bf16_opts);

        // Conv state: (num_seqs, state_len, dim)
        torch::Tensor conv_state_ref = torch::randn({shape.num_seqs, shape.state_len, shape.dim}, bf16_opts);
        torch::Tensor conv_state_kernel = conv_state_ref.clone();

        // cu_seqlens on device
        torch::Tensor cu_seqlens_tensor = torch::from_blob(
            cu_seqlens.data(), {static_cast<int64_t>(cu_seqlens.size())}, torch::kInt32).to(device);

        if (config.verbose) {
            std::cout << "Input shape: " << shape_to_string(input.sizes().vec()) << "\n";
            std::cout << "Conv state shape: " << shape_to_string(conv_state_ref.sizes().vec()) << "\n";
            std::cout << "Num seqs: " << shape.num_seqs << "\n";
        }

        // Compute reference (fp32)
        auto input_f32 = input.to(torch::kFloat32);
        auto conv_state_f32 = conv_state_ref.to(torch::kFloat32);
        auto weight_f32 = weight.to(torch::kFloat32);
        auto bias_f32 = bias.to(torch::kFloat32);

        auto output_ref = conv1d_varlen_update_reference(
            input_f32, conv_state_f32, weight_f32, bias_f32,
            cu_seqlens, shape.width, shape.silu_activation
        ).to(torch::kBFloat16);

        auto conv_state_ref_updated = conv_state_f32.to(torch::kBFloat16);

        // Create custom tensors
        custom::Tensor input_c = from_torch_tensor(input.clone());
        custom::Tensor conv_state_c = from_torch_tensor(conv_state_kernel);
        custom::Tensor weight_c = from_torch_tensor(weight.clone());
        custom::Tensor cu_seqlens_c = from_torch_tensor(cu_seqlens_tensor);
        std::optional<custom::Tensor> bias_c = from_torch_tensor(bias);
        std::optional<custom::Tensor> conv_state_indices_c = std::nullopt;
        std::optional<custom::Tensor> cache_seqlens_c = std::nullopt;
        std::optional<custom::Tensor> num_accepted_c = std::nullopt;
        std::optional<custom::Tensor> cu_seqlens_opt_c = from_torch_tensor(cu_seqlens_tensor.clone());

        // Run kernel
        auto start = std::chrono::high_resolution_clock::now();

        custom::Tensor output_c = custom::empty_like(input_c);
        tiny_infer::jit::causal_conv1d_update(
            input_c, conv_state_c, weight_c, output_c, bias_c,
            conv_state_indices_c, cache_seqlens_c,
            num_accepted_c, cu_seqlens_opt_c,
            shape.width, shape.silu_activation, stream);

        CUDA_CHECK(cudaStreamSynchronize(stream));

        auto end = std::chrono::high_resolution_clock::now();
        auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
        std::cout << "Kernel execution time: " << duration.count() << " us\n";

        // Compare outputs
        std::cout << "Checking Output:\n";
        bool output_passed = check_tensor_close<__nv_bfloat16>(output_ref, output_c, config.atol, config.rtol);

        std::cout << "Checking Conv State Update:\n";
        bool state_passed = check_tensor_close<__nv_bfloat16>(conv_state_ref_updated, conv_state_c, config.atol, config.rtol);

        if (config.verbose) {
            std::cout << "\nSample output values (first 10):\n";
            std::cout << "Reference:\n";
            test_utils::inspect_tensor(output_ref, 10);
            std::cout << "Kernel:\n";
            test_utils::inspect_tensor(output_c, 10);
        }

        CUDA_CHECK(cudaStreamDestroy(stream));

        return output_passed && state_passed;

    } catch (const std::exception& e) {
        std::cerr << "\033[0;31mError: " << e.what() << "\033[0m\n";
        return false;
    }
}

// ============================================================================
// Main
// ============================================================================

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

    std::cout << "============================================\n";
    std::cout << "Conv1D CUDA Kernels Testing Harness\n";
    std::cout << "============================================\n";
    std::cout << "Test channel-last fwd: " << (config.test_channellast ? "yes" : "no") << "\n";
    std::cout << "Test varlen fwd: " << (config.test_varlen ? "yes" : "no") << "\n";
    std::cout << "Test update: " << (config.test_update ? "yes" : "no") << "\n";
    std::cout << "Test spec decoding: " << (config.test_spec_decoding ? "yes" : "no") << "\n";
    std::cout << "Test varlen update: " << (config.test_varlen_update ? "yes" : "no") << "\n";
    std::cout << "Test initial states: " << (config.test_initial_states ? "yes" : "no") << "\n";
    std::cout << "Test final states: " << (config.test_final_states ? "yes" : "no") << "\n";
    if (config.filter_width > 0) {
        std::cout << "Filter width: " << config.filter_width << "\n";
    }

    int passed = 0, failed = 0;

    Compiler::init_static_vars(get_env<std::string>("LIBRARY_ROOT_PATH", ""), get_env<std::string>("CUDA_HOME_PATH"));
    // Run channel-last forward tests
    if (config.test_channellast) {
        std::cout << "\n=== Channel-Last Forward Tests ===\n";
        for (const auto& shape : channellast_test_shapes) {
            bool result = test_channellast_fwd(shape, config);
            if (result) {
                std::cout << "\033[0;32m[PASSED] " << shape.description << "\033[0m\n";
                passed++;
            } else {
                std::cout << "\033[0;31m[FAILED] " << shape.description << "\033[0m\n";
                failed++;
            }
        }
    }

    // Run varlen forward tests
    if (config.test_varlen) {
        std::cout << "\n=== Varlen Forward Tests ===\n";
        for (const auto& shape : varlen_test_shapes) {
            bool result = test_varlen_fwd(shape, config);
            if (result) {
                std::cout << "\033[0;32m[PASSED] " << shape.description << "\033[0m\n";
                passed++;
            } else {
                std::cout << "\033[0;31m[FAILED] " << shape.description << "\033[0m\n";
                failed++;
            }
        }
    }

    // Run update tests
    if (config.test_update) {
        std::cout << "\n=== Update (Decode) Tests ===\n";
        for (const auto& shape : update_test_shapes) {
            bool result = test_update(shape, config);
            if (result) {
                std::cout << "\033[0;32m[PASSED] " << shape.description << "\033[0m\n";
                passed++;
            } else {
                std::cout << "\033[0;31m[FAILED] " << shape.description << "\033[0m\n";
                failed++;
            }
        }
    }

    // Run speculative decoding tests
    if (config.test_spec_decoding) {
        std::cout << "\n=== Speculative Decoding Update Tests ===\n";
        for (const auto& shape : spec_decoding_test_shapes) {
            bool result = test_spec_decoding_update(shape, config);
            if (result) {
                std::cout << "\033[0;32m[PASSED] " << shape.description << "\033[0m\n";
                passed++;
            } else {
                std::cout << "\033[0;31m[FAILED] " << shape.description << "\033[0m\n";
                failed++;
            }
        }
    }

    // Run varlen update tests
    if (config.test_varlen_update) {
        std::cout << "\n=== Varlen Update (Packed Decode) Tests ===\n";
        for (const auto& shape : varlen_update_test_shapes) {
            bool result = test_varlen_update(shape, config);
            if (result) {
                std::cout << "\033[0;32m[PASSED] " << shape.description << "\033[0m\n";
                passed++;
            } else {
                std::cout << "\033[0;31m[FAILED] " << shape.description << "\033[0m\n";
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
