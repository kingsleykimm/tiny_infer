/**
 * @file api/nn/layers.h
 * @brief Neural network layer building blocks API
 *
 * Exposes high-level layer abstractions:
 * - Linear
 * - Embedding
 * - RMSNorm
 * - MLP (SwiGLU-based)
 * - Attention
 */
#pragma once

#include <tiny_infer/model/layers/block.h>
#include <tiny_infer/model/layers/embedding.h>
#include <tiny_infer/model/layers/linear.h>
#include <tiny_infer/model/layers/rmsnorm.h>
#include <tiny_infer/model/layers/mlp.h>
#include <tiny_infer/model/layers/attention.h>
#include <tiny_infer/model/layers/mixture_of_experts.h>
#include <tiny_infer/model/layers/gated_attention.h>
#include <tiny_infer/model/layers/gated_delta_net.h>
#include <tiny_infer/utils/tensor.h>

namespace tiny_infer {
namespace nn {

// =============================================================================
// Base Block
// =============================================================================

/**
 * @brief Base class for all neural network blocks
 *
 * Provides:
 * - Device management (to())
 * - Name and dtype tracking
 * - Debug printing
 */
using ::Block;

// =============================================================================
// Embedding Layer
// =============================================================================

/**
 * @brief Token embedding lookup layer
 *
 * Maps token indices to dense vectors.
 *
 * Methods:
 * - forward(input, stream) -> Tensor
 * - to(device) - Move to device
 *
 * @code
 * Embedding embed(weight_tensor);
 * auto output = embed.forward(token_ids, stream);
 * @endcode
 */
using ::Embedding;

// =============================================================================
// Linear Layer
// =============================================================================

/**
 * @brief Linear (fully-connected) layer
 *
 * Computes: output = input @ weight^T + bias
 *
 * Supports:
 * - Optional bias
 * - Fused residual addition
 * - FP8 quantized weights (via Weight class)
 *
 * Methods:
 * - forward(input, handle, workspace, workspace_size, stream) -> Tensor
 * - forward(input, residual, handle, ...) -> Tensor (fused residual)
 * - to(device) - Move to device
 *
 * @code
 * Linear linear(weight_tensor, bias_tensor);
 * auto output = linear.forward(input, handle, workspace, ws_size, stream);
 * @endcode
 */
using ::Linear;

// =============================================================================
// RMSNorm Layer
// =============================================================================

/**
 * @brief Root Mean Square Layer Normalization
 *
 * Computes: output = input / rms(input) * weight
 *
 * Supports fused residual for transformer blocks.
 *
 * Methods:
 * - forward(input, residual, is_prenorm, dim, eps, stream) -> Tensor
 * - to(device) - Move to device
 *
 * @code
 * RMSNorm norm(weight_tensor, eps);
 * auto output = norm.forward(input, residual, true, dim, eps, stream);
 * @endcode
 */
using ::RMSNorm;

// =============================================================================
// MLP Block (SwiGLU)
// =============================================================================

/**
 * @brief MLP block with SwiGLU activation
 *
 * Architecture:
 * - gate = swish(input @ gate_proj)
 * - up = input @ up_proj
 * - output = (gate * up) @ down_proj
 *
 * Methods:
 * - forward(input, residual, handle, workspace, workspace_size, stream) -> Tensor
 * - to(device) - Move to device
 *
 * @code
 * MLP mlp(up_proj, down_proj, gate_proj);
 * auto output = mlp.forward(input, residual, handle, workspace, ws_size, stream);
 * @endcode
 */
using ::MLP;

// =============================================================================
// Attention Block
// =============================================================================

/**
 * @brief Multi-head attention block with integrated MLP
 *
 * Full transformer layer including:
 * - Pre-attention RMSNorm
 * - Q/K/V projections
 * - Scaled dot-product attention
 * - Output projection
 * - Post-attention RMSNorm
 * - MLP block
 *
 * Supports:
 * - Grouped-Query Attention (GQA)
 * - KV caching for incremental decoding
 * - CUDA graph capture
 *
 * Methods:
 * - forward(input, cache_layer, head_dim, rope_theta, handle, workspace, ws_size, streams) -> Tensor
 * - to(device) - Move to device
 *
 * @code
 * Attention attn(q_proj, k_proj, v_proj, o_proj, mlp, input_ln, post_ln,
 *                is_gqa, use_graph, num_q_heads, num_kv_heads, layer_idx, rope_theta, eps);
 * auto output = attn.forward(input, cache, head_dim, rope_theta, handle, workspace, ws_size, streams);
 * @endcode
 */
using ::Attention;

// =============================================================================
// Mixture of Experts
// =============================================================================

/**
 * @brief Mixture of Experts block
 *
 * Contains multiple expert MLPs with routing.
 */
using ::MixtureOfExperts;

/**
 * @brief Gated attention with MoE
 *
 * Attention block that uses MoE instead of standard MLP.
 */
using ::GatedAttention;

/**
 * @brief Gated DeltaNet (Qwen3-Next architecture)
 *
 * Alternative attention mechanism for efficient inference.
 */
using ::GatedDeltaNet;

}  // namespace nn
}  // namespace tiny_infer
