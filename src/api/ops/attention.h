/**
 * @file api/ops/attention.h
 * @brief Attention kernel operations API
 *
 * Exposes attention computation kernels:
 * - Flash attention style kernels
 * - Hopper-optimized attention
 * - Multi-head and grouped-query attention support
 */
#pragma once

#include <tiny_infer/kernels/attention.cuh>
#include <tiny_infer/kernels/hopper_attention.cuh>
#include <tiny_infer/utils/tensor.h>

namespace tiny_infer {
namespace ops {

// =============================================================================
// Standard Attention
// =============================================================================

/**
 * @brief Compute scaled dot-product attention
 *
 * O = softmax(Q @ K^T / sqrt(d)) @ V
 *
 * @param Q Query tensor (B, H, N, D)
 * @param K Key tensor (B, H_kv, N, D)
 * @param V Value tensor (B, H_kv, N, D)
 * @param O Output tensor (B, H, N, D)
 * @param lse Log-sum-exp for numerical stability
 * @param type Attention type string
 * @param stream CUDA stream
 */
using ::attention;

// =============================================================================
// Hopper-Optimized Attention (SM90+)
// =============================================================================

/**
 * @brief CUTLASS-based attention for Hopper GPUs
 *
 * Uses TMA and wgmma for optimal performance on H100.
 *
 * @param Query Query tensor
 * @param Key Key tensor
 * @param Value Value tensor
 * @param Output Output tensor
 * @param lse Log-sum-exp tensor
 * @param is_causal Whether to apply causal masking
 * @param num_q_heads Number of query heads
 * @param num_k_heads Number of key/value heads
 * @param seq_ind Current sequence index (for incremental decoding)
 * @param stream CUDA stream
 */
using ::cutlass_attention_bf16_fp32;

}  // namespace ops
}  // namespace tiny_infer
