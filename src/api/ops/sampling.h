/**
 * @file api/ops/sampling.h
 * @brief Sampling and decoding operations API
 *
 * Exposes sampling kernels:
 * - Softmax
 * - Vocabulary softmax with seen token tracking
 * - Greedy decoding
 */
#pragma once

#include <tiny_infer/kernels/softmax.cuh>
#include <tiny_infer/kernels/mark_seen.cuh>
#include <tiny_infer/utils/tensor.h>

namespace tiny_infer {
namespace ops {

// =============================================================================
// Softmax
// =============================================================================

/**
 * @brief Compute softmax along specified dimension
 *
 * output[i] = exp(input[i]) / sum(exp(input))
 *
 * @param inp Input tensor (modified in-place)
 * @param dim Dimension to apply softmax
 * @param stream CUDA stream
 */
using ::softmax;

// =============================================================================
// Vocabulary Sampling
// =============================================================================

/**
 * @brief Softmax over vocabulary with seen token tracking
 *
 * Used for generation to avoid repetition.
 *
 * @param inp Input logits (B, V)
 * @param out Output token indices (B,)
 * @param seen_tokens Boolean mask of seen tokens
 * @param cur_token Current token position
 * @param stream CUDA stream
 */
using ::vocab_softmax;

/**
 * @brief Greedy decode (argmax) with seen token tracking
 *
 * @param inp Input logits (B, V)
 * @param out Output token indices (B,)
 * @param seen_tokens Boolean mask of seen tokens
 * @param cur_token Current token position
 * @param stream CUDA stream
 */
using ::greedy_decode;

// =============================================================================
// Token Tracking
// =============================================================================

/**
 * @brief Mark tokens as seen for repetition penalty
 *
 * @param seen_tokens Boolean mask to update
 * @param token_inds Token indices to mark as seen
 * @param stream CUDA stream
 */
using ::mark_seen_tokens;

}  // namespace ops
}  // namespace tiny_infer
