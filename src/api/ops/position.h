/**
 * @file api/ops/position.h
 * @brief Positional encoding operations API
 *
 * Exposes positional encoding kernels:
 * - RoPE (Rotary Position Embedding)
 */
#pragma once

#include <tiny_infer/kernels/rope.cuh>
#include <tiny_infer/utils/tensor.h>

namespace tiny_infer {
namespace ops {

// =============================================================================
// Rotary Position Embedding (RoPE)
// =============================================================================

/**
 * @brief Apply Rotary Position Embedding in-place
 *
 * Applies rotation to query/key tensors based on position.
 * Supports both standard and interleaved (Llama-style) layouts.
 *
 * @param A Input tensor to rotate in-place (B, H, S, D)
 * @param rope_theta Base frequency for rotary encoding
 * @param interleaved Whether to use interleaved layout (Llama-style)
 * @param seq_ind Starting sequence index (for incremental decoding)
 * @param stream CUDA stream
 */
using ::RoPE;

}  // namespace ops
}  // namespace tiny_infer
