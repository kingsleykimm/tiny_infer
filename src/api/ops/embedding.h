/**
 * @file api/ops/embedding.h
 * @brief Embedding operations API
 *
 * Exposes embedding lookup kernels:
 * - Token embedding lookup
 */
#pragma once

#include <tiny_infer/kernels/embedding.cuh>
#include <tiny_infer/utils/tensor.h>

namespace tiny_infer {
namespace ops {

// =============================================================================
// Token Embedding
// =============================================================================

/**
 * @brief Look up token embeddings from vocabulary
 *
 * output[i] = weights[tokens[i]]
 *
 * @param tokens Input token indices (int32)
 * @param output Output embeddings (B, S, D)
 * @param weights Embedding table (V, D)
 * @param stream CUDA stream
 */
using ::embed_tokens;

}  // namespace ops
}  // namespace tiny_infer
