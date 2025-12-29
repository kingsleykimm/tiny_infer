/**
 * @file api/inference/cache.h
 * @brief KV Cache management API
 *
 * Exposes KV cache implementations for efficient inference:
 * - Vector-based cache
 * - Tensor-based cache
 * - Multi-layer cache management
 */
#pragma once

#include <tiny_infer/model/kv_cache.h>
#include <tiny_infer/utils/tensor.h>

namespace tiny_infer {
namespace inference {

// =============================================================================
// Cache Layer Interface
// =============================================================================

/**
 * @brief Abstract KV cache layer
 *
 * Interface for storing key-value pairs for a single transformer layer.
 *
 * Methods:
 * - prefill_cache(key, value, seq_dim, k_stream, v_stream) - Initial cache fill
 * - update_cache(key, value, seq_dim, k_stream, v_stream) - Incremental update
 */
using ::CacheLayer;

// =============================================================================
// Cache Implementations
// =============================================================================

/**
 * @brief Vector-based KV cache layer
 *
 * Stores K/V as vectors of tensors. Simple but may have memory management issues.
 */
using ::KVLayerVector;

/**
 * @brief Tensor-based KV cache layer
 *
 * Stores K/V as pre-allocated contiguous tensors. More efficient for known sequence lengths.
 */
using ::KVLayerTensor;

// =============================================================================
// Multi-Layer Cache
// =============================================================================

/**
 * @brief Full KV cache for all transformer layers
 *
 * Manages cache layers for the entire model.
 *
 * Methods:
 * - KVCache(num_layers, max_batch_size, max_pos_embeddings, cache_type)
 * - initialize_layers(...) - Initialize all cache layers
 * - set_prefill_stage(bool) - Switch between prefill and decode modes
 *
 * @code
 * KVCache cache(32, 1, 2048, "tensor");
 * cache.initialize_layers(32, 1, 2048, "tensor");
 * cache.set_prefill_stage(true);  // For initial prompt
 * // ... run prefill ...
 * cache.set_prefill_stage(false); // For token-by-token generation
 * @endcode
 */
using ::KVCache;

}  // namespace inference
}  // namespace tiny_infer
