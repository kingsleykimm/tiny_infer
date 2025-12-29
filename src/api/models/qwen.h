/**
 * @file api/models/qwen.h
 * @brief Qwen model family API
 *
 * Exposes complete model implementations:
 * - Qwen2 (standard transformer)
 * - Qwen3-Next (with GatedDeltaNet)
 */
#pragma once

#include <tiny_infer/model/qwen2.h>
#include <tiny_infer/model/qwen3_next.h>
#include <tiny_infer/model/model_common.h>
#include <tiny_infer/utils/tensor.h>

namespace tiny_infer {
namespace models {

// =============================================================================
// Model Configuration
// =============================================================================

/**
 * @brief Generation configuration
 *
 * Controls text generation behavior:
 * - max_new_tokens
 * - temperature
 * - top_k, top_p
 * - repetition_penalty
 * - etc.
 */
using ::GenerationConfig;

/**
 * @brief Qwen2 model configuration
 *
 * Mirrors HuggingFace config.json:
 * - vocab_size, hidden_size
 * - num_attention_heads, num_key_value_heads
 * - num_hidden_layers, intermediate_size
 * - rope_theta, rms_norm_eps
 * - token IDs (eos, bos, pad)
 */
using ::Qwen2ModelConfig;

// =============================================================================
// Qwen2 Model
// =============================================================================

/**
 * @brief Qwen2 transformer model
 *
 * Full decoder-only transformer with:
 * - Token embeddings
 * - N transformer layers (Attention + MLP)
 * - Final RMSNorm
 * - LM head
 *
 * Methods:
 * - load_qwen2_model(path, device) -> unique_ptr<Qwen2Model>
 * - forward(batch, cache, handle, workspace, ws_size, streams) -> Tensor
 * - generate(batch, handle, workspace, ws_size, streams, max_tokens, use_cache) -> Tensor
 * - organize_model() - Organize weights into layers
 * - print() - Debug print model structure
 *
 * @code
 * auto model = Qwen2Model::load_qwen2_model("/path/to/model", 0);
 * model->organize_model();
 * auto logits = model->forward(input_ids, cache, handle, workspace, ws_size, streams);
 * auto output_ids = model->generate(input_ids, handle, workspace, ws_size, streams, 100, true);
 * @endcode
 */
using ::Qwen2Model;

// =============================================================================
// Utility Functions
// =============================================================================

/**
 * @brief Load generation config from JSON file
 *
 * @param config Model config to update
 * @param path Path to generation_config.json
 */
using ::add_generation_config;

}  // namespace models
}  // namespace tiny_infer
