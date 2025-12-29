/**
 * @file api/data/tokenizer.h
 * @brief Tokenization API
 *
 * Exposes tokenization utilities:
 * - Tokenizer loading and configuration
 * - Encode/decode functions
 * - Chat template application
 */
#pragma once

#include <tiny_infer/training/tokenizer.h>
#include <tiny_infer/utils/tensor.h>

namespace tiny_infer {
namespace data {

// =============================================================================
// Tokenizer
// =============================================================================

/**
 * @brief Tokenizer container with chat template support
 *
 * Wraps HuggingFace tokenizers-cpp with:
 * - Tokenizer model
 * - Chat template (minja-based)
 * - Token IDs (pad, eos, bos)
 *
 * @code
 * TokenizerShell tok = init_tokenizer("/path/to/model");
 * add_tokenizer_config(tok, "/path/to/tokenizer_config.json");
 * @endcode
 */
using ::TokenizerShell;

/**
 * @brief Initialize tokenizer from model path
 *
 * Loads tokenizer.json from the model directory.
 *
 * @param model_path Path to model directory
 * @return TokenizerShell Initialized tokenizer
 */
using ::init_tokenizer;

/**
 * @brief Add tokenizer configuration
 *
 * Loads additional config (chat_template, special tokens) from tokenizer_config.json.
 *
 * @param tokenizer_shell Tokenizer to configure
 * @param config_path Path to tokenizer_config.json
 */
using ::add_tokenizer_config;

// =============================================================================
// Encoding
// =============================================================================

/**
 * @brief Encode text to token IDs
 *
 * @param tokenizer Tokenizer instance
 * @param text Input text
 * @return vector<int32_t> Token IDs
 */
using ::encode;

/**
 * @brief Encode text to tensor
 *
 * @param tokenizer Tokenizer instance
 * @param text Input text
 * @return Tensor Token IDs as tensor
 */
using ::encode_tensor;

/**
 * @brief Encode batch of texts to padded tensor
 *
 * @param tokenizer_shell Tokenizer with config
 * @param texts Vector of input texts
 * @param padding_side "left" or "right"
 * @param streams Stream pool for async operations
 * @return Tensor Padded token IDs (B, S)
 */
using ::encode_batch_tensor;

// =============================================================================
// Decoding
// =============================================================================

/**
 * @brief Decode token IDs to text
 *
 * @param tokenizer Tokenizer instance
 * @param tokens Token IDs
 * @return string Decoded text
 */
using ::decode;

/**
 * @brief Decode tensor of token IDs
 *
 * @param tokenizer Tokenizer instance
 * @param tokens Token tensor
 * @return vector<string> Decoded texts
 */
using ::decode_tensor;

// =============================================================================
// Chat Templates
// =============================================================================

/**
 * @brief Apply chat template to conversation
 *
 * Uses minja (Jinja2 subset) to format conversations.
 *
 * @param tokenizer_shell Tokenizer with chat_template
 * @param chat Vector of conversations (JSON arrays of {role, content})
 * @param streams Stream pool
 * @param tokenize Whether to tokenize output
 * @param add_generation_prompt Whether to add generation prompt
 * @param padding Whether to pad sequences
 * @return variant<vector<string>, Tensor> Formatted strings or token tensor
 *
 * @code
 * nlohmann::ordered_json conv = {
 *     {{"role", "user"}, {"content", "Hello!"}},
 *     {{"role", "assistant"}, {"content", "Hi there!"}}
 * };
 * auto result = apply_chat_template(tok, {conv}, streams, true, true, false);
 * @endcode
 */
using ::apply_chat_template;

}  // namespace data
}  // namespace tiny_infer
