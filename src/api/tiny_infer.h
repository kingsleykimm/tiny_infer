/**
 * @file api/tiny_infer.h
 * @brief Main tiny_infer API header
 *
 * Single include for the entire tiny_infer library.
 *
 * @code
 * #include <api/tiny_infer.h>
 *
 * using namespace tiny_infer;
 *
 * int main() {
 *     // Load model
 *     auto model = models::Qwen2Model::load_qwen2_model("/path/to/model", 0);
 *
 *     // Tokenize
 *     auto tok = data::init_tokenizer("/path/to/model");
 *     auto input = data::encode_tensor(tok.tokenizer, "Hello, world!");
 *
 *     // Generate
 *     runtime::StreamPool streams(8, 1);
 *     auto output = model->generate(input, handle, workspace, ws_size, streams, 100, true);
 *
 *     // Decode
 *     auto text = data::decode(tok.tokenizer, output.tolist<int32_t>());
 * }
 * @endcode
 */
#pragma once

// =============================================================================
// Core Data Types
// =============================================================================
#include "data/tensor.h"

// =============================================================================
// Low-Level Operations (Kernels)
// =============================================================================
#include "ops/matmul.h"
#include "ops/attention.h"
#include "ops/normalization.h"
#include "ops/activation.h"
#include "ops/elementwise.h"
#include "ops/embedding.h"
#include "ops/position.h"
#include "ops/sampling.h"

// =============================================================================
// Neural Network Layers
// =============================================================================
#include "nn/layers.h"

// =============================================================================
// Model Architectures
// =============================================================================
#include "models/qwen.h"

// =============================================================================
// Inference Utilities
// =============================================================================
#include "inference/cache.h"

// =============================================================================
// Data Loading & Tokenization
// =============================================================================
#include "data/tokenizer.h"
#include "data/dataloader.h"

// =============================================================================
// Runtime Utilities
// =============================================================================
#include "runtime/device.h"
#include "runtime/jit.h"

// =============================================================================
// Convenience Namespace Aliases
// =============================================================================
namespace tiny_infer {

// Bring commonly used types to top level
using Tensor = at::Tensor;
using data::custom::Weight;
using ScalarType = c10::ScalarType;
using runtime::StreamPool;

}  // namespace tiny_infer
