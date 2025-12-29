/**
 * @file api/data/dataloader.h
 * @brief Data loading API
 *
 * Exposes data loading utilities for training:
 * - Binary file loading
 * - Batch iteration
 * - Shuffling
 */
#pragma once

#include <tiny_infer/training/dataloader.h>
#include <tiny_infer/utils/tensor.h>

namespace tiny_infer {
namespace data {

// =============================================================================
// DataLoader
// =============================================================================

/**
 * @brief Data loader for training
 *
 * Loads pre-tokenized sequences from binary files.
 *
 * Methods:
 * - load_file(path, eos_token_id) - Load binary data file
 * - shuffle(seed) - Shuffle sequences
 * - load_batch(batch_size, move_to_device) -> Tensor - Get next batch
 *
 * @code
 * DataLoader loader;
 * loader.load_file("train.bin", tokenizer.eos_token_id);
 * loader.shuffle(std::mt19937(42));
 *
 * for (int i = 0; i < num_batches; i++) {
 *     auto batch = loader.load_batch(32, true);
 *     // ... training step ...
 * }
 * @endcode
 */
using ::DataLoader;

}  // namespace data
}  // namespace tiny_infer
