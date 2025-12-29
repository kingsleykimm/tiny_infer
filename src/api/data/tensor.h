/**
 * @file api/data/tensor.h
 * @brief Tensor and data types API
 *
 * Exposes core data structures:
 * - Tensor class
 * - Weight class (with optional scale for FP8)
 * - Data types and utilities
 * - Tensor factory functions
 */
#pragma once

#include <tiny_infer/utils/tensor.h>
#include <tiny_infer/utils/dtype.h>
#include <tiny_infer/utils/types.h>

namespace tiny_infer {
namespace data {

// =============================================================================
// Data Types
// =============================================================================

/**
 * @brief Tensor data types
 *
 * Supported types:
 * - FP32, FP16, BF16
 * - INT64, INT32, INT16, INT8
 * - BOOL
 * - FP8 (E4M3)
 */
using ::TensorDType;

/**
 * @brief Scale factor types for quantized tensors
 *
 * - None: No scaling
 * - Scale1D_128: Per-128-element row scaling (for activations)
 * - Scale2D_128: Per-128x128-block scaling (for weights)
 */
using ::ScaleFactor;

/**
 * @brief Memory layout
 *
 * - MN: Column-major style
 * - K: Row-major style
 */
using ::Major;

/**
 * @brief GEMM operation types
 *
 * - Normal: Standard GEMM
 * - MGroupedContiguous: Grouped GEMM with contiguous experts
 * - MGroupedMasked: Grouped GEMM with masking
 * - Batched: Batched GEMM
 */
using ::GemmType;

// =============================================================================
// Tensor Class
// =============================================================================

namespace custom {

/**
 * @brief Core tensor class
 *
 * Contiguous memory store supporting:
 * - Multiple data types (FP32, BF16, FP8, etc.)
 * - CPU and CUDA devices
 * - Up to 5 dimensions
 * - PyTorch interop (from_torch_tensor, to_torch_tensor)
 *
 * Key methods:
 * - nelem() -> size_t: Total number of elements
 * - nbytes() -> size_t: Size in bytes
 * - size(dim) -> size_t: Size of dimension
 * - stride(dim) -> size_t: Stride of dimension
 * - to(device) -> Tensor: Move to device
 * - to(dtype) -> Tensor: Cast to dtype
 * - get_data<T>() -> T*: Get typed data pointer
 * - item() -> variant: Get scalar value
 * - tolist<T>() -> vector<T>: Convert to vector
 * - reshape(new_shape): Reshape in-place
 * - to_torch_tensor() -> torch::Tensor: Convert to PyTorch
 * - operator[](Index) -> Tensor: Indexing/slicing
 *
 * @code
 * auto tensor = custom::empty({32, 128, 768}, TensorDType::BF16, 0);
 * auto slice = tensor[{0, Slice(0, 64), Ellipsis}];
 * float* data = tensor.get_data<float>();
 * @endcode
 */
using ::custom::Tensor;

/**
 * @brief Weight container with optional FP8 scale
 *
 * For standard weights (FP32/BF16):
 * @code
 * Weight w(tensor);
 * @endcode
 *
 * For FP8 quantized weights:
 * @code
 * Weight w(fp8_tensor, scale_inv_tensor);
 * @endcode
 */
using ::custom::Weight;

/**
 * @brief Indexing types for tensor slicing
 */
using ::custom::Slice;
using ::custom::Colon;
using ::custom::Index;
using ::custom::IndexType;

}  // namespace custom

// =============================================================================
// Tensor Factory Functions
// =============================================================================

namespace custom {

/**
 * @brief Create uninitialized tensor
 *
 * @param shape Tensor shape
 * @param dtype Data type
 * @param device Device ID (-1 for CPU, >= 0 for CUDA)
 * @param stream Optional CUDA stream
 * @param blocking Whether to synchronize
 */
using ::custom::empty;
using ::custom::empty_like;

/**
 * @brief Create zero-initialized tensor
 */
using ::custom::zeros;
using ::custom::zeros_like;

/**
 * @brief Create tensor filled with ones
 */
using ::custom::ones;
using ::custom::ones_like;

/**
 * @brief Create tensor filled with a value
 *
 * @code
 * auto tensor = custom::full({32, 128}, 0.5f, 0);
 * @endcode
 */
using ::custom::full;
using ::custom::full_like;

/**
 * @brief Create view with new shape (shared memory)
 */
using ::custom::view;

/**
 * @brief Deep copy tensor
 */
using ::custom::deepcopy;

/**
 * @brief Shallow copy (shared memory)
 */
using ::custom::shallow_copy;

/**
 * @brief Convert from PyTorch tensor
 *
 * @param tensor PyTorch tensor
 * @param keep_alive Keep PyTorch tensor alive (for memory safety)
 */
using ::custom::from_torch_tensor;

/**
 * @brief Concatenate tensors along dimension
 */
using ::custom::concat;

/**
 * @brief Stack tensors along new dimension
 */
using ::custom::stack;

/**
 * @brief Remove singleton dimensions
 */
using ::custom::squeeze;

/**
 * @brief Add singleton dimension
 */
using ::custom::unsqueeze;

/**
 * @brief Repeat tensor along dimension
 */
using ::custom::repeat;
using ::custom::repeat_interleave;

/**
 * @brief Pad sequences to equal length
 */
using ::custom::pad_sequence;

/**
 * @brief Broadcast tensor to reference shape
 */
using ::custom::broadcast_to;

}  // namespace custom

// =============================================================================
// Type Utilities
// =============================================================================

/**
 * @brief Get size of dtype in bytes
 */
using ::get_type_size;

/**
 * @brief Convert dtype to string
 */
using ::type_to_string;

/**
 * @brief Convert between TensorDType and torch ScalarType
 */
using ::from_torch_type;
using ::to_torch_type;

/**
 * @brief Floating point info (eps, min, max)
 */
using ::DTypeFInfo;
using ::get_finfo_from_TDType;

}  // namespace data
}  // namespace tiny_infer
