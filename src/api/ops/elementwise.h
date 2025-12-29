/**
 * @file api/ops/elementwise.h
 * @brief Element-wise operations API
 *
 * Exposes element-wise kernels:
 * - Addition
 * - Type casting (BF16 <-> FP32 <-> FP8)
 * - Tensor permutation
 */
#pragma once

#include <tiny_infer/kernels/addition.cuh>
#include <tiny_infer/kernels/cast.cuh>
#include <tiny_infer/kernels/layout.cuh>
#include <tiny_infer/utils/tensor.h>

namespace tiny_infer {
namespace ops {

// =============================================================================
// Addition
// =============================================================================

/**
 * @brief Element-wise addition: C = A + B
 *
 * @param A First input tensor
 * @param B Second input tensor
 * @param C Output tensor
 * @param stream CUDA stream
 */
using ::add;

// =============================================================================
// Type Casting
// =============================================================================

/**
 * @brief Cast tensor between dtypes
 *
 * Supports:
 * - BF16 <-> FP32
 * - BF16 -> FP8 (with block scaling)
 *
 * @param inp Input tensor
 * @param out Output tensor (different dtype)
 * @param scale Optional scale tensor for FP8 quantization
 * @param stream CUDA stream
 */
using ::cast;

// =============================================================================
// Layout Operations
// =============================================================================

/**
 * @brief Permute tensor dimensions
 *
 * @param inp Input tensor
 * @param out Output tensor
 * @param dim1 First dimension to swap
 * @param dim2 Second dimension to swap
 * @param stream CUDA stream
 */
using ::permute;

}  // namespace ops
}  // namespace tiny_infer
