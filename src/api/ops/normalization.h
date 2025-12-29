/**
 * @file api/ops/normalization.h
 * @brief Normalization kernel operations API
 *
 * Exposes normalization kernels:
 * - RMSNorm (Root Mean Square Layer Normalization)
 * - Fused RMSNorm + residual addition
 */
#pragma once

#include <tiny_infer/kernels/rmsnorm.cuh>
#include <tiny_infer/utils/tensor.h>

namespace tiny_infer {
namespace ops {

// =============================================================================
// RMSNorm
// =============================================================================

/**
 * @brief RMS Layer Normalization
 *
 * output = input / sqrt(mean(input^2) + eps) * weight
 *
 * Supports fused residual addition for transformer blocks.
 *
 * @param inp Input tensor (will be modified in-place for prenorm)
 * @param dim Normalization dimension
 * @param stream CUDA stream
 * @param residual Optional residual to add (fused)
 * @param is_prenorm Whether this is pre-normalization (modifies residual)
 * @param affine_weight Optional learnable scale weights
 * @param eps Epsilon for numerical stability (default 1e-6)
 */
using ::rmsnorm;

}  // namespace ops
}  // namespace tiny_infer
