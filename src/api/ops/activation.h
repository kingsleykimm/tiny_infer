/**
 * @file api/ops/activation.h
 * @brief Activation function operations API
 *
 * Exposes activation kernels:
 * - SwiGLU (Swish-Gated Linear Unit)
 * - Fused gate + up projection variants
 */
#pragma once

#include <tiny_infer/kernels/swiglu.cuh>
#include <tiny_infer/utils/tensor.h>

namespace tiny_infer {
namespace ops {

// =============================================================================
// SwiGLU Activation
// =============================================================================

/**
 * @brief SwiGLU: Swish-Gated Linear Unit
 *
 * output = swish(input @ gate_weight) * (input @ linear_weight)
 *
 * Where swish(x) = x * sigmoid(x)
 *
 * This is a fused implementation that computes both projections
 * and the gating in a single kernel for efficiency.
 *
 * @param input Input tensor (B, M, K)
 * @param gate_weight Gate projection weights (N, K)
 * @param linear_weight Up projection weights (N, K)
 * @param output Output tensor (B, M, N)
 * @param stream CUDA stream
 */
using ::swiglu;

}  // namespace ops
}  // namespace tiny_infer
