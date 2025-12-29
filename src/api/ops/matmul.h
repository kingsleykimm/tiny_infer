/**
 * @file api/ops/matmul.h
 * @brief Matrix multiplication operations API
 *
 * Exposes GEMM operations for various precisions:
 * - BF16/FP16/FP32 via cuBLASLt
 * - FP8 quantized GEMM with block scaling
 * - Batched variants
 */
#pragma once

#include <tiny_infer/kernels/matmul.cuh>
#include <tiny_infer/utils/tensor.h>
#include <tiny_infer/utils/cublas_common.h>

namespace tiny_infer {
namespace ops {

// =============================================================================
// Standard GEMM (BF16/FP16/FP32)
// =============================================================================

/**
 * @brief D = alpha * A @ B + beta * C
 *
 * @param handle cuBLASLt handle
 * @param A Input matrix (M x K)
 * @param B Weight matrix (K x N) or (N x K) if transposed
 * @param C Optional residual matrix (M x N), can be nullopt
 * @param D Output matrix (M x N)
 * @param alpha Scale factor for A @ B
 * @param beta Scale factor for C
 * @param bias Optional bias vector (N,)
 * @param stream CUDA stream
 * @param rowMajorA Whether A is row-major
 * @param rowMajorB Whether B is row-major
 * @param transA Transpose A
 * @param transB Transpose B
 * @param m, n, k Matrix dimensions
 * @param batch_size_A Batch size for A (1 for non-batched)
 * @param batch_size_B Batch size for B (0 for shared weight)
 * @param workspace Workspace buffer
 * @param workspace_size Workspace size in bytes
 */
using ::matmul;

// =============================================================================
// FP8 Quantized GEMM
// =============================================================================

/**
 * @brief FP8 GEMM with block scaling: D = (A * A_scale) @ (B * B_scale)
 *
 * Uses cuBLASLt FP8 with:
 * - A_scale: VEC128 scaling (1D, per 128 elements)
 * - B_scale: BLK128x128 scaling (2D, 128x128 blocks)
 *
 * @param handle cuBLASLt handle
 * @param A FP8 input matrix
 * @param B FP8 weight matrix
 * @param A_scale Scale factors for A (FP32)
 * @param B_scale Scale factors for B (FP32)
 * @param C Optional residual (BF16)
 * @param D Output matrix (BF16)
 * @param alpha, beta Scale factors
 * @param bias Optional bias
 * @param stream CUDA stream
 * @param rowMajorA, rowMajorB Layout flags
 * @param transA, transB Transpose flags
 * @param m, n, k Dimensions
 * @param batch_size_A, batch_size_B Batch sizes
 * @param workspace, workspace_size Workspace
 */
using ::quantized_matmul;

/**
 * @brief Low-level FP8 GEMM template
 *
 * Direct access to cublaslt_lower_precision for custom configurations.
 */
using ::cublaslt_lower_precision;

// =============================================================================
// CUTLASS GEMM (for specific use cases)
// =============================================================================

/**
 * @brief Batched GEMM via CUTLASS
 *
 * Useful for cases where cuBLASLt is not optimal.
 */
using ::cutlass_matmul;

}  // namespace ops
}  // namespace tiny_infer
