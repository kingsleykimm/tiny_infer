/**
 * @file api/runtime/device.h
 * @brief Device and stream management API
 *
 * Exposes CUDA device utilities:
 * - Stream pool
 * - Device properties
 * - NVTX profiling markers
 */
#pragma once

#include <tiny_infer/utils/utils.h>
#include <tiny_infer/utils/device.hpp>
#include <tiny_infer/utils/cuda_common.h>

namespace tiny_infer {
namespace runtime {

// =============================================================================
// Stream Management
// =============================================================================

/**
 * @brief Pool of CUDA streams for async operations
 *
 * Round-robin allocation of streams for parallel kernel execution.
 *
 * Methods:
 * - StreamPool(num_streams, num_devices) - Create pool
 * - fetchStream(stream_ref) -> int - Get available stream, returns index
 * - returnStream(index) - Return stream to pool
 *
 * @code
 * StreamPool streams(8, 1);  // 8 streams on device 0
 *
 * cudaStream_t s1, s2;
 * int idx1 = streams.fetchStream(s1);
 * int idx2 = streams.fetchStream(s2);
 *
 * // Launch kernels on s1, s2...
 *
 * streams.returnStream(idx1);
 * streams.returnStream(idx2);
 * @endcode
 */
using ::StreamPool;

// =============================================================================
// Profiling
// =============================================================================

/**
 * @brief NVTX range for profiling
 *
 * RAII wrapper for NVTX ranges. Automatically pops on destruction.
 *
 * @code
 * {
 *     NvtxRange range("attention_forward");
 *     // ... code to profile ...
 * }  // Range automatically ends
 *
 * // Or with layer index:
 * NvtxRange range("layer", 5);  // "layer 5"
 * @endcode
 */
using ::NvtxRange;

// =============================================================================
// Error Checking Macros
// =============================================================================

/**
 * CUDA_CHECK(call) - Check CUDA call and exit on error
 * CUBLAS_CHECK(call) - Check cuBLAS call and exit on error
 * HOST_ASSERT(cond, msg) - Assert with message
 * HOST_ERROR(msg) - Fatal error
 * HOST_WARNING(cond, msg) - Warning if condition false
 */

}  // namespace runtime
}  // namespace tiny_infer
