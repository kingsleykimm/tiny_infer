/**
 * @file api/runtime/jit.h
 * @brief JIT compilation API
 *
 * Exposes JIT compilation utilities:
 * - Kernel compilation and caching
 * - Runtime kernel loading
 * - FP8 GEMM JIT kernels
 */
#pragma once

#include <tiny_infer/jit/compiler.hpp>
#include <tiny_infer/jit/runtime.hpp>
#include <tiny_infer/jit/cache.hpp>
#include <tiny_infer/jit/api.hpp>

namespace tiny_infer {
namespace runtime {
namespace jit {

// =============================================================================
// JIT Compiler
// =============================================================================

/**
 * @brief Base JIT compiler class
 *
 * Handles:
 * - Kernel signature hashing
 * - Cache directory management
 * - Build orchestration
 *
 * Methods:
 * - build(name, code) -> shared_ptr<KernelRuntime>
 */
using ::Compiler;

/**
 * @brief NVCC-based JIT compiler
 *
 * Compiles CUDA kernels at runtime using nvcc.
 * Automatically detects NVCC version and GPU architecture.
 */
using ::NVCC_Compiler;

// =============================================================================
// Kernel Runtime
// =============================================================================

/**
 * @brief Runtime kernel wrapper
 *
 * Loads compiled .cubin and provides kernel launch interface.
 *
 * @code
 * auto runtime = compiler->build("my_kernel", kernel_code);
 * runtime->launch(grid, block, shared_mem, stream, args...);
 * @endcode
 */
using ::KernelRuntime;

// =============================================================================
// JIT Cache
// =============================================================================

/**
 * @brief Global kernel cache
 *
 * Stores compiled kernels in memory to avoid recompilation.
 * Also manages disk cache in ~/.tiny_infer/cache/
 */
// jit_cache is a global singleton

// =============================================================================
// JIT FP8 GEMM
// =============================================================================

/**
 * @brief JIT-compiled FP8 GEMM
 *
 * High-performance FP8 matrix multiplication with:
 * - 1D activation scaling (VEC128)
 * - 2D weight scaling (BLK128x128)
 * - Support for grouped GEMM (MoE)
 *
 * @param act Pair of (FP8 tensor, scale tensor) for activations
 * @param weight Pair of (FP8 tensor, scale tensor) for weights
 * @param output Output tensor (BF16)
 * @param gemm_type Normal, MGroupedContiguous, or MGroupedMasked
 * @param compiled_dims Dimension string for kernel selection
 * @param grouped_layout Expert layout for grouped GEMM (nullptr for Normal)
 * @param stream1, stream2 CUDA streams
 *
 * @code
 * fp8_gemm({act, act_scale}, {weight, weight_scale}, output,
 *          GemmType::Normal, "128x256x64", nullptr, s1, s2);
 * @endcode
 */
using ::fp8_gemm;

}  // namespace jit
}  // namespace runtime
}  // namespace tiny_infer
