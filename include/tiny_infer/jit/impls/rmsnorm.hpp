#pragma once

#include <tiny_infer/utils/format.hpp>
#include <tiny_infer/utils/device.hpp>
#include <tiny_infer/jit/runtime.hpp>
#include <tiny_infer/jit/compiler.hpp>
#include <tiny_infer/jit/utils/common.hpp>
#include <tiny_infer/jit/utils/culib.hpp>
#include <tiny_infer/utils/tensor.h>
#include <tiny_infer/utils/error.hpp>
#include <algorithm>
#include <cstddef>

// Zero-centered RMSNorm JIT runtime.
// Assumes the kernel is in a JIT-compatible file (e.g. zc_rmsnorm_kernel.cuh) that defines
// zc_rms_norm_kernel<kNumThreads, T, output_t, weight_t, VEC_SIZE, WEIGHT_VEC_SIZE, SINGLE_CTA, kHasWeight, kHasResidual, kPostnorm>.

namespace tiny_infer {
namespace jit {

class ZC_RMSNorm_Runtime : public LaunchRuntime<ZC_RMSNorm_Runtime> {
public:
    struct Args {
        void* inp;
        void* out;   // if null, in-place (use inp)
        void* residual;
        void* affines;

        size_t num_rows;
        uint32_t hidden_dim;
        uint32_t chunk_size;
        uint32_t num_ctas_per_group;
        float eps;

        // JIT compilation parameters (key for code generation)
        int vec_size;
        int weight_vec_size;
        std::string input_dtype;   // "float" or "__nv_bfloat16"
        std::string output_dtype;   // "float" or "__nv_bfloat16"
        bool has_affines;
        bool has_residual;
        bool is_postnorm;

        LaunchConfig launch_config;
    };

    static std::string generate_impl(const Args& args) {
        return fmt::format(R"(
#include <tiny_infer/kernels/zc_rmsnorm_kernel.cuh>

static void __instantiate_kernel() {{
    auto kernel_ptr = reinterpret_cast<void*>(&tiny_infer::kernels::rmsnorm_impl::zc_rms_norm_kernel<1024, {}, {}, float, {}, {}, false, {}, {}, {}>);
}}
)",
            args.input_dtype,   // T
            args.output_dtype,   // output_t (in-place same as input)
            args.vec_size,
            args.weight_vec_size,
            args.has_affines ? "true" : "false",
            args.has_residual ? "true" : "false",
            args.is_postnorm ? "true" : "false");
    }

    static void launch_impl(KernelHandle& kernel, const LaunchConfigHandle& launch_config, const Args& args) {
        void* out_ptr = args.out != nullptr ? args.out : args.inp;
        CUDA_CHECK(launch_kernel(kernel, launch_config,
            args.inp,
            out_ptr,
            args.residual,
            args.affines,
            args.num_rows,
            args.hidden_dim,
            args.chunk_size,
            args.num_ctas_per_group,
            args.eps));
    }
};

inline void zc_rmsnorm_jit(void* inp, void* out, void* residual, void* affines,
                           bool is_postnorm, bool has_affines, bool has_residual,
                           size_t num_rows, size_t hidden_dim, float eps,
                           const std::string& input_dtype, const std::string& output_dtype, cudaStream_t stream) {
    
    constexpr int kNumThreads = 1024;
    constexpr int kNumWarps = kNumThreads >> 5;

    const int vec_size = std::gcd(16 / (input_dtype == "__nv_bfloat16" ? 2 : 4), hidden_dim);
    const int weight_vec_size = std::gcd(16 / 4, hidden_dim);  // float = 4 bytes

    HOST_ASSERT(uintptr_t(inp) % (vec_size * sizeof(input_dtype)) == 0, "Input must be aligned to vec_size");
    const uint32_t fixed_smem_size = kNumWarps * sizeof(float);
    const uint32_t remaining_smem = device_prop->get_smem_size() - fixed_smem_size;
    const int type_size = (input_dtype == "__nv_bfloat16") ? 2 : 4;
    uint32_t max_chunk_elements = remaining_smem / type_size;
    max_chunk_elements = (max_chunk_elements / vec_size) * vec_size;
    const uint32_t min_chunk_size = static_cast<uint32_t>(kNumThreads * vec_size);
    max_chunk_elements = std::max(min_chunk_size, max_chunk_elements);

    uint32_t num_ctas_per_group = (hidden_dim + max_chunk_elements - 1) / max_chunk_elements;
    uint32_t num_groups = std::min(
        static_cast<uint32_t>(device_prop->get_num_sms() / num_ctas_per_group),
        static_cast<uint32_t>(num_rows));
    if (num_groups == 0) num_groups = 1;
    const uint32_t total_ctas = num_groups * num_ctas_per_group;

    uint32_t chunk_size = (hidden_dim + num_ctas_per_group - 1) / num_ctas_per_group;
    chunk_size = ((chunk_size + vec_size - 1) / vec_size) * vec_size;

    const uint32_t smem_size = fixed_smem_size + chunk_size * type_size + sizeof(float) * num_ctas_per_group;

    if (get_env<int>("JIT_DEBUG", false)) {
        printf("JIT_DEBUG: num_ctas_per_group: %d, num_groups: %d, total_ctas: %d, chunk_size: %d, smem_size: %d\n", num_ctas_per_group, num_groups, total_ctas, chunk_size, smem_size);
    }
    // Cluster handling: check if we need cluster launch
    const bool use_cluster = num_ctas_per_group > 1;
    uint32_t num_multicast = 0;
    if (use_cluster) {
        // For now, only support single cluster (as per original implementation comment)
        // The original code has HOST_ERROR but still implements cluster launch code
        // We'll enable cluster launch when num_ctas_per_group > 1
        num_multicast = num_ctas_per_group;
        
        // Note: create_launch_config will set CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED
        // when num_multicast > 1, matching the original behavior when num_ctas_per_group > max_non_portable
    }

    LaunchConfig launch_config = {
        dim3(kNumThreads, 1, 1),
        dim3(total_ctas, 1, 1),
        stream,
        static_cast<int>(smem_size),
        num_multicast
    };

    ZC_RMSNorm_Runtime::Args args;
    args.inp = inp;
    args.out = out;
    args.residual = residual;
    args.affines = affines;
    args.num_rows = num_rows;
    args.hidden_dim = static_cast<uint32_t>(hidden_dim);
    args.chunk_size = chunk_size;
    args.num_ctas_per_group = num_ctas_per_group;
    args.eps = eps;
    args.vec_size = vec_size;
    args.weight_vec_size = weight_vec_size;
    args.input_dtype = input_dtype;
    args.output_dtype = output_dtype;
    args.has_affines = has_affines;
    args.has_residual = has_residual;
    args.is_postnorm = is_postnorm;
    args.launch_config = launch_config;

    const std::string kernel_name = fmt::format("zc_rmsnorm_{}_{}_{}_{}_{}_{}_{}",
        args.vec_size, args.weight_vec_size, args.input_dtype, args.output_dtype,
        args.has_affines ? "1" : "0", args.has_residual ? "1" : "0", args.is_postnorm ? "1" : "0");
    const std::string code = LaunchRuntime<ZC_RMSNorm_Runtime>::generate(args);
    std::shared_ptr<KernelRuntime> runtime = compiler->build(kernel_name, code);
    LaunchRuntime<ZC_RMSNorm_Runtime>::launch(runtime, args);
}

}  // namespace jit
}  // namespace tiny_infer
