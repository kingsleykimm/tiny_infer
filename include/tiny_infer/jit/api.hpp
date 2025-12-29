#include "../jit/impls/sm90_fp8_gemm_1d2d.hpp"
#include <tiny_infer/utils/tensor.h>
#include "utils/layout.hpp"

// API functions to access underlying jit kernels. 


// There is no batched FP8 gemm, i.e act.ndim < 3, since we are grouping tokens together for MoE,
// for non-MOE, batch dimensions can be absorbed into the M dimension anyways

// activation is expected to come already concatenated, need to write a kernel for that
void fp8_gemm(std::pair<custom::Tensor&, custom::Tensor&> act,
            std::pair<custom::Tensor&, custom::Tensor&> weight, 
            custom::Tensor& output,
            GemmType gemm_type,
            const std::string& compiled_dims, 
            int * grouped_layout,
            cudaStream_t& stream1, cudaStream_t & stream2) {

        HOST_ASSERT(act.first.ndim < 3, "A tensor for FP8 GEMM must have less than three dims");

        custom::Tensor sfa_mn_major = transform_sf_layout(act.second, stream1);
        // weight is persistent
        weight.second = transform_sf_layout(weight.second, stream2);
        
        if (gemm_type == GemmType::Normal) {
            sm90_fp8_gemm_1d2d(act.first, weight.first, 
                sfa_mn_major, weight.second, output, 
                gemm_type, compiled_dims, stream1);
        }

        else if (gemm_type == GemmType::MGroupedContiguous) {
            HOST_ASSERT(grouped_layout != nullptr, "");
            sm90_fp8_grouped_gemm_1d2d_contiguous(act.first, weight.first, 
                sfa_mn_major, weight.second, output, 
                gemm_type, compiled_dims, grouped_layout, stream1);
        }
        
        else if (gemm_type == GemmType::MGroupedMasked) {
            HOST_ASSERT(grouped_layout != nullptr, "");
            sm90_fp8_grouped_gemm_1d2d_masked(act.first, weight.first, 
                sfa_mn_major, weight.second, output, 
                gemm_type, compiled_dims, grouped_layout, stream1);
        }
}