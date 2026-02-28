#include <tiny_infer/model/layers/rmsnorm.h>
#include <tiny_infer/kernels_api.h>
#include <cuda_runtime_api.h>

// always returns in FP32
at::Tensor RMSNorm::forward(at::Tensor & input, std::optional<at::Tensor>& residual, bool is_prenorm, int dim, float eps, cudaStream_t stream) {
    assert (input.dim() == 3);
    std::optional<at::Tensor> affines = custom::shallow_copy(this->weight.storage);
    // residual should always be casted to FP32 as well
    // if (residual.has_value()) {
    //     if (residual->dtype != c10::ScalarType::Float) {
    //     at::Tensor residual_casted = custom::empty_like(residual.value(), c10::ScalarType::Float);
    //     tiny_infer::kernels::cast(residual.value(), residual_casted, stream);
    //     residual = std::make_optional(std::move(residual_casted));
    //     }
    // }
    // pass in a deepcopy to RMSNorm because we almost always use a residual as well, and we mutate in-place so we want to make a deepcopy
    // printf("rms norm eps %f\n", eps);
    std::optional<at::Tensor> out = std::nullopt;
    tiny_infer::kernels::zc_rmsnorm(input, out, dim, stream, residual, affines, is_prenorm, eps);
    // CUDA_CHECK(cudaDeviceSynchronize());
    // if (!casted_input.is_finite()) {
    //     printf("casted input is not finite\n");
    // }

    // casted_input.name = this->name + "_rmsnorm_output";
    // note here - what if we make RMSNorm always return a fp32 tensor and then handle casting separately? could work
    return std::move(input);
}
