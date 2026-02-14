#include <tiny_infer/utils/tensor.h>
#include <tiny_infer/kernels/common/sm90_utils.cuh>
#include "../impls/sm90_layout.hpp"



// transpose any sf layouts - this was moved out of common.hpp
inline custom::Tensor transform_sf_layout_mn(custom::Tensor& sf_tensor, cudaStream_t & stream) {
    // ensure that the tensor is mn_major, if not
    if (sf_tensor.major != Major::MN) {
        sf_tensor.ndim == 2 ? custom::unsqueeze(sf_tensor, 0) : void();
        size_t num_groups = sf_tensor.size(0);
        size_t mn = sf_tensor.size(1);
        size_t k = sf_tensor.size(2);
        size_t tma_aligned_mn = ti_align(mn, 16 / sizeof(float));

        custom::Tensor transposed = custom::empty({num_groups, tma_aligned_mn, k}, sf_tensor.dtype, sf_tensor.device, stream);
        // currently strides are in row-major, so we just transpose the two last ones
        transposed.strides[1] = 1;
        transposed.strides[2] = tma_aligned_mn;
        transposed.major = Major::MN;
        sm90_transpose_sf(sf_tensor, transposed, stream);
        return std::move(transposed);
    }
    else {
        return std::move(sf_tensor);
    }
}
