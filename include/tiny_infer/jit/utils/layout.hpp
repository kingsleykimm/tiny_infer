#include <tiny_infer/utils/tensor.h>
#include <tiny_infer/kernels/common/sm90_utils.cuh>
#include "../impls/sm90_layout.hpp"



// transpose any sf layouts - this was moved out of common.hpp
inline custom::Tensor transform_sf_layout_mn(custom::Tensor& sf_tensor, cudaStream_t & stream) {
    // ensure that the tensor is mn_major, if not
    if (sf_tensor.major != Major::MN) {
        custom::Tensor transposed = custom::empty_like(sf_tensor, std::nullopt, stream);
        transposed.strides[0] = 1;
        transposed.strides[1] = transposed.size(0);
        transposed.major = Major::MN;
        sm90_transpose_sf(sf_tensor, transposed, stream);
        return std::move(transposed);
    }
    else {
        return std::move(sf_tensor);
    }
}
