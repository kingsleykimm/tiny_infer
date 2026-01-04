#include <tiny_infer/utils/tensor.h>
#include <tiny_infer/kernels/common/sm90_utils.cuh>
#include "../impls/sm90_layout.hpp"



// transpose any sf layouts - this was moved out of common.hpp
inline custom::Tensor transform_sf_layout(custom::Tensor& sf_tensor, cudaStream_t & stream) {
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

// preparing chunk indices for cu_seqlens

inline std::vector<int> prepare_chunk_indices(
    std::vector<int> cu_seqlens,
    int chunk_size = 64
) {
    // find diffs first
    std::vector<int> chunks(cu_seqlens.size() - 1);
    for (int i = 1; i < cu_seqlens.size(); i++) {
        int length = cu_seqlens[i] - cu_seqlens[i-1];
        chunks[i] = ti_ceil_div(length, chunk_size);
    }
    std::vector<int> chunk_indices;

    for (int i = 0; i < chunks.size(); i++) {
        int num_chunks = chunks[i];
        for (int j = 0; j < num_chunks; j++) {
            chunk_indices.push_back(i); // batch_index
            chunk_indices.push_back(j); // chunk_index
        }
    }
    return chunk_indices;
}