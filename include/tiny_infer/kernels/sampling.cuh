#pragma once

/*
Plan for sampling kernel - the different kenrels we want to write (using FlashInfer's dual pivot rejection sampling
technique)

- TopK + Top P - used for logit sampling
- Softmax (Small, for expert gating)
    - Fused with TopK? If num_experts is small enough we can keep results in shared memory and perform topk radix
select, this should be a specialized kenrel
+ dual pivot inside
        - With expert renorm topk prob true, we should probably separate these into two kernel calls, and then cudagraph
will handle it
- TopK only from logits
- Top P only from logits

- Implementing probs is not that useful for now - during generation we will have to do a softmax anyways
    - For large vocab size softmax, we should follow flash infer's routing of smaller batch size + large vocab size. use
block reduction -> grid reduction on global mem. with online softmax kernels

write dispatch functions in common


*/

#include <cub/cub.cuh>
#include <curand.h>

using namespace cub;

namespace tiny_infer {
namespace kernels {
namespace sampling_impl {

constexpr BlockScanAlgorithm SCAN_ALGO = BLOCK_SCAN_WARP_SCANS;
constexpr BlockReduceAlgorithm REDUCE_ALGO = BLOCK_REDUCE_WARP_REDUCTIONS;

__global__ void moe_top_k_kernel() {}

template <typename T, typename index_t> void moe_top_k_kernel(T *logits, int batch_size, T top_k, ) {}

}  // namespace sampling_impl
}  // namespace kernels
}  // namespace tiny_infer