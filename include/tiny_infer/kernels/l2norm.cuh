#pragma once

#include <tiny_infer/utils/dtype.h>
#include <tiny_infer/utils/error.hpp>
#include <tiny_infer/utils/tensor.h>
#include <tiny_infer/utils/utils.h>

#include "common/common.hpp"
#include "tiny_infer/kernels/common/launch_utils.cuh"
#include "tiny_infer/utils/device.hpp"
#include <algorithm>
#include <cstddef>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cute/arch/copy_sm90_desc.hpp>
#include <cute/container/array_aligned.hpp>
#include <cute/layout.hpp>
#include <cutlass/arch/barrier.h>

namespace tiny_infer {
namespace kernels {
namespace l2norm_impl {

// l2 norm kernel
template <uint32_t kNumThreads, typename T, typename output_t, uint32_t VEC_SIZE, bool SINGLE_CTA>
__global__ void __launch_bounds__(kNumThreads, 1)
    l2_norm_kernel(T *inp, output_t *outputs, size_t num_rows, uint32_t hidden_dim, uint32_t chunk_size,
                   uint32_t ctas_in_group, float eps) {

  constexpr static uint32_t kNumWarps = kNumThreads >> 5;
  const uint32_t tx = threadIdx.x;
  int lane_id = threadIdx.x & 0x1f;
  int warp_id = threadIdx.x >> 5;

  // can we persist an entire row in shared memory? we should be able to
  using vec_load = VEC_LOAD<sizeof(T) * 8, T>;
  using vec_t = typename vec_load::ptr_type;

  const uint32_t global_cta_id = blockIdx.x;
  const uint32_t group_id = global_cta_id / ctas_in_group;
  const uint32_t cta_in_group = global_cta_id % ctas_in_group;
  const uint32_t num_groups =
      gridDim.x / ctas_in_group; // make sure gridDim.x is set up to be divisble by ctas_in_group

  extern __shared__ uint8_t sMem[];

  // fixed smem size = sizeof(float) * kNumWarps
  // additional smem size = chunk_size * sizeof(T) + sizeof(float) + CLUSTER_SIZE
  T *smem_vals = reinterpret_cast<T *>(sMem);

  float *warp_sums = reinterpret_cast<float *>(smem_vals + chunk_size); // size (kNumWarps)

  float *global_sum = warp_sums + kNumWarps;

  const uint32_t num_iters = ti_ceil_div(num_rows, num_groups);
  for (uint32_t iter = 0; iter < num_iters; iter++) {
    const uint32_t cur_row = iter * num_groups + group_id;
    if (cur_row >= num_rows)
      break;

    const uint32_t cta_start = cta_in_group * chunk_size;
    const uint32_t cta_end = min(cta_start + chunk_size, hidden_dim);

    float square_sum = 0;
#pragma unroll 2
    for (int i = tx * VEC_SIZE; i < chunk_size; i += kNumThreads * VEC_SIZE) {
      auto load = ld_global_uint_dispatch(reinterpret_cast<vec_t *>(&inp[cta_start + i]));
      T vals[VEC_SIZE];
      VEC_LOAD_CVT<vec_t, T>::convert(load, &vals[0]);
#pragma unroll
      for (int j = 0; j < VEC_SIZE; j++) {
        smem_vals[i + j] = vals[j];
        square_sum += to_float(vals[j]) * to_float(vals[j]);
      }
    }
    __syncthreads();

    // warp local -> block local
    for (int offset = 1; offset < 32; offset <<= 1) {
      square_sum += __shfl_xor_sync(uint32_t(-1), square_sum, offset);
    }

    if (lane_id == 0) {
      warp_sums[warp_id] = square_sum;
    }
    __syncthreads();

    if (warp_id == 0) {
      float per_warp_val = (lane_id < kNumWarps) ? warp_sums[lane_id] : 0;
      for (int offset = 1; offset < 32; offset <<= 1) {
        per_warp_val += __shfl_xor_sync(uint32_t(-1), per_warp_val, offset);
      }

      if (lane_id == 0) {
        global_sum[0] = per_warp_val;
      }
    }

    // if cluster here, we need to coordinate across clusters to sum
    __syncthreads();

    if constexpr (!SINGLE_CTA) {
    }

    square_sum = global_sum[0];

#pragma unroll 2
    for (int i = tx * VEC_SIZE; i < chunk_size; i += kNumThreads * VEC_SIZE) {
      output_t vals[VEC_SIZE];
#pragma unroll
      for (int j = 0; j < VEC_SIZE; j++) {
        vals[j] = from_float<output_t>(to_float<T>(smem_vals[i + j]) / (square_sum + eps));
      }
      // convert to uint4
      vec_t *out_ptr = reinterpret_cast<vec_t *>(&outputs[cta_start + i]);
      vec_t vec_load[sizeof(vec_t) / sizeof(output_t)];
      VEC_LOAD_CVT<output_t, vec_t>::convert(&vals[0], &vec_load[0]);
      st_global_uint_dispatch(vec_load[0], out_ptr);
    }
  }
}

// we only assume dim = -1 normalization for now, will implement higher dim norm kernels later
// we don't need to create a jit version of the L2 Norm because the dispatch is not as layered and only instiantes 10
// different kernel implementations
template <typename input_t, typename output_t>
inline void last_dim_l2_norm(input_t *inputs, output_t *outputs, size_t num_rows, size_t hidden_dim,
                             cudaStream_t stream = nullptr, float eps = 1e-6) {
  NvtxRange range("last_dim_l2_norm");
  constexpr int kNumThreads = 1024;
  constexpr int kNumWarps = kNumThreads >> 5;
  const int vec_size = std::gcd(16 / sizeof(input_t), hidden_dim);
  dim3 dimBlock(kNumThreads);

  // just set it to the maximum cluster size possible, this usually doesn't matter too much, but it's better to pad to
  // maximum
  const uint32_t fixed_smem_size = kNumWarps * sizeof(float) + sizeof(float) * device_prop->get_max_clusters().second;
  const uint32_t remaining_smem = device_prop->get_smem_size() - fixed_smem_size;
  uint32_t max_chunk_elements = remaining_smem / sizeof(input_t);
  max_chunk_elements = (max_chunk_elements / vec_size) * vec_size;
  const uint32_t min_chunk_size = kNumThreads * vec_size;
  max_chunk_elements = std::max(min_chunk_size, max_chunk_elements);

  uint32_t num_ctas_per_group = ti_ceil_div(hidden_dim, max_chunk_elements);
  uint32_t num_groups =
      std::min(static_cast<uint32_t>(device_prop->get_num_sms() / num_ctas_per_group), static_cast<uint32_t>(num_rows));
  if (num_groups == 0)
    num_groups = 1;
  const uint32_t total_ctas = num_groups * num_ctas_per_group;

  uint32_t chunk_size = ti_ceil_div(hidden_dim, num_ctas_per_group);
  chunk_size = ti_align(chunk_size, vec_size);

  dim3 dimGrid(total_ctas);

  const bool use_cluster = num_ctas_per_group > 1;
  const uint32_t smem_size = fixed_smem_size + chunk_size * sizeof(input_t) +
                             sizeof(float) * (num_ctas_per_group - device_prop->get_max_clusters().second);

  void *args[] = {
      &inputs, outputs == nullptr ? &inputs : &outputs, &num_rows, &hidden_dim, &chunk_size, &num_ctas_per_group, &eps};

  if (outputs == nullptr) {
    if (num_ctas_per_group > 1) {
      LAUNCH_VEC_SIZE(vec_size, VEC_SIZE, {
        auto input_overwrite_kernel = l2_norm_kernel<kNumThreads, input_t, input_t, VEC_SIZE, false>;
        if (num_ctas_per_group > device_prop->get_max_clusters().first) {
          CUDA_CHECK(cudaFuncSetAttribute(input_overwrite_kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
        }
        CUDA_CHECK(
            cudaFuncSetAttribute(input_overwrite_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));
        cudaLaunchAttribute launch_attr[1];
        launch_attr[0].id = cudaLaunchAttributeClusterDimension;
        launch_attr[0].val.clusterDim.x = num_ctas_per_group;
        launch_attr[0].val.clusterDim.y = 1;
        launch_attr[0].val.clusterDim.z = 1;
        cudaLaunchConfig_st config{};
        config.gridDim = dimGrid;
        config.blockDim = dimBlock;
        CUDA_CHECK(cudaLaunchKernelEx(&config, input_overwrite_kernel, inputs, inputs, num_rows, hidden_dim, chunk_size,
                                      num_ctas_per_group, eps));
      });
    } else {
      LAUNCH_VEC_SIZE(vec_size, VEC_SIZE, {
        auto input_overwrite_kernel = l2_norm_kernel<kNumThreads, input_t, input_t, VEC_SIZE, false>;
        CUDA_CHECK(
            cudaFuncSetAttribute(input_overwrite_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));
        CUDA_CHECK(cudaLaunchKernel(input_overwrite_kernel, dimGrid, dimBlock, args, smem_size, stream));
      });
    }
  } else {
    if (num_ctas_per_group > 1) {
      LAUNCH_VEC_SIZE(vec_size, VEC_SIZE, {
        auto output_overwrite_kernel = l2_norm_kernel<kNumThreads, input_t, output_t, VEC_SIZE, true>;
        if (num_ctas_per_group > device_prop->get_max_clusters().first) {
          CUDA_CHECK(cudaFuncSetAttribute(output_overwrite_kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
        }
        CUDA_CHECK(
            cudaFuncSetAttribute(output_overwrite_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));
        cudaLaunchAttribute launch_attr[1];
        launch_attr[0].id = cudaLaunchAttributeClusterDimension;
        launch_attr[0].val.clusterDim.x = num_ctas_per_group;
        launch_attr[0].val.clusterDim.y = 1;
        launch_attr[0].val.clusterDim.z = 1;
        cudaLaunchConfig_st config{};
        config.gridDim = dimGrid;
        config.blockDim = dimBlock;
        CUDA_CHECK(cudaLaunchKernelEx(&config, output_overwrite_kernel, inputs, outputs, num_rows, hidden_dim,
                                      chunk_size, num_ctas_per_group, eps));
      });
    } else {
      LAUNCH_VEC_SIZE(vec_size, VEC_SIZE, {
        auto output_overwrite_kernel = l2_norm_kernel<kNumThreads, input_t, output_t, VEC_SIZE, true>;
        CUDA_CHECK(
            cudaFuncSetAttribute(output_overwrite_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));
        CUDA_CHECK(cudaLaunchKernel(output_overwrite_kernel, dimGrid, dimBlock, args, smem_size, stream));
      });
    }
  }
  CUDA_SYNC_DEBUG();
}

} // namespace l2norm_impl
} // namespace kernels
} // namespace tiny_infer