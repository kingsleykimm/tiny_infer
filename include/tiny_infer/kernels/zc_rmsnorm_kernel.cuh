// JIT-includable wrapper for the zero-centered RMSNorm kernel.
// Include this from JIT-generated code to instantiate zc_rms_norm_kernel.
// You can replace this with a JIT-only kernel file that includes only
// common.hpp (no cuda_runtime/device_prop) for NVRTC.
#pragma once

#include "common/common.hpp"
#include "common/sm90_utils.cuh"
namespace tiny_infer {

namespace kernels {

namespace rmsnorm_impl {

// zero-centered rmsnorm
template <uint32_t kNumThreads, typename T, typename output_t, typename weight_t, uint32_t VEC_SIZE,
          uint32_t WEIGHT_VEC_SIZE, bool SINGLE_CTA, bool kPostnorm, bool kHasResidual, bool kHasWeight>
__global__ void __launch_bounds__(kNumThreads, 1)
    zc_rms_norm_kernel(T *inp, output_t *out, T *residual, weight_t *weight, size_t num_rows, uint32_t hidden_dim,
                       uint32_t chunk_size, uint32_t ctas_in_group, float eps) {

  constexpr uint32_t kNumWarps = kNumThreads >> 5u;
  const uint32_t tx = threadIdx.x;
  int lane_id = threadIdx.x & 0x1f;
  int warp_id = threadIdx.x >> 5;

  // can we persist an entire row in shared memory? we should be able to
  // TODO: this is wrong
  using vec_load = VEC_LOAD<sizeof(T) * 8 * VEC_SIZE, T>;
  using vec_t = typename vec_load::ptr_type;

  using weight_load = VEC_LOAD<sizeof(weight_t) * 8 * WEIGHT_VEC_SIZE, weight_t>;
  using weight_vec_t = typename weight_load::ptr_type;

  using output_vec_load = VEC_LOAD<sizeof(output_t) * 8 * VEC_SIZE, output_t>;
  using output_vec_t = typename output_vec_load::ptr_type;

  const uint32_t global_cta_id = blockIdx.x;
  const uint32_t group_id = global_cta_id / ctas_in_group;
  const uint32_t cta_in_group = global_cta_id % ctas_in_group;
  const uint32_t num_groups =
      gridDim.x / ctas_in_group; // make sure gridDim.x is set up to be divisble by ctas_in_group

  // fixed smem size : chunk_size * sizeof(T) + kNumWarps * sizeof(float) * sizeof(float)
  // for cluster reduction we need to add the size of the cluster
  extern __shared__ uint8_t sMem[];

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
      T residual_vals[VEC_SIZE] = {0};
      VEC_LOAD_CVT<vec_t, T>::convert(load, &vals[0]);
      if constexpr (kHasResidual && !kPostnorm) { // for prenorm, we add the residual in, then norm
        auto residual_load = ld_global_uint_dispatch(reinterpret_cast<vec_t *>(&residual[cta_start + i]));
        VEC_LOAD_CVT<vec_t, T>::convert(residual_load, &residual_vals[0]);
      }
#pragma unroll
      for (int j = 0; j < VEC_SIZE; j++) {
        T base_val = (vals[j] + residual_vals[j]);
        smem_vals[i + j] = base_val;
        square_sum += to_float(base_val) * to_float(base_val);
      }
    }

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
      /*
      different paths:
      if (prenorm + residual) or (no residual) , then we just multiply the denominator and any optional weight
      if (no prenorm + residual), then we need to vec load in the residual and add it, and multiply any optional
      weight if no weight, then we don't need to vec load any weight

      affine multiplication as well
      */
      weight_t weight_vals[WEIGHT_VEC_SIZE] = {1};
      T residual_vals[VEC_SIZE] = {0};
      if constexpr (kHasWeight) {
        auto weight_load = ld_global_uint_dispatch(reinterpret_cast<weight_vec_t *>(&weight[cta_start + i]));
        VEC_LOAD_CVT<weight_vec_t, weight_t>::convert(weight_load, &weight_vals[0]);
      }
      if constexpr (kHasResidual && kPostnorm) {
        auto residual_load = ld_global_uint_dispatch(reinterpret_cast<vec_t *>(&residual[cta_start + i]));
        VEC_LOAD_CVT<vec_t, T>::convert(residual_load, &residual_vals[0]);
      }
#pragma unroll
      for (int j = 0; j < VEC_SIZE; j++) {
        float denom = rsqrtf(square_sum / hidden_dim + eps);
        vals[j] = from_float<output_t>(to_float<T>(smem_vals[i + j]) * denom * to_float<weight_t>(weight_vals[j])) +
                  residual_vals[j];
      }
      // convert to uint4
      output_vec_t *out_ptr = reinterpret_cast<output_vec_t *>(&out[cta_start + i]);

      output_vec_t output_vec_load[sizeof(output_vec_t) / sizeof(output_t)];
      VEC_LOAD_CVT<output_t, output_vec_t>::convert(&vals[0], &output_vec_load[0]);
      st_global_uint_dispatch(output_vec_load[0], out_ptr);
    }
  }
}
} // namespace rmsnorm_impl
} // namespace kernels

} // namespace tiny_infer