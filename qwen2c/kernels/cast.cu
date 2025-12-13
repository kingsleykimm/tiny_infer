#include "kernel.h"

__global__ void cast_kernel(__nv_bfloat16 *inp, float *out, int n) {

  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    out[idx] = __bfloat162float(inp[idx]);
  }
}
__global__ void cast_kernel(float *inp, __nv_bfloat16 *out, int n) {

  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    out[idx] = __float2bfloat16(inp[idx]);
  }
}

void cast(custom::Tensor &inp, custom::Tensor &out, cudaStream_t stream) {
  NvtxRange range("cast");
  if (inp.dtype == out.dtype) {
    printf("inp and out are the same dtype\n");
    out = std::move(inp);
    return;
  }
  if (inp.ndim != out.ndim) {
    throw std::runtime_error(
        "cast.cu: cast input and output must have matching dimensions");
  }
  for (int i = 0; i < inp.ndim; ++i) {
    if (inp.shape[i] != out.shape[i]) {
      throw std::runtime_error(
          "cast.cu: cast input and output must have matching sizes");
    }
  }

  int possible_grid_size = (inp.nelem() + 1024 - 1) / 1024;
  int num_sms;
  cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, inp.device);
  dim3 grid((inp.nelem() + 1024 - 1) / 1024);
  dim3 block(1024);

  if (inp.dtype == TensorDType::BF16 && out.dtype == TensorDType::FP32) {
    cast_kernel<<<grid, block, 0, stream>>>(inp.get_data<__nv_bfloat16>(),
                                            out.get_data<float>(), inp.nelem());
    CUDA_SYNC_DEBUG();
  } else if (inp.dtype == TensorDType::FP32 && out.dtype == TensorDType::BF16) {
    cast_kernel<<<grid, block, 0, stream>>>(
        inp.get_data<float>(), out.get_data<__nv_bfloat16>(), inp.nelem());
    CUDA_SYNC_DEBUG();
  } else {
    printf("inp dtype: %s, out dtype: %s\n", inp.dtype, out.dtype);
    throw std::runtime_error("cast.cu: Unsupported cast operation");
  }
  // printf("inp name: %s, out name: %s\n", inp.name.c_str(), out.name.c_str());
  CUDA_CHECK(cudaGetLastError());
}