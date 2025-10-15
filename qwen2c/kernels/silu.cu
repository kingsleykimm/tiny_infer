#include "../utils/utils.h"
#include "kernel.h"
#include <cuda_runtime.h>
inline __device__ float sigmoid(float val) {
  return (1 / (1 + expf(-1 * val)));
}

template <typename T>
__global__ void swiglu(T *s, T *gate, T *output, size_t nelem,
                       bool grid_stride) {
  using compute_T = compute_t_t<T>;
  int i = threadIdx.x + blockDim.x * blockIdx.x;

  if (grid_stride) {
    for (int thread = i; thread < nelem; thread += gridDim.x * blockDim.x) {
      compute_T siluVal = to_compute<T>(gate[thread]);
      compute_T val = to_compute<T>(s[thread]);
      output[thread] = from_compute<T>(siluVal * sigmoid(siluVal) * val);
    }
  } else {
    compute_T siluVal = to_compute<T>(gate[i]);
    compute_T val = to_compute<T>(s[i]);
    output[i] = from_compute<T>(siluVal * sigmoid(siluVal) * val);
  }
}

template <typename T>
void SwiGLU(T *s, T *gate, T *output, size_t nelem, cudaStream_t stream) {
  int num_threads = 1024;

  dim3 block(num_threads);
  int numTB = (nelem + num_threads - 1) / num_threads;
  bool grid_stride = false;
  if (numTB >
      deviceProp.maxBlocksPerMultiProcessor * deviceProp.multiProcessorCount) {
    grid_stride = true;
  }
  dim3 grid(numTB);

  swiglu<<<grid, block>>>(s, gate, output, nelem, grid_stride);
}

void SwiGLU(Tensor &s, Tensor &gate, Tensor &output, cudaStream_t stream) {
  assert(s.dtype == gate.dtype);
  if (s.dtype == TensorDType::FP32) {
    SwiGLU(s.get_data<float>(), gate.get_data<float>(),
           output.get_data<float>(), s.nelem(), stream);
  } else if (s.dtype == TensorDType::BF16) {
    SwiGLU(s.get_data<__nv_bfloat16>(), gate.get_data<__nv_bfloat16>(),
           output.get_data<__nv_bfloat16>(), s.nelem(), stream);
  }
}