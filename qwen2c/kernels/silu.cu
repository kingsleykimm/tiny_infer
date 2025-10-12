#include "kernel.h"

template <typename T>
void SwiGLU(T *s, T *gate, size_t nelem, cudaStream_t stream) {
  int num_threads = 1024;

  dim3 block(num_threads);
  dim3 grid((nelem + num_threads - 1) / num_threads);
}

void SwiGLU(Tensor &s, Tensor &gate, cudaStream_t stream) {
  assert(s.dtype == gate.dtype);
  if (s.dtype == TensorDType::FP32) {
    SwiGLU(s.get_data<float>(), gate.get_data<float>(), s.nelem(), stream);
  } else if (s.dtype == TensorDType::BF16) {
    SwiGLU(s.get_data<__nv_bfloat16>(), gate.get_data<__nv_bfloat16>(),
           s.nelem(), stream);
  }
}