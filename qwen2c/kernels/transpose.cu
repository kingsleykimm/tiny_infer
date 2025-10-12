#include "kernel.h"

template <typename T>
__global__ void transpose(T *inp, int dim1, int dim2, size_t *strides,
                          size_t *shape, int ndim, int BN, int BD) {}

template <typename T>
void transpose(T *inp, int dim1, int dim2, size_t *strides, size_t *shape,
               int ndim) {}

void transpose(Tensor &inp, int dim1, int dim2) {
  size_t *strides = &(inp.strides[0]);
  size_t *shape = &(inp.shape[0]);
  if (inp.dtype == TensorDType::FP32) {
    transpose<float>(inp.get_data<float>(), dim1, dim2, strides, shape,
                     inp.ndim);
  } else if (inp.dtype == TensorDType::BF16) {
    transpose<__nv_bfloat16>(inp.get_data<__nv_bfloat16>(), dim1, dim2, strides,
                             shape, inp.ndim);
  }
}