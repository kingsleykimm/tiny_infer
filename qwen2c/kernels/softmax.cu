#include <cuda_runtime.h>

__global__ void naive_softmax(float *A) {
  int i = blockDim.x * blockIdx.x + threadIdx.x;
  // we could use privatization here to sum, but that doesn't make too much
  // difference
}

// 2D Softmax