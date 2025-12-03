#include "../qwen2c/utils/cuda_common.h"
#include <boost/array.hpp>
#include <cuda_runtime.h>
#include <cuda_runtime_api.h>
#include <random>

#define MAX_K 32
inline __device__ uint32_t float_radix_key(float x) {
  // from GPT - this sets up a one to one mapping between uint32_t and float
  // that we map to in order to carry out a radix select / sort
  if (__isnan(x)) {
    return 0;
  }
  uint32_t as_uint = __float_as_uint(x);

  // to preserve order, if the sign bit is on, we invert all bits, else invert
  // sign bit when positive number
  uint32_t mask = (0x80000000 & as_uint) ? 0xffffffff : 0x80000000;
  return as_uint ^ mask;
}

inline __device__ float reverse_radix_key(uint32_t x) {
  // so if the number was negative, then its sign bit is 0, and we need to flip
  // all bits again if the number was positive, it's sign bit is 1, and we just
  // need to flip its sign bit

  uint32_t mask = (0x80000000 & x) ? 0x80000000 : 0xffffffff;
  uint32_t reversed = x ^ mask;
  float result = __uint_as_float(reversed);
  if (__isnan(result)) {
    return INFINITY;
  }
  return result;
}

__device__ uint32_t swap(uint32_t x, int mask, int dir) {
  // get correspondin element to x in butterfly diagram
  uint32_t y = __shfl_xor_sync(0xffffffff, x, mask);
  // return smaller or larger value based on direction of swap
  return (x < y) == dir ? y : x;
}

template <typename T>
inline __device__ T *register_smem_pointer(char *sMem, size_t nelem,
                                           size_t &offset) {
  T *new_pointer = reinterpret_cast<T *>(sMem + offset);
  offset += nelem * sizeof(T);
  return new_pointer;
}

__global__ void radix_select_kernel(float *input, float *output, int C,
                                    int top_k) {
  if (threadIdx.x == 0) {
    printf("Starting kernel");
  }
  int tid = threadIdx.x + blockIdx.x * blockDim.x;
  int inWarpIdx = threadIdx.x % 32;
  int warpIdx = threadIdx.x / 32;
  extern __shared__ char sharedMemory[];
  size_t offset = 0;
  uint32_t *radix_vals =
      register_smem_pointer<uint32_t>(sharedMemory, blockDim.x * top_k, offset);
  int *counts = register_smem_pointer<int>(sharedMemory, 16, offset);

  float vals[MAX_K];
  float inds[MAX_K];
#pragma unroll
  for (int r_ind = 0; r_ind < top_k; r_ind++) {
    vals[r_ind] = -INFINITY;
    inds[r_ind] = -1;
  }
  tid = threadIdx.x;
  while (tid < C) {
    float v = input[tid];
    int min_pos = 0;
    float min_val = vals[min_pos];
#pragma unroll
    for (int k = 0; k < top_k; k++) {
      if (vals[k] < min_val) {
        min_val = vals[k];
        min_pos = k;
      }
    }
    if (v > min_val) {
      vals[min_pos] = v;
    }
    tid += blockDim.x;
  }
  int casted_keys[MAX_K];
#pragma unroll
  for (int k = 0; k < top_k; k++) {
    casted_keys[k] = float_radix_key(vals[k]);
  }
  int smem_offset = threadIdx.x * top_k;
#pragma unroll
  for (int k = 0; k < top_k; k++) {
    radix_vals[smem_offset + k] = UINT32_MAX - casted_keys[k];
  }

  // radix select
  constexpr int R = 4;
  constexpr int iters = 32 / R;
  int cur_arr_size = blockDim.x * top_k; // starting array size, will decrease
  int *radix_state = register_smem_pointer<int>(sharedMemory, 3, offset);
  int cur_k = top_k;
#pragma unroll
  for (int iter = 0; iter < iters && cur_arr_size > 0; iter++) {
    // each thread placed in top_k elements into the shared memory arr, so
    // we're going to first get the values
    if (cur_arr_size < 32) {
      if (warpIdx == 0) {
        uint32_t x =
            inWarpIdx < cur_arr_size ? radix_vals[inWarpIdx] : UINT32_MAX;
        // odd-even merge sort
        for (int i = 0; (1 << i) <= warpSize; i++) {
          for (int j = 0; j <= i; j++) {
            int mask = 1 << (i - j);
            int dir;
            if (1 << i == warpSize) {
              dir = (inWarpIdx >> (i - j)) & 1;
            } else {
              dir = (inWarpIdx >> (i + 1)) & 1 ^ (inWarpIdx >> (i - j)) & 1;
            }
            x = swap(x, mask, dir);
          }
        }
        if (inWarpIdx == cur_k - 1) {
          uint32_t kth_int = UINT32_MAX - x;
          output[0] = reverse_radix_key(kth_int);
        }
        cur_arr_size = 0;
      }
    } else {
      if (threadIdx.x < 16) {
        counts[threadIdx.x] = 0;
      }
      __syncthreads();
      int shift = 32 - R * (iter + 1);
      uint32_t mask = ((1u << R) - 1) << shift;
      for (int idx = threadIdx.x; idx < cur_arr_size; idx += blockDim.x) {
        uint32_t key = (radix_vals[idx] & mask) >> shift;
        atomicAdd(&counts[key], 1);
      }
      __syncthreads();
      // now we need to find the current counts
      // sum is radix_state[0], bucket is radix_state[1]
      if (threadIdx.x == 0) {
        radix_state[0] = 0;
        radix_state[1] = -1;
        for (int count = 0; count < 16; count++) {
          radix_state[0] += counts[count];
          if (radix_state[0] >= cur_k) {
            radix_state[1] = count;
            radix_state[0] -= counts[count]; // we need this later
            break;
          }
        }
        radix_state[2] = 0;
        // then collect all the values inside this bucket
      }
      __syncthreads();
      for (int idx = threadIdx.x; idx < cur_arr_size; idx += blockDim.x) {
        uint32_t radix_val = radix_vals[idx];
        uint32_t key = (radix_val & mask) >> (shift);
        if (key == radix_state[1]) {
          // feed into new arr
          int new_arr_idx = atomicAdd(&radix_state[2], 1);
          radix_vals[new_arr_idx] = radix_val;
        }
      }

      cur_arr_size = counts[radix_state[1]];
      cur_k -= radix_state[0];
    }
    __syncthreads();
  }
}

void test_radix_select() {

  int array_len = 151136;
  float *input = new float[array_len];
  // Boost doesn't have direct helpers for random array initialization
  // Use standard C++ random number generation instead
  std::random_device rd;
  std::mt19937 gen(rd());
  std::uniform_real_distribution<float> dis(-100.0f, 100.0f);

#pragma unroll
  for (int i = 0; i < array_len; i++) {
    input[i] = dis(gen);
  }

  float *input_d = nullptr;
  CUDA_CHECK(cudaMalloc(&input_d, array_len * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(input_d, input, array_len * sizeof(float),
                        cudaMemcpyHostToDevice));
  float *output_d = nullptr;
  CUDA_CHECK(cudaMalloc(&output_d, sizeof(float)));
  CUDA_CHECK(cudaMemset(output_d, 0, sizeof(float)));
  int top_k = 20;
  dim3 block(1024);
  dim3 grid(1);
  size_t smemSize =
      sizeof(uint32_t) * block.x * top_k + sizeof(int) * 16 + sizeof(int) * 3;
  CUDA_CHECK(cudaFuncSetAttribute(radix_select_kernel,
                                  cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  smemSize));
  radix_select_kernel<<<grid, block, smemSize>>>(input_d, output_d, array_len,
                                                 top_k);
  CUDA_CHECK(cudaPeekAtLastError());
  CUDA_CHECK(cudaDeviceSynchronize());

  float output;
  CUDA_CHECK(
      cudaMemcpy(&output, output_d, sizeof(float), cudaMemcpyDeviceToHost));

  std::sort(input, input + array_len, std::greater<float>());
  printf("Ground truth: %f", input[19]);
  printf("Cuda result : %f", output);
  CUDA_CHECK(cudaFree(input_d));
  CUDA_CHECK(cudaFree(output_d));
}

int main() {
  test_radix_select();
  return 0;
}
