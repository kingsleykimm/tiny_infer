#ifndef QWEN2C_CUDA_COMMON_H
#define QWEN2C_CUDA_COMMON_H

#include <stdio.h>
#include <cstdlib>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
// __half # 16 bit float
// __half2 vectorized 2x float
#include <cuda_bf16.h>
// __nv_bfloat16 
// __nv_bfloat162 2x vectorized load
#include <cuda_fp8.h>
// __nv_fp8_e4m3 - 4 exp, 3 mantissa bits
// __nv_fp8_e5m2 - 5 exp, 2 mantissa bits


extern cudaDeviceProp deviceProp;

#define WARPSIZE 32

// reference: llm.c cuda_common.h line 52

inline void CUDA_CHECK_(cudaError_t error, const char * file, int line) {
    if (error != cudaSuccess) {
        printf("CUDA ERROR at file %s:%d \n%s\n", file, line, cudaGetErrorString(error));
        exit(EXIT_FAILURE);
    }
};

#define CUDA_CHECK(err) CUDA_CHECK_(err, __FILE__, __LINE__);

#endif  // QWEN2C_CUDA_COMMON_H
