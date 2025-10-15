#ifndef QWEN2C_FFN_CUH
#define QWEN2C_FFN_CUH
#include "cutlass/gemm/device/gemm_batched.h"
#ifdef USE_CUTLASS
#include "../utils/cutlass_common.h"
#include <cuda_runtime.h>
#include <cutlass/gemm/threadblock/default_mma.h>

/*
SwiGLU implementation using CutLASS

We want to follow the CutLASS example 45 on implementing a dual gemm - one that
performs the up_proj weight, and the other performs the gate_proj weight. Once
both are computed, we want to use a SiLU epligoue on the gating output and then
perform a linear combination
*/

template <typename input_t, typename accum_t, typename output_t>
cudaError_t swiglu_mlp(input_t *A, input_t *B, output_t *C, int lda, int ldb,
                       int ldc, output_t alpha, output_t beta, int m, int n,
                       int k, int batch_size, long int batch_strided_A,
                       long int batch_strided_B, long int batch_strided_C) {}
#endif
#endif // QWEN2C_FFN_CUH
