#ifndef QWEN2C_KERNELS_KERNEL_H
#define QWEN2C_KERNELS_KERNEL_H
#include <optional>
#include "../utils/cublas_common.h"
#include "../utils/tensor.h"
#include "../utils/utils.h"
#define WARPSIZE 32

void matmul(cublasLtHandle_t handle, const float *A, const float *B,
            const float *C, float *D, void *alpha, void *beta, float *bias,
            cudaStream_t stream, bool transA, bool transB, int m, int n, int k,
            int batch_size, std::byte *workspace, size_t workspace_size);

void matmul(cublasLtHandle_t handle, const int32_t *A, const int32_t *B,
            const int32_t *C, int32_t *D, void *alpha, void *beta,
            int32_t *bias, cudaStream_t stream, bool transA, bool transB, int m,
            int n, int k, int batch_size, std::byte *workspace,
            size_t workspace_size);

void matmul(cublasLtHandle_t handle, const __nv_bfloat16 *A,
            const __nv_bfloat16 *B, const __nv_bfloat16 *C, __nv_bfloat16 *D,
            void *alpha, void *beta, __nv_bfloat16 *bias, cudaStream_t stream,
            bool transA, bool transB, int m, int n, int k, int batch_size,
            std::byte *workspace, size_t workspace_size);

void matmul(cublasLtHandle_t handle, Tensor &A, Tensor &B, std::optional<Tensor> &C, Tensor &D,
    void *alpha, void *beta, void *bias, cudaStream_t stream,
    bool transA, bool transB, int m, int n, int k, int batch_size,
    std::byte *workspace, size_t workspace_size);

void softmax(Tensor& inp, int dim, cudaStream_t stream);

void RMSNorm(Tensor &inp, int dim, cudaStream_t stream, std::optional<Tensor>& affines);

void attention(Tensor &Q, Tensor &K, Tensor &V, Tensor &O, Tensor &lse,
    std::string type, cudaStream_t stream, bool use_wmma);

void RoPE(Tensor &A, float rope_theta, cudaStream_t stream);

void SwiGLU(Tensor &s, Tensor &gate, Tensor &output, cudaStream_t stream);
void permute(Tensor &inp, Tensor &out, int dim1, int dim2,
    cudaStream_t stream);
#endif  // QWEN2C_KERNELS_KERNEL_H