#ifndef QWEN2C_KERNELS_KERNEL_H
#define QWEN2C_KERNELS_KERNEL_H
#include <optional>
#include "../utils/cublas_common.h"
#include "../utils/tensor.h"
#include "../utils/utils.h"
#define WARPSIZE 32
    void matmul(cublasLtHandle_t handle, const float *A, const float *B,
                const float *C, float *D, void *alpha, void *beta, float *bias,
                cudaStream_t stream, bool rowMajorA, bool rowMajorB, int m, int n, int k,
                int batch_size_A, int batch_size_B, std::byte *workspace, size_t workspace_size);
    
    void matmul(cublasLtHandle_t handle, const int32_t *A, const int32_t *B,
                const int32_t *C, int32_t *D, void *alpha, void *beta,
                int32_t *bias, cudaStream_t stream, bool rowMajorA, bool rowMajorB, int m,
                int n, int k, int batch_size_A, int batch_size_B, std::byte *workspace,
                size_t workspace_size);
    
    void matmul(cublasLtHandle_t handle, const __nv_bfloat16 *A,
                const __nv_bfloat16 *B, const __nv_bfloat16 *C, __nv_bfloat16 *D,
                void *alpha, void *beta, __nv_bfloat16 *bias, cudaStream_t stream,
                bool rowMajorA, bool rowMajorB, int m, int n, int k,
                int batch_size_A, int batch_size_B, std::byte *workspace, size_t workspace_size);
    
    void matmul(cublasLtHandle_t handle, custom::Tensor &A, custom::Tensor &B, std::optional<custom::Tensor> &C, custom::Tensor &D,
        void *alpha, void *beta, void *bias, cudaStream_t stream,
        bool rowMajorA, bool rowMajorB, int m, int n, int k, int batch_size_A, int batch_size_B,
        std::byte *workspace, size_t workspace_size);
    
    void softmax(custom::Tensor& inp, int dim, cudaStream_t stream);

    void vocab_softmax(custom::Tensor &inp, custom::Tensor &out,
        float temperature = 1.0f, bool greedy = false,
        cudaStream_t stream = nullptr);
    
    void rmsnorm(custom::Tensor &inp, int dim, cudaStream_t stream, std::optional<custom::Tensor>& residual, std::optional<custom::Tensor>& affines, bool is_prenorm, float eps);
    
    void attention(custom::Tensor &Q, custom::Tensor &K, custom::Tensor &V, custom::Tensor &O, custom::Tensor &lse,
        std::string type, cudaStream_t stream, bool use_wmma);
    
    void RoPE(custom::Tensor &A, float rope_theta, cudaStream_t stream);
    
    void swiglu(custom::Tensor &input, custom::Tensor &gate_weight,
        custom::Tensor &linear_weight, custom::Tensor &output, std::optional<custom::Tensor>& residual,
        cudaStream_t stream);
    void permute(custom::Tensor &inp, custom::Tensor &out, int dim1, int dim2,
        cudaStream_t stream);
    
    void cutlass_attention_bf16_fp32(custom::Tensor &Query, custom::Tensor &Key,
            custom::Tensor &Value, custom::Tensor &O,
            custom::Tensor &lse, cudaStream_t stream);
    
    void embed_tokens(custom::Tensor &tokens, custom::Tensor &output, custom::Tensor &weights, cudaStream_t stream);

#endif  // QWEN2C_KERNELS_KERNEL_H