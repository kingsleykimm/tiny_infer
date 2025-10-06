#include "cuda_common.h"
#include "cuda_utils.h"
#include "tensor.h"
#include <cstdint>

template <typename T> __global__ void silu_kernel(T *D, size_t D_size) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < D_size) {
    T val = D[i];
    D[i] = val / (1 + expf(-val));
  }
}

// make a common wrapper on the cublas_Ltmatmul method
// we can assume these will be done in float32 / float16
// any input matrices should be column major
template <TensorDType O_Type, TensorDType I_Type>
void matmul_cublaslt(cublasHandle_t handle, const void *A, const void *B,
                     const void *C, void *D, void *alpha, void *beta,
                     void *bias, cudaStream_t stream, bool transA = true,
                     bool transB = true, int m, int n, int k,
                     int batch_size = 0, std::byte *workspace,
                     size_t workspace_size) {
  // all matrices are tensors that are assumed to be stored in tensor mode, so I
  // am going to rewire them access tensor.data in order to perform operations

  // check alignment
  if ((uintptr_t)A % 16 != 0 || (uintptr_t)B % 16 != 0 ||
      (uintptr_t)C % 16 != 0 || (uintptr_t)D % 16 != 0) {
    printf("Error: Input / Output tensors are not aligned to 16 bytes");
    exit(1);
  }
  // convert TensorDTypes to CUDA_D_types
  cudaDataType_t input_type = tensorDType_to_cudaDType(I_Type);
  cudaDataType_t output_type = tensorDType_to_cudaDType(O_Type);
  cublasLtMatmulDesc_t matmulDesc;
  if (O_Type == TensorDType::FP32)
    CUBLAS_CHECK(
        cublasLtMatmulDescCreate(&matmulDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  else if (O_Type == TensorDType::BF16) {
    CUBLAS_CHECK(
        cublasLtMatmulDescCreate(&matmulDesc, CUBLAS_COMPUTE_32F, CUDA_R_16BF));
  } else if (O_Type == TensorDType::FP16) {
    CUBLAS_CHECK(
        cublasLtMatmulDescCreate(&matmulDesc, CUBLAS_COMPUTE_16F, CUDA_R_16F));
  }
  // TODO: Handle more cases here
  cublasOperation_t no_transpose = CUBLAS_OP_N;
  cublasOperation_t transpose = CUBLAS_OP_T;

  CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
      matmulDesc, CUBLASLT_MATMUL_DESC_TRANSA,
      transA ? &no_transpose : &transpose, sizeof(transpose)));
  CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
      matmulDesc, CUBLASLT_MATMUL_DESC_TRANSB,
      transB ? &no_transpose : &transpose, sizeof(transpose)));

  if (bias != nullptr) {
    cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc,
                                                CUBLASLT_MATMUL_DESC_EPILOGUE,
                                                &epilogue, sizeof(epilogue)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        matmulDesc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, bias, sizeof(*bias)));
  }

  // determine layouts now
  cublasLtMatrixLayout_t A_layout;
  cublasLtMatrixLayout_t B_layout;
  cublasLtMatrixLayout_t C_layout;
  cublasLtMatrixLayout_t D_layout;

  // use row-major layout trick (AB)' = B'A'
  if (transA) {
    // if we transpose A, then the format is
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&A_layout, input_type, m, k, m));
  } else {
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(
        &A_layout, input_type, k, m,
        k)); // if we don't transpose, we are going to switch columns because we
             // are using row major Tensors
  }

  if (transB) {
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&B_layout, input_type, k, n, k));
  } else {
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&B_layout, input_type, n, k, n));
  }
  CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&C_layout, output_type, n, m, n));
  CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&D_layout, output_type, n, m, n));

  if (batch_size > 0) {
    int A_stride = m * k;
    int B_stride = k * n;
    int C_stride = m * n;
    int D_stride = m * n;
    CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(
        A_layout, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch_size,
        sizeof(batch_size)));
    CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(
        B_layout, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch_size,
        sizeof(batch_size)));
    CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(
        C_layout, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch_size,
        sizeof(batch_size)));
    CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(
        D_layout, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch_size,
        sizeof(batch_size)));
    CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(
        A_layout, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &A_stride,
        sizeof(A_stride)));
    CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(
        B_layout, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &B_stride,
        sizeof(B_stride)));
    CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(
        C_layout, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &C_stride,
        sizeof(C_stride)));
    CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(
        D_layout, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &D_stride,
        sizeof(D_stride)));
  }

  cublasLtMatmulPreference_t pref;
  cublasLtMatmulHeuristicResult_t heuristic;
  int returnAlgoCount;
  CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
  CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
      pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_size,
      sizeof(workspace_size)));
  CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(
      handle, matmulDesc, A_layout, B_layout, C_layout, D_layout, pref, 1,
      &heuristic, &returnAlgoCount));

  if (returnAlgoCount == 0) {
    printf("No algorithms found for matmul with shape (%d, %d, %d)\n", m, n, k);
    exit(1);
  }

  // still need to include fused epilogue functions

  CUBLAS_CHECK(cublasLtMatmul(
      handle, matmulDesc, alpha, B, B_layout, A, A_layout, beta, C, C_layout, D,
      D_Layout, heuristic[0].algo, workspace, workspace_size, stream));
  CUBLAS_CHECK(cublasLtMatmulDescDestroy(matmulDesc));
  CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(A_layout));
  CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(B_layout));
  CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(C_layout));
  CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(D_layout));
  CUBLAS_CHECK(cublasLtMatmulPreferenceDestory(pref));
}

// follow pattern from llmc and llmq of overloading the matmul function

void matmul(cublasHandle_t handle, const float *A, const float *B,
            const float *C, float *D, void *alpha, void *beta,
            cudaStream_t stream, bool transA = true, bool transB = true, int m,
            int n, int k, int batch_size = 0, std::string activation = "relu") {
  matmul_cublaslt<TensorDType::FP32, TensorDType::FP32>(
      handle, A, B, C, D, alpha, beta, stream, transA, transB, m, n, k,
      batch_size);
}
void matmul(cublasHandle_t handle, const int32_t *A, const int32_t *B,
            const int32_t *C, int32_t *D, void *alpha, void *beta,
            cudaStream_t stream, bool transA = true, bool transB = true, int m,
            int n, int k, int batch_size = 0, std::string activation = "relu") {
  matmul_cublaslt<TensorDType::INT32, TensorDType::INT32>(
      handle, A, B, C, D, alpha, beta, stream, transA, transB, m, n, k,
      batch_size);
}
void matmul(cublasHandle_t handle, const int64_t *A, const int64_t *B,
            const int64_t *C, int64_t *D, void *alpha, void *beta,
            cudaStream_t stream, bool transA = true, bool transB = true, int m,
            int n, int k, int batch_size = 0, std::string activation = "relu") {
  matmul_cublaslt<TensorDType::INT64, TensorDType::INT64>(
      handle, A, B, C, D, alpha, beta, stream, transA, transB, m, n, k,
      batch_size);
}
void matmul(cublasHandle_t handle, const int16_t *A, const int16_t *B,
            const int16_t *C, int16_t *D, void *alpha, void *beta,
            cudaStream_t stream, bool transA = true, bool transB = true, int m,
            int n, int k, int batch_size = 0, std::string activation = "relu") {
  matmul_cublaslt<TensorDType::INT16, TensorDType::INT16>(
      handle, A, B, C, D, alpha, beta, stream, transA, transB, m, n, k,
      batch_size);
}

void matmul(cublasHandle_t handle, const int8_t *A, const int8_t *B,
            const int8_t *C, int8_t *D, void *alpha, void *beta,
            cudaStream_t stream, bool transA = true, bool transB = true, int m,
            int n, int k, int batch_size = 0, std::string activation = "relu") {
  matmul_cublaslt<TensorDType::INT8, TensorDType::INT8>(
      handle, A, B, C, D, alpha, beta, stream, transA, transB, m, n, k,
      batch_size);
}

void matmul(cublasHandle_t handle, const __nv_bf16 *A, const __nv_bf16 *B,
            const __nv_bf16 *C, __nv_bf16 *D, void *alpha, void *beta,
            cudaStream_t stream, bool transA = true, bool transB = true, int m,
            int n, int k, int batch_size = 0, std::string activation = "relu") {
  matmul_cublaslt<TensorDType::BF16, TensorDType::BF16>(
      handle, A, B, C, D, alpha, beta, stream, transA, transB, m, n, k,
      batch_size);
}

void matmul(cublasHandle_t handle, const Tensor A, const Tensor B,
            const Tensor *C, Tensor *D, void *alpha, void *beta,
            cudaStream_t stream, bool transA = true, bool transB = true, int m,
            int n, int k, int batch_size = 0, std::string activation = "relu") {
  TensorDType matmul_cublaslt<TensorDType::INT8, TensorDType::INT8>(
      handle, A, B, C, D, alpha, beta, stream, transA, transB, m, n, k,
      batch_size);
}

// backward kernels will be implemented later
