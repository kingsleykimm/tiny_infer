#include <cstdint>

#include "../utils/cublas_common.h"
#include "../utils/cuda_common.h"
#include "../utils/tensor.h"
#include "../utils/utils.h"
#include "kernel.h"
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
template <typename O_Type, typename I_Type>
void matmul_cublaslt(cublasLtHandle_t handle, const I_Type *A, const I_Type *B,
                     const O_Type *C, O_Type *D, void *alpha, void *beta,
                     O_Type *bias, cudaStream_t stream, bool transA,
                     bool transB, int m, int n, int k, int batch_size,
                     std::byte *workspace, size_t workspace_size) {
  // all matrices are tensors that are assumed to be stored in tensor mode, so I
  // am going to rewire them access tensor.data in order to perform operations
  // check alignment
  if ((uintptr_t)A % 16 != 0 || (uintptr_t)B % 16 != 0 ||
      (uintptr_t)C % 16 != 0 || (uintptr_t)D % 16 != 0) {
    printf("Error: Input / Output tensors are not aligned to 16 bytes");
    exit(1);
  }
  // convert TensorDTypes to CUDA_D_types
  cudaDataType_t input_type = toCudaDType<I_Type>();
  cudaDataType_t output_type = toCudaDType<O_Type>();
  cublasLtMatmulDesc_t matmulDesc;
  if (std::is_same<O_Type, float>::value) {
    CUBLAS_CHECK(
        cublasLtMatmulDescCreate(&matmulDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  } else if (std::is_same<O_Type, __nv_bfloat16>::value) {
    CUBLAS_CHECK(
        cublasLtMatmulDescCreate(&matmulDesc, CUBLAS_COMPUTE_32F, CUDA_R_16BF));
  } else if (std::is_same<O_Type, __half>::value) {
    CUBLAS_CHECK(
        cublasLtMatmulDescCreate(&matmulDesc, CUBLAS_COMPUTE_16F, CUDA_R_16F));
  }
  // TODO: Handle more cases here
  // cublasOperation_t no_transpose = CUBLAS_OP_N;
  // cublasOperation_t transpose = CUBLAS_OP_T;
  cublasOperation_t op_n = CUBLAS_OP_N;
  CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
      matmulDesc, CUBLASLT_MATMUL_DESC_TRANSA, &op_n, sizeof(op_n)));
  CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
      matmulDesc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)));

  if (bias != nullptr) {
    cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc,
                                                CUBLASLT_MATMUL_DESC_EPILOGUE,
                                                &epilogue, sizeof(epilogue)));

    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        matmulDesc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, bias, sizeof(void *)));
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

  if (batch_size > 1) {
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
    // printf("A_stride: %d, B_stride: %d, C_stride: %d, D_stride: %d \n",
    //        A_stride, B_stride, C_stride, D_stride);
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
  cublasLtMatmulHeuristicResult_t heuristic[1];
  int returnAlgoCount;
  CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
  CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
      pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_size,
      sizeof(workspace_size)));
  CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(
      handle, matmulDesc, B_layout, A_layout, C_layout, D_layout, pref, 1,
      heuristic, &returnAlgoCount));

  if (returnAlgoCount == 0) {
    printf("No algorithms found for matmul with shape (%d, %d, %d)\n", m, n, k);
    exit(1);
  }

  // still need to include fused epilogue functions

  CUBLAS_CHECK(cublasLtMatmul(
      handle, matmulDesc, alpha, B, B_layout, A, A_layout, beta, C, C_layout, D,
      D_layout, &heuristic[0].algo, workspace, workspace_size, stream));

  CUBLAS_CHECK(cublasLtMatmulDescDestroy(matmulDesc));
  CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(A_layout));
  CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(B_layout));
  CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(C_layout));
  CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(D_layout));
  CUBLAS_CHECK(cublasLtMatmulPreferenceDestroy(pref));
}

// follow pattern from llmc and llmq of overloading the matmul function

void matmul(cublasLtHandle_t handle, const float *A, const float *B,
            const float *C, float *D, void *alpha, void *beta, float *bias,
            cudaStream_t stream, bool transA, bool transB, int m, int n, int k,
            int batch_size, std::byte *workspace, size_t workspace_size) {
  matmul_cublaslt<float, float>(handle, A, B, C, D, alpha, beta, bias, stream,
                                transA, transB, m, n, k, batch_size, workspace,
                                workspace_size);
}
void matmul(cublasLtHandle_t handle, const int32_t *A, const int32_t *B,
            const int32_t *C, int32_t *D, void *alpha, void *beta,
            int32_t *bias, cudaStream_t stream, bool transA, bool transB, int m,
            int n, int k, int batch_size, std::byte *workspace,
            size_t workspace_size) {
  matmul_cublaslt<int32_t, int32_t>(handle, A, B, C, D, alpha, beta, bias,
                                    stream, transA, transB, m, n, k, batch_size,
                                    workspace, workspace_size);
}

void matmul(cublasLtHandle_t handle, const __nv_bfloat16 *A,
            const __nv_bfloat16 *B, const __nv_bfloat16 *C, __nv_bfloat16 *D,
            void *alpha, void *beta, __nv_bfloat16 *bias, cudaStream_t stream,
            bool transA, bool transB, int m, int n, int k, int batch_size,
            std::byte *workspace, size_t workspace_size) {
  matmul_cublaslt<__nv_bfloat16, __nv_bfloat16>(
      handle, A, B, C, D, alpha, beta, bias, stream, transA, transB, m, n, k,
      batch_size, workspace, workspace_size);
}

void matmul(cublasLtHandle_t handle, Tensor &A, Tensor &B,
            std::optional<Tensor> &C, Tensor &D, void *alpha, void *beta,
            void *bias, cudaStream_t stream, bool transA, bool transB, int m,
            int n, int k, int batch_size, std::byte *workspace,
            size_t workspace_size) {
  if (A.dtype == TensorDType::FP32 && D.dtype == TensorDType::FP32) {
    if (C == std::nullopt) {
      float zero = 0;
      matmul_cublaslt<float, float>(
          handle, A.get_data<float>(), B.get_data<float>(), D.get_data<float>(),
          D.get_data<float>(), alpha, &zero, reinterpret_cast<float *>(bias),
          stream, transA, transB, m, n, k, batch_size, workspace,
          workspace_size);
      // assert(*(float *)beta == 0);
    } else {
      matmul_cublaslt<float, float>(
          handle, A.get_data<float>(), B.get_data<float>(),
          C->get_data<float>(), D.get_data<float>(), alpha, beta,
          reinterpret_cast<float *>(bias), stream, transA, transB, m, n, k,
          batch_size, workspace, workspace_size);
    }

  } else if (A.dtype == TensorDType::INT32 && D.dtype == TensorDType::INT32) {
    if (C == std::nullopt) {
      int32_t zero = 0;
      // assert(*(int32_t *)beta == 0);
      matmul_cublaslt<int32_t, int32_t>(
          handle, A.get_data<int32_t>(), B.get_data<int32_t>(),
          D.get_data<int32_t>(), D.get_data<int32_t>(), alpha, &zero,
          reinterpret_cast<int32_t *>(bias), stream, transA, transB, m, n, k,
          batch_size, workspace, workspace_size);
    } else {
      matmul_cublaslt<int32_t, int32_t>(
          handle, A.get_data<int32_t>(), B.get_data<int32_t>(),
          C->get_data<int32_t>(), D.get_data<int32_t>(), alpha, beta,
          reinterpret_cast<int32_t *>(bias), stream, transA, transB, m, n, k,
          batch_size, workspace, workspace_size);
    }
  }
  // else if (A.dtype == TensorDType::FP16 && D.dtype == TensorDType::FP16) {
  //   matmul_cublaslt<__half, __half>(
  //       handle, A.get_data<__half>(), B.get_data<__half>(),
  //       C.get_data<__half>(), D.get_data<__half>(), alpha, beta,
  //       reinterpret_cast<__half *>(bias), stream, transA, transB, m, n, k,
  //       batch_size, workspace, workspace_size);
  // }
  else if (A.dtype == TensorDType::BF16 && D.dtype == TensorDType::BF16) {
    if (C == std::nullopt) {
      __nv_bfloat16 zero = 0;
      // assert(*(float *)beta == 0);
      matmul_cublaslt<__nv_bfloat16, __nv_bfloat16>(
          handle, A.get_data<__nv_bfloat16>(), B.get_data<__nv_bfloat16>(),
          D.get_data<__nv_bfloat16>(), D.get_data<__nv_bfloat16>(), alpha,
          &zero, reinterpret_cast<__nv_bfloat16 *>(bias), stream, transA,
          transB, m, n, k, batch_size, workspace, workspace_size);
    } else {
      matmul_cublaslt<__nv_bfloat16, __nv_bfloat16>(
          handle, A.get_data<__nv_bfloat16>(), B.get_data<__nv_bfloat16>(),
          C->get_data<__nv_bfloat16>(), D.get_data<__nv_bfloat16>(), alpha,
          beta, reinterpret_cast<__nv_bfloat16 *>(bias), stream, transA, transB,
          m, n, k, batch_size, workspace, workspace_size);
    }
  }
}

// backward kernels will be implemented later
