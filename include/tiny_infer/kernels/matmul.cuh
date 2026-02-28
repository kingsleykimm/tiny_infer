#pragma once

#include <stdexcept>
#include <tiny_infer/kernels/common/sm90_utils.cuh>
#include <tiny_infer/utils/cublas_common.h>
#include <tiny_infer/utils/cuda_common.h>
#include <tiny_infer/utils/dtype.h>
#include <tiny_infer/utils/error.hpp>
#include <tiny_infer/utils/tensor.h>
#include <tiny_infer/utils/utils.h>

namespace tiny_infer {
namespace kernels {
namespace cublas_matmul {

// Legacy CUTLASS 2.x API disabled - use cuBLASLt functions below instead
// The GemmBatched device API is not compatible with CUTLASS 4.x
#if 0
#include <cutlass/gemm/device/gemm_batched.h>
// swiglu impl
// based off
// https://github.com/NVIDIA/cutlass/blob/main/examples/05_batched_gemm/batched_gemm.cu
// implements C = A * B, when C is zered out / empty
template <typename input_t, typename accum_t, typename output_t>
cudaError_t cutlass_matmul(input_t *A, input_t *B, output_t *C, int lda, int ldb, int ldc, output_t alpha,
                           output_t beta, int m, int n, int k, int batch_size, long int batch_stride_A,
                           long int batch_stride_B, long int batch_stride_C) {
  using Gemm = cutlass::gemm::device::GemmBatched<input_t, cutlass::layout::RowMajor, input_t,
                                                  cutlass::layout::RowMajor, output_t, cutlass::layout::RowMajor>;
  Gemm gemm_op;
  cutlass::Status status = gemm_op({{m, n, k},
                                    {A, lda},
                                    batch_stride_A,
                                    {B, ldb},
                                    batch_stride_B,
                                    {C, ldc},
                                    batch_stride_C,
                                    {C, ldc},
                                    batch_stride_C,
                                    {alpha, beta},
                                    batch_size});

  if (status != cutlass::Status::kSuccess) {
    printf("Error in cutlass call");
    return cudaErrorUnknown;
  }
  return cudaSuccess;
}

// host side code
void cutlass_matmul(at::Tensor &A, at::Tensor &B, at::Tensor &C, at::Tensor &D, void *alpha,
                    void *beta) {

  HOST_ASSERT(dtype_of(A) == dtype_of(B) && dtype_of(C) == dtype_of(D),
              "matmul.cu: cutlass_matmul expects matching input/output dtypes");
  HOST_ASSERT(to_int_device(A) == to_int_device(B) && to_int_device(B) == to_int_device(C) && to_int_device(C) == to_int_device(D),
              "matmul.cu: cutlass_matmul tensors must live on the same device");

  int m = A.size(A.dim() - 2);
  int k = A.size(A.dim() - 1);
  int n = B.size(A.dim() - 1);

  int lda = k;
  int ldb = n;
  int ldc = n;
  long int batch_stride_A = m * k;
  long int batch_stride_B = k * n;
  long int batch_stride_C = m * n;
  int batch_size = A.size(0);

  // Dispatch based on input and output dtypes
  if (dtype_of(A) == c10::ScalarType::Float && dtype_of(C) == c10::ScalarType::Float) {
    cutlass_matmul<float, float, float>((float *)A.data_ptr(), (float *)B.data_ptr(), (float *)C.data_ptr(), lda, ldb, ldc,
                                        *(float *)alpha, *(float *)beta, m, n, k, batch_size, batch_stride_A,
                                        batch_stride_B, batch_stride_C);
  } else if (dtype_of(A) == c10::ScalarType::Half && dtype_of(C) == c10::ScalarType::Half) {
    cutlass_matmul<__half, float, __half>((__half *)A.data_ptr(), (__half *)B.data_ptr(), (__half *)C.data_ptr(), lda, ldb, ldc,
                                          *(__half *)alpha, *(__half *)beta, m, n, k, batch_size, batch_stride_A,
                                          batch_stride_B, batch_stride_C);
  } else if (dtype_of(A) == c10::ScalarType::BFloat16 && dtype_of(C) == c10::ScalarType::BFloat16) {
    cutlass_matmul<__nv_bfloat16, float, __nv_bfloat16>((__nv_bfloat16 *)A.data_ptr(), (__nv_bfloat16 *)B.data_ptr(),
                                                        (__nv_bfloat16 *)C.data_ptr(), lda, ldb, ldc, *(__nv_bfloat16 *)alpha,
                                                        *(__nv_bfloat16 *)beta, m, n, k, batch_size, batch_stride_A,
                                                        batch_stride_B, batch_stride_C);
  } else if (dtype_of(A) == c10::ScalarType::Half && dtype_of(C) == c10::ScalarType::Float) {
    cutlass_matmul<__half, float, float>((__half *)A.data_ptr(), (__half *)B.data_ptr(), (float *)C.data_ptr(), lda, ldb, ldc,
                                         *(float *)alpha, *(float *)beta, m, n, k, batch_size, batch_stride_A,
                                         batch_stride_B, batch_stride_C);
  } else if (dtype_of(A) == c10::ScalarType::BFloat16 && dtype_of(C) == c10::ScalarType::Float) {
    cutlass_matmul<__nv_bfloat16, float, float>((__nv_bfloat16 *)A.data_ptr(), (__nv_bfloat16 *)B.data_ptr(), (float *)C.data_ptr(), lda,
                                                ldb, ldc, *(float *)alpha, *(float *)beta, m, n, k, batch_size,
                                                batch_stride_A, batch_stride_B, batch_stride_C);
  } else {
    printf("Error: Unsupported dtype combination for cutlass_matmul\n");
    HOST_ERROR("matmul.cu: Unsupported dtype combination for cutlass_matmul");
  }
}
#endif

// make a common wrapper on the cublas_Ltmatmul method
// we can assume these will be done in float32 / float16
// any input matrices should be column major
template <typename O_Type, typename I_Type>
void matmul_cublaslt(cublasLtHandle_t handle, const I_Type *A, const I_Type *B, const O_Type *C, O_Type *D, void *alpha,
                     void *beta, void *bias, cudaStream_t stream, bool rowMajorA, bool rowMajorB, bool transA,
                     bool transB, int m, int n, int k, int batch_size_A, int batch_size_B, std::byte *workspace,
                     size_t workspace_size) {

  // all matrices are tensors that are assumed to be stored in tensor mode, so I
  // am going to rewire them access tensor.data_ptr() in order to perform operations
  // check alignment
  if ((uintptr_t)A % 16 != 0 || (uintptr_t)B % 16 != 0 || (uintptr_t)C % 16 != 0 || (uintptr_t)D % 16 != 0) {
    printf("Error: Input / Output tensors are not aligned to 16 bytes");
    exit(1);
  }
  // convert scalar types to CUDA data types
  cudaDataType_t input_type = toCudaDType<I_Type>();
  cudaDataType_t output_type = toCudaDType<O_Type>();
  // cudaDataType_t bias_type = toCudaDType<C_Type>();
  cublasLtMatmulDesc_t matmulDesc;
  if (std::is_same<O_Type, float>::value) {
    CUBLAS_CHECK(cublasLtMatmulDescCreate(&matmulDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  } else if (std::is_same<O_Type, __nv_bfloat16>::value) {
    CUBLAS_CHECK(cublasLtMatmulDescCreate(&matmulDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  } else if (std::is_same<O_Type, __half>::value) {
    CUBLAS_CHECK(cublasLtMatmulDescCreate(&matmulDesc, CUBLAS_COMPUTE_16F, CUDA_R_16F));
  }
  // TODO: Handle more cases here
  // cublasOperation_t no_transpose = CUBLAS_OP_N;
  // cublasOperation_t transpose = CUBLAS_OP_T;
  cublasOperation_t op_n = CUBLAS_OP_N;
  cublasOperation_t op_t = CUBLAS_OP_T;
  if (bias != nullptr) {
    cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
    CUBLAS_CHECK(
        cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue)));

    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &output_type,
                                                sizeof(output_type)));
  }

  // determine layouts now
  cublasLtMatrixLayout_t A_layout;
  cublasLtMatrixLayout_t B_layout;
  cublasLtMatrixLayout_t C_layout;
  cublasLtMatrixLayout_t D_layout;

  // reference:
  // https://leimao.github.io/blog/cuBLAS-Transpose-Column-Major-Relationship/
  // here we always assume C is row-major, which means we always flip order, so
  // that A is shape (n, k) and B is shape (k, m) -> (n, m) column major -> (m,
  // n) row major
  // cublasLtOrder_t rowMajor = CUBLASLT_ORDER_ROW;
  // cublasLtOrder_t columnMajor = CUBLASLT_ORDER_COL;

  if (rowMajorA) {
    // (M, K) row major means (K, M) column major so it's fine
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&A_layout, input_type, k, m, k));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)));
    // CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&A_layout, input_type, m, k, k));
    // CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(
    //     A_layout, CUBLASLT_MATRIX_LAYOUT_ORDER, &rowMajor,
    //     sizeof(rowMajor)));
  } else {
    // (M, K) column major requires transpose
    // CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&A_layout, input_type, m, k, m));
    // CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(A_layout,
    // CUBLASLT_MATRIX_LAYOUT_ORDER,
    //                                      &columnMajor, sizeof(columnMajor)));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&A_layout, input_type, m, k, m));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_TRANSB, &op_t, sizeof(op_t)));
  }

  if (rowMajorB) { // assume (K, N) shape
    // row major (K, N) B -> column major (N, K), so no transpose needed
    // CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&B_layout, input_type, k, n, n));
    // CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(
    //     B_layout, CUBLASLT_MATRIX_LAYOUT_ORDER, &rowMajor,
    //     sizeof(rowMajor)));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&B_layout, input_type, n, k, n));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_TRANSA, &op_n, sizeof(op_n)));
  } else {
    // column major (K, N) requires transpose to meet (N, K)
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&B_layout, input_type, k, n, k));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t)));
    // CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&B_layout, input_type, k, n, k));
    // CUBLAS_CHECK(
    //     cublasLtMatrixLayoutSetAttribute(B_layout,
    //     CUBLASLT_MATRIX_LAYOUT_ORDER,
    //                                      &columnMajor, sizeof(columnMajor)));
  }

  // For row-major outputs, leading dimension is number of columns (n).
  CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&C_layout, output_type, n, m, n));
  CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&D_layout, output_type, n, m, n));
  // CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(
  //     C_layout, CUBLASLT_MATRIX_LAYOUT_ORDER, &rowMajor, sizeof(rowMajor)));
  // CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(
  //     D_layout, CUBLASLT_MATRIX_LAYOUT_ORDER, &rowMajor, sizeof(rowMajor)));

  if (batch_size_A > 1) {
    int64_t A_stride = static_cast<int64_t>(m) * k;
    int64_t C_stride = static_cast<int64_t>(m) * n;
    int64_t D_stride = static_cast<int64_t>(m) * n;
    CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(A_layout, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch_size_A,
                                                  sizeof(batch_size_A)));
    CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(C_layout, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch_size_A,
                                                  sizeof(batch_size_A)));
    CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(D_layout, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch_size_A,
                                                  sizeof(batch_size_A)));
    CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(A_layout, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &A_stride,
                                                  sizeof(A_stride)));
    CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(C_layout, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &C_stride,
                                                  sizeof(C_stride)));
    CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(D_layout, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &D_stride,
                                                  sizeof(D_stride)));

    if (batch_size_B == 0) {
      // then this is a weight matrix, so we set it to 1
      batch_size_B = batch_size_A;
      int64_t B_stride = 0;
      CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(B_layout, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch_size_B,
                                                    sizeof(batch_size_B)));
      // printf("A_stride: %d, B_stride: %d, C_stride: %d, D_stride: %d \n",
      //        A_stride, B_stride, C_stride, D_stride);
      CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(B_layout, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &B_stride,
                                                    sizeof(B_stride)));
    }
  } else if (batch_size_B > 1) {
    HOST_ASSERT(!(batch_size_A > 1 && batch_size_B != batch_size_A),
                "matmul.cu: matmul_cublaslt requires matching batch sizes when both A and B are batched");
    int64_t B_stride = static_cast<int64_t>(k) * n;
    CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(B_layout, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch_size_B,
                                                  sizeof(batch_size_B)));
    // printf("A_stride: %d, B_stride: %d, C_stride: %d, D_stride: %d \n",
    //        A_stride, B_stride, C_stride, D_stride);
    CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(B_layout, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &B_stride,
                                                  sizeof(B_stride)));
  }

  cublasLtMatmulPreference_t pref;
  cublasLtMatmulHeuristicResult_t heuristic;
  int returnAlgoCount = 0;
  CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));

  CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_size,
                                                    sizeof(workspace_size)));
  // Print matrix layout information from cublasLt layout objects
  NvtxRange range("matmul_cublaslt");
  CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(handle, matmulDesc, B_layout, A_layout, C_layout, D_layout, pref, 1,
                                              &heuristic, &returnAlgoCount));

  if (returnAlgoCount == 0) {
    printf("No algorithms found for matmul with shape (%d, %d, %d)\n", m, n, k);
    exit(1);
  }

  // still need to include fused epilogue functions

  CUBLAS_CHECK(cublasLtMatmul(handle, matmulDesc, alpha, B, B_layout, A, A_layout, beta, C, C_layout, D, D_layout,
                              &heuristic.algo, workspace, workspace_size, stream));

  CUBLAS_CHECK(cublasLtMatmulDescDestroy(matmulDesc));
  CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(A_layout));
  CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(B_layout));
  CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(C_layout));
  CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(D_layout));
  CUBLAS_CHECK(cublasLtMatmulPreferenceDestroy(pref));
  CUDA_CHECK(cudaGetLastError());
}

/*
FP8 follows some very specific rules:
((op_A == CUBLAS_OP_N ? m : k) * AtypeSize) % 16 == 0
((op_B == CUBLAS_OP_N ? k : n) * BtypeSize) % 16 == 0
(m * CtypeSize) % 16 == 0
(lda * AtypeSize) % 16 == 0
(ldb * BtypeSize) % 16 == 0
(ldc * CtypeSize) % 16 == 0
intptr_t(A) % 16 == 0
intptr_t(B) % 16 == 0
intptr_t(C) % 16 == 0
The Matmul must be TN
format Compute Type must be FP32, Scale Type must be FP32
A is almost alwyas the activations / batched tensor, while B is the weight
*/

template <typename I_Type, typename S_Type, typename O_Type>
void cublaslt_lower_precision(cublasLtHandle_t handle, const I_Type *A, const S_Type *A_scale, const I_Type *B,
                              const S_Type *B_scale, const O_Type *C, O_Type *D, void *alpha, void *beta, void *bias,
                              cudaStream_t stream, bool rowMajorA, bool rowMajorB, bool transA, bool transB, int m,
                              int n, int k, int batch_size_A, int batch_size_B, std::byte *workspace,
                              size_t workspace_size) {
  if ((uintptr_t)A % 16 != 0 || (uintptr_t)B % 16 != 0 || (uintptr_t)C % 16 != 0 || (uintptr_t)D % 16 != 0) {
    printf("Error: Input / Output tensors are not aligned to 16 bytes");
    exit(1);
  }

  cudaDataType_t input_type = toCudaDType<I_Type>();
  cudaDataType_t output_type = toCudaDType<O_Type>();
  cudaDataType_t scale_type = toCudaDType<S_Type>();
  cublasLtMatmulDesc_t matmulDesc;
  cublasLtMatmulMatrixScale_t matrixScaleA = CUBLASLT_MATMUL_MATRIX_SCALE_VEC128_32F;
  cublasLtMatmulMatrixScale_t matrixScaleB = CUBLASLT_MATMUL_MATRIX_SCALE_BLK128x128_32F;
  CUBLAS_CHECK(cublasLtMatmulDescCreate(&matmulDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &matrixScaleA,
                                              sizeof(matrixScaleA)));
  CUBLAS_CHECK(
      cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &A_scale, sizeof(A_scale)));
  CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &matrixScaleB,
                                              sizeof(matrixScaleB)));
  CUBLAS_CHECK(
      cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &B_scale, sizeof(B_scale)));

  cublasLtMatrixLayout_t A_layout;
  cublasLtMatrixLayout_t B_layout;
  cublasLtMatrixLayout_t C_layout;
  cublasLtMatrixLayout_t D_layout;

  cublasOperation_t op_t = CUBLAS_OP_T;
  cublasOperation_t op_n = CUBLAS_OP_N;

  // here A is actually going to be the B operator, and in most cases is the
  // activation, which is row major. Thus it will be transposed
  if (rowMajorA) {
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&A_layout, input_type, k, m, k));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)));

  } else {
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&A_layout, input_type, m, k, m));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_TRANSB, &op_t, sizeof(op_t)));
  }
  if (rowMajorB) { // assume (K, N) shape
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&B_layout, input_type, n, k, n));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_TRANSA, &op_n, sizeof(op_n)));
  } else {
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&B_layout, input_type, k, n, k));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(matmulDesc, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t)));
  }
  CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&C_layout, output_type, n, m, n));
  CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&D_layout, output_type, n, m, n));

  HOST_ASSERT(n * sizeof(output_type) % 16 == 0,
              "matmul.cu, lower precision: (m * CtypeSize) % 16 == 0 condition violated for FP8");
  int ldA, ldB, ldC;
  if (batch_size_A > 1) {
    int64_t A_stride = static_cast<int64_t>(m) * k;
    int64_t C_stride = static_cast<int64_t>(m) * n;
    int64_t D_stride = static_cast<int64_t>(m) * n;
    ldA = A_stride;
    ldC = C_stride;
    CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(A_layout, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch_size_A,
                                                  sizeof(batch_size_A)));
    CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(C_layout, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch_size_A,
                                                  sizeof(batch_size_A)));
    CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(D_layout, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch_size_A,
                                                  sizeof(batch_size_A)));
    CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(A_layout, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &A_stride,
                                                  sizeof(A_stride)));
    CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(C_layout, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &C_stride,
                                                  sizeof(C_stride)));
    CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(D_layout, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &D_stride,
                                                  sizeof(D_stride)));

    if (batch_size_B == 0) {
      batch_size_B = batch_size_A;
      int64_t B_stride = 0;
      ldB = rowMajorB ? n : k;
      CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(B_layout, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch_size_B,
                                                    sizeof(batch_size_B)));
      CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(B_layout, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &B_stride,
                                                    sizeof(B_stride)));
    }
  } else if (batch_size_B > 1) {
    ldB = k * n;
    ldC = m * n;
    int64_t C_stride = static_cast<int64_t>(m) * n;
    int64_t D_stride = static_cast<int64_t>(m) * n;
    // if (batch_size_A > 1 && batch_size_B != batch_size_A) {
    //   throw std::runtime_error(
    //       "matmul.cu: matmul_cublaslt requires matching batch sizes "
    //       "when both A and B are batched");
    // }
    int64_t A_stride = rowMajorA ? k : m; // A doesn't have batch stride
    int64_t B_stride = static_cast<int64_t>(k) * n;
    ldA = A_stride;
    CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(B_layout, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch_size_B,
                                                  sizeof(batch_size_B)));
    CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(A_layout, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch_size_B,
                                                  sizeof(batch_size_B)));
    CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(B_layout, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &B_stride,
                                                  sizeof(B_stride)));
    CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(A_layout, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &A_stride,
                                                  sizeof(A_stride)));
    CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(C_layout, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &C_stride,
                                                  sizeof(C_stride)));
    CUBLAS_CHECK(cublasLtMatrixLayoutSetAttribute(D_layout, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &D_stride,
                                                  sizeof(D_stride)));
  }

  cublasLtMatmulPreference_t pref;
  cublasLtMatmulHeuristicResult_t heuristic;
  int returnAlgoCount = 0;
  CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
  CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_size,
                                                    sizeof(workspace_size)));
  NvtxRange range("matmul_cublaslt_lower_precision");
  CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(handle, matmulDesc, B_layout, A_layout, C_layout, D_layout, pref, 1,
                                              &heuristic, &returnAlgoCount));
  if (returnAlgoCount == 0) {
    printf("No algorithms found for matmul with shape (%d, %d, %d)\n", m, n, k);
    exit(1);
  }
  CUBLAS_CHECK(cublasLtMatmul(handle, matmulDesc, alpha, B, B_layout, A, A_layout, beta, C, C_layout, D, D_layout,
                              &heuristic.algo, workspace, workspace_size, stream));

  CUBLAS_CHECK(cublasLtMatmulDescDestroy(matmulDesc));
  CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(A_layout));
  CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(B_layout));
  CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(C_layout));
  CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(D_layout));
  CUBLAS_CHECK(cublasLtMatmulPreferenceDestroy(pref));
  CUDA_CHECK(cudaGetLastError());
}

// follow pattern from llmc and llmq of overloading the matmul function

void matmul(cublasLtHandle_t handle, const float *A, const float *B, const float *C, float *D, void *alpha, void *beta,
            void *bias, cudaStream_t stream, bool rowMajorA, bool rowMajorB, bool transA, bool transB, int m, int n,
            int k, int batch_size_A, int batch_size_B, std::byte *workspace, size_t workspace_size) {
  matmul_cublaslt<float, float>(handle, A, B, C, D, alpha, beta, bias, stream, rowMajorA, rowMajorB, transA, transB, m,
                                n, k, batch_size_A, batch_size_B, workspace, workspace_size);
}
void matmul(cublasLtHandle_t handle, const int32_t *A, const int32_t *B, const int32_t *C, int32_t *D, void *alpha,
            void *beta, void *bias, cudaStream_t stream, bool rowMajorA, bool rowMajorB, bool transA, bool transB,
            int m, int n, int k, int batch_size_A, int batch_size_B, std::byte *workspace, size_t workspace_size) {
  matmul_cublaslt<int32_t, int32_t>(handle, A, B, C, D, alpha, beta, bias, stream, rowMajorA, rowMajorB, transA, transB,
                                    m, n, k, batch_size_A, batch_size_B, workspace, workspace_size);
}

void matmul(cublasLtHandle_t handle, const __nv_bfloat16 *A, const __nv_bfloat16 *B, const __nv_bfloat16 *C,
            __nv_bfloat16 *D, void *alpha, void *beta, void *bias, cudaStream_t stream, bool rowMajorA, bool rowMajorB,
            bool transA, bool transB, int m, int n, int k, int batch_size_A, int batch_size_B, std::byte *workspace,
            size_t workspace_size) {
  matmul_cublaslt<__nv_bfloat16, __nv_bfloat16>(handle, A, B, C, D, alpha, beta, bias, stream, rowMajorA, rowMajorB,
                                                transA, transB, m, n, k, batch_size_A, batch_size_B, workspace,
                                                workspace_size);
}

// something to be careful about here - the C type and bias must always match

inline void matmul(cublasLtHandle_t handle, at::Tensor &A, at::Tensor &B, std::optional<at::Tensor> &C,
                   at::Tensor &D, void *alpha, void *beta, void *bias, cudaStream_t stream, bool rowMajorA,
                   bool rowMajorB, bool transA, bool transB, int m, int n, int k, int batch_size_A, int batch_size_B,
                   std::byte *workspace, size_t workspace_size) {
  float zero = 0.0f;
  beta = (C.has_value()) ? beta : &zero;
  if (dtype_of(A) == c10::ScalarType::Float) {
    matmul_cublaslt<float, float>(handle, A.data_ptr<float>(), B.data_ptr<float>(),
                                  C.has_value() ? C->data_ptr<float>() : nullptr, D.data_ptr<float>(), alpha, beta,
                                  bias, stream, rowMajorA, rowMajorB, transA, transB, m, n, k, batch_size_A,
                                  batch_size_B, workspace, workspace_size);
  } else if (dtype_of(A) == c10::ScalarType::BFloat16) {
    if (dtype_of(D) == c10::ScalarType::BFloat16) {
      matmul_cublaslt<__nv_bfloat16, __nv_bfloat16>(
          handle, A.data_ptr<__nv_bfloat16>(), B.data_ptr<__nv_bfloat16>(),
          C.has_value() ? C->data_ptr<__nv_bfloat16>() : nullptr, D.data_ptr<__nv_bfloat16>(), alpha, beta, bias,
          stream, rowMajorA, rowMajorB, transA, transB, m, n, k, batch_size_A, batch_size_B, workspace, workspace_size);
    } else if (dtype_of(D) == c10::ScalarType::Float) {
      matmul_cublaslt<float, __nv_bfloat16>(handle, A.data_ptr<__nv_bfloat16>(), B.data_ptr<__nv_bfloat16>(),
                                            C.has_value() ? C->data_ptr<float>() : nullptr, D.data_ptr<float>(), alpha,
                                            beta, bias, stream, rowMajorA, rowMajorB, transA, transB, m, n, k,
                                            batch_size_A, batch_size_B, workspace, workspace_size);
    }
  } else if (dtype_of(A) == c10::ScalarType::Half) {
    if (dtype_of(D) == c10::ScalarType::Half) {
      matmul_cublaslt<__half, __half>(handle, A.data_ptr<__half>(), B.data_ptr<__half>(),
                                      C.has_value() ? C->data_ptr<__half>() : nullptr, D.data_ptr<__half>(), alpha,
                                      beta, bias, stream, rowMajorA, rowMajorB, transA, transB, m, n, k, batch_size_A,
                                      batch_size_B, workspace, workspace_size);
    }
  } else if (dtype_of(D) == c10::ScalarType::Float) {
    matmul_cublaslt<float, __half>(handle, A.data_ptr<__half>(), B.data_ptr<__half>(),
                                   C.has_value() ? C->data_ptr<float>() : nullptr, D.data_ptr<float>(), alpha, beta,
                                   bias, stream, rowMajorA, rowMajorB, transA, transB, m, n, k, batch_size_A,
                                   batch_size_B, workspace, workspace_size);
  }
}

inline void quantized_matmul(cublasLtHandle_t handle, at::Tensor &A, at::Tensor &B, at::Tensor &A_scale,
                             at::Tensor &B_scale, std::optional<at::Tensor> &C, at::Tensor &D, void *alpha,
                             void *beta, void *bias, cudaStream_t stream, bool rowMajorA, bool rowMajorB, bool transA,
                             bool transB, int m, int n, int k, int batch_size_A, int batch_size_B, std::byte *workspace,
                             size_t workspace_size) {
  float zero = 0.0f;
  beta = (C.has_value()) ? beta : &zero;
  if (dtype_of(A) == c10::ScalarType::Float8_e4m3fn) {
    if (dtype_of(B) == c10::ScalarType::Float8_e4m3fn) {
      cublaslt_lower_precision<__nv_fp8_e4m3, float, __nv_bfloat16>(
          handle, A.data_ptr<__nv_fp8_e4m3>(), A_scale.data_ptr<float>(), B.data_ptr<__nv_fp8_e4m3>(),
          B_scale.data_ptr<float>(), C.has_value() ? C->data_ptr<__nv_bfloat16>() : nullptr,
          D.data_ptr<__nv_bfloat16>(), alpha, beta, bias, stream, rowMajorA, rowMajorB, transA, transB, m, n, k,
          batch_size_A, batch_size_B, workspace, workspace_size);
    }
  }
}

} // namespace cublas_matmul
} // namespace kernels
} // namespace tiny_infer
