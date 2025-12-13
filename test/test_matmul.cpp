
#include <c10/core/ScalarType.h>
#include <c10/core/TensorOptions.h>
#include <qwen2c/model/model_blocks.h>
#include "test_utils.h"
#include "../qwen2c/utils/cublas_common.h"

void print_matrix(const float* matrix, int rows, int cols) {
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            printf("%8.4f ", matrix[i * cols + j]);
        }
        printf("\n");
    }
}

void cpu_sgemm(float * A, float * B, float * C, float * D, int m, int n, int k, float alpha, float beta) {
    for (int y = 0; y < m; ++y) {
        for (int x = 0; x < n; x++) {
            float val = 0.0f;
            for (int z = 0; z < k; ++z) {
                val += A[y * k + z] * B[z * n + x];
            }
            D[y * n + x] = val * alpha + beta * C[y * n + x];
        }
    }
}
void cpu_sgemm(__nv_bfloat16 * A, __nv_bfloat16 * B, __nv_bfloat16 * C, __nv_bfloat16 * D, int m, int n, int k, __nv_bfloat16 alpha, __nv_bfloat16 beta) {
    for (int y = 0; y < m; ++y) {
        for (int x = 0; x < n; x++) {
            __nv_bfloat16 val = 0.0f;
            for (int z = 0; z < k; ++z) {
                val += A[y * k + z] * B[z * n + x];
            }
            D[y * n + x] = val * alpha + beta * C[y * n + x];
        }
    }
}

float err (float * exp, float * actual, int m, int n) {
    float err = 0.0f;
    for (int y = 0; y < m; ++y) {
        for (int x = 0; x < n; ++x) {
            err += std::abs(exp[y * n + x] - actual[y * n + x]);
        }
    }
    return err / (m * n);
}
float err (__nv_bfloat16 * exp, __nv_bfloat16 * actual, int m, int n) {
    __nv_bfloat16 err = 0.0f;
    for (int y = 0; y < m; ++y) {
        for (int x = 0; x < n; ++x) {
            err += __habs(exp[y * n + x] - actual[y * n + x]);
        }
    }

    return __bfloat162float(err) / (m * n);
}


void test_linear_residual_bf16(const std::vector<int64_t>& shape) {
    int64_t bs = shape[0];
    int64_t m = shape[1];
    int64_t n = shape[2];
    int64_t k = shape[3];
    std::vector<int64_t> a_shape = {bs, m, k};
    std::vector<int64_t> b_shape = {n, k};
    std::vector<int64_t> residual_shape = {bs, m, n};
    at::IntArrayRef a_shape_ref(a_shape);
    at::IntArrayRef b_shape_ref(b_shape);
    torch::TensorOptions options = torch::TensorOptions().dtype(torch::kBFloat16).device(torch::kCUDA);
    torch::Tensor input = torch::normal(0, 1, a_shape_ref, std::nullopt, options);
    torch::Tensor weight = torch::normal(0, 1, b_shape_ref, std::nullopt, options);
    torch::Tensor residual = torch::normal(0, 1, residual_shape, std::nullopt, options);
    torch::Tensor output = torch::linear(input, weight);
    output += residual;
    custom::Tensor input_tensor = custom::from_torch_tensor(input);
    custom::Tensor weight_tensor = custom::from_torch_tensor(weight);
    std::optional<custom::Tensor> residual_tensor = std::make_optional<custom::Tensor>(custom::from_torch_tensor(residual));
    custom::Tensor output_tensor = custom::empty({static_cast<size_t>(bs), static_cast<size_t>(m), static_cast<size_t>(n)}, TensorDType::BF16, 0);
    Linear linear_block(weight_tensor);
    cublasLtHandle_t handle;
    cublasLtCreate(&handle);
    std::byte *workspace = nullptr;
    size_t workspaceSize = 32 * 1024 * 1024;
    CUDA_CHECK(cudaMalloc(&workspace, workspaceSize));
    output_tensor = linear_block.forward(input_tensor, residual_tensor, handle, workspace, workspaceSize, nullptr);
    printf("finished with matmul \n");
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaFree(workspace));
    cublasLtDestroy(handle);
    test_utils::check_tensor_close<__nv_bfloat16>(output, output_tensor, 1e-2, 1e-2);
}

void test_linear_bias_bf16(const std::vector<int64_t>& shape) {
    int64_t bs = shape[0];
    int64_t m = shape[1];
    int64_t n = shape[2];
    int64_t k = shape[3];
    std::vector<int64_t> a_shape = {bs, m, k};
    std::vector<int64_t> b_shape = {n, k};
    std::vector<int64_t> bias_shape = {n};
    at::IntArrayRef a_shape_ref(a_shape);
    at::IntArrayRef b_shape_ref(b_shape);
    at::IntArrayRef bias_shape_ref(bias_shape);
    torch::TensorOptions options = torch::TensorOptions().dtype(torch::kBFloat16).device(torch::kCUDA);
    torch::Tensor input = torch::normal(0, 1, a_shape_ref, std::nullopt, options);
    torch::Tensor weight = torch::normal(0, 1, b_shape_ref, std::nullopt, options);
    torch::Tensor bias = torch::normal(0, 1, bias_shape_ref, std::nullopt, options.dtype(torch::kFloat32));
    torch::Tensor output = torch::linear(input, weight);
    output += bias.broadcast_to(output.sizes());
    custom::Tensor input_tensor = custom::from_torch_tensor(input);

    custom::Tensor weight_tensor = custom::from_torch_tensor(weight);
    custom::Tensor bias_tensor = custom::from_torch_tensor(bias);
    custom::Tensor output_tensor = custom::empty({static_cast<size_t>(bs), static_cast<size_t>(m), static_cast<size_t>(n)}, TensorDType::BF16, 0);
    Linear linear_block(weight_tensor, bias_tensor);
    cublasLtHandle_t handle;
    cublasLtCreate(&handle);
    std::byte *workspace = nullptr;
    size_t workspaceSize = 32 * 1024 * 1024;
    CUDA_CHECK(cudaMalloc(&workspace, workspaceSize));
    printf("Workspace size: %zu \n", workspaceSize);
    printf("Beginning matmul \n");
    output_tensor = linear_block.forward(input_tensor, handle, workspace, workspaceSize, nullptr);
    printf("finished with matmul \n");
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaFree(workspace));
    cublasLtDestroy(handle);
    test_utils::check_tensor_close<__nv_bfloat16>(output, output_tensor, 1e-2, 1e-2);
}

void test_linear_bf16() {
    std::vector<std::vector<int64_t>> mnk_shapes = {

        {1, 1024, 512, 64},
        {2, 42, 896, 896},
        {4, 923, 896, 4864}
    };
    for (const auto &shape : mnk_shapes) {
        test_linear_residual_bf16(shape);
        test_linear_bias_bf16(shape);
        }
    
}

// void test_matmul() {
//     __nv_bfloat16 * A = (__nv_bfloat16 *)malloc(1048576 * sizeof(__nv_bfloat16));
//     __nv_bfloat16 * B = (__nv_bfloat16 *)malloc(524288 * sizeof(__nv_bfloat16));

//     __nv_bfloat16 * C = (__nv_bfloat16 *)malloc(2097152 * sizeof(__nv_bfloat16));
//     __nv_bfloat16 * D = (__nv_bfloat16 *)malloc(2097152 * sizeof(__nv_bfloat16));
//     __nv_bfloat16 * gt_D = (__nv_bfloat16 *) malloc (2097152 * sizeof(__nv_bfloat16));
//     int m = 2048;
//     int n = 1024;
//     int k = 512;

//     // Initialize arrays A and B with random values
//     for (int i = 0; i < m * k; ++i) {
//         A[i] = __float2bfloat16(static_cast<float>(rand()) / RAND_MAX);
//     }
//     for (int i = 0; i < k * n; ++i) {
//         B[i] = __float2bfloat16(static_cast<float>(rand()) / RAND_MAX);
//     }

//     for (int i = 0; i < m * n; ++i) {
//         C[i] = __float2bfloat16(static_cast<float>(rand()) / RAND_MAX);
//     }

//     __nv_bfloat16 alpha = __float2bfloat16(1.0f);
//     __nv_bfloat16 beta = __float2bfloat16(1.0f);

//     __nv_bfloat16 * A_d = nullptr; __nv_bfloat16 *B_d = nullptr; __nv_bfloat16 * C_d = nullptr; __nv_bfloat16 * D_d = nullptr;
//     CUDA_CHECK(cudaMalloc(&A_d, sizeof(__nv_bfloat16) * m * k)); CUDA_CHECK(cudaMalloc(&B_d, sizeof(__nv_bfloat16) * n * k));
//     CUDA_CHECK(cudaMalloc(&C_d, sizeof(__nv_bfloat16) * m * n)); CUDA_CHECK(cudaMalloc(&D_d, sizeof(__nv_bfloat16) * m * n));
//     CUDA_CHECK(cudaMemcpy(A_d, A, sizeof(__nv_bfloat16) * m * k, cudaMemcpyHostToDevice));
//     CUDA_CHECK(cudaMemcpy(B_d, B, sizeof(__nv_bfloat16) * n * k, cudaMemcpyHostToDevice));
//     CUDA_CHECK(cudaMemcpy(C_d, C, sizeof(__nv_bfloat16) * m * n, cudaMemcpyHostToDevice));
//     CUDA_CHECK(cudaMemcpy(D_d, D, sizeof(__nv_bfloat16) * m * n, cudaMemcpyHostToDevice));

//     cublasLtHandle_t handle;
//     cublasLtCreate(&handle);
//     cudaStream_t stream;
//     cudaStreamCreate(&stream);
//     std::byte *workspace = nullptr;
//     size_t workspaceSize = 32 * 1024 * 1024;
//     // std::byte * workspace = (std::byte *)malloc(workspaceSize);
//     CUDA_CHECK(cudaMalloc(&workspace, workspaceSize));
//     printf("Workspace size: %zu \n", workspaceSize);
//     printf("Beginning matmul \n");
//     matmul(handle, A_d, B_d, C_d, D_d, &alpha, &beta, nullptr, stream, true, false, 
//         false, false, m, n, k, 1, 1, workspace, workspaceSize);
//     CUDA_CHECK(cudaDeviceSynchronize());
//     printf("Matmul completed \n");
//     CUDA_CHECK(cudaMemcpy(D, D_d, sizeof(__nv_bfloat16) * m * n, cudaMemcpyDeviceToHost));
//     CUDA_CHECK(cudaFree(A_d));
//     CUDA_CHECK(cudaFree(B_d));
//     CUDA_CHECK(cudaFree(C_d));
//     CUDA_CHECK(cudaFree(D_d));
//     CUDA_CHECK(cudaFree(workspace));
    
//     // Convert to float for CPU comparison
//     // float * A_float = (float *)malloc(1048576 * sizeof(float));
//     // float * B_float = (float *)malloc(524288 * sizeof(float));
//     // float * C_float = (float *)malloc(2097152 * sizeof(float));
//     // for (int i = 0; i < m * k; ++i) {
//     //     A_float[i] = __bfloat162float(A[i]);
//     // }
//     // for (int i = 0; i < k * n; ++i) {
//     //     B_float[i] = __bfloat162float(B[i]);
//     // }
//     // for (int i = 0; i < m * n; ++i) {
//     //     C_float[i] = __bfloat162float(C[i]);
//     // }
    
//     cpu_sgemm(A, B, C, gt_D, m, n, k, alpha, beta);
//     printf("CPU sgemm completed \n");
    
//     // Convert D to float for comparison
//     float * D_float = (float *)malloc(2097152 * sizeof(float));
//     for (int i = 0; i < m * n; ++i) {
//         D_float[i] = __bfloat162float(D[i]);
//     }
    
//     printf("Error: %f \n", err(gt_D, D, m, n));
    
//     free (A);
//     free (B);
//     free (C);
//     free (D);
//     free(gt_D);
//     cublasLtDestroy(handle);
//     cudaStreamDestroy(stream);
// }   

int main() {

    // test_matmul();
    test_linear_bf16();
    return 0;
}
