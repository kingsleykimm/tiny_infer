#include "../qwen2c/kernels/kernel.h"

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

float err (float * exp, float * actual, int m, int n) {
    float err = 0.0f;
    for (int y = 0; y < m; ++y) {
        for (int x = 0; x < n; ++x) {
            err += std::abs(exp[y * n + x] - actual[y * n + x]);
        }
    }
    return err / (m * n);
}


void test_matmul() {
    __nv_bfloat16 * A = (__nv_bfloat16 *)malloc(1048576 * sizeof(__nv_bfloat16));
    __nv_bfloat16 * B = (__nv_bfloat16 *)malloc(524288 * sizeof(__nv_bfloat16));

    __nv_bfloat16 * C = (__nv_bfloat16 *)malloc(2097152 * sizeof(__nv_bfloat16));
    __nv_bfloat16 * D = (__nv_bfloat16 *)malloc(2097152 * sizeof(__nv_bfloat16));
    float * gt_D = (float *) malloc (2097152 * sizeof(float));
    int m = 2048;
    int n = 1024;
    int k = 512;

    // Initialize arrays A and B with random values
    for (int i = 0; i < m * k; ++i) {
        A[i] = __float2bfloat16(static_cast<float>(rand()) / RAND_MAX);
    }
    for (int i = 0; i < k * n; ++i) {
        B[i] = __float2bfloat16(static_cast<float>(rand()) / RAND_MAX);
    }

    for (int i = 0; i < m * n; ++i) {
        C[i] = __float2bfloat16(static_cast<float>(rand()) / RAND_MAX);
    }

    __nv_bfloat16 alpha = __float2bfloat16(1.0f);
    __nv_bfloat16 beta = __float2bfloat16(1.0f);

    __nv_bfloat16 * A_d = nullptr; __nv_bfloat16 *B_d = nullptr; __nv_bfloat16 * C_d = nullptr; __nv_bfloat16 * D_d = nullptr;
    CUDA_CHECK(cudaMalloc(&A_d, sizeof(__nv_bfloat16) * m * k)); CUDA_CHECK(cudaMalloc(&B_d, sizeof(__nv_bfloat16) * n * k));
    CUDA_CHECK(cudaMalloc(&C_d, sizeof(__nv_bfloat16) * m * n)); CUDA_CHECK(cudaMalloc(&D_d, sizeof(__nv_bfloat16) * m * n));
    CUDA_CHECK(cudaMemcpy(A_d, A, sizeof(__nv_bfloat16) * m * k, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(B_d, B, sizeof(__nv_bfloat16) * n * k, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(C_d, C, sizeof(__nv_bfloat16) * m * n, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(D_d, D, sizeof(__nv_bfloat16) * m * n, cudaMemcpyHostToDevice));

    cublasLtHandle_t handle;
    cublasLtCreate(&handle);
    cudaStream_t stream;
    cudaStreamCreate(&stream);
    std::byte *workspace = nullptr;
    size_t workspaceSize = 32 * 1024 * 1024;
    // std::byte * workspace = (std::byte *)malloc(workspaceSize);
    CUDA_CHECK(cudaMalloc(&workspace, workspaceSize));
    printf("Workspace size: %zu \n", workspaceSize);
    printf("Beginning matmul \n");
    matmul(handle, A_d, B_d, C_d, D_d, &alpha, &beta, nullptr, stream, true, false, 
        m, n, k, 1, 1, workspace, workspaceSize);
    CUDA_CHECK(cudaDeviceSynchronize());
    printf("Matmul completed \n");
    CUDA_CHECK(cudaMemcpy(D, D_d, sizeof(__nv_bfloat16) * m * n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(A_d));
    CUDA_CHECK(cudaFree(B_d));
    CUDA_CHECK(cudaFree(C_d));
    CUDA_CHECK(cudaFree(D_d));
    CUDA_CHECK(cudaFree(workspace));
    
    // Convert to float for CPU comparison
    float * A_float = (float *)malloc(1048576 * sizeof(float));
    float * B_float = (float *)malloc(524288 * sizeof(float));
    float * C_float = (float *)malloc(2097152 * sizeof(float));
    for (int i = 0; i < m * k; ++i) {
        A_float[i] = __bfloat162float(A[i]);
    }
    for (int i = 0; i < k * n; ++i) {
        B_float[i] = __bfloat162float(B[i]);
    }
    for (int i = 0; i < m * n; ++i) {
        C_float[i] = __bfloat162float(C[i]);
    }
    
    cpu_sgemm(A_float, B_float, C_float, gt_D, m, n, k, __bfloat162float(alpha), __bfloat162float(beta));
    printf("CPU sgemm completed \n");
    
    // Convert D to float for comparison
    float * D_float = (float *)malloc(2097152 * sizeof(float));
    for (int i = 0; i < m * n; ++i) {
        D_float[i] = __bfloat162float(D[i]);
    }
    
    printf("Error: %f \n", err(gt_D, D_float, m, n));
    

    free (A);
    free (B);
    free (C);
    free (D);
    free(gt_D);
    free(A_float);
    free(B_float);
    free(C_float);
    free(D_float);
    cublasLtDestroy(handle);
    cudaStreamDestroy(stream);
}   

int main() {

    test_matmul();

    return 0;
}
