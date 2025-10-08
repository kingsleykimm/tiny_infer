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
    float * A = (float *)malloc(1048576 * sizeof(float));
    float * B = (float *)malloc(1048576 * sizeof(float));

    float * C = (float *)malloc(4194304 * sizeof(float));
    float * D = (float *)malloc(4194304 * sizeof(float));
    float * gt_D = (float *) malloc (4194304 * sizeof(float));
    int m = 2048;
    int n = 2048;
    int k = 512;

    // Initialize arrays A and B with random values
    for (int i = 0; i < 1048576; ++i) {
        A[i] = static_cast<float>(rand()) / RAND_MAX;
        B[i] = static_cast<float>(rand()) / RAND_MAX;
    }

    for (int i = 0; i < 4194304; ++i) {
        C[i] = static_cast<float>(rand()) / RAND_MAX;
    }

    float alpha = 1.0f;
    float beta = 1.0f;

    float * A_d = nullptr; float *B_d = nullptr; float * C_d = nullptr; float * D_d = nullptr;
    CUDA_CHECK(cudaMalloc(&A_d, sizeof(float) * m * k)); CUDA_CHECK(cudaMalloc(&B_d, sizeof(float) * n * k));
    CUDA_CHECK(cudaMalloc(&C_d, sizeof(float) * m * n)); CUDA_CHECK(cudaMalloc(&D_d, sizeof(float) * m * n));
    CUDA_CHECK(cudaMemcpy(A_d, A, sizeof(float) * m * k, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(B_d, B, sizeof(float) * n * k, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(C_d, C, sizeof(float) * m * n, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(D_d, D, sizeof(float) * m * n, cudaMemcpyHostToDevice));

    cublasLtHandle_t handle;
    cublasLtCreate(&handle);
    cudaStream_t stream;
    cudaStreamCreate(&stream);
    std::byte *workspace = nullptr;
    size_t workspaceSize = 4 * 1024 * 1024;
    // std::byte * workspace = (std::byte *)malloc(workspaceSize);
    CUDA_CHECK(cudaMalloc(&workspace, workspaceSize));
    printf("Workspace size: %zu \n", workspaceSize);
    printf("Beginning matmul \n");
    matmul(handle, A_d, B_d, C_d, D_d, &alpha, &beta, nullptr, stream, false, false, 
        m, n, k, 1, workspace, workspaceSize);
    CUDA_CHECK(cudaDeviceSynchronize());
    printf("Matmul completed \n");
    CUDA_CHECK(cudaMemcpy(D, D_d, sizeof(float) * m * n, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(A_d));
    CUDA_CHECK(cudaFree(B_d));
    CUDA_CHECK(cudaFree(C_d));
    CUDA_CHECK(cudaFree(D_d));
    CUDA_CHECK(cudaFree(workspace));
    
    cpu_sgemm(A, B, C, gt_D, m, n, k, alpha, beta);
    printf("CPU sgemm completed \n");
    printf("Error: %f \n", err(gt_D, D, m, n));
    

    free (A);
    free (B);
    free (C);
    free (D);
    free(gt_D);
    cublasLtDestroy(handle);
    cudaStreamDestroy(stream);
}   

int main() {

    test_matmul();

    return 0;
}
