#include <torch/torch.h>
#include "../qwen2c/kernels/kernel.h"
void test_softmax_2d(
) {
    torch::Tensor A = torch::rand({32, 1024}, torch::TensorOptions().dtype(torch::kFloat32));
    A = torch::softmax(A, -1);

    Tensor myT = init_Tensor({32, 1024}, 2, (std::byte *)A.const_data_ptr<float>(), 0, 0, TensorDType::FP32);
    softmax(myT, -1, NULL);

    torch::Tensor actualT = torch::from_blob(myT.get_data<float *>(), {32, 1024}, torch::TensorOptions().dtype(torch::kFloat32));
    bool pass = torch::allclose(A, actualT, 1e-04, 1e-04);
    if (pass) {
        printf("test_softmax_2d passed!");
    }
    else {
        printf("test_softmax_2d failed!");
    }
}   

int main () {
    test_softmax_2d();
    return 0;
}