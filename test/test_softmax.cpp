#include <torch/torch.h>
#include "../qwen2c/kernels/kernel.h"
void test_softmax_2d(
) {
    torch::Tensor A = torch::rand({4, 32, 1024}, torch::TensorOptions().dtype(torch::kFloat32));
    A = torch::softmax(A, -1);
    printf("Tenspr A initialized\n");
    Tensor myT = init_Tensor({4, 32, 1024}, 2, (std::byte *)A.const_data_ptr<float>(), 0, 0, TensorDType::FP32);
    printf("Tensor myT initialized, performing softmax\n");
    softmax(myT, -1, NULL);
    printf("Softmax complete\n");

    torch::Tensor actualT = torch::from_blob(myT.get_data<float *>(), {4, 32, 1024}, torch::TensorOptions().dtype(torch::kFloat32));
    bool pass = torch::allclose(A, actualT, 1e-04, 1e-04);
    if (pass) {
        printf("test_softmax_2d passed!\n");
    }
    else {
        printf("test_softmax_2d failed!\n");
    }
}   

int main () {
    test_softmax_2d();
    return 0; 
}