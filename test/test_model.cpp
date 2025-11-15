
#ifndef TORCH_H
#include <torch/torch.h>
#endif
#include "test_utils.h"
#include "../qwen2c/model/model.h"
#include "../qwen2c/training/tokenizer.h"
void test_model_loader() {

    const std::string model_path = "/u/bjb3az/qwen2.c/models/Qwen2.5-0.5B-Instruct-ggml.bin";
    std::unique_ptr<Qwen2Model> model = load_qwen2_model(model_path, -1);
    model->print();
}

torch::Tensor torch_embedding_test(custom::Tensor & embedding_tensor, custom::Tensor & tokens) {
    torch::IntArrayRef embedding_shape = { static_cast<long>(embedding_tensor.shape[0]), static_cast<long>(embedding_tensor.shape[1]) };
    torch::TensorOptions embedding_options = torch::TensorOptions().dtype(torch::kBFloat16).device(torch::kCUDA);
    torch::TensorOptions token_options = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    torch::IntArrayRef tokens_shape = { static_cast<long>(tokens.shape[0]), static_cast<long>(tokens.shape[1]) };

    torch::Tensor torch_embedding = torch::from_blob(embedding_tensor.data, embedding_shape, embedding_options);
    torch::Tensor torch_tokens = torch::from_blob(tokens.data, tokens_shape, token_options);
    printf("tensors created\n");
    torch::Tensor torch_output = torch::embedding(torch_embedding, torch_tokens);
    printf("embedding output created\n");

    return torch_output;
}

void test_embedding() {
    const std::string model_path = "/u/bjb3az/qwen2.c/models/Qwen2.5-0.5B-Instruct-ggml.bin";
    std::unique_ptr<Qwen2Model> model = load_qwen2_model(model_path, 0);
    // model->print();


    std::unique_ptr<Tokenizer> tokenizer = init_tokenizer("/u/bjb3az/qwen2.c/models/Qwen2.5-0.5B-Instruct/tokenizer.json");
    printf("Tokenizer initialized\n");
    std::string text = "Hello, how are you?";
    printf("Encoding text\n");
    std::vector<int32_t> tokens = encode(tokenizer, text);
    for (int i = 0; i < tokens.size(); i++) {
        printf("%d ", tokens[i]);
    }
    printf("\n");

    custom::Tensor input = custom::empty({1, tokens.size()}, TensorDType::INT32, -1);
    memcpy(input.data, tokens.data(), tokens.size() * sizeof(int32_t));
    input.to(0);
    printf("Custom embed forward\n");
    custom::Tensor output = model->embed_tokens.forward(input);
    CUDA_CHECK(cudaDeviceSynchronize());
    printf("Torch embed forward\n");
    torch::Tensor torch_output = torch_embedding_test(model->embed_tokens.weight.storage, input);

    test_utils::check_tensor_close<__nv_bfloat16>(torch_output, output, 1e-2, 1e-2);

   
}


int main(int argc, const char ** argv) {
    test_embedding();
}
