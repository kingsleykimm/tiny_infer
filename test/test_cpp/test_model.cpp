
#ifndef TORCH_H
#include <torch/torch.h>
#endif
#include "test_utils.h"
#include <tiny_infer/model/model.h>
#include <tiny_infer/training/tokenizer.h>
#include <tiny_infer/utils/cublas_common.h>
std::unique_ptr<Qwen2Model> test_model_loader() {

    const std::string model_path = "/u/bjb3az/qwen2.c/models/Qwen2.5-0.5B-Instruct-ggml.bin";
    const std::string gen_config_json = "/u/bjb3az/qwen2.c/models/Qwen2.5-0.5B-Instruct/generation_config.json";
    std::unique_ptr<Qwen2Model> model = Qwen2Model::load_qwen2_model(model_path, -1);
    add_generation_config(model->config, gen_config_json);
    printf("Generation config added\n");
    model->print();
    return model;
}

torch::Tensor torch_embedding_test(custom::Tensor & embedding_tensor, custom::Tensor & tokens) {
    std::vector<int64_t> embedding_shape(embedding_tensor.shape.begin(), embedding_tensor.shape.begin() + embedding_tensor.ndim);
    std::vector<int64_t> tokens_shape(tokens.shape.begin(), tokens.shape.begin() + tokens.ndim);
    at::IntArrayRef embedding_shape_ref(embedding_shape);
    at::IntArrayRef tokens_shape_ref(tokens_shape);
    torch::TensorOptions embedding_options = torch::TensorOptions().dtype(torch::kBFloat16).device(torch::kCUDA);
    torch::TensorOptions token_options = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
    printf("embedding shape: %zu, %zu\n", embedding_tensor.shape[0], embedding_tensor.shape[1]);
    printf("tokens shape: %zu, %zu\n", tokens.shape[0], tokens.shape[1]);
    torch::Tensor torch_embedding = torch::from_blob(embedding_tensor.get_data<__nv_bfloat16>(), embedding_shape_ref, embedding_options);
    torch::Tensor torch_tokens = torch::from_blob(tokens.get_data<int32_t>(), tokens_shape_ref, token_options);
    printf("tensors created\n");
    torch::Tensor torch_output = torch::embedding(torch_embedding, torch_tokens);
    printf("embedding output created\n");
    return torch_output;
}

void test_embedding() {
    const std::string model_path = "/u/bjb3az/qwen2.c/models/Qwen2.5-0.5B-Instruct/qwen2.5_0.5B_bf16-ggml.bin";
    std::unique_ptr<Qwen2Model> model = Qwen2Model::load_qwen2_model(model_path, 0);
    // model->print();


    TokenizerShell tokenizer_shell = init_tokenizer("/u/bjb3az/qwen2.c/models/Qwen2.5-0.5B-Instruct/tokenizer.json");
    printf("Tokenizer initialized\n");
    std::string text = "Hello, how are you?";
    printf("Encoding text\n");
    std::vector<int32_t> tokens = encode(tokenizer_shell.tokenizer, text);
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

void test_tokenizer() {
    TokenizerShell tokenizer_shell = init_tokenizer("/u/bjb3az/qwen2.c/models/Qwen2.5-1.5B-Instruct/tokenizer.json");
    add_tokenizer_config(tokenizer_shell, "/u/bjb3az/qwen2.c/models/Qwen2.5-1.5B-Instruct/tokenizer_config.json");
    std::string text = "Hello, how are you? What is the capital of Belarus, the Eastern European country?";
    nlohmann::ordered_json json_data1 = {
    {    {"role", "user"}, {"content", text}}
    };

    nlohmann::ordered_json json_data2 = {
        {{"role", "assistant"}, {"content", "I am fine, thank you!"}}
    };
    std::vector<nlohmann::ordered_json> chats = {json_data2, json_data1};
    StreamPool streams = StreamPool(10, 1);
    printf("Chats: %s\n", chats[0].dump().c_str());
    printf("Applying chat template\n");
    std::vector<std::string> templated_inputs = std::get<std::vector<std::string>>(apply_chat_template(tokenizer_shell, 
        chats, streams, false, true));
    for (int i = 0; i < templated_inputs.size(); i++) {
        printf("%s\n", templated_inputs[i].c_str());
    }
    printf("\n");

    custom::Tensor tokenized_inputs = std::get<custom::Tensor>(apply_chat_template(tokenizer_shell, 
        chats, streams, true, true));
    test_utils::inspect_tensor(tokenized_inputs, 72);
    // std::vector<std::string> decoded_inputs = decode_tensor(tokenizer_shell.tokenizer, tokenized_inputs);
    // for (int i = 0; i < decoded_inputs.size(); i++) {
    //     printf("%s\n", decoded_inputs[i].c_str());
    // }
    printf("\n");
}

void test_model_forward() {
    const std::string model_path = "/u/bjb3az/qwen2.c/models/Qwen2.5-1.5B-Instruct/conv_model.ggml.bin";
    const std::string gen_config_json = "/u/bjb3az/qwen2.c/models/Qwen2.5-1.5B-Instruct/generation_config.json";
    std::unique_ptr<Qwen2Model> model = Qwen2Model::load_qwen2_model(model_path, 0);
    add_generation_config(model->config, gen_config_json);
    cublasLtHandle_t handle;
    std::byte *cublaslt_workspace = nullptr;
    StreamPool streams = StreamPool(30, 1);
    CUDA_CHECK(cudaMalloc(&cublaslt_workspace, cublaslt_workspace_size));
    CUBLAS_CHECK(cublasLtCreate(&handle));
    custom::Tensor input = custom::empty({1, 512}, TensorDType::INT32, -1);
    for (int i = 0; i < 512; i++) {
        input.index_put({0, i}, i);
    }
    input = input.to(0);
    printf("Input device: %d", input.device);
    printf("forward starting \n");
    custom::Tensor output = model->forward(input, std::nullopt, handle, cublaslt_workspace, cublaslt_workspace_size, streams);
    printf("forward finished \n");
}

int main(int argc, const char ** argv) {
    test_model_forward();
}
