#include <stdio.h>
#include <filesystem>

#include "qwen2c/model/model.h"
#include "qwen2c/training/tokenizer.h"
#include "qwen2c/utils/cublas_common.h"
#include "qwen2c/utils/tensor.h"
#include "test/test_utils.h"

namespace fs = std::filesystem;

auto common_setup() {
    cublasLtHandle_t handle;
    std::byte *cublaslt_workspace = nullptr;
    CUDA_CHECK(cudaMalloc(&cublaslt_workspace, cublaslt_workspace_size));
    CUBLAS_CHECK(cublasLtCreate(&handle));
    return std::make_tuple(cublaslt_workspace, handle);
}

void single_batch_inference_testing(
    std::unique_ptr<Qwen2Model> model,
    TokenizerShell& tokenizer_shell
) {
    auto [cublaslt_workspace, handle] = common_setup();

    // Create a conversation with messages
    nlohmann::json conversation = nlohmann::json::array({
        {{"role", "user"}, {"content", "What is the capital of France?"}}
    });
    std::vector<nlohmann::json> batch = {conversation};
    
    // tokenize=true, add_generation_prompt=true
    custom::Tensor tokens_tensor = std::get<custom::Tensor>(apply_chat_template(tokenizer_shell, batch, true, true));
    

    // const std::string test_string = "Hello, how are you?";
    tokens_tensor.name = "tokens_tensor";
    tokens_tensor = tokens_tensor.to(model->device);
    
    for (int i = 0; i < 50; i++) {
        custom::Tensor output = model->forward(tokens_tensor, handle, (std::byte *) cublaslt_workspace,
             cublaslt_workspace_size, nullptr); // output is on model device
        custom::Index index = custom::Index{0, -1};
        // test_utils::inspect_tensor(output, 20);
        custom::Tensor next_token = output[index];
        broadcast_to(next_token, tokens_tensor);
        std::vector<custom::Tensor*> tokens_tensor_list = {&tokens_tensor, &next_token};
        tokens_tensor = custom::concat(tokens_tensor_list, -1);
        int next_token_item = std::get<int>(next_token.item());
        if (next_token_item == model->config.eos_token_id) {
            break;
        }
    }
    tokens_tensor = tokens_tensor.to(-1);
    std::vector<std::string> out_token = decode_tensor(tokenizer_shell.tokenizer, tokens_tensor);
    printf("out : %s", out_token[0].c_str());
}


int main(int argc, const char ** argv) {
    printf("Beginning inference testing \n");
    std::string model_path;
    int device;
    std::string data_path;
    if (argc <= 3) {

        model_path = (std::string) argv[1];
        device = atoi(argv[2]);
    }
    else {
        model_path = (std::string) argv[1];
        device = atoi(argv[2]);
        data_path = (std::string)(argv[3]);
    }
    printf("model_path: %s\n", model_path.c_str());
    std::unique_ptr<Qwen2Model> model;
    TokenizerShell tokenizer_shell;
    std::string generation_config_path;
    for (const auto& entry : fs::directory_iterator(model_path)) {
        const std::string file_name = entry.path().string();
        if (file_name.find("generation_config.json") != std::string::npos) {
            generation_config_path = file_name;
        }
        else if (file_name.find("tokenizer.json") != std::string::npos) {
            tokenizer_shell = init_tokenizer(file_name);
        }
        else if (file_name.find("ggml.bin") != std::string::npos) {
            model = load_qwen2_model(file_name, device);
            // model->weights_print();
        }
    }


    if (model == nullptr || tokenizer_shell.tokenizer == nullptr) {
        throw std::runtime_error("Model or tokenizer not found");
    }
    add_generation_config(model->config, generation_config_path);
    
    single_batch_inference_testing(std::move(model), tokenizer_shell);
    return 0;

}
