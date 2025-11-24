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

void inference_testing(
    std::string& model_path,
    int device
) {
    printf("model_path: %s\n", model_path.c_str());
    std::unique_ptr<Qwen2Model> model;
    std::unique_ptr<Tokenizer> tokenizer;
    std::string generation_config_path;
    for (const auto& entry : fs::directory_iterator(model_path)) {
        const std::string file_name = entry.path().string();
        if (file_name.find("generation_config.json") != std::string::npos) {
            generation_config_path = file_name;
        }
        else if (file_name.find("tokenizer.json") != std::string::npos) {
            tokenizer = init_tokenizer(file_name);
        }
        else if (file_name.find("ggml.bin") != std::string::npos) {
            model = load_qwen2_model(file_name, device);
            // model->weights_print();
        }
    }


    if (model == nullptr || tokenizer == nullptr) {
        throw std::runtime_error("Model or tokenizer not found");
    }
    add_generation_config(model->config, generation_config_path);
    auto [cublaslt_workspace, handle] = common_setup();

    const std::string test_string = "<|im_start|>user\nWho are you?<|im_end|><|im_start|>assistant\n";
    // const std::string test_string = "Hello, how are you?";
    custom::Tensor tokens_tensor = encode_tensor(tokenizer, test_string);
    tokens_tensor.name = "tokens_tensor";
    tokens_tensor = tokens_tensor.to(device);
    for (int i = 0; i < 50; i++) {
        custom::Tensor output = model->forward(tokens_tensor, handle, (std::byte *) cublaslt_workspace,
             cublaslt_workspace_size, nullptr); // output is on model device
        custom::Index index = custom::Index{0, -1};
        // test_utils::inspect_tensor(output, 20);
        custom::Tensor next_token = output[index];
        broadcast_to(next_token, tokens_tensor);
        tokens_tensor = custom::concat({&tokens_tensor, &next_token}, -1);
    }
    tokens_tensor = tokens_tensor.to(-1);
    std::vector<std::string> out_token = decode_tensor(tokenizer, tokens_tensor);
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
    inference_testing(model_path, device);
    return 0;

}
