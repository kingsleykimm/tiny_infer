#include <stdio.h>
#include <filesystem>

#include "qwen2c/model/model.h"
#include "qwen2c/training/tokenizer.h"
#include "qwen2c/utils/cublas_common.h"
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
        printf("file_name: %s\n", file_name.c_str());
        if (file_name.find("generation_config.json") != std::string::npos) {
            generation_config_path = file_name;
        }
        else if (file_name.find("tokenizer.json") != std::string::npos) {
            tokenizer = init_tokenizer(file_name);
        }
        else if (file_name.find("ggml.bin") != std::string::npos) {
            printf("Loading model from %s\n", file_name.c_str());
            model = load_qwen2_model(file_name, device);
        }
    }


    if (model == nullptr || tokenizer == nullptr) {
        throw std::runtime_error("Model or tokenizer not found");
    }
    add_generation_config(model->config, generation_config_path);
    auto [cublaslt_workspace, handle] = common_setup();

    const std::string test_string = "Hello! How are you today?";
    std::vector<int32_t> tokens = encode(tokenizer, test_string);
    custom::Tensor tokens_tensor = custom::Tensor({1, tokens.size()}, tokens.data(), true, TensorDType::INT32);
    tokens_tensor = tokens_tensor.to(device);
    custom::Tensor output = model->forward(tokens_tensor, handle, (std::byte *) cublaslt_workspace, 
    cublaslt_workspace_size, nullptr);
    output = output.to(-1);
    printf("Forward pass done\n");
    test_utils::inspect_tensor(output, 10);
    std::vector<std::string> out_token = decode_tensor(tokenizer, output);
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
