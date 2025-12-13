#include <stdio.h>
#include <filesystem>

#include "qwen2c/model/model.h"
#include "qwen2c/utils/cuda_common.h"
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
    CUBLAS_CHECK(cublasLtHeuristicsCacheSetCapacity(heuristics_cache_capacity));
    CUDA_CHECK(cudaGetDeviceProperties(&deviceProp, 0));

    return std::make_tuple(cublaslt_workspace, handle);
}

void single_batch_inference_testing(
    std::unique_ptr<Qwen2Model> model,
    TokenizerShell& tokenizer_shell
) {
    auto [cublaslt_workspace, handle] = common_setup();

    std::string user_input = "Write an educational piece suited for college students related to the following text snippet: # What is the method used in statistical classification when dealing with multi-dimensional discrete target labels? If the training set is a set of $n$-tuples, with discrete labels, one can standardly use multinomial logistic regression (softmax), but what if the target labels are pairs of discrete values, or more generally, an $m$-tuple of discrete values? Is there any method I can use, or am I allowed to perform $m$ separate softmax regression classifications, for each target dimension? Do not just list concepts, but develop each one in detail before moving to the next, as we prioritize depth of understanding and comprehensive exploration of the subject matter over breadth. Focus on: \n - Rigor: Ensure in-depth coverage of the concepts/sections. \n - Engagement: Write with an academic, professional and engaging tone that captivates interest. \n - Application: Incorporate specific, practical examples, such as proofs in calculus or critical dates and figures in history. Do not include a title or an introduction, simply write the content without headlines and introductory phrases. Do not use images.";
    // Create a conversation with messages
    nlohmann::ordered_json conversation = {
        {{"role", "user"}, {"content", user_input}}
    };
    StreamPool streams = StreamPool(25, 1);
    std::vector<nlohmann::ordered_json> batch = {conversation};
    size_t batch_size = batch.size();
    custom::Tensor seen_tokens = custom::full({batch_size, static_cast<size_t>(model->config.vocab_size)}, false, -1);
    // tokenize=true, add_generation_prompt=true
    std::vector<std::string> templated_string = std::get<std::vector<std::string>>(apply_chat_template(tokenizer_shell, batch, streams, false, true));

    custom::Tensor tokens_tensor = std::get<custom::Tensor>(apply_chat_template(tokenizer_shell, batch, streams, true, true));
    // const std::string test_string = "Hello, how are you?";
    tokens_tensor.name = "tokens_tensor";

    // custom::Tensor logits = model->forward(
    //     tokens_tensor, handle, (std::byte *) cublaslt_workspace,
    //     cublaslt_workspace_size, nullptr);
    // printf("top k logits shape: %s\n", logits.shape_to_string().c_str());
    
    // custom::Tensor last_token_logits = logits[{0, ":", 3 }]; // shape (num_heads, head_dim)
    // test_utils::inspect_tensor(last_token_logits, 20);

    // torch::Tensor torch_logits = logits.to_torch_tensor();
    // std::tuple<torch::Tensor, torch::Tensor> top_k_logits = torch_logits.flatten().topk(20);
    // torch::Tensor values = std::get<0>(top_k_logits);
    // torch::Tensor indices = std::get<1>(top_k_logits);

    // for (int i = 0; i < 20; i++) {
    //     printf("token[%d]: %d, logit[%d]: %f\n", i, indices[i].item<int>(), i, values[i].item<float>());
    // }
    
    custom::Tensor output = model->generate(tokens_tensor, handle, (std::byte *) cublaslt_workspace,
        cublaslt_workspace_size, streams, -1, true);
    printf("output shape: %s\n", output.shape_to_string().c_str());
    custom::Tensor output_tensor = output.to(-1);
    std::vector<std::string> out_token = decode_tensor(tokenizer_shell.tokenizer, output_tensor);
    printf("out : %s \n", out_token[0].c_str());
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
    TokenizerShell tokenizer_shell = init_tokenizer(model_path);
    std::string generation_config_path;
    std::string tokenizer_config_path;
    for (const auto& entry : fs::directory_iterator(model_path)) {
        const std::string file_name = entry.path().string();
        if (file_name.find("generation_config.json") != std::string::npos) {
            generation_config_path = file_name;
        }
        else if (file_name.find("ggml.bin") != std::string::npos) {
            model = Qwen2Model::load_qwen2_model(file_name, device);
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
