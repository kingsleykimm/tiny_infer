#include <tiny_infer/training/tokenizer.h>
#include <tiny_infer/model/qwen2.h>
#include <filesystem>
#include <fstream>
#include <iostream>

namespace fs = std::filesystem;

using json = nlohmann::ordered_json;
std::string load_bytes_from_file(const std::string& model_path) {
    std::ifstream fs(model_path, std::ios::in | std::ios::binary);

    if (fs.fail()) {
        std::cout << "error opening tokenizers path: " << model_path << std::endl;
    }
    std::string data;
    fs.seekg(0, std::ios::end);
    size_t size = static_cast<size_t>(fs.tellg());
    printf("File size: %zu\n", size);
    fs.seekg(0, std::ios::beg);
    data.resize(size);
    fs.read(data.data(), size);
    return data;
}

TokenizerShell init_tokenizer(const std::string& model_path) {
    std::string tokenizer_config_path;
    std::string json_file_path;
    for (const auto& entry : fs::directory_iterator(model_path)) {
        const std::string file_name = entry.path().string();
        if (file_name.find("tokenizer_config.json") != std::string::npos) {
            tokenizer_config_path = file_name;
        }
        else if (file_name.find("tokenizer.json") != std::string::npos) {
            json_file_path = file_name;
        }
    }

    auto blob = load_bytes_from_file(json_file_path);
    auto tok = Tokenizer::FromBlobJSON(blob);
    TokenizerShell tokenizer_shell = {
        .tokenizer = std::move(tok),
        .chat_template_str = "",
        .chat_template = minja::chat_template("{{messages}}", "", ""),
        .model_max_length = 0,
        .pad_token_id = 0,
        .bos_token = "",
        .eos_token = "",
    };
    add_tokenizer_config(tokenizer_shell, tokenizer_config_path);
    return tokenizer_shell;
}

void add_tokenizer_config(TokenizerShell& tokenizer_shell, const std::string& config_path) {
    auto blob = load_bytes_from_file(config_path);
    nlohmann::json config = nlohmann::json::parse(blob);
    if (config.contains("bos_token")) {
        if (!config["bos_token"].is_null()) {
            tokenizer_shell.bos_token = config["bos_token"].get<std::string>();
        }
    }
    if (config.contains("eos_token")) {
        if (!config["eos_token"].is_null()) {
            tokenizer_shell.eos_token = config["eos_token"].get<std::string>();
        }
    }
    if (config.contains("chat_template")) {
        if (!config["chat_template"].is_null()) {
            tokenizer_shell.chat_template_str = config["chat_template"].get<std::string>();
        }
        // Parse the template with minja
        tokenizer_shell.chat_template = minja::chat_template(tokenizer_shell.chat_template_str, tokenizer_shell.bos_token, tokenizer_shell.eos_token);
    }
    
    if (config.contains("pad_token")) {
        if (!config["pad_token"].is_null()) {
            std::string pad_token = config["pad_token"].get<std::string>();
            tokenizer_shell.pad_token_id = tokenizer_shell.tokenizer->TokenToId(pad_token);
        }
    }

    if (config.contains("model_max_length")) {
        if (!config["model_max_length"].is_null()) {
            tokenizer_shell.model_max_length = config["model_max_length"].get<int>();
        }
    }
    
    HOST_ASSERT(tokenizer_shell.pad_token_id != -1, "tokenizer.cpp: Pad token not found in tokenizer");
}

std::vector<int32_t> encode(std::unique_ptr<Tokenizer>& tokenizer, const std::string& text) {
    return tokenizer->Encode(text);
}

at::Tensor encode_batch_tensor(TokenizerShell& tokenizer_shell, const std::vector<std::string> texts, std::string padding_side, StreamPool& streams) {
    std::vector<at::Tensor> tokens_list;
    std::vector<at::Tensor*> tokens_list_ptr;
    for (size_t i = 0; i < texts.size(); i++) {
        tokens_list.push_back(std::move(at::Tensor(encode_tensor(tokenizer_shell.tokenizer, texts[i]))));
    }
    for (size_t i = 0; i < tokens_list.size(); i++) {
        tokens_list_ptr.push_back(&tokens_list[i]);
    }
    return custom::pad_sequence(tokens_list_ptr, true, 
        tokenizer_shell.pad_token_id, padding_side, streams);
}

// this always assume on CPU, since we are taking in std::string
at::Tensor encode_tensor(std::unique_ptr<Tokenizer>& tokenizer, const std::string& text) {
    std::vector<int32_t> tokens = encode(tokenizer, text);
    auto opts = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCPU);
    return torch::from_blob(tokens.data(), {static_cast<int64_t>(tokens.size())}, opts).clone();
}

std::string decode(std::unique_ptr<Tokenizer>& tokenizer, const std::vector<int32_t>& tokens) {
    return tokenizer->Decode(tokens);
}

std::vector<std::string> decode_tensor(std::unique_ptr<Tokenizer>& tokenizer, at::Tensor& tokens) {
    auto cpu_tokens = tokens.to(torch::kCPU).contiguous();
    HOST_ASSERT(dtype_of(cpu_tokens) == c10::ScalarType::Int, "decode_tensor expects INT32 tokens");

    int batch_size = 1;
    int64_t batch_stride = cpu_tokens.size(0);
    if (cpu_tokens.dim() == 2) {
        batch_size = static_cast<int>(cpu_tokens.size(0));
        batch_stride = cpu_tokens.size(1);
    } else {
        HOST_ASSERT(cpu_tokens.dim() == 1, "decode_tensor expects 1D or 2D tokens");
    }

    const int32_t* tokens_ptr = cpu_tokens.data_ptr<int32_t>();
    std::vector<int32_t> tokens_data(tokens_ptr, tokens_ptr + cpu_tokens.numel());
    std::vector<std::string> out_tokens;
    for (int batch_ind = 0; batch_ind < batch_size; batch_ind++) {        
        std::vector<int32_t> batch_slice = std::vector<int32_t>(
            tokens_data.begin() + batch_stride * batch_ind,
            tokens_data.begin() + (batch_ind + 1) * batch_stride
        );
        out_tokens.push_back(tokenizer->Decode(batch_slice));
    }
    return out_tokens;
}

std::variant<std::vector<std::string>, at::Tensor> apply_chat_template(
    TokenizerShell& tokenizer_shell,
    std::vector<nlohmann::ordered_json> chat, 
    StreamPool& streams,
    bool tokenize, 
    bool add_generation_prompt, 
    bool padding
) {
    std::vector<std::string> templated_inputs;
    for (size_t i = 0; i < chat.size(); i++) {
        // Build the context for minja

        minja::chat_template_inputs inputs = {
            .messages = chat[i],
            .add_generation_prompt = add_generation_prompt,
        };
        templated_inputs.push_back(tokenizer_shell.chat_template.apply(
            inputs
        ));
    }
    if (tokenize) {
        at::Tensor tokens = encode_batch_tensor(tokenizer_shell, templated_inputs, "right", streams);
        return tokens;
    }
    else {
        return templated_inputs;
    }
}
