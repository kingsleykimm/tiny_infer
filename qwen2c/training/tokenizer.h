#pragma once

#include <unordered_map>
#include <string>
#include <vector>
#include <nlohmann/json.hpp>
#include <minja/minja.hpp>
#include <minja/chat-template.hpp>
#include <tokenizers_cpp.h>
#include "../utils/tensor.h"

using namespace tokenizers;

struct TokenizerShell {
    std::unique_ptr<Tokenizer> tokenizer;
    std::string chat_template_str;  // Raw template string
    minja::chat_template chat_template = minja::chat_template("{{messages}}", "", "");
    int model_max_length;
    int pad_token_id;
    std::string bos_token;
    std::string eos_token;
};

TokenizerShell init_tokenizer(const std::string& model_path);
void add_tokenizer_config(TokenizerShell& tokenizer_shell, const std::string& config_path);

std::vector<int32_t> encode(std::unique_ptr<Tokenizer>& tokenizer, const std::string& text);
custom::Tensor encode_batch_tensor(TokenizerShell& tokenizer_shell, const std::vector<std::string> texts, std::string padding_side);
custom::Tensor encode_tensor(std::unique_ptr<Tokenizer>& tokenizer, const std::string& text);
std::string decode(std::unique_ptr<Tokenizer>& tokenizer, const std::vector<int32_t>& tokens);
std::vector<std::string> decode_tensor(std::unique_ptr<Tokenizer>& tokenizer, custom::Tensor& tokens);

// Applies chat template using minja
// chat is a vector of conversations, each conversation is a JSON array of {"role": ..., "content": ...}
std::variant<std::vector<std::string>, custom::Tensor> apply_chat_template(
    TokenizerShell& tokenizer_shell,
    std::vector<nlohmann::ordered_json> chat, 
    bool tokenize = false, 
    bool add_generation_prompt = false, 
    bool padding = false);
