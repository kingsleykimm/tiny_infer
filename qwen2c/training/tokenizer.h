#ifndef QWEN2C_TOKENIZER_H
#define QWEN2C_TOKENIZER_H

#include <unordered_map>
#include <string>
#include <vector>
#include "../../third_party/tokenizers-cpp/include/tokenizers_cpp.h"
#include "../utils/tensor.h"
using namespace tokenizers;
std::unique_ptr<Tokenizer> init_tokenizer( const std::string& model_path);
std::vector<int32_t> encode (std::unique_ptr<Tokenizer>& tokenizer, const std::string& text);
custom::Tensor encode_tensor(std::unique_ptr<Tokenizer>& tokenizer, const std::string& text);
std::string decode(std::unique_ptr<Tokenizer>& tokenizer, const std::vector<int32_t>& tokens);
std::vector<std::string> decode_tensor(std::unique_ptr<Tokenizer>& tokenizer, custom::Tensor& tokens);

#endif  // QWEN2C_TOKENIZER_H
