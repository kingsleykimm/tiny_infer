#include "tokenizer.h"
#include <iostream>
#include <fstream>
#include <memory>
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

std::unique_ptr<Tokenizer> init_tokenizer( const std::string& model_path)  {
    auto blob = load_bytes_from_file(model_path);
    auto tok = Tokenizer::FromBlobJSON(blob);
    return tok;
}   

std::vector<int32_t> encode (std::unique_ptr<Tokenizer>& tokenizer, const std::string& text) {
    return tokenizer->Encode(text);
}

// this always assume on CPU, since we are taking in std::string
custom::Tensor encode_tensor(std::unique_ptr<Tokenizer>& tokenizer, const std::string& text) {
    std::vector<int32_t> tokens = encode(tokenizer, text);
    return custom::Tensor({1, tokens.size()}, tokens.data(), true, TensorDType::INT32);
}

std::string decode(std::unique_ptr<Tokenizer>& tokenizer, const std::vector<int32_t>& tokens) {
    return tokenizer->Decode(tokens);
}

std::vector<std::string> decode_tensor(std::unique_ptr<Tokenizer>& tokenizer, custom::Tensor& tokens) {
    std::array<size_t, 5> tokens_shape = tokens.shape;
    int batch_size = tokens.shape[0];
    size_t batch_stride = tokens.strides[0];
    std::vector<int32_t> tokens_data = std::vector<int32_t>(tokens.get_data<int32_t>() ,
        tokens.get_data<int32_t>() + tokens.nelem());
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



