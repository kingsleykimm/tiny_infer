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

std::string decode(std::unique_ptr<Tokenizer>& tokenizer, const std::vector<int32_t>& tokens) {
    return tokenizer->Decode(tokens);
}




