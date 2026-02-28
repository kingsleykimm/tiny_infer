#include <tiny_infer/training/dataloader.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>

void DataLoader::load_file(std::string& data_path, int eos_token_id) {
    // The tokens are written in int

    // read header first
    int total_tokens;
    int version;
    int bytes_per_token;
    int vocab_size;
    std::ifstream file(data_path, std::ios::binary);
    if (file.is_open()) {
    printf("File opened\n");
    // Read and verify the "BIN.TOK\n" magic header
    char magic[8] = {0};
    file.read(magic, 8);
    if (strncmp(magic, "BIN.TOK\n", 8) != 0) {
        printf("Error: File does not start with BIN.TOK\\n header\n");
        return;
    }
    file.read(reinterpret_cast<char *>(&version), 4);
    file.read(reinterpret_cast<char *>(&bytes_per_token), 4);
    file.read(reinterpret_cast<char *>(&total_tokens), 4);
    file.read(reinterpret_cast<char *>(&vocab_size), 4);
    printf("Version: %d, Bytes per token: %d, Total tokens: %d, Vocab size: %d\n", version, bytes_per_token, total_tokens, vocab_size);
    file.seekg(1024); // skip to the data section
    // we need to keep track of length as well, in order to pad
    std::vector<at::Tensor> sequences = std::vector<at::Tensor>();
    std::vector<int32_t> sequence = std::vector<int32_t>();
    while (true) {
        if (file.eof()) break;
        int32_t token;
        file.read(reinterpret_cast<char *>(&token), 4);
        sequence.push_back(token);
        // printf("Token: %d, \n", token);
        if (token == eos_token_id) {
            printf("EOS token found\n");
            auto opts = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCPU);
            at::Tensor input_ids = torch::from_blob(
                sequence.data(),
                {static_cast<int64_t>(sequence.size())},
                opts
            ).clone();
            this->sequences.push_back(std::move(input_ids));
            sequence.clear();
        }
    }
    }
    else {
        printf("File not opened\n");
    }
}

void DataLoader::shuffle(std::mt19937 seed) {
    std::shuffle(this->sequences.begin(), this->sequences.end(), seed);
}

at::Tensor DataLoader::load_batch(int batch_size, bool move_to_device) {
    // return concatenated tensor with shape (batch_size, sequence_length)
    // pad with 0 to max_length for current batch_size
    at::Tensor batch;
    int max_length = 0;
    for (int i = this->iter_index; i < std::min(this->iter_index + batch_size, (int)this->sequences.size()); ++i) {
        max_length = std::max(max_length, static_cast<int>(this->sequences[i].numel()));
    }
    return at::Tensor();
}
