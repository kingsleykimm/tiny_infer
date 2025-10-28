#ifndef QWEN2C_DATALOADER_H
#define QWEN2C_DATALOADER_H

#include <fstream>
#include <random>
#include <vector>
#include "../utils/tensor.h"

class DataLoader {
    public :
        std::string data_path;
        std::vector<custom::Tensor> sequences;
        int seed;
        int iter_index = 0;
        // load_batch will iterate to the next batch in the dataloader and return a tensor
        void load_file(std::string& data_path, int eos_token_id);
        void shuffle(std::mt19937 seed);
        custom::Tensor load_batch(int batch_size, bool move_to_device);
        
};

#endif  // QWEN2C_DATALOADER_H
