
#include <memory>
#include <stdio.h>
#include <cstdlib>
#include <fstream>
#include <cstring>
#include <cassert>
#include <unordered_map>

#include "model.h"
#include "../utils/cuda_common.h"


enum GGML_type {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
};

enum model_name {
    QWEN2,
    QWEN2MOE,
    LLAMA3
};

constexpr uint GGML_MEM_ALIGN = 16;

std::unique_ptr<Qwen2Model> load_qwen2(std::ifstream &file_stream, int device) {
    // how many bytes?
    std::unique_ptr<Qwen2Model> model = std::make_unique<Qwen2Model>();
        
    int ggml_type;
    int vocab_size;
    int hidden_size;
    int num_attention_heads;
    int num_kv_heads;
    int num_hidden_layers;
    int intermediate_size;
    int seq_length;
    int eos_token_id;
    int pad_token_id;
    int bos_token_id;
    int im_end_token_id;
    file_stream.read((char *)&ggml_type, 4);
    file_stream.read((char *)&vocab_size, 4);
    file_stream.read((char *)&hidden_size, 4);
    file_stream.read((char *)&num_attention_heads, 4);
    file_stream.read((char *)&num_kv_heads, 4);
    file_stream.read((char *)&num_hidden_layers, 4);
    file_stream.read((char *)&intermediate_size, 4);
    file_stream.read((char *)&seq_length, 4);
    file_stream.read((char *)&eos_token_id, 4);
    file_stream.read((char *)&pad_token_id, 4);
    file_stream.read((char *)&bos_token_id, 4);
    file_stream.read((char *)&im_end_token_id, 4);
    
    // Assign to model.config
    model->dtype = (TensorDType) ggml_type;
    model->config.model_type = "Qwen2";
    model->config.vocab_size = vocab_size;
    model->config.hidden_size = hidden_size;
    model->config.num_attention_heads = num_attention_heads;
    model->config.num_key_value_heads = num_kv_heads;
    model->config.num_hidden_layers = num_hidden_layers;
    model->config.intermediate_size = intermediate_size;
    model->config.max_model_length = seq_length;
    model->config.eos_token_id = eos_token_id;
    model->config.pad_token_id = pad_token_id;
    model->config.bos_token_id = bos_token_id; // im_start as bos_token_id
    // im_end_token_id could be stored as needed

    
    
    int name_len;
    while (file_stream.read((char *) & name_len, 4)) {
        // reset shape
        std::string name;
        int ndim;
        std::array<int, 5> shape; // max dimension is 5
        TensorDType tensor_dtype;
        // printf("name_len: %d \n", name_len);
        name.resize(name_len);
        shape.fill(0);
        file_stream.read(&name[0], name_len);
        file_stream.read((char *)&ndim, 4);
        assert (ndim <= 5);
        for (int i = 0; i < ndim; ++i) {
            file_stream.read((char *)&shape[i], 4);
        }
        file_stream.read((char *) &tensor_dtype, 4);
        
        // create Tensor here
        Tensor weight;
        weight.dtype = tensor_dtype;
        weight.name = name;
        weight.ndim = (size_t)ndim;
        // Deep copy the shape array so that later changes to 'shape' do not affect 'weight.shape'
        for (size_t i = 0; i < shape.size(); ++i) {
            weight.shape[i] = shape[i];
        }
        size_t acc = 1;
        for (int i = ndim - 1; i >= 0; --i) {
            weight.strides[i] = acc;
            acc *= static_cast<size_t>(shape[i]);
        }
        // make sure to align first
        std::streamoff current_pos = file_stream.tellg();
        std::streamoff aligned_pos = ((current_pos + GGML_MEM_ALIGN - 1) / GGML_MEM_ALIGN) * GGML_MEM_ALIGN; // ceiling divsion
        file_stream.seekg(aligned_pos);
        size_t tensor_size = weight.nbytes();
        // printf("weight name: %s, ndim: %d, tensor_size: %zu shape: %s \n", name.c_str(), ndim, tensor_size, weight.shape_to_string().c_str());
        std::byte* check_ptr = (std::byte *) malloc(tensor_size);
        if (check_ptr == nullptr) {
            // error
            printf("Error in malloc for weight %s \n", name.c_str());
            exit(EXIT_FAILURE);
        }
        if (device == 0) {
        weight.data = check_ptr;        
        file_stream.read(reinterpret_cast<char *>(weight.data), tensor_size);
        }
        else if (device > 0) {
            void * device_ptr;
            CUDA_CHECK(cudaMalloc(&device_ptr, tensor_size));
            weight.data = (std::byte *) device_ptr;
            file_stream.read(reinterpret_cast<char *> (check_ptr), tensor_size);
            CUDA_CHECK(cudaMemcpy(weight.data, check_ptr, tensor_size, cudaMemcpyHostToDevice));
        }
        Weight model_weight = {
            name,
            std::move(weight),
        };
        model->weights.push_back(std::move(model_weight));
    }
    return model;
}

std::unique_ptr<Model> load_model(const std::string& model_path, int device) {

    std::ifstream model_file(model_path, std::ios::binary);
    if (model_file.is_open()) {
        // verify ggml magic first
        std::string magic;
        magic.resize(4);
        model_file.read(&magic[0], 4);
        if (magic != "ggml") {
            printf("Error: model_path is not a valid ggml file, use convert.py to get one");
        }

        // checking model_type / version here
        int model_type, version;
        model_file.read((char *)&model_type, 4);
        model_file.read((char *)&version, 4);
        if (model_type == 1) {
            // qwen2
            std::unique_ptr<Qwen2Model> model = load_qwen2(model_file, device);
            return model;
        }
        else if (model_type == 2) {
            // qwen2 MOE
        }
        else if (model_type == 3) {
            // Llama
        }
        else {   
        }
    }
}
