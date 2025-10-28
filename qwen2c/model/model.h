#ifndef QWEN2C_MODEL_H
#define QWEN2C_MODEL_H

#include <fstream>
#include <sstream>
#include <unordered_map>
#include <vector>
#include <memory>

#include "../utils/tensor.h"
#include "model_blocks.h"



class Model {
    public:
        std::string model_type;
        TensorDType dtype;
        std::vector<custom::Weight> weights;
        int device;
        virtual void print() = 0;
};


class Qwen2ModelConfig {
    // mostly copied from the huggingface config
    public:
        std::string model_type;
        int vocab_size;
        int hidden_size;
        int num_attention_heads;
        int num_key_value_heads;
        int num_hidden_layers;
        int intermediate_size;
        int max_model_length;
        int eos_token_id;
        int pad_token_id;
        int bos_token_id;

        std::string to_str () {
            std::ostringstream stream;
            stream << "vocab_size " << vocab_size << " \n";
            stream << "model_type " << model_type << " \n";
            stream << "hidden_size " << hidden_size << " \n";
            stream << "num_attention_heads " << num_attention_heads << " \n";
            stream << "num_key_value_heads " << num_key_value_heads << " \n";
            stream << "num_hidden_layers " << num_hidden_layers << " \n";
            stream << "intermediate_size " << intermediate_size << " \n";
            stream << "max_model_length " << max_model_length << " \n";
            stream << "eos_token_id " << eos_token_id << " \n";
            stream << "pad_token_id " << pad_token_id << " \n";
            stream << "bos_token_id " << bos_token_id << " \n";
            return stream.str();
        }
};
class Qwen2Model : public Model {
    public: 
        std::string model_type = "Qwen2";
        TensorDType dtype;
        Qwen2ModelConfig config;
        std::vector<custom::Weight> weights;
        int device;
        custom::Tensor forward(custom::Tensor& batch);
        void organize_model();
        void print() {
            printf("Model info for: %s, type: %s \n", model_type.c_str(), type_to_string(dtype).c_str());
            printf("Model config: %s", config.to_str().c_str());
            for (auto& weight : weights) {
                weight.print();
            }
        }
    private:
        custom::Weight embed_tokens;
        std::vector<Attention> attention_layers;
        LayerNorm model_norm;
        Linear lm_head;
    };
    


std::unique_ptr<Model> load_model(const std::string& model_path, int device);

#endif  // QWEN2C_MODEL_H
