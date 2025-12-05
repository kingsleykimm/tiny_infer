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
        virtual void organize_model() = 0;
};

struct GenerationConfig {
    bool do_sample;
    std::vector<int> eos_token_id;
    float repetition_penalty;
    float temperature;
    float top_p;
    int top_k;
    std::string transformers_version;
    GenerationConfig() {};
    GenerationConfig(bool do_sample, std::vector<int> eos_token_id, float repetition_penalty, float temperature, float top_p, int top_k, std::string transformers_version) : do_sample(do_sample), eos_token_id(eos_token_id), repetition_penalty(repetition_penalty), temperature(temperature), top_p(top_p), top_k(top_k), transformers_version(transformers_version) {};
    std::string to_str() {
        std::ostringstream stream;
        stream << "do_sample " << do_sample << " \n";
        stream << "eos_token_id " << eos_token_id << " \n";
        stream << "repetition_penalty " << repetition_penalty << " \n";
        stream << "temperature " << temperature << " \n";
        stream << "top_p " << top_p << " \n";
        return stream.str();
    };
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
        int head_dim;
        float rope_theta;
        float rms_norm_eps;
        GenerationConfig generation_config;

        Qwen2ModelConfig() {};
        Qwen2ModelConfig(std::string model_type, int vocab_size, int hidden_size, 
            int num_attention_heads, int num_key_value_heads, int num_hidden_layers, int intermediate_size, 
            int max_model_length, int eos_token_id, int pad_token_id, int bos_token_id, int head_dim, 
            float rope_theta, float rms_norm_eps, GenerationConfig generation_config) : model_type(model_type), vocab_size(vocab_size), hidden_size(hidden_size), num_attention_heads(num_attention_heads), num_key_value_heads(num_key_value_heads), num_hidden_layers(num_hidden_layers), intermediate_size(intermediate_size), max_model_length(max_model_length), eos_token_id(eos_token_id), pad_token_id(pad_token_id), bos_token_id(bos_token_id), head_dim(head_dim), rope_theta(rope_theta), rms_norm_eps(rms_norm_eps), generation_config(generation_config) {};
        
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
            stream << "head_dim " << head_dim << " \n";
            stream << "rope_theta " << rope_theta << " \n";
            stream << "rms_norm_eps " << rms_norm_eps << " \n";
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
        custom::Tensor forward(custom::Tensor& batch,
            cublasLtContext *handle, std::byte *workspace, size_t workspace_size,
            cudaStream_t stream);
        custom::Tensor generate(custom::Tensor& batch, cublasLtContext *handle, 
            std::byte *workspace, size_t workspace_size, int max_tokens = -1, cudaStream_t stream = nullptr);
        bool organized = false;
        bool interleaved = false;
        void organize_model();
        void weights_print() {
            printf("Model info for: %s, type: %s \n", model_type.c_str(), type_to_string(dtype).c_str());
            printf("Model config: %s", config.to_str().c_str());
            for (auto& weight : weights) {
                weight.print();
            }
        }
        void print() {
            if (!organized) {
                throw std::runtime_error("model.h: Model must be organized before printing");
            }
            // must be done after organize_model();
            printf("Model info for: %s, type: %s \n", model_type.c_str(), type_to_string(dtype).c_str());
            printf("Model config: %s", config.to_str().c_str());
            embed_tokens.print();
            model_norm.print();
            lm_head.print();
            for (auto& attention : attention_layers) {
                attention.print();
            }
        }

        Embedding embed_tokens;
        std::vector<Attention> attention_layers;
        RMSNorm model_norm;
        Linear lm_head;
    private:
    };
    


std::unique_ptr<Qwen2Model> load_qwen2_model(const std::string& model_path, int device);

void add_generation_config(Qwen2ModelConfig& config, const std::string& generation_config_path);

#endif  // QWEN2C_MODEL_H
