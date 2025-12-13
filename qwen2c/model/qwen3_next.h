#pragma once

#include "model_common.h"


struct QuantizationConfig {
    std::string activation_scheme;
    std::string fmt;
    std::string quant_method;
    std::vector<std::string> unconverted_modules;
};


struct Qwen3NextModelConfig  {

    int bos_token_id;
    int decoder_sparse_step;
    int eos_token_id;
    int full_attention_interval;
    int head_dim;
    int hidden_size;
    int intermediate_size;
    int linear_conv_kernel_dim;
    int linear_key_head_dim;
    int linear_num_key_heads;
    int linear_num_value_heads;
    int linear_value_head_dim;
    int max_position_embeddings;
    int moe_intermediate_size;
    int num_attention_heads;
    int num_experts;
    int num_experts_per_tok;
    int num_hidden_layers;
    int num_key_value_heads;
    int rope_theta;
    float attention_dropout;
    float initializer_range;
    float partial_rotary_factor;
    float rms_norm_eps;
    float router_aux_loss_coef;
    bool norm_topk_prob;
    bool output_router_logits;
    std::optional<float> rope_scaling;

    inline std::string to_str() {
        std::ostringstream stream;
        stream << "attention_dropout " << attention_dropout << " \n";
        stream << "bos_token_id " << bos_token_id << " \n";
        stream << "decoder_sparse_step " << decoder_sparse_step << " \n";
        stream << "eos_token_id " << eos_token_id << " \n";
        stream << "full_attention_interval " << full_attention_interval << " \n";
        stream << "head_dim " << head_dim << " \n";
        stream << "hidden_size " << hidden_size << " \n";
        stream << "intermediate_size " << intermediate_size << " \n";
        stream << "linear_conv_kernel_dim " << linear_conv_kernel_dim << " \n";
        stream << "linear_key_head_dim " << linear_key_head_dim << " \n";
        stream << "linear_num_key_heads " << linear_num_key_heads << " \n";
        stream << "linear_num_value_heads " << linear_num_value_heads << " \n";
        stream << "linear_value_head_dim " << linear_value_head_dim << " \n";
        stream << "max_position_embeddings " << max_position_embeddings << " \n";
        stream << "moe_intermediate_size " << moe_intermediate_size << " \n";
        stream << "norm_topk_prob " << norm_topk_prob << " \n";
        stream << "num_attention_heads " << num_attention_heads << " \n";
        stream << "num_experts " << num_experts << " \n";
        stream << "num_experts_per_tok " << num_experts_per_tok << " \n";
        stream << "num_hidden_layers " << num_hidden_layers << " \n";
        stream << "num_key_value_heads " << num_key_value_heads << " \n";
        stream << "output_router_logits " << output_router_logits << " \n";
        stream << "partial_rotary_factor " << partial_rotary_factor << " \n";
        stream << "rms_norm_eps " << rms_norm_eps << " \n";
        stream << "rope_theta " << rope_theta << " \n";
        stream << "router_aux_loss_coef " << router_aux_loss_coef << " \n";
        return stream.str();
    }
};

class Qwen3NextModel : public Model {

    public:
        std::string model_type = "Qwen3Next";
        TensorDType dtype;
        Qwen3NextModelConfig config;
        std::vector<custom::Weight> weights;
        int device;
        custom::Tensor forward(custom::Tensor& batch, std::optional<KVCache> cache,
            cublasLtContext *handle, std::byte *workspace, size_t workspace_size,
            StreamPool& streams);
        custom::Tensor generate(custom::Tensor& batch, cublasLtContext *handle, 
            std::byte *workspace, size_t workspace_size, StreamPool& streams, int max_tokens = -1, bool use_cache= true);
        static std::unique_ptr<Qwen3NextModel> load_qwen3_next_model(const std::string& model_path, std::vector<int> devices);
        bool organized = false;
        bool interleaved = false;
        void organize_model();
        static std::unique_ptr<Qwen3NextModel> load_model(const std::string& model_path, int device);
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
            for (auto& weight : weights) {
                weight.print();
            }
        }
};
