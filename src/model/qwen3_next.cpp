#include <tiny_infer/model/qwen3_next.h>
#include <fstream>
#include <filesystem>
#include <nlohmann/json.hpp>

namespace fs = std::filesystem;


inline void parse_config(nlohmann::json& config_json, Qwen3NextModelConfig& config) {
    if (!config_json["bos_token_id"].is_null()) {
        config.bos_token_id = config_json["bos_token_id"].get<int>();
    }
    if (!config_json["decoder_sparse_step"].is_null()) {
        config.decoder_sparse_step = config_json["decoder_sparse_step"].get<int>();
    }
    if (!config_json["eos_token_id"].is_null()) {
        config.eos_token_id = config_json["eos_token_id"].get<int>();
    }
    if (!config_json["full_attention_interval"].is_null()) {
        config.full_attention_interval = config_json["full_attention_interval"].get<int>();
    }
    if (!config_json["head_dim"].is_null()) {
        config.head_dim = config_json["head_dim"].get<int>();
    }
    if (!config_json["hidden_size"].is_null()) {
        config.hidden_size = config_json["hidden_size"].get<int>();
    }
    if (!config_json["intermediate_size"].is_null()) {
        config.intermediate_size = config_json["intermediate_size"].get<int>();
    }
    if (!config_json["linear_conv_kernel_dim"].is_null()) {
        config.linear_conv_kernel_dim = config_json["linear_conv_kernel_dim"].get<int>();
    }
    if (!config_json["linear_key_head_dim"].is_null()) {
        config.linear_key_head_dim = config_json["linear_key_head_dim"].get<int>();
    }
    if (!config_json["linear_num_key_heads"].is_null()) {
        config.linear_num_key_heads = config_json["linear_num_key_heads"].get<int>();
    }
    if (!config_json["linear_num_value_heads"].is_null()) {
        config.linear_num_value_heads = config_json["linear_num_value_heads"].get<int>();
    }
    if (!config_json["linear_value_head_dim"].is_null()) {
        config.linear_value_head_dim = config_json["linear_value_head_dim"].get<int>();
    }
    if (!config_json["max_position_embeddings"].is_null()) {
        config.max_position_embeddings = config_json["max_position_embeddings"].get<int>();
    }
    if (!config_json["moe_intermediate_size"].is_null()) {
        config.moe_intermediate_size = config_json["moe_intermediate_size"].get<int>();
    }
    if (!config_json["num_attention_heads"].is_null()) {
        config.num_attention_heads = config_json["num_attention_heads"].get<int>();
    }
    if (!config_json["num_experts"].is_null()) {
        config.num_experts = config_json["num_experts"].get<int>();
    }
    if (!config_json["num_experts_per_tok"].is_null()) {
        config.num_experts_per_tok = config_json["num_experts_per_tok"].get<int>();
    }
    if (!config_json["num_hidden_layers"].is_null()) {
        config.num_hidden_layers = config_json["num_hidden_layers"].get<int>();
    }
    if (!config_json["num_key_value_heads"].is_null()) {
        config.num_key_value_heads = config_json["num_key_value_heads"].get<int>();
    }
    if (!config_json["rope_theta"].is_null()) {
        config.rope_theta = config_json["rope_theta"].get<float>();
    }
    if (!config_json["attention_dropout"].is_null()) {
        config.attention_dropout = config_json["attention_dropout"].get<float>();
    }
    if (!config_json["initializer_range"].is_null()) {
        config.initializer_range = config_json["initializer_range"].get<float>();
    }
    if (!config_json["partial_rotary_factor"].is_null()) {
        config.partial_rotary_factor = config_json["partial_rotary_factor"].get<float>();
    }
    if (!config_json["rms_norm_eps"].is_null()) {
        config.rms_norm_eps = config_json["rms_norm_eps"].get<float>();
    }
    if (!config_json["router_aux_loss_coef"].is_null()) {
        config.router_aux_loss_coef = config_json["router_aux_loss_coef"].get<float>();
    }
    if (!config_json["norm_topk_prob"].is_null()) {
        config.norm_topk_prob = config_json["norm_topk_prob"].get<bool>();
    }
    if (!config_json["output_router_logits"].is_null()) {
        config.output_router_logits = config_json["output_router_logits"].get<bool>();
    }
    if (!config_json["rope_scaling"].is_null()) {
        config.rope_scaling = config_json["rope_scaling"].get<float>();
    }
    else {
        config.rope_scaling = std::nullopt;
    }
}


std::unique_ptr<Qwen3NextModel> Qwen3NextModel::load_qwen3_next_model(const std::string& model_path, std::vector<int> devices) {

    std::unique_ptr<Qwen3NextModel> model;
    std::string bin_path;
    std::string config_path; // we need to load in the config first in order to allocate enough space
    for (const auto& entry : fs::directory_iterator(model_path)) {
        std::string file_name = entry.path().filename().string();
        if (file_name == "config.json") {
            auto blob = load_string_from_file(file_name);
            nlohmann::json config = nlohmann::json::parse(blob);
            parse_config(config, model->config);
        }
        else if (file_name.find("ggml.bin") != std::string::npos) {
            bin_path = file_name;
        }
    }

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
            std::unique_ptr<Qwen3NextModel> model = Qwen3NextModel::load_model(model_path, devices);
            return std::move(model);
        }
        else {
            printf("Error: model_type is not valid, use convert.py to get a valid model");
            exit(EXIT_FAILURE);
        }
    }
    else {
        HOST_ERROR("Model file refused to open");
    }
    return nullptr;
}

std::unique_ptr<Qwen3NextModel> Qwen3NextModel::load_model(const std::string& model_path, std::vector<int> devices) {
    std::unique_ptr<Qwen3NextModel> model = std::make_unique<Qwen3NextModel>();


}