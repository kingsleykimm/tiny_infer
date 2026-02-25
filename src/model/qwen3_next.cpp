#include <tiny_infer/model/qwen3_next.h>
#include <fstream>
#include <filesystem>
#include <nlohmann/json.hpp>
#include <tiny_infer/utils/device.hpp>
#include <tiny_infer/kernels_api.h>
#include <tiny_infer/model/layers/gated_delta_net.h>
#include <tiny_infer/jit/utils/common.hpp>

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

struct Qwen3NextGDNParams {
    custom::Tensor input;
    custom::Tensor cu_seqlens;
    const Qwen3NextDynamicCache dynamic_cache;
    GenerationConfig generation_config;
    int num_actual_tokens;
    int num_accepted_tokens;

    
};


custom::Tensor Qwen3NextGatedDeltaNet::forward(
    custom::Tensor& input,
    const Qwen3NextDynamicCache& dynamic_cache,
    std::optional<custom::Tensor> & cu_seqlens, // has to be a device pointer
    std::optional<custom::Tensor> & chunk_indices,
    std::optional<custom::Tensor> & cu_chunks,
    std::optional<custom::Tensor> & num_accepted_tokens,
    StreamPool& streams) {
        int batch_size = input.shape[0];
    int seq_len = input.shape[1];
    cudaStream_t stream_0;
    streams.fetchStream(stream_0);


    
    auto& cache_layer =  dynamic_cache.linear_attention_layers[this->layer_idx];
    // check is decode or not
    const bool& is_varlen = input.ndim == 2;
    
    HOST_ASSERT(is_varlen && cu_seqlens->shape[0] > 0, "cu_seqlens must be a 1D tensor for varlen inputs");

    // perform linear passes first
    cudaStream_t qkvz_linear_stream;
    cudaStream_t ba_linear_stream;

    streams.fetchStream(qkvz_linear_stream);
    streams.fetchStream(ba_linear_stream);
    auto workspace = cublas_holder->cublas_workspace;
    auto workspace_size = cublas_holder->workspace_size;
    custom::Tensor qkvz = this->qkvz_proj.forward(input, *cublas_holder->handle_ptr, (std::byte *) workspace, workspace_size, qkvz_linear_stream);
    custom::Tensor ba = this->ba_proj.forward(input, *cublas_holder->handle_ptr, (std::byte *) workspace, workspace_size, ba_linear_stream);


    /* qkvz is of shape (..., num_k_heads * k_head_dim * 2 + num_v_heaads * v_head_dim)
    ba is of shape (..., num_v_heads)
    we reshape qkvz into (..., num_k_heads // self.tp_size, (k_head_dim +  k_head_dim + v_head_dim * 2) * group_size)
    we reshape ba into (..., self.num_k_heads // tp_size, 2 * group_size), where group_size = num_v_heads // num_k_heads
    then we split qkvz into:
        query : (..., num_k_heads // self.tp_size, k_head_dim),
        key : (..., num_k_heads // self.tp_size, k_head_dim),
        value : (..., num_k_heads, self.group_size * v_head_dim),
        z_gate : (..., num_v_heads // self.tp_size, self.group_size * v_head_dim),
    and ba into:
        b : (..., self.num_k_heads, self.group_size),
        a : (..., self.num_k_heads, self.group_size))
    */
    std::vector<size_t> new_qkvz_shape = qkvz.sizes();
    new_qkvz_shape.pop_back();
    new_qkvz_shape.push_back(this->num_k_heads);
    new_qkvz_shape.push_back(2 * this->k_head_dim + 2 * this->v_head_dim * this->group_size);

    std::vector<size_t> split_qkvz_shape = {
        this->k_head_dim,
        this->k_head_dim,
        this->v_head_dim * this->group_size,
        this->v_head_dim * this->group_size,
    };

    std::vector<size_t> split_ba_shape = {
        this->group_size,
        this->group_size,
    };

    std::vector<size_t> new_ba_shape = ba.sizes();
    new_ba_shape.pop_back();
    new_ba_shape.push_back(this->num_k_heads);
    new_ba_shape.push_back(2 * this->group_size);


    std::vector<custom::Tensor> qkvz_splits = custom::split(qkvz, split_qkvz_shape, is_varlen ? 2 : 3, stream_0);
    std::vector<custom::Tensor> ba_splits = custom::split(ba, split_ba_shape, is_varlen ? 2 : 3, stream_0);

    custom::Tensor &query = qkvz_splits[0];
    custom::Tensor& key = qkvz_splits[1];
    custom::Tensor& value = qkvz_splits[2];
    custom::Tensor& z_gate = qkvz_splits[3];

    custom::Tensor &b  = ba_splits[0];
    custom::Tensor &a = ba_splits[1];

    if (is_varlen) {
        // value is of shape (total_tokens, num_k_heads, head_dim * group_size)
        value.reshape({value.size(0), this->num_v_heads * this->v_head_dim});
        query.reshape({query.size(0), this->num_k_heads * this->k_head_dim});
        key.reshape({key.size(0), this->num_k_heads * this->k_head_dim});
        z_gate.reshape({z_gate.size(0), this->num_v_heads, this->v_head_dim});
        b.reshape({b.size(0), this->num_v_heads});
        a.reshape({a.size(0), this->num_v_heads});
    }
    else {
        // value is of shape (batch_size, seq_len, num_k_heads, head_dim * group_size)
        value.reshape({value.size(0), value.size(1), this->num_v_heads * this->v_head_dim});
        query.reshape({query.size(0), query.size(1), this->num_k_heads * this->k_head_dim});
        key.reshape({key.size(0), key.size(1), this->num_k_heads * this->k_head_dim});
        z_gate.reshape({z_gate.size(0), z_gate.size(1), this->num_v_heads * this->v_head_dim});
        // b and a are of shape (batch_size, seq_len, num_k_heads, group_size), reshape to num_v_heads
        b.reshape({b.size(0), b.size(1), this->num_v_heads});
        a.reshape({a.size(0), a.size(1), this->num_v_heads});
    }

    custom::Tensor mixed_qkv = custom::concat({&query, &key, &value}, -1, stream_0);
    // conv layer here
    bool has_conv = cache_layer->conv_state.has_value() && seq_len == 1;
    std::optional<custom::Tensor> new_conv_state = std::make_optional(custom::empty_like(cache_layer->conv_state.value()));

    if (dynamic_cache.inference_mode == InferenceMode::Prefill) {
        if (is_varlen) {
            std::optional<custom::Tensor> bias = std::nullopt;
            std::optional<custom::Tensor> seq_idx_tensor = std::nullopt;
            mixed_qkv = tiny_infer::kernels::causal_conv1d_varlen_fwd(mixed_qkv, conv1d.storage, bias, cu_seqlens.value(), cache_layer->conv_state, 
                new_conv_state, this->conv1d_kernel_width, true, stream_0);
        }
        else {
            std::optional<custom::Tensor> bias = std::nullopt;
            std::optional<custom::Tensor> seq_idx_tensor = std::nullopt;
            mixed_qkv = tiny_infer::kernels::causal_conv1d_channellast_fwd(mixed_qkv, conv1d.storage, bias, cache_layer->conv_state, 
                new_conv_state, seq_idx_tensor, this->conv1d_kernel_width, true, stream_0);
        }
    }
    else if (dynamic_cache.inference_mode == InferenceMode::Decode || dynamic_cache.inference_mode == InferenceMode::SpecVerify) {
        std::optional<custom::Tensor> nullopt = std::nullopt;
        custom::Tensor mixed_qkv_output = custom::empty_like(mixed_qkv);
        // varlen NOT supported for this)
        tiny_infer::kernels::causal_conv1d_update(mixed_qkv, cache_layer->conv_state.value(), conv1d.storage, mixed_qkv_output, nullopt, nullopt, 
            nullopt, nullopt, nullopt, this->conv1d_kernel_width, true, stream_0);
        mixed_qkv = std::move(mixed_qkv_output);
    }
    std::vector<size_t> split_mixed_qkv_shape = {
        this->num_k_heads * this->k_head_dim,
        this->num_k_heads * this->k_head_dim,
        this->num_v_heads * this->v_head_dim,
    };
    std::vector<custom::Tensor> mixed_qkv_splits = custom::split(mixed_qkv, split_mixed_qkv_shape, -1, stream_0);
    // custom::Tensor& query = mixed_qkv_splits[0];
    // custom::Tensor& key = mixed_qkv_splits[1];
    // custom::Tensor& value = mixed_qkv_splits[2];

    auto [beta, g] = GatedDeltaNet::fused_gdn_gating(this->A_log.storage, this->dt_bias.storage, a, b, is_varlen, stream_0);
    custom::Tensor attention_output;
    custom::Tensor recurrent_state;

    if (dynamic_cache.inference_mode == InferenceMode::Prefill) {
        // initial state for prefill mode is zeroed out
        std::optional<custom::Tensor> initial_state = std::nullopt;

        auto [attention_output, recurrent_state] = GatedDeltaNet::chunked_forward(query, key, value, beta, g, initial_state,cu_seqlens,  chunk_indices, cu_chunks, stream_0);
        // attention_output = std::move(attention_output);
    }
    else {
        auto [attention_output, recurrent_state] = GatedDeltaNet::recurrent_forward(query, key, value, cache_layer->recurrent_state.value(), 
            beta, g, cu_seqlens, num_accepted_tokens, dynamic_cache.inference_mode, stream_0);
    }

    cache_layer->update(
        new_conv_state.value(), recurrent_state, dynamic_cache.inference_mode, -2, stream_0, stream_0);
    
        return attention_output;
    }

