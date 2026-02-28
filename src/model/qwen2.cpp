#include <tiny_infer/model/qwen2.h>
#include <tiny_infer/kernels_api.h>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <numeric>
#include <regex>
#include <tiny_infer/model/layers/layer.h>

namespace {

c10::ScalarType from_legacy_dtype_id(int dtype_id) {
    switch (dtype_id) {
        case 0:
            return c10::ScalarType::Float;
        case 1:
            return c10::ScalarType::Half;
        case 2:
            return c10::ScalarType::BFloat16;
        case 3:
            return c10::ScalarType::Long;
        case 4:
            return c10::ScalarType::Int;
        case 5:
            return c10::ScalarType::Short;
        case 6:
            return c10::ScalarType::Char;
        case 7:
            return c10::ScalarType::Bool;
        case 8:
            return c10::ScalarType::Float8_e4m3fn;
        default:
            HOST_ERROR("qwen2.cpp: unknown legacy dtype id in model checkpoint");
            return c10::ScalarType::Float;
    }
}

}  // namespace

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
    float rope_theta;
    float rms_norm_eps;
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
    file_stream.read((char *)&rope_theta, 4);
    file_stream.read((char *)&rms_norm_eps, 4);
    
    
    // Assign to model.config
    model->dtype = from_legacy_dtype_id(ggml_type);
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
    model->config.head_dim = hidden_size / num_attention_heads;
    model->config.rope_theta = rope_theta;
    model->config.rms_norm_eps = rms_norm_eps;
    
    int name_len;
    while (file_stream.read((char *) & name_len, 4)) {
        // reset shape
        std::string name;
        int ndim;
        std::array<int, 5> shape; // max dimension is 5
        int tensor_dtype_id;
        // printf("name_len: %d \n", name_len);
        name.resize(name_len);
        shape.fill(0);
        file_stream.read(&name[0], name_len);
        file_stream.read((char *)&ndim, 4);
        assert (ndim <= 5);
        for (int i = 0; i < ndim; ++i) {
            file_stream.read((char *)&shape[i], 4);
        }

        file_stream.read((char *) &tensor_dtype_id, 4);
        
        std::vector<size_t> weight_shape;
        weight_shape.reserve(ndim);
        for (int i = 0; i < ndim; ++i) {
            weight_shape.push_back(static_cast<size_t>(shape[i]));
        }
        at::Tensor weight = custom::empty(weight_shape, from_legacy_dtype_id(tensor_dtype_id), device);
        // make sure to align first
        std::streamoff current_pos = file_stream.tellg();
        std::streamoff aligned_pos = ((current_pos + GGML_MEM_ALIGN - 1) / GGML_MEM_ALIGN) * GGML_MEM_ALIGN; // ceiling divsion
        file_stream.seekg(aligned_pos);
        size_t tensor_size = weight.nbytes();
        std::vector<std::byte> host_buffer(tensor_size);
        file_stream.read(reinterpret_cast<char *>(host_buffer.data()), tensor_size);
        if (device < 0) {
            memcpy(weight.data_ptr(), host_buffer.data(), tensor_size);
        } else {
            CUDA_CHECK(cudaMemcpy(weight.data_ptr(), host_buffer.data(), tensor_size, cudaMemcpyHostToDevice));
        }
        custom::Weight model_weight(name, std::move(weight));
        model->weights.push_back(std::move(model_weight));
    }
    return model;
}

void Qwen2Model::organize_model() {
    this->organized = true;
    for (int i = 0; i < this->weights.size(); i++) {
        std::string name = this->weights[i].name;
        if (name.find("embed_tokens") != std::string::npos) {
            Embedding embed_tokens;
            embed_tokens.device = this->weights[i].device();
            embed_tokens.name = name;
            embed_tokens.dtype = to_torch_type(this->weights[i].dtype());
            embed_tokens.weight = std::move(this->weights[i]);
            this->embed_tokens = std::move(embed_tokens);
        }
        else if (name == "model.norm.weight") {
            RMSNorm norm;
            norm.name = name;
            norm.device = this->weights[i].device();
            norm.dtype = to_torch_type(this->weights[i].dtype());
            norm.dim = this->weights[i].storage.size(0);
            norm.weight = std::move(this->weights[i]);
            norm.eps = this->config.rms_norm_eps;
            this->model_norm = std::move(norm);
        }
        else if (name == "lm_head.weight") {
            Linear lm_head;
            lm_head.name = name;
            lm_head.device = this->weights[i].device();
            lm_head.dtype = to_torch_type(this->weights[i].dtype());
            lm_head.in_dim = this->weights[i].storage.size(1);
            lm_head.out_dim = this->weights[i].storage.size(0);
            lm_head.weight = std::move(this->weights[i]);
            this->lm_head = std::move(lm_head);
        }
            
        else if (name.find("model.layers") != std::string::npos) {
            std::regex layer_num_pattern(R"(model\.layers\.(\d+))");
            std::smatch layer_num_matches;
            if (std::regex_search(name, layer_num_matches, layer_num_pattern)) {
                int layer_num = std::stoi(layer_num_matches[1]);
                if (layer_num >= this->attention_layers.size()) {
                    this->attention_layers.push_back(Attention());
                    this->attention_layers[layer_num].interleaved = this->interleaved;
                    this->attention_layers[layer_num].device = this->weights[i].device();
                }
                if (name.find("self_attn") != std::string::npos) {
                    std::regex pattern(R"(model\.layers\.(\d+)\.self_attn\.(\w+)\.(\w+))");
                    std::smatch matches;
                    if (std::regex_search(name, matches, pattern)) {
                        std::string proj_type = matches[2];
                        std::string weight_type = matches[3];
                        
                        if (proj_type == "k_proj") {
                            if (weight_type == "weight") {
                                Linear k_proj;  
                                k_proj.name = name;
                                k_proj.device = this->weights[i].device();
                                k_proj.dtype = to_torch_type(this->weights[i].dtype());
                                k_proj.out_dim = this->weights[i].storage.size(0);
                                k_proj.in_dim = this->weights[i].storage.size(1);
                                k_proj.weight = std::move(this->weights[i]);
                                k_proj.bias = std::nullopt;
                                this->attention_layers[layer_num].k_proj = std::move(k_proj);
                            }
                            else if (weight_type == "bias") {
                                this->attention_layers[layer_num].k_proj.bias= std::make_optional<custom::Weight>(std::move(this->weights[i]));
                            }
                        }
                        else if (proj_type == "v_proj") {
                            if (weight_type == "weight") {
                                Linear v_proj;
                                v_proj.name = name;
                                v_proj.device = this->weights[i].device();
                                v_proj.dtype = to_torch_type(this->weights[i].dtype());
                                v_proj.out_dim = this->weights[i].storage.size(0);
                                v_proj.in_dim = this->weights[i].storage.size(1);
                                v_proj.weight = std::move(this->weights[i]);
                                v_proj.bias = std::nullopt;
                                this->attention_layers[layer_num].v_proj = std::move(v_proj);
                            }
                            else if (weight_type == "bias") {
                                this->attention_layers[layer_num].v_proj.bias = std::make_optional<custom::Weight>(std::move(this->weights[i]));
                            }
                        }
                        else if (proj_type == "q_proj") {
                            if (weight_type == "weight") {
                                Linear q_proj;
                                q_proj.name = name;
                                q_proj.device = this->weights[i].device();
                                q_proj.dtype = to_torch_type(this->weights[i].dtype());
                                q_proj.out_dim = this->weights[i].storage.size(0);
                                q_proj.in_dim = this->weights[i].storage.size(1);
                                q_proj.weight = std::move(this->weights[i]);
                                q_proj.bias = std::nullopt;
                                this->attention_layers[layer_num].q_proj = std::move(q_proj);
                                
                            }
                            else if (weight_type == "bias") {
                                this->attention_layers[layer_num].q_proj.bias = std::make_optional<custom::Weight>(std::move(this->weights[i]));
                            }
                        }
                        else if (proj_type == "o_proj") {
                            if (weight_type == "weight") {
                                Linear o_proj;
                                o_proj.name = name;
                                o_proj.device = this->weights[i].device();
                                o_proj.dtype = to_torch_type(this->weights[i].dtype());
                                o_proj.out_dim = this->weights[i].storage.size(0);
                                o_proj.in_dim = this->weights[i].storage.size(1);
                                o_proj.weight = std::move(this->weights[i]);
                                this->attention_layers[layer_num].o_proj = std::move(o_proj);
                            }
                            // else if (weight_type == "bias") {
                            //     this->attention_layers[layer_num].bias_o = std::move(this->weights[i]);
                            // }
                        }
                    }
                }
                else if (name.find("mlp") != std::string::npos) {
                    std::regex gate_type_pattern(R"(.*mlp\.(\w+).weight)");
                    std::smatch gate_type_matches;
                    if (std::regex_search(name, gate_type_matches, gate_type_pattern)) {
                        std::string gate_type = gate_type_matches[1];
                        if (gate_type == "up_proj") {
                            Linear up_proj;
                            up_proj.name = name;
                            up_proj.device = this->weights[i].device();
                            up_proj.dtype = to_torch_type(this->weights[i].dtype());
                            up_proj.in_dim = this->weights[i].storage.size(1);
                            up_proj.out_dim = this->weights[i].storage.size(0);
                            up_proj.weight = std::move(this->weights[i]);
                            this->attention_layers[layer_num].mlp_gate.up_proj = std::move(up_proj);
                        }
                        else if (gate_type == "down_proj") {
                            Linear down_proj;
                            down_proj.name = name;
                            down_proj.device = this->weights[i].device();
                            down_proj.dtype = to_torch_type(this->weights[i].dtype());
                            down_proj.in_dim = this->weights[i].storage.size(1);
                            down_proj.out_dim = this->weights[i].storage.size(0);
                            down_proj.weight = std::move(this->weights[i]);
                            this->attention_layers[layer_num].mlp_gate.down_proj = std::move(down_proj);
                        }
                        else if (gate_type == "gate_proj") {
                            Linear gate_proj;
                            gate_proj.name = name;
                            gate_proj.device = this->weights[i].device();
                            gate_proj.dtype = to_torch_type(this->weights[i].dtype());
                            gate_proj.in_dim = this->weights[i].storage.size(1);
                            gate_proj.out_dim = this->weights[i].storage.size(0);
                            gate_proj.weight = std::move(this->weights[i]);
                            this->attention_layers[layer_num].mlp_gate.gate_proj = std::move(gate_proj);
                        }

                    }
                }
                else if (name.find("input_layernorm") != std::string::npos) {
                    RMSNorm input_layernorm;
                    input_layernorm.name = name;
                    input_layernorm.device = this->weights[i].device();
                    input_layernorm.dtype = to_torch_type(this->weights[i].dtype());
                    input_layernorm.dim = this->weights[i].storage.size(0);
                    input_layernorm.weight = std::move(this->weights[i]);
                    input_layernorm.eps = this->config.rms_norm_eps;
                    this->attention_layers[layer_num].input_layernorm = std::move(input_layernorm);
                }
                else if (name.find("post_attention_layernorm") != std::string::npos) {
                    RMSNorm post_layernorm;
                    post_layernorm.name = name;
                    post_layernorm.device = this->weights[i].device();
                    post_layernorm.dtype = to_torch_type(this->weights[i].dtype());
                    post_layernorm.dim = this->weights[i].storage.size(0);
                    post_layernorm.weight = std::move(this->weights[i]);
                    post_layernorm.eps = this->config.rms_norm_eps;
                    this->attention_layers[layer_num].post_attention_norm = std::move(post_layernorm);
                }
            }

        }

                
    }

    assert (this->attention_layers.size() == this->config.num_hidden_layers);
}

std::unique_ptr<Qwen2Model> Qwen2Model::load_qwen2_model(const std::string& model_path, int device) {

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
            model->organize_model();
            return model;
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

void add_generation_config(Qwen2ModelConfig& config, const std::string& generation_config_path) {
    std::ifstream file(generation_config_path, std::ios::in);

    if (file.fail()) {
        printf("Error: generation_config_path is not a valid file, use convert.py to get one");
        exit(EXIT_FAILURE);
    }

    std::string json_str;
    file.seekg(0, std::ios::end);
    size_t size = static_cast<size_t>(file.tellg());
    json_str.resize(size);
    file.seekg(0, std::ios::beg);
    file.read(json_str.data(), size);
    printf("json_str: %s\n", json_str.c_str());
    nlohmann::json j_dict = nlohmann::json::parse(json_str);
    GenerationConfig gen_config;
    gen_config.do_sample = j_dict["do_sample"];
    gen_config.repetition_penalty = j_dict["repetition_penalty"];
    gen_config.temperature = j_dict["temperature"];
    gen_config.top_p = j_dict["top_p"];
    gen_config.top_k = j_dict["top_k"];
    gen_config.transformers_version = j_dict["transformers_version"];
    config.generation_config = std::move(gen_config);
}

/*
Input batch is of shape (batch_size, seq_len) during prefill stage,
during generation stage it is shape (batch_size, 1)
, assume padding is done, possibly, and then we look at the 
*/
at::Tensor Qwen2Model::forward(at::Tensor& batch, std::optional<KVCache> cache,
    cublasLtContext *handle, std::byte *workspace, size_t workspace_size,
    StreamPool& streams) {
    NvtxRange range("Qwen2Forward");
    at::Tensor act = this->embed_tokens.forward(batch, nullptr);
    for (int i = 0; i < this->attention_layers.size(); ++i) {
        std::shared_ptr<CacheLayer> cache_layer = cache.has_value() ? cache->layers[i] : nullptr;
        act = this->attention_layers[i].forward(act, cache_layer, this->config.head_dim, this->config.rope_theta, 
            handle, workspace, workspace_size, streams);    
    }
    std::optional<at::Tensor> residual = std::nullopt;
    act = this->model_norm.forward(act, residual, false,-1, this->config.rms_norm_eps, nullptr);
    at::Tensor logits = this->lm_head.forward(act, handle, workspace, workspace_size, nullptr, false);
    HOST_ASSERT(logits.dim() == 3 && logits.size(2) == this->config.vocab_size, "model.cpp: logits should be of shape (batch_size, seq_len, vocab_size)");
    CUDA_CHECK(cudaGetLastError());
    return logits;

}

at::Tensor Qwen2Model::generate(at::Tensor& batch, cublasLtContext* handle, 
    std::byte* workspace, size_t workspace_size, StreamPool& streams, int max_tokens, bool use_cache) {
    // need to perform softmax here
    // size (batch_size, 1) 
    
    using namespace torch::indexing;
    batch = batch.to(to_c10_device(this->device));
    size_t batch_size = batch.size(0);
    size_t prompt_tokens = batch.size(1);
    
    at::Tensor seen_tokens =
        custom::zeros({batch_size, static_cast<size_t>(this->config.vocab_size)}, from_torch_type(torch::kBool), to_int_device(batch));
    printf("batch shape: %s \n", c10::str(batch.sizes()).c_str());
    for (size_t i = 0; i < batch_size; i++ ) {
        at::Tensor token_tensor = batch.index({static_cast<int64_t>(i)}).to(torch::kLong);
        seen_tokens.index_put_({static_cast<int64_t>(i), token_tensor}, true);
    }
    if (max_tokens == -1) {
        max_tokens = this->config.max_model_length - prompt_tokens;
    }
    
    at::Tensor outputs =
        custom::empty({batch_size, static_cast<size_t>(max_tokens)}, from_torch_type(torch::kInt32), to_int_device(batch), nullptr);
    printf("outputs shape: %s \n", c10::str(outputs.sizes()).c_str());
    at::Tensor batch_copy = custom::deepcopy(batch, nullptr);
    at::Tensor seen_tokens_copy = custom::deepcopy(seen_tokens, nullptr);
    at::Tensor input_ids;
    std::vector<size_t> tps_list;
    // current TPS: 15.3
        printf("Beginning generation \n");
        int generated_tokens = 0;
        // outputs = custom::shallow_copy(batch_copy);
        outputs =
            custom::empty({batch_size, static_cast<size_t>(max_tokens)}, from_torch_type(torch::kInt32), to_int_device(batch), nullptr);
        input_ids = custom::shallow_copy(batch_copy);
        seen_tokens = custom::shallow_copy(seen_tokens_copy);
        std::optional<KVCache> kv_cache = (use_cache) ? 
            std::make_optional(KVCache(this->config.num_hidden_layers, batch_size, this->config.max_model_length, "tensor")) : std::nullopt;
        CUDA_CHECK(cudaDeviceSynchronize());
        auto start = std::chrono::high_resolution_clock::now();
        cudaStream_t seen_tokens_stream;
        int seen_tokens_stream_ind = streams.fetchStream(seen_tokens_stream);
        std::optional<at::Tensor> no_logprobs = std::nullopt;
        for (int j = 0; j < max_tokens; j++) {
            at::Tensor logits = this->forward(input_ids, kv_cache, handle, workspace, workspace_size, streams);
            if (this->config.generation_config.do_sample) {
                tiny_infer::kernels::vocab_softmax(logits, outputs, seen_tokens, j, no_logprobs, this->config.generation_config.temperature,
                    false, this->config.generation_config.top_k, this->config.generation_config.top_p,
                    this->config.generation_config.repetition_penalty, nullptr);
                }
            else {
                tiny_infer::kernels::vocab_softmax(logits, outputs, seen_tokens, j, no_logprobs, 1.0f, true, 0, 0.0f, 1.0f, nullptr);
            }
                // current batch tensor is size (batch_size, seq_len), and we concat size (batch_size, 1)
            at::Tensor token_inds = outputs.index({Slice(), j});
            tiny_infer::kernels::mark_seen_tokens(seen_tokens, token_inds, seen_tokens_stream);
            custom::unsqueeze(token_inds, -1);
            int32_t token_ind = token_inds.item<int32_t>();
            if (batch_size == 1) {
                if (token_ind == this->config.eos_token_id) {
                    outputs = outputs.narrow(1, 0, j + 1);
                    break;
                }
            }
            input_ids = std::move(token_inds);
            generated_tokens++;
            
            if (use_cache) {
                if (kv_cache->prefill_stage == true && j == 0) {
                    kv_cache->set_prefill_stage(false);
                };
            }
           
        
            
            
        }
        printf("generated tokens: %d\n", generated_tokens);
    CUDA_CHECK(cudaDeviceSynchronize());
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    tps_list.push_back((generated_tokens) /( duration.count() / 1000.0));
    printf("Tokens per second: %f\n", std::accumulate(tps_list.begin(), tps_list.end(), 0.0) / tps_list.size());
    return std::move(outputs);
}
