#pragma once

#include "model_common.h"
#include "tiny_infer/model/kv_cache.h"
#include "layers/layer.h"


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


class Qwen3NextDynamicCache {

   public:
     InferenceMode inference_mode; // should be set true for first prefill stage and for any speculative decoding verification
     Qwen3NextModelConfig config;
     std::vector<std::shared_ptr<LinearAttentionLayer>> linear_attention_layers;
     std::vector<std::shared_ptr<KVLayerTensor>> kv_layers;
     int num_layers;
     int num_attention_layers;
     int num_la_layers;
     int attention_interval;
     int max_batch_size;
     int spec_num_tokens;
     int max_state_len;
     
     Qwen3NextDynamicCache(Qwen3NextModelConfig config, int max_batch_size, int spec_num_tokens, int max_state_len, InferenceMode inference_mode) : config(config), max_batch_size(max_batch_size), inference_mode(inference_mode) {
        num_layers = config.num_hidden_layers;
        attention_interval = config.full_attention_interval;
        num_attention_layers = num_layers / attention_interval;

        for (int i = 0; i < num_attention_layers; i++) {
            auto shared_ptr = std::make_shared<LinearAttentionLayer>(config.linear_key_head_dim, config.linear_value_head_dim, config.linear_conv_kernel_dim, config.linear_num_value_heads, spec_num_tokens, max_state_len);
            linear_attention_layers.push_back(shared_ptr);
        }
        for (int i = 0; i < num_attention_layers; i++) {
            auto shared_ptr = std::make_shared<KVLayerTensor>(max_batch_size, config.max_position_embeddings, false);
            kv_layers.push_back(shared_ptr);
        }
     }
     
     // only used for kv cache layers, for linear attention layers we will update the tensor in place
     void update_kv_layer(
        const int kv_layer_idx,
        custom::Tensor key,
        custom::Tensor value,
        int seq_dim,
        cudaStream_t k_stream,
        cudaStream_t v_stream
     ) {
        if (this->inference_mode == InferenceMode::Prefill) {
            kv_layers[kv_layer_idx]->prefill_cache(std::move(key), std::move(value), seq_dim, k_stream, v_stream);
        } else {
            kv_layers[kv_layer_idx]->update_cache(std::move(key), std::move(value), seq_dim, k_stream, v_stream);
        }
     }

     void update_linear_attention_layer(
        const int la_layer_idx,
        custom::Tensor& conv_state,
        custom::Tensor& recurrent_state,
        int seq_dim,
        cudaStream_t conv_stream,
        cudaStream_t recurrent_stream
     ) {
        linear_attention_layers[la_layer_idx]->update(conv_state, recurrent_state, this->inference_mode, seq_dim, conv_stream, recurrent_stream);
     }

};




struct Qwen3NextGatedDeltaNet : Block {
    std::vector<int> devices;
    // config information
    size_t k_head_dim;
    size_t v_head_dim;
    size_t num_k_heads;
    size_t num_v_heads;
    size_t group_size;
    int layer_idx;
    // Weights
    custom::Weight A_log;
    custom::Weight conv1d;
    int conv1d_kernel_width;
    custom::Weight dt_bias;
    RMSNorm input_layernorm;
    Linear qkvz_proj; // this can be split as well, but it looks like Qwen3-Next unifies it
    Linear ba_proj; // alpha beta proj
    custom::Weight qk_norm;
    Linear out_proj;
    RMSNorm post_attention_norm;
    explicit Qwen3NextGatedDeltaNet()  = default;

    explicit Qwen3NextGatedDeltaNet(
        const int layer_idx,
        size_t k_head_dim,
        size_t v_head_dim,
        size_t num_k_heads,
        size_t num_v_heads,
        custom::Tensor& A_log,
        custom::Tensor& conv1d,
        RMSNorm& input_layernorm,
        Linear& qkvz_proj, Linear& ba_proj, custom::Tensor& qk_norm, Linear& out_proj, RMSNorm& post_attention_norm
    )  : A_log(std::move(A_log)), conv1d(std::move(conv1d)), input_layernorm(std::move(input_layernorm)), qkvz_proj(std::move(qkvz_proj)), ba_proj(std::move(ba_proj)), qk_norm(std::move(qk_norm)), out_proj(std::move(out_proj)), post_attention_norm(std::move(post_attention_norm)), k_head_dim(k_head_dim), v_head_dim(v_head_dim), num_k_heads(num_k_heads), num_v_heads(num_v_heads), layer_idx(layer_idx) {
        this->device = qkvz_proj.device;
        this->dtype = qkvz_proj.dtype;
        this->group_size = num_v_heads / num_k_heads;
        this->dt_bias = custom::Weight(custom::ones({num_v_heads}, this->dtype, this->device));
        this->conv1d_kernel_width = conv1d.size(-1);
    }

    custom::Tensor forward(
        custom::Tensor& input,
        const Qwen3NextDynamicCache& dynamic_cache,
        std::optional<custom::Tensor> & cu_seqlens, // has to be a device pointer
        std::optional<custom::Tensor> & chunk_indices,
        std::optional<custom::Tensor> & cu_chunks,
        std::optional<custom::Tensor> & num_accepted_tokens,
        StreamPool& streams);
};

class Qwen3NextMOE : public Block {

    int ep_size;
    int intermediate_size;
    int num_experts;
    int num_experts_per_tok;


    custom::Weight shared_expert;
    custom::Weight shared_expert_gate;

    // multiple ways to implement the Moe Forward
    /*
     We can just do two separate gemms / fused dual gemm (probbaly the fastest), but that requires writin a new kernel

     // Or we do the vllm way - merged across output dimension (N), and then once we have gate_up merged, we can just perform silu mul, let's just do this


     Qwen3Next has both shared and MoE, so we just implement the fused SharedMOE vllm layer here
     regardless, we call our groupedgemm implementation here, the input is M x K, where we have different groups per row, probably for MGroupedContiguous/Masked

     // the weights are N x K, where N is the number of experts * output_size, K is the intermediate_size

     The struc
         */

};

class Qwen3NextModel : public Model {

    public:
        std::string model_type = "Qwen3Next";
        TensorDType dtype;
        Qwen3NextModelConfig config;
        std::vector<custom::Weight> weights;
        custom::Tensor forward(custom::Tensor& batch, std::optional<KVCache> cache,
            cublasLtContext *handle, std::byte *workspace, size_t workspace_size,
            StreamPool& streams);
        custom::Tensor generate(custom::Tensor& batch, cublasLtContext *handle, 
            std::byte *workspace, size_t workspace_size, StreamPool& streams, int max_tokens = -1, bool use_cache= true);
        static std::unique_ptr<Qwen3NextModel> load_qwen3_next_model(const std::string& model_path, std::vector<int> devices);
        bool organized = false;
        bool interleaved = false;
        void organize_model();
        static std::unique_ptr<Qwen3NextModel> load_model(const std::string& model_path, std::vector<int> devices);
        void weights_print() {
            printf("Model info for: %s, type: %s \n", model_type.c_str(), type_to_string(dtype).c_str());
            printf("Model config: %s", config.to_str().c_str());
            for (auto& weight : weights) {
                weight.print();
            }
        }
        void print() {
            HOST_ASSERT(organized, "model.h: Model must be organized before printing");
            // must be done after organize_model();
            printf("Model info for: %s, type: %s \n", model_type.c_str(), type_to_string(dtype).c_str());
            printf("Model config: %s", config.to_str().c_str());
            for (auto& weight : weights) {
                weight.print();
            }
        }

        Embedding embed_tokens;
        
};
