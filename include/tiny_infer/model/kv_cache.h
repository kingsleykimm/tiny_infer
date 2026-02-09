#pragma once

#include "../utils/tensor.h"
#include <memory>
#include <string>
#include <vector>

struct CacheLayer {
    int max_batch_size;
    int max_position_embeddings;
    bool prefill_stage;
    custom::Tensor key_cache;
    custom::Tensor value_cache;
    int seq_ind = 0; // current token index for forward pass
    CacheLayer() noexcept = default;
    CacheLayer(int max_batch_size, int max_position_embeddings, bool prefill_stage) noexcept
        : max_batch_size(max_batch_size),
          max_position_embeddings(max_position_embeddings),
          prefill_stage(prefill_stage) {}

    virtual void prefill_cache(
        custom::Tensor key_batch,
        custom::Tensor value_batch,
        int seq_dim,
        cudaStream_t k_stream,
        cudaStream_t v_stream
    ) = 0;

    virtual void update_cache(
        custom::Tensor key_batch,
        custom::Tensor value_batch,
        int seq_dim,
        cudaStream_t k_stream,
        cudaStream_t v_stream
    ) = 0;
    virtual ~CacheLayer() noexcept = default;
};

// vector implementation - I would recommend not using this since I use torch's indexing api and I'm not sure what is the criteria for torch to make a deepcopy, there's
// a chance of preemptive data pointer frees by libtorch
struct KVLayerVector : public CacheLayer {
    std::vector<custom::Tensor> key_cache_vector;
    std::vector<custom::Tensor> value_cache_vector;
    KVLayerVector(int max_batch_size, int max_position_embeddings, bool prefill_stage) noexcept;

    void prefill_cache(custom::Tensor key_batch, custom::Tensor value_batch, int seq_dim,
                       cudaStream_t k_stream, cudaStream_t v_stream) override;
    void update_cache(custom::Tensor key_batch, custom::Tensor value_batch, int seq_dim,
                      cudaStream_t k_stream, cudaStream_t v_stream) override;
    virtual ~KVLayerVector() noexcept = default;
};

struct KVLayerTensor : public CacheLayer {
    KVLayerTensor(size_t max_batch_size, size_t max_position_embeddings,
                  bool prefill_stage) noexcept;
    void prefill_cache(custom::Tensor key_batch, custom::Tensor value_batch, int seq_dim,
                       cudaStream_t k_stream, cudaStream_t v_stream) override;
    void update_cache(custom::Tensor key_batch, custom::Tensor value_batch, int seq_dim,
                      cudaStream_t k_stream, cudaStream_t v_stream) override;
    virtual ~KVLayerTensor() noexcept = default;
};

struct LinearAttentionLayer {
    size_t shape_k;
    size_t shape_v;
    size_t conv_kernel_dim;
    size_t num_value_heads;
    size_t spec_num_tokens;
    size_t max_state_len;
    // we don't need to store across sequences
    std::optional<custom::Tensor> conv_state;
    std::optional<custom::Tensor> recurrent_state;
    LinearAttentionLayer(size_t shape_k, size_t shape_v, size_t conv_kernel_dim, size_t num_value_heads, size_t spec_num_tokens, size_t max_state_len) noexcept;
    // both the conv state and recurrent state tensors are modified in place
    std::pair<custom::Tensor *, custom::Tensor *> initialize_cache(custom::Tensor conv_state, custom::Tensor recurrent_state, cudaStream_t conv_stream, cudaStream_t recurrent_stream);
    void update(custom::Tensor &conv_state, custom::Tensor &recurrent_state, InferenceMode inference_mode, int seq_dim, cudaStream_t conv_stream, cudaStream_t recurrent_stream);
    virtual ~LinearAttentionLayer() noexcept = default;
};

struct KVCache {
    int num_layers;
    int max_batch_size;
    int max_pos_embeddings;
    std::string cache_type;
    bool prefill_stage = true;
    std::vector<std::shared_ptr<CacheLayer>> layers;
    KVCache(int num_layers, int max_batch_size, int max_position_embeddings,
            std::string cache_type) noexcept;
    void initialize_layers(int num_layers, int max_batch_size,
                           int max_position_embeddings, std::string cache_type);
    void set_prefill_stage(bool prefill_stage);
};
