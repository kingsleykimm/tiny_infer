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
};

struct KVLayerTensor : public CacheLayer {
    KVLayerTensor(size_t max_batch_size, size_t max_position_embeddings,
                  bool prefill_stage) noexcept;
    void prefill_cache(custom::Tensor key_batch, custom::Tensor value_batch, int seq_dim,
                       cudaStream_t k_stream, cudaStream_t v_stream) override;
    void update_cache(custom::Tensor key_batch, custom::Tensor value_batch, int seq_dim,
                      cudaStream_t k_stream, cudaStream_t v_stream) override;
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
