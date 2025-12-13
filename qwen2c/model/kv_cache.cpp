#include "kv_cache.h"
#include <stdexcept>

KVLayerVector::KVLayerVector(int max_batch_size, int max_position_embeddings,
                             bool prefill_stage) noexcept
    : KVLayer(max_batch_size, max_position_embeddings, prefill_stage) {
  key_cache_vector.resize(max_position_embeddings);
  value_cache_vector.resize(max_position_embeddings);
}

void KVLayerVector::prefill_cache(custom::Tensor key_batch,
                                  custom::Tensor value_batch,
                                  int seq_dim,
                                  cudaStream_t k_stream,
                                  cudaStream_t v_stream) {
  size_t batch_size = key_batch.shape[0];
  // Tensor shape is (batch_size, num_kv_heads, seq_len, head_dim), so seq_len is at index 2
  size_t prefill_size = key_batch.shape[seq_dim];
  if (batch_size != max_batch_size) {
    throw std::runtime_error(
        "KV_cache.hpp: Batch size does not match max batch size");
  }
  if (prefill_size >= max_position_embeddings) {
    throw std::runtime_error(
        "KV_cache.hpp: prefill size is greater than max_pos_embeddings");
  }

  std::vector<custom::IndexType> index_list;
  for (int i = 0; i < seq_dim; i++) index_list.push_back(":");
  // We'll set the last index to the current sequence position in the loop.
  index_list.push_back(0);
  std::vector<custom::Tensor *> cached_keys(prefill_size);
  std::vector<custom::Tensor *> cached_values(prefill_size);
  for (int t = 0; t < static_cast<int>(prefill_size); t++) {
    // Index on dim 2 (seq_len) for shape (batch_size, num_kv_heads, seq_len, head_dim)
    index_list.back() = t;
    key_cache_vector[t] = key_batch[custom::Index(index_list)];  // (batch_size, num_kv_heads, head_dim)
    value_cache_vector[t] = value_batch[custom::Index(index_list)];
    cached_keys[t] = &key_cache_vector[t];
    cached_values[t] = &value_cache_vector[t];
  }
  // Stack along dim 2 to reconstruct (batch_size, num_kv_heads, seq_len, head_dim)
  this->key_cache = custom::stack(cached_keys, seq_dim, k_stream);
  this->value_cache = custom::stack(cached_values, seq_dim, v_stream);
  prefill_stage = false;
}

void KVLayerVector::update_cache(custom::Tensor key_batch,
                                 custom::Tensor value_batch,
                                 int seq_dim,
                                 cudaStream_t k_stream,
                                 cudaStream_t v_stream) {
  if (prefill_stage) {
    throw std::runtime_error(
        "KV_cache.hpp, KVLayerTensor, update_cache: prefill_cache must be called before update_cache");
  }
  size_t batch_size = key_batch.shape[0];
  if (batch_size != max_batch_size) {
    throw std::runtime_error(
        "KV_cache.hpp:Batch size does not match max batch size");
  }

  if (seq_ind > max_position_embeddings) {
    throw std::runtime_error(
        "KV_cache.hpp, KVLayerTensor, update_cache: kv_cache is full");
  }

  key_cache_vector[seq_ind] = std::move(key_batch);
  value_cache_vector[seq_ind] = std::move(value_batch);
  // after cache is updated, increment the local sequence index tracker
  // then fetch all the cached KV tensors up to here, so that we return them
  std::vector<custom::Tensor *> cached_keys(seq_ind + 1);
  std::vector<custom::Tensor *> cached_values(seq_ind + 1);
#pragma omp parallel for
  for (int i = 0; i < seq_ind; i++) {
    cached_keys[i] = &key_cache_vector[i];
    cached_values[i] = &value_cache_vector[i];
  }
  cached_keys[seq_ind] = &key_cache_vector[seq_ind];
  cached_values[seq_ind] = &value_cache_vector[seq_ind];
  // should be a seq_ind length of tensors in cached_kvs and cached_values, each with shape (batch_size, hidden_dim)
  this->key_cache = custom::stack(cached_keys, seq_dim, k_stream);
  this->value_cache = custom::stack(cached_values, seq_dim, v_stream);
  seq_ind += 1;
}

KVLayerTensor::KVLayerTensor(size_t max_batch_size,
                             size_t max_position_embeddings,
                             bool prefill_stage) noexcept
    : KVLayer(static_cast<int>(max_batch_size),
              static_cast<int>(max_position_embeddings),
              prefill_stage) {}

void KVLayerTensor::prefill_cache(custom::Tensor key_batch,
                                  custom::Tensor value_batch,
                                  int seq_dim,
                                  cudaStream_t k_stream,
                                  cudaStream_t v_stream) {
  size_t batch_size = key_batch.shape[0];
  // Tensor shape is (batch_size, num_kv_heads, seq_len, head_dim), so seq_len is at index 2
  size_t prefill_size = key_batch.shape[seq_dim];
  if (batch_size != max_batch_size) {
    throw std::runtime_error(
        "KV_cache.hpp: Batch size does not match max batch size");
  }
  key_cache = std::move(key_batch);
  value_cache = std::move(value_batch);
  seq_ind = prefill_size;
  // Important: after prefill, subsequent calls should append (decode) not overwrite.
  prefill_stage = false;
  // these don't need stream optimizations
}

void KVLayerTensor::update_cache(custom::Tensor key_batch,
                                 custom::Tensor value_batch,
                                 int seq_dim,
                                 cudaStream_t k_stream,
                                 cudaStream_t v_stream) {
  if (prefill_stage) {
    throw std::runtime_error(
        "KV_cache.hpp, KVLayerTensor, update_cache: prefill_cache must be called before update_cache");
  }
  size_t batch_size = key_batch.shape[0];
  if (batch_size != max_batch_size) {
    throw std::runtime_error(
        "KV_cache.hpp: Batch size does not match max batch size");
  }
  key_cache = custom::concat({&key_cache, &key_batch}, seq_dim, k_stream);
  value_cache = custom::concat({&value_cache, &value_batch}, seq_dim, v_stream);
  seq_ind += 1;
}

KVCache::KVCache(int num_layers, int max_batch_size,
                 int max_position_embeddings, std::string cache_type) noexcept
    : num_layers(num_layers),
      max_batch_size(max_batch_size),
      max_pos_embeddings(max_position_embeddings),
      prefill_stage(true),
      cache_type(std::move(cache_type)) {
  initialize_layers(num_layers, max_batch_size, max_position_embeddings,
                    this->cache_type);
}

void KVCache::initialize_layers(int num_layers, int max_batch_size,
                                int max_position_embeddings,
                                std::string cache_type) {
  if (cache_type == "vector") {
    for (int i = 0; i < num_layers; i++) {
      auto kv_layer = std::make_shared<KVLayerVector>(
          max_batch_size, max_position_embeddings, this->prefill_stage);
      this->layers.push_back(kv_layer);
    }
  } else if (cache_type == "tensor") {
    for (int i = 0; i < num_layers; i++) {
        auto kv_layer = std::make_shared<KVLayerTensor>(
            max_batch_size, max_position_embeddings, this->prefill_stage);
        this->layers.push_back(kv_layer);
    }
  } else {
    throw std::runtime_error("KV_cache.hpp: Invalid cache type");
  }
}

void KVCache::set_prefill_stage(bool prefill_stage) {
    this->prefill_stage = prefill_stage;
    for (int i = 0; i < num_layers; i++) {
        layers[i]->prefill_stage = prefill_stage;
    }
}
