#include <tiny_infer/model/kv_cache.h>
#include <stdexcept>

KVLayerVector::KVLayerVector(int max_batch_size, int max_position_embeddings,
                             bool prefill_stage) noexcept
    : CacheLayer(max_batch_size, max_position_embeddings, prefill_stage) {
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
  HOST_ASSERT(batch_size == max_batch_size, "KV_cache.hpp: Batch size does not match max batch size");
  HOST_ASSERT(prefill_size < max_position_embeddings, "KV_cache.hpp: prefill size is greater than max_pos_embeddings");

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
  HOST_ASSERT(!prefill_stage, "KV_cache.hpp, KVLayerTensor, update_cache: prefill_cache must be called before update_cache");
  size_t batch_size = key_batch.shape[0];
  HOST_ASSERT(batch_size == max_batch_size, "KV_cache.hpp: Batch size does not match max batch size");
  HOST_ASSERT(seq_ind <= max_position_embeddings, "KV_cache.hpp, KVLayerTensor, update_cache: kv_cache is full");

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
    : CacheLayer(static_cast<int>(max_batch_size),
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
  HOST_ASSERT(batch_size == max_batch_size, "KV_cache.hpp: Batch size does not match max batch size");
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
  HOST_ASSERT(!prefill_stage, "KV_cache.hpp, KVLayerTensor, update_cache: prefill_cache must be called before update_cache");
  size_t batch_size = key_batch.shape[0];
  HOST_ASSERT(batch_size == max_batch_size, "KV_cache.hpp: Batch size does not match max batch size");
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
    HOST_ERROR("KV_cache.hpp: Invalid cache type");
  }
}

void KVCache::set_prefill_stage(bool prefill_stage) {
    this->prefill_stage = prefill_stage;
    for (int i = 0; i < num_layers; i++) {
        layers[i]->prefill_stage = prefill_stage;
    }
}

LinearAttentionLayer::LinearAttentionLayer(size_t shape_k, size_t shape_v, size_t conv_kernel_dim, size_t num_value_heads, size_t spec_num_tokens, size_t max_state_len) noexcept {
  this->shape_k = shape_k;
  this->shape_v = shape_v;
  this->conv_kernel_dim = conv_kernel_dim;
  this->num_value_heads = num_value_heads;
  this->spec_num_tokens = spec_num_tokens;
  this->max_state_len = max_state_len;

  HOST_ASSERT(max_state_len >= spec_num_tokens, "LinearAttentionLayer.cpp: Max state length is less than spec num tokens");
}

std::pair<custom::Tensor *, custom::Tensor *> LinearAttentionLayer::initialize_cache(custom::Tensor conv_state, custom::Tensor recurrent_state, cudaStream_t conv_stream, cudaStream_t recurrent_stream) {
  // initialize the conv state and recurrent state tensors
  HOST_ASSERT(conv_state.size(-1) >= conv_kernel_dim, "LinearAttentionLayer.cpp: Conv state dimension is less than conv kernel dimension");
  HOST_ASSERT(recurrent_state.size(-1) == shape_v, "LinearAttentionLayer.cpp: Recurrent state dimension is not equal to shape_v");
  HOST_ASSERT(recurrent_state.size(1) == num_value_heads, "LinearAttentionLayer.cpp: Recurrent state dimension is not equal to num_value_heads");
  this->conv_state = std::make_optional<custom::Tensor>(std::move(conv_state));
  this->recurrent_state = std::make_optional<custom::Tensor>(std::move(recurrent_state));
  return std::make_pair(&this->conv_state.value(), &this->recurrent_state.value()); // return pointers to ensure permanence
}

void LinearAttentionLayer::update(custom::Tensor &conv_state, custom::Tensor &recurrent_state, InferenceMode inference_mode, int seq_dim, cudaStream_t conv_stream, cudaStream_t recurrent_stream) {
  // @TODO:  multiple issues here when doing spec verify, since the conv state and recurrent state are not per seq dim tensors, they are just standalone tensors
  // for spec verify only the final state is calculated in the recurrent kernel - this is an issue since we need to go back and truncate the conv state and recurrent state to the last accepted token
    // this means we edit thre recurrent kernel to calculate per token states and copy back
  // look into conv kernel on if they calculate per token states, for update case
  // and if not all the tokens are accepted in  we should make a method for qwen3nextdynamic cache that comes back and truncates the cache
  if (inference_mode == InferenceMode::Prefill) {
    this->conv_state = std::make_optional<custom::Tensor>(std::move(conv_state));
    this->recurrent_state = std::make_optional<custom::Tensor>(std::move(recurrent_state));
  }
  // during the spec verify stage, we are going to get num_draft_tokens more, but we don't need to append, since on the next decode stage we are going to modify the state in place by moving in the new token embeddings
  else if (inference_mode == InferenceMode::SpecVerify) {
    this->conv_state = custom::concat({&this->conv_state.value(), &conv_state}, seq_dim, conv_stream);
    this->recurrent_state = custom::concat({&this->recurrent_state.value(), &recurrent_state}, seq_dim, recurrent_stream);
  }
  else {
    HOST_ASSERT(false, "LinearAttentionLayer.cpp: Invalid inference mode");
  }
}