#include <tiny_infer/model/layers/embedding.h>
#include <tiny_infer/kernels_api.h>
#include <cuda_runtime_api.h>

custom::Tensor Embedding::forward(custom::Tensor &input, cudaStream_t stream) {
    assert (input.device == this->device);
    // if we assume shape is (batch_size, seq_len)
    size_t hidden_dim = this->weight.storage.shape[1];
    custom::Tensor output = custom::empty({input.shape[0], input.shape[1], this->weight.storage.shape[1]}, this->weight.storage.dtype, this->weight.storage.device, stream);
    output.name = this->name + "_embedding_output";
    tiny_infer::kernels::embed_tokens(input, output, this->weight.storage, stream);
    return std::move(output);
}
