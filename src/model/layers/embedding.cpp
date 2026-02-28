#include <tiny_infer/model/layers/embedding.h>
#include <tiny_infer/kernels_api.h>
#include <cuda_runtime_api.h>

at::Tensor Embedding::forward(at::Tensor &input, cudaStream_t stream) {
    assert (to_int_device(input) == this->device);
    // if we assume shape is (batch_size, seq_len)
    (void)this->weight.storage.size(1);
    at::Tensor output = custom::empty({input.size(0), input.size(1), this->weight.storage.size(1)}, dtype_of(this->weight.storage), to_int_device(this->weight.storage), stream);
    tiny_infer::kernels::embed_tokens(input, output, this->weight.storage, stream);
    return std::move(output);
}
