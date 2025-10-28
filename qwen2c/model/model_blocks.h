#ifndef MODULE_BLOCKS_H
#define MODULE_BLOCKS_H

#include "../utils/tensor.h"
#include "kernels/kernel.h"

typedef struct cublasLtContext* cublasLtHandle_t;

struct Linear {
    TensorDType dtype;
    std::optional<custom::Tensor> bias;
    size_t in_dim;
    size_t out_dim;
    custom::Weight weight;
    custom::Tensor forward(custom::Tensor & input, cublasLtContext* handle, cudaStream_t stream);
};

struct LayerNorm{
    TensorDType dtype;
    size_t dim;
    custom::Weight weight;
    custom::Tensor forward(custom::Tensor & input, int dim, cudaStream_t stream);
};

// swiglu version
struct MLP {
    TensorDType dtype;
    Linear up_proj;
    Linear down_proj;
    Linear gate_proj;
    custom::Tensor forward(custom::Tensor & input, cublasLtContext* handle, cudaStream_t stream);
};


struct Attention {
    TensorDType dtype;
    int layer_ind;
    size_t kdim;
    size_t qdim;
    size_t vdim;
    size_t num_heads;
    size_t num_kv_heads;
    bool is_gqa = false;
    custom::Weight W_q;
    custom::Weight bias_q;
    custom::Weight W_k;
    custom::Weight bias_k;
    custom::Weight W_v;
    custom::Weight bias_v;
    custom::Weight W_o;
    MLP mlp_gate;
    LayerNorm input_layernorm;
    LayerNorm post_attention_norm;
    custom::Tensor forward(custom::Tensor & input, cublasLtContext* handle, cudaStream_t stream);
};

#endif