#ifndef MODULE_BLOCKS_H
#define MODULE_BLOCKS_H

#include "../utils/tensor.h"
#include "kernels/kernel.h"
struct Linear {
    TensorDType dtype;
    std::optional<Tensor> bias;
    size_t in_dim;
    size_t out_dim;
    Weight weight;
    Tensor forward(Tensor & input, cublasLtHandle_t handle, cudaStream_t stream);
};

struct LayerNorm{
    TensorDType dtype;
    size_t dim;
    Weight weight;
    Tensor forward(Tensor & input, int dim, cudaStream_t stream);
};

// swiglu version
struct MLP {
    TensorDType dtype;
    Linear up_proj;
    Linear down_proj;
    Linear gate_proj;
    Tensor forward(Tensor & input, cublasLtHandle_t handle, cudaStream_t stream);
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
    Weight W_q;
    Weight bias_q;
    Weight W_k;
    Weight bias_k;
    Weight W_v;
    Weight bias_v;
    Weight W_o;
    MLP mlp_gate;
    LayerNorm input_layernorm;
    LayerNorm post_attention_norm;
    Tensor forward(Tensor & input, cublasLtHandle_t handle, cudaStream_t stream);
};

#endif