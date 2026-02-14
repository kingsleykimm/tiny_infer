#pragma once

#include "block.h"
#include "mlp.h"
#include <vector>

struct FusedMoE : Block {

    std::vector<int> devices;
    int num_experts;
    int num_shared_experts;
    custom::Tensor experts_weights;
    explicit FusedMoE()  = default;
    
};

struct FP8MoE : Block { // FusedMoE will own instances of FP8 MoE to call

    int num_experts;
    int num_shared_experts;
    int intermediate_size;
    int hidden_size;
    custom::Weight gate_up_weights; // shape (num_experts, intermediate_size, hidden_size) - we should use  chunking across intermediate, like VLLM does
    custom::Weight gate_down_weights;

    FP8MoE( int num_experts, int intermediate_size, int hidden_size,custom::Weight& gate_up_weights, custom::Weight& gate_down_weights);
};

struct SharedMoE : FusedMoE {

};