// #include <tiny_infer/model/layers/fused_moe.h>
// #include <tiny_infer/model/model_common.h>

// // FusedMoE::FusedMoE() {

// // }


// /*
// To plan this out, there are some configs we need to write out first, as well as the shared and non-shared 
// Arguments to FusedMoE:

// num_experts,
// top_k,
// hidden_size, intermediate_size, params_dtype,
// reduce_results ? - mainly used to all reduce outputs for TP

// tp size, ep size
// scoring func == "softmax"
// enable_eplb, num_redudnant_experts - usually just false, don't see a use
// n shared experts
// router logits dtytpe


// init method / setup:

// this->global num experts = num experts + redundant experts
// this->logical_num_experts = num_experts

// // expert parallelism setup:
// if ep_size > 1:
//     // for now, we won't enable eplb - maybe in the future we can

//     we need two methods - determine the expert placement strategy between linear and round robin

//     and determine the expert map, which returns the number of local experts, and a tensor of shape (global_num_experts,)
//     where -1 for experts not assigned to current rank, 

// if ep_size == 1, then we just compute all

// // not sure how to set up tp here

// // then set up router - it looks like we can perform the matmul and fuse in the softmax afterwards in the router - this will require a custom bf16 gemm+topk-softmax kernel
// // that returns a topk indices and values per seqlen, since the input will be (..., hidden_size) x (hidden_size, num_experts)

// // for ep all2al;, create chunked staging tensors, batched_hidden_states, batched_router_logits


// // the overall structure for Fp8 moe is (for varlen):

// // input activations (M_dp, K), where M_dp is the chunked number of tokens in a batch, but in our case dp = 1
// // we quantize the input activation, to get an additional scale tensor
// https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/fused_moe/deep_gemm_moe.py#L115 - this file describes how to implement the moe
// // then we all2all dispatch the input activations with the other ep ranks, so each tensor is now (M, K), with appropriate scale
// // we then permute so that a group of rows subscribe to the same exper, and then we perform first groupedgemm -> (M_dash, N)
// // then we perform siluandmul across columns -> (M_dash, N // 2). Then we perform second grouped gemm, and unpermute
//      looks like vllm chooses to fuse the silu,mul and fp8-quant into one kernel
// // and then we reshape the experts row into topk, and apply the weights/ ids. It looks like topk weights and ids are precoputed
   

// for topk - we can fuse into the kernel that also computes the matmul, and also norm top k prob as well

// */


// FP8MoE::FP8MoE( int num_experts, int intermediate_size, int hidden_size, custom::Weight& gate_weights, custom::Weight & gate_scales,
//     custom::Weight& up_weights, custom::Weight& up_scales, custom::Weight& down_weights, custom::Weight& down_scales, cudaStream_t stream) {
//     this->num_experts = num_experts;
//     this->intermediate_size = intermediate_size;
//     this->hidden_size = hidden_size;
//     this->gate_up_weights = std::move(gate_up_weights);
//     this->gate_down_weights = std::move(gate_down_weights);

//     // gate_weights has shape (num_experts, intermediate_size, hidden_size)
//     // up_weights has shape (num_experts, intermeidate_size, hidden_size)

//     custom::Tensor gate_up_weight = custom::concat({&gate_weights.storage, &up_weights.storage}, 1, nullptr);
//     custom::Tensor gate_up_scales = custom::concat({&gate_scales.storage, &up_scales.storage}, 1, nullptr);

//     process_fp8_weight(gate_up_weight, gate_up_scales, stream);
//     // all the 
//     process_fp8_weight(down_weights.storage, down_scales.storage, stream);

//     // weights are set up

//     this->gate_up_weights = gate_up_weight;
//     this->gate_up_scales = gate_up_scales;
//     this->down_weights = down_weights.storage;
//     this->down_scales = down_scales.storage;
// // postprocess the gate weights so that SF layout is column major for B
// }

// // taking inspiration from vllm, we set up prepare and finalize methods that act as teh entrypoint and exitpoint of the moe kernel

// FP8MoE::prepare(
//     custom::Tensor& a1,
//     custom::Tensor& topk_weights,
//     custom::Tensor& topk_ids,
//     int num_experts,
//     torch::Tensor& expert_map
// ) {

//     // 
//     custom::Tensor a1q, a1q_scale = // quantize kernel

//     // all2all distribution here

//     // return scales + topk ids and weights after all 2 all
// }

// FP8MoE::finalize(

// ) {

//     // takes the all 2 all back and then 
// }

// Fp8Moe::moe_shared_forward()
// {

//     // here, make sure to use a separate stream for the shared experts, and do it before the all2all
// }


// /*
// SharedFusedMoE is an extension of the FusedMoE class, and it takes in an additional shared expert MLP module
// as well as an optional gate tensor to multiply on the output

// Add an option to turn on "overlapped mode", where both the shared and FusedMoe are run in parallel on different streams

// */

// SharedFusedMoE::SharedFusedMoE() {

// }