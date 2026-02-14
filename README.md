# qwen2.c
CUDA/c++ implementation of Qwen2

## Motivation

I started this project after learning how to write CUDA kernels - I wanted to get more familiarity with completing a C++/CUDA project end to end, and what better than to try to implement an open-sourced LLM? I decided to initially begin with an inference only setting and using ggml settings. Training would require implementing backward kernels + using a lot more VRAM than I had available.

Today's Agenda:
- [ ] Testing topk and bf16 gemm
- [ ] write improved fp8 cast kernel with vectorized loads and coordination within warps
- [ ] test cast kernel
- [ ] start writing l2norm kernel, (dim = -1)
---

## 📝 Roadmap
- [ ] Implement GDN forward pass
    - [ ] Then need to implement Gated Delta Rule kernel
    - [ ] Improve TMA staging, maybe make two different staging barriers for chunk_fwd_O
    - [ ] Implement kv / state caching for the gdn forward pass, using DynamicCache
    - [ ] Implement MoE + expert parallelism

    - [ ] Implement more general reduction kernels, which use up to cluster reduction based on size (look at quack for reference)
        - [ ] Add L2 qk-norm in chunked_forward()
        - [ ] Add the post attention norm

- [ ] Implement MoE
    - [ ] Worklog through VLLM implementation
        - [ ] Kind of understand the larger structure of the MoE kernels, but we are focusing mainly on the DeepGEMM kernel backend, since this is more specialized
        - [ ] Current step: Getting the MoE weights set up for the Grouped GEMM, we need to transpose scales to MN major, TMA-aligned
        - [ ] finish a2a kenrel set up, integrate into api
        - [ ] testing for moe:
            - [ ] test fp8 gemms
                - [ ] test fp8 quantization methods, could fuse activation quant into different kernels
                - [ ] test sf_transpose layout
                - [ ] test more obscure, ragged shapes
                - [ ] test more random groupings for both contiguous and masked
            - [ ] write flash infer inspired sampling kernels
                - [ ] for now, write topk (unnorm) -> renorm softmax prob, output weights / indices (this should be a specialized kernel)
                - [ ] now test
            - [ ] link topk with a2a dispatch and test
            - [ ] test full moe kernels
                - [ ] first part is just fp8 kernel on FC1, with concat
                - [ ] we then need to write a silu + mul + quant kernel (look at flashinfer's contiguous to fuse it in)
                - [ ] fp8 inputs go again into the down_proj, we get bf16 activations, so test this full loop
            - [ ] write dg inspired bf16 kernel for expert gate
                - [ ] remember to make batched version as well, since we will be using this for most bf16 matmuls!
        - [ ] attention kernels (with optional gating):
            - [ ] rework fmha attention - current kernel can be used for prefill
            - [ ] write flash decode kernel


    - [ ] Write the top-k softmax routing -> MLP.forward()
    - [ ] Include shared-expert formulation
    - [ ] Make it parallel across ep_size
- [ ] Gated Attention
    - [ ] All that is different from normal attention looks like an output gate that can be fused into the existing kernel.
- [ ] Multi-Token Prediction
    - [ ] This is just a recrusive MTP module, essentially an unrolled RNN
    - [ ] Allow user to specify spec-token amount, and then perform K passes of MTP module, and then one large forward pass verification
- [ ] Split-KV / Flash Decoding
    - [ ] Implement an optimized bf16 attention kernel for decoding scenarios with small batch size
- [ ] Implement cluster reduction for all reduction kernels
- [ ] Batch inference
    - [ ] Augment sm90_attention to take in an optional mask for padding, should be straightforward
    - [ ] Augment attention and other kernels to have var len properties
- [ ] insert cuda graphs into inference
    - [ ] Set up padded tensors for most of inference to aovid allocations
- [ ] Fix multicast SwiGLU and Hopper Attention for edge case (m = seq_len) cases
- [ ] Varlen Causal Conv1d Update kernel needs to be implemented
- [ ] Quantized inference
- [ ] Implement Gated Delta Net -> Kimi Linear Attention

- [ ] KV Cache quantization


## Running list of dependencies:
- cutlass
- nhlomann-json
- cublas
- cudnn (not required for now)
- c++ integration of hf/tokenizers: https://github.com/mlc-ai/tokenizers-cpp