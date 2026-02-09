# qwen2.c
CUDA/c++ implementation of Qwen2

## Motivation

I started this project after learning how to write CUDA kernels - I wanted to get more familiarity with completing a C++/CUDA project end to end, and what better than to try to implement an open-sourced LLM? I decided to initially begin with an inference only setting and using ggml settings. Training would require implementing backward kernels + using a lot more VRAM than I had available.


To-Do today:
- [ ] Finish writing the jit setups for recurrent and chunked uw, bf16 gdn
- [ ] Test the sf transpose, chunked uw, and recurrent bf16 gdn kernels (with jit)
    - [ ] fix the persistent sm scheduler for recurrent bf16 (might not even be needed)
- [ ] Begin writing the sequential state passing kernel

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


    - [ ] Look at flash linear attention library, but probably can fuse the 1D Conv on QK with L2 Norm
- [ ] Implement MoE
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