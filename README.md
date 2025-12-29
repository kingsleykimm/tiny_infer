# qwen2.c
CUDA/c++ implementation of Qwen2

## Motivation

I started this project after learning how to write CUDA kernels - I wanted to get more familiarity with completing a C++/CUDA project end to end, and what better than to try to implement an open-sourced LLM? I decided to initially begin with an inference only setting and using ggml settings. Training would require implementing backward kernels + using a lot more VRAM than I had available.


To-Do today:
- [ ] Finish up implementing the api side of the sm90_fp8_gemm
- [ ] Understand pybind module
- [ ] Write fp8 tests

---

## 📝 Roadmap
- [ ] Integrate FP8 into tensor.cpp
- [ ] Implement GDN forward pass
        - [ ] Make a better transpose kernel with cute swizzling, for permute
    - [ ] Look at flash linear attention library, but probably can fuse the 1D Conv on QK with L2 Norm
    - [ ] Then need to implement Gated Delta Rule kernel
- [ ] Implement MoE
    - [ ] Write the top-k softmax routing -> MLP.forward()
    - [ ] Include shared-expert formulation
    - [ ] Make it parallel across ep_size
- [ ] Gated Attention
    - [ ] All that is different from normal attention looks like an output gate that can be fused into the existing kernel.
- [ ] Multi-Token Prediction
    - [ ] Don't know yet TBH

- [ ] Batch inference
    - [ ] Augment sm90_attention to take in an optional mask for padding, should be straightforward
- [ ] Fix multicast SwiGLU and Hopper Attention for edge case (m = seq_len) cases

- [ ] Begin working on MoE implementation
- [ ] Quantized inference
- [ ] Implement Gated Delta Net -> Kimi Linear Attention

- [ ] KV Cache quantization


## Running list of dependencies:
- cutlass
- nhlomann-json
- cublas
- cudnn (not required for now)
- c++ integration of hf/tokenizers: https://github.com/mlc-ai/tokenizers-cpp