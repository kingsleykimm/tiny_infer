# qwen2.c
CUDA/c++ implementation of Qwen2

## Motivation

I started this project after learning how to write CUDA kernels - I wanted to get more familiarity with completing a C++/CUDA project end to end, and what better than to try to implement an open-sourced LLM? I decided to initially begin with an inference only setting and using ggml settings. Training would require implementing backward kernels + using a lot more VRAM than I had available.



---

## 📝 Running To-Do List
- [ ] Test and Finish flash-attn, right naive tests + work on batched flash attention
    - [ ] Write a hopper supported SwiGLU kernel => flash-attn kernel
        - [ ] Understand the register matrix fragment formula, for now just do m64n16k16
        - [ ] Understand how to write a shared memory descriptor.
        - [ ] Understand the wgmma proxy operations that sychronize tensor core operations
- [ ] Write qwen2 forward function
- [ ] opportunities for fusing:
    - [ ] Fusing residual stream add with matmul
- [ ] Test and Finish SwiGLU / FFn, using CUTLASS
    - [ ] Learn how to use CutLASS + CuTE semantics to design a SwiGLU kernel
- [ ] Write flash attention with TMA and Hopper optimizations
- [ ] Modify rms norm to take eps as an optional argument
- [ ] Implement KV cache for inference
    - [ ] With KV cache quantization
- [ ] MHA?
- [ ] Implement safetensors loading from Huggingface
- [ ] Implement general n-dimensional softmax, RMSNorm kernel for non-last dimension
- [ ] Write more comprehensive unit tests for softmax and RMSNorm (edge cases, >2D, non-contiguous)
- [ ] Add NVTXRange and NVML utils
- [ ] Refactor kernel launch heuristics for better shared memory/block size selection

## Large Todos
- [ ] Benchmark full inference against Pytorch
- [ ] Implement backward kernels
- [ ] Later optimizations:
    - [ ]