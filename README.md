# qwen2.c
CUDA/c++ implementation of Qwen2

## Motivation

I started this project after learning how to write CUDA kernels - I wanted to get more familiarity with completing a C++/CUDA project end to end, and what better than to try to implement an open-sourced LLM? I decided to initially begin with an inference only setting and using ggml settings. Training would require implementing backward kernels + using a lot more VRAM than I had available.



---

## 📝 Running To-Do List
- [ ] Write qwen2 forward function
    - [ ] Finish testing embedding function
    - [ ] Can write an optimized online softmax kernel for the (batch_size, seq_len, vocab_size) reduction - benchmark between different block sizes and whether using only warp-blocks vs atomics with more threads comps
    - [ ] Finish E2E forward function, to test bs = 1 inference
- [ ] Batch inference
    - [ ] Augment sm90_attention to take in an optional mask for padding, should be straightforward
- [ ] Implement KV cache for inference
    - [ ] With KV cache quantization
- [ ] Implement YaRN and Dual-Chunk attention
- [ ] Implement safetensors loading from Huggingface
- [ ] Add NVTXRange and NVML utils
- [ ] Refactor kernel launch heuristics for better shared memory/block size selection

## Large Todos
- [ ] Benchmark full inference against Pytorch
- [ ] Implement backward kernels
- [ ] Later optimizations:
    - [ ] Rewrite RMSNorm kernel, attention_permute kernel with cutlass for better performance, as well as hopper optimized

## Running list of dependencies:
- cutlass
- nhlomann-json
- cublas
- cudnn (not required for now)
- c++ integration of hf/tokenizers: https://github.com/mlc-ai/tokenizers-cpp