# qwen2.c
CUDA/c++ implementation of Qwen2

## Motivation

I started this project after learning how to write CUDA kernels - I wanted to get more familiarity with completing a C++/CUDA project end to end, and what better than to try to implement an open-sourced LLM? I decided to initially begin with an inference only setting and using ggml settings. Training would require implementing backward kernels + using a lot more VRAM than I had available.



---

## 📝 Roadmap
- [ ] Write sampling kernel for vocab softmax
    - [ ] Currently writing rep_penalty - set up a boolean tensor type in tensor.cpp to use
- [ ] Batch inference
    - [ ] Augment sm90_attention to take in an optional mask for padding, should be straightforward
- [ ] Benchmark and optimize single forward pass
- [ ] Implement KV cache for inference
    - [ ] With KV cache quantization
- [ ] Fix multicast SwiGLU and Hopper Attention for edge case (m = seq_len) cases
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