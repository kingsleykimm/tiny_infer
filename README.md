# qwen2.c
CUDA/c++ implementation of Qwen2

## Motivation

I started this project after learning how to write CUDA kernels - I wanted to get more familiarity with completing a C++/CUDA project end to end, and what better than to try to implement an open-sourced LLM? I decided to initially begin with an inference only setting and using ggml settings. Training would require implementing backward kernels + using a lot more VRAM than I had available.



---

## 📝 Running To-Do List
- [ ] Write qwen2 forward function
    - [ ] Can write an optimized online softmax kernel for the (batch_size, seq_len, vocab_size) reduction
- [ ] Link in tokenizers, test prefill chunking
- [ ] Implement KV cache for inference
    - [ ] With KV cache quantization
- [ ] Augment sm90_attention to take in an optional mask for padding, should be straightforward
- [ ] Implement safetensors loading from Huggingface
- [ ] Implement general n-dimensional softmax, RMSNorm kernel for non-last dimension
- [ ] Write more comprehensive unit tests for softmax and RMSNorm (edge cases, >2D, non-contiguous)
- [ ] Add NVTXRange and NVML utils
- [ ] Refactor kernel launch heuristics for better shared memory/block size selection

## Large Todos
- [ ] Benchmark full inference against Pytorch
- [ ] Implement backward kernels
- [ ] Later optimizations:
    - [ ] Rewrite RMSNorm kernel, attention_permute kernel with cutlass for better performance, as well as hopper optimized