# qwen2.c
CUDA/c++ implementation of Qwen2

## Motivation

I started this project after learning how to write CUDA kernels - I wanted to get more familiarity with completing a C++/CUDA project end to end, and what better than to try to implement an open-sourced LLM? I decided to initially begin with an inference only setting and using ggml settings. Training would require implementing backward kernels + using a lot more VRAM than I had available.

## 🎯 CUDA-Aware IntelliSense Setup

This project includes full CUDA-aware IntelliSense support via `compile_commands.json` and clangd!

### Quick Start (3 steps)
```bash
# 1. Generate compile_commands.json
make compile_commands

# 2. Install clangd extension in Cursor/VS Code

# 3. Restart your IDE
```

**Benefits:**
- ✅ Accurate autocomplete for CUDA functions (`cudaMalloc`, `cudaMemcpy`, etc.)
- ✅ Go-to-definition works for `cuda_runtime.h` and device code
- ✅ Hover documentation for CUDA APIs
- ✅ Error checking with exact build flags
- ✅ No manual configuration of include paths needed

**Documentation:**
- **Quick Start**: See [`INTELLISENSE_QUICKSTART.md`](INTELLISENSE_QUICKSTART.md) (5 min read)
- **Full Guide**: See [`INTELLISENSE_SETUP.md`](INTELLISENSE_SETUP.md) (complete troubleshooting)

**Keep IntelliSense Fresh:**
```bash
# Re-run whenever you change build flags or add files
make compile_commands
```

---

## 📝 Running To-Do List
- [ ] Test and Finish flash-attn, right naive tests + work on batched flash attention
    - [ ] write a transpose kernel to transpose heads
    - [ ] write a repeat_interleave() function to test the function repeating across a certain dimension
    - [ ] how to implement batched flash attention?
- [ ] Test and finish RoPE
- [ ] Test and Finish SwiGLU / FFn
- [ ] Implement safetensors loading from Huggingface
- [ ] Implement general n-dimensional softmax, RMSNorm kernel for non-last dimension
- [ ] Write more comprehensive unit tests for softmax and RMSNorm (edge cases, >2D, non-contiguous)
- [ ] Add NVTXRange and NVML utils
- [ ] Add error handling and reporting for CUDA kernel launches
- [ ] Add CI for build and test (GitHub Actions)
- [ ] Refactor kernel launch heuristics for better shared memory/block size selection

## Large Todos
- [ ] Benchmark full inference against Pytorch
- [ ] Implement backward kernels