# tiny_infer API Reference

## Directory Structure

```
src/api/
├── tiny_infer.h          # Main header (includes everything)
├── API.md                # This file
│
├── ops/                  # Low-level kernel operations
│   ├── matmul.h          # GEMM (BF16, FP8, quantized)
│   ├── attention.h       # Attention kernels
│   ├── normalization.h   # RMSNorm
│   ├── activation.h      # SwiGLU
│   ├── elementwise.h     # Add, cast, permute
│   ├── embedding.h       # Token embedding lookup
│   ├── position.h        # RoPE
│   └── sampling.h        # Softmax, greedy decode
│
├── nn/                   # Neural network building blocks
│   └── layers.h          # Linear, Embedding, RMSNorm, MLP, Attention
│
├── models/               # Complete model implementations
│   └── qwen.h            # Qwen2, Qwen3-Next
│
├── inference/            # Inference utilities
│   └── cache.h           # KV cache management
│
├── data/                 # Data handling
│   ├── tensor.h          # Tensor class, dtypes, factory functions
│   ├── tokenizer.h       # Tokenization, chat templates
│   └── dataloader.h      # Training data loading
│
└── runtime/              # Runtime utilities
    ├── device.h          # StreamPool, NVTX, error macros
    └── jit.h             # JIT compilation, FP8 GEMM
```

## Quick Reference

### Namespaces

| Namespace | Purpose |
|-----------|---------|
| `tiny_infer::ops` | Low-level kernel operations |
| `tiny_infer::nn` | Neural network layers |
| `tiny_infer::models` | Complete model architectures |
| `tiny_infer::inference` | Inference utilities (KV cache) |
| `tiny_infer::data` | Tensor, tokenizer, dataloader |
| `tiny_infer::data::custom` | Tensor class and factories |
| `tiny_infer::runtime` | Device, streams, JIT |
| `tiny_infer::runtime::jit` | JIT compilation |

### Key Types

| Type | Header | Description |
|------|--------|-------------|
| `Tensor` | `data/tensor.h` | Core tensor class |
| `Weight` | `data/tensor.h` | Weight with optional FP8 scale |
| `TensorDType` | `data/tensor.h` | Data type enum (FP32, BF16, FP8, etc.) |
| `StreamPool` | `runtime/device.h` | CUDA stream management |
| `KVCache` | `inference/cache.h` | KV cache for generation |
| `TokenizerShell` | `data/tokenizer.h` | Tokenizer with chat template |

### Key Functions

#### GEMM Operations (`ops/matmul.h`)
```cpp
// Standard GEMM
matmul(handle, A, B, C, D, &alpha, &beta, bias, stream, ...);

// FP8 quantized GEMM
quantized_matmul(handle, A, B, A_scale, B_scale, C, D, &alpha, &beta, ...);

// JIT FP8 GEMM
runtime::jit::fp8_gemm({act, act_scale}, {weight, weight_scale}, output, ...);
```

#### Tensor Operations (`data/tensor.h`)
```cpp
auto t = custom::empty({32, 128, 768}, TensorDType::BF16, 0);
auto t = custom::zeros({32, 768}, TensorDType::FP32, 0);
auto t = custom::full({128}, 1.0f, 0);
auto t = custom::from_torch_tensor(torch_tensor);
auto slice = tensor[{0, Slice(0, 64), Ellipsis}];
```

#### Model Loading (`models/qwen.h`)
```cpp
auto model = Qwen2Model::load_qwen2_model("/path/to/model", 0);
model->organize_model();
auto logits = model->forward(input, cache, handle, workspace, ws_size, streams);
auto output = model->generate(input, handle, workspace, ws_size, streams, 100, true);
```

#### Tokenization (`data/tokenizer.h`)
```cpp
auto tok = init_tokenizer("/path/to/model");
add_tokenizer_config(tok, "/path/to/tokenizer_config.json");
auto ids = encode(tok.tokenizer, "Hello!");
auto text = decode(tok.tokenizer, ids);
auto result = apply_chat_template(tok, conversations, streams, true, true, false);
```

## pybind11 Integration

When ready to expose to Python, each header in `src/api/` maps to a Python submodule:

```python
import tiny_infer

# Maps to src/api/ops/matmul.h
tiny_infer.ops.matmul(...)
tiny_infer.ops.quantized_matmul(...)
tiny_infer.ops.fp8_gemm(...)

# Maps to src/api/data/tensor.h
t = tiny_infer.data.empty([32, 128], tiny_infer.BF16, 0)

# Maps to src/api/models/qwen.h
model = tiny_infer.models.Qwen2Model.load("/path", 0)
```

The binding file would look like:
```cpp
PYBIND11_MODULE(tiny_infer, m) {
    auto ops = m.def_submodule("ops");
    ops.def("matmul", &matmul, ...);
    ops.def("quantized_matmul", &quantized_matmul, ...);

    auto data = m.def_submodule("data");
    py::class_<custom::Tensor>(data, "Tensor")
        .def("empty", &custom::empty)
        ...;

    auto models = m.def_submodule("models");
    py::class_<Qwen2Model>(models, "Qwen2Model")
        .def_static("load", &Qwen2Model::load_qwen2_model)
        ...;
}
```
