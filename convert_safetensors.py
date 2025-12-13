from safetensors import safe_open
import os
import argparse
from pathlib import Path
import struct
from enum import Enum
import torch
from tqdm import tqdm

class GGMLType(Enum):
    F32 = 0
    F16 = 1
    BF16 = 2
    Q4_0 = 3
    Q4_1 = 4
    Q5_0 = 6
    Q5_1 = 7
    Q8_0 = 8
    FP8 = 9


class ModelType(Enum):
    QWEN2 = 1
    QWEN2MOE = 2
    QWEN3_NEXT = 3


GGML_MEM_ALIGN = 16

def to_ggml_type(dtype: torch.dtype) -> GGMLType:
    if dtype == torch.float32:
        return GGMLType.F32
    elif dtype == torch.float16:
        return GGMLType.F16
    elif dtype == torch.bfloat16:
        return GGMLType.BF16
    elif dtype == torch.float8_e4m3fn:
        return GGMLType.FP8
    else:
        raise NotImplementedError(f"Cannot convert dtype {dtype} to GGMLType")

def dump_tensor(f, name: str, tensor: torch.Tensor, ggml_type: GGMLType):

    # tensor name
    f.write(struct.pack("i", len(name.encode())))
    f.write(name.encode())

    # tensor shape & dtype
    f.write(struct.pack("i" * (2 + tensor.ndim), tensor.ndim, *tensor.shape, ggml_type.value))

    # tensor data

    # align address
    aligned_pos = (f.tell() + (GGML_MEM_ALIGN - 1)) // GGML_MEM_ALIGN * GGML_MEM_ALIGN
    f.seek(aligned_pos)
    if ggml_type == GGMLType.BF16:
        tensor.view(torch.int16).cpu().numpy().tofile(f)
    elif ggml_type == GGMLType.FP8:
        tensor.view(torch.int8).cpu().numpy().tofile(f)
    else:
        tensor.numpy().tofile(f)





class Qwen3NextConverter:
    MODEL_TYPE = ModelType.QWEN3_NEXT

    @classmethod
    def convert(cls, f, model_path):
        f.write(b"ggml")  # magic
        f.write(struct.pack("ii", cls.MODEL_TYPE.value, 1))  # model type & version
        files = os.listdir(model_path)
        model_weights = []
        for file in files:
            if file.endswith(".safetensors"):
                model_weights.append(file)
        sorted_model_weights = sorted(model_weights)
        for model_weight in model_weights:
            with safe_open(os.path.join(model_path, model_weight), framework="pt", device="cpu") as sf:
                for k in list(sf.keys()):
                    t = sf.get_tensor(k)
                    print("Dumping tensor: ", k, t.dtype, t.shape)
                    dump_tensor(f, k, t, to_ggml_type(t.dtype))

if __name__ == "__main__":
    parser = argparse.ArgumentParser("model-convert")
    parser.add_argument(
        "-i",
        "--model_name_or_path",
        default="Qwen/Qwen1.5-1.8B-Chat",  # Qwen/Qwen1.5-7B-Chat; meta-llama/Meta-Llama-3-8B-Instruct
        type=str,
        help="Model name or path used in AutoModel.from_pretrained",
    )
    parser.add_argument(
        "-o", "--save_path", default="qwen2_1.8b-ggml.bin", type=Path, help="Path to save the generated GGML model"
    )
    args = parser.parse_args()

    print("Converting model to GGML format...")
    with open(args.save_path, "wb") as f:
        Qwen3NextConverter.convert(f, args.model_name_or_path)
    print("Model converted successfully!")