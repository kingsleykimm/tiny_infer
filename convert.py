"""
Convert Hugging Face Qwen and LLama models to GGML format
Copied from: https://github.com/yvonwin/qwen2.cpp/blob/master/qwen_cpp/convert.py
"""
import argparse
import platform
import struct
import sys
from enum import Enum
from pathlib import Path
from typing import BinaryIO

import torch
from tabulate import tabulate
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

GGML_QK8_0 = 32
GGML_QK4_0 = 32
GGML_QK4_1 = 32
GGML_QK5_0 = 32
GGML_QK5_1 = 32

GGML_MEM_ALIGN = 16

if platform.system() == "Darwin":
    # cpm_kernels doesn't support macOS but transformers will check missing packages, so mock it
    sys.modules["cpm_kernels"] = object()


class GGMLType(Enum):
    F32 = 0
    F16 = 1
    BF16 = 2
    Q4_0 = 3
    Q4_1 = 4
    Q5_0 = 6
    Q5_1 = 7
    Q8_0 = 8


class ModelType(Enum):
    QWEN2 = 1
    QWEN2MOE = 2
    Llama3 = 3


def quantize_q8_0(tensor: torch.Tensor) -> torch.CharTensor:
    # equivalent to ggml_quantize_q8_0 in ggml.c
    assert tensor.shape[1] % GGML_QK8_0 == 0
    tensor = tensor.view(-1, GGML_QK8_0)
    scale = tensor.abs().max(dim=-1, keepdim=True).values / ((1 << 7) - 1)
    tensor = (tensor / scale).round().clamp(min=-128, max=127).char()
    # add scale into each block
    tensor = torch.cat((scale.half().view(torch.int8), tensor), dim=-1)
    return tensor


def quantize_q4_0(tensor: torch.Tensor) -> torch.CharTensor:
    # equivalent to ggml_quantize_q4_0 in ggml.c
    assert tensor.shape[1] % GGML_QK4_0 == 0
    tensor = tensor.view(-1, GGML_QK4_0)
    abs_max_indices = tensor.abs().max(dim=-1, keepdim=True).indices
    max_values = torch.take_along_dim(tensor, abs_max_indices, dim=-1)
    scale = max_values / -8
    tensor = (tensor / scale + 8).round().clamp(min=0, max=15).char()
    # compress two int4 weights into an int8
    tensor = tensor[:, :16] | (tensor[:, 16:] << 4)
    # add scale into each block
    tensor = torch.cat((scale.half().view(torch.int8), tensor), dim=-1)
    return tensor


def quantize_q4_1(tensor: torch.Tensor) -> torch.CharTensor:
    # equivalent to ggml_quantize_q4_1 in ggml.c
    assert tensor.shape[1] % GGML_QK4_1 == 0
    tensor = tensor.view(-1, GGML_QK4_1)
    min_vals = tensor.min(dim=-1, keepdim=True).values
    max_vals = tensor.max(dim=-1, keepdim=True).values
    scale = (max_vals - min_vals) / ((1 << 4) - 1)
    tensor = ((tensor - min_vals) / scale).round().clamp(min=0, max=15).char()
    # compress two int4 weights into an int8
    tensor = tensor[:, :16] | (tensor[:, 16:] << 4)
    # add scale & min into each block
    tensor = torch.cat((scale.half().view(torch.int8), min_vals.half().view(torch.int8), tensor), dim=-1)
    return tensor


def quantize_q5_0(tensor: torch.Tensor) -> torch.CharTensor:
    # equivalent to ggml_quantize_q5_0 in ggml.c
    assert tensor.shape[1] % GGML_QK5_0 == 0
    tensor = tensor.view(-1, GGML_QK5_0)
    abs_max_indices = tensor.abs().max(dim=-1, keepdim=True).indices
    max_values = torch.take_along_dim(tensor, abs_max_indices, dim=-1)
    scale = max_values / -16
    tensor = (tensor / scale + 16).round().clamp(min=0, max=31).char()
    qs = (tensor[:, :16] & 0x0F) | (tensor[:16:] << 4)
    qh = torch.zeros(tensor.shape[:-1], dtype=torch.int32)
    for i in range(32):
        qh |= ((tensor[:, i] & 0x10) >> 4).int() << i

    # add scale into each block
    tensor = torch.cat((scale.half().view(torch.int8), qh[..., None].view(torch.int8), qs), dim=-1)
    return tensor


def quantize_q5_1(tensor: torch.Tensor) -> torch.CharTensor:
    # equivalent to ggml_quantize_q5_1 in ggml.c
    assert tensor.shape[1] % GGML_QK5_1 == 0
    tensor = tensor.view(-1, GGML_QK5_1)
    min_vals = tensor.min(dim=-1, keepdim=True).values
    max_vals = tensor.max(dim=-1, keepdim=True).values
    scale = (max_vals - min_vals) / ((1 << 5) - 1)
    tensor = ((tensor - min_vals) / scale).round().clamp(min=0, max=31).char()
    qs = (tensor[:, :16] & 0x0F) | (tensor[:, 16:] << 4)
    qh = torch.zeros(tensor.shape[:-1], dtype=torch.int32)
    for i in range(32):
        qh |= ((tensor[:, i] & 0x10) >> 4).int() << i

    # add scale & min into each block
    tensor = torch.cat(
        (scale.half().view(torch.int8), min_vals.half().view(torch.int8), qh[..., None].view(torch.int8), qs), dim=-1
    )
    return tensor


def dump_tensor(f, name: str, tensor: torch.Tensor, ggml_type: GGMLType):
    assert tensor.dtype == torch.float32

    # tensor name
    f.write(struct.pack("i", len(name.encode())))
    f.write(name.encode())

    # tensor shape & dtype
    f.write(struct.pack("i" * (2 + tensor.ndim), tensor.ndim, *tensor.shape, ggml_type.value))

    # tensor data
    if ggml_type == GGMLType.F32:
        tensor = tensor.float()
    elif ggml_type == GGMLType.F16:
        tensor = tensor.half()
    elif ggml_type == GGMLType.BF16:
        tensor = tensor.bfloat16()
    elif ggml_type == GGMLType.Q8_0:
        tensor = quantize_q8_0(tensor)
    elif ggml_type == GGMLType.Q4_0:
        tensor = quantize_q4_0(tensor)
    elif ggml_type == GGMLType.Q4_1:
        tensor = quantize_q4_1(tensor)
    elif ggml_type == GGMLType.Q5_0:
        tensor = quantize_q5_0(tensor)
    elif ggml_type == GGMLType.Q5_1:
        tensor = quantize_q5_1(tensor)
    else:
        raise NotImplementedError(f"Cannot dump tensor of dtype {tensor.dtype}")

    # align address
    aligned_pos = (f.tell() + (GGML_MEM_ALIGN - 1)) // GGML_MEM_ALIGN * GGML_MEM_ALIGN
    f.seek(aligned_pos)
    if ggml_type == GGMLType.BF16:
        tensor.view(torch.int16).numpy().tofile(f)
    else:
        tensor.numpy().tofile(f)


def dump_state_dict(f, weight_names, state_dict, ggml_type):
    tensor_info = []
    for name in tqdm(weight_names, desc="Processing model states"):
        tensor = state_dict[name]
        if tensor.ndim == 2:
            # 2d weight: should quantize it if needed

            # step 1: de-quantize it back to float32
            tensor = tensor.float()

            # step 2: quantize it into ggml format
            tensor_ggml_type = ggml_type
        else:
            # 1d weight: convert it to float32
            assert tensor.ndim == 1
            tensor = tensor.float()
            tensor_ggml_type = GGMLType.F32

        dump_tensor(f, name, tensor, tensor_ggml_type)
        tensor_info.append((name, tensor.shape, tensor_ggml_type.name))

    print(tabulate(tensor_info, headers=["name", "shape", "dtype"], tablefmt="psql"))


class QwenConverter:
    @classmethod
    def convert(cls, f, model, tokenizer, ggml_type):
        f.write(b"ggml")  # magic
        cls.dump_config(f, model.config, model.generation_config, tokenizer, ggml_type)
        cls.dump_model(f, model, ggml_type)

    @staticmethod
    def dump_config(f, config, generation_config, tokenizer, ggml_type):
        config_values = [
            ggml_type.value,
            config.vocab_size,
            config.hidden_size,
            config.num_attention_heads,
            config.num_attention_heads,
            config.num_hidden_layers,
            config.intermediate_size,
            config.seq_length,
            generation_config.eos_token_id,
            generation_config.pad_token_id,
            generation_config.bos_token_id,
            config.rope_theta,
        ]
        f.write(struct.pack("i" * len(config_values), *config_values))

    @staticmethod
    def dump_model(f, model, ggml_type):
        weight_names = ["transformer.wte.weight"]
        for i in range(model.config.num_hidden_layers):
            weight_names += [
                f"transformer.h.{i}.ln_1.weight",
                f"transformer.h.{i}.attn.c_attn.weight",
                f"transformer.h.{i}.attn.c_attn.bias",
                f"transformer.h.{i}.attn.c_proj.weight",
                f"transformer.h.{i}.ln_2.weight",
                f"transformer.h.{i}.mlp.w1.weight",
                f"transformer.h.{i}.mlp.w2.weight",
                f"transformer.h.{i}.mlp.c_proj.weight",
            ]
        weight_names += [
            "transformer.ln_f.weight",
            "lm_head.weight",
        ]
        dump_state_dict(f, weight_names, model.state_dict(), ggml_type)


class Llama3Converter:
    """
    qkv has no bias
    """

    MODEL_TYPE = ModelType.Llama3

    @classmethod
    def convert(cls, f, model, tokenizer, ggml_type):
        f.write(b"ggml")  # magic
        f.write(struct.pack("ii", cls.MODEL_TYPE.value, 1))  # model type & version
        cls.dump_config(
            f, model.config, model.generation_config, tokenizer, ggml_type
        )  # generation_config is not use now.
        cls.dump_model(f, model, ggml_type)

    @staticmethod
    def dump_config(f, config, generation_config, tokenizer, ggml_type):
        config_values = [
            ggml_type.value,
            config.vocab_size,
            config.hidden_size,
            config.num_attention_heads,
            config.num_key_value_heads,
            config.num_hidden_layers,
            config.intermediate_size,
            config.max_position_embeddings,
            config.eos_token_id,  # <|end_of_text|> 128001
            config.eos_token_id,  # llama3 no pad, so not use actually
            config.bos_token_id,  # <|begin_of_text|> 128000
            generation_config.eos_token_id[1]
            if isinstance(generation_config.eos_token_id, list)
            else 128009,  # <|eot_id|> 128009
        ]
        f.write(struct.pack("i" * len(config_values), *config_values))

    @staticmethod
    def dump_model(f, model, ggml_type):
        weight_names = ["model.embed_tokens.weight"]
        for i in range(model.config.num_hidden_layers):
            weight_names += [
                f"model.layers.{i}.input_layernorm.weight",
                f"model.layers.{i}.self_attn.q_proj.weight",
                f"model.layers.{i}.self_attn.k_proj.weight",
                f"model.layers.{i}.self_attn.v_proj.weight",
                f"model.layers.{i}.self_attn.o_proj.weight",
                f"model.layers.{i}.post_attention_layernorm.weight",
                f"model.layers.{i}.mlp.gate_proj.weight",
                f"model.layers.{i}.mlp.up_proj.weight",
                f"model.layers.{i}.mlp.down_proj.weight",
            ]

        weight_names += [
            "model.norm.weight",
            "lm_head.weight",
        ]
        # print(len(weight_names)) // 8b: 291
        dump_state_dict(f, weight_names, model.state_dict(), ggml_type)


class Qwen2Converter:
    MODEL_TYPE = ModelType.QWEN2

    @classmethod
    def convert(cls, f, model, tokenizer, ggml_type):
        f.write(b"ggml")  # magic
        f.write(struct.pack("ii", cls.MODEL_TYPE.value, 1))  # model type & version
        cls.dump_config(
            f, model.config, model.generation_config, tokenizer, ggml_type
        )  # generation_config is not use now.
        cls.dump_model(f, model, ggml_type)

    @staticmethod
    def dump_config(f, config, generation_config, tokenizer, ggml_type):
        config_values = [
            ggml_type.value,
            config.vocab_size,
            config.hidden_size,
            config.num_attention_heads,
            config.num_key_value_heads,
            config.num_hidden_layers,
            config.intermediate_size,
            config.max_position_embeddings,
            config.eos_token_id,  # eos 151645
            generation_config.pad_token_id,  # pad 151643
            generation_config.bos_token_id,  # im_start 151644
            config.rope_theta,
            config.rms_norm_eps,
        ]
        print(config_values)
        f.write(struct.pack("i" * (len(config_values) - 2),  *(config_values[:-2])))
        f.write(struct.pack("f", config_values[-2]))
        f.write(struct.pack("f", config_values[-1]))

    @staticmethod
    def dump_model(f, model, ggml_type):
        weight_names = ["model.embed_tokens.weight"]
        for i in range(model.config.num_hidden_layers):
            weight_names += [
                f"model.layers.{i}.input_layernorm.weight",
                f"model.layers.{i}.self_attn.q_proj.weight",
                f"model.layers.{i}.self_attn.q_proj.bias",
                f"model.layers.{i}.self_attn.k_proj.weight",
                f"model.layers.{i}.self_attn.k_proj.bias",
                f"model.layers.{i}.self_attn.v_proj.weight",
                f"model.layers.{i}.self_attn.v_proj.bias",
                f"model.layers.{i}.self_attn.o_proj.weight",
                f"model.layers.{i}.post_attention_layernorm.weight",
                f"model.layers.{i}.mlp.gate_proj.weight",
                f"model.layers.{i}.mlp.up_proj.weight",
                f"model.layers.{i}.mlp.down_proj.weight",
            ]

        weight_names += [
            "model.norm.weight",
            "lm_head.weight",
        ]
        print(len(weight_names))
        dump_state_dict(f, weight_names, model.state_dict(), ggml_type)


class Qwen2MOEConverter:
    MODEL_TYPE = ModelType.QWEN2MOE

    @classmethod
    def convert(cls, f, model, tokenizer, ggml_type):
        f.write(b"ggml")  # magic
        f.write(struct.pack("ii", cls.MODEL_TYPE.value, 1))  # model type & version
        cls.dump_config(
            f, model.config, model.generation_config, tokenizer, ggml_type
        )  # generation_config is not use now.
        cls.dump_model(f, model, ggml_type)

    @staticmethod
    def dump_config(f, config, generation_config, tokenizer, ggml_type):
        config_values = [
            ggml_type.value,
            config.vocab_size,
            config.hidden_size,
            config.num_attention_heads,
            config.num_key_value_heads,
            config.num_hidden_layers,
            config.intermediate_size,
            tokenizer.model_max_length,
            config.eos_token_id,  # eos 151645
            list(tokenizer.added_tokens_decoder.keys())[0],  # pad 151643
            list(tokenizer.added_tokens_decoder.keys())[1],  # im_start 151644
            list(tokenizer.added_tokens_decoder.keys())[2],  # im_end 151645
            config.moe_intermediate_size,
            config.shared_expert_intermediate_size,
            config.num_experts,
            config.num_experts_per_tok,
            1 if config.norm_topk_prob else 0,
        ]
        f.write(struct.pack("i" * len(config_values), *config_values))

    @staticmethod
    def dump_model(f, model, ggml_type):
        weight_names = ["model.embed_tokens.weight"]
        for i in range(model.config.num_hidden_layers):
            weight_names += [
                f"model.layers.{i}.input_layernorm.weight",
                f"model.layers.{i}.self_attn.q_proj.weight",
                f"model.layers.{i}.self_attn.q_proj.bias",
                f"model.layers.{i}.self_attn.k_proj.weight",
                f"model.layers.{i}.self_attn.k_proj.bias",
                f"model.layers.{i}.self_attn.v_proj.weight",
                f"model.layers.{i}.self_attn.v_proj.bias",
                f"model.layers.{i}.self_attn.o_proj.weight",
                f"model.layers.{i}.post_attention_layernorm.weight",
                f"model.layers.{i}.mlp.gate.weight",
            ]
            for j in range(model.num_experts):
                weight_names += [
                    f"model.layers.{i}.mlp.experts.{j}.gate_proj.weight",
                    f"model.layers.{i}.mlp.experts.{j}.up_proj.weight",
                    f"model.layers.{i}.mlp.experts.{j}.down_proj.weight",
                ]
            weight_names += [
                f"model.layers.{i}.mlp.shared_expert.gate_proj.weight",
                f"model.layers.{i}.mlp.shared_expert.up_proj.weight",
                f"model.layers.{i}.mlp.shared_expert.down_proj.weight",
                f"model.layers.{i}.mlp.shared_expert_gate.weight",
            ]
        weight_names += [
            "model.norm.weight",
            "lm_head.weight",
        ]
        print(len(weight_names))  # 4659
        dump_state_dict(f, weight_names, model.state_dict(), ggml_type)


class CodeQwenConverter:
    # This model has the same architecture as the base model 'qwen2'. However, the tokenizer has been changed from 'tiketoken' to 'sentencepiece'.
    MODEL_TYPE = ModelType.QWEN2

    @classmethod
    def convert(cls, f, model, tokenizer, ggml_type):
        f.write(b"ggml")  # magic
        f.write(struct.pack("ii", cls.MODEL_TYPE.value, 1))  # model type & version
        cls.dump_config(
            f, model.config, model.generation_config, tokenizer, ggml_type
        )  # generation_config is not use now.
        cls.dump_model(f, model, ggml_type)

    @staticmethod
    def dump_config(f, config, generation_config, tokenizer, ggml_type):
        config_values = [
            ggml_type.value,
            config.vocab_size,
            config.hidden_size,
            config.num_attention_heads,
            config.num_key_value_heads,
            config.num_hidden_layers,
            config.intermediate_size,
            config.seq_length,
            generation_config.eos_token_id[0],  # eos_token_id[2, 4]
            generation_config.pad_token_id,  # 92298
            list(tokenizer.added_tokens_decoder.keys())[3],  # 3  <|im_start|>
            list(tokenizer.added_tokens_decoder.keys())[4],  # 4  <|im_end|>
        ]
        f.write(struct.pack("i" * len(config_values), *config_values))

    @staticmethod
    def dump_model(f, model, ggml_type):
        weight_names = ["model.embed_tokens.weight"]
        for i in range(model.config.num_hidden_layers):
            weight_names += [
                f"model.layers.{i}.input_layernorm.weight",
                f"model.layers.{i}.self_attn.q_proj.weight",
                f"model.layers.{i}.self_attn.q_proj.bias",
                f"model.layers.{i}.self_attn.k_proj.weight",
                f"model.layers.{i}.self_attn.k_proj.bias",
                f"model.layers.{i}.self_attn.v_proj.weight",
                f"model.layers.{i}.self_attn.v_proj.bias",
                f"model.layers.{i}.self_attn.o_proj.weight",
                f"model.layers.{i}.post_attention_layernorm.weight",
                f"model.layers.{i}.mlp.gate_proj.weight",
                f"model.layers.{i}.mlp.up_proj.weight",
                f"model.layers.{i}.mlp.down_proj.weight",
            ]

        weight_names += [
            "model.norm.weight",
            "lm_head.weight",
        ]
        print(len(weight_names))
        dump_state_dict(f, weight_names, model.state_dict(), ggml_type)


def convert(f: BinaryIO, model_name_or_path: str, dtype: str = "q4_0"):
    ggml_type = GGMLType[dtype.upper()]

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
    model = AutoModelForCausalLM.from_pretrained(model_name_or_path)

    # print(model)
    # state_dict = model.state_dict()
    # keys = state_dict.keys()
    # print(keys)
    # print(state_dict)
    # print(len(state_dict))

    # print(model.config.eos_token_id) # 151645
    # print(model.generation_config)
    # print(tokenizer.model_max_length)

    if model.config.architectures[0] == "Qwen2ForCausalLM":
        if "Code" not in model_name_or_path:
            print("Convert Qwen1.5")
            Qwen2Converter.convert(f, model, tokenizer, ggml_type)
        else:
            print("Convert CodeQwen1.5")
            CodeQwenConverter.convert(f, model, tokenizer, ggml_type)

    elif model.config.architectures[0] == "Qwen2MoeForCausalLM":
        print("Convert Qwen1.5-Moe")
        Qwen2MOEConverter.convert(f, model, tokenizer, ggml_type)

    elif model.config.architectures[0] == "LlamaForCausalLM":
        print("Convert Llama3")
        Llama3Converter.convert(f, model, tokenizer, ggml_type)
    else:
        print("Warning: Qwen1 is not supported now")
        QwenConverter.convert(f, model, tokenizer, ggml_type)


def main():
    parser = argparse.ArgumentParser("qwen-convert")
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
    parser.add_argument(
        "-t",
        "--type",
        default="q4_0",
        type=str,
        choices=["f32", "f16", "bf16", "q8_0", "q4_0", "q4_1", "q5_0", "q5_1"],
        help="GGML model quantization type",
    )
    args = parser.parse_args()

    with open(args.save_path, "wb") as f:
        convert(f, args.model_name_or_path, dtype=args.type)

    print(f"GGML model saved to {args.save_path}")


if __name__ == "__main__":
    main()


"""
Qwen2.5-0.5B-Instruct
 name                                            | shape                     | dtype   |
|-------------------------------------------------+---------------------------+---------|
| model.embed_tokens.weight                       | torch.Size([151936, 896]) | BF16    |
| model.layers.0.input_layernorm.weight           | torch.Size([896])         | F32     |
| model.layers.0.self_attn.q_proj.weight          | torch.Size([896, 896])    | BF16    |
| model.layers.0.self_attn.q_proj.bias            | torch.Size([896])         | F32     |
| model.layers.0.self_attn.k_proj.weight          | torch.Size([128, 896])    | BF16    |
| model.layers.0.self_attn.k_proj.bias            | torch.Size([128])         | F32     |
| model.layers.0.self_attn.v_proj.weight          | torch.Size([128, 896])    | BF16    |
| model.layers.0.self_attn.v_proj.bias            | torch.Size([128])         | F32     |
| model.layers.0.self_attn.o_proj.weight          | torch.Size([896, 896])    | BF16    |
| model.layers.0.post_attention_layernorm.weight  | torch.Size([896])         | F32     |
| model.layers.0.mlp.gate_proj.weight             | torch.Size([4864, 896])   | BF16    |
| model.layers.0.mlp.up_proj.weight               | torch.Size([4864, 896])   | BF16    |
| model.layers.0.mlp.down_proj.weight             | torch.Size([896, 4864])   | BF16    |
| model.layers.1.input_layernorm.weight           | torch.Size([896])         | F32     |
| model.layers.1.self_attn.q_proj.weight          | torch.Size([896, 896])    | BF16    |
| model.layers.1.self_attn.q_proj.bias            | torch.Size([896])         | F32     |
| model.layers.1.self_attn.k_proj.weight          | torch.Size([128, 896])    | BF16    |
| model.layers.1.self_attn.k_proj.bias            | torch.Size([128])         | F32     |
| model.layers.1.self_attn.v_proj.weight          | torch.Size([128, 896])    | BF16    |
| model.layers.1.self_attn.v_proj.bias            | torch.Size([128])         | F32     |
| model.layers.1.self_attn.o_proj.weight          | torch.Size([896, 896])    | BF16    |
| model.layers.1.post_attention_layernorm.weight  | torch.Size([896])         | F32     |
| model.layers.1.mlp.gate_proj.weight             | torch.Size([4864, 896])   | BF16    |
| model.layers.1.mlp.up_proj.weight               | torch.Size([4864, 896])   | BF16    |
| model.layers.1.mlp.down_proj.weight             | torch.Size([896, 4864])   | BF16    |
| model.layers.2.input_layernorm.weight           | torch.Size([896])         | F32     |
| model.layers.2.self_attn.q_proj.weight          | torch.Size([896, 896])    | BF16    |
| model.layers.2.self_attn.q_proj.bias            | torch.Size([896])         | F32     |
| model.layers.2.self_attn.k_proj.weight          | torch.Size([128, 896])    | BF16    |
| model.layers.2.self_attn.k_proj.bias            | torch.Size([128])         | F32     |
| model.layers.2.self_attn.v_proj.weight          | torch.Size([128, 896])    | BF16    |
| model.layers.2.self_attn.v_proj.bias            | torch.Size([128])         | F32     |
| model.layers.2.self_attn.o_proj.weight          | torch.Size([896, 896])    | BF16    |
| model.layers.2.post_attention_layernorm.weight  | torch.Size([896])         | F32     |
| model.layers.2.mlp.gate_proj.weight             | torch.Size([4864, 896])   | BF16    |
| model.layers.2.mlp.up_proj.weight               | torch.Size([4864, 896])   | BF16    |
| model.layers.2.mlp.down_proj.weight             | torch.Size([896, 4864])   | BF16    |
| model.layers.3.input_layernorm.weight           | torch.Size([896])         | F32     |
| model.layers.3.self_attn.q_proj.weight          | torch.Size([896, 896])    | BF16    |
| model.layers.3.self_attn.q_proj.bias            | torch.Size([896])         | F32     |
| model.layers.3.self_attn.k_proj.weight          | torch.Size([128, 896])    | BF16    |
| model.layers.3.self_attn.k_proj.bias            | torch.Size([128])         | F32     |
| model.layers.3.self_attn.v_proj.weight          | torch.Size([128, 896])    | BF16    |
| model.layers.3.self_attn.v_proj.bias            | torch.Size([128])         | F32     |
| model.layers.3.self_attn.o_proj.weight          | torch.Size([896, 896])    | BF16    |
| model.layers.3.post_attention_layernorm.weight  | torch.Size([896])         | F32     |
| model.layers.3.mlp.gate_proj.weight             | torch.Size([4864, 896])   | BF16    |
| model.layers.3.mlp.up_proj.weight               | torch.Size([4864, 896])   | BF16    |
| model.layers.3.mlp.down_proj.weight             | torch.Size([896, 4864])   | BF16    |
| model.layers.4.input_layernorm.weight           | torch.Size([896])         | F32     |
| model.layers.4.self_attn.q_proj.weight          | torch.Size([896, 896])    | BF16    |
| model.layers.4.self_attn.q_proj.bias            | torch.Size([896])         | F32     |
| model.layers.4.self_attn.k_proj.weight          | torch.Size([128, 896])    | BF16    |
| model.layers.4.self_attn.k_proj.bias            | torch.Size([128])         | F32     |
| model.layers.4.self_attn.v_proj.weight          | torch.Size([128, 896])    | BF16    |
| model.layers.4.self_attn.v_proj.bias            | torch.Size([128])         | F32     |
| model.layers.4.self_attn.o_proj.weight          | torch.Size([896, 896])    | BF16    |
| model.layers.4.post_attention_layernorm.weight  | torch.Size([896])         | F32     |
| model.layers.4.mlp.gate_proj.weight             | torch.Size([4864, 896])   | BF16    |
| model.layers.4.mlp.up_proj.weight               | torch.Size([4864, 896])   | BF16    |
| model.layers.4.mlp.down_proj.weight             | torch.Size([896, 4864])   | BF16    |
| model.layers.5.input_layernorm.weight           | torch.Size([896])         | F32     |
| model.layers.5.self_attn.q_proj.weight          | torch.Size([896, 896])    | BF16    |
| model.layers.5.self_attn.q_proj.bias            | torch.Size([896])         | F32     |
| model.layers.5.self_attn.k_proj.weight          | torch.Size([128, 896])    | BF16    |
| model.layers.5.self_attn.k_proj.bias            | torch.Size([128])         | F32     |
| model.layers.5.self_attn.v_proj.weight          | torch.Size([128, 896])    | BF16    |
| model.layers.5.self_attn.v_proj.bias            | torch.Size([128])         | F32     |
| model.layers.5.self_attn.o_proj.weight          | torch.Size([896, 896])    | BF16    |
| model.layers.5.post_attention_layernorm.weight  | torch.Size([896])         | F32     |
| model.layers.5.mlp.gate_proj.weight             | torch.Size([4864, 896])   | BF16    |
| model.layers.5.mlp.up_proj.weight               | torch.Size([4864, 896])   | BF16    |
| model.layers.5.mlp.down_proj.weight             | torch.Size([896, 4864])   | BF16    |
| model.layers.6.input_layernorm.weight           | torch.Size([896])         | F32     |
| model.layers.6.self_attn.q_proj.weight          | torch.Size([896, 896])    | BF16    |
| model.layers.6.self_attn.q_proj.bias            | torch.Size([896])         | F32     |
| model.layers.6.self_attn.k_proj.weight          | torch.Size([128, 896])    | BF16    |
| model.layers.6.self_attn.k_proj.bias            | torch.Size([128])         | F32     |
| model.layers.6.self_attn.v_proj.weight          | torch.Size([128, 896])    | BF16    |
| model.layers.6.self_attn.v_proj.bias            | torch.Size([128])         | F32     |
| model.layers.6.self_attn.o_proj.weight          | torch.Size([896, 896])    | BF16    |
| model.layers.6.post_attention_layernorm.weight  | torch.Size([896])         | F32     |
| model.layers.6.mlp.gate_proj.weight             | torch.Size([4864, 896])   | BF16    |
| model.layers.6.mlp.up_proj.weight               | torch.Size([4864, 896])   | BF16    |
| model.layers.6.mlp.down_proj.weight             | torch.Size([896, 4864])   | BF16    |
| model.layers.7.input_layernorm.weight           | torch.Size([896])         | F32     |
| model.layers.7.self_attn.q_proj.weight          | torch.Size([896, 896])    | BF16    |
| model.layers.7.self_attn.q_proj.bias            | torch.Size([896])         | F32     |
| model.layers.7.self_attn.k_proj.weight          | torch.Size([128, 896])    | BF16    |
| model.layers.7.self_attn.k_proj.bias            | torch.Size([128])         | F32     |
| model.layers.7.self_attn.v_proj.weight          | torch.Size([128, 896])    | BF16    |
| model.layers.7.self_attn.v_proj.bias            | torch.Size([128])         | F32     |
| model.layers.7.self_attn.o_proj.weight          | torch.Size([896, 896])    | BF16    |
| model.layers.7.post_attention_layernorm.weight  | torch.Size([896])         | F32     |
| model.layers.7.mlp.gate_proj.weight             | torch.Size([4864, 896])   | BF16    |
| model.layers.7.mlp.up_proj.weight               | torch.Size([4864, 896])   | BF16    |
| model.layers.7.mlp.down_proj.weight             | torch.Size([896, 4864])   | BF16    |
| model.layers.8.input_layernorm.weight           | torch.Size([896])         | F32     |
| model.layers.8.self_attn.q_proj.weight          | torch.Size([896, 896])    | BF16    |
| model.layers.8.self_attn.q_proj.bias            | torch.Size([896])         | F32     |
| model.layers.8.self_attn.k_proj.weight          | torch.Size([128, 896])    | BF16    |
| model.layers.8.self_attn.k_proj.bias            | torch.Size([128])         | F32     |
| model.layers.8.self_attn.v_proj.weight          | torch.Size([128, 896])    | BF16    |
| model.layers.8.self_attn.v_proj.bias            | torch.Size([128])         | F32     |
| model.layers.8.self_attn.o_proj.weight          | torch.Size([896, 896])    | BF16    |
| model.layers.8.post_attention_layernorm.weight  | torch.Size([896])         | F32     |
| model.layers.8.mlp.gate_proj.weight             | torch.Size([4864, 896])   | BF16    |
| model.layers.8.mlp.up_proj.weight               | torch.Size([4864, 896])   | BF16    |
| model.layers.8.mlp.down_proj.weight             | torch.Size([896, 4864])   | BF16    |
| model.layers.9.input_layernorm.weight           | torch.Size([896])         | F32     |
| model.layers.9.self_attn.q_proj.weight          | torch.Size([896, 896])    | BF16    |
| model.layers.9.self_attn.q_proj.bias            | torch.Size([896])         | F32     |
| model.layers.9.self_attn.k_proj.weight          | torch.Size([128, 896])    | BF16    |
| model.layers.9.self_attn.k_proj.bias            | torch.Size([128])         | F32     |
| model.layers.9.self_attn.v_proj.weight          | torch.Size([128, 896])    | BF16    |
| model.layers.9.self_attn.v_proj.bias            | torch.Size([128])         | F32     |
| model.layers.9.self_attn.o_proj.weight          | torch.Size([896, 896])    | BF16    |
| model.layers.9.post_attention_layernorm.weight  | torch.Size([896])         | F32     |
| model.layers.9.mlp.gate_proj.weight             | torch.Size([4864, 896])   | BF16    |
| model.layers.9.mlp.up_proj.weight               | torch.Size([4864, 896])   | BF16    |
| model.layers.9.mlp.down_proj.weight             | torch.Size([896, 4864])   | BF16    |
| model.layers.10.input_layernorm.weight          | torch.Size([896])         | F32     |
| model.layers.10.self_attn.q_proj.weight         | torch.Size([896, 896])    | BF16    |
| model.layers.10.self_attn.q_proj.bias           | torch.Size([896])         | F32     |
| model.layers.10.self_attn.k_proj.weight         | torch.Size([128, 896])    | BF16    |
| model.layers.10.self_attn.k_proj.bias           | torch.Size([128])         | F32     |
| model.layers.10.self_attn.v_proj.weight         | torch.Size([128, 896])    | BF16    |
| model.layers.10.self_attn.v_proj.bias           | torch.Size([128])         | F32     |
| model.layers.10.self_attn.o_proj.weight         | torch.Size([896, 896])    | BF16    |
| model.layers.10.post_attention_layernorm.weight | torch.Size([896])         | F32     |
| model.layers.10.mlp.gate_proj.weight            | torch.Size([4864, 896])   | BF16    |
| model.layers.10.mlp.up_proj.weight              | torch.Size([4864, 896])   | BF16    |
| model.layers.10.mlp.down_proj.weight            | torch.Size([896, 4864])   | BF16    |
| model.layers.11.input_layernorm.weight          | torch.Size([896])         | F32     |
| model.layers.11.self_attn.q_proj.weight         | torch.Size([896, 896])    | BF16    |
| model.layers.11.self_attn.q_proj.bias           | torch.Size([896])         | F32     |
| model.layers.11.self_attn.k_proj.weight         | torch.Size([128, 896])    | BF16    |
| model.layers.11.self_attn.k_proj.bias           | torch.Size([128])         | F32     |
| model.layers.11.self_attn.v_proj.weight         | torch.Size([128, 896])    | BF16    |
| model.layers.11.self_attn.v_proj.bias           | torch.Size([128])         | F32     |
| model.layers.11.self_attn.o_proj.weight         | torch.Size([896, 896])    | BF16    |
| model.layers.11.post_attention_layernorm.weight | torch.Size([896])         | F32     |
| model.layers.11.mlp.gate_proj.weight            | torch.Size([4864, 896])   | BF16    |
| model.layers.11.mlp.up_proj.weight              | torch.Size([4864, 896])   | BF16    |
| model.layers.11.mlp.down_proj.weight            | torch.Size([896, 4864])   | BF16    |
| model.layers.12.input_layernorm.weight          | torch.Size([896])         | F32     |
| model.layers.12.self_attn.q_proj.weight         | torch.Size([896, 896])    | BF16    |
| model.layers.12.self_attn.q_proj.bias           | torch.Size([896])         | F32     |
| model.layers.12.self_attn.k_proj.weight         | torch.Size([128, 896])    | BF16    |
| model.layers.12.self_attn.k_proj.bias           | torch.Size([128])         | F32     |
| model.layers.12.self_attn.v_proj.weight         | torch.Size([128, 896])    | BF16    |
| model.layers.12.self_attn.v_proj.bias           | torch.Size([128])         | F32     |
| model.layers.12.self_attn.o_proj.weight         | torch.Size([896, 896])    | BF16    |
| model.layers.12.post_attention_layernorm.weight | torch.Size([896])         | F32     |
| model.layers.12.mlp.gate_proj.weight            | torch.Size([4864, 896])   | BF16    |
| model.layers.12.mlp.up_proj.weight              | torch.Size([4864, 896])   | BF16    |
| model.layers.12.mlp.down_proj.weight            | torch.Size([896, 4864])   | BF16    |
| model.layers.13.input_layernorm.weight          | torch.Size([896])         | F32     |
| model.layers.13.self_attn.q_proj.weight         | torch.Size([896, 896])    | BF16    |
| model.layers.13.self_attn.q_proj.bias           | torch.Size([896])         | F32     |
| model.layers.13.self_attn.k_proj.weight         | torch.Size([128, 896])    | BF16    |
| model.layers.13.self_attn.k_proj.bias           | torch.Size([128])         | F32     |
| model.layers.13.self_attn.v_proj.weight         | torch.Size([128, 896])    | BF16    |
| model.layers.13.self_attn.v_proj.bias           | torch.Size([128])         | F32     |
| model.layers.13.self_attn.o_proj.weight         | torch.Size([896, 896])    | BF16    |
| model.layers.13.post_attention_layernorm.weight | torch.Size([896])         | F32     |
| model.layers.13.mlp.gate_proj.weight            | torch.Size([4864, 896])   | BF16    |
| model.layers.13.mlp.up_proj.weight              | torch.Size([4864, 896])   | BF16    |
| model.layers.13.mlp.down_proj.weight            | torch.Size([896, 4864])   | BF16    |
| model.layers.14.input_layernorm.weight          | torch.Size([896])         | F32     |
| model.layers.14.self_attn.q_proj.weight         | torch.Size([896, 896])    | BF16    |
| model.layers.14.self_attn.q_proj.bias           | torch.Size([896])         | F32     |
| model.layers.14.self_attn.k_proj.weight         | torch.Size([128, 896])    | BF16    |
| model.layers.14.self_attn.k_proj.bias           | torch.Size([128])         | F32     |
| model.layers.14.self_attn.v_proj.weight         | torch.Size([128, 896])    | BF16    |
| model.layers.14.self_attn.v_proj.bias           | torch.Size([128])         | F32     |
| model.layers.14.self_attn.o_proj.weight         | torch.Size([896, 896])    | BF16    |
| model.layers.14.post_attention_layernorm.weight | torch.Size([896])         | F32     |
| model.layers.14.mlp.gate_proj.weight            | torch.Size([4864, 896])   | BF16    |
| model.layers.14.mlp.up_proj.weight              | torch.Size([4864, 896])   | BF16    |
| model.layers.14.mlp.down_proj.weight            | torch.Size([896, 4864])   | BF16    |
| model.layers.15.input_layernorm.weight          | torch.Size([896])         | F32     |
| model.layers.15.self_attn.q_proj.weight         | torch.Size([896, 896])    | BF16    |
| model.layers.15.self_attn.q_proj.bias           | torch.Size([896])         | F32     |
| model.layers.15.self_attn.k_proj.weight         | torch.Size([128, 896])    | BF16    |
| model.layers.15.self_attn.k_proj.bias           | torch.Size([128])         | F32     |
| model.layers.15.self_attn.v_proj.weight         | torch.Size([128, 896])    | BF16    |
| model.layers.15.self_attn.v_proj.bias           | torch.Size([128])         | F32     |
| model.layers.15.self_attn.o_proj.weight         | torch.Size([896, 896])    | BF16    |
| model.layers.15.post_attention_layernorm.weight | torch.Size([896])         | F32     |
| model.layers.15.mlp.gate_proj.weight            | torch.Size([4864, 896])   | BF16    |
| model.layers.15.mlp.up_proj.weight              | torch.Size([4864, 896])   | BF16    |
| model.layers.15.mlp.down_proj.weight            | torch.Size([896, 4864])   | BF16    |
| model.layers.16.input_layernorm.weight          | torch.Size([896])         | F32     |
| model.layers.16.self_attn.q_proj.weight         | torch.Size([896, 896])    | BF16    |
| model.layers.16.self_attn.q_proj.bias           | torch.Size([896])         | F32     |
| model.layers.16.self_attn.k_proj.weight         | torch.Size([128, 896])    | BF16    |
| model.layers.16.self_attn.k_proj.bias           | torch.Size([128])         | F32     |
| model.layers.16.self_attn.v_proj.weight         | torch.Size([128, 896])    | BF16    |
| model.layers.16.self_attn.v_proj.bias           | torch.Size([128])         | F32     |
| model.layers.16.self_attn.o_proj.weight         | torch.Size([896, 896])    | BF16    |
| model.layers.16.post_attention_layernorm.weight | torch.Size([896])         | F32     |
| model.layers.16.mlp.gate_proj.weight            | torch.Size([4864, 896])   | BF16    |
| model.layers.16.mlp.up_proj.weight              | torch.Size([4864, 896])   | BF16    |
| model.layers.16.mlp.down_proj.weight            | torch.Size([896, 4864])   | BF16    |
| model.layers.17.input_layernorm.weight          | torch.Size([896])         | F32     |
| model.layers.17.self_attn.q_proj.weight         | torch.Size([896, 896])    | BF16    |
| model.layers.17.self_attn.q_proj.bias           | torch.Size([896])         | F32     |
| model.layers.17.self_attn.k_proj.weight         | torch.Size([128, 896])    | BF16    |
| model.layers.17.self_attn.k_proj.bias           | torch.Size([128])         | F32     |
| model.layers.17.self_attn.v_proj.weight         | torch.Size([128, 896])    | BF16    |
| model.layers.17.self_attn.v_proj.bias           | torch.Size([128])         | F32     |
| model.layers.17.self_attn.o_proj.weight         | torch.Size([896, 896])    | BF16    |
| model.layers.17.post_attention_layernorm.weight | torch.Size([896])         | F32     |
| model.layers.17.mlp.gate_proj.weight            | torch.Size([4864, 896])   | BF16    |
| model.layers.17.mlp.up_proj.weight              | torch.Size([4864, 896])   | BF16    |
| model.layers.17.mlp.down_proj.weight            | torch.Size([896, 4864])   | BF16    |
| model.layers.18.input_layernorm.weight          | torch.Size([896])         | F32     |
| model.layers.18.self_attn.q_proj.weight         | torch.Size([896, 896])    | BF16    |
| model.layers.18.self_attn.q_proj.bias           | torch.Size([896])         | F32     |
| model.layers.18.self_attn.k_proj.weight         | torch.Size([128, 896])    | BF16    |
| model.layers.18.self_attn.k_proj.bias           | torch.Size([128])         | F32     |
| model.layers.18.self_attn.v_proj.weight         | torch.Size([128, 896])    | BF16    |
| model.layers.18.self_attn.v_proj.bias           | torch.Size([128])         | F32     |
| model.layers.18.self_attn.o_proj.weight         | torch.Size([896, 896])    | BF16    |
| model.layers.18.post_attention_layernorm.weight | torch.Size([896])         | F32     |
| model.layers.18.mlp.gate_proj.weight            | torch.Size([4864, 896])   | BF16    |
| model.layers.18.mlp.up_proj.weight              | torch.Size([4864, 896])   | BF16    |
| model.layers.18.mlp.down_proj.weight            | torch.Size([896, 4864])   | BF16    |
| model.layers.19.input_layernorm.weight          | torch.Size([896])         | F32     |
| model.layers.19.self_attn.q_proj.weight         | torch.Size([896, 896])    | BF16    |
| model.layers.19.self_attn.q_proj.bias           | torch.Size([896])         | F32     |
| model.layers.19.self_attn.k_proj.weight         | torch.Size([128, 896])    | BF16    |
| model.layers.19.self_attn.k_proj.bias           | torch.Size([128])         | F32     |
| model.layers.19.self_attn.v_proj.weight         | torch.Size([128, 896])    | BF16    |
| model.layers.19.self_attn.v_proj.bias           | torch.Size([128])         | F32     |
| model.layers.19.self_attn.o_proj.weight         | torch.Size([896, 896])    | BF16    |
| model.layers.19.post_attention_layernorm.weight | torch.Size([896])         | F32     |
| model.layers.19.mlp.gate_proj.weight            | torch.Size([4864, 896])   | BF16    |
| model.layers.19.mlp.up_proj.weight              | torch.Size([4864, 896])   | BF16    |
| model.layers.19.mlp.down_proj.weight            | torch.Size([896, 4864])   | BF16    |
| model.layers.20.input_layernorm.weight          | torch.Size([896])         | F32     |
| model.layers.20.self_attn.q_proj.weight         | torch.Size([896, 896])    | BF16    |
| model.layers.20.self_attn.q_proj.bias           | torch.Size([896])         | F32     |
| model.layers.20.self_attn.k_proj.weight         | torch.Size([128, 896])    | BF16    |
| model.layers.20.self_attn.k_proj.bias           | torch.Size([128])         | F32     |
| model.layers.20.self_attn.v_proj.weight         | torch.Size([128, 896])    | BF16    |
| model.layers.20.self_attn.v_proj.bias           | torch.Size([128])         | F32     |
| model.layers.20.self_attn.o_proj.weight         | torch.Size([896, 896])    | BF16    |
| model.layers.20.post_attention_layernorm.weight | torch.Size([896])         | F32     |
| model.layers.20.mlp.gate_proj.weight            | torch.Size([4864, 896])   | BF16    |
| model.layers.20.mlp.up_proj.weight              | torch.Size([4864, 896])   | BF16    |
| model.layers.20.mlp.down_proj.weight            | torch.Size([896, 4864])   | BF16    |
| model.layers.21.input_layernorm.weight          | torch.Size([896])         | F32     |
| model.layers.21.self_attn.q_proj.weight         | torch.Size([896, 896])    | BF16    |
| model.layers.21.self_attn.q_proj.bias           | torch.Size([896])         | F32     |
| model.layers.21.self_attn.k_proj.weight         | torch.Size([128, 896])    | BF16    |
| model.layers.21.self_attn.k_proj.bias           | torch.Size([128])         | F32     |
| model.layers.21.self_attn.v_proj.weight         | torch.Size([128, 896])    | BF16    |
| model.layers.21.self_attn.v_proj.bias           | torch.Size([128])         | F32     |
| model.layers.21.self_attn.o_proj.weight         | torch.Size([896, 896])    | BF16    |
| model.layers.21.post_attention_layernorm.weight | torch.Size([896])         | F32     |
| model.layers.21.mlp.gate_proj.weight            | torch.Size([4864, 896])   | BF16    |
| model.layers.21.mlp.up_proj.weight              | torch.Size([4864, 896])   | BF16    |
| model.layers.21.mlp.down_proj.weight            | torch.Size([896, 4864])   | BF16    |
| model.layers.22.input_layernorm.weight          | torch.Size([896])         | F32     |
| model.layers.22.self_attn.q_proj.weight         | torch.Size([896, 896])    | BF16    |
| model.layers.22.self_attn.q_proj.bias           | torch.Size([896])         | F32     |
| model.layers.22.self_attn.k_proj.weight         | torch.Size([128, 896])    | BF16    |
| model.layers.22.self_attn.k_proj.bias           | torch.Size([128])         | F32     |
| model.layers.22.self_attn.v_proj.weight         | torch.Size([128, 896])    | BF16    |
| model.layers.22.self_attn.v_proj.bias           | torch.Size([128])         | F32     |
| model.layers.22.self_attn.o_proj.weight         | torch.Size([896, 896])    | BF16    |
| model.layers.22.post_attention_layernorm.weight | torch.Size([896])         | F32     |
| model.layers.22.mlp.gate_proj.weight            | torch.Size([4864, 896])   | BF16    |
| model.layers.22.mlp.up_proj.weight              | torch.Size([4864, 896])   | BF16    |
| model.layers.22.mlp.down_proj.weight            | torch.Size([896, 4864])   | BF16    |
| model.layers.23.input_layernorm.weight          | torch.Size([896])         | F32     |
| model.layers.23.self_attn.q_proj.weight         | torch.Size([896, 896])    | BF16    |
| model.layers.23.self_attn.q_proj.bias           | torch.Size([896])         | F32     |
| model.layers.23.self_attn.k_proj.weight         | torch.Size([128, 896])    | BF16    |
| model.layers.23.self_attn.k_proj.bias           | torch.Size([128])         | F32     |
| model.layers.23.self_attn.v_proj.weight         | torch.Size([128, 896])    | BF16    |
| model.layers.23.self_attn.v_proj.bias           | torch.Size([128])         | F32     |
| model.layers.23.self_attn.o_proj.weight         | torch.Size([896, 896])    | BF16    |
| model.layers.23.post_attention_layernorm.weight | torch.Size([896])         | F32     |
| model.layers.23.mlp.gate_proj.weight            | torch.Size([4864, 896])   | BF16    |
| model.layers.23.mlp.up_proj.weight              | torch.Size([4864, 896])   | BF16    |
| model.layers.23.mlp.down_proj.weight            | torch.Size([896, 4864])   | BF16    |
| model.norm.weight                               | torch.Size([896])         | F32     |
| lm_head.weight                                  | torch.Size([151936, 896]) | BF16    |


Qwen2.5-1.5B-Instruct
+-------------------------------------------------+----------------------------+---------+
| name                                            | shape                      | dtype   |
|-------------------------------------------------+----------------------------+---------|
| model.embed_tokens.weight                       | torch.Size([151936, 1536]) | BF16    |
| model.layers.0.input_layernorm.weight           | torch.Size([1536])         | F32     |
| model.layers.0.self_attn.q_proj.weight          | torch.Size([1536, 1536])   | BF16    |
| model.layers.0.self_attn.q_proj.bias            | torch.Size([1536])         | F32     |
| model.layers.0.self_attn.k_proj.weight          | torch.Size([256, 1536])    | BF16    |
| model.layers.0.self_attn.k_proj.bias            | torch.Size([256])          | F32     |
| model.layers.0.self_attn.v_proj.weight          | torch.Size([256, 1536])    | BF16    |
| model.layers.0.self_attn.v_proj.bias            | torch.Size([256])          | F32     |
| model.layers.0.self_attn.o_proj.weight          | torch.Size([1536, 1536])   | BF16    |
| model.layers.0.post_attention_layernorm.weight  | torch.Size([1536])         | F32     |
| model.layers.0.mlp.gate_proj.weight             | torch.Size([8960, 1536])   | BF16    |
| model.layers.0.mlp.up_proj.weight               | torch.Size([8960, 1536])   | BF16    |
| model.layers.0.mlp.down_proj.weight             | torch.Size([1536, 8960])   | BF16    |
| model.layers.1.input_layernorm.weight           | torch.Size([1536])         | F32     |
| model.layers.1.self_attn.q_proj.weight          | torch.Size([1536, 1536])   | BF16    |
| model.layers.1.self_attn.q_proj.bias            | torch.Size([1536])         | F32     |
| model.layers.1.self_attn.k_proj.weight          | torch.Size([256, 1536])    | BF16    |
| model.layers.1.self_attn.k_proj.bias            | torch.Size([256])          | F32     |
| model.layers.1.self_attn.v_proj.weight          | torch.Size([256, 1536])    | BF16    |
| model.layers.1.self_attn.v_proj.bias            | torch.Size([256])          | F32     |
| model.layers.1.self_attn.o_proj.weight          | torch.Size([1536, 1536])   | BF16    |
| model.layers.1.post_attention_layernorm.weight  | torch.Size([1536])         | F32     |
| model.layers.1.mlp.gate_proj.weight             | torch.Size([8960, 1536])   | BF16    |
| model.layers.1.mlp.up_proj.weight               | torch.Size([8960, 1536])   | BF16    |
| model.layers.1.mlp.down_proj.weight             | torch.Size([1536, 8960])   | BF16    |
| model.layers.2.input_layernorm.weight           | torch.Size([1536])         | F32     |
| model.layers.2.self_attn.q_proj.weight          | torch.Size([1536, 1536])   | BF16    |
| model.layers.2.self_attn.q_proj.bias            | torch.Size([1536])         | F32     |
| model.layers.2.self_attn.k_proj.weight          | torch.Size([256, 1536])    | BF16    |
| model.layers.2.self_attn.k_proj.bias            | torch.Size([256])          | F32     |
| model.layers.2.self_attn.v_proj.weight          | torch.Size([256, 1536])    | BF16    |
| model.layers.2.self_attn.v_proj.bias            | torch.Size([256])          | F32     |
| model.layers.2.self_attn.o_proj.weight          | torch.Size([1536, 1536])   | BF16    |
| model.layers.2.post_attention_layernorm.weight  | torch.Size([1536])         | F32     |
| model.layers.2.mlp.gate_proj.weight             | torch.Size([8960, 1536])   | BF16    |
| model.layers.2.mlp.up_proj.weight               | torch.Size([8960, 1536])   | BF16    |
| model.layers.2.mlp.down_proj.weight             | torch.Size([1536, 8960])   | BF16    |
| model.layers.3.input_layernorm.weight           | torch.Size([1536])         | F32     |
| model.layers.3.self_attn.q_proj.weight          | torch.Size([1536, 1536])   | BF16    |
| model.layers.3.self_attn.q_proj.bias            | torch.Size([1536])         | F32     |
| model.layers.3.self_attn.k_proj.weight          | torch.Size([256, 1536])    | BF16    |
| model.layers.3.self_attn.k_proj.bias            | torch.Size([256])          | F32     |
| model.layers.3.self_attn.v_proj.weight          | torch.Size([256, 1536])    | BF16    |
| model.layers.3.self_attn.v_proj.bias            | torch.Size([256])          | F32     |
| model.layers.3.self_attn.o_proj.weight          | torch.Size([1536, 1536])   | BF16    |
| model.layers.3.post_attention_layernorm.weight  | torch.Size([1536])         | F32     |
| model.layers.3.mlp.gate_proj.weight             | torch.Size([8960, 1536])   | BF16    |
| model.layers.3.mlp.up_proj.weight               | torch.Size([8960, 1536])   | BF16    |
| model.layers.3.mlp.down_proj.weight             | torch.Size([1536, 8960])   | BF16    |
| model.layers.4.input_layernorm.weight           | torch.Size([1536])         | F32     |
| model.layers.4.self_attn.q_proj.weight          | torch.Size([1536, 1536])   | BF16    |
| model.layers.4.self_attn.q_proj.bias            | torch.Size([1536])         | F32     |
| model.layers.4.self_attn.k_proj.weight          | torch.Size([256, 1536])    | BF16    |
| model.layers.4.self_attn.k_proj.bias            | torch.Size([256])          | F32     |
| model.layers.4.self_attn.v_proj.weight          | torch.Size([256, 1536])    | BF16    |
| model.layers.4.self_attn.v_proj.bias            | torch.Size([256])          | F32     |
| model.layers.4.self_attn.o_proj.weight          | torch.Size([1536, 1536])   | BF16    |
| model.layers.4.post_attention_layernorm.weight  | torch.Size([1536])         | F32     |
| model.layers.4.mlp.gate_proj.weight             | torch.Size([8960, 1536])   | BF16    |
| model.layers.4.mlp.up_proj.weight               | torch.Size([8960, 1536])   | BF16    |
| model.layers.4.mlp.down_proj.weight             | torch.Size([1536, 8960])   | BF16    |
| model.layers.5.input_layernorm.weight           | torch.Size([1536])         | F32     |
| model.layers.5.self_attn.q_proj.weight          | torch.Size([1536, 1536])   | BF16    |
| model.layers.5.self_attn.q_proj.bias            | torch.Size([1536])         | F32     |
| model.layers.5.self_attn.k_proj.weight          | torch.Size([256, 1536])    | BF16    |
| model.layers.5.self_attn.k_proj.bias            | torch.Size([256])          | F32     |
| model.layers.5.self_attn.v_proj.weight          | torch.Size([256, 1536])    | BF16    |
| model.layers.5.self_attn.v_proj.bias            | torch.Size([256])          | F32     |
| model.layers.5.self_attn.o_proj.weight          | torch.Size([1536, 1536])   | BF16    |
| model.layers.5.post_attention_layernorm.weight  | torch.Size([1536])         | F32     |
| model.layers.5.mlp.gate_proj.weight             | torch.Size([8960, 1536])   | BF16    |
| model.layers.5.mlp.up_proj.weight               | torch.Size([8960, 1536])   | BF16    |
| model.layers.5.mlp.down_proj.weight             | torch.Size([1536, 8960])   | BF16    |
| model.layers.6.input_layernorm.weight           | torch.Size([1536])         | F32     |
| model.layers.6.self_attn.q_proj.weight          | torch.Size([1536, 1536])   | BF16    |
| model.layers.6.self_attn.q_proj.bias            | torch.Size([1536])         | F32     |
| model.layers.6.self_attn.k_proj.weight          | torch.Size([256, 1536])    | BF16    |
| model.layers.6.self_attn.k_proj.bias            | torch.Size([256])          | F32     |
| model.layers.6.self_attn.v_proj.weight          | torch.Size([256, 1536])    | BF16    |
| model.layers.6.self_attn.v_proj.bias            | torch.Size([256])          | F32     |
| model.layers.6.self_attn.o_proj.weight          | torch.Size([1536, 1536])   | BF16    |
| model.layers.6.post_attention_layernorm.weight  | torch.Size([1536])         | F32     |
| model.layers.6.mlp.gate_proj.weight             | torch.Size([8960, 1536])   | BF16    |
| model.layers.6.mlp.up_proj.weight               | torch.Size([8960, 1536])   | BF16    |
| model.layers.6.mlp.down_proj.weight             | torch.Size([1536, 8960])   | BF16    |
| model.layers.7.input_layernorm.weight           | torch.Size([1536])         | F32     |
| model.layers.7.self_attn.q_proj.weight          | torch.Size([1536, 1536])   | BF16    |
| model.layers.7.self_attn.q_proj.bias            | torch.Size([1536])         | F32     |
| model.layers.7.self_attn.k_proj.weight          | torch.Size([256, 1536])    | BF16    |
| model.layers.7.self_attn.k_proj.bias            | torch.Size([256])          | F32     |
| model.layers.7.self_attn.v_proj.weight          | torch.Size([256, 1536])    | BF16    |
| model.layers.7.self_attn.v_proj.bias            | torch.Size([256])          | F32     |
| model.layers.7.self_attn.o_proj.weight          | torch.Size([1536, 1536])   | BF16    |
| model.layers.7.post_attention_layernorm.weight  | torch.Size([1536])         | F32     |
| model.layers.7.mlp.gate_proj.weight             | torch.Size([8960, 1536])   | BF16    |
| model.layers.7.mlp.up_proj.weight               | torch.Size([8960, 1536])   | BF16    |
| model.layers.7.mlp.down_proj.weight             | torch.Size([1536, 8960])   | BF16    |
| model.layers.8.input_layernorm.weight           | torch.Size([1536])         | F32     |
| model.layers.8.self_attn.q_proj.weight          | torch.Size([1536, 1536])   | BF16    |
| model.layers.8.self_attn.q_proj.bias            | torch.Size([1536])         | F32     |
| model.layers.8.self_attn.k_proj.weight          | torch.Size([256, 1536])    | BF16    |
| model.layers.8.self_attn.k_proj.bias            | torch.Size([256])          | F32     |
| model.layers.8.self_attn.v_proj.weight          | torch.Size([256, 1536])    | BF16    |
| model.layers.8.self_attn.v_proj.bias            | torch.Size([256])          | F32     |
| model.layers.8.self_attn.o_proj.weight          | torch.Size([1536, 1536])   | BF16    |
| model.layers.8.post_attention_layernorm.weight  | torch.Size([1536])         | F32     |
| model.layers.8.mlp.gate_proj.weight             | torch.Size([8960, 1536])   | BF16    |
| model.layers.8.mlp.up_proj.weight               | torch.Size([8960, 1536])   | BF16    |
| model.layers.8.mlp.down_proj.weight             | torch.Size([1536, 8960])   | BF16    |
| model.layers.9.input_layernorm.weight           | torch.Size([1536])         | F32     |
| model.layers.9.self_attn.q_proj.weight          | torch.Size([1536, 1536])   | BF16    |
| model.layers.9.self_attn.q_proj.bias            | torch.Size([1536])         | F32     |
| model.layers.9.self_attn.k_proj.weight          | torch.Size([256, 1536])    | BF16    |
| model.layers.9.self_attn.k_proj.bias            | torch.Size([256])          | F32     |
| model.layers.9.self_attn.v_proj.weight          | torch.Size([256, 1536])    | BF16    |
| model.layers.9.self_attn.v_proj.bias            | torch.Size([256])          | F32     |
| model.layers.9.self_attn.o_proj.weight          | torch.Size([1536, 1536])   | BF16    |
| model.layers.9.post_attention_layernorm.weight  | torch.Size([1536])         | F32     |
| model.layers.9.mlp.gate_proj.weight             | torch.Size([8960, 1536])   | BF16    |
| model.layers.9.mlp.up_proj.weight               | torch.Size([8960, 1536])   | BF16    |
| model.layers.9.mlp.down_proj.weight             | torch.Size([1536, 8960])   | BF16    |
| model.layers.10.input_layernorm.weight          | torch.Size([1536])         | F32     |
| model.layers.10.self_attn.q_proj.weight         | torch.Size([1536, 1536])   | BF16    |
| model.layers.10.self_attn.q_proj.bias           | torch.Size([1536])         | F32     |
| model.layers.10.self_attn.k_proj.weight         | torch.Size([256, 1536])    | BF16    |
| model.layers.10.self_attn.k_proj.bias           | torch.Size([256])          | F32     |
| model.layers.10.self_attn.v_proj.weight         | torch.Size([256, 1536])    | BF16    |
| model.layers.10.self_attn.v_proj.bias           | torch.Size([256])          | F32     |
| model.layers.10.self_attn.o_proj.weight         | torch.Size([1536, 1536])   | BF16    |
| model.layers.10.post_attention_layernorm.weight | torch.Size([1536])         | F32     |
| model.layers.10.mlp.gate_proj.weight            | torch.Size([8960, 1536])   | BF16    |
| model.layers.10.mlp.up_proj.weight              | torch.Size([8960, 1536])   | BF16    |
| model.layers.10.mlp.down_proj.weight            | torch.Size([1536, 8960])   | BF16    |
| model.layers.11.input_layernorm.weight          | torch.Size([1536])         | F32     |
| model.layers.11.self_attn.q_proj.weight         | torch.Size([1536, 1536])   | BF16    |
| model.layers.11.self_attn.q_proj.bias           | torch.Size([1536])         | F32     |
| model.layers.11.self_attn.k_proj.weight         | torch.Size([256, 1536])    | BF16    |
| model.layers.11.self_attn.k_proj.bias           | torch.Size([256])          | F32     |
| model.layers.11.self_attn.v_proj.weight         | torch.Size([256, 1536])    | BF16    |
| model.layers.11.self_attn.v_proj.bias           | torch.Size([256])          | F32     |
| model.layers.11.self_attn.o_proj.weight         | torch.Size([1536, 1536])   | BF16    |
| model.layers.11.post_attention_layernorm.weight | torch.Size([1536])         | F32     |
| model.layers.11.mlp.gate_proj.weight            | torch.Size([8960, 1536])   | BF16    |
| model.layers.11.mlp.up_proj.weight              | torch.Size([8960, 1536])   | BF16    |
| model.layers.11.mlp.down_proj.weight            | torch.Size([1536, 8960])   | BF16    |
| model.layers.12.input_layernorm.weight          | torch.Size([1536])         | F32     |
| model.layers.12.self_attn.q_proj.weight         | torch.Size([1536, 1536])   | BF16    |
| model.layers.12.self_attn.q_proj.bias           | torch.Size([1536])         | F32     |
| model.layers.12.self_attn.k_proj.weight         | torch.Size([256, 1536])    | BF16    |
| model.layers.12.self_attn.k_proj.bias           | torch.Size([256])          | F32     |
| model.layers.12.self_attn.v_proj.weight         | torch.Size([256, 1536])    | BF16    |
| model.layers.12.self_attn.v_proj.bias           | torch.Size([256])          | F32     |
| model.layers.12.self_attn.o_proj.weight         | torch.Size([1536, 1536])   | BF16    |
| model.layers.12.post_attention_layernorm.weight | torch.Size([1536])         | F32     |
| model.layers.12.mlp.gate_proj.weight            | torch.Size([8960, 1536])   | BF16    |
| model.layers.12.mlp.up_proj.weight              | torch.Size([8960, 1536])   | BF16    |
| model.layers.12.mlp.down_proj.weight            | torch.Size([1536, 8960])   | BF16    |
| model.layers.13.input_layernorm.weight          | torch.Size([1536])         | F32     |
| model.layers.13.self_attn.q_proj.weight         | torch.Size([1536, 1536])   | BF16    |
| model.layers.13.self_attn.q_proj.bias           | torch.Size([1536])         | F32     |
| model.layers.13.self_attn.k_proj.weight         | torch.Size([256, 1536])    | BF16    |
| model.layers.13.self_attn.k_proj.bias           | torch.Size([256])          | F32     |
| model.layers.13.self_attn.v_proj.weight         | torch.Size([256, 1536])    | BF16    |
| model.layers.13.self_attn.v_proj.bias           | torch.Size([256])          | F32     |
| model.layers.13.self_attn.o_proj.weight         | torch.Size([1536, 1536])   | BF16    |
| model.layers.13.post_attention_layernorm.weight | torch.Size([1536])         | F32     |
| model.layers.13.mlp.gate_proj.weight            | torch.Size([8960, 1536])   | BF16    |
| model.layers.13.mlp.up_proj.weight              | torch.Size([8960, 1536])   | BF16    |
| model.layers.13.mlp.down_proj.weight            | torch.Size([1536, 8960])   | BF16    |
| model.layers.14.input_layernorm.weight          | torch.Size([1536])         | F32     |
| model.layers.14.self_attn.q_proj.weight         | torch.Size([1536, 1536])   | BF16    |
| model.layers.14.self_attn.q_proj.bias           | torch.Size([1536])         | F32     |
| model.layers.14.self_attn.k_proj.weight         | torch.Size([256, 1536])    | BF16    |
| model.layers.14.self_attn.k_proj.bias           | torch.Size([256])          | F32     |
| model.layers.14.self_attn.v_proj.weight         | torch.Size([256, 1536])    | BF16    |
| model.layers.14.self_attn.v_proj.bias           | torch.Size([256])          | F32     |
| model.layers.14.self_attn.o_proj.weight         | torch.Size([1536, 1536])   | BF16    |
| model.layers.14.post_attention_layernorm.weight | torch.Size([1536])         | F32     |
| model.layers.14.mlp.gate_proj.weight            | torch.Size([8960, 1536])   | BF16    |
| model.layers.14.mlp.up_proj.weight              | torch.Size([8960, 1536])   | BF16    |
| model.layers.14.mlp.down_proj.weight            | torch.Size([1536, 8960])   | BF16    |
| model.layers.15.input_layernorm.weight          | torch.Size([1536])         | F32     |
| model.layers.15.self_attn.q_proj.weight         | torch.Size([1536, 1536])   | BF16    |
| model.layers.15.self_attn.q_proj.bias           | torch.Size([1536])         | F32     |
| model.layers.15.self_attn.k_proj.weight         | torch.Size([256, 1536])    | BF16    |
| model.layers.15.self_attn.k_proj.bias           | torch.Size([256])          | F32     |
| model.layers.15.self_attn.v_proj.weight         | torch.Size([256, 1536])    | BF16    |
| model.layers.15.self_attn.v_proj.bias           | torch.Size([256])          | F32     |
| model.layers.15.self_attn.o_proj.weight         | torch.Size([1536, 1536])   | BF16    |
| model.layers.15.post_attention_layernorm.weight | torch.Size([1536])         | F32     |
| model.layers.15.mlp.gate_proj.weight            | torch.Size([8960, 1536])   | BF16    |
| model.layers.15.mlp.up_proj.weight              | torch.Size([8960, 1536])   | BF16    |
| model.layers.15.mlp.down_proj.weight            | torch.Size([1536, 8960])   | BF16    |
| model.layers.16.input_layernorm.weight          | torch.Size([1536])         | F32     |
| model.layers.16.self_attn.q_proj.weight         | torch.Size([1536, 1536])   | BF16    |
| model.layers.16.self_attn.q_proj.bias           | torch.Size([1536])         | F32     |
| model.layers.16.self_attn.k_proj.weight         | torch.Size([256, 1536])    | BF16    |
| model.layers.16.self_attn.k_proj.bias           | torch.Size([256])          | F32     |
| model.layers.16.self_attn.v_proj.weight         | torch.Size([256, 1536])    | BF16    |
| model.layers.16.self_attn.v_proj.bias           | torch.Size([256])          | F32     |
| model.layers.16.self_attn.o_proj.weight         | torch.Size([1536, 1536])   | BF16    |
| model.layers.16.post_attention_layernorm.weight | torch.Size([1536])         | F32     |
| model.layers.16.mlp.gate_proj.weight            | torch.Size([8960, 1536])   | BF16    |
| model.layers.16.mlp.up_proj.weight              | torch.Size([8960, 1536])   | BF16    |
| model.layers.16.mlp.down_proj.weight            | torch.Size([1536, 8960])   | BF16    |
| model.layers.17.input_layernorm.weight          | torch.Size([1536])         | F32     |
| model.layers.17.self_attn.q_proj.weight         | torch.Size([1536, 1536])   | BF16    |
| model.layers.17.self_attn.q_proj.bias           | torch.Size([1536])         | F32     |
| model.layers.17.self_attn.k_proj.weight         | torch.Size([256, 1536])    | BF16    |
| model.layers.17.self_attn.k_proj.bias           | torch.Size([256])          | F32     |
| model.layers.17.self_attn.v_proj.weight         | torch.Size([256, 1536])    | BF16    |
| model.layers.17.self_attn.v_proj.bias           | torch.Size([256])          | F32     |
| model.layers.17.self_attn.o_proj.weight         | torch.Size([1536, 1536])   | BF16    |
| model.layers.17.post_attention_layernorm.weight | torch.Size([1536])         | F32     |
| model.layers.17.mlp.gate_proj.weight            | torch.Size([8960, 1536])   | BF16    |
| model.layers.17.mlp.up_proj.weight              | torch.Size([8960, 1536])   | BF16    |
| model.layers.17.mlp.down_proj.weight            | torch.Size([1536, 8960])   | BF16    |
| model.layers.18.input_layernorm.weight          | torch.Size([1536])         | F32     |
| model.layers.18.self_attn.q_proj.weight         | torch.Size([1536, 1536])   | BF16    |
| model.layers.18.self_attn.q_proj.bias           | torch.Size([1536])         | F32     |
| model.layers.18.self_attn.k_proj.weight         | torch.Size([256, 1536])    | BF16    |
| model.layers.18.self_attn.k_proj.bias           | torch.Size([256])          | F32     |
| model.layers.18.self_attn.v_proj.weight         | torch.Size([256, 1536])    | BF16    |
| model.layers.18.self_attn.v_proj.bias           | torch.Size([256])          | F32     |
| model.layers.18.self_attn.o_proj.weight         | torch.Size([1536, 1536])   | BF16    |
| model.layers.18.post_attention_layernorm.weight | torch.Size([1536])         | F32     |
| model.layers.18.mlp.gate_proj.weight            | torch.Size([8960, 1536])   | BF16    |
| model.layers.18.mlp.up_proj.weight              | torch.Size([8960, 1536])   | BF16    |
| model.layers.18.mlp.down_proj.weight            | torch.Size([1536, 8960])   | BF16    |
| model.layers.19.input_layernorm.weight          | torch.Size([1536])         | F32     |
| model.layers.19.self_attn.q_proj.weight         | torch.Size([1536, 1536])   | BF16    |
| model.layers.19.self_attn.q_proj.bias           | torch.Size([1536])         | F32     |
| model.layers.19.self_attn.k_proj.weight         | torch.Size([256, 1536])    | BF16    |
| model.layers.19.self_attn.k_proj.bias           | torch.Size([256])          | F32     |
| model.layers.19.self_attn.v_proj.weight         | torch.Size([256, 1536])    | BF16    |
| model.layers.19.self_attn.v_proj.bias           | torch.Size([256])          | F32     |
| model.layers.19.self_attn.o_proj.weight         | torch.Size([1536, 1536])   | BF16    |
| model.layers.19.post_attention_layernorm.weight | torch.Size([1536])         | F32     |
| model.layers.19.mlp.gate_proj.weight            | torch.Size([8960, 1536])   | BF16    |
| model.layers.19.mlp.up_proj.weight              | torch.Size([8960, 1536])   | BF16    |
| model.layers.19.mlp.down_proj.weight            | torch.Size([1536, 8960])   | BF16    |
| model.layers.20.input_layernorm.weight          | torch.Size([1536])         | F32     |
| model.layers.20.self_attn.q_proj.weight         | torch.Size([1536, 1536])   | BF16    |
| model.layers.20.self_attn.q_proj.bias           | torch.Size([1536])         | F32     |
| model.layers.20.self_attn.k_proj.weight         | torch.Size([256, 1536])    | BF16    |
| model.layers.20.self_attn.k_proj.bias           | torch.Size([256])          | F32     |
| model.layers.20.self_attn.v_proj.weight         | torch.Size([256, 1536])    | BF16    |
| model.layers.20.self_attn.v_proj.bias           | torch.Size([256])          | F32     |
| model.layers.20.self_attn.o_proj.weight         | torch.Size([1536, 1536])   | BF16    |
| model.layers.20.post_attention_layernorm.weight | torch.Size([1536])         | F32     |
| model.layers.20.mlp.gate_proj.weight            | torch.Size([8960, 1536])   | BF16    |
| model.layers.20.mlp.up_proj.weight              | torch.Size([8960, 1536])   | BF16    |
| model.layers.20.mlp.down_proj.weight            | torch.Size([1536, 8960])   | BF16    |
| model.layers.21.input_layernorm.weight          | torch.Size([1536])         | F32     |
| model.layers.21.self_attn.q_proj.weight         | torch.Size([1536, 1536])   | BF16    |
| model.layers.21.self_attn.q_proj.bias           | torch.Size([1536])         | F32     |
| model.layers.21.self_attn.k_proj.weight         | torch.Size([256, 1536])    | BF16    |
| model.layers.21.self_attn.k_proj.bias           | torch.Size([256])          | F32     |
| model.layers.21.self_attn.v_proj.weight         | torch.Size([256, 1536])    | BF16    |
| model.layers.21.self_attn.v_proj.bias           | torch.Size([256])          | F32     |
| model.layers.21.self_attn.o_proj.weight         | torch.Size([1536, 1536])   | BF16    |
| model.layers.21.post_attention_layernorm.weight | torch.Size([1536])         | F32     |
| model.layers.21.mlp.gate_proj.weight            | torch.Size([8960, 1536])   | BF16    |
| model.layers.21.mlp.up_proj.weight              | torch.Size([8960, 1536])   | BF16    |
| model.layers.21.mlp.down_proj.weight            | torch.Size([1536, 8960])   | BF16    |
| model.layers.22.input_layernorm.weight          | torch.Size([1536])         | F32     |
| model.layers.22.self_attn.q_proj.weight         | torch.Size([1536, 1536])   | BF16    |
| model.layers.22.self_attn.q_proj.bias           | torch.Size([1536])         | F32     |
| model.layers.22.self_attn.k_proj.weight         | torch.Size([256, 1536])    | BF16    |
| model.layers.22.self_attn.k_proj.bias           | torch.Size([256])          | F32     |
| model.layers.22.self_attn.v_proj.weight         | torch.Size([256, 1536])    | BF16    |
| model.layers.22.self_attn.v_proj.bias           | torch.Size([256])          | F32     |
| model.layers.22.self_attn.o_proj.weight         | torch.Size([1536, 1536])   | BF16    |
| model.layers.22.post_attention_layernorm.weight | torch.Size([1536])         | F32     |
| model.layers.22.mlp.gate_proj.weight            | torch.Size([8960, 1536])   | BF16    |
| model.layers.22.mlp.up_proj.weight              | torch.Size([8960, 1536])   | BF16    |
| model.layers.22.mlp.down_proj.weight            | torch.Size([1536, 8960])   | BF16    |
| model.layers.23.input_layernorm.weight          | torch.Size([1536])         | F32     |
| model.layers.23.self_attn.q_proj.weight         | torch.Size([1536, 1536])   | BF16    |
| model.layers.23.self_attn.q_proj.bias           | torch.Size([1536])         | F32     |
| model.layers.23.self_attn.k_proj.weight         | torch.Size([256, 1536])    | BF16    |
| model.layers.23.self_attn.k_proj.bias           | torch.Size([256])          | F32     |
| model.layers.23.self_attn.v_proj.weight         | torch.Size([256, 1536])    | BF16    |
| model.layers.23.self_attn.v_proj.bias           | torch.Size([256])          | F32     |
| model.layers.23.self_attn.o_proj.weight         | torch.Size([1536, 1536])   | BF16    |
| model.layers.23.post_attention_layernorm.weight | torch.Size([1536])         | F32     |
| model.layers.23.mlp.gate_proj.weight            | torch.Size([8960, 1536])   | BF16    |
| model.layers.23.mlp.up_proj.weight              | torch.Size([8960, 1536])   | BF16    |
| model.layers.23.mlp.down_proj.weight            | torch.Size([1536, 8960])   | BF16    |
| model.layers.24.input_layernorm.weight          | torch.Size([1536])         | F32     |
| model.layers.24.self_attn.q_proj.weight         | torch.Size([1536, 1536])   | BF16    |
| model.layers.24.self_attn.q_proj.bias           | torch.Size([1536])         | F32     |
| model.layers.24.self_attn.k_proj.weight         | torch.Size([256, 1536])    | BF16    |
| model.layers.24.self_attn.k_proj.bias           | torch.Size([256])          | F32     |
| model.layers.24.self_attn.v_proj.weight         | torch.Size([256, 1536])    | BF16    |
| model.layers.24.self_attn.v_proj.bias           | torch.Size([256])          | F32     |
| model.layers.24.self_attn.o_proj.weight         | torch.Size([1536, 1536])   | BF16    |
| model.layers.24.post_attention_layernorm.weight | torch.Size([1536])         | F32     |
| model.layers.24.mlp.gate_proj.weight            | torch.Size([8960, 1536])   | BF16    |
| model.layers.24.mlp.up_proj.weight              | torch.Size([8960, 1536])   | BF16    |
| model.layers.24.mlp.down_proj.weight            | torch.Size([1536, 8960])   | BF16    |
| model.layers.25.input_layernorm.weight          | torch.Size([1536])         | F32     |
| model.layers.25.self_attn.q_proj.weight         | torch.Size([1536, 1536])   | BF16    |
| model.layers.25.self_attn.q_proj.bias           | torch.Size([1536])         | F32     |
| model.layers.25.self_attn.k_proj.weight         | torch.Size([256, 1536])    | BF16    |
| model.layers.25.self_attn.k_proj.bias           | torch.Size([256])          | F32     |
| model.layers.25.self_attn.v_proj.weight         | torch.Size([256, 1536])    | BF16    |
| model.layers.25.self_attn.v_proj.bias           | torch.Size([256])          | F32     |
| model.layers.25.self_attn.o_proj.weight         | torch.Size([1536, 1536])   | BF16    |
| model.layers.25.post_attention_layernorm.weight | torch.Size([1536])         | F32     |
| model.layers.25.mlp.gate_proj.weight            | torch.Size([8960, 1536])   | BF16    |
| model.layers.25.mlp.up_proj.weight              | torch.Size([8960, 1536])   | BF16    |
| model.layers.25.mlp.down_proj.weight            | torch.Size([1536, 8960])   | BF16    |
| model.layers.26.input_layernorm.weight          | torch.Size([1536])         | F32     |
| model.layers.26.self_attn.q_proj.weight         | torch.Size([1536, 1536])   | BF16    |
| model.layers.26.self_attn.q_proj.bias           | torch.Size([1536])         | F32     |
| model.layers.26.self_attn.k_proj.weight         | torch.Size([256, 1536])    | BF16    |
| model.layers.26.self_attn.k_proj.bias           | torch.Size([256])          | F32     |
| model.layers.26.self_attn.v_proj.weight         | torch.Size([256, 1536])    | BF16    |
| model.layers.26.self_attn.v_proj.bias           | torch.Size([256])          | F32     |
| model.layers.26.self_attn.o_proj.weight         | torch.Size([1536, 1536])   | BF16    |
| model.layers.26.post_attention_layernorm.weight | torch.Size([1536])         | F32     |
| model.layers.26.mlp.gate_proj.weight            | torch.Size([8960, 1536])   | BF16    |
| model.layers.26.mlp.up_proj.weight              | torch.Size([8960, 1536])   | BF16    |
| model.layers.26.mlp.down_proj.weight            | torch.Size([1536, 8960])   | BF16    |
| model.layers.27.input_layernorm.weight          | torch.Size([1536])         | F32     |
| model.layers.27.self_attn.q_proj.weight         | torch.Size([1536, 1536])   | BF16    |
| model.layers.27.self_attn.q_proj.bias           | torch.Size([1536])         | F32     |
| model.layers.27.self_attn.k_proj.weight         | torch.Size([256, 1536])    | BF16    |
| model.layers.27.self_attn.k_proj.bias           | torch.Size([256])          | F32     |
| model.layers.27.self_attn.v_proj.weight         | torch.Size([256, 1536])    | BF16    |
| model.layers.27.self_attn.v_proj.bias           | torch.Size([256])          | F32     |
| model.layers.27.self_attn.o_proj.weight         | torch.Size([1536, 1536])   | BF16    |
| model.layers.27.post_attention_layernorm.weight | torch.Size([1536])         | F32     |
| model.layers.27.mlp.gate_proj.weight            | torch.Size([8960, 1536])   | BF16    |
| model.layers.27.mlp.up_proj.weight              | torch.Size([8960, 1536])   | BF16    |
| model.layers.27.mlp.down_proj.weight            | torch.Size([1536, 8960])   | BF16    |
| model.norm.weight                               | torch.Size([1536])         | F32     |
| lm_head.weight                                  | torch.Size([151936, 1536]) | BF16    |
+-------------------------------------------------+----------------------------+--------
"""