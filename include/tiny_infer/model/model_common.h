#pragma once

#include "../utils/tensor.h"
#include "kv_cache.h"
#include "tiny_infer/kernels_api.h"
#include <cstddef>
#include <memory>
#include <string>
#include <vector>
#include <fstream>

enum GGML_type {
    F32 = 0,
    F16 = 1,
    BF16 = 2,
    Q4_0 = 3,
    Q4_1 = 4,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    FP8 = 9,
};

enum model_name {
    QWEN2,
    QWEN2MOE,
    QWEN3_NEXT,
};

constexpr uint GGML_MEM_ALIGN = 16;
class Model {
    public:
        std::string model_type;
        c10::ScalarType dtype = torch::kFloat32;
        std::vector<custom::Weight> weights;
        int device;
        virtual void print() = 0;
        virtual void organize_model() = 0;
};

struct GenerationConfig {
    bool do_sample;
    std::vector<int> eos_token_id;
    float repetition_penalty;
    float temperature;
    float top_p;
    int top_k;
    int num_spec_tokens = 1;
    std::string transformers_version;
    GenerationConfig() {};
    GenerationConfig(bool do_sample, std::vector<int> eos_token_id, float repetition_penalty, float temperature, float top_p, int top_k, int num_spec_tokens, std::string transformers_version) : do_sample(do_sample), eos_token_id(eos_token_id), repetition_penalty(repetition_penalty), temperature(temperature), top_p(top_p), top_k(top_k), num_spec_tokens(num_spec_tokens), transformers_version(transformers_version) {};
    std::string to_str() {
        std::ostringstream stream;
        stream << "do_sample " << do_sample << " \n";
        stream << "eos_token_id " << eos_token_id << " \n";
        stream << "repetition_penalty " << repetition_penalty << " \n";
        stream << "temperature " << temperature << " \n";
        stream << "top_p " << top_p << " \n";
        return stream.str();
    };
};

inline std::string load_string_from_file(const std::string& model_path) {
    std::ifstream fs(model_path, std::ios::in | std::ios::binary);

    if (fs.fail()) {
        std::cout << "error opening tokenizers path: " << model_path << std::endl;
    }
    std::string data;
    fs.seekg(0, std::ios::end);
    size_t size = static_cast<size_t>(fs.tellg());
    printf("File size: %zu\n", size);
    fs.seekg(0, std::ios::beg);
    data.resize(size);
    fs.read(data.data(), size);
    return data;
}

// for deepgemm api methods, modifie sin place
inline void process_fp8_weight(at::Tensor & weight,
at::Tensor & scales, cudaStream_t& stream, std::tuple<int, int> quant_block_shape = {128, 128}, bool use_e8m0 = false
) {
    HOST_ASSERT(dtype_of(weight) == c10::ScalarType::Float8_e4m3fn, "Weight must be of type FP8");
    HOST_ASSERT(dtype_of(scales) == c10::ScalarType::Float, "Scales must be of type FP32");
    // weight can actually be 3D
    at::Tensor transposed_scales = custom::empty_like(scales);
    tiny_infer::kernels::transpose_sf(scales, scales, stream);
}
