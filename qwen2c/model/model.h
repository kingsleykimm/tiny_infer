#pragma once

#include "qwen2.h"
#include "qwen3_next.h"





inline std::unique_ptr<Model> load_model(const std::string &model_path, int device) {

    std::transform(model_path.begin(), model_path.end(), model_path.begin(), ::tolower);
    if (model_path.find("qwen3-next") != std::string::npos) {
        return Qwen3NextModel::load_qwen3_next_model(model_path, {device});
    } else if (model_path.find("qwen2") != std::string::npos) {
        return Qwen2Model::load_qwen2_model(model_path, device);
    } else {
        throw std::runtime_error("Unsupported model type: " + model_path);
    }
}