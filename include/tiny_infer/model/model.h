#pragma once

#include "qwen2.h"
#include "qwen3_next.h"





inline std::unique_ptr<Model> load_model(const std::string &model_path, int device) {
    std::string lower_model_path = model_path;
    for (auto& item : lower_model_path) {
        item = ::tolower(item);
    }
    if (lower_model_path.find("qwen3-next") != std::string::npos) {
        return Qwen3NextModel::load_qwen3_next_model(model_path, {device});
    } else if (lower_model_path.find("qwen2") != std::string::npos) {
        return Qwen2Model::load_qwen2_model(model_path, device);
    } else {
        HOST_ERROR("Unsupported model type");
    }
}