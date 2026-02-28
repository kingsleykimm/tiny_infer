#pragma once

#include "../../utils/tensor.h"
#include <string>

struct Block {
    int device = -1;
    std::string name;
    c10::ScalarType dtype = torch::kFloat32;
    void print();
    explicit Block()  = default;
    void to(int device);
};
