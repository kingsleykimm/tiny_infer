#pragma once

#include "../../utils/tensor.h"
#include <string>

struct Block {
    int device = -1;
    std::string name;
    TensorDType dtype;
    void print();
    explicit Block()  = default;
    void to(int device);
};
