#ifndef QWEN2C_UTILS_H
#define QWEN2C_UTILS_H

#ifndef TENSOR_H_INCLUDED
#include "tensor.h"
#endif

template <typename T>
void pad_1d_tensor_right(Tensor tensor, T pad_value, int length);

#endif  // QWEN2C_UTILS_H
