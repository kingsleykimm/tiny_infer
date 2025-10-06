#include "utils.h"

template <typename T>
void pad_1d_tensor_right(Tensor tensor, T pad_value, int length) {
    tensor.data = (std::byte *)realloc(tensor.data, sizeof(T) * length - tensor.nelem());
    int original_length = tensor.nelem();
    tensor.shape[0] += length - original_length;
    for (int i = original_length; i < length; ++i) {
        tensor.data[i] = pad_value;
    }
}