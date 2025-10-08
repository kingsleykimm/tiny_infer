#ifndef QWEN2C_TENSOR_H
#define QWEN2C_TENSOR_H


#include <sstream>
#include <stdlib.h>
#include <cstddef>
#include "dtype.h"
#include <array>
#include <string>
#include <vector>
/*
Tensor class is a data type that represents contiguous memory store, will be the main building block of the entire backbone
Going to base this mostly off Pytorch
*/


struct Tensor {
    TensorDType dtype;
    std::string name;
    std::array<int, 5> shape = {0};
    std::array<int, 5> strides = {0};
    std::byte* data = nullptr;
    size_t ndim = 0;
    int rank = 0;
    int device = -1; // -1 = host, anything else is 0
    size_t nelem() {
        size_t size = 1;
        for (int i = 0; i < ndim; ++i) {
            size *= shape[i];
        }
        return size;
    }

    size_t nbytes() {
        return nelem() * get_type_size(dtype);
    }
    std::string shape_to_string() {
        std::ostringstream stream;
        stream << "(";
        for (auto& s : shape) {
            stream << s << ", ";
        }
        stream << ")";
        return stream.str();
    }

    std::string to_string() {
        std::ostringstream stream;
        stream << "Tensor(name=" << name << ", shape=" << shape_to_string() << ", dtype=" << type_to_string(dtype) << ")\n";
        stream << "[";
        size_t n = nelem();
        for (int i = 0; i < n; i++) {
            switch (dtype) {
                case TensorDType::FP32:
                    stream << reinterpret_cast<float*>(data)[i];
                    break;
                case TensorDType::INT32:
                    stream << reinterpret_cast<int32_t*>(data)[i];
                    break;
                case TensorDType::INT64:
                    stream << reinterpret_cast<int64_t*>(data)[i];
                    break;
                default:
                    stream << "?";
                    break;
            }
            if (i != n - 1) stream << ", ";
        }
        stream << "]";
        return stream.str();
    }

    template<typename T>
    T* get_data() {
        return reinterpret_cast<T *>(this->data);
    }

};

inline Tensor init_Tensor(std::vector<int> shape, int ndim, std::byte * data, int rank, int device, TensorDType dtype) {
    Tensor t;
    assert (ndim <= 5);
    float acc = 1.0f;
    for (int i = ndim - 1; i >= 0; --i) {
        t.shape[i] = shape[i];
        t.strides[i] = acc;
        acc *= shape[i];
    }
    t.dtype = dtype;
    t.ndim = ndim;
    t.rank = rank;
    t.device = device;
    t.data = data;
    return t;
}

// design a tensor container with mappings from weight to 

#endif  // QWEN2C_TENSOR_H
