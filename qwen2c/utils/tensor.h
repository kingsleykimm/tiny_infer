#ifndef QWEN2C_TENSOR_H
#define QWEN2C_TENSOR_H

#include "dtype.h"
#include <array>
#include <cstddef>
#include <cuda_runtime_api.h>
#include <sstream>
#include <stdlib.h>
#include <string>
#include <vector>

#ifndef TORCH_H
#define TORCH_H
#include "torch/torch.h"
#endif
/*
Tensor class is a data type that represents contiguous memory store, will be the
main building block of the entire backbone Going to base this mostly off Pytorch
*/
namespace custom {

  struct Tensor {
    TensorDType dtype;
    std::string name;
    std::array<size_t, 5> shape = {0};
    std::array<size_t, 5> strides = {0};
    std::byte *data = nullptr;
    size_t ndim = 0;
    int rank = 0;
    int device = -1; // -1 = host, anything else is 0
    bool owns_memory;
    size_t nelem() const {
      size_t size = 1;
      for (size_t i = 0; i < ndim; ++i) {
        size *= shape[i];
      }
      return size;
    }
  
    size_t nbytes() const { return nelem() * get_type_size(dtype); }
    std::string shape_to_string() {
      std::ostringstream stream;
      stream << "(";
      for (auto &s : shape) {
        stream << s << ", ";
      }
      stream << ")";
      return stream.str();
    }
    std::string to_string(int n, int s = 0, int e = -1) {
      std::ostringstream stream;
      stream << "Tensor(name=" << name << ", shape=" << shape_to_string()
             << ", dtype=" << type_to_string(dtype) << ")\n";
      stream << "[";
      std::byte * tmp_buffer = (std::byte *) malloc(get_type_size(dtype) * n);
      if (device >= 0) {
        CUDA_CHECK(cudaMemcpy(tmp_buffer, data + s * get_type_size(dtype), get_type_size(dtype) * n, cudaMemcpyDeviceToHost));
      }
      else {
        memcpy(tmp_buffer, data + s * get_type_size(dtype), get_type_size(dtype) * n);
      }
      for (size_t i = 0; i < n; i++) {
        switch (dtype) {
        case TensorDType::FP32:
          stream << reinterpret_cast<float *>(tmp_buffer)[i];
          break;
        case TensorDType::INT32:
          stream << reinterpret_cast<int32_t *>(tmp_buffer)[i];
          break;
        case TensorDType::INT64:
          stream << reinterpret_cast<int64_t *>(tmp_buffer)[i];
          break;
        case TensorDType::BF16:
          stream << static_cast<float>(reinterpret_cast<__nv_bfloat16 *>(tmp_buffer)[i]);
          break;
        default:
          stream << "?";
          break;
        }
        stream << ", ";
      }
      stream << "]";
      free(tmp_buffer);
      return stream.str();
    }
  
    std::string to_string() {
      std::ostringstream stream;
      stream << "Tensor(name=" << name << ", shape=" << shape_to_string()
             << ", dtype=" << type_to_string(dtype) << ")\n";
      stream << "[";
      size_t n = nelem();
      for (size_t i = 0; i < n; i++) {
        switch (dtype) {
        case TensorDType::FP32:
          stream << reinterpret_cast<float *>(data)[i];
          break;
        case TensorDType::INT32:
          stream << reinterpret_cast<int32_t *>(data)[i];
          break;
        case TensorDType::INT64:
          stream << reinterpret_cast<int64_t *>(data)[i];
          break;
        default:
          stream << "?";
          break;
        }
        if (i != n - 1)
          stream << ", ";
      }
      stream << "]";
      return stream.str();
    }
    void to(int device);
  
    void reshape(const std::vector<size_t> new_shape);
    
    template <typename T> T *get_data() {
      return reinterpret_cast<T *>(this->data);
    }

    
  
  
    // remove copy operators and make copying an explicit function
    explicit Tensor();
    explicit Tensor(const std::vector<size_t> &shape, TensorDType dtype) noexcept;
    explicit Tensor(const std::vector<size_t> &shape, TensorDType dtype, int device) noexcept;
    explicit Tensor(const std::vector<size_t> &shape, void * data, bool owns_memory, TensorDType dtype) noexcept;
    explicit Tensor(const std::vector<size_t> &shape, void * data, bool owns_memory, int device, TensorDType dtype) noexcept;
    explicit Tensor(const std::vector<size_t> &shape, int ndim, std::byte *data,
                    bool owns_memory, int device, int rank,
                    TensorDType dtype) noexcept;
    Tensor(const Tensor &) = delete;
    Tensor &operator=(const Tensor &) = delete;
    // move copy is for NEW Tensors
    Tensor(Tensor &&other);
    // move assignment is for EXISTING tensors
    Tensor &operator=(Tensor &&other);
    ~Tensor();
  
    Tensor &operator+(Tensor &other);
    
  };
  
  // some nice tensor util functions
  Tensor empty(const std::vector<size_t> & shape, TensorDType dtype, int device);
  Tensor zeros(const std::vector<size_t> & shape, TensorDType dtype, int device);
  Tensor ones(const std::vector<size_t> &shape, TensorDType dtype, int device);
  Tensor view(const Tensor& self, const std::vector<size_t> new_shape);
  Tensor repeat_interleave (Tensor& self, int dim, size_t num_repeats);
  Tensor deepcopy(Tensor& self);
  Tensor from_torch_tensor(torch::Tensor tensor);
  // design a tensor container with mappings from weight to
  
  
  
  class Weight {
    public :
        std::string name;
        Tensor storage;
        int device = -1;
        void print() {
            printf("Weight name: %s \n", name.c_str());
            printf("Weight shape %s \n", storage.shape_to_string().c_str());
        }
        void to (int device) {
          this->storage.to(device);
          this->device = device;
        }
        explicit Weight() noexcept : name(""), device(-1){};
        explicit Weight(custom::Tensor init) noexcept : name(""), storage(std::move(init)){
          this->device = storage.device;
        };
        explicit Weight(std::string& name, custom::Tensor init) noexcept : name(name), storage(std::move(init)){
          this->device = storage.device;
        };
        explicit Weight(std::string& name, custom::Tensor init, int device) noexcept : name(name), storage(std::move(init)), device(device){};
  };
}
  #endif // QWEN2C_TENSOR_H
