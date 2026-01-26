#pragma once

#include "error.hpp"
#include "dtype.h"
#include "utils.h"
#include <array>
#include <cstddef>
#include <optional>
#include <string>
#include <variant>
#include <vector>
#include <torch/torch.h>
#include "types.h"
/*
Tensor class is a data type that represents contiguous memory store, will be the
main building block of the entire backbone Going to base this mostly off Pytorch
*/
namespace custom {


  struct Tensor;
  // include this stuff later
  const std::string Ellipsis = "...";
  const std::string Newaxis = "newaxis";
  struct Slice{
    int start = 0;
    int end = -1;
    int step = 1;
    Slice(int start, int end, int step) {
      this->start = start;
      this->end = end;
      this->step = step;
    }
    Slice (int start, int end) {
      this->start = start;
      this->end = end;
    }
    Slice (int start) {
      this->start = start;
    }
  };

  using Colon = Slice;

  using IndexType = std::variant<int, size_t,Slice, std::string, std::reference_wrapper<Tensor>>;

  struct Index {
    std::array<IndexType, 5> index;
    size_t ndim = 0;
    Index(IndexType i0) {
      index[0] = i0;
      ndim = 1;
    }
    Index(IndexType i0, IndexType i1) {
      index[0] = i0;
      index[1] = i1;
      ndim = 2;
    }
    Index(IndexType i0, IndexType i1, IndexType i2) {
      index[0] = i0;
      index[1] = i1;
      index[2] = i2;
      ndim = 3;
    }
    Index(IndexType i0, IndexType i1, IndexType i2, IndexType i3) {
      index[0] = i0;
      index[1] = i1;
      index[2] = i2;
      index[3] = i3;
      ndim = 4;
    }
    Index(IndexType i0, IndexType i1, IndexType i2, IndexType i3, IndexType i4) {
      index[0] = i0;
      index[1] = i1;
      index[2] = i2;
      index[3] = i3;
      index[4] = i4;
      ndim = 5;
    }

    Index(std::vector<IndexType> indices) {
      ndim = indices.size();
      HOST_ASSERT(ndim <= 5, "tensor.h: Index dimensionality exceeds 5");
      for (int i = 0; i < ndim; i++) {
        index[i] = indices[i];
      }
    }

    IndexType operator[](int i) const {
      if (i < 0) {
        i += ndim;
      }
      HOST_ASSERT(i >= 0 && i < ndim, "tensor.h: Index out of bounds");
      return index[i];
    }
  };
  struct Tensor {
    TensorDType dtype;
    std::string name;
    // TODO: should need to be dynamic / custom container that guards against >= ndim indices
    std::array<size_t, 5> shape = {0};
    std::array<size_t, 5> strides = {0};
    Major major = Major::K;
    ScaleFactor sf_type;
    std::byte *data = nullptr;
    size_t ndim = 0;
    int rank = 0;
    int device = -1; // -1 = host, anything else is 0
    bool owns_memory;
    // Holds a torch::Tensor to keep its memory alive when this Tensor points to it
    std::optional<torch::Tensor> torch_storage = std::nullopt;
    size_t nelem() const {
      size_t size = 1;
      for (size_t i = 0; i < ndim; ++i) {
        size *= shape[i];
      }
      return size;
    }
    inline size_t size(int dim) {
      if (dim < 0) dim += this->ndim;
      HOST_ASSERT(dim < this->ndim, "Passed in dims is out of bounds");
      return this->shape[dim];
    }

    inline std::vector<size_t> sizes() const {
      return std::vector<size_t>(this->shape.begin(), this->shape.begin() + this->ndim);
    }

    inline size_t stride(int dim) {
      if (dim < 0) dim += this->ndim;
      HOST_ASSERT(dim < this->ndim, "Passed in dims is out of bounds");
      return this->strides[dim];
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

      if (s > nelem()) {
        return "";
      }
      std::ostringstream stream;
      stream << "Tensor(name=" << name << ", shape=" << shape_to_string()
             << ", dtype=" << type_to_string(dtype) << ")\n";
      stream << "[";
      std::byte * tmp_buffer = (std::byte *) malloc(get_type_size(dtype) * n);
      n = std::min((size_t)n, this->nelem());
      HOST_ASSERT(tmp_buffer != nullptr, "tensor.h: Failed to allocate temporary buffer");
      if (this->device >= 0) {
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
    Tensor to(int device);
    Tensor to(TensorDType dtype);

    inline auto item(cudaStream_t stream = nullptr) {
      HOST_ASSERT(this->nelem() == 1, "tensor.h: item() should only be called with 1-element tensors");
      std::variant<float, int32_t, int64_t, __half, __nv_bfloat16> item;
  
      std::byte* tmp_buf = (std::byte*) malloc(this->nbytes());
      if (this->device >= 0) {
          CUDA_CHECK(cudaMemcpyAsync(tmp_buf, this->data, this->nbytes(), cudaMemcpyDeviceToHost, stream));
      }
      else {
          memcpy(tmp_buf, this->data, this->nbytes());
      }
      switch (this->dtype) {
        
          case TensorDType::FP32: 
              item = reinterpret_cast<float *> (tmp_buf)[0];
              break;
          case TensorDType::FP16:
              item = reinterpret_cast<__half *> (tmp_buf)[0];
              break;
          case TensorDType::BF16:
              item = reinterpret_cast<__nv_bfloat16 *> (tmp_buf)[0];
              break;
          case TensorDType::INT32:
              item = reinterpret_cast<int32_t *> (tmp_buf)[0];
              break;
          case TensorDType::INT64:
              item = reinterpret_cast<int64_t *> (tmp_buf)[0];
              break;
          default:
              free(tmp_buf);
              HOST_ERROR("tensor.h: Invalid data type");
      }
      free(tmp_buf);
      return item;
  }
  template<typename T>
  inline std::vector<T> tolist() { // for now only supports 1D tensors
    // this method is equivalent to flatten, use with caution
    HOST_ASSERT(tensordtype_match<T>(this->dtype), "tensor.h: tolist: TensorDType and T do not match");
    std::vector<T> list;
    void * tmp_buf = (std::byte*) malloc(this->nbytes());
    if (this->device >= 0) {
        CUDA_CHECK(cudaMemcpy(tmp_buf, this->data, this->nbytes(), cudaMemcpyDeviceToHost));
    }
    else {
        memcpy(tmp_buf, this->data, this->nbytes());
    }
    
    switch (this->dtype) {
      case TensorDType::FP32:
      for (int i = 0; i < this->nelem(); i++) {
        list.push_back(reinterpret_cast<T *>(tmp_buf)[i]);
      }
        break;
      case TensorDType::FP16:
        for (int i = 0; i < this->nelem(); i++) {
          list.push_back(reinterpret_cast<T *>(tmp_buf)[i]);
        }
        break;
      case TensorDType::BF16:
        for (int i = 0; i < this->nelem(); i++) {
          list.push_back(reinterpret_cast<T *>(tmp_buf)[i]);
        }
        break;
      case TensorDType::INT32:
        for (int i = 0; i < this->nelem(); i++) {
          list.push_back(reinterpret_cast<T *>(tmp_buf)[i]);
        }
        break;
      case TensorDType::INT64:
        for (int i = 0; i < this->nelem(); i++) {
          list.push_back(reinterpret_cast<T *>(tmp_buf)[i]);
        }
        break;
      default:
        free(tmp_buf);
        HOST_ERROR("tensor.h: Invalid data type");
    }

    
    free(tmp_buf);


    return std::move(list);
  }
  void reshape(const std::vector<size_t> new_shape);
    
  template <typename T> T *get_data() {
    return reinterpret_cast<T *>(this->data);
  } 

  torch::Tensor to_torch_tensor() const;
    // remove copy operators and make copying an explicit function
    explicit Tensor();
    explicit Tensor(const std::vector<size_t> &shape, TensorDType dtype, Major major = Major::K, ScaleFactor sf_type = ScaleFactor::None);
    explicit Tensor(const std::vector<size_t> &shape, TensorDType dtype, int device, Major major = Major::K, ScaleFactor sf_type = ScaleFactor::None);
    explicit Tensor(const std::vector<size_t> &shape, void * data, bool owns_memory, TensorDType dtype, Major major = Major::K, ScaleFactor sf_type = ScaleFactor::None);
    explicit Tensor(const std::vector<size_t> &shape, void * data, bool owns_memory, int device, TensorDType dtype, Major major = Major::K, ScaleFactor sf_type = ScaleFactor::None);
    explicit Tensor(const std::vector<size_t> &shape, int ndim, std::byte *data,
                    bool owns_memory, int device, int rank,
                    TensorDType dtype, Major major = Major::K, ScaleFactor sf_type = ScaleFactor::None);
    Tensor(const Tensor &) = delete;
    Tensor &operator=(const Tensor &) = delete;
    // move copy is for NEW Tensors
    Tensor(Tensor &&other);
    bool is_finite() const;
    // move assignment is for EXISTING tensors
    Tensor &operator=(Tensor &&other);
    ~Tensor();
  
    Tensor operator+(Tensor &other);
    Tensor operator[](Index index) const;
    Tensor operator[](std::initializer_list<IndexType> indices) const;

    // Template declarations (explicitly instantiated in tensor.cpp for common types)
    template <typename T>
    void index_put(Index index, T value);
    
    template <typename T>
    void index_put(std::initializer_list<IndexType> indices, T value);

    void concat_(std::vector<custom::Tensor*> tensors, int dim, StreamPool& streams); 
    
    
  };
  
  // some nice tensor util functions
  Tensor empty(const std::vector<size_t> & shape, TensorDType dtype, int device, cudaStream_t stream = nullptr, bool blocking = false);

  Tensor empty_like(const Tensor& self, std::optional<TensorDType> dtype = std::nullopt, cudaStream_t stream = nullptr, bool blocking = false);

  Tensor zeros(const std::vector<size_t> & shape, TensorDType dtype, int device, cudaStream_t stream = nullptr, bool blocking = false);

  Tensor zeros_like(const Tensor& self, std::optional<TensorDType> dtype = std::nullopt, cudaStream_t stream = nullptr, bool blocking = false);

  Tensor ones(const std::vector<size_t> &shape, TensorDType dtype, int device, cudaStream_t stream = nullptr, bool blocking = false);

  Tensor ones_like(const Tensor& self, std::optional<TensorDType> dtype = std::nullopt, cudaStream_t stream = nullptr, bool blocking = false);

  Tensor view(const Tensor& self, const std::vector<size_t> new_shape);

  Tensor repeat(Tensor& self, int dim, size_t num_repeats, cudaStream_t stream = nullptr, bool blocking = false);

  Tensor repeat_interleave (Tensor& self, int dim, size_t num_repeats, cudaStream_t stream = nullptr, bool blocking = false);

  Tensor deepcopy(Tensor& self, cudaStream_t stream = nullptr, bool blocking = false);

  Tensor shallow_copy(Tensor& self);

  Tensor from_torch_tensor(torch::Tensor tensor, bool keep_alive = false);

  std::vector<Tensor> split(const Tensor& self, size_t split_size, int dim, cudaStream_t stream = nullptr, bool blocking = false);

  std::vector<Tensor> split(const Tensor& self, const std::vector<size_t>& split_sizes, int dim, cudaStream_t stream = nullptr, bool blocking = false);

  Tensor concat(std::vector<custom::Tensor*> tensors, int dim, cudaStream_t stream);

  Tensor concat(std::vector<custom::Tensor*> tensors, int dim, StreamPool& streams);  

  Tensor stack(std::vector<custom::Tensor*> tensors, int dim, cudaStream_t stream);

  Tensor stack(std::vector<custom::Tensor*> tensors, int dim, StreamPool& streams);

  Tensor squeeze(custom::Tensor other);

  void unsqueeze(custom::Tensor& other, int dim);
  void broadcast_to(custom::Tensor& self, const custom::Tensor& reference);

  template<typename T>
  custom::Tensor full(const std::vector<size_t> & shape, T fill_value, int device) {
      // dtype should be inferred from T
      TensorDType dtype;
      if constexpr(std::is_same_v<T, float>) dtype = TensorDType::FP32;
      else if constexpr(std::is_same_v<T, __half>) dtype = TensorDType::FP16;
      else if constexpr(std::is_same_v<T, __nv_bfloat16>) dtype = TensorDType::BF16;
      else if constexpr (std::is_same_v<T, int32_t>) dtype = TensorDType::INT32;
      else if constexpr (std::is_same_v<T, int64_t>) dtype = TensorDType::INT64;
      else if constexpr (std::is_same_v<T, bool>) dtype = TensorDType::BOOL;
      else {
          HOST_ERROR("tensor.h: Unsupported type for full (for now, only float, __half, __nv_bfloat16, int32_t, and int64_t are supported)");
      }
      custom::Tensor full(shape, dtype, device);
      full.owns_memory = true;
      size_t t_size = get_type_size(dtype);
      void * tmp  = malloc(t_size * full.nelem());
      switch (dtype) {
          case TensorDType::FP32:
              std::fill_n((float *) tmp, full.nelem(), fill_value);    
              break;    
          case TensorDType::FP16:
              std::fill_n((__half *) tmp, full.nelem(), fill_value);
              break;
          case TensorDType::BF16:
                  std::fill_n((__nv_bfloat16 *) tmp, full.nelem(), fill_value);
              break;
          case TensorDType::INT32:
              std::fill_n((int32_t *) tmp, full.nelem(), fill_value);
              break;
          case TensorDType::INT64:
              std::fill_n((int64_t *) tmp, full.nelem(), fill_value);
              break;
          case TensorDType::BOOL:
              std::fill_n((bool *) tmp, full.nelem(), fill_value);
              break;
          default:
              HOST_ERROR("tensor.h: Unsupported type for full (for now, only float, __half, __nv_bfloat16, int32_t, bool, and int64_t are supported)");
      }
      if (device < 0) {
          full.data = (std::byte *) tmp;
      }
      else {
          CUDA_CHECK(cudaMalloc((void **)&full.data, full.nbytes()));
          CUDA_CHECK(cudaMemcpy(full.data, tmp, full.nbytes(), cudaMemcpyHostToDevice));
          free(tmp);
      }
      return std::move(full);
  }
  
  template<typename T>
  custom::Tensor full_like(const Tensor& self, T fill_value) {
      return std::move(custom::full<T>({self.shape.begin(), self.shape.begin() + self.ndim}, fill_value, self.device));
  }
  /**
   * @brief Custom implementation of torch.nn.utils.rnn.pad_sequence
   * 
   * Pads a list of variable length tensors with the specified padding value.
   * Each tensor in sequences is expected to have size L x *, where L is the 
   * length of the sequence and * represents any number of trailing dimensions.
   * 
   * @param sequences Vector of tensors to be padded
   * @param batch_first If true, output will be in (batch, seq_len, *) format,
   *                    otherwise (seq_len, batch, *) format (default: false)
   * @param padding_value Scalar value used for padding (default: 0.0)
   * @param padding_side Side to add padding: "right" or "left" (default: "right")
   * @return Tensor Padded tensor containing all sequences
   * c
   * @see https://pytorch.org/docs/stable/generated/torch.nn.utils.rnn.pad_sequence.html
   */
   template <typename T>
Tensor pad_sequence(std::vector<custom::Tensor*> sequences, bool batch_first, T padding_value, std::string padding_side, StreamPool& streams) {
    size_t max_length = 0;
    TensorDType dtype = sequences[0]->dtype;
    int common_device = sequences[0]->device;
    for (int i = 0; i < sequences.size(); i++) {
      max_length = std::max(max_length, sequences[i]->shape[0]);
      HOST_ASSERT(sequences[i]->ndim <= 1, "tensor.h: pad_sequence only supports 1D tensors for now");
      if (sequences[i]->dtype != dtype) {
          printf("Tensor %d dtype %d and dtype %d are not the same \n", i, sequences[i]->dtype, dtype);
      }
      HOST_ASSERT(sequences[i]->dtype == dtype, "tensor.h: All tensors must have the same dtype");
      HOST_ASSERT(sequences[i]->device == common_device, "tensor.h: All tensors must have the same device");
    }
    for (int i = 0; i < sequences.size(); i++) {
        size_t remaining_length = max_length - sequences[i]->shape[0];
        if (remaining_length > 0) {
            custom::Tensor padding = custom::full<T>({remaining_length}, padding_value, common_device);
            std::vector<custom::Tensor*> concat_list = {sequences[i], &padding};  
            if (padding_side == "right") {
                *sequences[i] = custom::concat(concat_list, 0, streams);
            }
            else if (padding_side == "left") {
                *sequences[i] = custom::concat(concat_list, 0, streams);
            }
            else {
                HOST_ERROR("tensor.h: Invalid padding side");
            }
        }
        else {
            continue;
        }
    }

    if (batch_first) {
        return custom::stack(sequences, 0, streams);
    }
    else {
        return custom::stack(sequences, -1, streams);
    }


}


  // design a tensor container with mappings from weight to
  
  
  
  class Weight {
    public :
        std::string name;
        TensorDType dtype;
        Tensor storage;
        std::optional<Tensor> scale_inv_weight;
        int device = -1;
        void print() {
            printf("Weight name: %s \n", name.c_str());
            printf("Weight shape %s \n", storage.shape_to_string().c_str());
            printf("Weight dtype %s \n", type_to_string(storage.dtype).c_str());
        }
        void to (int device) {
          this->storage.to(device);
          this->device = device;
        }
        explicit Weight() noexcept : name(""), device(-1){};
        explicit Weight(custom::Tensor init)  : name(""), storage(std::move(init)){
          this->device = storage.device;
          this->dtype = storage.dtype;
          HOST_ASSERT(this->dtype != TensorDType::FP8, "tensor.h, Weight(): NVFP8 requires corresponding scale_inv_weight");
        };
        explicit Weight(std::string& name, custom::Tensor init)  : name(name), storage(std::move(init)){
          this->device = storage.device;
          this->dtype = storage.dtype;
          HOST_ASSERT(this->dtype != TensorDType::FP8, "tensor.h, Weight(): NVFP8 requires corresponding scale_inv_weight");
        };
        explicit Weight(std::string& name, custom::Tensor init, int device)  : name(name), storage(std::move(init)), device(device){
          this->dtype = storage.dtype;
          HOST_ASSERT(this->dtype != TensorDType::FP8, "tensor.h, Weight(): NVFP8 requires corresponding scale_inv_weight");
        };
        explicit Weight(custom::Tensor init, custom::Tensor scale_inv_weight) {
          HOST_ASSERT(init.dtype == TensorDType::FP8, "tensor.h: Weight(): Double tensor constructor should be used for NV quantized types only");
          this->storage = std::move(init);
          this->scale_inv_weight = std::move(scale_inv_weight);
        }
        explicit Weight(
          std::string& name, custom::Tensor init, custom::Tensor scale_inv_weight
        ) {
          HOST_ASSERT(init.dtype == TensorDType::FP8, "tensor.h: Weight(): Double tensor constructor should be used for NV quantized types only");
          this->name = name;
          this->storage = std::move(init);
          this->scale_inv_weight = std::move(scale_inv_weight);
        }

        explicit Weight(
          std::string& name, custom::Tensor init, custom::Tensor scale_inv_weight, int device
        ) {
          HOST_ASSERT(init.dtype == TensorDType::FP8, "tensor.h: Weight(): Double tensor constructor should be used for NV quantized types only");
          this->name = name;
          this->storage = std::move(init);
          this->scale_inv_weight = std::move(scale_inv_weight);
          this->device = device;
        }
  };
}
