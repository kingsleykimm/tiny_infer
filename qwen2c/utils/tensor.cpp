#include "tensor.h"
#include "utils/dtype.h"
#include <cuda_runtime_api.h>
#include <driver_types.h>
namespace custom {
Tensor custom::Tensor::to(int device) {
    if (device == this->device) return std::move(*this);
    if (this->data == nullptr) return std::move(*this);

    // the constructor always allocates data on the appropriate device
    custom::Tensor new_tensor({this->shape.begin(), this->shape.begin() + this->ndim}, this->dtype, device);

    if (device >= 0) {
        // CPU to GPU
        if (this->device < 0) {
            // CPU to d_ptr GPU
            CUDA_CHECK(cudaMemcpy(new_tensor.data, this->data, this->nbytes(), cudaMemcpyHostToDevice));
        }
        else {
            // GPU to GPU
            CUDA_CHECK(cudaMemcpyPeer(new_tensor.data, device, this->data, this->device, this->nbytes()))
        }
        owns_memory = true;
    }
    else {
        // GPU to CPU
        CUDA_CHECK(cudaMemcpy(new_tensor.data, this->data, this->nbytes(), cudaMemcpyDeviceToHost));
    }
    return std::move(new_tensor);
}

// for special cases and E4M3, NVFP4, MXFP4 with block scaling, we need a different method
// Tensor custom::Tensor::to(std::optional<TensorDType> dtype) {
//     if (dtype.has_value() && this->dtype == dtype.value()) return std::move(*this);
//     if (!dtype.has_value() || this->data == nullptr) return std::move(*this);

//     // this one is harder because we need to actually calculate nelem manually
//     custom::Tensor new_tensor({this->shape.begin(), this->shape.begin() + this->ndim}, dtype.value(), this->device);
//     // the data has nbytes allocated, but now we need to convert it using explicit casting between all the different types we could have

//     for (int i = 0; i < this->nelem(); ++i) {
//         if (this->dtype == TensorDType::FP32) {
//             if (dtype.value() == TensorDType::BF16) {
//                 new_tensor.data[i] = __float2bfloat16()
//             }
//         }
//     }


// };

void custom::Tensor::reshape(const std::vector<size_t> new_shape) {
    assert (new_shape.size() <= 5);
    this->ndim = new_shape.size();
    size_t total_elem = 1;
    for (int i = 0; i < this->ndim; ++i) {
        total_elem *= new_shape[i];
    }
    assert (total_elem == this->nelem());
    assert (this->nelem() == total_elem); // so that we're not missing any 
    for (int i = 0; i < this->ndim; ++i) {
        this->shape[i] = new_shape[i];
    }
    size_t acc = 1;
    for (int i = this->ndim - 1; i >= 0; --i) {
        this->strides[i] = acc;
        acc *= shape[i];
        if (i == 0) break;
    }
}

custom::Tensor view(const custom::Tensor& self, const std::vector<size_t> new_shape) {
    // this method is the cousin of reshape, but it actually returns a full new Tensor copy that DOES NOT own its memory
    custom::Tensor t (new_shape, self.data, false, self.device, self.dtype);
    return std::move(t);
}

custom::Tensor repeat_interleave (custom::Tensor& self, int dim, size_t num_repeats) { // returns on the same device
    if (dim < 0) {
        dim += self.ndim;
    }
    assert (dim >= 0 && dim <= self.ndim - 1);
    std::vector<size_t> new_shape(self.ndim);
    std::copy(self.shape.begin(), self.shape.begin() + self.ndim, new_shape.begin());
    new_shape[dim] *= num_repeats;
    custom::Tensor new_T(new_shape, self.dtype);
    new_T.device = self.device;
    new_T.ndim = self.ndim;
    new_T.owns_memory = true;
    size_t num_elems_in_dim = self.nelem() / self.strides[dim];
    if (self.device < 0) { // CPU impl
        std::byte * new_data = (std::byte *) malloc(new_T.nbytes());
        new_T.data = new_data;
        for (int i = 0; i < num_elems_in_dim; ++i) {
            // calculate starting index here of the dim then
            size_t start_ind = i * self.strides[dim] * get_type_size(self.dtype);
            for (int rp = 0; rp < num_repeats; ++rp) {
                memcpy(new_data + rp * self.strides[dim] * get_type_size(self.dtype), self.data + start_ind, self.strides[dim] * get_type_size(self.dtype));
            }
            new_data += num_repeats * self.strides[dim] * get_type_size(self.dtype);
        }
    }
    else {
        std::byte * new_data;
        CUDA_CHECK(cudaMalloc(&new_data, new_T.nbytes()));
        new_T.data = new_data;
        for(int i = 0; i < num_elems_in_dim; ++i) {
            size_t start_ind = i * self.strides[dim] * get_type_size(self.dtype);
            
            for (int rp = 0; rp < num_repeats; ++rp) {
                CUDA_CHECK(cudaMemcpy(new_data + rp * self.strides[dim] * get_type_size(self.dtype), self.data + start_ind, self.strides[dim] * get_type_size(self.dtype), cudaMemcpyDeviceToDevice ))
            }
            new_data += num_repeats * self.strides[dim] * get_type_size(self.dtype);
            
        }
    }
    return new_T;
}

custom::Tensor shallow_copy(custom::Tensor& self) {
    custom::Tensor copy({self.shape.begin(), self.shape.end()}, self.ndim, self.data, false, self.device, self.rank, self.dtype);
    copy.name = self.name + "_shallow_copy";
    return copy;
}

custom::Tensor deepcopy(custom::Tensor& self) {
    std::byte * data = nullptr;
    if (self.device >= 0) {
        // GPU to GPU
        CUDA_CHECK(cudaSetDevice(self.device));
        CUDA_CHECK(cudaMalloc(&data, self.nbytes()));
        CUDA_CHECK(cudaMemcpy(data, self.data, self.nbytes(), cudaMemcpyDeviceToDevice));
    }
    else {
        // CPU to CPU
        data = (std::byte *) malloc(self.nbytes());
        memcpy(data, self.data, self.nbytes());
    }
    custom::Tensor copy({self.shape.begin(), self.shape.end()}, self.ndim, data, true, self.device, self.rank, self.dtype);
    return copy;
}


custom::Tensor empty(const std::vector<size_t> & shape, TensorDType dtype, int device) {
    custom::Tensor empty(shape, dtype);
    empty.device = device;
    empty.owns_memory = true;
    size_t type_size = get_type_size(dtype);
    if (device < 0) {
        empty.data = (std::byte *) malloc(type_size * empty.nelem());
    }
    else {
        CUDA_CHECK(cudaSetDevice(device));
        CUDA_CHECK(cudaMalloc(&empty.data, empty.nbytes()));
    }
    return std::move(empty);
}

custom::Tensor zeros(const std::vector<size_t> & shape, TensorDType dtype, int device) {
    custom::Tensor zeros(shape, dtype);
    zeros.owns_memory = true;
    size_t t_size = get_type_size(dtype);
    if (device < 0) {
        zeros.data = (std::byte *) calloc(zeros.nelem(), t_size);
    }
    else {
        CUDA_CHECK(cudaMalloc(&zeros.data, zeros.nbytes()));
        void * tmp_data = calloc(zeros.nelem(), t_size);
        CUDA_CHECK(cudaMemcpy(zeros.data, tmp_data, zeros.nelem() * t_size, cudaMemcpyHostToDevice));
        free(tmp_data);
    }
    return std::move(zeros);
}
custom::Tensor ones(const std::vector<size_t>& shape, TensorDType dtype, int device) {
    custom::Tensor ones(shape, dtype);
    ones.owns_memory = true;
    size_t t_size = get_type_size(dtype);
    void * tmp  = malloc(t_size * ones.nelem());
    switch (dtype) {
        case TensorDType::FP32:
            std::fill_n(ones.get_data<float>(), ones.nelem(), 1);    
            break;    
        case TensorDType::FP16:
            std::fill_n(ones.get_data<__half>(), ones.nelem(), 1);
            break;
        case TensorDType::BF16:
            std::fill_n(ones.get_data<__nv_bfloat16>(), ones.nelem(), 1);
            break;
        default:
            std::fill_n(ones.get_data<float>(), ones.nelem(), 1);    
                break;
    }
    if (device < 0) {
        ones.data = (std::byte *) tmp;
    }
    else {
        CUDA_CHECK(cudaMalloc(&ones.data, ones.nbytes()));
        CUDA_CHECK(cudaMemcpy(ones.data, tmp, ones.nbytes(), cudaMemcpyHostToDevice));
        free(tmp);
    }
    return std::move(ones);
}

custom::Tensor empty_like(const custom::Tensor& self, std::optional<TensorDType> dtype) {
    TensorDType dtype_to_use = dtype.value_or(self.dtype);
    custom::Tensor empty_tensor = custom::empty({self.shape.begin(), self.shape.begin() + self.ndim}, dtype_to_use, self.device);
    return empty_tensor;
}

custom::Tensor zeros_like(const custom::Tensor& self, std::optional<TensorDType> dtype) {
    TensorDType dtype_to_use = dtype.value_or(self.dtype);
    return std::move(custom::zeros({self.shape.begin(), self.shape.begin() + self.ndim}, dtype_to_use, self.device));
}

custom::Tensor ones_like(const custom::Tensor& self, std::optional<TensorDType> dtype) {
    TensorDType dtype_to_use = dtype.value_or(self.dtype);
    return std::move(custom::ones({self.shape.begin(), self.shape.begin() + self.ndim}, self.dtype, self.device));
}

custom::Tensor from_torch_tensor(torch::Tensor tensor) {
    c10::ScalarType tensor_type = tensor.dtype().toScalarType();
    
    c10::IntArrayRef torch_shape = tensor.sizes();
    std::vector<size_t> conv_shape(torch_shape.begin(), torch_shape.end());
    int device;
    c10::Device torch_device = tensor.device();
    if (torch_device.is_cuda()) {
        if (torch_device.has_index()) {
            device = torch_device.index();
        }
        else {
            device = 0;
        }
    }
    else if (torch_device.is_cpu()) {
        device = -1;
    }
    custom::Tensor new_tensor = custom::Tensor(conv_shape, dtype_cast_ptr(from_torch_type(tensor_type), tensor.data_ptr()), false, device, from_torch_type(tensor_type));
    // printf("torch device: %d\n", device);
    // printf("new_tensor device: %d\n", new_tensor.device);
    return std::move(new_tensor);
}

custom::Tensor concat(std::vector<custom::Tensor> tensors, int dim) {
    assert (tensors.size() > 1);
    size_t new_dim_size = 0;
    int common_device = tensors[0].device;
    TensorDType common_dtype = tensors[0].dtype;
    std::array<size_t, 5> common_shape = tensors[0].shape;
    common_shape[dim] = 0;

    for (int i = 0; i < tensors.size(); ++i) {
        new_dim_size += tensors[i].shape[dim];
        if (common_device != tensors[i].device || common_dtype != tensors[i].dtype) {
            throw std::runtime_error("All tensors must have the same device and dtype");
        }
        std::array<size_t, 5> tmp_shape = tensors[i].shape;
        tmp_shape[dim] = 0;
        assert (tmp_shape == common_shape);

    }
    std::vector<size_t> new_shape = std::vector<size_t>(tensors[0].shape.begin(), tensors[0].shape.begin() + tensors[0].ndim);
    new_shape[dim] = new_dim_size;
    custom::Tensor new_tens = custom::empty(new_shape, tensors[0].dtype, tensors[0].device);
    // for concat, we need to write out iterate through all the outer dimensions first to get to the dimension that is strided

    size_t higher_stride = new_tens.nelem();
    if (dim > 0) {
        higher_stride = tensors[0].strides[dim - 1];
    }
    size_t acc = 1;
    for (int i = 0; i < dim; ++i) {
        acc *= tensors[0].shape[i];
    }
    std::byte * current_offset = new_tens.data;

    for (int outer = 0; outer < acc; ++outer) { // this describes the number of outer dimensions we are indexing
        for (int i = 0; i < tensors.size(); i++) { // per tensor
            size_t amt_to_copy = (dim == 0) ? tensors[i].nelem() : tensors[i].strides[dim - 1]; // the per-tensor specific stride
            if (common_device < 0) {
                void * pointer = memcpy(current_offset, tensors[i].data, 
                     get_type_size(common_dtype) * amt_to_copy);
                if (pointer == nullptr) {
                    throw std::runtime_error("Memory allocation failed");
                }
            }
            else {
                CUDA_CHECK(cudaMemcpy(current_offset, tensors[i].data, 
                get_type_size(common_dtype) * amt_to_copy, cudaMemcpyDeviceToDevice));
            }
            current_offset += amt_to_copy * get_type_size(common_dtype);
        }
    }
    return std::move(new_tens);
}



custom::Tensor stack(std::vector<custom::Tensor> tensors, int dim) {

}

// NOTE: squeeze will ONLY RETURN VIEWS
custom::Tensor squeeze(custom::Tensor& other) {
    std::vector<size_t> new_shape;
    for (int i = 0; i < other.ndim; i++) {
        if (other.shape[i] > 1) {
            new_shape.push_back(other.shape[i]);
        }
    }
    custom::Tensor new_tens = custom::Tensor(new_shape, other.data, false, other.device, other.dtype);
    return std::move(new_tens);
}

// Tensor constructors and operators
custom::Tensor::Tensor() {
    // default constructor
    this->dtype = TensorDType::FP32;
    this->ndim = 0;
    this->data = nullptr;
}

custom::Tensor::Tensor(const std::vector<size_t> &shape, TensorDType dtype) noexcept {
    size_t ndim = shape.size();
    assert(ndim <= 5);
    size_t acc = 1;
    for (int i = ndim - 1; i >= 0; --i) {
        this->shape[i] = static_cast<size_t>(shape[i]);
        this->strides[i] = acc;
        acc *= static_cast<size_t>(shape[i]);
    }
    this->dtype = dtype;
    this->ndim = static_cast<size_t>(ndim);
    this->device = -1;
}

custom::Tensor::Tensor(const std::vector<size_t> &shape, TensorDType dtype, int device) noexcept {
    // if owns_memory is not provided, we will allocate memory on the device
    size_t ndim = shape.size();
    assert(ndim <= 5);
    size_t acc = 1;
    for (int i = ndim - 1; i >= 0; --i) {
        this->shape[i] = static_cast<size_t>(shape[i]);
        this->strides[i] = acc;
        acc *= static_cast<size_t>(shape[i]);
    }
    this->dtype = dtype;
    this->device = device;
    this->ndim = static_cast<size_t>(ndim);
    this->owns_memory = true;
    if (device < 0) {
        this->data = (std::byte *) malloc(this->nbytes());
    }
    else {
        CUDA_CHECK(cudaSetDevice(device));
        CUDA_CHECK(cudaMalloc(&this->data, this->nbytes()));
    }
}
custom::Tensor::Tensor(const std::vector<size_t> &shape, void * data, bool owns_memory,TensorDType dtype) noexcept {
    size_t ndim = shape.size();
    assert(ndim <= 5);
    size_t acc = 1;
    for (int i = ndim - 1; i >= 0; --i) {
        this->shape[i] = static_cast<size_t>(shape[i]);
        this->strides[i] = acc;
        acc *= static_cast<size_t>(shape[i]);
    }
    this->dtype = dtype;
    this->ndim = static_cast<size_t>(ndim);
    this->data = (std::byte *)data;
    this->device = -1;
    this->owns_memory = owns_memory;
}

custom::Tensor::Tensor(const std::vector<size_t> &shape, void * data, bool owns_memory, int device, TensorDType dtype) noexcept {
    size_t ndim = shape.size();
    assert(ndim <= 5);
    size_t acc = 1;
    for (int i = ndim - 1; i >= 0; --i) {
        this->shape[i] = static_cast<size_t>(shape[i]);
        this->strides[i] = acc;
        acc *= static_cast<size_t>(shape[i]);
    }
    this->dtype = dtype;
    this->ndim = static_cast<size_t>(ndim);
    this->data = (std::byte *)data;
    this->device = device;
    this->owns_memory = owns_memory;
    // if (device >= 0) {
    //     // Verify that the pointer is actually a device pointer
    //     cudaPointerAttributes attributes;
    //     cudaError_t err = cudaPointerGetAttributes(&attributes, data);
    //     if (attributes.type == cudaMemoryTypeHost) {
    //         fprintf(stderr, "Error: Pointer is on host but device %d was specified\n, moving to device %d", device, device);
    //         this->to(device);
    //     }
    // }
}

custom::Tensor::Tensor(const std::vector<size_t> &shape, int ndim, std::byte *data,
               bool owns_memory, int device, int rank,
               TensorDType dtype) noexcept {
    assert(ndim <= 5);
    size_t acc = 1;
    for (int i = ndim - 1; i >= 0; --i) {
        this->shape[i] = static_cast<size_t>(shape[i]);
        this->strides[i] = acc;
        acc *= static_cast<size_t>(shape[i]);
    }
    this->ndim = static_cast<size_t>(ndim);
    this->data = data;
    this->owns_memory = owns_memory;
    this->device = device;
    this->rank = rank;
    this->dtype = dtype;
}

custom::Tensor::Tensor(custom::Tensor &&other) {
    data = other.data;
    owns_memory = other.owns_memory;
    device = other.device;
    ndim = other.ndim;
    dtype = other.dtype;
    shape = other.shape;
    strides = other.strides;
    name = std::move(other.name);

    other.data = nullptr;
    other.owns_memory = false;
    other.ndim = 0;
    other.device = -1;
}

// operator [] should always return a new Tensor
custom::Tensor custom::Tensor::operator[](Index index) const {
    assert (index.ndim < ndim);
    std::byte * data_ptr = this->data;
    for (int i = 0; i < index.ndim; ++i) {
        data_ptr += index.index[i] * strides[i] * get_type_size(dtype);
    }
    std::vector<size_t> new_shape(ndim - index.ndim);
    for (int i = index.ndim; i < ndim; i++) {
        new_shape[i - index.ndim] = shape[i];
    }
    custom::Tensor slice (new_shape, nullptr, true, device, dtype);
    if (device < 0) {
        memcpy(slice.data, data_ptr, slice.nbytes());
    }
    else {
        CUDA_CHECK(cudaMemcpy(slice.data, data_ptr, slice.nbytes(), cudaMemcpyDeviceToDevice));
    }
    return slice;
};


custom::Tensor &custom::Tensor::operator=(custom::Tensor &&other) {
    if (this == &other) {
        return *this;
    }
    if (owns_memory && data) {
        if (device < 0)
            free(data);
        else
            CUDA_CHECK(cudaFree(data));
    }
    data = other.data;
    owns_memory = other.owns_memory;
    device = other.device;
    ndim = other.ndim;
    dtype = other.dtype;
    shape = other.shape;
    strides = other.strides;
    name = std::move(other.name);

    other.data = nullptr;
    other.owns_memory = false;
    other.ndim = 0;
    other.device = -1;

    return *this;
}

custom::Tensor::~Tensor() {
    if (owns_memory) {
        // printf("Tensor destructor for tensor with name %s\n", name.c_str());
        // printf("Tensor shape: %s\n", shape_to_string().c_str());
        if (device < 0)
            free(this->data);
        else
            CUDA_CHECK(cudaFree(this->data));
    }
    
}


custom::Tensor &custom::Tensor::operator+(custom::Tensor &other) {
    if (this->device != other.device) {
        // TODO: implement
    }
    // TODO: implement
    return *this;
}
}