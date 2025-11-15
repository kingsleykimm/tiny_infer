#include "tensor.h"
#include "utils/dtype.h"
#include <cuda_runtime_api.h>
namespace custom {
void custom::Tensor::to(int device) {
    if (this->device == device || this->data == nullptr) return;
    assert (device >= -1);
    if (device >= 0) {
        // CPU to GPU
        CUDA_CHECK(cudaSetDevice(device));
        void * d_ptr = nullptr;
        CUDA_CHECK(cudaMalloc(&d_ptr, nbytes()));
        if (this->device < 0) {
            CUDA_CHECK(cudaMemcpy(d_ptr, this->data, nbytes(), cudaMemcpyHostToDevice));
            if (owns_memory && this ->device < 0) free(this->data);
            this->data = (std::byte *) d_ptr;
        }
        else {
            // GPU to GPU
            CUDA_CHECK(cudaMemcpyPeer(d_ptr, device, this->data, this->device, this->nbytes()))
            if (owns_memory) {
                CUDA_CHECK(cudaFree(this->data));
            }
        }
        owns_memory = true;
        this->device = device;
    }
    else {
        // GPU to CPU
        std::byte* h_ptr = (std::byte *) malloc(nbytes());
        CUDA_CHECK(cudaMemcpy(h_ptr, this->data, nbytes(), cudaMemcpyDeviceToHost));
        if (owns_memory) CUDA_CHECK(cudaFree(this->data));
        this->data = h_ptr;
        owns_memory = true;
    }
    this->device = device;
}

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
        CUDA_CHECK(cudaMalloc(&empty.data, empty.nelem() * type_size));        
    }
    return empty;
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
    return zeros;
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
    return ones;
}

custom::Tensor from_torch_tensor(torch::Tensor tensor) {
    c10::ScalarType tensor_type = tensor.dtype().toScalarType();
    TensorDType dtype = from_torch_type(tensor_type);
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
    bool owns_memory = false;
    void * data = dtype_cast_ptr(dtype, tensor.data_ptr());
    return custom::Tensor(conv_shape, data, owns_memory, device, dtype);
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
    auto tensor = custom::Tensor(shape, dtype);
    tensor.device = device;
    tensor.owns_memory = true;
    if (device < 0) {
        tensor.data = (std::byte *) malloc(tensor.nbytes());
    }
    else {
        CUDA_CHECK(cudaMalloc(&tensor.data, tensor.nbytes()));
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
    this->to(device);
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
    if (device < 0 && owns_memory)
        free(this->data);
    if (device >= 0 && owns_memory)
        CUDA_CHECK(cudaFree(this->data));
    
}


custom::Tensor &custom::Tensor::operator+(custom::Tensor &other) {
    if (this->device != other.device) {
        // TODO: implement
    }
    // TODO: implement
    return *this;
}
}