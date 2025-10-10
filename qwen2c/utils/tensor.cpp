#include "tensor.h"
#include "utils/dtype.h"

void Tensor::to(int device) {
    if (this->device == device || this->data == nullptr) return;
    assert (device >= -1);
    if (device >= 0) {
        // CPU to GPU
        CUDA_CHECK(cudaSetDevice(device));
        void * d_ptr = nullptr;
        CUDA_CHECK(cudaMalloc(&d_ptr, nbytes()));
        if (this->device < 0) {
            CUDA_CHECK(cudaMemcpy(d_ptr, this->data, nbytes(), cudaMemcpyHostToDevice));
        }
        else {
            CUDA_CHECK(cudaMemcpy(d_ptr, this->data, nbytes(), cudaMemcpyDeviceToDevice));
        }
        if (owns_memory && this ->device < 0) free(this->data);
        this->data = (std::byte *) d_ptr;
        owns_memory = true;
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

void Tensor::reshape(const std::vector<int> new_shape) {
    assert (new_shape.size() <= 5);
    for (int i = 0; i < new_shape.size(); ++i) {
        this->shape[i] = new_shape[i];
    }
}

Tensor zeros(const std::vector<size_t> & shape, TensorDType dtype) {
    Tensor zeros(shape, dtype);
    zeros.owns_memory = true;
    size_t t_size = get_type_size(dtype);
    zeros.data = (std::byte *) calloc(zeros.nelem(), t_size);
    return zeros;
}
Tensor ones(const std::vector<size_t>& shape, TensorDType dtype) {
    Tensor ones(shape, dtype);
    ones.owns_memory = true;
    size_t t_size = get_type_size(dtype);
    ones.data = (std::byte *) malloc(t_size * ones.nelem());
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
    return ones;
}

// Tensor constructors and operators
Tensor::Tensor() {
    // default constructor
    this->dtype = TensorDType::FP32;
    this->ndim = 0;
    this->data = nullptr;
}

Tensor::Tensor(const std::vector<size_t> &shape, TensorDType dtype) noexcept {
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

Tensor::Tensor(const std::vector<size_t> &shape, void * data, bool owns_memory,TensorDType dtype) noexcept {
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

Tensor::Tensor(const std::vector<size_t> &shape, void * data, bool owns_memory, int device, TensorDType dtype) noexcept {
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
}

Tensor::Tensor(const std::vector<size_t> &shape, int ndim, std::byte *data, 
               int rank, int device, TensorDType dtype, bool owns_memory) noexcept {
    assert(ndim <= 5);
    size_t acc = 1;
    for (int i = ndim - 1; i >= 0; --i) {
        this->shape[i] = static_cast<size_t>(shape[i]);
        this->strides[i] = acc;
        acc *= static_cast<size_t>(shape[i]);
    }
    this->dtype = dtype;
    this->ndim = static_cast<size_t>(ndim);
    this->rank = rank;
    this->device = device;
    this->data = data;
    this->owns_memory = owns_memory;
}

Tensor::Tensor(Tensor &&other) {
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

Tensor &Tensor::operator=(Tensor &&other) {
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

Tensor::~Tensor() {
    if (device < 0 && owns_memory)
        free(this->data);
    if (device >= 0 && owns_memory)
        CUDA_CHECK(cudaFree(this->data));
}

void  repeat_interleave (Tensor& self, int dim) {
    if (dim < 0) {
        
    }
}

Tensor &Tensor::operator+(Tensor &other) {
    if (this->device != other.device) {
        // TODO: implement
    }
    // TODO: implement
    return *this;
}