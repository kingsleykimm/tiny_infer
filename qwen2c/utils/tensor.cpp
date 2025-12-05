#include "tensor.h"
#include "utils/dtype.h"
#include <cuda_runtime_api.h>
#include <driver_types.h>
#include "kernels/kernel.h"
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
Tensor custom::Tensor::to(TensorDType dtype) {
    if (this->dtype == dtype) return std::move(*this);
    if (this->data == nullptr) return std::move(*this);

    // this one is harder because we need to actually calculate nelem manually
    custom::Tensor new_tensor({this->shape.begin(), this->shape.begin() + this->ndim}, dtype, this->device);
    // the data has nbytes allocated, but now we need to convert it using explicit casting between all the different types we could have

    if (this->device < 0) {

        for (int i = 0; i < this->nelem(); ++i) {
            if (this->dtype == TensorDType::FP32) {
                if (dtype == TensorDType::BF16) {
                    __nv_bfloat16 * new_data = (__nv_bfloat16 *) new_tensor.data;
                    new_data[i] = __float2bfloat16(*(float *) &this->data[i]);
                }
                else if (dtype == TensorDType::FP16) {
                    __half * new_data = (__half *) new_tensor.data;
                    new_data[i] = __float2half(*(float *) &this->data[i]);
                }
            }
            else if (this->dtype == TensorDType::BF16) {
                if (dtype == TensorDType::FP32) {
                    float * new_data = (float *) new_tensor.data;
                    new_data[i] = __bfloat162float(*(__nv_bfloat16 *) &this->data[i]);
                }
            }
        }
    }
    else {
        cast(*this, new_tensor, nullptr);
    }
    return std::move(new_tensor);
};



void custom::Tensor::reshape(const std::vector<size_t> new_shape) {
    if (new_shape.size() > 5) {
        throw std::runtime_error("tensor.cpp: reshape supports up to 5 dimensions");
    }
    int new_ndim = new_shape.size();
    size_t total_elem = 1;
    for (int i = 0; i < new_ndim; ++i) {
        total_elem *= new_shape[i];
    }
    if (total_elem != this->nelem()) {
        printf("total_elem: %zu, nelem: %zu\n", total_elem, this->nelem());
        throw std::runtime_error("tensor.cpp: reshape requires the same number of elements");
    }
    for (int i = 0; i < new_ndim; ++i) {
        this->shape[i] = new_shape[i];
    }
    for (int i = new_ndim; i < 5; ++i) {
        this->shape[i] = 0;
    }
    size_t acc = 1;
    for (int i = new_ndim - 1; i >= 0; --i) {
        this->strides[i] = acc;
        acc *= new_shape[i];
        if (i == 0) break;
    }
    this->ndim = new_ndim;
}

custom::Tensor view(const custom::Tensor& self, const std::vector<size_t> new_shape) {
    // this method is the cousin of reshape, but it actually returns a full new Tensor copy that DOES NOT own its memory
    custom::Tensor t (new_shape, self.data, false, self.device, self.dtype);
    return std::move(t);
}

void broadcast_to(custom::Tensor& self, const custom::Tensor& reference) {

    std::vector<size_t> new_shape = std::vector<size_t>(reference.shape.begin(), reference.shape.begin() + reference.ndim);
    if (self.ndim > new_shape.size()) {
        throw std::runtime_error("tensor.cpp: Invalid shape for broadcast_to");
    }

    size_t cur_ndim = self.ndim;
    size_t new_ndim = new_shape.size();

    std::vector<size_t> broadcasted_shape = std::vector<size_t>(self.shape.begin(), self.shape.begin() + self.ndim);
    for (int diff = 0; diff < new_ndim - cur_ndim; ++diff) {
        broadcasted_shape.insert(broadcasted_shape.begin(), 1);
    }
    // broadcasted_shape now has the same shape as the new_shape, but we need to check that the actual dimensions were the same
    // for the nonbroadcasted dimensions
    // example: with cur_ndim 2, new_ndim 4, the i index starts at 2, which would be the broadcasted shape
    // for (int i = new_ndim - cur_ndim; i < broadcasted_shape.size(); ++i) {
    //     if (broadcasted_shape[i] != new_shape[i]) {
    //         throw std::runtime_error("Invalid shapes for broadcast, mismatched dimensions with sizes greater than 1");
    //     }
    // }
    self.ndim = new_ndim;
    size_t acc = 1;
    for (int i = new_ndim - 1; i >= 0; --i) {
        self.strides[i] = acc;
        self.shape[i] = broadcasted_shape[i];
        acc *= self.shape[i];
    }
}

custom::Tensor repeat_interleave (custom::Tensor& self, int dim, size_t num_repeats) { // returns on the same device
    if (dim < 0) {
        dim += self.ndim;
    }
    if (dim < 0 || dim > self.ndim - 1) {
        throw std::runtime_error("tensor.cpp: repeat_interleave dimension out of range");
    }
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

custom::Tensor deepcopy(custom::Tensor& self, cudaStream_t stream) {
    std::byte * data = nullptr;
    if (self.device >= 0) {
        // GPU to GPU
        CUDA_CHECK(cudaSetDevice(self.device));
        CUDA_CHECK(cudaMalloc(&data, self.nbytes()));
        CUDA_CHECK(cudaMemcpyAsync(data, self.data, self.nbytes(), cudaMemcpyDeviceToDevice, stream));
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
    empty.data = nullptr;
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
            std::fill_n((float *) tmp, ones.nelem(), 1);    
            break;    
        case TensorDType::FP16:
            std::fill_n((__half *) tmp, ones.nelem(), 1);
            break;
        case TensorDType::BF16:
                std::fill_n((__nv_bfloat16 *) tmp, ones.nelem(), 1);
            break;
        default:
            std::fill_n((float *) tmp, ones.nelem(), 1);    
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
    return std::move(custom::empty({self.shape.begin(), self.shape.begin() + self.ndim}, dtype_to_use, self.device));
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
    custom::Tensor new_tensor = custom::Tensor(conv_shape, dtype_cast_ptr(from_torch_type(tensor_type), tensor.data_ptr()), 
        false, device, from_torch_type(tensor_type));
    // printf("torch device: %d\n", device);
    // printf("new_tensor device: %d\n", new_tensor.device);
    return std::move(new_tensor);
}



custom::Tensor concat(std::vector<custom::Tensor*> tensors, int dim) {
    if (tensors.size() <= 1) {
        throw std::runtime_error("tensor.cpp: concat requires at least two tensors");
    }
    if (dim < 0) {
        dim += tensors[0]->ndim;
    }
    size_t new_dim_size = 0;
    int common_device = tensors[0]->device;
    TensorDType common_dtype = tensors[0]->dtype;
    std::array<size_t, 5> common_shape = tensors[0]->shape;
    common_shape[dim] = 0;
    int largest_tensor_ind = 0;
    for (int i = 0; i < tensors.size(); i++) {
        if (tensors[i]->ndim > tensors[largest_tensor_ind]->ndim) {
            largest_tensor_ind = i;
        }
    }
    for (int i = 0; i < tensors.size(); ++i) {
        new_dim_size += tensors[i]->shape[dim];
        if (common_device != tensors[i]->device || common_dtype != tensors[i]->dtype) {
            printf("Tensor %d device %d and device %d are not the same \n", i, tensors[i]->device, common_device);
            printf("Tensor %d dtype %d and dtype %d are not the same \n", i, tensors[i]->dtype, common_dtype);
            throw std::runtime_error("tensor.cpp: All tensors must have the same device and dtype");
        }
        std::array<size_t, 5> tmp_shape = tensors[i]->shape;
        tmp_shape[dim] = 0;
        if (tmp_shape != common_shape) {
            throw std::runtime_error("tensor.cpp: concat requires tensors to share the same shape for non-concat dimensions");
        }
        if (tensors[i]->ndim != tensors[largest_tensor_ind]->ndim) {
            throw std::runtime_error("tensor.cpp: concat requires tensors to share the same rank");
        }

    }
    std::vector<size_t> new_shape = std::vector<size_t>(tensors[0]->shape.begin(), tensors[0]->shape.begin() + tensors[0]->ndim);
    new_shape[dim] = new_dim_size;
    custom::Tensor new_tens = custom::empty(new_shape, tensors[0]->dtype, tensors[0]->device);
    // for concat, we need to write out iterate through all the outer dimensions first to get to the dimension that is strided
    std::byte * current_offset = new_tens.data;
    cudaStream_t streams[tensors.size()];
    for (int i = 0; i < tensors.size(); i++) {
        CUDA_CHECK(cudaStreamCreate(&streams[i]));
    }
    if (dim == 0) {
        for (int i = 0; i < tensors.size(); i++) {
            size_t amt_to_copy = tensors[i]->nelem();
            if (common_device < 0) {
                void * pointer = memcpy(current_offset, tensors[i]->data, 
                     get_type_size(common_dtype) * amt_to_copy);
                if (pointer == nullptr) {
                    throw std::runtime_error("tensor.cpp: Memory allocation failed");
                }
            }
            else {
                CUDA_CHECK(cudaMemcpyAsync(current_offset, tensors[i]->data, 
                    get_type_size(common_dtype) * amt_to_copy, cudaMemcpyDeviceToDevice, streams[i]));
            }
            current_offset += amt_to_copy * get_type_size(common_dtype);
        }
    }
    else {
        size_t acc = 1;
        for (int i = 0; i < dim; ++i) {
                acc *= tensors[0]->shape[i];
        }
        for (int outer = 0; outer < acc; ++outer) { // this describes the number of outer dimensions we are indexing
            for (int i = 0; i < tensors.size(); i++) { // per tensor
                size_t amt_to_copy = tensors[i]->strides[dim - 1]; // the per-tensor specific stride
                if (common_device < 0) {
                    void * pointer = memcpy(current_offset, tensors[i]->data + (amt_to_copy * get_type_size(common_dtype) * outer), 
                         get_type_size(common_dtype) * amt_to_copy);
                    if (pointer == nullptr) {
                        throw std::runtime_error("Memory allocation failed");
                    }
                }
                else {
                    CUDA_CHECK(cudaMemcpyAsync(current_offset, tensors[i]->data + (amt_to_copy * get_type_size(common_dtype) * outer), 
                    get_type_size(common_dtype) * amt_to_copy, cudaMemcpyDeviceToDevice, streams[i]));
                }
                current_offset += amt_to_copy * get_type_size(common_dtype);
            }
        }
    }

    for (int i = 0; i < tensors.size(); i++) {
        CUDA_CHECK(cudaStreamSynchronize(streams[i]));
        CUDA_CHECK(cudaStreamDestroy(streams[i]));
    }

    return std::move(new_tens);
}



custom::Tensor stack(std::vector<custom::Tensor*> tensors, int dim) {
    std::array<size_t, 5> common_shape = tensors[0]->shape;
    int common_device = tensors[0]->device;
    TensorDType common_dtype = tensors[0]->dtype;
    for (int i = 1; i < tensors.size(); i++) {
        if (tensors[i]->shape != common_shape) {
            throw std::runtime_error("tensor.cpp: All tensors must have the same shape for stack");
        }
        if (tensors[i]->dtype != common_dtype) {
            throw std::runtime_error("tensor.cpp: All tensors must be the same dtype");
        }
        if (tensors[i]->device != common_device) {
            throw std::runtime_error("tensor.cpp: All tensors must be on the same device");
        }
    }
    size_t common_ndim = tensors[0]->ndim;
    if (!(dim >= 0 && dim <= common_ndim)) {
        throw std::runtime_error("tensor.cpp: dim is out of range for stack");
    }
    std::vector<size_t> new_shape = std::vector<size_t>(common_shape.begin(), common_shape.begin() + common_ndim);
    new_shape.insert(new_shape.begin() + dim, tensors.size());
    custom::Tensor new_tens = custom::empty(new_shape, common_dtype, common_device);
    size_t stride = new_tens.strides[dim];
    std::byte* current_offset = new_tens.data;

    cudaStream_t streams[tensors.size()];
    for (int i = 0; i < tensors.size(); i++) {
        CUDA_CHECK(cudaStreamCreate(&streams[i]));
    }

    if (dim == 0) {
        for (int i = 0; i < tensors.size(); i++) {
            size_t amt_to_copy = tensors[i]->nbytes();
            if (common_device >= 0) {
                CUDA_CHECK(cudaMemcpyAsync(current_offset, tensors[i]->data, amt_to_copy, cudaMemcpyDeviceToDevice, streams[i]));
            }
            else {
                memcpy(current_offset, tensors[i]->data, amt_to_copy);
            }
            current_offset += amt_to_copy;
        }
    }
    else {
        // collect outer dimensions first
        size_t outer_acc = 1;
        for (int i = 0; i < dim; i++) {
            outer_acc *= new_tens.shape[i];
        }

        for (int outer = 0; outer < outer_acc; ++outer) {

            for (int i = 0; i < tensors.size(); i++) {
                size_t amt_to_copy = tensors[i]->strides[dim - 1] * get_type_size(common_dtype);
                if (common_device >= 0) {
                    CUDA_CHECK(cudaMemcpy(current_offset, tensors[i]->data + outer * amt_to_copy, 
                        amt_to_copy, cudaMemcpyDeviceToDevice));
                }
                else {
                    memcpy(current_offset, tensors[i]->data + outer * amt_to_copy, amt_to_copy);
                }
                current_offset += amt_to_copy;
            }
        }
    }

    for (int i = 0; i < tensors.size(); i++) {
        CUDA_CHECK(cudaStreamSynchronize(streams[i]));
        CUDA_CHECK(cudaStreamDestroy(streams[i]));
    }
    return new_tens;
}

custom::Tensor unsqueeze(custom::Tensor& other, int dim) {
    // this will modify in place
    int new_ndim = other.ndim + 1;
    int new_dim = dim < 0 ? new_ndim + dim : dim;

}

// NOTE: squeeze will ONLY RETURN VIEWS
custom::Tensor squeeze(custom::Tensor& other) {
    std::vector<size_t> new_shape;
    for (int i = 0; i < other.ndim; i++) {
        if (other.shape[i] > 1) {
            new_shape.push_back(other.shape[i]);
        }
    }
    // in the case of shape (1,) we return an empty tensor
    custom::Tensor new_tens = custom::Tensor(new_shape, other.data, false, other.device, other.dtype);
    return std::move(new_tens);
}


torch::Tensor custom::Tensor::to_torch_tensor() const {
    std::vector<int64_t> torch_shape(this->shape.begin(), this->shape.begin() + this->ndim);
    c10::IntArrayRef torch_shape_ref(torch_shape);
    torch::TensorOptions options = torch::TensorOptions().dtype(to_torch_type(this->dtype));
    if (device < 0) {
        options = options.device(torch::kCPU);
    }
    else {
        options = options.device(torch::kCUDA, device);
    }
    torch::Tensor torch_tensor = torch::from_blob(this->data, torch_shape_ref, options);
    return std::move(torch_tensor);
}

// Tensor constructors and operators
custom::Tensor::Tensor() {
    // default constructor
    this->dtype = TensorDType::FP32;
    this->ndim = 0;
    this->data = nullptr;
}

custom::Tensor::Tensor(const std::vector<size_t> &shape, TensorDType dtype) {
    size_t ndim = shape.size();
    if (ndim > 5) {
        throw std::runtime_error("tensor.cpp: Tensor supports at most 5 dimensions");
    }
    size_t acc = 1;
    for (int i = ndim - 1; i >= 0; --i) {
        this->shape[i] = static_cast<size_t>(shape[i]);
        this->strides[i] = acc;
        acc *= static_cast<size_t>(shape[i]);
    }
    this->dtype = dtype;
    this->ndim = static_cast<size_t>(ndim);
    this->device = -1;
    this->data = nullptr;
}

custom::Tensor::Tensor(const std::vector<size_t> &shape, TensorDType dtype, int device) {
    // if owns_memory is not provided, we will allocate memory on the device
    size_t ndim = shape.size();
    if (ndim > 5) {
        throw std::runtime_error("tensor.cpp: Tensor supports at most 5 dimensions");
    }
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
custom::Tensor::Tensor(const std::vector<size_t> &shape, void * data, bool owns_memory,TensorDType dtype) {
    size_t ndim = shape.size();
    if (ndim > 5) {
        throw std::runtime_error("tensor.cpp: Tensor supports at most 5 dimensions");
    }
    size_t acc = 1;
    for (int i = ndim - 1; i >= 0; --i) {
        this->shape[i] = static_cast<size_t>(shape[i]);
        this->strides[i] = acc;
        acc *= static_cast<size_t>(shape[i]);
    }
    this->data = nullptr;
    this->dtype = dtype;
    this->ndim = static_cast<size_t>(ndim);
    this->device = -1;
    this->owns_memory = owns_memory;
    if (owns_memory) {
        if (device < 0) {
            this->data = (std::byte *) malloc(this->nbytes());
            if (data != nullptr) {
                memcpy(this->data, data, this->nbytes());
            }
        }
        else {
            CUDA_CHECK(cudaMalloc(&this->data, this->nbytes()));
            if (data != nullptr) {
                cudaPointerAttributes attributes;
                cudaPointerGetAttributes(&attributes, data);
                if (attributes.type != cudaMemoryTypeDevice) {
                    throw std::runtime_error("tensor.cpp: Expected device memory for GPU tensor data");
                }
                CUDA_CHECK(cudaMemcpy(this->data, data, this->nbytes(), cudaMemcpyDeviceToDevice));
            }
        }
    }
    else {
        this->data = (std::byte *)data;
    }
}

custom::Tensor::Tensor(const std::vector<size_t> &shape, void * data, bool owns_memory, int device, TensorDType dtype) {
    size_t ndim = shape.size();
    if (ndim > 5) {
        throw std::runtime_error("tensor.cpp: Tensor supports at most 5 dimensions");
    }
    size_t acc = 1;
    for (int i = ndim - 1; i >= 0; --i) {
        this->shape[i] = static_cast<size_t>(shape[i]);
        this->strides[i] = acc;
        acc *= static_cast<size_t>(shape[i]);
    }
    this->dtype = dtype;
    this->ndim = static_cast<size_t>(ndim);
    this->data = nullptr;
    this->device = device;
    this->owns_memory = owns_memory;
    
    if (owns_memory) {
        if (device < 0) {
            this->data = (std::byte *) malloc(this->nbytes());
            if (data != nullptr) {
                memcpy(this->data, data, this->nbytes());
            }
        }
        else {
            CUDA_CHECK(cudaMalloc(&this->data, this->nbytes()));
            if (data != nullptr) {
                CUDA_CHECK(cudaMemcpy(this->data, data, this->nbytes(), cudaMemcpyDeviceToDevice));
            }
        }
    }
    else {
        this->data = (std::byte *)data;
    }
}

custom::Tensor::Tensor(const std::vector<size_t> &shape, int ndim, std::byte *data,
               bool owns_memory, int device, int rank,
               TensorDType dtype) {
    if (ndim > 5) {
        throw std::runtime_error("tensor.cpp: Tensor supports at most 5 dimensions");
    }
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
    if (index.ndim > ndim) {
        throw std::runtime_error("tensor.cpp: Index dimensionality exceeds tensor rank");
    }

    torch::Tensor torch_copy = this->to_torch_tensor();
    std::vector<at::indexing::TensorIndex> torch_indices;
    for (int i = 0; i < index.ndim; i++) {
        IndexType index_type = index.index[i];
        if (std::holds_alternative<int>(index_type)) {
            torch_indices.push_back(std::get<int>(index_type));
        }
        else if (std::holds_alternative<Slice>(index_type)) {
            Slice custom_slice = std::get<Slice>(index_type);
            at::indexing::Slice slice(custom_slice.start,
                 custom_slice.end, custom_slice.step);
            torch_indices.push_back(slice);
        }
        else if (std::holds_alternative<std::string>(index_type)) {
            std::string custom_string = std::get<std::string>(index_type);
            if (custom_string == "...") {
                torch_indices.push_back(at::indexing::Ellipsis);
                break;
            }
            else if (custom_string == ":") {
                torch_indices.push_back(at::indexing::Slice(0, this->shape[i], 1));
            }
            else {
                throw std::runtime_error("tensor.cpp: Invalid index string");   
            }
        }
        else if (std::holds_alternative<std::reference_wrapper<Tensor>>(index_type)) {
            Tensor& custom_tensor = std::get<std::reference_wrapper<Tensor>>(index_type);
            torch_indices.push_back(custom_tensor.to_torch_tensor());
        }

    }
    torch::Tensor torch_slice = torch_copy.index(torch_indices);
    custom::Tensor new_tensor_view = custom::from_torch_tensor(torch_slice);
    custom::Tensor indexed_tensor = custom::deepcopy(new_tensor_view);
    return std::move(indexed_tensor);
};

Tensor custom::Tensor::operator[](std::initializer_list<IndexType> indices) const {
    size_t index_ndim = indices.size();
    if (index_ndim > ndim) {
        throw std::runtime_error("tensor.cpp: Index dimensionality exceeds tensor rank");
    }
    torch::Tensor torch_copy = this->to_torch_tensor();
    std::vector<at::indexing::TensorIndex> torch_indices;
    int cur_ind = 0;
    for (IndexType index: indices) {
        if (std::holds_alternative<int>(index)) {
            torch_indices.push_back(std::get<int>(index));
        }
        else if (std::holds_alternative<Slice>(index)) {
            Slice custom_slice = std::get<Slice>(index);
            at::indexing::Slice slice(custom_slice.start, custom_slice.end, custom_slice.step);
            torch_indices.push_back(slice);
        }
        else if (std::holds_alternative<std::string>(index)) {
            std::string custom_string = std::get<std::string>(index);
            if (custom_string == "...") {
                torch_indices.push_back(at::indexing::Ellipsis);
                break;
            }
            else if (custom_string == ":") {
                torch_indices.push_back(at::indexing::Slice(0, this->shape[cur_ind], 1));
            }
            else {
                throw std::runtime_error("tensor.cpp: Invalid index string");   
            }
        }
        else if (std::holds_alternative<std::reference_wrapper<Tensor>>(index)) {
            Tensor& custom_tensor = std::get<std::reference_wrapper<Tensor>>(index);
            torch_indices.push_back(custom_tensor.to_torch_tensor());
        }
        cur_ind++;
    }
    torch::Tensor torch_slice = torch_copy.index(torch_indices);
    custom::Tensor new_tensor_view = custom::from_torch_tensor(torch_slice);
    custom::Tensor indexed_tensor = custom::deepcopy(new_tensor_view);
    return std::move(indexed_tensor);
}

template <typename T>
void custom::Tensor::index_put(Index index, T value) {
    if (this->device >= 0) {
        printf("Warning - performing index_put on a GPU is implemented, but is not recommended because it is slow\n");
    }
    if (!tensordtype_match<T>(this->dtype)) {
        throw std::runtime_error("tensor.cpp: Index put value type does not match tensor dtype");
    }
    torch::Tensor torch_copy = this->to_torch_tensor();
    std::vector<at::indexing::TensorIndex> torch_indices;
    for (int i = 0; i < index.ndim; i++) {
        IndexType index_type = index.index[i];
        if (std::holds_alternative<int>(index_type)) {
            torch_indices.push_back(std::get<int>(index_type));
        }
        else if (std::holds_alternative<Slice>(index_type)) {
            Slice custom_slice = std::get<Slice>(index_type);
            at::indexing::Slice slice(custom_slice.start, custom_slice.end, custom_slice.step);
            torch_indices.push_back(slice);
        }
        else if (std::holds_alternative<std::string>(index_type)) {
            std::string custom_string = std::get<std::string>(index_type);
            if (custom_string == "...") {
                torch_indices.push_back(at::indexing::Ellipsis);
                break;
            }
            else if (custom_string == ":") {
                torch_indices.push_back(at::indexing::Slice(0, this->shape[i], 1));
            }
            else {
                throw std::runtime_error("tensor.cpp: Invalid index string");   
            }
        }
        else if (std::holds_alternative<std::reference_wrapper<Tensor>>(index_type)) {
            Tensor& custom_tensor = std::get<std::reference_wrapper<Tensor>>(index_type);
            torch_indices.push_back(custom_tensor.to_torch_tensor());
        }
    }
    torch_copy.index_put_(torch_indices, value);

}
template <typename T>
void custom::Tensor::index_put(std::initializer_list<IndexType> indices, T value) {
    if (this->device >= 0) {
        printf("Warning - performing index_put on a GPU is implemented, but is not recommended because it is slow\n");
    }
    if (!tensordtype_match<T>(this->dtype)) {
        throw std::runtime_error("tensor.cpp: Index put value type does not match tensor dtype");
    }
    torch::Tensor torch_copy = this->to_torch_tensor();
    std::vector<at::indexing::TensorIndex> torch_indices;
    int cur_ind = 0;
    for (IndexType index: indices) {
        if (std::holds_alternative<int>(index)) {
            torch_indices.push_back(std::get<int>(index));
        }
        else if (std::holds_alternative<Slice>(index)) {
            Slice custom_slice = std::get<Slice>(index);
            at::indexing::Slice slice(custom_slice.start, custom_slice.end, custom_slice.step);
            torch_indices.push_back(slice);
        }
        else if (std::holds_alternative<std::string>(index)) {
            std::string custom_string = std::get<std::string>(index);
            if (custom_string == "...") {
                torch_indices.push_back(at::indexing::Ellipsis);
                break;
            }
            else if (custom_string == ":") {
                torch_indices.push_back(at::indexing::Slice(0, this->shape[cur_ind], 1));
            }
            else {
                throw std::runtime_error("tensor.cpp: Invalid index string");   
            }
        }
        else if (std::holds_alternative<std::reference_wrapper<Tensor>>(index)) {
            Tensor& custom_tensor = std::get<std::reference_wrapper<Tensor>>(index);
            torch_indices.push_back(custom_tensor.to_torch_tensor());
        }
        cur_ind++;
    }
    torch_copy.index_put_(torch_indices, value);
}


custom::Tensor &custom::Tensor::operator=(custom::Tensor &&other) {
    if (this == &other) {
        return *this;
    }
    if (this->owns_memory && this->data) {
        if (this->device < 0)
            free(this->data);
        else {
            CUDA_CHECK(cudaFree(this->data));
        }
    }
    this->data = other.data;
    this->owns_memory = other.owns_memory;
    this->device = other.device;
    this->ndim = other.ndim;
    this->dtype = other.dtype;
    this->shape = other.shape;
    this->strides = other.strides;
    this->name = std::move(other.name);

    other.data = nullptr;
    other.owns_memory = false;
    other.ndim = 0;
    other.device = -1;

    return *this;
}



// should only be used for debugging
bool custom::Tensor::is_finite() const {
    std::byte* tmp_data = (std::byte*)malloc(this->nbytes());
    if (this->device >= 0) {
        CUDA_CHECK(cudaMemcpy(tmp_data, this->data, this->nbytes(), cudaMemcpyDeviceToHost));
    }
    else {
        memcpy(tmp_data, this->data, this->nbytes());
    }
    if (this->dtype == TensorDType::FP32) {
        float* float_data = reinterpret_cast<float*>(tmp_data);
        for (int i = 0; i < this->nelem(); i++) {
            if (__isnan(float_data[i])) {
                return false;
            }
        }
    }
    else if (this->dtype == TensorDType::FP16) {
        half* half_data = reinterpret_cast<half*>(tmp_data);
        for (int i = 0; i < this->nelem(); i++) {
            if (__isnan(half_data[i])) {
                return false;
            }
        }
    }
    else if (this->dtype == TensorDType::BF16) {
        __nv_bfloat16* bfloat16_data = reinterpret_cast<__nv_bfloat16*>(tmp_data);
        for (int i = 0; i < this->nelem(); i++) {
            if (__isnan(bfloat16_data[i])) {
                return false;
            }
        }
    }
    free(tmp_data);
    return true;
}

custom::Tensor::~Tensor() {
    
    if (this->owns_memory && this->data) {
        if (device < 0) {
            free(this->data);
            this->data = nullptr;
        }
        else {
            cudaPointerAttributes attributes;
            cudaPointerGetAttributes(&attributes, this->data);
            // printf(
            // "ptr=%p type=%d device=%d\n",
            //     this->data,
            //     int(attributes.type),        // cudaMemoryTypeHost/Device/Managed/Unregistered
            //     attributes.device);           // which GPU allocated it
            if (attributes.type == cudaMemoryTypeDevice && attributes.device == this->device) {
                // printf("owns memory, %d, device, %d, name: %s\n", this->owns_memory, this->device, this->name.c_str());
                CUDA_CHECK(cudaFree(this->data));
                CUDA_CHECK(cudaDeviceSynchronize());
                this->data = nullptr;
            }
        }
    }
}


custom::Tensor custom::Tensor::operator+(custom::Tensor &other) {
    if (this->device != other.device) {
        throw std::runtime_error("tensor.cpp: Cannot add tensors on different devices");
    }
    if (this->dtype != other.dtype) {
        throw std::runtime_error("tensor.cpp: Cannot add tensors with different data types");
    }
    if (this->shape != other.shape) {
        throw std::runtime_error("tensor.cpp: Cannot add tensors with different shapes");
    }
    custom::Tensor result = custom::empty_like(*this);
    add(*this, other, result, nullptr);
    return result;
}

// Explicit template instantiations for index_put
template void custom::Tensor::index_put<float>(Index index, float value);
template void custom::Tensor::index_put<bool>(Index index, bool value);
template void custom::Tensor::index_put<int32_t>(Index index, int32_t value);
template void custom::Tensor::index_put<int64_t>(Index index, int64_t value);

template void custom::Tensor::index_put<float>(std::initializer_list<IndexType> indices, float value);
template void custom::Tensor::index_put<bool>(std::initializer_list<IndexType> indices, bool value);
template void custom::Tensor::index_put<int32_t>(std::initializer_list<IndexType> indices, int32_t value);
template void custom::Tensor::index_put<int64_t>(std::initializer_list<IndexType> indices, int64_t value);

}