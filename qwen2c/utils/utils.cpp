#include "utils.h"
#include "utils/dtype.h"
#include <cuda_runtime_api.h>
#include <driver_types.h>
#include <nvtx3/nvToolsExt.h>
#include <nvtx3/nvToolsExtCudaRt.h>


cudaDeviceProp deviceProp;

template <typename T>
void pad_1d_tensor_right(custom::Tensor tensor, T pad_value, int length) {
    size_t new_length = static_cast<size_t>(length);
    tensor.data = reinterpret_cast<std::byte *>(
        realloc(tensor.data, sizeof(T) * new_length));
    size_t original_length = tensor.nelem();
    tensor.shape[0] += new_length - original_length;
    for (size_t i = original_length; i < new_length; ++i) {
        tensor.data[i] = pad_value;
    }
}

NvtxRange::NvtxRange(const char * s) noexcept{
    nvtxRangePush(s);
}
NvtxRange::NvtxRange(const std::string& base_str, int number) {
    std::string range_string = base_str + " " + std::to_string(number);
    nvtxRangePush(range_string.c_str());
}
NvtxRange::~NvtxRange() noexcept {
    nvtxRangePop();
}

PFN_cuTensorMapEncodeTiled_v12000 get_cuTensorMapEncodeTiled_v12000() {
    cudaDriverEntryPointQueryResult driver_status;
    void * cuTensorMapEncodeTiled_ptr = nullptr;
    CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &cuTensorMapEncodeTiled_ptr, 12000, cudaEnableDefault, &driver_status))
    assert (driver_status == cudaDriverEntryPointSuccess);
    return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(cuTensorMapEncodeTiled_ptr);
}
