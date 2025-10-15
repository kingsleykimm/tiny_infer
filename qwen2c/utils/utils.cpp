#include "utils.h"
#include "utils/dtype.h"
#include <nvtx3/nvToolsExt.h>
#include <nvtx3/nvToolsExtCudaRt.h>

cudaDeviceProp deviceProp;

template <typename T>
void pad_1d_tensor_right(Tensor tensor, T pad_value, int length) {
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