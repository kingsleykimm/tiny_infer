#pragma once

#include <tiny_infer/utils/tensor.h>
#include <tiny_infer/utils/dtype.h>
#include <tiny_infer/utils/types.h>

namespace tiny_infer {
namespace data {

using ::c10::ScalarType;
using ::ScaleFactor;
using ::Major;
using ::GemmType;

namespace custom {
using ::at::Tensor;
using ::custom::Weight;
}  // namespace custom

namespace custom {
using ::custom::empty;
using ::custom::empty_like;
using ::custom::zeros;
using ::custom::zeros_like;
using ::custom::ones;
using ::custom::ones_like;
using ::custom::full;
using ::custom::full_like;
using ::custom::view;
using ::custom::deepcopy;
using ::custom::shallow_copy;
using ::custom::concat;
using ::custom::stack;
using ::custom::squeeze;
using ::custom::unsqueeze;
using ::custom::repeat;
using ::custom::repeat_interleave;
using ::custom::pad_sequence;
using ::custom::broadcast_to;
using ::custom::to_c10_device;
using ::custom::to_int_device;
using ::custom::dtype_of;
using ::custom::is_mn_major;
using ::custom::major_of;
using ::custom::tolist;
using ::custom::to_string;
using ::custom::tensor_is_finite;

}  // namespace custom

using ::get_type_size;
using ::type_to_string;
using ::from_torch_type;
using ::to_torch_type;
using ::DTypeFInfo;
using ::get_finfo_from_TDType;

}  // namespace data
}  // namespace tiny_infer
