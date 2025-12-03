#ifndef QWEN2C_UTILS_H
#define QWEN2C_UTILS_H

#include "dtype.h"
#include "cuda_common.h"
#include <cudaTypedefs.h>

extern cudaDeviceProp deviceProp;


inline cudaDataType_t tensorDType_to_cudaDType(
    TensorDType type
) {
    switch (type) {
        case TensorDType::FP32:
            return CUDA_R_32F;
        case TensorDType::FP16:
            return CUDA_R_16F;
        case TensorDType::BF16:
            return CUDA_R_16BF;
        case TensorDType::INT32:
            return CUDA_R_32I;
        default:
            // You may want to handle error cases more gracefully
            return CUDA_R_32F;
    }
}

template<typename T>
inline cudaDataType_t toCudaDType() {

    if constexpr (std::is_same<T, float>::value) return CUDA_R_32F;
    else if constexpr (std::is_same<T, __half>::value) return CUDA_R_16F;
    else if constexpr (std::is_same<T, __nv_bfloat16>::value) return CUDA_R_16BF;
    else if constexpr (std::is_same<T, int32_t>::value) return CUDA_R_32I;
    return CUDA_R_32F;
}

// cuda compute mappings, TO
// default trait
template<typename T> struct compute_t { using type = T; };
// bfloat16 trait
template<> struct compute_t<__nv_bfloat16> { using type = float; };
template<> struct compute_t<__half> {using type = float; };
template <typename T> using compute_t_t = typename compute_t<T>::type;

// helper function for casting
template<typename T>
inline __device__ compute_t_t<T> to_compute(T val) { 
    if constexpr (std::is_same<T, __nv_bfloat16>::value ) {
        return  __bfloat162float(val);
    }
    else if constexpr (std::is_same<T, __half>::value) {
        return __half2float(val);
    }
    else if constexpr (std::is_same<T, float>::value) {
        return val;
    }
    else {
        static_assert(sizeof(T) == 0, "dtype is not supported yet");
    }
 }
template <typename T>
inline __device__ T from_compute(compute_t_t<T> val) {
    if constexpr (std::is_same<T, __nv_bfloat16>::value) {
        return __float2bfloat16(val);
    }
    else if constexpr (std::is_same<T, __half>::value) {
        return __float2half(val);
    }
    else if constexpr (std::is_same<T, float>::value) {
        return val;
    }
    else {
        static_assert(sizeof(T) == 0, "dtype is not supported yet");
    }
}

template <TensorDType dtype> struct tDType_t { };
template<> struct tDType_t<TensorDType::FP32> {using type = float; };
template<> struct tDType_t<TensorDType::BF16> {using type = __nv_bfloat16; };
template<> struct tDType_t<TensorDType::FP16> {using type = __half; };

template<typename T>
inline bool tensordtype_match(TensorDType dtype) {
    if (dtype == TensorDType::FP32) {
        return std::is_same<T, float>::value;
    }
    else if (dtype == TensorDType::BF16) {
        return std::is_same<T, __nv_bfloat16>::value;
    }
    else if (dtype == TensorDType::FP16) {
        return std::is_same<T, __half>::value;
    }
    else {
        return false;
    }
}

template<TensorDType T>
inline typename tDType_t<T>::type from_tensordtype() {
    if (T == TensorDType::FP32) {
        return float();
    }
    else if (T == TensorDType::BF16) {
        return __nv_bfloat16();
    }
    else if (T == TensorDType::FP16) {
        return __half();
    }

}

// based off llm.c implementation of Nvtx range
class NvtxRange {
    public:
        explicit NvtxRange(const char * s) noexcept; 
        NvtxRange(const std::string& base_str, int number);
        ~NvtxRange() noexcept;
};



// PFN_cuTensorMapEncodeTiled_v12000 get_cuTensorMapEncodeTiled_v12000();

#endif  // QWEN2C_UTILS_H
