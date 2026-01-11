#include <cute/swizzle.hpp>
#include <cute/config.hpp>


template <int kNumBits> 
struct VEC_LOAD {
    static auto base_init() {
        if constexpr (kNumBits > 0 && kNumBits % 128 == 0) {
            return make_uint4(0, 0, 0, 0);
        }
        else if constexpr (kNumBits > 0 && kNumBits % 64 == 0) {
            return make_uint2(0, 0);
        }
        else if constexpr (kNumBits > 0 && kNumBits % 32 == 0) {
            return 0;
        }
        else {
            CUTE_STATIC_ASSERT(kNumBits > 0, "Invalid vectorization for kNumBits");
        }
    }
    using ptr_type = decltype(base_init());
};

template<int kNumVec, size_t kNumBits>
struct VEC_LOAD_PTR {
    static auto base_init() {
        if constexpr (kNumBits > 0 && kNumBits * kNumVec == 128) {
            return make_uint4(0, 0, 0, 0);
        }
        else if constexpr (kNumBits > 0 && kNumBits * kNumVec == 64) {
            return make_uint2(0, 0);
        }
        else if constexpr (kNumBits > 0 && kNumBits * kNumVec == 32) {
            return (uint32_t)0;
        }
        else {
            CUTE_STATIC_ASSERT(kNumBits > 0, "Invalid vectorization for kNumBits");
        }
    }
    using ptr_type = decltype(base_init());
};



template<uint32_t kSwizzleMode>
struct CUTE_SWIZZLE {
    static auto get_swizzle() {
        if constexpr (kSwizzleMode == 128) {
            return cute::Swizzle<3, 4, 3>{};
        }
        else if constexpr (kSwizzleMode == 64) {
            return cute::Swizzle<2, 4, 3>{};
        }
        else if constexpr (kSwizzleMode == 32) {
            return cute::Swizzle<1, 4, 3>{};
        }
        else if constexpr (kSwizzleMode == 16 || kSwizzleMode == 0) {
            return cute::Swizzle<0, 4, 3>{};
        }
    }

    using type = decltype(get_swizzle());
};

// Helper to apply swizzle with proper 128-bit normalization
// NVIDIA swizzling operates at 128-bit (16-byte) granularity
template <typename SwizzleOp, typename dtype_t>
CUTE_HOST_DEVICE constexpr uint32_t swizzle_offset(SwizzleOp swizzle, uint32_t logical_idx) {
    constexpr uint32_t kBytesPerSwizzleUnit = 16;  // 128 bits
    constexpr uint32_t kElemsPerSwizzleUnit = kBytesPerSwizzleUnit / sizeof(dtype_t);

    uint32_t swizzle_unit = logical_idx / kElemsPerSwizzleUnit;
    uint32_t intra_unit_offset = logical_idx % kElemsPerSwizzleUnit;
    uint32_t physical_unit = swizzle(swizzle_unit);

    return physical_unit * kElemsPerSwizzleUnit + intra_unit_offset;
}

// Overload for 2D indexing (row, col) with row stride
template <typename SwizzleOp, typename dtype_t>
CUTE_HOST_DEVICE constexpr uint32_t swizzle_offset(SwizzleOp swizzle, uint32_t row, uint32_t col, uint32_t row_stride) {
    return swizzle_offset<SwizzleOp, dtype_t>(swizzle, row * row_stride + col);
}


#ifndef DEVICE_ASSERT
#define DEVICE_ASSERT(cond) \
do { \
    if (not (cond)) { \
        printf("Assertion failed: %s:%d, condition: %s\n", __FILE__, __LINE__, #cond); \
        asm("trap;"); \
    } \
} while (0)
#endif


// Torch type conversion functions are in dtype_torch.h to avoid c10 dependency
// Table of finfo attributes for FP32 and BF16
// These are the same as torch.finfo(torch.float32) and torch.finfo(torch.bfloat16)
struct DeviceTypeFInfo {
    float eps;
    float min;
    float max;
};

constexpr DeviceTypeFInfo kernel_finfo_table[] = {

    // this can be expanded later, mainly for testing
    // FP32
    {1.1920928955078125e-07f, -3.4028234663852886e+38f, 3.4028234663852886e+38f},
    // FP16 (not used here, but could be added)
    {6.103515625e-05f, -65504.0f, 65504.0f},
    // BF16
    {0.0078125f, -3.38953139e+38f, 3.38953139e+38f},
    // INT32
    {1.0f, -2147483648.0f, 2147483647.0f},
    // INT16
    {1.0f, -32768, 32767},
    // INT8
    {1.0f, -128, 127},
    // BOOL
    {1.0f, 0, 1},
    // FP8 (E4M3)
    {0.0625f, -448.0, 448.0}
};




template<typename T>
inline const DeviceTypeFInfo& get_finfo_from_typename() {
    if (std::is_same<T, float>::value) {
        return kernel_finfo_table[0];
    }
    else if (std::is_same<T, __nv_bfloat16>::value) {
        return kernel_finfo_table[1];
    }
    else if (std::is_same<T, __nv_fp8_e4m3>::value) {
        return kernel_finfo_table[7];
    }
    else {
        printf("DType is not supported yet");
        assert (false);
        return kernel_finfo_table[0];
    }
}