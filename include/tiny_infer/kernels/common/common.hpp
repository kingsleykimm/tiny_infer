#include "cute/swizzle.hpp"
#include <cute/config.hpp>
#include <tiny_infer/utils/cuda_common.h>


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
            return 0;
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

