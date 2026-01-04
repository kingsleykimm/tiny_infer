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
