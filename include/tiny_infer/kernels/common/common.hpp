#pragma once
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cmath>
#include <cstdint>
#include <cuda/std/limits>

template<typename vec_t, typename base_t>
struct VEC_LOAD_CVT {};

// ============================================================================
// uint16_t conversions (2 bytes)
// ============================================================================

// uint16_t -> __half (1 half)
template<>
struct VEC_LOAD_CVT<uint16_t, __half> {
    __device__ __forceinline__ static void convert(uint16_t val, __half* out) {
        *reinterpret_cast<uint16_t*>(out) = val;
    }
};

// uint16_t -> __nv_bfloat16 (1 bfloat16)
template<>
struct VEC_LOAD_CVT<uint16_t, __nv_bfloat16> {
    __device__ __forceinline__ static void convert(uint16_t val, __nv_bfloat16* out) {
        *reinterpret_cast<uint16_t*>(out) = val;
    }
};

// ============================================================================
// uint32_t conversions (4 bytes)
// ============================================================================

// uint32_t -> float (1 float)
template<>
struct VEC_LOAD_CVT<uint32_t, float> {
    __device__ __forceinline__ static void convert(uint32_t val, float* out) {
        *reinterpret_cast<uint32_t*>(out) = val;
    }
};

// uint32_t -> __half (2 halves)
template<>
struct VEC_LOAD_CVT<uint32_t, __half> {
    __device__ __forceinline__ static void convert(uint32_t val, __half* outs) {
        *reinterpret_cast<uint32_t*>(outs) = val;
    }
};

// uint32_t -> __nv_bfloat16 (2 bfloat16s)
template<>
struct VEC_LOAD_CVT<uint32_t, __nv_bfloat16> {
    __device__ __forceinline__ static void convert(uint32_t val, __nv_bfloat16* outs) {
        *reinterpret_cast<uint32_t*>(outs) = val;
    }
};

// uint32_t -> __nv_fp8_e4m3 (4 fp8s)
template<>
struct VEC_LOAD_CVT<uint32_t, __nv_fp8_e4m3> {
    __device__ __forceinline__ static void convert(uint32_t val, __nv_fp8_e4m3* outs) {
        *reinterpret_cast<uint32_t*>(outs) = val;
    }
};

// ============================================================================
// uint2 conversions (8 bytes)
// ============================================================================

// uint2 -> float (2 floats)
template<>
struct VEC_LOAD_CVT<uint2, float> {
    __device__ __forceinline__ static void convert(uint2 val, float* outs) {
        *reinterpret_cast<uint2*>(outs) = val;
    }
};

// uint2 -> __half (4 halves)
template<>
struct VEC_LOAD_CVT<uint2, __half> {
    __device__ __forceinline__ static void convert(uint2 val, __half* outs) {
        *reinterpret_cast<uint2*>(outs) = val;
    }
};

// uint2 -> __nv_bfloat16 (4 bfloat16s)
template<>
struct VEC_LOAD_CVT<uint2, __nv_bfloat16> {
    __device__ __forceinline__ static void convert(uint2 val, __nv_bfloat16* outs) {
        *reinterpret_cast<uint2*>(outs) = val;
    }
};

// uint2 -> __nv_fp8_e4m3 (8 fp8s)
template<>
struct VEC_LOAD_CVT<uint2, __nv_fp8_e4m3> {
    __device__ __forceinline__ static void convert(uint2 val, __nv_fp8_e4m3* outs) {
        *reinterpret_cast<uint2*>(outs) = val;
    }
};

// ============================================================================
// uint4 conversions (16 bytes)
// ============================================================================

// uint4 -> float (4 floats)
template<>
struct VEC_LOAD_CVT<uint4, float> {
    __device__ __forceinline__ static void convert(uint4 val, float* outs) {
        *reinterpret_cast<uint4*>(outs) = val;
    }
};

// uint4 -> __half (8 halves)
template<>
struct VEC_LOAD_CVT<uint4, __half> {
    __device__ __forceinline__ static void convert(uint4 val, __half* outs) {
        *reinterpret_cast<uint4*>(outs) = val;
    }
};

// uint4 -> __nv_bfloat16 (8 bfloat16s)
template<>
struct VEC_LOAD_CVT<uint4, __nv_bfloat16> {
    __device__ __forceinline__ static void convert(uint4 val, __nv_bfloat16* outs) {
        *reinterpret_cast<uint4*>(outs) = val;
    }
};

// uint4 -> __nv_fp8_e4m3 (16 fp8s)
template<>
struct VEC_LOAD_CVT<uint4, __nv_fp8_e4m3> {
    __device__ __forceinline__ static void convert(uint4 val, __nv_fp8_e4m3* outs) {
        *reinterpret_cast<uint4*>(outs) = val;
    }
};


template <typename from_t> __forceinline__ __host__ __device__ float to_float(from_t val) {
    if constexpr (std::is_same_v<from_t, __nv_bfloat16>) {
      return __bfloat162float(val);
    } else if constexpr (std::is_same_v<from_t, __half>) {
      return __half2float(val);
    } else if constexpr (std::is_same_v<from_t, float>) {
      return val;
    } else {
      static_assert(sizeof(from_t) == 0, "Unsupported type");
    }
  }
  
  template <typename to_t> __forceinline__ __host__ __device__ to_t from_float(float val) {
    if constexpr (std::is_same_v<to_t, __nv_bfloat16>) {
      return __float2bfloat16(val);
    } else if constexpr (std::is_same_v<to_t, __half>) {
      return __float2half(val);
    } else if constexpr (std::is_same_v<to_t, float>) {
      return val;
    }
  }