/*
Based off of
https://github.com/deepseek-ai/DeepGEMM/blob/main/deep_gemm/include/deep_gemm/common/sm90_utils.cuh
 */
#pragma once
#include <cute/arch/cluster_sm90.hpp>
#include <cute/arch/copy_sm90_desc.hpp>
#include <cute/arch/copy_sm90_tma.hpp>
#include <cute/arch/mma_sm90_desc.hpp>
#include <cute/arch/mma_sm90_gmma.hpp>
#include <cute/arch/mma_sm90_gmma_ext.hpp>
#include <cute/numeric/integer_sequence.hpp>
#include <cutlass/numeric_types.h>
#include <cutlass/pipeline/sm90_pipeline.hpp>
#include <tiny_infer/utils/dtype.h>
#include <tiny_infer/utils/tensor.h>
#include <tiny_infer/utils/types.h>

template <typename TA, typename TB> CUTE_HOST_DEVICE int ceil_div(TA a, TB b) { return (a + b - 1) / b; }

// align a to b
template <typename TA, typename TB> CUTE_HOST_DEVICE int align(TA a, TB b) { return ceil_div(a, b) * b; }

template <int N_, typename MMA> struct FP8MMA {
  template <size_t... Idx>
  __forceinline__ __device__ static void call_fma_impl(uint64_t const &desc_a, uint64_t const &desc_b, float *d,
                                                       bool scale_d, cutlass::index_sequence<Idx...>) {
    using namespace cute::SM90::GMMA;
    MMA::fma(desc_a, desc_b, d[Idx]..., (scale_d ? ScaleOut::One : ScaleOut::Zero));
  }

  __forceinline__ __device__ static void wgmma(uint64_t const &desc_a, uint64_t const &desc_b, float *d, bool scale_d) {
    call_fma_impl(desc_a, desc_b, d, scale_d, cutlass::make_index_sequence<N_ / 2>{});
  }

  static constexpr int M = 64;
  static constexpr int N = N_;
  static constexpr int K = 32;
  static constexpr int kNumAccum = M * N / 128;
  // kNumAccum - 128 describes the number of FP32 accum registers used per WGMMA
  // tile, and this is a fixed bound because of per SM register capacities. So
  // we need to tile the M x N shape with these 128 regs.
};

template <int N> struct FP8MMASelector {

  static constexpr auto select_mma() {
    using namespace cute::SM90::GMMA;
    if constexpr (N == 8)
      return MMA_64x8x32_F32E4M3E4M3_SS_TN();
    if constexpr (N == 16)
      return MMA_64x16x32_F32E4M3E4M3_SS_TN();
    if constexpr (N == 24)
      return MMA_64x24x32_F32E4M3E4M3_SS_TN();
    if constexpr (N == 32)
      return MMA_64x32x32_F32E4M3E4M3_SS_TN();
    if constexpr (N == 40)
      return MMA_64x40x32_F32E4M3E4M3_SS_TN();
    if constexpr (N == 48)
      return MMA_64x48x32_F32E4M3E4M3_SS_TN();
    if constexpr (N == 56)
      return MMA_64x56x32_F32E4M3E4M3_SS_TN();
    if constexpr (N == 64)
      return MMA_64x64x32_F32E4M3E4M3_SS_TN();
    if constexpr (N == 72)
      return MMA_64x72x32_F32E4M3E4M3_SS_TN();
    if constexpr (N == 80)
      return MMA_64x80x32_F32E4M3E4M3_SS_TN();
    if constexpr (N == 88)
      return MMA_64x88x32_F32E4M3E4M3_SS_TN();
    if constexpr (N == 96)
      return MMA_64x96x32_F32E4M3E4M3_SS_TN();
    if constexpr (N == 104)
      return MMA_64x104x32_F32E4M3E4M3_SS_TN();
    if constexpr (N == 112)
      return MMA_64x112x32_F32E4M3E4M3_SS_TN();
    if constexpr (N == 120)
      return MMA_64x120x32_F32E4M3E4M3_SS_TN();
    if constexpr (N == 128)
      return MMA_64x128x32_F32E4M3E4M3_SS_TN();
    if constexpr (N == 136)
      return MMA_64x136x32_F32E4M3E4M3_SS_TN();
    if constexpr (N == 144)
      return MMA_64x144x32_F32E4M3E4M3_SS_TN();
    if constexpr (N == 152)
      return MMA_64x152x32_F32E4M3E4M3_SS_TN();
    if constexpr (N == 160)
      return MMA_64x160x32_F32E4M3E4M3_SS_TN();
    if constexpr (N == 168)
      return MMA_64x168x32_F32E4M3E4M3_SS_TN();
    if constexpr (N == 176)
      return MMA_64x176x32_F32E4M3E4M3_SS_TN();
    if constexpr (N == 184)
      return MMA_64x184x32_F32E4M3E4M3_SS_TN();
    if constexpr (N == 192)
      return MMA_64x192x32_F32E4M3E4M3_SS_TN();
    if constexpr (N == 200)
      return MMA_64x200x32_F32E4M3E4M3_SS_TN();
    if constexpr (N == 208)
      return MMA_64x208x32_F32E4M3E4M3_SS_TN();
    if constexpr (N == 216)
      return MMA_64x216x32_F32E4M3E4M3_SS_TN();
    if constexpr (N == 224)
      return MMA_64x224x32_F32E4M3E4M3_SS_TN();
    if constexpr (N == 232)
      return MMA_64x232x32_F32E4M3E4M3_SS_TN();
    if constexpr (N == 240)
      return MMA_64x240x32_F32E4M3E4M3_SS_TN();
    if constexpr (N == 248)
      return MMA_64x248x32_F32E4M3E4M3_SS_TN();
    if constexpr (N == 256) // max of 256 since each thread takes an 8-column
                            // chunk of the output matrix
      return MMA_64x256x32_F32E4M3E4M3_SS_TN();
  }

  static constexpr auto select_type() { return FP8MMA<N, decltype(select_mma())>(); }

  using type = decltype(select_type());
};

template <class ClusterShape>
CUTLASS_DEVICE bool is_same_row_or_col(int dst_block_id, dim3 block_id, ClusterShape cluster_shape) {
  return (((dst_block_id % cute::size<0>(cluster_shape)) == block_id.x) ||
          (((dst_block_id / cute::size<0>(cluster_shape)) == block_id.y)));
}

template <class ClusterShape>
CUTLASS_DEVICE void setup_multicast_wgmma_threads(bool &signalling_thread, uint32_t &dst_cta_id, int warp_idx,
                                                  ClusterShape cluster_shape) {
  auto [signalling_thread_, dst_cta_id_] = cutlass::detail::spread_arrivals_to_warpgroup(threadIdx.x % 128, warp_idx);
  signalling_thread = signalling_thread_;
  dst_cta_id = dst_cta_id_;
  signalling_thread &= dst_cta_id < size(cluster_shape);
  signalling_thread &= is_same_row_or_col(dst_cta_id, cute::block_id_in_cluster(), cluster_shape);
}

// following DeepGEMM, custom TMA copy dispatch - only one thread should call in
// a single CTA
template <int BLOCK_INNER, int BLOCK_OUTER, size_t SWIZZLE_SIZE, typename tdtype_t, bool kIs3D = false>
CUTE_DEVICE void tma_copy(CUtensorMap *tensor_map, cutlass::arch::ClusterTransactionBarrier *barrier,
                          tdtype_t *smem_addr, uint32_t inner_idx, uint32_t outer_idx, int num_multicast,
                          uint32_t batch_idx = 0) {
  int swizzle_atom_size = BLOCK_INNER;
  if (SWIZZLE_SIZE > 0) {
    // the SWIZZLE_SIZE will be in bytes i.e (32B)
    // this is the box size that TMA is restricted to - the amount that it can
    // load in a single operation will be the SWIZZLE_SIZE / type_size
    swizzle_atom_size = SWIZZLE_SIZE / cutlass::bits_to_bytes(cutlass::sizeof_bits<tdtype_t>::value);
  }
  // NOTE : Shared memory layout is like this:
  /*
  Shared Memory Layout:
┌──────────────────────────────┐
│  Atom 0: 64 × 32 elements    │  smem_ptr + 0 * 64 * 32
│  (outer rows 0-63, inner 0-31)│
├──────────────────────────────┤
│  Atom 1: 64 × 32 elements    │  smem_ptr + 1 * 64 * 32
│  (outer rows 0-63, inner 32-63)│
├──────────────────────────────┤
│  Atom 2: 64 × 32 elements    │  smem_ptr + 2 * 64 * 32
│  (outer rows 0-63, inner 64-95)│
├──────────────────────────────┤
│  Atom 3: 64 × 32 elements    │  smem_ptr + 3 * 64 * 32
│  (outer rows 0-63, inner 96-127)│
└──────────────────────────────┘
  */
  if constexpr (!kIs3D) {
    if (num_multicast == 1) {
      for (int i = 0; i < BLOCK_INNER / swizzle_atom_size; i++) {
        // the cache_hint variable describes the policy used when evicting old
        // data form the cache - EVICT_NORMAL uses the hardware default LRU
        // policy
        cute::SM90_TMA_LOAD_2D::copy(tensor_map, barrier, static_cast<uint64_t>(cute::TMA::CacheHintSm90::EVICT_NORMAL),
                                     smem_addr + i * swizzle_atom_size * BLOCK_OUTER, inner_idx + i * swizzle_atom_size,
                                     outer_idx); // has to match the ordering of the global dims /
                                                 // strides
      }
    } else {
      for (int i = 0; i < BLOCK_INNER / swizzle_atom_size; i++) {
        // room for optimization here, since following Cutlass's API we could
        // replicate the get_slice
        if (cute::block_rank_in_cluster() == 0) {
          cute::SM90_TMA_LOAD_MULTICAST_2D::copy(tensor_map, barrier, (1 << num_multicast) - 1,
                                                 static_cast<uint64_t>(cute::TMA::CacheHintSm90::EVICT_NORMAL),
                                                 smem_addr + i * swizzle_atom_size * BLOCK_OUTER,
                                                 inner_idx + i * swizzle_atom_size, outer_idx);
        }
      }
    }
  } else {
    if (num_multicast == 1) {
      for (int i = 0; i < BLOCK_INNER / swizzle_atom_size; i++) {
        // the cache_hint variable describes the policy used when evicting old
        // data form the cache - EVICT_NORMAL uses the hardware default LRU
        // policy
        cute::SM90_TMA_LOAD_3D::copy(tensor_map, barrier, static_cast<uint64_t>(cute::TMA::CacheHintSm90::EVICT_NORMAL),
                                     smem_addr + i * swizzle_atom_size * BLOCK_OUTER, inner_idx + i * swizzle_atom_size,
                                     outer_idx,
                                     batch_idx); // has to match the ordering of the global dims /
                                                 // strides
      }
    } else {
      for (int i = 0; i < BLOCK_INNER / swizzle_atom_size; i++) {
        // room for optimization here, since following Cutlass's API we could
        // replicate the get_slice
        if (cute::block_rank_in_cluster() == 0) {
          cute::SM90_TMA_LOAD_MULTICAST_3D::copy(tensor_map, barrier, (1 << num_multicast) - 1,
                                                 static_cast<uint64_t>(cute::TMA::CacheHintSm90::EVICT_NORMAL),
                                                 smem_addr + i * swizzle_atom_size * BLOCK_OUTER,
                                                 inner_idx + i * swizzle_atom_size, outer_idx, batch_idx);
        }
      }
    }
  }
}

// always assume swizzle size of 128B
template <class PointerType>
CUTE_DEVICE cute::GmmaDescriptor make_smem_desc(PointerType smem_ptr, const int &LBO = 0, const int &SBO = 1024) {
  cute::GmmaDescriptor desc;
  uintptr_t base_address = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  desc.bitfield.base_offset_ = 0; // from shared memory alignment
  // matrix-descriptor-encode, from the docs takes the last 18 bytes, then
  // shifts down by 4 to create the 14 bits
  desc.bitfield.start_address_ = (base_address & 0x3ffff) >> 4;
  desc.bitfield.layout_type_ = 1; // always 128B swizzle
  desc.bitfield.leading_byte_offset_ = LBO >> 4;
  desc.bitfield.stride_byte_offset_ = SBO >> 4;
  return desc;
}

// inline ptx
// store into shared, "l" = long, "f" = float
CUTE_DEVICE void st_shared(const float *ptr, float val) {
  asm volatile("st.shared.f32 [%0], %1;" ::"l"(__cvta_generic_to_shared(ptr)), "f"(val));
}

CUTE_DEVICE float ld_shared(const float *ptr) {
  float ret;
  asm volatile("ld.shared.f32 %0, [%1];" : "=f"(ret) : "l"(__cvta_generic_to_shared(ptr)));
  return ret;
}

CUTE_DEVICE uint32_t ld_shared(const uint32_t *ptr) {
  uint32_t ret;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(ret) : "l"(__cvta_generic_to_shared(ptr)));
}

// special STSM matrix instruction (CC 9.0 <=) that loads from rMem to Smem
template <typename dtype_t> struct custom_SM90_U32x2_STSM_N {
  CUTE_DEVICE static void copy(dtype_t src_0, dtype_t src_1, void *smem_dst) {
    const uint32_t src[2] = {*reinterpret_cast<uint32_t *>(&src_0), *reinterpret_cast<uint32_t *>(&src_1)};
    asm volatile(
        "stmatrix.sync.aligned.x2.m8n8.shared.bf16 [%0], {%1, %2};\n" ::"l"(__cvta_generic_to_shared(smem_dst)),
        "r"(src[0]), "r"(src[1]));
  }
};

// vectorized loads
template <size_t PADDED_SF_K> struct vec_load_size;

template <> struct vec_load_size<2> {
  using type = float2;
};

template <> struct vec_load_size<4> {
  using type = float4;
};
