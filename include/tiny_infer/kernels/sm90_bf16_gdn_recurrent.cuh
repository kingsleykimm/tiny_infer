#include "cute/arch/copy_sm90_desc.hpp"
#include "cute/arch/copy_sm90_tma.hpp"
#include "cute/arch/mma_sm90_gmma.hpp"
#include "cute/config.hpp"
#include "cutlass/arch/reg_reconfig.h"
#include "tiny_infer/utils/error.hpp"
#include <cute/swizzle.hpp>
#include <cutlass/arch/barrier.h>
#include <tiny_infer/jit/utils/culib.hpp>
#include <tiny_infer/kernels/common/common.hpp>
#include <tiny_infer/kernels/common/scheduler.cuh>
#include <tiny_infer/kernels/common/sm90_utils.cuh>
#include <type_traits>

template <uint32_t SHAPE_K, uint32_t SHAPE_V, uint32_t kNumVHeads, uint32_t kNumKHeads, uint32_t BLOCK_V,
          uint32_t kNumBlocks, uint32_t kNumTMAThreads, uint32_t kNumMathThreads, uint32_t kSeqLen, bool kIsVarLen,
          bool kIsInitialState, bool kIsQKNorm>
__global__ void fused_recurrent_gated_delta_rule_bf16(CUTE_GRID_CONSTANT cute::TmaDescriptor q_tensor_map,
                                                      CUTE_GRID_CONSTANT cute::TmaDescriptor k_tensor_map,
                                                      CUTE_GRID_CONSTANT cute::TmaDescriptor v_tensor_map,
                                                      CUTE_GRID_CONSTANT cute::TmaDescriptor state_tensor_map,
                                                      __nv_bfloat16 *out, const __nv_bfloat16 *beta_ptr, int batch_size,
                                                      int shape_k, int shape_v, int *cu_seqlens) {

  CUTE_STATIC_ASSERT(BLOCK_V >= 64, "BLOCK_V >= 64 In order for TMA-aligned loads");

  // we want kIsVarLen is true or kSeqLen > 0, exclusive or
  CUTE_STATIC_ASSERT(kIsVarLen ^ (kSeqLen > 0), "Exactly one of kIsVarLen or fixed kSeqLen must be active");
  DEVICE_ASSERT(!kIsVarLen && cu_seqlens != nullptr);

  auto lane_predicate = cute::elect_one_sync();
  int warpIdx = threadIdx.x / 32;
  constexpr int kNumMathWarps = kNumMathThreads / 32;
  int lane_idx = threadIdx.x & 0x1f;
  CUTE_STATIC_ASSERT(BLOCK_V % kNumMathWarps == 0, "Invalid number of math warps");
  if (lane_predicate) {
    cute::prefetch_tma_descriptor(&q_tensor_map);
    cute::prefetch_tma_descriptor(&k_tensor_map);
    cute::prefetch_tma_descriptor(&v_tensor_map);
    if constexpr (kIsInitialState) {
      cute::prefetch_tma_descriptor(&state_tensor_map);
    }
  }
  __syncwarp();
  // set up shared memory

  // we need to store a QKV, O, M, U and W
  // no swizzling

  extern __shared__ __align__(1024) char shared[];
  constexpr uint32_t SMEM_Q_SIZE = ti_align(sizeof(__nv_bfloat16) * SHAPE_K, 128);
  constexpr uint32_t SMEM_K_SIZE = ti_align(sizeof(__nv_bfloat16) * SHAPE_K, 128);
  constexpr uint32_t SMEM_V_SIZE = ti_align(sizeof(__nv_bfloat16) * BLOCK_V, 128);
  constexpr uint32_t SMEM_O_SIZE = ti_align(sizeof(__nv_bfloat16) * BLOCK_V, 128);
  constexpr uint32_t SMEM_HIDDEN_SIZE = ti_align(sizeof(__nv_bfloat16) * SHAPE_K * BLOCK_V, 128);

  __nv_bfloat16 *state = reinterpret_cast<__nv_bfloat16 *>(&shared);
  __nv_bfloat16 *query = reinterpret_cast<__nv_bfloat16 *>(shared + SMEM_HIDDEN_SIZE);

  __nv_bfloat16 *key = reinterpret_cast<__nv_bfloat16 *>(shared + SMEM_HIDDEN_SIZE + SMEM_Q_SIZE);
  __nv_bfloat16 *value = reinterpret_cast<__nv_bfloat16 *>(shared + SMEM_HIDDEN_SIZE + SMEM_Q_SIZE + SMEM_K_SIZE);
  __nv_bfloat16 *output =
      reinterpret_cast<__nv_bfloat16 *>(shared + SMEM_HIDDEN_SIZE + SMEM_Q_SIZE + SMEM_K_SIZE + SMEM_V_SIZE);
  // barriers
  using MathBarrier = cutlass::arch::ClusterBarrier;
  using TMABarrier = cutlass::arch::ClusterTransactionBarrier;
  TMABarrier *tma_barrier =
      reinterpret_cast<TMABarrier *>(shared + SMEM_HIDDEN_SIZE + SMEM_K_SIZE + SMEM_Q_SIZE + SMEM_V_SIZE + SMEM_O_SIZE);
  MathBarrier *math_barrier = reinterpret_cast<MathBarrier *>(shared + SMEM_HIDDEN_SIZE + SMEM_K_SIZE + SMEM_Q_SIZE +
                                                              SMEM_V_SIZE + SMEM_O_SIZE + sizeof(TMABarrier));
  // overlap tma loads with other calculations
  constexpr uint32_t kFirstIterTMABytes = kIsInitialState ? SMEM_HIDDEN_SIZE + SMEM_Q_SIZE + SMEM_K_SIZE + SMEM_V_SIZE
                                                          : SMEM_Q_SIZE + SMEM_K_SIZE + SMEM_V_SIZE;
  constexpr uint32_t kTMATransbytes = SMEM_Q_SIZE + SMEM_K_SIZE + SMEM_V_SIZE;
  constexpr uint32_t kNumTMARegisters = 40;
  constexpr uint32_t kNumMathRegisters = 200; // overallocate anyways

  auto tma_state = cutlass::PipelineState<1>();
  auto math_state = cutlass::PipelineState<1>();

  if (warpIdx == 0 && lane_predicate) {
    tma_barrier->init(1);
    math_barrier->init(kNumMathThreads / 32);
    cutlass::arch::fence_barrier_init();
  }

  __syncthreads();
  auto scheduler = RecurrentGDNScheduler<BLOCK_V, kNumVHeads, kNumKHeads, kNumBlocks>(shape_v, batch_size);
  int v_block_idx, v_head_idx, k_head_idx, batch_index;
  if (threadIdx.x >= kNumMathThreads) {
    cutlass::arch::warpgroup_reg_dealloc<kNumTMARegisters>();
    while (scheduler.get_next_block(v_block_idx, v_head_idx, k_head_idx, batch_index)) {
      int T;
      int bos, eos;
      if constexpr (kIsVarLen) {
        int2 bos_eos = __ldg(reinterpret_cast<int2 *>(cu_seqlens + batch_index));
        bos = bos_eos.x;
        eos = bos_eos.y;
        T = eos - bos;
      } else {
        T = kSeqLen;
        bos = batch_index * kSeqLen;
        eos = batch_index * kSeqLen;
      }
      // inner_idx should be the offset
      if (warpIdx == kNumMathThreads / 32 && lane_predicate) {
#pragma unroll
        for (int i = 0; i < T; i++) {
          math_barrier->wait(math_state.phase());
          // BLOCK_OUTER isn't used because of zero-swizzle
          tma_copy<SHAPE_K, 0, 0, __nv_bfloat16, 2>(&q_tensor_map, &tma_barrier[0], query, 0,
                                                    (bos + i) * kNumKHeads + k_head_idx, 1);
          tma_copy<SHAPE_K, 0, 0, __nv_bfloat16, 2>(&k_tensor_map, &tma_barrier[0], key, 0,
                                                    (bos + i) * kNumKHeads + k_head_idx, 1);
          tma_copy<BLOCK_V, 0, 0, __nv_bfloat16, 2>(&v_tensor_map, &tma_barrier[0], value, 0,
                                                    (bos + i) * kNumVHeads + v_head_idx, 1);

          if (i == 0) {
            if constexpr (kIsInitialState) {
              tma_copy<SHAPE_K, BLOCK_V, 0, __nv_bfloat16, 2>(
                  &state_tensor_map, &tma_barrier[0], state, 0,
                  batch_size * kNumVHeads + v_head_idx * SHAPE_V + v_block_idx * BLOCK_V, 1);
            }
            tma_barrier->arrive_and_expect_tx(kFirstIterTMABytes);
          } else {
            tma_barrier->arrive_and_expect_tx(kTMATransbytes);
          }
          ++math_state;
        }
      }
    }
  } else { // warpgroup units, so you should be using one warpgroup to store as well
    cutlass::arch::warpgroup_reg_alloc<kNumMathRegisters>();
    constexpr uint32_t numRowsPerWarp = BLOCK_V / kNumMathWarps;
    constexpr uint32_t numRowsPerThread = numRowsPerWarp / 32;
    using vec_load = VEC_LOAD<SHAPE_K * cutlass::sizeof_bits<__nv_bfloat16>::value>;
    using load_type = typename vec_load::ptr_type;
    constexpr int kNumVec = cute::min(SHAPE_K / 32, sizeof(load_type) / sizeof(__nv_bfloat16));
    // 1 Warp Per Row - SHAPE_K / (kNumVec * 32) equals the number of active threads, we want this to be >= 1
    // so kNumVec <= SHAPE_K / 32, and each thread will have SHAPE_K / 32 * numRowsPerThread registers allocated for
    // state. the max kNumVec is 8, so if SHAPE_K > 32 * 8, we just use it. SO this is a min operation.
    // if SHAPE_K = 128, then the kNumVec is always 4

    // rewrite the load_type pointer to match the kNumVec determined above
    using vec_load_ptr = typename VEC_LOAD_PTR<kNumVec, cutlass::sizeof_bits<__nv_bfloat16>::value>::ptr_type;
    __nv_bfloat16 state_regs[SHAPE_K / 32 * numRowsPerThread];
    __nv_bfloat16 key_regs[SHAPE_K / 32];

    constexpr uint32_t threadLoadSize = kNumVec * 32;

    // current stage is loaded into
    while (scheduler.get_next_block(v_block_idx, v_head_idx, k_head_idx, batch_index)) {

      int T;
      int bos, eos;
      if constexpr (kIsVarLen) {
        int2 bos_eos = __ldg(reinterpret_cast<int2 *>(cu_seqlens + batch_index));
        bos = bos_eos.x;
        eos = bos_eos.y;
        T = eos - bos;
      } else {
        T = kSeqLen;
        bos = batch_index * kSeqLen;
        eos = batch_index * kSeqLen;
      }
      cutlass::arch::NamedBarrier::sync(kNumMathThreads, 1);
      // wait for the previous tma store to finish before we can start writing into the new state shared memory

      for (int i = 0; i < T; i++) {

        __nv_bfloat16 beta = __ldg(beta_ptr + (bos + i) + kNumVHeads + v_head_idx);

        tma_barrier->wait(tma_state.phase());
        if (i == 0) {
          if constexpr (kIsInitialState) {
#pragma unroll
            for (int row = warpIdx; row < BLOCK_V; row += kNumMathWarps) {

              __nv_bfloat16 *shifted_state = state_regs + SHAPE_K / 32 * (row - warpIdx) / kNumMathWarps;

#pragma unroll
              for (int col = lane_idx * kNumVec; col < SHAPE_K; col += threadLoadSize) {
                // No swizzle - use simple linear indexing
                uint32_t offset = row * SHAPE_K + col;
                load_type state_load = ld_shared(reinterpret_cast<load_type>(state + offset));
                __nv_bfloat16 *state_bf16 = reinterpret_cast<__nv_bfloat16 *>(&state_load);
#pragma unroll
                for (int j = 0; j < kNumVec; j++) {
                  shifted_state[col + j] = state_bf16[j];
                }
              }
            }
          } else {
#pragma unroll
            for (int i = 0; i < SHAPE_K / 32 * numRowsPerThread; i++) {
              state_regs[i] = 0;
            }
          }
        }

        // row offset - we are going to guarantee in the heuristic that number of warps == BLOCK_V
#pragma unroll
        for (int row = warpIdx; row < BLOCK_V; row += kNumMathWarps) {
          __nv_bfloat16 *shifted_state = state_regs + SHAPE_K / 32 * (row - warpIdx) / kNumMathWarps;
          __nv_bfloat16 accum = 0;
          __nv_bfloat16 k2_sum = 0;
#pragma unroll
          for (int col = lane_idx * kNumVec; col < SHAPE_K; col += threadLoadSize) {
            load_type k_load = ld_shared(reinterpret_cast<load_type>(key + col));
            __nv_bfloat16 *k_bf16 = reinterpret_cast<__nv_bfloat16 *>(&k_load);
#pragma unroll
            for (int j = 0; j < kNumVec; j++) {
              key_regs[col + j] = k_bf16[j];
              accum += shifted_state[col + j] * key_regs[col + j];
              k2_sum += key_regs[col + j] * key_regs[col + j];
            }
          }
// warp reduction
#pragma unroll
          for (int offset = 1; offset < 32; offset <<= 1) {
            accum += __shfl_xor_sync(uint32_t(-1), accum, offset);
            k2_sum += __shfl_xor_sync(uint32_t(-1), k2_sum, offset);
          }
          __nv_bfloat16 inv_k2_norm =
              kIsQKNorm ? __float2bfloat16(rsqrt(__bfloat162float(k2_sum) + finfo_table[0].eps)) : __nv_bfloat16(1.0);
          __nv_bfloat16 v = value[row];
          __nv_bfloat16 row_val = accum * inv_k2_norm - v;
// now we have to access K through vectorized loads again - this time using to perform
// a fused outerproduct + state addition
#pragma unroll
          for (int col = lane_idx * kNumVec; col < SHAPE_K; col += threadLoadSize) {
#pragma unroll
            for (int j = 0; j < kNumVec; j++) {
              shifted_state[col + j] -= beta * row_val * key_regs[col + j] * inv_k2_norm;
            }
          }

          // make sure all state_regs are updated

          __nv_bfloat16 q2_sum = 0;
          __nv_bfloat16 Sq_accum = 0;
// once state_bf16 is finished, we need to perform the last S*q vector multiplication
#pragma unroll
          for (int col = lane_idx * kNumVec; col < SHAPE_K; col += threadLoadSize) {
            load_type q_load = ld_shared(reinterpret_cast<load_type>(query + col));
            __nv_bfloat16 *q_bf16 = reinterpret_cast<__nv_bfloat16 *>(&q_load);
#pragma unroll
            for (int j = 0; j < kNumVec; j++) {
              Sq_accum += shifted_state[col + j] * q_bf16[j];
              q2_sum += q_bf16[j] * q_bf16[j];
            }
          }

#pragma unroll
          for (int offset = 1; offset < 32; offset <<= 1) {
            Sq_accum += __shfl_xor_sync(uint32_t(-1), Sq_accum, offset);
            q2_sum += __shfl_xor_sync(uint32_t(-1), q2_sum, offset);
          }

          __nv_bfloat16 inv_q2_norm =
              kIsQKNorm ? __float2bfloat16(rsqrt(__bfloat162float(q2_sum) + finfo_table[0].eps)) : __nv_bfloat16(1.0);
          Sq_accum *= inv_q2_norm;

          if (lane_predicate) {
            __stcs(out + (bos + i) * kNumVHeads * SHAPE_V + v_head_idx * SHAPE_V + v_block_idx * BLOCK_V + row,
                   output[threadIdx.x]);
            math_barrier->arrive();
          }
          __syncwarp();
        }
        ++tma_state;
      }
    }
#pragma unroll
    for (int row = warpIdx; row < BLOCK_V; row += kNumMathWarps) {
      __nv_bfloat16 *shifted_state = state_regs + SHAPE_K / 32 * (row - warpIdx) / kNumMathWarps;
#pragma unroll
      for (int col = lane_idx * kNumVec; col < SHAPE_K; col += threadLoadSize) {
        uint32_t offset = row * SHAPE_K + col;
        st_shared(reinterpret_cast<vec_load_ptr *>(state + offset),
                  *reinterpret_cast<vec_load_ptr *>(&shifted_state[col]));
      }
    }
    cute::tma_store_fence();
    cutlass::arch::NamedBarrier::sync(kNumMathThreads, 1);
    if (warpIdx == 0 && lane_predicate) {
      cute::SM90_TMA_STORE_2D::copy(&state_tensor_map, state, 0,
                                    batch_index * kNumVHeads + v_head_idx * SHAPE_V + v_block_idx * BLOCK_V);
      cute::tma_store_arrive();
    }
  }
}
