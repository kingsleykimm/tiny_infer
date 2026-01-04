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
#include <type_traits>

// helper functions

template <uint32_t kSwizzleAMode>
__device__ __forceinline__ void forward_sub(__nv_bfloat16 *sA

) {}

/*
plan - we follow along the chunkwise algorithm from https://sustcsonglin.github.io/blog/2024/deltanet-2/


To leverage tensor cores, chunk wise should be a multiple of 16

Accordingly, each of QKV, O will be of size C x d, where d is the hidden size (128) for Qwen3 GDN. We should load
through TMA here

We use the WY representation of Householder matrics, which is used to decompose the more complex state recurrence
equation of GDN compared to GDA.

GDA has a straightforward chunked algorithm, GDN is slightly more complex since we need to use the UT transform to
calculate the U and W matrices used in the blocked matmuls.

in order to perform sequential chunk-level passing, we need to calculate W and U first

for the recurrent rule, define a 2D grid over the batch_size x number of heads - each SM will try to take one.
We can also use heuristics to determine appropriate load sizes, since storing a large hidden matrix will be harder when
the hidden dim is larger

input tensors are of shape (batch_size, num_heads, seq_len, hidden_dim) for prefill
(batch_size, num_heads, hidden_dim) for decoding. When the prefill size is less than 16, should still use recurrent

Query tensor has shape (B, NH, T, D) -> (B * NH, D), and we iterate over the D dimension
 */

// decoding phase
template <uint32_t SHAPE_K, uint32_t SHAPE_V, uint32_t kNumVHeads, uint32_t kNumKHeads, uint32_t BLOCK_V,
          uint32_t kNumBlocks, GDNType kGDNType, uint32_t kNumTMAThreads, uint32_t kNumMathThreads, uint32_t kSeqLen,
          bool kIsVarLen, bool kIsInitialState, bool kIsQKNorm, uint32_t kStateSwizzleMode>
__global__ void fused_recurrent_gated_delta_rule_bf16(CUTE_GRID_CONSTANT cute::TmaDescriptor q_tensor_map,
                                                      CUTE_GRID_CONSTANT cute::TmaDescriptor k_tensor_map,
                                                      CUTE_GRID_CONSTANT cute::TmaDescriptor v_tensor_map,
                                                      CUTE_GRID_CONSTANT cute::TmaDescriptor state_tensor_map,
                                                      __nv_bfloat16 *out, __nv_bfloat16 beta, int batch_size,
                                                      int shape_k, int shape_v, int *cu_seqlens) {

  CUTE_STATIC_ASSERT(BLOCK_V >= 16, "BLOCK_V >= 64 In order for TMA-aligned loads");

  // we want kIsVarLen is true or kSeqLen > 0, exclusive or
  CUTE_STATIC_ASSERT(kIsVarLen ^ (kSeqLen > 0), "Exactly one of kIsVarLen or fixed kSeqLen must be active");
  CUTE_STATIC_ASSERT(kIsVarLen && cu_seqlens != nullptr, "cu_seq lens cannot be null pointer if variable length");

  auto lane_predicate = cute::elect_one_sync();
  int warpIdx = threadIdx.x / 32;
  int numMathWarps = kNumMathThreads / 32;
  CUTE_STATIC_ASSERT(BLOCK_V % numMathWarps == 0, "Invalid number of math warps");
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
      reinterpret_cast<TMABarrier *>(shared + SMEM_HIDDEN_SIZE + SMEM_K_SIZE + SMEM_Q_SIZE + SMEM_V_SIZE);
  MathBarrier *math_barrier = reinterpret_cast<MathBarrier *>(shared + SMEM_HIDDEN_SIZE + SMEM_K_SIZE + SMEM_Q_SIZE +
                                                              SMEM_V_SIZE + sizeof(TMABarrier));
  // overlap tma loads with other calculations

  constexpr uint32_t kTMATransactionBytes = kIsInitialState ? SMEM_HIDDEN_SIZE + SMEM_Q_SIZE + SMEM_K_SIZE + SMEM_V_SIZE
                                                            : SMEM_Q_SIZE + SMEM_K_SIZE + SMEM_V_SIZE;
  constexpr uint32_t kNumTMARegisters = 40;
  constexpr uint32_t kNumMathRegisters = 200; // overallocate anyways

  if (warpIdx == 0 && lane_predicate) {
    tma_barrier->init(1);
    math_barrier->init(kNumMathThreads / 32);
    cutlass::arch::fence_barrier_init();
  }

  __syncthreads();
  int read_barrier_phase = 0;
  int write_barrier_phase = 0;
  auto scheduler = GDNScheduler<BLOCK_V, kNumVHeads, kNumBlocks, kGDNType>(shape_v, batch_size);
  int v_block_idx, head_idx, batch_index;
  if (threadIdx.x >= kNumTMAThreads) {
    cutlass::arch::warpgroup_reg_dealloc<kNumTMARegisters>();
    while (scheduler.get_next_block(v_block_idx, head_idx, batch_index)) {
      int T = kIsVarLen ? __ldg(cu_seqlens + batch_index) : kSeqLen;
      // inner_idx should be the offset
      if (warpIdx == 0 && lane_predicate) {
#pragma unroll
        for (int i = 0; i < T; i++) {
          math_barrier->wait(read_barrier_phase ^= 1);
          // BLOCK_OUTER isn't used because of zero-swizzle
          tma_copy<SHAPE_K, 0, 0, __nv_bfloat16, 2>(&q_tensor_map, &tma_barrier[0], query, 0,
                                                    batch_index * kNumKHeads + head_idx, 1);
          tma_copy<SHAPE_K, 0, 0, __nv_bfloat16, 2>(&k_tensor_map, &tma_barrier[0], key, 0,
                                                    batch_index * kNumKHeads + head_idx, 1);
          tma_copy<BLOCK_V, 0, 0, __nv_bfloat16, 2>(&v_tensor_map, &tma_barrier[0], value, 0,
                                                    batch_index * kNumVHeads + head_idx, 1);

          if constexpr (kIsInitialState) {
            tma_copy<SHAPE_K, BLOCK_V, kStateSwizzleMode, __nv_bfloat16, 2>(
                &state_tensor_map, &tma_barrier[0], state, 0,
                batch_size * kNumVHeads + head_idx * SHAPE_V + v_block_idx * BLOCK_V, 1);
          }
          tma_barrier[0].arrive_and_expect_tx(kTMATransactionBytes);
        }
      }
    }
  } else { // warpgroup units, so you should be using one warpgroup to store as well
    cutlass::arch::warpgroup_reg_alloc<kNumMathRegisters>();
    constexpr uint32_t kNumValues = BLOCK_V * SHAPE_K / kNumMathThreads;
    // current stage is loaded into
    while (scheduler.get_next_block(v_block_idx, head_idx, batch_index)) {
      int T = kIsVarLen ? __ldg(cu_seqlens + batch_index) : kSeqLen;
      for (int i = 0; i < T; i++) {
        tma_barrier->wait(write_barrier_phase ^= 1);

        using vec_load = VEC_LOAD<SHAPE_K * sizeof(__nv_bfloat16) * 8>;
        using load_type = typename vec_load::ptr_type;
        constexpr int kNumVec = sizeof(load_type) / sizeof(__nv_bfloat16);
        // 1 Warp Per Row
        constexpr uint32_t threadLoadSize = kNumVec * 32;
        using SwizzleOp = typename CUTE_SWIZZLE<kStateSwizzleMode>::type;
        SwizzleOp swizzle;

        // row offset - we are going to guarantee in the heuristic that number of warps == BLOCK_V
        __nv_bfloat16 *sState = state;
#pragma unroll
        for (int row = warpIdx; row < BLOCK_V; row += numMathWarps) {

          __nv_bfloat16 accum = 0;
          __nv_bfloat16 k2_sum = 0;
#pragma unroll
          for (int i = threadIdx.x * kNumVec; i < SHAPE_K; i += threadLoadSize) {
            uint32_t physical_offset = swizzle(row * SHAPE_K + i);
            load_type state_load = ld_shared(reinterpret_cast<load_type>(state + physical_offset));
            load_type k_load = ld_shared(reinterpret_cast<load_type>(key + i * kNumVec));
            __nv_bfloat16 *state_bf16 = reinterpret_cast<__nv_bfloat16 *>(state_load);
            __nv_bfloat16 *k_bf16 = reinterpret_cast<__nv_bfloat16 *>(k_load);
#pragma unroll
            for (int j = 0; j < kNumVec; j++) {
              accum += state_bf16[j] * k_bf16[j];
              k2_sum += k_bf16[j] * k_bf16[j];
            }
          }
// warp reduction
#pragma unroll
          for (int offset = 1; offset < 32; offset >>= 1) {
            accum += __shfl_xor_sync(uint32_t(-1), accum, offset);
            k2_sum += __shfl_xor_sync(uint32_t(-1), k2_sum, offset);
          }
          __nv_bfloat16 inv_k2_norm =
              kIsQKNorm ? __float2bfloat16(rsqrt(__bfloat162float(k2_sum) + finfo_table[0].eps)) : __nv_bfloat16(1.0);
          __nv_bfloat16 v = value[warpIdx];
          __nv_bfloat16 row_val = accum * inv_k2_norm - v;
// now we have to access K through vectorized loads again - this time using to perform
// a fused outerproduct + state addition
#pragma unroll
          for (int i = threadIdx.x * kNumVec; i < SHAPE_K; i += threadLoadSize) {
            int physical_offset = swizzle(row * SHAPE_K + i);
            load_type state_load = ld_shared(reinterpret_cast<load_type>(state + physical_offset));
            load_type k_load = ld_shared(reinterpret_cast<load_type>(key + i * kNumVec));
            __nv_bfloat16 *state_bf16 = reinterpret_cast<__nv_bfloat16 *>(state_load);
            __nv_bfloat16 *k_bf16 = reinterpret_cast<__nv_bfloat16 *>(k_load);
#pragma unroll
            for (int j = 0; j < kNumVec; j++) {
              state_bf16[j] -= beta * row_val * k_bf16[j] * inv_k2_norm;
            }
            __nv_bfloat16 q2_sum = 0;
            __nv_bfloat16 Sq_accum = 0;
// once state_bf16 is finished, we need to perform the last S*q vector multiplication
#pragma unroll
            for (int i = threadIdx.x * kNumVec; i < SHAPE_K; i += threadLoadSize) {
              int physical_offset = swizzle(row * SHAPE_K + i);
              load_type state_load = ld_shared(reinterpret_cast<load_type>(state + physical_offset));
              load_type q_load = ld_shared(reinterpret_cast<load_type>(query + i * kNumVec));
              __nv_bfloat16 *state_bf16 = reinterpret_cast<__nv_bfloat16 *>(state_load);
              __nv_bfloat16 *q_bf16 = reinterpret_cast<__nv_bfloat16 *>(q_load);
#pragma unroll
              for (int j = 0; j < kNumVec; j++) {
                Sq_accum += state_bf16[j] * q_bf16[j];
                q2_sum += q_bf16[j] * q_bf16[j];
              }
            }

#pragma unroll
            for (int offset = 1; offset < 32; offset >>= 1) {
              Sq_accum += __shfl_xor_sync(uint32_t(-1), Sq_accum, offset);
              q2_sum += __shfl_xor_sync(uint32_t(-1), q2_sum, offset);
            }

            __nv_bfloat16 inv_q2_norm =
                kIsQKNorm ? __float2bfloat16(rsqrt(__bfloat162float(q2_sum) + finfo_table[0].eps)) : __nv_bfloat16(1.0);
            Sq_accum *= inv_q2_norm;

            if (i == T - 1 && lane_predicate) {
              output[row] = Sq_accum;
            }
            __syncwarp();
          }
        }
        cutlass::arch::NamedBarrier::sync(kNumMathThreads, 1);
      }

      // begin tma store
      constexpr uint32_t TMA_STATE_BLOCK_K = kStateSwizzleMode / sizeof(__nv_bfloat16);
      if (threadIdx.x < SHAPE_K / TMA_STATE_BLOCK_K) {
        cute::tma_store_wait<0>(); // wait for previous iteration's
      }
      cutlass::arch::NamedBarrier::sync(kNumMathThreads, 1);

      CUTE_STATIC_ASSERT(SHAPE_K / TMA_STATE_BLOCK_K <= 32, "Too many TMA stores");
      // only first warp issues tma store
      if (threadIdx.x < SHAPE_K / TMA_STATE_BLOCK_K) {
        uint32_t offset = threadIdx.x * TMA_STATE_BLOCK_K;
        cute::SM90_TMA_STORE_2D::copy(&state_tensor_map, state + offset * TMA_STATE_BLOCK_K, offset * TMA_STATE_BLOCK_K,
                                      batch_index * kNumVHeads + head_idx * SHAPE_V + v_block_idx * BLOCK_V);
        cute::tma_store_fence();
      }

      if (threadIdx.x < BLOCK_V) {
        __stcs(out + threadIdx.x, output[threadIdx.x]);
      }
      __syncwarp();
    }
  }
}

/*
prefill phase - to make this kernel jit compatible, we should try to always pad or use varlen
varlen is probably the best performance option

the chunk size C is important here - that is the number of rows we calculate per iteration
unfortunately we probably have to store the S in shared memory, of size d^2

beta is now of shape (chunk_size)

order of operands / dependence, look for possible overlaps here

load in K matrices to compute A = tril(diag(beta) * K * K^T) - staged GEMM

Compute T_t = (I-A_t)^{-1} using forward substitution

WGMMA on W_t = T_tK_t, U_t = T_tV_t -> diag(beta_t)


split here
  - why? everything above this line is independent of sequence causality - this is where we can compute each of the
  UW representation matrices chunkwise parallel
  - after that, we are dependent on states

WGMMA (parallel)
  - QK^T
  - WS^T

Then run these two WGMMAs in parallel:
- QS^T
- second one

And then finally add

The nice thing is that all of these have the same swizzle mode
we only need the V matrix after forward substition, so we can set up double barriers for that

for large key_value head dims, exploring splitting the head dimension is worthwhile
*/

// gridDims (num_seq_chunks, batch_size * num_heads)

template <uint32_t SHAPE_K, uint32_t SHAPE_V, uint32_t kBatchSize, uint32_t kChunkSize, uint32_t kNumVHeads,
          uint32_t kNumKHeads, uint32_t BLOCK_K, uint32_t BLOCK_V, uint32_t kNumStages, uint32_t kNumSMs,
          GDNType kGDNType, uint32_t kNumTMAThreads, uint32_t kNumMathThreads, uint32_t kSwizzleKMode,
          uint32_t kSwizzleVMode, uint32_t kSwizzleAMode, uint32_t kNumTMAMulticast, uint32_t kSeqLen, bool kIsVarLen>
__global__ void sm90_bf16_compute_u_w(CUTE_GRID_CONSTANT cute::TmaDescriptor k_tensor_map,
                                      CUTE_GRID_CONSTANT cute::TmaDescriptor kt_tensor_map,
                                      CUTE_GRID_CONSTANT cute::TmaDescriptor v_tensor_map,
                                      CUTE_GRID_CONSTANT cute::TmaDescriptor u_tensor_map,
                                      CUTE_GRID_CONSTANT cute::TmaDescriptor w_tensor_map, int batch_size,
                                      int shape_T, // number of tokens per batch
                                      int shape_k, int shape_v, int chunk_indices_length, int *chunk_indices,
                                      int *cu_seqlens, __nv_bfloat16 *beta) {

  CUTE_STATIC_ASSERT(BLOCK_V >= 16, "BLOCK_V >= 64 In order for TMA-aligned loads");
  CUTE_STATIC_ASSERT(BLOCK_K % 32 == 0, "Needs to be divisible by WGMMA::K atom size");
  // we want kIsVarLen is true or kSeqLen > 0, exclusive or
  // CUTE_STATIC_ASSERT(kIsVarLen ^ (kSeqLen > 0), "Exactly one of kIsVarLen or fixed kSeqLen must be active");
  CUTE_STATIC_ASSERT(kIsVarLen && cu_seqlens != nullptr, "cu_seq lens cannot be null pointer if variable length");
  CUTE_STATIC_ASSERT(kChunkSize == 64, "Invalid chunk size");
  CUTE_STATIC_ASSERT(kNumMathThreads >= 256, "We need at least two WGMMA warpgroups to run stuff in parallel");
  CUTE_STATIC_ASSERT(SHAPE_K <= 256 && SHAPE_V <= 256,
                     "N dimension of W and U is too large for WGMMA atom, use Split-N atom instead");

  // set up compiled dims if needed
  shape_k = SHAPE_K != 0 ? SHAPE_K : shape_k;
  shape_v = SHAPE_V != 0 ? SHAPE_V : shape_v;
  batch_size = kBatchSize != 0 ? kBatchSize : batch_size;
  shape_T = kSeqLen != 0 ? kSeqLen : shape_T;

  DEVICE_ASSERT(shape_T % kChunkSize == 0); // we need this to ensure no sequence mixing

  using KKTMMA = typename BF16MMASelector<kChunkSize, Major::K, Major::MN>::type;

  auto lane_predicate = cute::elect_one_sync();
  int warpIdx = threadIdx.x / 32;
  int numMathWarps = kNumMathThreads / 32;
  if (lane_predicate) {
    cute::prefetch_tma_descriptor(&k_tensor_map);
    cute::prefetch_tma_descriptor(&v_tensor_map);
    cute::prefetch_tma_descriptor(&u_tensor_map);
    cute::prefetch_tma_descriptor(&w_tensor_map);
  }
  __syncwarp();

  using MathBarrier = cutlass::arch::ClusterBarrier;
  using TMABarrier = cutlass::arch::ClusterTransactionBarrier;
  // shared memory setup
  // we don't do stages here - the head dim is small enough < 128 that it doesn't justify staging with BLOCK_K
  extern __shared__ __align__(1024) char shared[];
  constexpr uint32_t SMEM_K_SIZE_PER_STAGE = ti_align(sizeof(__nv_bfloat16) * kChunkSize * BLOCK_K, 1024);
  constexpr uint32_t SMEM_V_SIZE_PER_STAGE = ti_align(sizeof(__nv_bfloat16) * kChunkSize * BLOCK_V, 1024);
  constexpr uint32_t SMEM_A_SIZE = ti_align(sizeof(__nv_bfloat16) * kChunkSize * kChunkSize, 128);
  constexpr uint32_t SMEM_BETA_SIZE = ti_align(sizeof(__nv_bfloat16) * kChunkSize, 128);
  // number of barriers - 1 for post forward substitution, 1 for post TMA operations
  __nv_bfloat16 *sK = reinterpret_cast<__nv_bfloat16 *>(&shared);
  __nv_bfloat16 *sV = reinterpret_cast<__nv_bfloat16 *>(shared + SMEM_K_SIZE_PER_STAGE * kNumStages);

  TMABarrier *tma_barriers =
      reinterpret_cast<TMABarrier *>(shared + (SMEM_K_SIZE_PER_STAGE + SMEM_V_SIZE_PER_STAGE) * kNumStages);
  MathBarrier *mma_barriers = reinterpret_cast<MathBarrier *>(
      shared + (SMEM_K_SIZE_PER_STAGE + SMEM_V_SIZE_PER_STAGE + sizeof(TMABarrier)) * kNumStages);

  auto read_state = cutlass::PipelineState<kNumStages>();
  auto write_state = cutlass::PipelineState<kNumStages>();

#pragma unroll
  for (int stage = 0; stage < kNumStages; stage++) {
    tma_barriers[stage].init(1);
    mma_barriers[stage].init(kNumTMAMulticast * kNumMathThreads / 32);
  }
  cutlass::arch::fence_barrier_init();
  kNumTMAMulticast > 1 ? cute::cluster_sync() : __syncthreads();

  int global_m = batch_size * shape_T * kNumKHeads;
  int global_n = kChunkSize;
  auto scheduler =
      Scheduler<GemmType::Normal, kChunkSize, BLOCK_K, 1, kNumTMAMulticast, true, kNumSMs>(global_m, global_n, SHAPE_K);

  constexpr uint32_t kNumMathRegisters = 232;
  constexpr uint32_t kNumTMARegisters = 40;

  constexpr uint32_t kTMATransactionBytes = SMEM_K_SIZE_PER_STAGE + SMEM_V_SIZE_PER_STAGE;
  constexpr uint32_t num_k_blocks = cute::ceil_div(SHAPE_K, BLOCK_K);

  int chunk_idx, n_block_idx;

  if (threadIdx.x >= kNumMathThreads) {
    while (scheduler.get_next_block(chunk_idx, n_block_idx)) {
      cutlass::arch::warpgroup_reg_dealloc<kNumTMARegisters>();
      if (warpIdx == 0 && lane_predicate) {
        // multiple stages - we need the fully staged A matrix

        for (int k_block_idx = 0; k_block_idx < num_k_blocks; k_block_idx++) {
          int write_index = write_state.index();
          mma_barriers[write_index].wait(write_state.phase());

          tma_copy<BLOCK_K, kChunkSize, kSwizzleKMode, __nv_bfloat16, 2>(
              &k_tensor_map, tma_barriers + write_index, sK + write_index * SMEM_K_SIZE_PER_STAGE,
              k_block_idx * BLOCK_K, chunk_idx * kChunkSize, num_multicast);

          tma_copy<BLOCK_V, kChunkSize, kSwizzleVMode, __nv_bfloat16, 2>(
              &v_tensor_map, tma_barriers + write_index, sV + write_index * SMEM_V_SIZE_PER_STAGE,
              k_block_idx * BLOCK_K, chunk_idx * kChunkSize, num_multicast);

          tma_barriers[write_index].arrive_and_expect_tx(kTMATransactionBytes);
          write_state++;
        }

// once A is calculated, drain the pipeline and claculate the forward substitution
#pragma unroll
        for (int i = 0; i < kNumStages; i++) {
          mma_barriers[write_state.index()].wait(write_state.phase());
          write_state++;
        }
        cutlass::arch::warpgroup_reg_alloc<kNumMathRegisters>();

        // after these are drained, we will perform one of the multiplications here
      }
    }
  } else {
    // kChunkSize is always set to 64 == WGMMA::M, so we don't use WAVE_BLOCK_M - instead we just iterate into the accum
    auto smem_k_desc = make_smem_desc(sK);
    cutlass::arch::warpgroup_reg_alloc<kNumMathRegisters>();
    const uint32_t smem_k_desc_lo = __shfl_sync(uint32_t(-1), smem_k_desc.reg32_[0], 0);
    float accum[KKTMMA::kNumAccum] = {0};
    while (scheduler.get_next_block(chunk_idx, n_block_idx)) {
      // KKT multiplication - we make it so that N = kChunkSize so it completes in one go
      for (int k_block_idx = 0; k_block_idx < num_k_blocks; k_block_idx++) {
        int read_index = read_state.index();
        const auto &k_desc_lo = smem_k_desc_lo + (SMEM_K_SIZE_PER_STAGE * read_index >> 4);
        tma_barriers[read_index].wait(read_state.phase());
#pragma unroll
        for (int i = 0; i < KKTMMA::kNumAccum; i++) {
          cute::warpgroup_fence_operand(accum[i]);
        }
        cute::warpgroup_arrive();
#pragma unroll
        for (int k = 0; k < BLOCK_K / KKTMMA::K; k++) {
          smem_k_desc.reg32_[0] = k_desc_lo + (k * KKTMMA::K) >> 4;
          KKTMMA::wgmma(smem_k_desc, smem_k_desc, accum, 1);
        }
        cute::warpgroup_commit_batch();
#pragma unroll
        for (int i = 0; i < KKTMMA::kNumAccum; i++) {
          cute::warpgroup_fence_operand(accum[i]);
        }
        cute::warpgroup_wait<0>();
        mma_barriers[read_index].arrive();
        read_state++;
      }

      // registers are all in fp32 here - we need to convert to bf16 and STSM in order to carry out forward subs

      constexpr uint32_t A_SWIZZLE_N = kSwizzleAMode == 0 ? kSwizzleAMode / sizeof(__nv_bfloat16) : kChunkSize;
      constexpr uint32_t kNumBankGroupBytes = 16;
      CUTE_STATIC_ASSERT(A_SWIZZLE_N % 8 == 0, "Invalid swizzle mode");

      if constexpr (kSwizzleAMode > 0) {
#pragma unroll
        for (int i = 0; i < KKTMMA::kNumAccum / 4; i++) {

          int atom_offset = i / (A_SWIZZLE_N / 8);
          int in_atom_offset = i % (A_SWIZZLE_N / 8);
        }
      } else {
      }
      // by this time, we don't need to do any more TMA load instructions. So ideally both warpgroups can carry out the
      // WGMMA in parallel

      // forward subsitution first
    }
  }
}