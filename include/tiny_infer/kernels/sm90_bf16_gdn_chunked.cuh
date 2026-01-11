#include "cute/atom/copy_traits_sm90_tma.hpp"
#include "cute/tensor_impl.hpp"
#include <cute/arch/copy_sm90_desc.hpp>
#include <cute/arch/copy_sm90_tma.hpp>
#include <cute/arch/mma_sm90_gmma.hpp>
#include <cute/config.hpp>
#include <cute/swizzle.hpp>
#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>
#include <tiny_infer/kernels/common/common.hpp>
#include <tiny_infer/kernels/common/scheduler.cuh>
#include <tiny_infer/kernels/common/sm90_utils.cuh>

// helper functions

template <uint32_t kSwizzleAMode, int kChunkSize = 64>
__device__ __forceinline__ void forward_sub_warp(__nv_bfloat16 *sL, __nv_bfloat16 *beta, const int &seq_end_in_chunk) {
  using SwizzleOp = typename CUTE_SWIZZLE<kSwizzleAMode>::type;

  // Only first warp participates
  if (threadIdx.x >= 32)
    return;

  const int lane = threadIdx.x;
  const int col0 = lane * 2;
  const int col1 = lane * 2 + 1;

  // 128 registers per thread for X
  float X0[kChunkSize]; // Column col0
  float X1[kChunkSize]; // Column col1

  // Initialize identity
  X0[col0] = 1.0f;
  X1[col1] = 1.0f;

  // Forward substitution - all threads read same L values
  // Swizzle pattern: if all threads read same logical address,
  // they read same physical address = broadcast (no bank conflict)
  SwizzleOp swizzle;
#pragma unroll
  for (int row = 1; row < kChunkSize; row++) {
    float row_beta = __bfloat162float(beta[row]);
    float sum0 = 0.0f;
    float sum1 = 0.0f;

#pragma unroll
    for (int k = 0; k < row; k++) {
      uint32_t physical_idx = swizzle_offset<SwizzleOp, __nv_bfloat16>(swizzle, row, k, kChunkSize);
      float L_row_k = __bfloat162float(sL[physical_idx]);
      sum0 += L_row_k * X0[k];
      sum1 += L_row_k * X1[k];
    }

    X0[row] -= row_beta * sum0;
    X1[row] -= row_beta * sum1;
  }

// Write back swizzled - now threads write different addresses
#pragma unroll
  for (int row = 0; row < kChunkSize; row++) {
    const bool row_valid = (seq_end_in_chunk < 0) || (row <= seq_end_in_chunk);
    float row_beta = row_valid ? __bfloat162float(beta[row]) : 0.0f;
    float val0 = (row_valid && row > col0) ? (__float2bfloat16(X0[row] * row_beta)) : __float2bfloat16(0.0f);
    float val1 = (row_valid && row > col1) ? (__float2bfloat16(X1[row] * row_beta)) : __float2bfloat16(0.0f);
    uint32_t physical_idx0 = swizzle_offset<SwizzleOp, __nv_bfloat16>(swizzle, row, col0, kChunkSize);
    uint32_t physical_idx1 = swizzle_offset<SwizzleOp, __nv_bfloat16>(swizzle, row, col1, kChunkSize);
    sL[physical_idx0] = val0;
    sL[physical_idx1] = val1;
  }
}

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
          uint32_t kNumKHeads, uint32_t BLOCK_K, uint32_t kNumBlocks, uint32_t kNumTMAMulticast,
          uint32_t kNumTMAThreads, uint32_t kNumMathThreads, uint32_t kSwizzleKMode, uint32_t kSwizzleVMode,
          uint32_t kSwizzleAMode, uint32_t kSeqLen, bool kIsVarLen>
__global__ void __launch_bounds__(kNumMathThreads + kNumTMAThreads, 1)
    sm90_bf16_compute_u_w(CUTE_GRID_CONSTANT cute::TmaDescriptor k_tensor_map,
                          CUTE_GRID_CONSTANT cute::TmaDescriptor v_tensor_map,
                          CUTE_GRID_CONSTANT cute::TmaDescriptor u_tensor_map,
                          CUTE_GRID_CONSTANT cute::TmaDescriptor w_tensor_map, int batch_size, int shape_T,
                          int chunk_indices_length, int *chunk_indices, int *cu_seqlens, __nv_bfloat16 *beta) {
  CUTE_STATIC_ASSERT(SHAPE_K == SHAPE_V, "Different K dim and V dim not supported yet");
  CUTE_STATIC_ASSERT(BLOCK_K % 16 == 0, "Needs to be divisible by WGMMA::K atom size");
  // we want kIsVarLen is true or kSeqLen > 0, exclusive or
  // CUTE_STATIC_ASSERT(kIsVarLen ^ (kSeqLen > 0), "Exactly one of kIsVarLen or fixed kSeqLen must be active");
  CUTE_STATIC_ASSERT(!kIsVarLen || cu_seqlens != nullptr, "cu_seqlens cannot be null pointer if variable length");
  CUTE_STATIC_ASSERT(kChunkSize == 64, "Invalid chunk size");
  CUTE_STATIC_ASSERT(kNumMathThreads >= 128, "We need at least one WGMMA warpgroup");
  CUTE_STATIC_ASSERT(kNumTMAThreads >= 32, "We need at least one warp for TMA");
  CUTE_STATIC_ASSERT(SHAPE_K <= 256 && SHAPE_V <= 256,
                     "N dimension of W and U is too large for WGMMA atom, use Split-N atom instead");
  CUTE_STATIC_ASSERT(kNumKHeads <= kNumVHeads, "kNumKHeads must be less than or equal to kNumVHeads");

  // set up compiled dims if needed
  batch_size = kBatchSize != 0 ? kBatchSize : batch_size;
  shape_T = kSeqLen != 0 ? kSeqLen : shape_T;

  // DEVICE_ASSERT(shape_T % kChunkSize == 0); // we need this to ensure no sequence mixing

  using KKTMMA = typename BF16MMASelector<kChunkSize, Major::K, Major::MN>::type;
  using UMMA = typename BF16MMASelector<SHAPE_V, Major::K>::type; // U = sA * sV, N = SHAPE_V
  using WMMA = typename BF16MMASelector<SHAPE_K, Major::K>::type; // W = sA * sK, N = SHAPE_K

  auto lane_predicate = cute::elect_one_sync();
  int lane_idx = threadIdx.x & 0x1f;
  int warpIdx = threadIdx.x / 32;
  if (lane_predicate) {
    cute::prefetch_tma_descriptor(&k_tensor_map);
    cute::prefetch_tma_descriptor(&v_tensor_map);
    cute::prefetch_tma_descriptor(&u_tensor_map);
    cute::prefetch_tma_descriptor(&w_tensor_map);
  }
  __syncwarp();

  using TMABarrier = cutlass::arch::ClusterTransactionBarrier;
  using MathBarrier = cutlass::arch::ClusterBarrier;
  // shared memory setup - separate buffers for K/V (input) and U/W (output)
  // This allows overlapping TMA stores of U/W with loading next iteration's K/V
  extern __shared__ __align__(1024) char shared[];
  constexpr uint32_t SMEM_K_SIZE = ti_align(sizeof(__nv_bfloat16) * kChunkSize * SHAPE_K, 1024);
  constexpr uint32_t SMEM_V_SIZE = ti_align(sizeof(__nv_bfloat16) * kChunkSize * SHAPE_V, 1024);
  constexpr uint32_t SMEM_U_SIZE = ti_align(sizeof(__nv_bfloat16) * kChunkSize * SHAPE_V, 1024); // U output buffer
  constexpr uint32_t SMEM_W_SIZE = ti_align(sizeof(__nv_bfloat16) * kChunkSize * SHAPE_K, 1024); // W output buffer
  constexpr uint32_t SMEM_A_SIZE = ti_align(sizeof(__nv_bfloat16) * kChunkSize * kChunkSize, 128);
  constexpr uint32_t SMEM_BETA_SIZE = ti_align(sizeof(__nv_bfloat16) * kChunkSize, 128);
  constexpr uint32_t SMEM_BARRIER_OFFSET =
      SMEM_K_SIZE + SMEM_V_SIZE + SMEM_U_SIZE + SMEM_W_SIZE + SMEM_A_SIZE + SMEM_BETA_SIZE;

  __nv_bfloat16 *sK = reinterpret_cast<__nv_bfloat16 *>(&shared);
  __nv_bfloat16 *sV = reinterpret_cast<__nv_bfloat16 *>(shared + SMEM_K_SIZE);
  __nv_bfloat16 *sU = reinterpret_cast<__nv_bfloat16 *>(shared + SMEM_K_SIZE + SMEM_V_SIZE);
  __nv_bfloat16 *sW = reinterpret_cast<__nv_bfloat16 *>(shared + SMEM_K_SIZE + SMEM_V_SIZE + SMEM_U_SIZE);
  __nv_bfloat16 *sA = reinterpret_cast<__nv_bfloat16 *>(shared + SMEM_K_SIZE + SMEM_V_SIZE + SMEM_U_SIZE + SMEM_W_SIZE);
  __nv_bfloat16 *sBeta =
      reinterpret_cast<__nv_bfloat16 *>(shared + SMEM_K_SIZE + SMEM_V_SIZE + SMEM_U_SIZE + SMEM_W_SIZE + SMEM_A_SIZE);
  TMABarrier *tma_barrier = reinterpret_cast<TMABarrier *>(shared + SMEM_BARRIER_OFFSET);
  MathBarrier *math_barrier = reinterpret_cast<MathBarrier *>(shared + SMEM_BARRIER_OFFSET + sizeof(TMABarrier));

  if (threadIdx.x == 0) {
    tma_barrier->init(1);
    math_barrier->init(kNumMathThreads / 32); // TMA warp signals math threads when loads complete
  }
  cutlass::arch::fence_barrier_init();
  (kNumTMAMulticast > 1) ? cute::cluster_sync() : __syncthreads();

  // Create chunk scheduler - handles both varlen and fixed padded modes
  // For varlen: uses chunk_indices to map global chunk index -> (batch_idx, chunk_idx)
  // For fixed: derives batch_idx and chunk_idx from linear index
  auto scheduler = [&]() {
    if constexpr (kIsVarLen) {
      return ChunkGDNScheduler<kChunkSize, kNumKHeads, kNumBlocks, true>(batch_size, chunk_indices_length, cu_seqlens,
                                                                         chunk_indices);
    } else {
      return ChunkGDNScheduler<kChunkSize, kNumKHeads, kNumBlocks, false>(batch_size, shape_T);
    }
  }();

  constexpr uint32_t kNumMathRegisters = 232;
  constexpr uint32_t kNumTMARegisters = 40;

  // Total bytes for all K and V tiles (no staging)
  constexpr uint32_t kTMATransactionBytes = SMEM_K_SIZE + SMEM_V_SIZE;
  constexpr uint32_t num_k_blocks = cute::ceil_div(SHAPE_K, BLOCK_K);

  int phase = 0;
  auto advance_pipeline = [&]() { phase ^= 1; };
  // Scheduler outputs
  int chunk_idx, batch_idx, head_idx, seq_end_in_chunk;

  constexpr uint32_t TMA_U_BLOCK_N = kSwizzleVMode / sizeof(__nv_bfloat16);
  constexpr uint32_t TMA_W_BLOCK_N = kSwizzleKMode / sizeof(__nv_bfloat16);
  constexpr uint32_t num_u_tma_blocks = SHAPE_V / TMA_U_BLOCK_N;
  constexpr uint32_t num_w_tma_blocks = SHAPE_K / TMA_W_BLOCK_N;
  if (threadIdx.x >= kNumMathThreads) {
    // TMA warp - issues loads and stores with pipelining to overlap stores with next iteration's loads
    cutlass::arch::warpgroup_reg_dealloc<kNumTMARegisters>();

    int tma_lane = lane_idx;

    // Track previous iteration's offset for stores (stores happen after we start next load)

    while (scheduler.get_next_block(chunk_idx, batch_idx, head_idx, seq_end_in_chunk)) {
      // Calculate global row offset for TMA loads
      advance_pipeline();
      int global_row_offset;
      if constexpr (kIsVarLen) {
        int seq_start = __ldg(cu_seqlens + batch_idx);
        global_row_offset = seq_start + chunk_idx * kChunkSize;
      } else {
        global_row_offset = batch_idx * kSeqLen + chunk_idx * kChunkSize;
      }
      int k_head_idx = head_idx / (kNumVHeads / kNumKHeads);

      // Issue TMA loads for current iteration into sK/sV
      math_barrier->wait(phase ^ 1);
      if (warpIdx == kNumMathThreads / 32 && lane_predicate) {
        // Load all K blocks

        for (int k_block_idx = 0; k_block_idx < num_k_blocks; k_block_idx++) {
          tma_copy<BLOCK_K, kChunkSize, kSwizzleKMode, __nv_bfloat16, 3>(
              &k_tensor_map, tma_barrier, sK + k_block_idx * BLOCK_K * kChunkSize, k_block_idx * BLOCK_K, k_head_idx, 1,
              global_row_offset);
        }
        // Load all V blocks
        tma_copy<SHAPE_V, kChunkSize, kSwizzleVMode, __nv_bfloat16, 2>(&v_tensor_map, tma_barrier, sV, 0, head_idx, 1,
                                                                       global_row_offset);
        tma_barrier->arrive_and_expect_tx(kTMATransactionBytes);
      }

      // ensures tma stores are ordered with a memory fence
      cutlass::arch::NamedBarrier::arrive_and_wait(kNumMathThreads + kNumTMAThreads, 3);

      if (warpIdx == kNumMathThreads / 32 && tma_lane < num_u_tma_blocks) {
        int n_block_offset = tma_lane * TMA_U_BLOCK_N;
        cute::SM90_TMA_STORE_3D::copy(&u_tensor_map, sU + TMA_U_BLOCK_N * kChunkSize * tma_lane, n_block_offset,
                                      head_idx, global_row_offset);
        cute::tma_store_arrive();
      }
      cutlass::arch::NamedBarrier::arrive_and_wait(kNumMathThreads + kNumTMAThreads, 4);
      if (warpIdx == kNumMathThreads / 32 && tma_lane < num_w_tma_blocks) {
        int n_block_offset = tma_lane * TMA_W_BLOCK_N;
        cute::SM90_TMA_STORE_3D::copy(&w_tensor_map, sW + TMA_W_BLOCK_N * kChunkSize * tma_lane, n_block_offset,
                                      k_head_idx, global_row_offset);
        cute::tma_store_arrive();
      }
    }

  } else {

    auto math_barrier_arrive = [&]() {
      if constexpr (kNumTMAMulticast == 1) {
        lane_predicate ? math_barrier->arrive() : void();
      } else {
        (lane_idx < kNumTMAMulticast) ? math_barrier->arrive() : void();
      }
    };

    // Math threads - wait for TMA then do WGMMA
    auto smem_k_desc = make_smem_desc(sK);
    cutlass::arch::warpgroup_reg_alloc<kNumMathRegisters>();
    const uint32_t smem_k_desc_base = __shfl_sync(uint32_t(-1), smem_k_desc.reg32_[0], 0);
    int math_barrier_phase = 0;

    while (scheduler.get_next_block(chunk_idx, batch_idx, head_idx, seq_end_in_chunk)) {
      advance_pipeline();
      // seq_end_in_chunk indicates where sequence boundary is within chunk (-1 if none)
      // This can be used for masking in the math operations if needed

      // Wait for TMA loads to complete (both tma_barrier for data and math_barrier for TMA thread signal)
      tma_barrier->wait(phase);

      // KKT multiplication - iterate over all K blocks
      float accum[KKTMMA::kNumAccum] = {0};

#pragma unroll
      for (int i = 0; i < KKTMMA::kNumAccum; i++) {
        cute::warpgroup_fence_operand(accum[i]);
      }
      cute::warpgroup_arrive();
#pragma unroll
      for (int k_block_idx = 0; k_block_idx < num_k_blocks; k_block_idx++) {
        const uint32_t k_desc_lo =
            smem_k_desc_base + ((k_block_idx * BLOCK_K * kChunkSize * sizeof(__nv_bfloat16)) >> 4);
#pragma unroll
        for (int k = 0; k < BLOCK_K / KKTMMA::K; k++) {
          smem_k_desc.reg32_[0] = k_desc_lo + ((k * KKTMMA::K * kChunkSize * sizeof(__nv_bfloat16)) >> 4);
          KKTMMA::wgmma(smem_k_desc.desc_, smem_k_desc.desc_, accum, 1);
        }
      }

      cute::warpgroup_commit_batch();
#pragma unroll
      for (int i = 0; i < KKTMMA::kNumAccum; i++) {
        cute::warpgroup_fence_operand(accum[i]);
      }
      cute::warpgroup_wait<0>();

      // registers are all in fp32 here - we need to convert to bf16 and STSM in order to carry out forward subs
      constexpr uint32_t WGMMA_M_PER_WARP = KKTMMA::M / 4;
      constexpr uint32_t A_SWIZZLE_N = kSwizzleAMode == 0 ? kChunkSize : kSwizzleAMode / sizeof(__nv_bfloat16);
      constexpr uint32_t kNumBankGroupBytes = 16;
      CUTE_STATIC_ASSERT(A_SWIZZLE_N % 8 == 0, "Invalid swizzle mode");

#pragma unroll
      for (int i = 0; i < KKTMMA::kNumAccum / 4; i++) {
        uint8_t *smem_ptr = nullptr;
        if constexpr (kSwizzleAMode > 0) {
          int atom_offset = i / (A_SWIZZLE_N / 8);
          int in_atom_offset = i % (A_SWIZZLE_N / 8);

          int bank_group_index = in_atom_offset + lane_idx * (kSwizzleAMode / kNumBankGroupBytes);
          int row = bank_group_index / 8, col = bank_group_index % 8;

          smem_ptr = reinterpret_cast<uint8_t *>(sA) + atom_offset * kChunkSize * kSwizzleAMode +
                     WGMMA_M_PER_WARP * kSwizzleAMode * warpIdx + row * (kNumBankGroupBytes * 8) +
                     col * kNumBankGroupBytes;
        } else {
          smem_ptr = reinterpret_cast<uint8_t *>(sA + (WGMMA_M_PER_WARP * warpIdx + lane_idx) * kChunkSize + i * 8);
        }
        custom_SM90_U32x2_STSM_N<__nv_bfloat162>::copy(__float22bfloat162_rn({accum[i * 4 + 0], accum[i * 4 + 1]}),
                                                       __float22bfloat162_rn({accum[i * 4 + 2], accum[i * 4 + 3]}),
                                                       smem_ptr);
      }
      cutlass::arch::NamedBarrier::sync(kNumMathThreads, 1); // ensure STSM writes are visible

      // forward substitution
      forward_sub_warp<kSwizzleAMode>(sA, sBeta, seq_end_in_chunk);

      cutlass::arch::NamedBarrier::sync(kNumMathThreads, 2); // ensure forward sub writes are visible

      // Now compute U = sA * sV and W = sA * sK sequentially
      // sA is kChunkSize x kChunkSize, sV is kChunkSize x SHAPE_V, sK is kChunkSize x SHAPE_K
      // WGMMA K atom is 16, so we need kChunkSize/16 iterations

      auto smem_a_desc = make_smem_desc(sA);
      auto smem_v_desc = make_smem_desc(sV);
      const uint32_t smem_a_desc_base = __shfl_sync(uint32_t(-1), smem_a_desc.reg32_[0], 0);
      const uint32_t smem_v_desc_base = __shfl_sync(uint32_t(-1), smem_v_desc.reg32_[0], 0);

      // ========== U = sA * sV ==========
      float u_accum[UMMA::kNumAccum] = {0};

#pragma unroll
      for (int i = 0; i < UMMA::kNumAccum; i++) {
        cute::warpgroup_fence_operand(u_accum[i]);
      }
      cute::warpgroup_arrive();

#pragma unroll
      for (int k = 0; k < kChunkSize / UMMA::K; k++) {
        // A descriptor: sA at column k*16, stride is kChunkSize
        smem_a_desc.reg32_[0] = smem_a_desc_base + ((k * UMMA::K * sizeof(__nv_bfloat16)) >> 4);
        // B descriptor: sV at row k*16, stride is SHAPE_V
        smem_v_desc.reg32_[0] = smem_v_desc_base + ((k * UMMA::K * SHAPE_V * sizeof(__nv_bfloat16)) >> 4);
        UMMA::wgmma(smem_a_desc.desc_, smem_v_desc.desc_, u_accum, 1);
      }
      cute::warpgroup_commit_batch();
#pragma unroll
      for (int i = 0; i < UMMA::kNumAccum; i++) {
        cute::warpgroup_fence_operand(u_accum[i]);
      }
      cute::warpgroup_wait<0>();

      // wait for previous tma_stores to finish before we overwrite sU and sW
      if (threadIdx.x == 0) {
        cute::tma_store_wait<0>();
      }
      cutlass::arch::NamedBarrier::sync(kNumMathThreads, 1);

      // Store U result to sU (separate output buffer for overlap with next iteration's loads)
      constexpr uint32_t U_WGMMA_M_PER_WARP = UMMA::M / 4;
#pragma unroll
      for (int i = 0; i < UMMA::kNumAccum / 4; i++) {
        uint8_t *smem_ptr = nullptr;
        if constexpr (kSwizzleVMode > 0) {
          constexpr uint32_t V_SWIZZLE_N = kSwizzleVMode / sizeof(__nv_bfloat16);
          int atom_offset = i / (V_SWIZZLE_N / 8);
          int in_atom_offset = i % (V_SWIZZLE_N / 8);
          int bank_group_index = in_atom_offset + lane_idx * (kSwizzleVMode / kNumBankGroupBytes);
          int row = bank_group_index / 8, col = bank_group_index % 8;
          smem_ptr = reinterpret_cast<uint8_t *>(sU) + atom_offset * kChunkSize * kSwizzleVMode +
                     U_WGMMA_M_PER_WARP * kSwizzleVMode * warpIdx + row * (kNumBankGroupBytes * 8) +
                     col * kNumBankGroupBytes;
        } else {
          smem_ptr = reinterpret_cast<uint8_t *>(
              sU + (U_WGMMA_M_PER_WARP * warpIdx + lane_idx) * SHAPE_V * kSwizzleVMode + i * 8);
        }
        custom_SM90_U32x2_STSM_N<__nv_bfloat162>::copy(__float22bfloat162_rn({u_accum[i * 4 + 0], u_accum[i * 4 + 1]}),
                                                       __float22bfloat162_rn({u_accum[i * 4 + 2], u_accum[i * 4 + 3]}),
                                                       smem_ptr);
      }
      cute::tma_store_fence();
      cutlass::arch::NamedBarrier::arrive(kNumMathThreads + kNumTMAThreads, 3);
      // ========== W = sA * sK ==========
      float w_accum[WMMA::kNumAccum] = {0};

#pragma unroll
      for (int i = 0; i < WMMA::kNumAccum; i++) {
        cute::warpgroup_fence_operand(w_accum[i]);
      }
      cute::warpgroup_arrive();

#pragma unroll
      for (int k = 0; k < kChunkSize / WMMA::K; k++) {
        // A descriptor: sA at column k*16
        smem_a_desc.reg32_[0] = smem_a_desc_base + ((k * WMMA::K * sizeof(__nv_bfloat16)) >> 4);
        // B descriptor: sK at row k*16, stride is SHAPE_K
        smem_k_desc.reg32_[0] = smem_k_desc_base + ((k * WMMA::K * SHAPE_K * sizeof(__nv_bfloat16)) >> 4);
        WMMA::wgmma(smem_a_desc.desc_, smem_k_desc.desc_, w_accum, 1);
      }

      cute::warpgroup_commit_batch();
#pragma unroll
      for (int i = 0; i < WMMA::kNumAccum; i++) {
        cute::warpgroup_fence_operand(w_accum[i]);
      }
      cute::warpgroup_wait<0>();

      // Store W result to sW (separate output buffer for overlap with next iteration's loads)
      constexpr uint32_t W_WGMMA_M_PER_WARP = WMMA::M / 4;
#pragma unroll
      for (int i = 0; i < WMMA::kNumAccum / 4; i++) {
        uint8_t *smem_ptr = nullptr;
        if constexpr (kSwizzleKMode > 0) {
          constexpr uint32_t K_SWIZZLE_N = kSwizzleKMode / sizeof(__nv_bfloat16);
          int atom_offset = i / (K_SWIZZLE_N / 8);
          int in_atom_offset = i % (K_SWIZZLE_N / 8);
          int bank_group_index = in_atom_offset + lane_idx * (kSwizzleKMode / kNumBankGroupBytes);
          int row = bank_group_index / 8, col = bank_group_index % 8;
          smem_ptr = reinterpret_cast<uint8_t *>(sW) + atom_offset * kChunkSize * kSwizzleKMode +
                     W_WGMMA_M_PER_WARP * kSwizzleKMode * warpIdx + row * (kNumBankGroupBytes * 8) +
                     col * kNumBankGroupBytes;
        } else {
          smem_ptr = reinterpret_cast<uint8_t *>(sW + (W_WGMMA_M_PER_WARP * warpIdx + lane_idx) * SHAPE_K + i * 8);
        }
        custom_SM90_U32x2_STSM_N<__nv_bfloat162>::copy(__float22bfloat162_rn({w_accum[i * 4 + 0], w_accum[i * 4 + 1]}),
                                                       __float22bfloat162_rn({w_accum[i * 4 + 2], w_accum[i * 4 + 3]}),
                                                       smem_ptr);
      }
      cute::tma_store_fence();

      // Ensure all STSM writes to sU and sW are visible
      // Signal TMA threads that both U and W are ready for store
      cutlass::arch::NamedBarrier::arrive(kNumMathThreads + kNumTMAThreads, 4);
      math_barrier_arrive();
    }
  }
}

// kSeqLen is either the padded amount or the concatenated tensor, depending on varlen
template <typename dtype_t, bool kIsVarLen, int kBatchSize, int kSeqLen, int kNumHeads, int kChunkSize,
          uint32_t kHeadDim>
__device__ __forceinline__ auto create_chunk_head_tensor(dtype_t *ptr) {

  if constexpr (kIsVarLen) {
    return cute::make_tensor(cute::make_gmem_ptr(ptr), cute::make_shape(kSeqLen, kNumHeads, kHeadDim));
  } else {
    return cute::make_tensor(cute::make_gmem_ptr(ptr), cute::make_shape(kBatchSize, kSeqLen, kNumHeads, kHeadDim));
  }
};

// now we do the sequential stae passing

// format for the sequential state passing - i'm going to use cutlass/cute here because this one is not as specialized
// assume all row major here for strides
template <uint32_t kBatchSize, uint32_t kChunkSize, uint32_t kNumKHeads, uint32_t kNumVHeads, uint32_t SHAPE_K,
          uint32_t BLOCK_K, uint32_t SHAPE_V, uint32_t BLOCK_V, uint32_t kNumMathThreads, uint32_t kNumTMAThreads,
          uint32_t kNumSMs, uint32_t kNumStages, uint32_t kIsVarLen, uint32_t kSeqLen>
CUTE_DEVICE void __launch_bounds__(kNumMathThreads + kNumTMAThreads, 1)
    sm90_bf16_chunked_delta_rule(__nv_bfloat16 *state, __nv_bfloat16 *k, __nv_bfloat16 *w, __nv_bfloat16 *u,
                                 int *cu_seqlens, int *chunk_indices, int *chunk_indices_length) {
  CUTE_STATIC_ASSERT(SHAPE_V <= 256 && SHAPE_K <= 256, "Head dim too large");

  cute::Tensor mK =
      create_chunk_head_tensor<__nv_bfloat16, kIsVarLen, kBatchSize, kSeqLen, kNumKHeads, kChunkSize, SHAPE_K>(k);
  cute::Tensor mU =
      create_chunk_head_tensor<__nv_bfloat16, kIsVarLen, kBatchSize, kSeqLen, kNumKHeads, kChunkSize, SHAPE_V>(u);
  cute::Tensor mW =
      create_chunk_head_tensor<__nv_bfloat16, kIsVarLen, kBatchSize, kSeqLen, kNumKHeads, kChunkSize, SHAPE_V>(k);

  // for state, it is of shape (num_chunks, num_v_heads, shape_v, shape_k) if varlen is on, other wise batcH_size is the
  // fifth dimension

  // first matmul is WS^T, second one is the (U - WS^T)^TK.
  // the full equation is S_{i+1} = S_i + (U^T-SW^T_i)K_i = S_i + (U^T / K * K-(S1W1 + S2W2 + .. SKWK))K_i
  // if we load in a row tile chunk of S and U, then the SW^T is a SS matmul
  // we partition the U^T into registers, align with results and subtract U^T - SW^T in registers
  // perform RS matmul for outer matmul, then add to S_i, we get the new state which we store and move to next chunk
  // we can pipeline W/U/K tma loads with the S_{i+1} store and the gmma

  // make a 2D accumulator loop - the first index tiles across the contract dimension of first matmul, and the second
  // one tiles across the columns of the A operand in the second matmul. So if we have B * C * D, we're tililng C into a
  // 2d tile of (i, j) coordinates and summing

  auto scheduler = ChunkGDNScheduler<BLOCK_V, kNumVHeads, kNumSMs>();

  auto sLayoutK = cute::make_layout(cute::make_shape(kChunkSize, SHAPE_K, kNumStages));
  auto sLayoutU = cute::make_layout(cute::make_shape(kChunkSize, SHAPE_V, kNumStages));
  auto sLayoutW = cute::make_layout(cute::make_shape(kChunkSize, BLOCK_K, kNumStages));
  auto sLayoutS = cute::make_layout(cute::make_shape(BLOCK_V, SHAPE_K));

  using Copy_Atom = cute::SM90_TMA_LOAD_3D;
  // no multicast for this kernel, since we are doing 1-1 mappings between Heads and SMs, multicasting would mix results
  // cute::make_tma_copy_B_sm90(Copy_Atom{}, mK, sLayoutK, const CTA_Tiler &cta_tiler, const Cluster_Size &cluster_size)
}