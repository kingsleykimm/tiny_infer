/*
Based off of DeepGEMM Scheduler
*/
#include "cute/config.hpp"
#include "cutlass/detail/helper_macros.hpp"
#include <tiny_infer/kernels/common/jit_common.hpp>
#include <tiny_infer/kernels/common/sm90_utils.cuh>
#include <tiny_infer/utils/types.h>

// DeepGEMM seems to only do 1D clusters, for simplicity, and then perform a 1D
// multicast Yet we still need to perform swizzling on the non-multicast
// direction in order to ensure maximal use of the loaded A/B tile, this method
// performs an extremely small search to find the best swizzle
template <GemmType kGemmType, uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t kNumSMs, bool kIsMulticastOnA>
static constexpr uint32_t get_num_1d_blocks_per_group() {

  uint32_t num_best_blocks = 0, min_usage = UINT32_MAX;
  // usage, min_usage here describe the number of elements needed to load into L2 cache for a single swizzled group
  for (const auto &candidate : {8u, 16u}) {

    uint32_t usage = kIsMulticastOnA ? (BLOCK_N * candidate + constexpr_ti_ceil_div(kNumSMs, candidate) *
                                                                  BLOCK_M) // candidate * num_m_blocks <= kNumSMs
                                     : (BLOCK_M * candidate + constexpr_ti_ceil_div(kNumSMs, candidate) * BLOCK_N);
    if (usage < min_usage) {
      min_usage = usage;
      num_best_blocks = candidate;
    }
  }
  return num_best_blocks;
}

// General GEMM block idx scheduler
template <GemmType kGemmType, uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t kNumGroups, uint32_t kNumMulticast,
          bool kIsMulticastOnA, uint32_t kNumSMs,
          uint32_t SF_K_ALIGNMENT = 128u, // 128 for sm90
          uint32_t kNum1DBlocksPerGroup =
              get_num_1d_blocks_per_group<kGemmType, BLOCK_M, BLOCK_N, kNumSMs, kIsMulticastOnA>()>
struct Scheduler {

  int current_iter = -1;
  uint32_t num_blocks;
  uint32_t num_m_blocks;
  uint32_t num_n_blocks;

  uint32_t num_blocks_in_group_swizzle_dir;
  bool is_peer_cta_alive = true;

  // grouped gemm
  int *grouped_layout;
  uint32_t cur_group_idx = 0;

  // masked group
  uint32_t current_m_cumsum = 0;

  __device__ __forceinline__ explicit Scheduler(const uint32_t &global_m, const uint32_t &global_n,
                                                const uint32_t &global_k, int *grouped_layout = nullptr) {

    num_m_blocks = ti_ceil_div(global_m, BLOCK_M);
    num_n_blocks = ti_ceil_div(global_n, BLOCK_N);

    if constexpr (kGemmType == GemmType::Normal || kGemmType == GemmType::Batched) {
      num_blocks = num_m_blocks * num_n_blocks;
    } else if constexpr (kGemmType == GemmType::MGroupedContiguous) {
      num_blocks = num_m_blocks * num_n_blocks;
      this->grouped_layout = grouped_layout;
    } else if constexpr (kGemmType == GemmType::MGroupedMasked) {
      this->grouped_layout = grouped_layout;
    }
  }

  // reorders the given m_block_idx, n_block_idx based off the direction of the
  // multicast, since this will determine the grouping as well. by restricting
  // the length of the non-multicast loads, it allows for better locality, since
  // it converts the row-major/column-major into a block, allowing more L2 cache
  // hits and reuse With swizzling, groups of CTAs share the same
  // kNum1DBlocksPerGroup A/B rows/columns
  // this also reorders the m_block_idx, n_block_idx so that it is compatible with the multicast direction passed in
  CUTLASS_DEVICE void get_swizzled_block_idx(const uint32_t &block_idx, uint32_t &m_block_idx, uint32_t &n_block_idx) {

    CUTE_STATIC_ASSERT(kNum1DBlocksPerGroup % kNumMulticast == 0,
                       "Invalid number of blocks, should be divisible by the multicast case");

    const auto &primary_num_blocks = kIsMulticastOnA ? num_n_blocks : num_m_blocks;
    const auto &secondary_num_blocks = kIsMulticastOnA ? num_m_blocks : num_n_blocks;
    const auto &group_size = secondary_num_blocks * kNum1DBlocksPerGroup;

    const auto &group_idx = block_idx / group_size;
    auto first_block_idx = group_idx * kNum1DBlocksPerGroup; // this the index of the first_block in the
                                                             // primary direction of the group

    auto in_group_idx = block_idx % group_size;
    num_blocks_in_group_swizzle_dir = min(kNum1DBlocksPerGroup,
                                          primary_num_blocks - first_block_idx); // for ragged tile cases at the end

    if (kNumMulticast > 1 && num_blocks_in_group_swizzle_dir % 2 != 0) { // odd sized on the ragged condition
      if (in_group_idx < (num_blocks_in_group_swizzle_dir ^ 1) * secondary_num_blocks) {
        num_blocks_in_group_swizzle_dir =
            num_blocks_in_group_swizzle_dir ^ 1; // truncate for blocks that fit in previously
      } else {
        // subtract by the slice of blocks before it
        in_group_idx = in_group_idx - (num_blocks_in_group_swizzle_dir ^ 1) * secondary_num_blocks;
        first_block_idx +=
            (num_blocks_in_group_swizzle_dir ^ 1); // advance the first_block_idx appropriately by the offset
        num_blocks_in_group_swizzle_dir = 1;
      }
    }

    if constexpr (kIsMulticastOnA) { // N-major, when multicasting A across N dimension
      m_block_idx = in_group_idx / num_blocks_in_group_swizzle_dir;
      n_block_idx = first_block_idx + in_group_idx % num_blocks_in_group_swizzle_dir;
    } else { // M-major
      m_block_idx = first_block_idx + in_group_idx % num_blocks_in_group_swizzle_dir;
      n_block_idx = in_group_idx / num_blocks_in_group_swizzle_dir;
    }
  }

  __device__ __forceinline__ bool get_next_block(uint32_t &m_block_idx, uint32_t &n_block_idx) {
    // persistent scheduler pattern
    const auto next_block_idx = (++current_iter) * kNumSMs + blockIdx.x;

    if constexpr (kGemmType == GemmType::MGroupedMasked) {
      while (true) {
        // use a while loop to locate which 'm_tile' of work next_block_idx is
        // given
        if (this->cur_group_idx == kNumGroups)
          return false;

        // check current group is where next_block_idx belongs
        num_m_blocks = ti_ceil_div((uint32_t)__ldg(grouped_layout + cur_group_idx), BLOCK_M);
        auto cur_cumsum_m_blocks = current_m_cumsum + num_m_blocks;
        if (next_block_idx < cur_cumsum_m_blocks * num_n_blocks)
          break; // we break here since num_m_blocks has been updated for the
                 // new slab of experts

        // if blockIdx.x >, we need to keep searching for the next group
        ++cur_group_idx;
        current_m_cumsum = cur_cumsum_m_blocks;
      }
      get_swizzled_block_idx(next_block_idx - current_m_cumsum * num_n_blocks, m_block_idx, n_block_idx);
    } else if constexpr (kGemmType == GemmType::Batched) {
      if (next_block_idx >= num_blocks * kNumGroups) {
        return false;
      }
      cur_group_idx = next_block_idx / num_blocks;
      const auto &block_idx = next_block_idx - cur_group_idx * num_blocks;
      if constexpr (kIsMulticastOnA) { // determine the m_bloc
        // if multicast is turned on, we are treating N as row major since it
        // broadcasts across
        m_block_idx = block_idx / num_n_blocks;
        n_block_idx = block_idx % num_n_blocks;
      } else {
        m_block_idx = block_idx % num_m_blocks;
        n_block_idx = block_idx / num_m_blocks;
      }
    }

    else { // MGroupedContiguous, Normla
      if (next_block_idx >= num_blocks) {
        return false;
      }

      // used during multicast checks for WGMMA
      is_peer_cta_alive =
          num_n_blocks % kNumMulticast == 0 || num_m_blocks % kNumMulticast == 0 || (next_block_idx ^ 1) < num_blocks;
      // this doesn't have any checks because the expert index / padding check
      // will come after the TMA copyies
      get_swizzled_block_idx(next_block_idx, m_block_idx, n_block_idx);
    }
    return true;
  }

  // returns the index on the M/N dimension relative to the entire global
  // problem size
  template <bool kWithGroupOffset>
  CUTLASS_DEVICE uint32_t get_global_idx(uint32_t shape, uint32_t block_idx, uint32_t block_size,
                                         uint32_t m_block_idx = 0) {
    if constexpr (kGemmType == GemmType::Normal) {
      return block_idx * block_size;
    } else if constexpr (kGemmType == GemmType::MGroupedContiguous) {
      // the offset is only used in this case when identify which index to use
      // for the experts
      const auto offset = kWithGroupOffset ? max(0, __ldg(grouped_layout + m_block_idx * BLOCK_M)) : 0;
      // expert_index * expert_out + local_indexing
      return offset * shape + block_idx * block_size;
    } else if constexpr (kGemmType == GemmType::MGroupedMasked) {
      // when the kWithGroupOffset is on here, it's for the m dimension, since
      // we're going to 'index' into the slab we're currently working out of,
      // and shape here is the MAX_M rows that any expert will take
      const auto offset = kWithGroupOffset ? cur_group_idx : 0;
      return offset * shape + block_idx * block_size;
    } else if constexpr (kGemmType == GemmType::Batched) {
      const auto offset = cur_group_idx;
      return offset * shape + block_idx * block_size;
    }
  }

  CUTLASS_DEVICE bool is_tma_multicast_valid(uint32_t &m_block_idx) {
    if (num_blocks_in_group_swizzle_dir == 1)
      return false;

    if constexpr (kGemmType == GemmType::Batched || kGemmType == GemmType::MGroupedMasked ||
                  kGemmType == GemmType::Normal) {
      return true;
    } else { // GemmType == MGroupedContiguous
      CUTE_STATIC_ASSERT(kGemmType == GemmType::MGroupedContiguous, "Invalid Gemm Type");
      // Bounds check: peer block might be out of range for odd num_m_blocks
      if constexpr (kIsMulticastOnA)
        return true; // threadblock swizzling already handled this
      if ((m_block_idx ^ 1) >= num_m_blocks)
        return false;
      int group_idx = __ldg(grouped_layout + m_block_idx * BLOCK_M);
      int peer_group_idx = __ldg(grouped_layout + (m_block_idx ^ 1) * BLOCK_M);
      // Both must be valid (not -1 padding) and same group for multicast
      return group_idx >= 0 && peer_group_idx >= 0 && peer_group_idx == group_idx;
    }
  }

  CUTLASS_DEVICE bool is_computation_valid(uint32_t &block_idx, const uint32_t &block_offset) const {
    if constexpr (kGemmType == GemmType::MGroupedContiguous) {
      auto group_index = __ldg(grouped_layout + block_idx * BLOCK_M + block_offset);
      return group_index >= 0;
    } else if constexpr (kGemmType == GemmType::MGroupedMasked) {
      auto group_limit = __ldg(grouped_layout + this->cur_group_idx);
      return block_idx * BLOCK_M + block_offset < group_limit;
    }
    return true;
  }
};

template <uint32_t BLOCK_V, uint32_t kNumVHeads, uint32_t kNumKHeads, uint32_t kNumBlocks, uint32_t kNumTMAMulticast>
struct RecurrentGDNScheduler {

  int shape_k, shape_v;
  int cur_block_idx;
  int current_iter = -1;
  int num_heads, batch_size, num_v_blocks;
  int num_blocks;
  bool is_valid_work = true;
  int actual_num_blocks;
  bool is_peer_cta_alive = true;

  __device__ __forceinline__ RecurrentGDNScheduler(int shape_v, int batch_size) {
    // calculate grid size and place them in a cluster together, so when writing partial sums it's easier to write
    // through
    this->shape_v = shape_v;
    this->batch_size = batch_size;
    this->num_v_blocks = ti_ceil_div(shape_v, BLOCK_V);
    // Store actual work items count before padding
    this->actual_num_blocks = num_v_blocks * kNumVHeads * batch_size;
    // Pad total work items to multiple of kNumTMAMulticast to ensure whole clusters stay alive
    this->num_blocks = ti_align(actual_num_blocks, kNumTMAMulticast);
  }

  __device__ __forceinline__ bool get_next_block(int &v_block_idx, int &v_head_idx, int &k_head_idx, int &batch_index) {
    // kNumBlocks is the total number of blocks allocated for this persistent scheduler
    // however, we can pack multiple head indices into the same SM
    cur_block_idx = (++current_iter) * kNumBlocks + blockIdx.x;

    // Check if we've exhausted all work items (including padding)
    if (cur_block_idx >= num_blocks) {
      is_valid_work = false;
      return false;
    }

    // Check if this is a padded work item (beyond actual work, but within cluster padding)
    // Padded work items keep the cluster alive but don't do real computation
    bool same_seq_slab = (cur_block_idx / kNumVHeads) == ((cur_block_idx ^ 1) / kNumVHeads);
    bool same_k_head = k_head_idx == (((v_head_idx ^ 1) * kNumKHeads) / kNumVHeads);

    is_peer_cta_alive = (cur_block_idx ^ 1) < actual_num_blocks && same_seq_slab && same_k_head;
    v_head_idx = cur_block_idx % kNumVHeads;
    k_head_idx = (v_head_idx * kNumKHeads) / kNumVHeads; // equivalent to dividing by kNumTMAMulticast
    int v_head_blocked_idx = cur_block_idx / kNumVHeads;
    v_block_idx = v_head_blocked_idx % num_v_blocks;
    batch_index = v_head_blocked_idx / num_v_blocks;
    is_valid_work = true;

    return true;
  }

  // Returns the effective multicast count for the current work item.
  // Returns kNumTMAMulticast if all CTAs in the cluster have VALID (non-padded) work,
  // otherwise returns 1 to disable multicast and let each CTA load independently.
  __device__ __forceinline__ uint32_t get_effective_multicast() const {
    if constexpr (kNumTMAMulticast == 1) {
      return 1;
    }

    // CTAs in a cluster have consecutive blockIdx.x values.
    // Multicast is valid only if ALL CTAs in the cluster have valid (non-padded) work.
    // Check if the highest blockIdx.x in our cluster still has a valid work item.
    // IMPORTANT: Check against actual_num_blocks, not num_blocks (which includes padding)
    uint32_t cluster_base = (blockIdx.x / kNumTMAMulticast) * kNumTMAMulticast;
    uint32_t max_block_in_cluster = current_iter * kNumBlocks + cluster_base + (kNumTMAMulticast - 1);
    return (max_block_in_cluster < actual_num_blocks) ? kNumTMAMulticast : 1;
  }

  __device__ __forceinline__ uint32_t get_global_idx(const uint32_t &block_idx, const uint32_t &block_size,
                                                     const uint32_t &global_size) {

    return block_idx * block_size;
  }
};

// ChunkGDNScheduler - Persistent scheduler for chunked GDN (Gated Delta Networks)
// Handles both varlen (packed sequences) and fixed padded settings
// BLOCK_M = chunk size (always 64)
// kNumHeads = number of query heads
// kNumSMs = number of blocks across the gridDim for persistent scheduling
// kIsVarLen = compile-time flag for varlen vs padded mode
template <uint32_t BLOCK_M, uint32_t kNumVHeads, uint32_t kNumKHeads, uint32_t kNumBlocks, uint32_t BLOCK_V,
          bool kIsVarLen = false>
struct ChunkGDNScheduler {

  // Runtime parameters
  int batch_size;
  int num_chunks;     // total number of chunks across all batches
  int *cu_seqlens;    // cumulative sequence lengths [batch_size + 1], only used in varlen mode
  int *chunk_indices; // shape (num_chunks, 2) linearized - pairs of [batch_idx, chunk_idx]
  int num_v_blocks;
  // For padded mode
  int max_seq_len;

  // Scheduler state
  int current_iter;
  int cur_block_idx;
  int num_blocks; // total blocks = num_chunks * kNumHeads

  int seq_start;
  int seq_end;
  int seq_len;

  // Varlen mode constructor
  __device__ __forceinline__ ChunkGDNScheduler(int batch_size, int shape_v, int num_chunks, int *cu_seqlens,
                                               int *chunk_indices)
      : batch_size(batch_size), num_chunks(num_chunks), cu_seqlens(cu_seqlens), chunk_indices(chunk_indices),
        num_v_blocks(ti_ceil_div(shape_v, BLOCK_V)), max_seq_len(0), current_iter(-1) {
    CUTE_STATIC_ASSERT(kIsVarLen, "Cannot use varlen constructor with padded mode");
    num_blocks = num_chunks * kNumVHeads * num_v_blocks;
  }

  // Padded mode constructor
  __device__ __forceinline__ ChunkGDNScheduler(int batch_size, int shape_v, int max_seq_len)
      : batch_size(batch_size), num_chunks(0), cu_seqlens(nullptr), chunk_indices(nullptr),
        num_v_blocks(ti_ceil_div(shape_v, BLOCK_V)), max_seq_len(max_seq_len) {
    CUTE_STATIC_ASSERT(!kIsVarLen, "Cannot use padded constructor with varlen mode");
    // For padded mode, calculate num_chunks from batch_size and max_seq_len
    int chunks_per_batch = ti_ceil_div(max_seq_len, (int)BLOCK_M);
    num_chunks = batch_size * chunks_per_batch;
    num_blocks = num_chunks * kNumVHeads * num_v_blocks;
    current_iter = -1;
  }

  // Returns true if there's more work, false otherwise
  // Sets chunk_idx, batch_idx, head_idx for the current work item
  // Sets seq_end_in_chunk to the row index (0 to BLOCK_M-1) where sequence ends within this chunk,
  // or -1 if no sequence boundary exists in this chunk
  __device__ __forceinline__ bool get_next_block(int &chunk_idx, int &batch_idx, int &head_idx, int &seq_end_in_chunk,
                                                 int &v_block_idx) {
    cur_block_idx = (++current_iter) * kNumBlocks + blockIdx.x;

    if (cur_block_idx >= num_blocks) {
      return false;
    }

    // Layout: iterate over heads within each chunk
    // This keeps chunks that share the same KV data close together
    // perform thread block swizzling so that chunks in the same sequence are close together for locality
    // so fastest changing 'dimension' should be the sequence index, not the head index
    int v_head_blocked_idx = cur_block_idx / kNumVHeads;
    v_block_idx = v_head_blocked_idx % num_v_blocks;
    head_idx = cur_block_idx % kNumVHeads;
    int global_chunk_idx = v_head_blocked_idx / num_v_blocks;
    if constexpr (kIsVarLen) {
      // Load batch_idx and chunk_idx from precomputed chunk_indices
      // chunk_indices is linearized as [batch_idx_0, chunk_idx_0, batch_idx_1, chunk_idx_1, ...]
      int2 indices = __ldg(reinterpret_cast<int2 *>(chunk_indices + global_chunk_idx * 2));
      batch_idx = indices.x;
      chunk_idx = indices.y;

      // Compute sequence boundary for masking in varlen mode
      // Get sequence length for this batch
      int global_seq_start = __ldg(cu_seqlens + batch_idx);
      int global_seq_end = __ldg(cu_seqlens + batch_idx + 1);

      seq_start = global_seq_start + chunk_idx * BLOCK_M;
      seq_end = seq_start + BLOCK_M;
      // Check if sequence ends within this chunk
      if (seq_end > global_seq_end) {
        // seq_end_in_chunk is the last valid row index (0-indexed within chunk)
        seq_end_in_chunk = BLOCK_M - (seq_end - global_seq_end);
        seq_len = seq_end_in_chunk - seq_start;
      } else {
        seq_end_in_chunk = -1; // no boundary in this chunk, or chunk is fully valid
        seq_len = BLOCK_M;
      }
    } else {
      // Padded mode: derive batch_idx and chunk_idx from linear index
      int chunks_per_batch = ti_ceil_div(max_seq_len, (int)BLOCK_M);
      batch_idx = global_chunk_idx / chunks_per_batch;
      chunk_idx = global_chunk_idx % chunks_per_batch;

      // In padded mode, sequence boundary is at max_seq_len for all batches
      seq_start = chunk_idx * BLOCK_M;
      seq_end = seq_start + BLOCK_M;

      if (seq_end > max_seq_len) {
        seq_end_in_chunk = BLOCK_M - (seq_end - max_seq_len);
        seq_len = seq_end_in_chunk - seq_start;
      } else {
        seq_end_in_chunk = -1;
        seq_len = max_seq_len;
      }
    }

    return true;
  }

  // Get the row offset into the global tensor for the start of this chunk
  // For Q tensor: shape (batch_size, seq_len, num_heads, head_dim) or (total_tokens, num_heads, head_dim)
  // For KV tensor: shape (batch_size, seq_len, num_kv_heads, head_dim) or (total_tokens, num_kv_heads, head_dim)
  // Returns offset in units of elements (not bytes)
  template <bool kIsKV>
  __device__ __forceinline__ int get_row_offset(int &batch_idx, int &chunk_idx, int &head_idx, int num_kv_heads,
                                                int head_dim) {
    if constexpr (kIsVarLen) {
      // Varlen: tensor is (total_tokens, num_heads, head_dim)
      int seq_start = __ldg(cu_seqlens + batch_idx);
      int row_in_global = seq_start + chunk_idx * BLOCK_M;

      if constexpr (kIsKV) {
        // For grouped-query attention, KV has fewer heads
        int kv_head_idx = head_idx / (kNumVHeads / num_kv_heads);
        return row_in_global * num_kv_heads * head_dim + kv_head_idx * head_dim;
      } else {
        return row_in_global * kNumVHeads * head_dim + head_idx * head_dim;
      }
    } else {
      // Padded: tensor is (batch_size, seq_len, num_heads, head_dim)
      int row_in_batch = chunk_idx * BLOCK_M;
      int global_row = batch_idx * max_seq_len + row_in_batch;

      if constexpr (kIsKV) {
        int kv_head_idx = head_idx / (kNumVHeads / num_kv_heads);
        return global_row * num_kv_heads * head_dim + kv_head_idx * head_dim;
      } else {
        return global_row * kNumVHeads * head_dim + head_idx * head_dim;
      }
    }
  }

  // Get just the sequence-local row offset for this chunk (without head/batch stride)
  // Useful for computing masks or local indexing
  __device__ __forceinline__ int get_chunk_row_offset(int chunk_idx) { return chunk_idx * BLOCK_M; }

  // Get the sequence length for the current batch (useful for mask computation)
  __device__ __forceinline__ int get_seq_len(int batch_idx) {
    if constexpr (kIsVarLen) {
      int seq_start = __ldg(cu_seqlens + batch_idx);
      int seq_end = __ldg(cu_seqlens + batch_idx + 1);
      return seq_end - seq_start;
    } else {
      return max_seq_len;
    }
  }

  // Check if a row within the current chunk is valid (not past sequence end)
  __device__ __forceinline__ bool is_row_valid(int batch_idx, int chunk_idx, int row_in_chunk) {
    int seq_len = get_seq_len(batch_idx);
    int global_row = chunk_idx * BLOCK_M + row_in_chunk;
    return global_row < seq_len;
  }
};
