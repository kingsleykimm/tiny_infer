#pragma once
#include "tiny_infer/utils/device.hpp"
#include <vector>
#include <string>
#include <tiny_infer/jit/utils/sm90_arch.hpp>


inline SharedMemoryConfig get_smem_config(const GemmType& gemm_type, c10::ScalarType AB_type,
c10::ScalarType CD_type, const int & m, const int & n, const int &k,
const int& block_m, const int& block_n, const int & block_k,
Major major_a, Major major_b, const int & num_stages) {

    const size_t& ab_size = get_type_size(AB_type);
    const size_t& cd_size = get_type_size(CD_type);

    const int& load_block_m = SM90Arch::get_a_load_m(block_m);
    const int& load_block_n = SM90Arch::get_b_load_n(block_n);
    const int& load_block_k = 128;

    // swizzle modes
    const int& swizzle_a_mode = get_swizzle_mode(major_a == Major::K ? block_k : block_m, ab_size);
    const int& swizzle_b_mode = get_swizzle_mode(major_b == Major::K ? block_k : block_n, cd_size);
    const int& swizzle_cd_mode = SM90Arch::should_cd_swizzle(CD_type) ? get_swizzle_mode(block_n, cd_size) : 0;

    const int& smem_cd_size = SM90Arch::get_smem_cd_size(block_m, block_n, CD_type);
    const int& smem_a_size_per_stage = load_block_m * load_block_k * ab_size;
    const int& smem_b_size_per_stage = load_block_n * load_block_k * ab_size;

    const int& shape_k_scales = ti_ceil_div(k, block_k);
    const int& smem_sf_size_per_stage = ti_align(block_m * sizeof(float) + shape_k_scales * sizeof(float) * (block_k % block_n != 0 ? 2 : 1), 16);

    const int& smem_barrier_size_per_stage = SM90Arch::get_barrier_size();

    int smem_size = 0;
    smem_size += smem_cd_size;
    smem_size += (smem_a_size_per_stage +
                smem_b_size_per_stage +
                smem_sf_size_per_stage +
                smem_barrier_size_per_stage) * num_stages;

    return SharedMemoryConfig {
        .smem_size = smem_size,
        .swizzle_a_mode = swizzle_a_mode,
        .swizzle_b_mode = swizzle_b_mode,
        .swizzle_cd_mode = swizzle_cd_mode
    };
}

inline GemmConfig search_configs(
    GemmType gemm_type,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t num_groups,
    Major AMajor,
    Major BMajor,
    Major CMajor,
    c10::ScalarType AB_type, c10::ScalarType CD_type,
    const uint32_t & num_sms
) {
    // we need to determine smem and multicast config
    const uint32_t block_k = 128 /  get_type_size(AB_type);

    // first determine the best block_m and block_n
    auto get_num_blocks = [&](const uint32_t block_m, const uint32_t block_n) -> uint32_t {
        return ti_ceil_div(M, block_m) * ti_ceil_div(N, block_n) * num_groups;
    };
    // number of sm iterations in persistent kernel
    auto get_num_sm_waves = [&](const uint32_t block_m, const uint32_t block_n, const uint32_t num_sms_arg) -> uint32_t {
        return ti_ceil_div(get_num_blocks(block_m, block_n), num_sms_arg);
    };

    auto get_last_wave_util = [&](const uint32_t block_m, const uint32_t block_n) -> uint32_t {
        auto last_wave_blocks = get_num_blocks(block_m, block_n) % num_sms;
        return last_wave_blocks == 0 ? num_sms : last_wave_blocks;
    };

    std::vector<int> block_m_candidates = SM90Arch::get_block_m_candidates(M, AMajor);
    if (gemm_type == GemmType::MGroupedContiguous) {
        block_m_candidates = {128};
    }
    else if (gemm_type == GemmType::MGroupedMasked) {
        block_m_candidates = {64, 128};
    }
    std::vector<int> block_n_candidates = SM90Arch::get_block_n_candidates(N, BMajor);

    uint32_t best_block_m = 0, best_block_n = 0;
    int best_num_waves = 0, best_last_util = 0;

    for (auto block_m : block_m_candidates) {
        for (auto block_n : block_n_candidates) {
            uint32_t num_waves = get_num_sm_waves(block_m, block_n, SM90Arch::kMaxSMs);
            uint32_t last_wave_util = get_last_wave_util(block_m, block_n);

            if (!SM90Arch::is_block_legal(
                AMajor, BMajor, AB_type, CD_type,
                block_m, block_n, block_k, M, N, K
              )) continue;
            // first iteration, immediately assign
            bool success = false;
            if (best_block_m == 0 || best_block_n == 0 || num_waves < best_num_waves)
              success = true;
            else if (num_waves == best_num_waves) {
                // prioritize last wave utilization
                success = last_wave_util > best_last_util;
                // if equal, then we need to check three cases
                if (last_wave_util == best_last_util) {
                    // check three cases for the same number of waves and last wave utilization
                    // Case 1 : same 'block_m', but candidate block_n is less than, so more efficient
                    success |= block_m == best_block_m && block_n < best_block_n;
                    // Case 2: same block_n, smaller block_m - again tile sizes are wasted
                    success |= block_m < best_block_m && block_n == best_block_n;
                    // case 3 - when both are different than the current best, a larger block n is preferred to utilize more of the space
                    success |= block_m != best_block_m && block_n > best_block_n && block_n <= N && block_m <= M;
                }
            }
            // we don't consider configs where num_waves > best_num_waves

            if (success) {
                best_block_m = block_m; best_block_n = block_n;
                best_num_waves = num_waves; best_last_util = last_wave_util;
            }
        }
    }
    HOST_ASSERT(best_block_m != 0 && best_block_n != 0, "Error: BLOCK_M, BLOCK_N search yielded no results");
    bool tma_multicast_a = false;
    uint32_t num_tma_multicast = 1;
    const auto& [a_legal_multicast, b_legal_multicast] = SM90Arch::get_multicast_legality(gemm_type, num_groups, M, N, best_block_m, best_block_n, num_sms);
    const bool is_legal[2] = {b_legal_multicast, a_legal_multicast};
    // {down m dimension, down n dimension}
    bool order[2] = {false, true};
    if (best_block_m > best_block_n) { // if the m block is larger, priotize broadcasting across N dimension, since more N blocks
        std::swap(order[0], order[1]);
    }
    // because of the break; order matters
    for (const bool& is_multicast_on_a : order) {
        // true, false -> {1, 0}
        // looks like this is a heuristic boundary to check that M is large enough to see if multicasting is worth it
        if (M >= 512 && is_legal[static_cast<int>(is_multicast_on_a)]) {
            // so setting tma_multicast_a to true means we're doing it ACROSS the N dimension
            tma_multicast_a = is_multicast_on_a;
            num_tma_multicast = 2; // hard set to 2
            break;
        }
    }

    // multicast config is complete, move to shared
    const auto& [num_tma_threads, num_math_threads] = SM90Arch::get_num_threads(best_block_m);

    // Shared Memory Config
    constexpr int smem_capacity = SM90Arch::kMaxSharedMemoryPerBlock;
    SharedMemoryConfig smem_config;
    int best_num_stages = 0;
    for (int num_stages = 32; num_stages > 0; num_stages--) {
        if (!SM90Arch::is_num_stages_legal(AB_type, num_stages, best_block_n, 128))
            continue;

        smem_config = get_smem_config(gemm_type, AB_type, CD_type, M, N,
            K, best_block_m, best_block_n, block_k, AMajor, BMajor, num_stages);

        // use the largest stage possible that fits in smem capacity
        if (smem_config.smem_size <= smem_capacity) {
            best_num_stages = num_stages;
            break;
        }
    }

    int min_sms = num_sms;
    if (SM90Arch::should_minimize_sms()) {
        min_sms = ti_ceil_div(
            ti_ceil_div(M, best_block_m) * ti_ceil_div(N, best_block_n) * num_groups, best_num_waves
        );
        min_sms = ti_align(min_sms, num_tma_multicast);
        if (min_sms > num_sms) {
            HOST_ERROR("While trying to minimize SMs in FP8 Heuristic");
        }
    }
    return GemmConfig {
        gemm_type,
        best_block_m,
        best_block_n,
        block_k,
        smem_config,
        num_tma_multicast,
        tma_multicast_a,
        static_cast<uint32_t>(num_tma_threads),
        static_cast<uint32_t>(num_math_threads),
        static_cast<uint32_t>(min_sms),
        best_num_stages
    };

}


// what do we need to account for in transpose? the two variables are the number of threads and the mn size
// block_mn is kind of decided by the mn size - if mn is small, we can use a small block_n
inline std::tuple<int, int, int> get_transpose_config(
    int mn,
    int sf_k,
    c10::ScalarType dtype = c10::ScalarType::Float
) {
    const std::vector<int> block_mn_candidates = {128, 64, 32, 16, 8};
    const std::vector<int> num_threads_candidates = {512, 256, 128, 64, 32};
    int best_sm_occupancy = 0;
    int best_block_mn = 0;
    int best_threads = 0;
    int best_smem_size = 0;
    for (const auto block_mn : block_mn_candidates) {
        // Potential issue #1: Need to account for padding (PADDED_SF_K in transpose_fp32)
        int padded_sf_k = sf_k + (sf_k + 1) % 2;
        int smem_size = block_mn * padded_sf_k * get_type_size(dtype);
        
        int usage = ti_ceil_div(mn, block_mn); // this is the number of blocks used
        // we want high intra-sm occupancy,
        // but also high grid occupancy
        
        bool valid = smem_size < device_prop->get_smem_size();
        if (valid) {
            int num_blocks_per_sm = device_prop->get_prop()->sharedMemPerMultiprocessor / smem_size;
            
            // Potential issue #3: num_blocks_per_sm could be 0 if smem_size is very large
            if (num_blocks_per_sm == 0) continue;
            
            for (const auto thread : num_threads_candidates) {
                // Potential issue #4: Need to check thread count doesn't exceed max threads per block
                if (thread > device_prop->get_prop()->maxThreadsPerBlock) continue;
                
                int actual_blocks_per_sm = std::min(num_blocks_per_sm, device_prop->get_prop()->maxThreadsPerMultiProcessor / thread);
                float occupancy = (float) actual_blocks_per_sm * thread / device_prop->get_prop()->maxThreadsPerMultiProcessor;
                if (occupancy > best_sm_occupancy) {
                    best_sm_occupancy = occupancy;
                    best_block_mn = block_mn;
                    best_threads = thread;
                    best_smem_size = smem_size;
                }
                else if (occupancy == best_sm_occupancy) {
                    if (best_threads < thread) {
                        best_block_mn = block_mn;
                        best_threads = thread;
                        best_smem_size = smem_size;
                    }
                }
            }
        }
    }
    HOST_ASSERT(best_block_mn > 0 && best_threads > 0, "Error in heuristic search");
    return std::make_tuple(best_block_mn, best_threads, best_smem_size);
}

inline GDNConfig get_recurrent_config(
    const uint32_t& shape_k,
    const uint32_t& shape_v,
    const uint32_t& num_v_heads,
    const uint32_t& num_k_heads,
    const uint32_t& batch_size,
    const uint32_t& num_sms = SM90Arch::kMaxSMs
) {
    
    constexpr size_t bf16_size = 2;
    constexpr int smem_capacity = SM90Arch::kMaxSharedMemoryPerBlock;

    // Block V should tile the V dimension - use full shape_v if it fits
    HOST_ASSERT(shape_v >= 64 && shape_v % 64 == 0, "Shape_v doesn't fit minimum TMA load requirements");
    HOST_ASSERT(shape_k >= 64 && shape_k % 64 == 0, "Shape_k doesn't fit minimum TMA load requirements");
    const uint32_t block_v = std::min(shape_v, (uint32_t)64);
    const uint32_t num_blocks = ti_ceil_div(shape_v, block_v);

    // Calculate shared memory requirements matching kernel layout:
    // state: SHAPE_K * BLOCK_V
    // query: SHAPE_K
    // key: SHAPE_K
    // value: BLOCK_V
    // barriers
    const uint32_t smem_hidden_size = ti_align(bf16_size * shape_k * block_v, 128);
    const uint32_t smem_q_size = ti_align(bf16_size * shape_k, 128);
    const uint32_t smem_k_size = ti_align(bf16_size * shape_k, 128);
    const uint32_t smem_v_size = ti_align(bf16_size * block_v, 128);
    const uint32_t smem_barrier_size = ti_align(SM90Arch::get_barrier_size() * 2, 128);

    const uint32_t total_smem_size = smem_hidden_size + smem_q_size + smem_k_size +
                                     smem_v_size + smem_barrier_size;

    if (total_smem_size > static_cast<uint32_t>(smem_capacity)) {
        std::string msg = "GDN recurrent kernel shared memory exceeds capacity: " +
            std::to_string(total_smem_size) + " > " + std::to_string(smem_capacity);
        HOST_ERROR(msg.c_str());
    }

    // Thread configuration: TMA threads for loading, math threads for compute
    // Math warps should equal BLOCK_V for 1-warp-per-row processing
    const uint32_t num_math_warps = std::min(block_v, (uint32_t)8); // up to 8 warps = 256 threads
    const uint32_t num_math_threads = num_math_warps * 32;
    const uint32_t num_tma_threads = 128; // One wg for TMA
    // For recurrent kernel, limit multicast to 2 for cluster synchronization stability
    // Higher multicast values cause "cluster target block not present" errors due to
    // complex synchronization requirements between TMA loads and barrier operations
    constexpr uint32_t kRecurrentMaxMulticast = 2;
    uint32_t num_multicast = std::min(kRecurrentMaxMulticast, std::max(1u, num_v_heads / num_k_heads));
    if ((num_v_heads / num_k_heads) % num_multicast != 0) {
        num_multicast = 1;
    }
    // HOST_ASSERT((num_v_heads / num_k_heads) % num_multicast == 0, "Multicast needs to divide group size for correct answers");

    const uint32_t smem_constrained_blocks = smem_capacity / total_smem_size;
    const uint32_t thread_constrained_num_blocks = SM90Arch::kMaxThreadsPerSM / (num_math_threads + num_tma_threads);
    uint32_t total_blocks = num_blocks * num_v_heads * batch_size;

    const uint32_t per_sm_blocks = (std::min(smem_constrained_blocks, thread_constrained_num_blocks) / num_multicast) * num_multicast;
    
    const uint32_t total_waves = ti_ceil_div(total_blocks, per_sm_blocks * num_sms);
    uint32_t min_sms = num_sms;
    if (SM90Arch::should_minimize_sms()) {
        if (total_waves == 1) { // total_blocks < per_sm_blocks * num_sms
            min_sms = ti_ceil_div(total_blocks, per_sm_blocks);
            // min_sms = std::max(1u, std::min(min_sms, total_blocks / per_sm_blocks));
        }
        else {
            // if total_blocks > total_waves, then we can decrease the number of sms
            uint32_t possible = ti_align(ti_ceil_div(total_blocks, total_waves), per_sm_blocks);
            if (possible > min_sms * per_sm_blocks) { 
                printf("total blocks : %d, total waves : %d, possible sms : %d, min_sms : %d ", total_blocks, total_waves, possible, min_sms);
                HOST_ASSERT(false, "error : possible sms is larger than hardware limits");
            }
            min_sms = possible / per_sm_blocks;
        }
    }
    // what is the actual grid dim here? - min_sms * per_sm_blocks


    GDNConfig config;
    config.gdn_type = GDNType::Recurrent;
    config.block_v = block_v;
    config.block_k = shape_k;  // For recurrent, we use full SHAPE_K
    config.swizzle_state_mode = 0;  // No swizzle for recurrent kernel
    config.num_tma_threads = num_tma_threads;
    config.num_math_threads = num_math_threads;
    config.num_blocks = min_sms * per_sm_blocks;
    config.swizzle_k_mode = 0;  // Q/K are 1D vectors, no swizzle needed
    config.swizzle_v_mode = 0;  // V is 1D vector, no swizzle needed
    config.swizzle_a_mode = 0;
    config.smem_size = total_smem_size;
    config.num_sms = min_sms;
    config.num_tma_multicast = num_multicast;
    return config;
}


template <bool kIsVarLen>
inline GDNConfig get_uw_config(
    const uint32_t & shape_k,
    const uint32_t & shape_v,
    const uint32_t & batch_size,
    const uint32_t & seq_len,
    const uint32_t & num_chunks,
    const uint32_t & num_v_heads,
    const bool use_gate,
    const uint32_t & chunk_size = 64,
    const uint32_t & num_sms = SM90Arch::kMaxSMs
) {
    constexpr size_t bf16_size = 2; // sizeof(__nv_bfloat16)
    constexpr int smem_capacity = SM90Arch::kMaxSharedMemoryPerBlock;
    const uint32_t block_k = std::min(shape_k, (uint32_t)64);
    // Calculate swizzle modes for K, V, and A tensors

    // for UW, because of the KK^T matmul, the first contracting dimension is SHAPE_K, which can get large,
    // so it's better to chunk it
    const int swizzle_k_mode = get_swizzle_mode(block_k, bf16_size);
    // V tensor: kChunkSize x SHAPE_V, contiguous dimension is SHAPE_V
    const int swizzle_v_mode = get_swizzle_mode(shape_v, bf16_size);
    // A tensor: kChunkSize x kChunkSize, contiguous dimension is chunk_size
    const int swizzle_a_mode = get_swizzle_mode(chunk_size, bf16_size);

    // Calculate shared memory size matching recompute_u_w kernel layout
    const uint32_t smem_k_size = ti_align(bf16_size * chunk_size * shape_k, 1024);
    const uint32_t smem_v_size = ti_align(bf16_size * chunk_size * shape_v, 1024);
    const uint32_t smem_u_size = ti_align(bf16_size * chunk_size * shape_v, 1024);
    const uint32_t smem_w_size = ti_align(bf16_size * chunk_size * shape_k, 1024);
    const uint32_t smem_a_size = ti_align(bf16_size * chunk_size * chunk_size, 128);
    const uint32_t smem_beta_size = ti_align(bf16_size * chunk_size, 128);
    const uint32_t smem_barrier_size = ti_align(SM90Arch::get_barrier_size(), 8);

    uint32_t total_smem_size = smem_k_size + smem_v_size + smem_a_size + smem_u_size + smem_w_size + 
                                     smem_beta_size + smem_barrier_size;
    if (use_gate) {
        total_smem_size += sizeof(float) * chunk_size;
    }

    // Validate shared memory usage
    if (total_smem_size > static_cast<uint32_t>(smem_capacity)) {
        std::string msg = "GDN UW kernel shared memory usage exceeds capacity: " +
            std::to_string(total_smem_size) + " > " + std::to_string(smem_capacity) +
            " (shape_k=" + std::to_string(shape_k) +
            ", shape_v=" + std::to_string(shape_v) +
            ", chunk_size=" + std::to_string(chunk_size) + ")";
        HOST_ERROR(msg.c_str());
    }
     // Thread configuration - default to 128 for both math and TMA threads
    // Math threads need at least one warpgroup (128 threads) for WGMMA
    // TMA threads need at least one warp (32 threads)
    constexpr uint32_t num_math_threads = 128;
    constexpr uint32_t num_tma_threads = 128;

    const uint32_t smem_constrained_blocks = smem_capacity / total_smem_size;
    const uint32_t thread_constrained_num_blocks = SM90Arch::kMaxThreadsPerSM / (num_math_threads + num_tma_threads);
    uint32_t total_blocks;
    if (kIsVarLen) {
        total_blocks = num_chunks * num_v_heads;
    }
    else {
        total_blocks = ti_ceil_div(seq_len, chunk_size) * batch_size * num_v_heads;
    }

    const uint32_t per_sm_blocks = std::min(smem_constrained_blocks, thread_constrained_num_blocks) ;
    const uint32_t total_waves = ti_ceil_div(total_blocks, per_sm_blocks * num_sms);

    uint32_t min_sms = num_sms;
    // this strategy prioritizes "SM Packing" instead of SM distribution, ensuring that any active SMs
    // are fully occupied
    if (SM90Arch::should_minimize_sms()) {
        if (total_waves == 1) { // total_blocks < per_sm_blocks * num_sms
            min_sms = ti_ceil_div(total_blocks, per_sm_blocks);
            // min_sms = std::max(1u, std::min(min_sms, total_blocks / per_sm_blocks));
        }
        else {
            // if total_blocks > total_waves, then we can decrease the number of sms
            uint32_t possible = ti_align(ti_ceil_div(total_blocks, total_waves), per_sm_blocks);
            if (possible > min_sms * per_sm_blocks) { 
                printf("total blocks : %d, total waves : %d, possible sms : %d, min_sms : %d ", total_blocks, total_waves, possible, min_sms);
                HOST_ASSERT(false, "error : possible sms is larger than hardware limits");
            }
            min_sms = possible / per_sm_blocks;
        }
    }

    GDNConfig config;
    config.gdn_type = GDNType::Chunked;
    config.block_v = shape_v;
    config.block_k = block_k;
    config.swizzle_state_mode = 0;
    config.num_tma_threads = num_tma_threads;
    config.num_math_threads = num_math_threads;
    config.num_blocks = min_sms * per_sm_blocks; // determined at runtime based on sequence length
    config.swizzle_k_mode = static_cast<uint32_t>(swizzle_k_mode);
    config.swizzle_v_mode = static_cast<uint32_t>(swizzle_v_mode);
    config.swizzle_a_mode = static_cast<uint32_t>(swizzle_a_mode);
    config.smem_size = total_smem_size;
    config.num_sms = min_sms;
    config.num_tma_multicast = 1; // no multicast for GDN kernel
    return config;
}

// Heuristic configuration for sm90_bf16_gdn_chunked_compute_O kernel
// Computes: O_i = scale * Q_i @ S_i^T + (scale * Q_i @ K_i^T ⊙ M) @ U_i
// where M is a lower triangular mask
template<bool kIsVarLen>
inline GDNConfig get_compute_O_config(
    const uint32_t& shape_k,
    const uint32_t& shape_v,
    const uint32_t& num_v_heads,
    const uint32_t& num_k_heads,
    const uint32_t& batch_size,
    const uint32_t& seq_len,          // Total seq_len for padded mode
    const uint32_t& num_chunks,       // Total chunks for varlen mode (across all sequences)
    const uint32_t& use_gate,
    const uint32_t& chunk_size = 64,
    const uint32_t& num_sms = SM90Arch::kMaxSMs
) {
    constexpr size_t bf16_size = 2; // sizeof(__nv_bfloat16)
    constexpr int smem_capacity = SM90Arch::kMaxSharedMemoryPerBlock;

    // Validate input dimensions
    HOST_ASSERT(shape_v >= 64 && shape_v % 64 == 0, "Shape_v doesn't fit minimum TMA load requirements");
    HOST_ASSERT(shape_k >= 64 && shape_k % 64 == 0, "Shape_k doesn't fit minimum TMA load requirements");
    HOST_ASSERT(chunk_size == 64, "Only chunk_size=64 is supported currently");

    // Block sizes for tiling
    // BLOCK_V tiles the output V dimension (columns of O)
    const uint32_t block_v = std::min(shape_v, (uint32_t)64);
    // BLOCK_K tiles the K dimension for QS^T and QK^T reductions
    const uint32_t block_k = std::min(shape_k, (uint32_t)64);
    // chunk_block tiles the inner dimension of QK^T @ U (columns of QK^T, rows of U)
    // Must be >= 16 (WGMMA K atom size) and divide chunk_size
    // Smaller values = more pipeline iterations, less smem per stage
    const uint32_t chunk_block = std::min(chunk_size, (uint32_t)32);

    HOST_ASSERT(chunk_size % chunk_block == 0, "chunk_block must divide chunk_size");
    HOST_ASSERT(chunk_block >= 16 && chunk_block % 16 == 0, "chunk_block must be >= 16 and divisible by 16");

    // Calculate swizzle modes based on contiguous dimensions in WGMMA layout
    // K tensor: (chunk_block, block_k) with Major::K -> block_k contiguous
    const int swizzle_k_mode = get_swizzle_mode(block_k, bf16_size);
    // Q tensor: (chunk_size, block_k) with Major::K -> block_k contiguous
    const int swizzle_q_mode = get_swizzle_mode(block_k, bf16_size);
    // U tensor: (chunk_block, block_v) with Major::MN -> block_v contiguous
    const int swizzle_u_mode = get_swizzle_mode(block_v, bf16_size);
    // State tensor: (block_k, block_v) with Major::K -> block_v contiguous
    const int swizzle_s_mode = get_swizzle_mode(block_v, bf16_size);

    // Calculate shared memory size per stage (from kernel layout)
    // State: BLOCK_V * BLOCK_K (only loaded when k2_block_idx == 0)
    const uint32_t smem_state_per_stage = ti_align(bf16_size * block_v * block_k, 1024);
    // K: chunk_block * BLOCK_K
    const uint32_t smem_k_per_stage = ti_align(bf16_size * chunk_block * block_k, 1024);
    // U: chunk_block * BLOCK_V
    const uint32_t smem_u_per_stage = ti_align(bf16_size * chunk_block * block_v, 1024);
    // Q: chunk_size * BLOCK_K (full chunk loaded each k1 iteration)
    const uint32_t smem_q_per_stage = ti_align(bf16_size * chunk_size * block_k, 1024);

    const uint32_t smem_gate_size = use_gate ? sizeof(float) * chunk_size : 0;

    const uint32_t smem_per_stage = smem_state_per_stage + smem_k_per_stage +
                                    smem_u_per_stage + smem_q_per_stage;

    // Output buffer O: BLOCK_V * chunk_size (not staged, single buffer)
    const uint32_t smem_o_size = ti_align(bf16_size * block_v * chunk_size, 1024);

    // Barrier size: TMA barriers + Math barriers per stage
    const uint32_t smem_barrier_per_stage = SM90Arch::get_barrier_size();

    // Thread configuration
    // Math threads: one warpgroup (128) for WGMMA
    // TMA threads: one warpgroup (128) for async TMA loads
    constexpr uint32_t num_math_threads = 128;
    constexpr uint32_t num_tma_threads = 128;

    // Find optimal number of stages that fits in shared memory
    // More stages = better latency hiding for the double-loop structure
    uint32_t best_num_stages = 1;
    uint32_t best_smem_size = 0;

    // The kernel has a double loop: k1_block_idx (SHAPE_K/BLOCK_K) and k2_block_idx (chunk_size/chunk_block)
    // Total iterations = num_k1_blocks * num_k2_blocks
    // We want enough stages to hide TMA latency
    const uint32_t num_k1_blocks = shape_k / block_k;
    const uint32_t num_k2_blocks = chunk_size / chunk_block;
    const uint32_t ideal_stages = std::min((uint32_t)8, num_k1_blocks * num_k2_blocks);

    for (uint32_t num_stages = ideal_stages; num_stages >= 1; num_stages--) {
        uint32_t total_smem = smem_per_stage * num_stages + smem_o_size + smem_gate_size +
                              smem_barrier_per_stage * num_stages;
        if (total_smem <= static_cast<uint32_t>(smem_capacity)) {
            best_num_stages = num_stages;
            best_smem_size = total_smem;
            break;
        }
    }

    HOST_ASSERT(best_num_stages > 0, "Cannot fit even 1 stage in shared memory for compute_O kernel");

    // Calculate total blocks based on ChunkGDNScheduler pattern
    // Scheduler iterates over: (chunk_idx, batch_idx, v_head_idx, v_block_idx)
    // Each CTA computes a (chunk_size, block_v) tile of output O
    const uint32_t num_v_blocks = ti_ceil_div(shape_v, block_v);
    uint32_t total_blocks;

    if constexpr (kIsVarLen) {
        // For varlen: chunks come from chunk_indices, iterate over all chunks * heads * v_blocks
        total_blocks = num_chunks * num_v_heads * num_v_blocks;
    } else {
        // For padded: iterate over (batch, chunk, head, v_block)
        const uint32_t chunks_per_seq = ti_ceil_div(seq_len, chunk_size);
        total_blocks = batch_size * chunks_per_seq * num_v_heads * num_v_blocks;
    }

    // Calculate per-SM occupancy constraints
    const uint32_t smem_constrained_blocks = smem_capacity / best_smem_size;
    const uint32_t thread_constrained_blocks = SM90Arch::kMaxThreadsPerSM / (num_math_threads + num_tma_threads);
    const uint32_t per_sm_blocks = std::min(smem_constrained_blocks, thread_constrained_blocks);

    const uint32_t total_waves = ti_ceil_div(total_blocks, per_sm_blocks * num_sms);

    uint32_t min_sms = num_sms;
    // SM packing strategy: minimize active SMs while maintaining full occupancy
    if (SM90Arch::should_minimize_sms()) {
        if (total_waves == 1) {
            // Single wave: only need enough SMs to cover all blocks
            min_sms = ti_ceil_div(total_blocks, per_sm_blocks);
        } else {
            // Multiple waves: balance work across SMs
            uint32_t possible = ti_align(ti_ceil_div(total_blocks, total_waves), per_sm_blocks);
            if (possible > min_sms * per_sm_blocks) {
                printf("compute_O: total_blocks=%d, total_waves=%d, possible=%d, min_sms=%d\n",
                       total_blocks, total_waves, possible, min_sms);
                HOST_ASSERT(false, "error: computed SMs exceeds hardware limits");
            }
            min_sms = possible / per_sm_blocks;
        }
    }

    GDNConfig config;
    config.gdn_type = GDNType::Chunked;
    config.block_v = block_v;
    config.block_k = block_k;
    config.chunk_block = chunk_block;
    config.num_stages = best_num_stages;
    config.swizzle_state_mode = static_cast<uint32_t>(swizzle_s_mode);
    config.swizzle_k_mode = static_cast<uint32_t>(swizzle_k_mode);
    config.swizzle_q_mode = static_cast<uint32_t>(swizzle_q_mode);
    config.swizzle_u_mode = static_cast<uint32_t>(swizzle_u_mode);
    config.swizzle_v_mode = static_cast<uint32_t>(swizzle_u_mode);  // Alias for compatibility
    config.swizzle_a_mode = 0;  // Not used in compute_O
    config.num_tma_threads = num_tma_threads;
    config.num_math_threads = num_math_threads;
    config.num_blocks = min_sms * per_sm_blocks;
    config.smem_size = best_smem_size;
    config.num_sms = min_sms;
    config.num_tma_multicast = 1;  // No multicast for compute_O (complex synchronization)

    return config;
}

template<bool kIsVarLen>
inline GDNConfig get_seq_state_config(
    const uint32_t & shape_k,
    const uint32_t & shape_v,
    const uint32_t & num_v_heads,
    const uint32_t & num_k_heads,
    const uint32_t & batch_size,
    const uint32_t & seq_len,
    const uint32_t & chunk_size = 64,
    const bool & use_gate = false,
    const uint32_t & num_sms = SM90Arch::kMaxSMs
) {
    constexpr size_t bf16_size = 2; // sizeof(__nv_bfloat16)
    constexpr int smem_capacity = SM90Arch::kMaxSharedMemoryPerBlock;
    HOST_ASSERT(shape_v >= 64 && shape_v % 64 == 0, "Shape_v doesn't fit minimum TMA load requirements");
    HOST_ASSERT(shape_k >= 64 && shape_k % 64 == 0, "Shape_k doesn't fit minimum TMA load requirements");
    const uint32_t block_v = std::min(shape_v, (uint32_t)64);
    // Calculate swizzle modes for K, V, and A tensors

    // for UW, because of the KK^T matmul, the first contracting dimension is SHAPE_K, which can get large,
    // so it's better to chunk it
    const int swizzle_k_mode = get_swizzle_mode(shape_k, bf16_size);
    // V tensor: kChunkSize x SHAPE_V, contiguous dimension is SHAPE_V
    const int swizzle_v_mode = get_swizzle_mode(block_v, bf16_size);
    // State tensor, shape BLOCK_V x SHAPE_K, contiguous dimension is SHAPE_K
    const int swizzle_s_mode = get_swizzle_mode(shape_k, bf16_size);

    // Calculate shared memory size matching recompute_u_w kernel layout
    const uint32_t smem_state_size = ti_align(bf16_size * block_v * shape_k, 1024);
    const uint32_t smem_k_size = ti_align(bf16_size * shape_k * chunk_size, 1024);
    const uint32_t smem_u_size = ti_align(bf16_size * chunk_size * block_v, 1024);
    const uint32_t smem_w_size = ti_align(bf16_size * chunk_size * shape_k, 1024);
    const uint32_t smem_barrier_size = ti_align(SM90Arch::get_barrier_size() * 3 / 2, 8); // we have three barriers
    const uint32_t smem_gate_size = use_gate ? sizeof(float) * chunk_size : 0;

    const uint32_t total_smem_size = smem_state_size + smem_k_size + smem_u_size + smem_w_size + smem_barrier_size + smem_gate_size;

    // Validate shared memory usage
    if (total_smem_size > static_cast<uint32_t>(smem_capacity)) {
        std::string msg = "GDN UW kernel shared memory usage exceeds capacity: " +
            std::to_string(total_smem_size) + " > " + std::to_string(smem_capacity) +
            " (shape_k=" + std::to_string(shape_k) +
            ", shape_v=" + std::to_string(shape_v) +
            ", chunk_size=" + std::to_string(chunk_size) + ")";
        HOST_ERROR(msg.c_str());
    }
     // Thread configuration - default to 128 for both math and TMA threads
    // Math threads need at least one warpgroup (128 threads) for WGMMA
    // TMA threads need at least one warp (32 threads)
    constexpr uint32_t num_math_threads = 128;
    constexpr uint32_t num_tma_threads = 128;

    const uint32_t smem_constrained_blocks = smem_capacity / total_smem_size;
    const uint32_t thread_constrained_num_blocks = SM90Arch::kMaxThreadsPerSM / (num_math_threads + num_tma_threads);
    uint32_t total_blocks;
    total_blocks = batch_size * num_v_heads * ti_ceil_div(shape_v, block_v);


    const uint32_t per_sm_blocks = std::min(smem_constrained_blocks, thread_constrained_num_blocks) ;
    const uint32_t total_waves = ti_ceil_div(total_blocks, per_sm_blocks * num_sms);

    uint32_t min_sms = num_sms;
    // this strategy prioritizes "SM Packing" instead of SM distribution, ensuring that any active SMs
    // are fully occupied
    if (SM90Arch::should_minimize_sms()) {
        if (total_waves == 1) { // total_blocks < per_sm_blocks * num_sms
            min_sms = ti_ceil_div(total_blocks, per_sm_blocks);
            // min_sms = std::max(1u, std::min(min_sms, total_blocks / per_sm_blocks));
        }
        else {
            // if total_blocks > total_waves, then we can decrease the number of sms
            uint32_t possible = ti_align(ti_ceil_div(total_blocks, total_waves), per_sm_blocks);
            if (possible > min_sms * per_sm_blocks) { 
                printf("total blocks : %d, total waves : %d, possible sms : %d, min_sms : %d ", total_blocks, total_waves, possible, min_sms);
                HOST_ASSERT(false, "error : possible sms is larger than hardware limits");
            }
            min_sms = possible / per_sm_blocks;
        }
    }

    GDNConfig config;
    config.gdn_type = GDNType::Chunked;
    config.block_v = block_v;  // Use the computed block_v, not shape_v
    config.block_k = swizzle_k_mode / sizeof(__nv_bfloat16);
    config.swizzle_state_mode = swizzle_s_mode;
    config.num_tma_threads = num_tma_threads;
    config.num_math_threads = num_math_threads;
    config.num_blocks = min_sms * per_sm_blocks; // determined at runtime based on sequence length
    config.swizzle_k_mode = static_cast<uint32_t>(swizzle_k_mode);
    config.swizzle_v_mode = static_cast<uint32_t>(swizzle_v_mode);
    config.swizzle_state_mode = static_cast<uint32_t>(swizzle_s_mode);
    config.smem_size = total_smem_size;
    config.num_sms = min_sms;
    config.num_tma_multicast = 1; // no multicast for GDN kernel
    return config;
}