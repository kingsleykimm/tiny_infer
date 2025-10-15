#include "kernel.h"
#include <cuda/barrier>
#include <cuda_runtime.h>
#include <linux/limits.h>
#include <mma.h>
#include <type_traits>

using barrier = cuda::barrier<cuda::thread_scope_block>;

template <typename T, int WMMA_M, int WMMA_N, int WMMA_K>
__global__ void wmma_flash_attn(T *Q, T *K, T *V, T *O, float *lse, int BN,
                                int BD, size_t N, size_t D,
                                float scale_factor) {
  using compute_T = compute_t_t<T>;

#pragma nv_diag_suppress static_var_with_dynamic_init
  __shared__ barrier bar;
  if (threadIdx.x == 0) {
    init(&bar, blockDim.x);
  }

  // fragment<matrix_a, WMMA_M, WMMA_N, WMMA_K, __nv_bfloat16, row_major>
  // q_frag; fragment<matrix_b, WMMA_M, WMMA_N, WMMA_K, __nv_bfloat16,
  // col_major> k_frag; fragment<accumulator, WMMA_M, WMMA_N, WMMA_K, float>
  // tile_frag;

  // fragment<matrix_a, WMMA_M, WMMA_N, WMMA_K, __nv_bfloat16, row_major>
  // p_frag; fragment<matrix_b, WMMA_M, WMMA_N, WMMA_K, __nv_bfloat16,
  // row_major> v_frag; fragment<accumulator, WMMA_M, WMMA_N, WMMA_K, float>
  // o_frag;

  // compute_T *rowDenoms = sMem;
  // compute_T *rowMaxes = sMem + BN;
  // __nv_bfloat16 *Q_s = reinterpret_cast<__nv_bfloat16 *>(sMem + 2 * BN);
  // __nv_bfloat16 *K_s =
  //     reinterpret_cast<__nv_bfloat16 *>(sMem + 2 * BN + BN * BD);
  // __nv_bfloat16 *V_s =
  //     reinterpret_cast<__nv_bfloat16 *>(sMem) + 2 * BN + 2 * BN * BD;
  // compute_T *O_s = sMem + 2 * BN + 3 * BN * BD;
  // // tile (intermediary accumulator) should always be in float for precision
  // compute_T *tile = sMem + 2 * BN + 4 * BN * BD;
  // compute_T *p = sMem + 2 * BN + 4 * BN * BD + BN * BN;

  // int qGridRowIdx = blockIdx.y;
  // int BH_ind = blockIdx.z;
  // size_t BH_stride = N * D;
  // // first locate the batch + head_specific area
  // Q += BH_ind * BH_stride;
  // O += BH_ind * BH_stride;
  // K += BH_ind * BH_stride;
  // V += BH_ind * BH_stride;
  // lse += BH_ind * N;
  // // we use blockIdx.x for K since it is technically transposed, even though
  // we
  //     // are going down the row dimension

  //     int blockRow = threadIdx.x / BD;
  // int blockCol = threadIdx.x % BD;
  // if (blockCol == 0) {
  //   rowMaxes[blockRow] = std::numeric_limits<compute_T>::lowest();
  //   rowDenoms[blockRow] = 0;
  // }
  // O_s[blockRow * BD + blockCol] = 0;
  // __syncthreads();
  // // both when BN << BD, thread utilization will be low. however in most
  // cases
  //     // it will be much larger. With setting BD = 32 for warp utiliztion
  //     int lane = threadIdx.x % warpSize;
  // int warpIdx = threadIdx.x / warpSize;
  // int num_warps = blockDim.x / warpSize;
  // int row_warps = BN / WMMA_M;
  // int col_warps = BD / WMMA_N;
  // int total_tiles = row_warps * col_warps;
  // // set up warp tiling, where the output tile is a square of (BN / WMMA_N,
  // BN /
  //     // WMMA_N) shape
  //     // int warpRow = warpIdx / (BN / WMMA_N); // since
  //     // int warpCol = warpIdx % (BN / WMMA_N);

  //     // KV tile loop
  //     Q += qGridRowIdx * BN * D;
  // T *Q_row_start = Q; // needed after each KV tile iteration
  // T *K_row_start = K;
  // T *V_row_start = V;
  // O += qGridRowIdx * BN * D + BD * blockIdx.x;
  // lse += qGridRowIdx * BN;
  // for (int kv_tile = 0; kv_tile < N; kv_tile += BN) { // tile down the rows
  //   Q = Q_row_start;
  //   K = K_row_start + kv_tile * D;
  //   V = V_row_start + kv_tile * D + BD * blockIdx.x; // match output
  //   coordinates for (int linear = threadIdx.x; linear < BN * BD;
  //                    linear += blockDim.x) {
  //     int tile_row = linear / BD; // row within the tile (0..BN-1)
  //     int tile_col = linear % BD; // col within the tile (0..BD-1)

  //     // Global coordinates for bounds checks
  //     size_t q_row = qGridRowIdx * BN + tile_row;
  //     size_t q_col = tile_col;
  //     size_t k_row = kv_tile + tile_row;
  //     size_t k_col = tile_col;

  //     // Load Q row-major (BN×BD) and write to shared as row-major
  //     compute_T q_val = compute_T(0);
  //     if (q_row < N && q_col < D) {
  //       q_val = to_compute<T>(Q[tile_row * D + tile_col]);
  //     }
  //     Q_s[tile_row * BD + tile_col] = __float2bfloat16(q_val);

  //     // Load K row-major from global but store as column-major in shared
  //     compute_T k_val = compute_T(0);
  //     if (k_row < N && k_col < D) {
  //       k_val = to_compute<T>(K[tile_row * D + tile_col]);
  //     }
  //     K_s[tile_col * BN + tile_row] = __float2bfloat16(k_val);
  //   }
  //   __syncthreads();
  //   // when BN, BD are larger than the WMMA_M, WMMA_N, we need to stride
  //   for (int tile_idx = warpIdx; tile_idx < total_tiles;
  //        tile_idx += num_warps) {
  //     int tile_row_idx = tile_idx / col_warps;
  //     int tile_col_idx = tile_idx % col_warps;
  //     // Q_s is of shape (BN, BD)
  //     fill_fragment(tile_frag, 0);
  //     for (int inner_idx = 0; inner_idx < BD; inner_idx += WMMA_K) {
  //       load_matrix_sync(q_frag, Q_s + tile_row_idx * WMMA_M * BD +
  //       inner_idx,
  //                        BD);
  //       load_matrix_sync(k_frag, K_s + tile_col_idx * WMMA_N + inner_idx *
  //       BN,
  //                        BN);
  //       mma_sync(tile_frag, q_frag, k_frag, tile_frag);
  //     }
  //     store_matrix_sync(tile + tile_row_idx * WMMA_M * BN +
  //                           tile_col_idx * WMMA_N,
  //                       tile_frag, BN, mem_row_major);
  //   }

  //   for (int linear = threadIdx.x; linear < BN * BN; linear += blockDim.x) {
  //     int tile_row = linear / BN;
  //     int tile_col = linear % BN;
  //     int globalRow = qGridRowIdx * BN + tile_row;
  //     int globalCol = kv_tile + tile_col;
  //     if (globalRow < N && globalCol < N) {
  //       if (globalCol > globalRow) {
  //         tile[tile_row * BN + tile_col] =
  //         std::numeric_limits<float>::lowest();
  //       }
  //     } else {
  //       tile[tile_row * BN + tile_col] =
  //       std::numeric_limits<float>::lowest();
  //     }
  //   }
  //   __syncthreads();

  //   // warp tiled reduction of rowMax and sum - perform rowmax first because
  //   we
  //       // need the new row wise max
  //       for (int warp_y = 0; warp_y < BN; warp_y += num_warps) {
  //     for (int warp_x = 0; warp_x < BN; warp_x += warpSize) {
  //       // tile of (num_warps, 32) size the performs on each row
  //       int innerTileCol = warp_x + lane;
  //       int innerTileRow = warp_y + warpIdx;
  //       if (innerTileRow < BN && innerTileCol < BN) {
  //         float rowMax = tile[innerTileRow * BN + innerTileCol];
  //         uint lanes = __ballot_sync(0xffffffff, lane < BN);
  //         for (int offset = BN >> 1; offset > 0; offset >>= 1) {
  //           rowMax = max(__shfl_down_sync(lanes, rowMax, offset), rowMax);
  //         }
  //         // we have new_max again
  //         float old_max = rowMaxes[innerTileRow];
  //         float new_max = max(old_max, rowMax);
  //         new_max = __shfl_sync(0xffffffff, new_max, 0);

  //         // now that we have an updated warp, we can perform the WARP TILE
  //         // LOCAL sum accum
  //         float sum = expf(tile[innerTileRow * BN + innerTileCol] - new_max);
  //         for (int offset = BN >> 1; offset > 0; offset >>= 1) {
  //           sum += __shfl_down_sync(lanes, sum, offset);
  //         }

  //         if (lane == 0) {
  //           rowMaxes[innerTileRow] = new_max;
  //           rowDenoms[innerTileRow] =
  //               expf(old_max - new_max) * rowDenoms[innerTileRow] + sum;
  //         }
  //         __syncwarp();
  //       }
  //     }
  //   }
  //   __syncthreads();
  //   // rowDenoms and rowMaxes are updated now, now we change tile

  //   for (int warp_y = 0; warp_y < BN; warp_y += num_warps) {
  //     for (int warp_x = 0; warp_x < BN; warp_x += warpSize) {
  //       int innerTileCol = warp_x + lane;
  //       int innerTileRow = warp_y + warpIdx;
  //       if (innerTileRow < BN && innerTileCol < BN) {
  //         float rowMax = rowMaxes[innerTileRow];
  //         tile[innerTileRow * BN + innerTileCol] =
  //             expf(tile[innerTileRow * BN + innerTileCol] - rowMax);
  //       }
  //     }
  //   }

  //   // time to compute PV, where P is calculated from the tile matrix
  //   for (int tile_idx = warpIdx; tile_idx < total_tiles;
  //        tile_idx += num_warps) {
  //     int tile_row_idx = tile_idx / col_warps;
  //     int tile_col_idx = tile_idx % col_warps;
  //   }

  //   // at this point, we have the sum but we now need to perform the PV
  //   // load in V_s
  //   compute_T acc = 0;
  //   for (int inner = 0; inner < BN; ++inner) {
  //     acc += expf(tile[blockRow * BN + inner] - new_max) *
  //            V_s[inner * BD + blockCol];
  //   }
  //   O_s[blockRow * BD + blockCol] =
  //       expf(old_max - new_max) * O_s[blockRow * BD + blockCol] + acc;
  //   // lane 0 has the sum, we use power trick now
  //   // only one thread per row updates this

  //   __syncthreads();
  // }
  // // write O to the output
  // int oRow = blockIdx.y * BN + blockRow;
  // int oCol = blockIdx.x * BD + blockCol;
  // if (oRow < N && oCol < D) {
  //   O[blockRow * D + blockCol] =
  //       from_compute<T>(O_s[blockRow * BD + blockCol] / rowDenoms[blockRow]);
  //   if (blockCol == 0) {
  //     // further write the lses
  //     lse[blockRow] = rowMaxes[blockRow] + logf(rowDenoms[blockRow]);
  //   }
  // }
}

// TODO: more optimizations
// register / warp tiling, vectorized loads, warp shuffles in matmul as well
// add a check so that if all the columns in a tile > rows in a tile, we can
// skip computation for that tile

template <typename T>
__global__ void masked_flash_attention(T *Q, T *K, T *V, T *O, float *lse,
                                       int BN, int BD, size_t N, size_t D,
                                       float scale_factor) {
  using compute_T = compute_t_t<T>;
  extern __shared__ compute_T sMem[];

  compute_T *rowDenoms = sMem;
  compute_T *rowMaxes = sMem + BN;
  compute_T *Q_s = sMem + 2 * BN;
  compute_T *K_s = sMem + 2 * BN + BN * BD;
  compute_T *V_s = sMem + 2 * BN + 2 * BN * BD;
  compute_T *O_s = sMem + 2 * BN + 3 * BN * BD;
  compute_T *tile = sMem + 2 * BN + 4 * BN * BD;

  int qGridRowIdx = blockIdx.y;
  int BH_ind = blockIdx.z;
  size_t BH_stride = N * D;
  // first locate the batch + head_specific area
  Q += BH_ind * BH_stride;
  O += BH_ind * BH_stride;
  K += BH_ind * BH_stride;
  V += BH_ind * BH_stride;
  lse += BH_ind * N;
  // we use blockIdx.x for K since it is technically transposed, even though
  // we are going down the row dimension

  int blockRow = threadIdx.x / BD;
  int blockCol = threadIdx.x % BD;
  if (blockCol == 0) {
    rowMaxes[blockRow] = std::numeric_limits<compute_T>::lowest();
    rowDenoms[blockRow] = 0;
  }
  O_s[blockRow * BD + blockCol] = 0;
  __syncthreads();
  // both when BN << BD, thread utilization will be low. however in most cases
  // it will be much larger. With setting BD = 32 for warp utiliztion
  int innerTileRow = threadIdx.x / BN;
  int innerTileCol = threadIdx.x % BN;

  int qRow = qGridRowIdx * BN + blockRow;
  // KV tile loop
  Q += qGridRowIdx * BN * D;
  T *Q_row_start = Q; // needed after each KV tile iteration
  T *K_row_start = K;
  T *V_row_start = V;
  O += qGridRowIdx * BN * D + BD * blockIdx.x;
  lse += qGridRowIdx * BN;
  for (int kv_tile = 0; kv_tile < N; kv_tile += BN) { // tile down the rows
    int kRow = kv_tile + blockRow;
    Q = Q_row_start;
    K = K_row_start + kv_tile * D;
    V = V_row_start + kv_tile * D + BD * blockIdx.x; // match output coordinates
    if (innerTileRow < BN && innerTileCol < BN) {
      tile[innerTileRow * BN + innerTileCol] = 0.0f;
    }
    __syncthreads();
    for (int i = 0; i < D; i += BD) { // inner tile loop
      int qCol = i + blockCol;
      int kCol = i + blockCol;
      // load in Q tile into shared memory
      // load in K tile into shared memory
      compute_T qVal = (qRow < N && qCol < D)
                           ? to_compute<T>(Q[blockRow * D + blockCol])
                           : 0;
      compute_T kVal = (kRow < N && kCol < D)
                           ? to_compute<T>(K[blockRow * D + blockCol])
                           : 0;

      Q_s[blockRow * BD + blockCol] = qVal;
      K_s[blockRow * BD + blockCol] = kVal;

      // outer product of QK^T
      Q += BD; // this is fine, since Q will keep iterating to the next row
      K += BD;
      __syncthreads();

      if (qGridRowIdx * BN + innerTileRow < N && kv_tile + innerTileCol < N) {
        if (kv_tile + innerTileCol > qGridRowIdx * BN + innerTileRow) {
          tile[innerTileRow * BN + innerTileCol] =
              std::numeric_limits<compute_T>::lowest();
        } else {
          for (int outer = 0; outer < BD; ++outer) {
            tile[innerTileRow * BN + innerTileCol] +=
                Q_s[innerTileRow * BD + outer] *
                K_s[innerTileCol * BD + outer] * scale_factor;
          }
        }
      } else {
        tile[innerTileRow * BN + innerTileCol] =
            std::numeric_limits<compute_T>::lowest();
      }
      __syncthreads();
    }

    compute_T vVal = (kRow < N && BD * blockIdx.x + blockCol < D)
                         ? to_compute<T>(V[blockRow * D + blockCol])
                         : 0;
    V_s[blockRow * BD + blockCol] = vVal;
    __syncthreads();
    // strided warp shuffle
    // want to have BN >= WARPSIZE and be a multiple of WARPSIZE
    // in the case that BN < WAPRSIZE (which can happen with small sequence
    // length), we need to instead put a lane guard so we don't get cross row
    // warp operation overlaps
    compute_T rowMax = tile[innerTileRow * BN + innerTileCol];
    int lane = threadIdx.x % warpSize;
    uint lanes = __ballot_sync(0xffffffff, lane < BN);
    for (int offset = BN >> 1; offset > 0; offset >>= 1) {
      rowMax = max(__shfl_down_sync(lanes, rowMax, offset), rowMax);
    }
    compute_T old_max = rowMaxes[innerTileRow];
    compute_T new_max = max(old_max, rowMax);
    new_max = __shfl_sync(0xffffffff, new_max, 0);
    compute_T sum = expf(tile[innerTileRow * BN + innerTileCol] - new_max);
    for (int offset = BN >> 1; offset > 0; offset >>= 1) {
      sum += __shfl_down_sync(lanes, sum, offset);
    }
    // at this point, we have the sum but we now need to perform the PV
    // load in V_s
    compute_T acc = 0;
    for (int inner = 0; inner < BN; ++inner) {
      acc += expf(tile[blockRow * BN + inner] - new_max) *
             V_s[inner * BD + blockCol];
    }
    O_s[blockRow * BD + blockCol] =
        expf(old_max - new_max) * O_s[blockRow * BD + blockCol] + acc;
    // lane 0 has the sum, we use power trick now
    // only one thread per row updates this
    if (innerTileCol == 0) {
      rowMaxes[innerTileRow] = new_max;
      rowDenoms[innerTileRow] =
          rowDenoms[innerTileRow] * expf(old_max - new_max) + sum;
    }
    __syncthreads();
  }
  // write O to the output
  int oRow = blockIdx.y * BN + blockRow;
  int oCol = blockIdx.x * BD + blockCol;
  if (oRow < N && oCol < D) {
    O[blockRow * D + blockCol] =
        from_compute<T>(O_s[blockRow * BD + blockCol] / rowDenoms[blockRow]);
    if (blockCol == 0) {
      // further write the lses
      lse[blockRow] = rowMaxes[blockRow] + logf(rowDenoms[blockRow]);
    }
  }
}

template <typename T>
void attention(T *Q, T *K, T *V, T *O, float *lse, std::string type, size_t B,
               size_t H, size_t N, size_t D, cudaStream_t stream,
               bool use_wmma) {

  // notes: to make sure memory is coalesced
  // to ensure correct warp shuffles, BN % 32 == 0, BN >= 32
  // assume square thread blocks (32, 32) = 1024 num_threads, with BN, BD =
  // 32, 32
  int BN = std::min(N, (size_t)32);
  int BD = BN;
  dim3 block(BN * BN);
  dim3 grid((D + BD - 1) / BD, (N + BN - 1) / BN, B * H);
  size_t sMemSize = (2 * BN + 4 * BN * BD + BN * BN) * sizeof(compute_t_t<T>);
  const float scale_factor = 1.0f / sqrtf(D);
  if (use_wmma &&
      std::is_same<T,
                   __nv_bfloat16>::value) { // we can only use_wmma if bfloat16
    BN = std::min(
        N,
        (size_t)128); // larger size for less blocks, since we can use wmma now
    BD = std::min(D, (size_t)128);
    dim3 block(128); // 4 warps
    dim3 grid((D + BD - 1) / BD, (N + BN - 1) / BN, B * H);
    size_t sMemSize =
        (2 * BN + 4 * BN * BD + 2 * BN * BN) * sizeof(compute_t_t<T>);
    assert(sizeof(compute_t_t<T>) * BD % 16 ==
           0); // to ensure vectorized 128-bit loads
    // wmma_flash_attn<T, 8, 32, 16><<<grid, block, sMemSize, stream>>>(
    //     Q, K, V, O, lse, BN, BD, N, D, scale_factor);
    CUDA_CHECK(cudaGetLastError());
  } else {
    masked_flash_attention<T><<<grid, block, sMemSize, stream>>>(
        Q, K, V, O, lse, BN, BD, N, D, scale_factor);
  }
}

/*
  lse is of shape (B, H, N)
  Q, K, V are going to be 4D tensors with shape (batch_size, num_heads,
  seq_len, head_dim)
*/
void attention(Tensor &Q, Tensor &K, Tensor &V, Tensor &O, Tensor &lse,
               std::string type, cudaStream_t stream, bool use_wmma) {
  // couple of asserts
  assert(Q.device >= 0 && K.device >= 0 && V.device >= 0 && O.device >= 0);
  // check shapes
  assert(Q.ndim == K.ndim && K.ndim == V.ndim && V.ndim == O.ndim);
  assert(Q.ndim == 4);
  assert(Q.shape == K.shape && K.shape == V.shape && V.shape == O.shape);
  size_t B = Q.shape[0];
  size_t H = Q.shape[1];
  size_t N = Q.shape[2];
  size_t D = Q.shape[3];

  TensorDType dtype = Q.dtype;
  if (dtype == TensorDType::FP32) {
    attention<float>(Q.get_data<float>(), K.get_data<float>(),
                     V.get_data<float>(), O.get_data<float>(),
                     lse.get_data<float>(), type, B, H, N, D, stream, use_wmma);
  } else if (dtype == TensorDType::BF16) {
    printf("Bfloat branch called \n");
    attention<__nv_bfloat16>(
        Q.get_data<__nv_bfloat16>(), K.get_data<__nv_bfloat16>(),
        V.get_data<__nv_bfloat16>(), O.get_data<__nv_bfloat16>(),
        lse.get_data<float>(), type, B, H, N, D, stream, use_wmma);
  } else {
    assert(false);
  }
}
