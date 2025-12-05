#include "kernel.h"
#include <cuda.h>
#include <cuda/barrier>
#include <cuda_runtime.h>
#include <mma.h>
#include <stdexcept>
#include <type_traits>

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
  NvtxRange range("flash_attention");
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
    if ((sizeof(compute_t_t<T>) * BD) % 16 != 0) {
      throw std::runtime_error(
          "attention.cu: WMMA attention requires 16-byte aligned row strides");
    }
    // wmma_flash_attn<T, 8, 32, 16><<<grid, block, sMemSize, stream>>>(
    //     Q, K, V, O, lse, BN, BD, N, D, scale_factor);
    CUDA_CHECK(cudaGetLastError());
  } else {
    masked_flash_attention<T><<<grid, block, sMemSize, stream>>>(
        Q, K, V, O, lse, BN, BD, N, D, scale_factor);
    CUDA_SYNC_DEBUG();
  }
}

/*
  lse is of shape (B, H, N)
  Q, K, V are going to be 4D tensors with shape (batch_size, num_heads,
  seq_len, head_dim)
*/
void attention(custom::Tensor &Q, custom::Tensor &K, custom::Tensor &V,
               custom::Tensor &O, custom::Tensor &lse, std::string type,
               cudaStream_t stream, bool use_wmma) {
  // couple of asserts
  if (Q.device < 0 || K.device < 0 || V.device < 0 || O.device < 0) {
    throw std::runtime_error("attention.cu: attention expects tensors resident on device");
  }
  // check shapes
  if (!(Q.ndim == K.ndim && K.ndim == V.ndim && V.ndim == O.ndim)) {
    throw std::runtime_error("attention.cu: attention expects matching tensor ranks");
  }
  if (Q.ndim != 4) {
    throw std::runtime_error("attention.cu: attention expects 4D tensors");
  }
  if (!(Q.shape == K.shape && K.shape == V.shape && V.shape == O.shape)) {
    throw std::runtime_error(
        "attention.cu: attention expects Q/K/V/O to share the same shape");
  }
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
    throw std::runtime_error("attention.cu: attention only supports FP32 or BF16 tensors");
  }
}
