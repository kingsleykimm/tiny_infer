#pragma once
#include <cuda/barrier>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <limits>
#include <mma.h>
#include <string>
#include <tiny_infer/utils/dtype.h>
#include <tiny_infer/utils/error.hpp>
#include <tiny_infer/utils/utils.h>

namespace tiny_infer {
namespace kernels {
namespace attention_impl {

template <typename T>
__global__ inline void masked_flash_attention(T *Q, T *K, T *V, T *O, float *lse, int BN, int BD, size_t N, size_t D,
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
  Q += BH_ind * BH_stride;
  O += BH_ind * BH_stride;
  K += BH_ind * BH_stride;
  V += BH_ind * BH_stride;
  lse += BH_ind * N;

  int blockRow = threadIdx.x / BD;
  int blockCol = threadIdx.x % BD;
  if (blockCol == 0) {
    rowMaxes[blockRow] = std::numeric_limits<compute_T>::lowest();
    rowDenoms[blockRow] = 0;
  }
  O_s[blockRow * BD + blockCol] = 0;
  __syncthreads();
  
  int innerTileRow = threadIdx.x / BN;
  int innerTileCol = threadIdx.x % BN;

  int qRow = qGridRowIdx * BN + blockRow;
  Q += qGridRowIdx * BN * D;
  T *Q_row_start = Q;
  T *K_row_start = K;
  T *V_row_start = V;
  O += qGridRowIdx * BN * D + BD * blockIdx.x;
  lse += qGridRowIdx * BN;
  
  for (int kv_tile = 0; kv_tile < N; kv_tile += BN) {
    int kRow = kv_tile + blockRow;
    Q = Q_row_start;
    K = K_row_start + kv_tile * D;
    V = V_row_start + kv_tile * D + BD * blockIdx.x;
    if (innerTileRow < BN && innerTileCol < BN) {
      tile[innerTileRow * BN + innerTileCol] = 0.0f;
    }
    __syncthreads();
    
    for (int i = 0; i < D; i += BD) {
      int qCol = i + blockCol;
      int kCol = i + blockCol;
      compute_T qVal = (qRow < N && qCol < D) ? to_compute<T>(Q[blockRow * D + blockCol]) : 0;
      compute_T kVal = (kRow < N && kCol < D) ? to_compute<T>(K[blockRow * D + blockCol]) : 0;
      Q_s[blockRow * BD + blockCol] = qVal;
      K_s[blockRow * BD + blockCol] = kVal;
      Q += BD;
      K += BD;
      __syncthreads();

      if (qGridRowIdx * BN + innerTileRow < N && kv_tile + innerTileCol < N) {
        if (kv_tile + innerTileCol > qGridRowIdx * BN + innerTileRow) {
          tile[innerTileRow * BN + innerTileCol] = std::numeric_limits<compute_T>::lowest();
        } else {
          for (int outer = 0; outer < BD; ++outer) {
            tile[innerTileRow * BN + innerTileCol] +=
                Q_s[innerTileRow * BD + outer] * K_s[innerTileCol * BD + outer] * scale_factor;
          }
        }
      } else {
        tile[innerTileRow * BN + innerTileCol] = std::numeric_limits<compute_T>::lowest();
      }
      __syncthreads();
    }

    compute_T vVal = (kRow < N && BD * blockIdx.x + blockCol < D) ? to_compute<T>(V[blockRow * D + blockCol]) : 0;
    V_s[blockRow * BD + blockCol] = vVal;
    __syncthreads();
    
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
    
    compute_T acc = 0;
    for (int inner = 0; inner < BN; ++inner) {
      acc += expf(tile[blockRow * BN + inner] - new_max) * V_s[inner * BD + blockCol];
    }
    O_s[blockRow * BD + blockCol] = expf(old_max - new_max) * O_s[blockRow * BD + blockCol] + acc;
    
    if (innerTileCol == 0) {
      rowMaxes[innerTileRow] = new_max;
      rowDenoms[innerTileRow] = rowDenoms[innerTileRow] * expf(old_max - new_max) + sum;
    }
    __syncthreads();
  }
  
  int oRow = blockIdx.y * BN + blockRow;
  int oCol = blockIdx.x * BD + blockCol;
  if (oRow < N && oCol < D) {
    O[blockRow * D + blockCol] = from_compute<T>(O_s[blockRow * BD + blockCol] / rowDenoms[blockRow]);
    if (blockCol == 0) {
      lse[blockRow] = rowMaxes[blockRow] + logf(rowDenoms[blockRow]);
    }
  }
}

template <typename T>
inline void attention_impl(T *Q, T *K, T *V, T *O, float *lse, std::string type, size_t B, size_t H, size_t N, size_t D,
                           cudaStream_t stream, bool use_wmma) {
  NvtxRange range("flash_attention");
  int BN = std::min(N, (size_t)32);
  int BD = BN;
  dim3 block(BN * BN);
  dim3 grid((D + BD - 1) / BD, (N + BN - 1) / BN, B * H);
  size_t sMemSize = (2 * BN + 4 * BN * BD + BN * BN) * sizeof(compute_t_t<T>);
  const float scale_factor = 1.0f / sqrtf(D);
  
  if (use_wmma && std::is_same<T, __nv_bfloat16>::value) {
    BN = std::min(N, (size_t)128);
    BD = std::min(D, (size_t)128);
    dim3 block(128);
    dim3 grid((D + BD - 1) / BD, (N + BN - 1) / BN, B * H);
    HOST_ASSERT((sizeof(compute_t_t<T>) * BD) % 16 == 0,
                "attention.cu: WMMA attention requires 16-byte aligned row strides");
    CUDA_CHECK(cudaGetLastError());
  } else {
    masked_flash_attention<T><<<grid, block, sMemSize, stream>>>(Q, K, V, O, lse, BN, BD, N, D, scale_factor);
    CUDA_SYNC_DEBUG();
  }
}

inline void attention(at::Tensor &Q, at::Tensor &K, at::Tensor &V, at::Tensor &O, at::Tensor &lse,
               std::string type, cudaStream_t stream, bool use_wmma) {
  HOST_ASSERT(to_int_device(Q) >= 0 && to_int_device(K) >= 0 && to_int_device(V) >= 0 && to_int_device(O) >= 0,
              "attention.cu: attention expects tensors resident on device");
  HOST_ASSERT(Q.dim() == K.dim() && K.dim() == V.dim() && V.dim() == O.dim(),
              "attention.cu: attention expects matching tensor ranks");
  HOST_ASSERT(Q.dim() == 4, "attention.cu: attention expects 4D tensors");
  for (int i = 0; i < 4; ++i) {
    HOST_ASSERT(Q.size(i) == K.size(i) && K.size(i) == V.size(i) && V.size(i) == O.size(i),
                "attention.cu: attention expects Q/K/V/O to share the same shape");
  }
  size_t B = Q.size(0);
  size_t H = Q.size(1);
  size_t N = Q.size(2);
  size_t D = Q.size(3);

  c10::ScalarType dtype = dtype_of(Q);
  if (dtype == c10::ScalarType::Float) {
    attention_impl<float>(Q.data_ptr<float>(), K.data_ptr<float>(), V.data_ptr<float>(), O.data_ptr<float>(),
                          lse.data_ptr<float>(), type, B, H, N, D, stream, use_wmma);
  } else if (dtype == c10::ScalarType::BFloat16) {
    attention_impl<__nv_bfloat16>(Q.data_ptr<__nv_bfloat16>(), K.data_ptr<__nv_bfloat16>(), V.data_ptr<__nv_bfloat16>(),
                                  O.data_ptr<__nv_bfloat16>(), lse.data_ptr<float>(), type, B, H, N, D, stream, use_wmma);
  } else {
    HOST_ERROR("attention.cu: attention only supports FP32 or BF16 tensors");
  }
}

}  // namespace attention_impl
}  // namespace kernels
}  // namespace tiny_infer
