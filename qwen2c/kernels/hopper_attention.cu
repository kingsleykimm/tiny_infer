#include "kernel.h"
#include <cuda.h>
#include <cuda/barrier>
#include <cuda_runtime.h>
#include <mma.h>
#include <type_traits>

/*
asm volatile type references:
r - 32-bit register
l - 64-bit register
f - float register
d - double register
= prefix - output operand (write-only)
+ prefix - input/output operand (read-write)
m - memory operand
n - immediate constant

syntax of ptx instructions are: asm volatile ("instruction" : outputs : inputs :
clobbers)
*/

// writing a H100 native flash attention kernel
// some of the inline ptx methods were based off of
// https://github.com/pranjalssh/fast.cu/blob/main/examples/matmul/matmul_11.cuh

__device__ static inline uint64_t matrix_descriptor_encode(uint64_t x) {
  return (x & 0x3FFFF) >> 4;
}

// shared memory descriptor is a 64 bit value contained in a register:
template <typename T,
          typename = std::enable_if_t<std::is_same_v<T, __nv_bfloat16> ||
                                      std::is_same_v<T, __half>>>
__device__ uint64_t make_smem_desc(T *ptr) {}

// WMMA_M = 64, WMMA_N = 16, warpGroupSize = 128 => 64 * 16 / 128 = 8 elemens
// per thread
// only fp16 or bf16 is allowed for K = 16, since the wgmma instruction pulls
// the entire K dimension of each operand in a single transaction, which is
// fixed at 256 bytes / operand per instruction
template <int ScaleD, int ScaleA, int ScaleB, int TransA, int TransB>
__device__ __forceinline__ void wgmma16(float d[1][8], __nv_bfloat16 *sA,
                                        __nv_bfloat16 *sB) {
  uint64_t a_desc = make_smem_desc<__nv_bfloat16>(sA);
  uint64_t b_desc = make_smem_desc<__nv_bfloat16>(sB);
  asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
               "{%0, %1, %2, %3, %4, %5, %6, %7},"
               "%8, %9, %10, %11, %12, %13, %14"
               : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]),
                 "+f"(d[0][4]), "+f"(d[0][5]), "+f"(d[0][6]), "+f"(d[0][7])
               : "l"(a_desc), "l"(b_desc), "n"(ScaleD), "n"(ScaleA),
                 "n"(ScaleB), "n"(TransA), "n"(TransB));
}

// not implemented yet
template <int ScaleD, int ScaleA, int ScaleB, int TransA, int TransB>
__device__ __forceinline__ void wgmma32(float d[2][8], __nv_bfloat16 *sA,
                                        __nv_bfloat16 *sB) {}

__device__ CUtensorMap global_tensor_map;
// only supported types are ones supported by wgmma call
using barrier = cuda::barrier<cuda::thread_scope_block>;
namespace ptx = cuda::ptx;
namespace cde = cuda::device::experimental;
// this only supports bf16 and fp16
template <typename T, int WMMA_M, int WMMA_N, int WMMA_K,
          typename = std::enable_if_t<std::is_same_v<T, __nv_bfloat16> ||
                                      std::is_same_v<T, __half>>>
__global__ void
wmma_flash_attn_bf16_fp16(T *Q, T *K, T *V, T *O, float *lse, int BN, int BD,
                          size_t N, size_t D, float scale_factor,
                          const __grid_constant__ CUtensorMap tensorMapQ,
                          const __grid_constant__ CUtensorMap tensorMapK,
                          const __grid_constant__ CUtensorMap tensorMapV,
                          const __grid_constant__ CUtensorMap tensorMapO) {
  // extern shared mem is always aligned to 16 bytes
  extern __shared__ T sMem[];

  int cRow = blockIdx.y * BN;
  int cCol = blockIdx.x * BD;
  T *Q_s = sMem;                // (BN, BD)
  T *K_s = sMem + BN * BD;      // (BD, BN)
  T *V_s = sMem + 2 * BN * BD;  // (BN, BD)
  T *O_s = sMem + 3 * BN * BD;  // (BN, BD)
  T *tile = sMem + 4 * BN * BD; // (BN, BN)
#pragma nv_diag_suppress static_var_with_dynamic_init
  __shared__ barrier bar;
  if (threadIdx.x == 0) {
    init(&bar, blockDim.x);
    // initializes a memory fence on the shared barrier so that other threads in
    // the CTA can't accidentally acces it
    cde::fence_proxy_async_shared_cta();
  }
  __syncthreads();

  barrier::arrival_token token;
  if (threadIdx.x == 0) { // only first thread initiates TMA
    cde::cp_async_bulk_tensor_2d_global_to_shared(Q_s, tensorMapQ, cRow, cCol,
                                                  bar);
    cde::cp_async_bulk_tensor_2d_global_to_shared(K_s, tensorMapK, cRow, cCol,
                                                  bar);
    cde::cp_async_bulk_tensor_2d_global_to_shared(V_s, tensorMapV, cRow, cCol,
                                                  bar);
    token = cuda::device::barrier_arrive_tx(bar, 1, BN * BD * 3 * sizeof(T));
  } else {
    token = bar.arrive();
  }
  // this usage is different from __syncthreads(), since it also waits on the
  // TMA async copies to finish loading in
  bar.wait(std::move(token));

  for (int m = 0; m < BN; m += WMMA_M) {
    for (int n = 0; n < BN; n += WMMA_N) {
      T *wmma_q = Q_s + m * BD;
      T *wmma_k = K_s + n;
      float d[BN / WMMA_M][BN / WMMA_N] = {0.0f};
      for (int k = 0; k < BD; k += WMMA_K) {
        asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
        asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
                     "%0, %1, %2, 1, 1, 1, 0, 0"
                     : "=r"(d)
                     : "r"(&wmma_q[0])
                     : "r"(&wmma_k[0]))
      }
    }
  }
}

void wmma_attn_bf16(__nv_bfloat16 *Q, __nv_bfloat16 *K, __nv_bfloat16 *V,
                    __nv_bfloat16 *O, float *lse, size_t *shape) {
  size_t B = shape[0];
  size_t H = shape[1];
  size_t N = shape[2];
  size_t D = shape[3];
  uint32_t BN = std::min(N, (size_t)32);
  uint32_t BD = BN;
  dim3 block(BN * BN);
  dim3 grid((D + BD - 1) / BD, (N + BN - 1) / BN, B * H);
  size_t sMemSize = (2 * BN + 4 * BN * BD + BN * BN) * sizeof(__nv_bfloat16);
  const float scale_factor = 1.0f / sqrtf(D);
  // construct tensorMap
  CUtensorMap tensorMapQ;
  CUtensorMap tensorMapK;
  CUtensorMap tensorMapV;
  CUtensorMap tensorMapO;
  constexpr uint32_t rank = 2;
  size_t size[rank] = {D, N};
  size_t stride[rank - 1] = {D * sizeof(__nv_bfloat16)};
  uint32_t box_size[rank]{BD, BN};
  uint32_t elem_stride[rank] = {1, BD};

  auto cuTensorMapEncodeTiled = get_cuTensorMapEncodeTiled_v12000();
  cuTensorMapEncodeTiled(
      &tensorMapQ, CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, rank,
      Q, size, stride, box_size, elem_stride,
      CUtensorMapInterleave::CU_TENSOR_MAP_INTERLEAVE_NONE,
      CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_64B,
      CU_TENSOR_MAP_L2_PROMOTION_NONE,
      CUtensorMapFloatOOBfill::CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  cuTensorMapEncodeTiled(
      &tensorMapK, CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, rank,
      Q, size, stride, box_size, elem_stride,
      CUtensorMapInterleave::CU_TENSOR_MAP_INTERLEAVE_NONE,
      CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_64B,
      CU_TENSOR_MAP_L2_PROMOTION_NONE,
      CUtensorMapFloatOOBfill::CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  cuTensorMapEncodeTiled(
      &tensorMapV, CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, rank,
      Q, size, stride, box_size, elem_stride,
      CUtensorMapInterleave::CU_TENSOR_MAP_INTERLEAVE_NONE,
      CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_64B,
      CU_TENSOR_MAP_L2_PROMOTION_NONE,
      CUtensorMapFloatOOBfill::CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  cuTensorMapEncodeTiled(
      &tensorMapO, CUtensorMapDataType::CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, rank,
      Q, size, stride, box_size, elem_stride,
      CUtensorMapInterleave::CU_TENSOR_MAP_INTERLEAVE_NONE,
      CUtensorMapSwizzle::CU_TENSOR_MAP_SWIZZLE_64B,
      CU_TENSOR_MAP_L2_PROMOTION_NONE,
      CUtensorMapFloatOOBfill::CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}
