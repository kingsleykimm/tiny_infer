// #ifndef WGMMA_H
// #define WGMMA_H
// #include <tiny_infer/utils/cuda_common.h>
// #include "cute/arch/cluster_sm90.hpp"
// #include "cute/arch/copy.hpp"
// #include "cute/arch/copy_sm80.hpp"
// #include "cute/arch/copy_sm90_tma.hpp"
// #include "cute/arch/mma.hpp"
// #include "cute/arch/mma_sm90_gmma.hpp"
// #include "cute/atom/mma_traits.hpp"
// #include "cute/atom/mma_traits_sm90_gmma.hpp"
// #include "cute/config.hpp"
// #include "cute/layout.hpp"
// #include "cute/pointer.hpp"
// #include "cute/tensor_impl.hpp"
// #include "cute/util/debug.hpp"
// #include "cutlass/arch/barrier.h"
// #include "cutlass/arch/mma_sm90.h"
// #include "cutlass/cluster_launch.hpp"
// #include "cutlass/cutlass.h"
// #include "cutlass/pipeline/sm90_pipeline.hpp"

// #include <cuda.h>
// #include <cuda/barrier>
// #include <cuda_runtime.h>
// #include <cute/arch/mma_sm90.hpp>
// #include <cute/atom/copy_traits_sm90_tma.hpp>
// #include <cute/atom/mma_traits_sm90.hpp>
// #include <cute/int_tuple.hpp>
// #include <cute/tensor.hpp>
// using namespace cute;
// // sgemm_1
// template <class ProblemShape, class CtaTiler, class TA, class AStride,
//           class ASmemLayout, class AThreadLayout, class TB, class BStride,
//           class BSmemLayout, class BThreadLayout, class TC, class CStride,
//           class CThreadLayout, class Alpha, class Beta>
// __global__ static __launch_bounds__(decltype(size(
//     CThreadLayout{}))::value) void sgemm1(ProblemShape shape_MNK,
//                                           CtaTiler cta_tiler, TA const *A,
//                                           AStride dA, ASmemLayout sA_layout,
//                                           AThreadLayout tA, TB const *B,
//                                           BStride dB, BSmemLayout sB_layout,
//                                           BThreadLayout tB, TC *C, CStride
//                                           dC, CThreadLayout tC, Alpha alpha,
//                                           Beta beta) {

//   static_assert(is_static<ASmemLayout>::value);
//   static_assert(is_static<BSmemLayout>::value);
//   static_assert(is_static<AThreadLayout>::value);
//   static_assert(is_static<BThreadLayout>::value);
//   static_assert(is_static<CThreadLayout>::value);

//   CUTE_STATIC_ASSERT_V(rank(shape_MNK) == Int<3>{});

//   CUTE_STATIC_ASSERT_V(congruent(select<0, 2>(shape_MNK), dA));
//   CUTE_STATIC_ASSERT_V(congruent(select<1, 2>(shape_MNK), dB));
//   CUTE_STATIC_ASSERT_V(congruent(select<0, 1>(shape_MNK), dC));

//   CUTE_STATIC_ASSERT_V(size<0>(ASmemLayout{}) == size<0>(cta_tiler));
//   CUTE_STATIC_ASSERT_V(size<1>(ASmemLayout{}) == size<2>(cta_tiler));
//   CUTE_STATIC_ASSERT_V(size<0>(BSmemLayout{}) == size<1>(cta_tiler));
//   CUTE_STATIC_ASSERT_V(size<1>(BSmemLayout{}) == size<2>(cta_tiler));

//   CUTE_STATIC_ASSERT_V(size(tA) == size(tB));
//   CUTE_STATIC_ASSERT_V(size(tC) == size(tB));
//   // thread layout tiling conditions
//   CUTE_STATIC_ASSERT_V(size<0>(cta_tiler) % size<0>(tA) == Int<0>{});
//   CUTE_STATIC_ASSERT_V(size<2>(cta_tiler) % size<1>(tA) == Int<0>{});
//   CUTE_STATIC_ASSERT_V(size<1>(cta_tiler) % size<0>(tB) == Int<0>{});
//   CUTE_STATIC_ASSERT_V(size<2>(cta_tiler) % size<1>(tB) == Int<0>{});
//   CUTE_STATIC_ASSERT_V(size<0>(cta_tiler) % size<0>(tC) == Int<0>{});
//   CUTE_STATIC_ASSERT_V(size<0>(cta_tiler) % size<1>(tC) == Int<0>{});

//   cute::Tensor mA =
//       make_tensor<TA>(make_gmem_ptr(A), select<0, 2>(shape_MNK), dA);
//   cute::Tensor mB =
//       make_tensor<TB>(make_gmem_ptr(B), select<1, 2>(shape_MNK), dB);
//   cute::Tensor mC =
//       make_tensor<TC>(make_gmem_ptr(C), select<0, 1>(shape_MNK), dC);

//   // note matrix B is treated as (N, K) (column-major) instead of (K, N),
//   // because it's easier to walk the inner product axis A is (M, K), B is (N,
//   // K), and C is (M, N)

//   // In CuTe, majorness is slightly different - M-major means that the stride
//   of
//   // the M axis is 1. So CuBLAS NT means A is M-major, and B is N-Major,
//   // equivalent to the outer product interpretation of matmul, while TN means
//   // that A is K-Major and B is K-major, equivalent to the inner product
//   // interpretation
//   // underscore here is used to walk the entire K axis
//   auto cta_coord = make_coord(blockIdx.x, blockIdx.y, _);
//   // cta_tiler for the cta's current tile to get out of tensor, complemented
//   by
//   // the coordinates. Then use the Step as a filter on which coords to use

//   // local_tile performs a zipped divide using cta_tiler, so that the coords
//   are
//   // (TILE_M, TILE_K), (REST_M, REST_K) and then indexes by the cta_coord
//   cute::Tensor gA =
//       local_tile(mA, cta_tiler, cta_coord, cute::Step<_1, X, _1>{});
//   cute::Tensor gB =
//       local_tile(mB, cta_tiler, cta_coord, cute::Step<X, _1, _1>{});
//   cute::Tensor gC =
//       local_tile(mC, cta_tiler, cta_coord, cute::Step<_1, _1, X>{});

//   __shared__ TA sMemA[cosize_v<ASmemLayout>];
//   __shared__ TB sMemB[cosize_v<BSmemLayout>];
//   cute::Tensor sA = make_tensor<TA>(make_smem_ptr(sMemA), sA_layout);
//   cute::Tensor sB = make_tensor<TB>(make_smem_ptr(sMemB), sB_layout);

//   // local_partition now performs another zipped_divide but indexes into the
//   // tile mode rather than the rest-mode, since we are now looking into the
//   tile
//   // for the threads
//   // so in this case we performed a zipped_divide into gA with tA and then
//   use
//   // threadIdx.x to get a value from each of the tiles
//   cute::Tensor tAgA = local_partition(gA, tA, threadIdx.x); // (thr_m, K)
//   cute::Tensor tBgB = local_partition(gB, tB, threadIdx.x);
//   cute::Tensor tAsA = local_partition(sA, tA, threadIdx.x);
//   cute::Tensor tBsB = local_partition(sB, tB, threadIdx.x);
//   // tC has shape (thrM, thrN), so we want to just get the entire K dim
//   // interpretation - with shape (BLK_M, BLK_K), tile using tC, but only on
//   the
//   // (ThrM) level - keep all of K. so take rows of the (M, K) matrix, and in
//   // each of these tiles take out one thread, so the overall shape is (THR_N,
//   // BLK_K)
//   cute::Tensor tCsA = local_partition(sA, tC, threadIdx.x, Step<_1, X>{});
//   cute::Tensor tCsB = local_partition(sB, tC, threadIdx.x, Step<_1, X>{});
//   cute::Tensor tCgC = local_partition(gC, tC, threadIdx.x, Step<_1, _1>{});

//   cute::Tensor tCrC = make_tensor_like(tCgC);

//   // ensure tensors are logically consistent

//   auto K_TILE_MAX = size<2>(tAgA);
//   for (int k_tile = 0; k_tile < K_TILE_MAX; ++k_tile) {
//     cute::copy(tAgA(_, _, k_tile), tAsA);
//     cute::copy(tBgB(_, _, k_tile), tBsB);

//     cute::cp_async_fence();
//     cute::cp_async_wait<0>();
//     __syncthreads();

//     gemm(tAsA, tBsB, tCrC);
//     __syncthreads();
//   }

//   cute::axpby(alpha, tCrC, beta, tCgC);
// }

// template <class ProblemShape, class CtaTiler, class TA, class AStride,
//           class ASmemLayout, class TiledCopyA, class TB, class BStride,
//           class BSmemLayout, class TiledCopyB, class TC, class CStride,
//           class CThreadLayout, class Alpha, class Beta, class TiledMMA>
// __global__ static __launch_bounds__(decltype(size(
//     CThreadLayout{}))::value) void sgemm2(ProblemShape shape_MNK,
//                                           CtaTiler cta_tiler, TA const *A,
//                                           AStride dA, ASmemLayout sA_layout,
//                                           TiledCopyA tA, TB const *B,
//                                           BStride dB, BSmemLayout sB_layout,
//                                           TiledCopyB tB, TC *C, CStride dC,
//                                           CThreadLayout tC, Alpha alpha,
//                                           Beta beta, TiledMMA mma) {

//   static_assert(is_static<ASmemLayout>::value);
//   static_assert(is_static<BSmemLayout>::value);
//   static_assert(is_static<TiledCopyA>::value);
//   static_assert(is_static<TiledCopyB>::value);
//   static_assert(is_static<CThreadLayout>::value);

//   CUTE_STATIC_ASSERT_V(rank(shape_MNK) == Int<3>{});

//   CUTE_STATIC_ASSERT_V(congruent(select<0, 2>(shape_MNK), dA));
//   CUTE_STATIC_ASSERT_V(congruent(select<1, 2>(shape_MNK), dB));
//   CUTE_STATIC_ASSERT_V(congruent(select<0, 1>(shape_MNK), dC));

//   CUTE_STATIC_ASSERT_V(size<0>(ASmemLayout{}) == size<0>(cta_tiler));
//   CUTE_STATIC_ASSERT_V(size<1>(ASmemLayout{}) == size<2>(cta_tiler));
//   CUTE_STATIC_ASSERT_V(size<0>(BSmemLayout{}) == size<1>(cta_tiler));
//   CUTE_STATIC_ASSERT_V(size<1>(BSmemLayout{}) == size<2>(cta_tiler));

//   CUTE_STATIC_ASSERT_V(size(tA) == size(tB));
//   CUTE_STATIC_ASSERT_V(size(tC) == size(tB));
//   // thread layout tiling conditions
//   //   CUTE_STATIC_ASSERT_V(size<0>(cta_tiler) % size<0>(tA) == Int<0>{});
//   //   CUTE_STATIC_ASSERT_V(size<2>(cta_tiler) % size<1>(tA) == Int<0>{});
//   //   CUTE_STATIC_ASSERT_V(size<1>(cta_tiler) % size<0>(tB) == Int<0>{});
//   //   CUTE_STATIC_ASSERT_V(size<2>(cta_tiler) % size<1>(tB) == Int<0>{});
//   //   CUTE_STATIC_ASSERT_V(size<0>(cta_tiler) % size<0>(tC) == Int<0>{});
//   //   CUTE_STATIC_ASSERT_V(size<0>(cta_tiler) % size<1>(tC) == Int<0>{});

//   cute::Tensor mA = make_tensor(make_gmem_ptr(A), select<0, 2>(shape_MNK),
//   dA); cute::Tensor mB = make_tensor(make_gmem_ptr(B), select<1,
//   2>(shape_MNK), dB); cute::Tensor mC = make_tensor(make_gmem_ptr(C),
//   select<0, 1>(shape_MNK), dC);

//   // note matrix B is treated as (N, K) (column-major) instead of (K, N),
//   // because it's easier to walk the inner product axis A is (M, K), B is (N,
//   // K), and C is (M, N)

//   // In CuTe, majorness is slightly different - M-major means that the stride
//   of
//   // the M axis is 1. So CuBLAS NT means A is M-major, and B is N-Major,
//   // equivalent to the outer product interpretation of matmul, while TN means
//   // that A is K-Major and B is K-major, equivalent to the inner product
//   // interpretation
//   // underscore here is used to walk the entire K axis
//   auto cta_coord = make_coord(blockIdx.x, blockIdx.y, _);
//   // cta_tiler for the cta's current tile to get out of tensor, complemented
//   by
//   // the coordinates. Then use the Step as a filter on which coords to use

//   // local_tile performs a zipped divide using cta_tiler, so that the coords
//   are
//   // (TILE_M, TILE_K), (REST_M, REST_K) and then indexes by the cta_coord
//   cute::Tensor gA =
//       local_tile(mA, cta_tiler, cta_coord, cute::Step<_1, X, _1>{});
//   cute::Tensor gB =
//       local_tile(mB, cta_tiler, cta_coord, cute::Step<X, _1, _1>{});
//   cute::Tensor gC =
//       local_tile(mC, cta_tiler, cta_coord, cute::Step<_1, _1, X>{});

//   __shared__ TA sMemA[cosize_v<ASmemLayout>];
//   __shared__ TB sMemB[cosize_v<BSmemLayout>];
//   cute::Tensor sA = make_tensor(make_smem_ptr(sMemA), sA_layout);
//   cute::Tensor sB = make_tensor(make_smem_ptr(sMemB), sB_layout);

//   // local_partition now performs another zipped_divide but indexes into the
//   // tile mode rather than the rest-mode, since we are now looking into the
//   tile
//   // for the threads
//   // so in this case we performed a zipped_divide into gA with tA and then
//   use
//   // threadIdx.x to get a value from each of the tiles

//   ThrCopy thr_copy_a = tA.get_slice(threadIdx.x);
//   cute::Tensor tAgA = thr_copy_a.partition_S(gA);
//   cute::Tensor tAsA = thr_copy_a.partition_D(sA);
//   cute::Tensor tArA = make_fragment_like(tAsA);

//   ThrCopy thr_copy_b = tB.get_slice(threadIdx.x);
//   cute::Tensor tBgB = thr_copy_b.partition_S(gB);
//   cute::Tensor tBsB = thr_copy_b.partition_D(sB);
//   cute::Tensor tBrB = make_fragment_like(tBsB);
//   // tC has shape (thrM, thrN), so we want to just get the entire K dim
//   // interpretation - with shape (BLK_M, BLK_K), tile using tC, but only on
//   the
//   // (ThrM) level - keep all of K. so take rows of the (M, K) matrix, and in
//   // each of these tiles take out one thread, so the overall shape is (THR_N,
//   // BLK_K)
//   //   cute::Tensor tCsA = local_partition(sA, tC, threadIdx.x, Step<_1,
//   X>{});
//   //   cute::Tensor tCsB = local_partition(sB, tC, threadIdx.x, Step<_1,
//   X>{});
//   //   cute::Tensor tCgC = local_partition(gC, tC, threadIdx.x, Step<_1,
//   _1>{});

//   //   cute::Tensor tCrC = make_tensor_like(tCgC);

//   ThrMMA thr_mma = mma.get_slice(threadIdx.x);
//   cute::Tensor tCsA = thr_mma.partition_A(sA);
//   cute::Tensor tCsB = thr_mma.partition_B(sB);
//   cute::Tensor tCgC = thr_mma.partition_C(gC);

//   cute::Tensor tCrC = thr_mma.make_fragment_C(tCgC);
//   clear(tCrC);

//   // ensure tensors are logically consistent

//   auto K_TILE_MAX = size<2>(gA);

//   // performing pipelined copies that go global -> register -> shared memory
//   // per iteration we perform the register -> shared memory, where the
//   register
//   // holds the previous iteration's copies

//   // fill in register memory for first load
//   cute::copy(tA, tAgA(_, _, _, 0), tArA);
//   cute::copy(tB, tBgB(_, _, _, 0), tBrB);

//   for (int k_tile = 0; k_tile < K_TILE_MAX; ++k_tile) {
//     // rmem holds next stage of smem
//     __syncthreads();
//     cute::copy(tArA, tAsA);
//     cute::copy(tBrB, tBsB);
//     __syncthreads();

//     int k_tile_next = (k_tile + 1 < K_TILE_MAX) ? k_tile + 1 : k_tile;
//     cute::copy(tA, tAgA(_, _, _, k_tile_next),
//                tArA); // tAgA is of shape (CPY_SIZE, CPY_M, CPY_K, K)
//     cute::copy(tB, tBgB(_, _, _, k_tile_next), tBrB);
//     cute::gemm(mma, tCsA, tCsB,
//                tCrC); // if the shared memory grid is filled this will work
//   }

//   cute::axpby(alpha, tCrC, beta, tCgC);
// }

// template <class ProblemShape, class CtaTiler, class TA, class AStride,
//           class ASmemLayout, class TiledCopyA, class TB, class BStride,
//           class BSmemLayout, class TiledCopyB, class TC, class CStride,
//           class CSmemLayout, class TiledMMA, class Alpha, class Beta>
// __global__ static __launch_bounds__(decltype(size(
//     TiledMMA{}))::value) void sgemm_70(ProblemShape shape_MNK,
//                                        CtaTiler cta_tiler, const TA *A,
//                                        AStride dA, ASmemLayout sA_layout,
//                                        TiledCopyA copy_a, const TB *B,
//                                        BStride dB, BSmemLayout sB_layout,
//                                        TiledCopyB copy_b, TC *C, CStride dC,
//                                        CSmemLayout sC_layout, Alpha alpha,
//                                        Beta beta, TiledMMA mma) {

//   CUTE_STATIC_ASSERT_V(rank(shape_MNK) == Int<3>{}); // (M, N, K)
//   CUTE_STATIC_ASSERT_V(rank(cta_tiler) == Int<3>{}); // (BLK_M, BLK_N, BLK_K)

//   CUTE_STATIC_ASSERT_V(size(copy_a) == size(mma)); // NumThreads
//   CUTE_STATIC_ASSERT_V(size(copy_b) == size(mma)); // NumThreads

//   static_assert(is_static<ASmemLayout>::value);
//   static_assert(is_static<BSmemLayout>::value);
//   static_assert(is_static<CSmemLayout>::value);

//   CUTE_STATIC_ASSERT_V(size<0>(ASmemLayout{}) == size<0>(cta_tiler)); //
//   BLK_M CUTE_STATIC_ASSERT_V(size<0>(CSmemLayout{}) == size<0>(cta_tiler));
//   // BLK_M CUTE_STATIC_ASSERT_V(size<0>(BSmemLayout{}) ==
//   size<1>(cta_tiler)); // BLK_N CUTE_STATIC_ASSERT_V(size<1>(CSmemLayout{})
//   == size<1>(cta_tiler)); // BLK_N
//   CUTE_STATIC_ASSERT_V(size<1>(ASmemLayout{}) == size<2>(cta_tiler)); //
//   BLK_K CUTE_STATIC_ASSERT_V(size<1>(BSmemLayout{}) == size<2>(cta_tiler));
//   // BLK_K

//   CUTE_STATIC_ASSERT_V(
//       congruent(select<0, 2>(shape_MNK), dA)); // dA strides for shape MK
//   CUTE_STATIC_ASSERT_V(
//       congruent(select<1, 2>(shape_MNK), dB)); // dB strides for shape NK
//   CUTE_STATIC_ASSERT_V(
//       congruent(select<0, 1>(shape_MNK), dC)); // dC strides for shape MN
//   // make global reference tensors
//   cute::Tensor mA = make_tensor(make_gmem_ptr(A), select<0, 2>(shape_MNK),
//   dA); cute::Tensor mB = make_tensor(make_gmem_ptr(B), select<1,
//   2>(shape_MNK), dB); cute::Tensor mC = make_tensor(make_gmem_ptr(C),
//   select<0, 1>(shape_MNK), dC);

//   // full global tensors => local CTA tile
//   auto cta_coord = make_coord(blockIdx.x, blockIdx.y, _);
//   cute::Tensor gA =
//       local_tile(mA, cta_tiler, cta_coord,
//                  Step<_1, X, _1>{}); // shape (BM, BK, k), because zd gives
//                                      // (TILE_M, TILE_N, REST_M, REST_N)
//   cute::Tensor gB = local_tile(mB, cta_tiler, cta_coord, Step<X, _1, _1>{});
//   cute::Tensor gC = local_tile(mC, cta_tiler, cta_coord, Step<_1, _1, X>{});

//   // now out of the gA, we need to make the shared memory portions

//   __shared__ TA sMemA[cosize_v<ASmemLayout>];
//   __shared__ TB sMemB[cosize_v<BSmemLayout>];
//   __shared__ TC sMemC[cosize_v<CSmemLayout>];

//   cute::Tensor sA = make_tensor(make_smem_ptr(sMemA), sA_layout);
//   cute::Tensor sB = make_tensor(make_smem_ptr(sMemB), sB_layout);
//   cute::Tensor sC = make_tensor(make_smem_ptr(sMemC), sC_layout);

//   // naively we can use a local partition with threadIdx and threadLayout to
//   get
//   // tAsA, but now we can use copy atoms

//   ThrCopy thr_a = copy_a.get_slice(threadIdx.x);
//   cute::Tensor tAgA = thr_a.partition_S(gA);    // shape (CPY, CPY_M, CPY_K,
//   K) cute::Tensor tAsA = thr_a.partition_D(sA);    // (CPY, CPY_M, CPY_K)
//   cute::Tensor tArA = make_fragment_like(tAsA); // (CPY, CPY_M, CPY_K)

//   ThrCopy thr_b = copy_b.get_slice(threadIdx.x);
//   cute::Tensor tBgB = thr_b.partition_S(gB); // (CPY, CPY_N, CPK_K, K)
//   cute::Tensor tBsB = thr_b.partition_D(sB); // (CPY, CPY_N, CPY_K)
//   cute::Tensor tBrB = make_fragment_like(tBsB);

//   cute::copy(copy_a, tAgA(_, _, _, 0), tArA);
//   cute::copy(copy_b, tBgB(_, _, _, 0), tBrB);

//   ThrMMA mma_c = mma.get_slice(threadIdx.x);
//   cute::Tensor tCsA = mma_c.partition_A(sA); // (MMA, MMA_M, MMA_K)
//   cute::Tensor tCsB = mma_c.partition_B(sB); // (MMA, MMA_N, MMA_K)
//   cute::Tensor tCsC = mma_c.partition_C(gC); // (MMA, MMA_M, MMA_N)
//   cute::Tensor tCrA =
//       mma_c.make_fragment_A(tCsA); // threads for C holding register values
//       of A
//   cute::Tensor tCrB = mma_c.make_fragment_B(tCsB); // (MMA, MMA_N, MMA_K)
//   cute::Tensor tCrC = mma_c.make_fragment_C(tCsC);

//   clear(tCrC);
//   // the register copies are going to be important for explicit pipelining
//   // so we fill in the register copies before the first iteration

//   // copy registers to shared and begin pipelining loop
//   copy(tArA, tAsA);
//   copy(tBrB, tBsB);
//   __syncthreads();

//   auto K_TILE_MAX = size<3>(tAgA);
//   auto K_BLOCK_MAX = size<2>(tCsA);

//   // for k_block = 0
//   copy(tCsA(_, _, 0), tCrA);
//   copy(tCsB(_, _, 0), tCrB);

//   // in the outer loop, we begin the next copy from global -> registers
//   CUTE_NO_UNROLL
//   for (int k_tile = 0; k_tile < K_TILE_MAX;
//        ++k_tile) { // splits across the first level k dimension
//     // in the inner loop, we copy previously loaded registers from (tXrX)
//     into
//     // (tXsX), the shared memory tiles. Once they are inside shared memory,
//     they
//     // can be distributed to the registers used by the mma tile, then the mma
//     // tile can
//     CUTE_UNROLL
//     for (int k_block = 0; k_block < K_BLOCK_MAX;
//          ++k_block) { // splits across the second level k dimension
//          (tiled_MMA)

//       if (k_block == K_BLOCK_MAX - 1) {
//         // on the last iteration, copy the next iteration of register memory
//         // into shared memory, so we during the block loop we c an keep on
//         using
//         // the shared memory
//         __syncthreads();
//         copy(tArA, tAsA);
//         copy(tBrB, tBsB);
//         __syncthreads();
//       }
//       int k_block_next = (k_block + 1) % K_BLOCK_MAX;
//       copy(tCsA(_, _, k_block_next), tCrA(_, _, k_block_next));
//       copy(tCsB(_, _, k_block_next), tCrB(_, _, k_block_next));

//       if (k_block == 0) {
//         // if on the last index of a block, we copy the register -> shared
//         // memory, we need to update the registers immediately after from
//         global
//         // memory
//         int k_tile_next = (k_tile + 1 < K_TILE_MAX) ? k_tile + 1 : k_tile;
//         copy(copy_a, tAgA(_, _, _, k_tile_next), tArA);
//         copy(copy_b, tBgB(_, _, _, k_tile_next), tBrB);
//       }
//       cute::gemm(mma, tCrA(_, _, k_block), tCrB(_, _, k_block), tCrC);
//     }
//   }
// }

// template <class ProblemShape, class CtaTiler, class TA, class StrideA,
//           class ASmemLayout, class TB, class StrideB, class BSmemLayout,
//           class TC, class StrideC, class TiledCopyA, class TiledCopyB,
//           class TiledMMA, class Alpha, class Beta>
// __global__ static __launch_bounds__(decltype(size(
//     TiledMMA{}))::value) void sgemm_80(ProblemShape shape_MNK,
//                                        CtaTiler cta_tiler, const TA *A,
//                                        StrideA dA, ASmemLayout sA_layout,
//                                        const TB *B, StrideB dB,
//                                        BSmemLayout sB_layout, const TC *C,
//                                        StrideC dC, TiledCopyA copy_a,
//                                        TiledCopyB copy_b, TiledMMA mma,
//                                        Alpha alpha, Beta beta) {
//   // sm80 make pipelining even more explicit with cp_async_fences() as well
//   // ex: sA is now of shape (BM, BK, BP), where BP is the number of possible
//   // pipeline stages. the strategy is to initialize loads into all but the
//   last
//   // pipeline stage, and then begin the gemm loop, so that we can overlap
//   loads
//   // from (g -> s) with inner block loop loads from (s -> r) alongside the
//   gemm
//   // computations in the r block. we keep the last pipeline slot open, and in
//   // general keep one always open in order for this to be the shared memory
//   slot
//   // where writes occur
//   cute::Tensor mA = make_tensor(make_gmem_ptr(A), select<0, 2>(shape_MNK),
//   dA); cute::Tensor mB = make_tensor(make_gmem_ptr(B), select<1,
//   2>(shape_MNK), dB); cute::Tensor mC = make_tensor(make_gmem_ptr(C),
//   select<0, 1>(shape_MNK), dC);

//   auto cta_coord = make_coord(blockIdx.x, blockIdx.y, _); // (m, n, k)
//   cute::Tensor gA = local_tile(mA, cta_tiler, cta_coord,
//                                Step<_1, X, _1>{}); // (BM, BN, k) of global
//   cute::Tensor gB = local_tile(mB, cta_tiler, cta_coord, Step<X, _1, _1>{});
//   cute::Tensor gC = local_tile(mC, cta_tiler, cta_coord, Step<_1, _1, X>{});

//   __shared__ TA sMemA[cosize_v<ASmemLayout>];
//   __shared__ TB sMemB[cosize_v<BSmemLayout>];

//   cute::Tensor sA =
//       make_tensor(make_smem_ptr(sMemA), sA_layout); // shape (BM, BK, BP)
//   cute::Tensor sB = make_tensor(make_smem_ptr(sMemB), sB_layout);

//   ThrCopy thr_copy_a = copy_a.get_slice(threadIdx.x);
//   cute::Tensor tAgA = thr_copy_a.partition_S(gA); // (CPY, CPY_M, CPY_K, K)
//   cute::Tensor tAsA = thr_copy_a.partition_D(sA); // (CPY, CPY_M, CPY_K, P)

//   ThrCopy thr_copy_b = copy_b.get_slice(threadIdx.x);
//   cute::Tensor tBgB = thr_copy_b.partition_S(gB);
//   cute::Tensor tBsB = thr_copy_b.partition_D(sB);

//   // prefetching for pipeline stages
//   // similar to a producer-consumer pattern, but not as explicit. We always
//   keep
//   // a pipe_write slot open
//   auto K_PIPE_MAX = size<2>(sA);
//   auto k_tile_count = size<3>(tAgA);
//   int k_tile_next = 0;
//   CUTE_UNROLL
//   for (int pipe = 0; pipe < K_PIPE_MAX - 1; ++pipe) {
//     copy(copy_a, tAgA(_, _, _, k_tile_next), tAsA(_, _, _, pipe));
//     copy(copy_b, tBgB(_, _, _, k_tile_next), tBsB(_, _, _, pipe));
//     cp_async_fence();
//     k_tile_count--;
//     if (k_tile_count > 0) {
//       k_tile_next++;
//     } // this is used because k_tile_count may != K_PIPE_MAX
//   }

//   ThrMMA mma_c = mma.get_slice(threadIdx.x);
//   cute::Tensor tCsA = mma_c.partition_A(
//       sA); // (MMA, MMA_M, MMA_K, P), preserves last pipeline stage because
//   cute::Tensor tCsB = mma_c.partition_B(sB);
//   cute::Tensor tCgC = mma_c.partition_C(gC); // (MMA, MMA_M, MMA_N, K)

//   cute::Tensor tCrA =
//       mma_c.make_fragment_A(tCsA(_, _, _, 0)); // (MMA, MMA_M, MMA_K)
//   cute::Tensor tCrB =
//       mma_c.make_fragment_B(tCsB(_, _, _, 0));     // (MMA, MMA_N, MMA_K)
//   cute::Tensor tCrC = mma_c.make_fragment_C(tCgC); // (MMA, MMA_M, MMA_N)

//   clear(tCrC);

//   // now we set up the actual pipelining

//   int smem_pipe_read = 0;
//   int smem_pipe_write = K_PIPE_MAX - 1;

//   cute::Tensor tCsA_p = tCsA(_, _, _, smem_pipe_read); // same shape as
//   cute::Tensor tCsB_p = tCsB(_, _, _, smem_pipe_read);

//   CUTE_STATIC_ASSERT_V(shape(tCsA_p) == shape(tCrA));
//   auto K_BLOCK_MAX = size<2>(tCrA);

//   if (K_BLOCK_MAX > 1) {
//     cp_async_wait<K_PIPE_MAX - 2>();
//     __syncthreads();
//     // initializes k_block = 0 stuff
//     copy(tCsA_p(_, _, Int<0>{}), tCrA(_, _, Int<0>{}));
//     copy(tCsB_p(_, _, Int<0>{}), tCrB(_, _, Int<0>{}));
//   }

//   CUTE_NO_UNROLL
//   while (k_tile_count > (-K_PIPE_MAX + 1)) { // has to finish all pipeline
//   reads
//     CUTE_UNROLL
//     for (int k_block = 0; k_block < K_BLOCK_MAX; ++k_block) {
//       if (k_block == K_BLOCK_MAX - 1) {
//         // load in the next available pipeline stage, after confirming that
//         the
//         // current smem_pipe_read fence has been made available
//         cp_async_wait<K_PIPE_MAX - 2>();
//         __syncthreads();
//         tCsA_p = tCsA(_, _, _, smem_pipe_read);
//         tCsB_p = tCsB(_, _, _, smem_pipe_read);
//       }

//       // from the previous tile's iteration, we set up the
//       int k_block_next = (k_block + 1 < K_BLOCK_MAX) ? k_block + 1 : k_block;
//       copy(tCsA_p(_, _, k_block_next), tCrA(_, _, k_block_next));
//       copy(tCsB_p(_, _, k_block_next), tCrB(_, _, k_block_next));

//       if (k_block == 0) {
//         copy(copy_a, tAgA(_, _, _, k_tile_next),
//              tAsA(_, _, _, smem_pipe_write));
//         copy(copy_b, tBgB(_, _, _, k_tile_next),
//              tBsB(_, _, _, smem_pipe_write));
//         cp_async_fence();
//         k_tile_count--; // advance tracker
//         if (k_tile_count > 0) {
//           k_tile_next++;
//         }

//         // next advance pipeline trackers
//         smem_pipe_write = smem_pipe_read; // next one to read
//         smem_pipe_read++;
//         smem_pipe_read = (smem_pipe_read >= K_PIPE_MAX) ? 0 : smem_pipe_read;
//       }

//       gemm(mma, tCrA(_, _, k_block), tCrB(_, _, k_block), tCrC);
//     }
//   }
//   /*
//   Summary of algorithm - we now add a third dimension to the shared memory,
//   which was originally two dimensions, which is the pipelining stage.
//   Pipelining allows us to keep a steady stream of asychronous copies from
//   global to shared memory, while in our inner block loop over MMA_K, we
//   overlap copies from the current shared memory pipeline stage to read from,
//   and actual gemm computations in the current register wave, which is stored
//   in tCrA/tCrB.

//   At any point in the inner loop, these things are happening:
//   - A write from global memory to the current open pipeline write shared
//   memory slot
//   - A copy from the shared memory read slot into the temporary buffer tCsA_p
//   that holds it, with shape (MMA, MMA_M, MMA_K)
//   - A one-index ahead copy that moves the next needed block of data for both
//   A and B into register values, indexed by k_block + 1
//   - The gemm operation occuring in the register values for the CURRENT block
//   */
// }
// template <class TA, class TB, class TC, class Alpha, class Beta>
// void gemm_nt(int m, int n, int k, Alpha alpha, TA const *A, int ldA,
//              TB const *B, int ldB, Beta beta, TC *C, int ldC,
//              cudaStream_t stream = 0) {
//   using namespace cute;
//   auto M = int(m);
//   auto K = int(k);
//   auto N = int(n);
//   auto prob_shape = make_shape(M, N, K);
//   // M-major and N-major

//   auto dA = make_stride(Int<1>{}, ldA);
//   auto dB = make_stride(Int<1>{}, ldB);
//   auto dC = make_stride(Int<1>{}, ldC);

//   // CTA (ThreadBlock) tiling
//   auto bM = Int<128>{};
//   auto bN = Int<128>{};
//   auto bK = Int<8>{};

//   auto cta_tiler = make_shape(bM, bN, bK);
//   // define sMem layouts

//   auto sMemA = make_layout(
//       make_shape(bM, bK)); // M-major, since defauult is LayoutLeft{};
//   auto sMemB = make_layout(make_shape(bN, bK));

//   auto sMemC = make_layout(make_shape(bM, bN));

//   // thread layouts, to give more work to each thread
//   //   auto tA = make_layout(make_shape(Int<32>{}, Int<8>{}));
//   //   auto tB = make_layout(make_shape(Int<32>{}, Int<8>{}));
//   TiledCopy tA = make_tiled_copy(
//       Copy_Atom<UniversalCopy<uint128_t>, TA>{}, Layout<Shape<_32, _8>>{},
//       Layout<Shape<_4, _1>>{}); // if TA != float or other 32 bit type, cute
//                                 // will statically fail, since 4 x type_size
//                                 !=
//                                 // 128 bit vectorized load

//   TiledCopy tB =
//       make_tiled_copy(Copy_Atom<UniversalCopy<uint128_t>, TB>{},
//                       Layout<Shape<_32, _8>>{}, Layout<Shape<_4, _1>>{});

//   TiledMMA mmaC =
//       make_tiled_mma(UniversalFMA<TC, TA, TB>{}, Layout<Shape<_16, _16,
//       _1>>{});

//   auto tC = make_layout(make_shape(Int<16>{}, Int<16>{}));

//   dim3 dimBlock(size(tC));
//   dim3 dimGrid(size(ceil_div(M, bM)), size(ceil_div(N, bN)));

//   //   sgemm2<<<dimGrid, dimBlock, 0, stream>>>(prob_shape, cta_tiler, A, dA,
//   //   sMemA,
//   //                                            tA, B, dB, sMemB, tB, C, dC,
//   tC,
//   //                                            alpha, beta, mmaC);
//   sgemm_70<<<dimGrid, dimBlock, 0, stream>>>(prob_shape, cta_tiler, A, dA,
//                                              sMemA, tA, B, dB, sMemB, tB, C,
//                                              dC, sMemC, alpha, beta, mmaC);
//   CUDA_CHECK(cudaGetLastError());
//   CUDA_CHECK(cudaDeviceSynchronize());
// }

// template <class TA, class TB, class TC, class Alpha, class Beta>
// void gemm_nt_pipelined(int m, int n, int k, Alpha alpha, TA const *A, int
// ldA,
//                        TB const *B, int ldB, Beta beta, TC *C, int ldC,
//                        cudaStream_t stream = 0) {
//   using namespace cute;
//   auto M = int(m);
//   auto K = int(k);
//   auto N = int(n);
//   auto prob_shape = make_shape(M, N, K);
//   // M-major and N-major

//   auto dA = make_stride(Int<1>{}, ldA);
//   auto dB = make_stride(Int<1>{}, ldB);
//   auto dC = make_stride(Int<1>{}, ldC);

//   // CTA (ThreadBlock) tiling
//   auto bM = Int<128>{};
//   auto bN = Int<128>{};
//   auto bK = Int<8>{};
//   auto bP = Int<3>{};

//   auto cta_tiler = make_shape(bM, bN, bK);
//   // define sMem layouts

//   auto sMemA = make_layout(
//       make_shape(bM, bK, bP)); // M-major, since defauult is LayoutLeft{};
//   auto sMemB = make_layout(make_shape(bN, bK, bP));

//   auto sMemC = make_layout(make_shape(bM, bN));

//   // thread layouts, to give more work to each thread
//   //   auto tA = make_layout(make_shape(Int<32>{}, Int<8>{}));
//   //   auto tB = make_layout(make_shape(Int<32>{}, Int<8>{}));
//   TiledCopy tA = make_tiled_copy(
//       Copy_Atom<SM80_CP_ASYNC_CACHEALWAYS<uint128_t>, TA>{},
//       Layout<Shape<_32, _8>>{},
//       Layout<Shape<_4, _1>>{}); // if TA != float or other 32 bit type, cute
//                                 // will statically fail, since 4 x type_size
//                                 !=
//                                 // 128 bit vectorized load

//   TiledCopy tB =
//       make_tiled_copy(Copy_Atom<SM80_CP_ASYNC_CACHEALWAYS<uint128_t>, TB>{},
//                       Layout<Shape<_32, _8>>{}, Layout<Shape<_4, _1>>{});

//   TiledMMA mmaC =
//       make_tiled_mma(UniversalFMA<TC, TA, TB>{}, Layout<Shape<_16, _16,
//       _1>>{});

//   auto tC = make_layout(make_shape(Int<16>{}, Int<16>{}));

//   dim3 dimBlock(size(tC));
//   dim3 dimGrid(size(ceil_div(M, bM)), size(ceil_div(N, bN)));

//   //   sgemm2<<<dimGrid, dimBlock, 0, stream>>>(prob_shape, cta_tiler, A, dA,
//   //   sMemA,
//   //                                            tA, B, dB, sMemB, tB, C, dC,
//   tC,
//   //                                            alpha, beta, mmaC);
//   sgemm_80<<<dimGrid, dimBlock, 0, stream>>>(prob_shape, cta_tiler, A, dA,
//                                              sMemA, B, dB, sMemB, C, dC, tA,
//                                              tB, mmaC, alpha, beta);
//   CUDA_CHECK(cudaGetLastError());
//   CUDA_CHECK(cudaDeviceSynchronize());
// }

// // wgmma_sm90 example

// // wgmma_90 example, going to need to define a few classes with tags first
// template <class ElementA, class ElementB,
//           class SmemLayoutA, // (M, K, P)
//           class SmemLayoutB>
// struct SharedStorage {
//   array_aligned<ElementA, cosize_v<SmemLayoutA>> sMemA;
//   array_aligned<ElementB, cosize_v<SmemLayoutB>> sMemB;
//   uint64_t tma_barrier[size<2>(SmemLayoutA{})];
//   uint64_t mma_barrier[size<2>(SmemLayoutA{})];
// };
// template <class ProblemShape, class CtaTiler, class TA, class SmemLayoutA,
//           class TmaA, class TB, class SmemLayoutB, class TmaB, class TC,
//           class CStride, class TiledMMA, class Alpha, class Beta>
// __global__ static __launch_bounds__(decltype(size(
//     TiledMMA{}))::value) void wgmma_90(ProblemShape shape_mnk,
//                                        CtaTiler cta_tiler, const TA *A,
//                                        __grid_constant__ TmaA const tma_a,
//                                        const TB *B,
//                                        __grid_constant__ TmaB const tma_b,
//                                        TC *C, CStride dC, TiledMMA mma,
//                                        Alpha alpha, Beta beta) {
//   auto [M, N, K] =
//       shape_mnk; // to avoid constantly using select, not informative
//   cute::Tensor mA = tma_a.get_tma_tensor(make_shape(M, K));
//   cute::Tensor mB = tma_b.get_tma_tensor(make_shape(N, K));
//   cute::Tensor mC = make_tensor(make_gmem_ptr(C), make_shape(M, N), dC);

//   auto cta_coord = make_coord(blockIdx.x, blockIdx.y, _);
//   cute::Tensor gA =
//       local_tile(mA, cta_tiler, cta_coord, Step<_1, X, _1>{}); // (M, K, k)
//   cute::Tensor gB =
//       local_tile(mB, cta_tiler, cta_coord, Step<X, _1, _1>{}); // (N, K, k)
//   cute::Tensor gC = local_tile(mC, cta_tiler, cta_coord, Step<_1, _1, X>{});

//   extern __shared__ char shared_memory[];
//   using SharedStorage = SharedStorage<TA, TB, SmemLayoutA, SmemLayoutB>;
//   SharedStorage &storage = *reinterpret_cast<SharedStorage *>(shared_memory);

//   cute::Tensor sA = make_tensor(make_smem_ptr(storage.sMemA.data()),
//                                 SmemLayoutA{}); // shape (bM, bK, bP)
//   cute::Tensor sB = make_tensor(make_smem_ptr(storage.sMemB.data()),
//                                 SmemLayoutB{}); // shape (bN, bK, bP)

//   auto [tAgA, tAsA] =
//       tma_partition(tma_a, Int<0>{}, Layout<_1>{}, group_modes<0, 2>(sA),
//                     group_modes<0, 2>(gA)); // shapes (TMA, k), (TMA, pipe)
//   // where TMA is the size (in elements) of the entire load / unload
//   auto [tBgB, tBsB] =
//       tma_partition(tma_b, Int<0>{}, Layout<_1>{}, group_modes<0, 2>(sA),
//                     group_modes<0, 2>(gA));
//   // keep this is a constexpr to help the compiler deal with sychronization
//   // effects
//   constexpr int kTmaTransactionbytes =
//       CUTE_STATIC_V(size<0>(tAsA)) * sizeof(TA) +
//       CUTE_STATIC_V(size<0>(tBsB)) * sizeof(TB);

//   // tma_partition only modifies the mode<0> of the layout, this is the mode
//   // where the iterations and tiling of TMA take place
//   auto K_PIPE_MAX = size<1>(tAsA);
//   int k_tile_count = size<1>(tAgA);

//   int k_tile = 0; // begining tile to read from

//   int warp_idx = cutlass::canonical_warp_idx_sync();
//   int lane_predicate = cute::elect_one_sync();

//   // producer -> tma, consumer uses mma
//   uint64_t *producer_mbar = storage.tma_barrier;
//   uint64_t *consumer_mbar = storage.mma_barrier;

//   using ProducerBarType = cutlass::arch::ClusterTransactionBarrier;
//   using ConsumerBarType = cutlass::arch::ClusterBarrier;

//   CUTE_UNROLL
//   for (int pipe = 0; pipe < K_PIPE_MAX; pipe++) {
//     if (warp_idx == 0 && lane_predicate) {
//       ProducerBarType::init(&producer_mbar[pipe], 1);
//       ConsumerBarType::init(&consumer_mbar[pipe], 128);
//     }
//   }
//   cluster_sync();
//   CUTE_UNROLL
//   for (int pipe = 0; pipe < K_PIPE_MAX; pipe++) {
//     if ((warp_idx == 0) && lane_predicate) {
//       ProducerBarType::arrive_and_expect_tx(&producer_mbar[pipe],
//                                             kTmaTransactionbytes);
//       copy(tma_a.with(producer_mbar[pipe]), tAgA(_, k_tile), tAsA(_, pipe));
//       copy(tma_b.with(producer_mbar[pipe]), tAgA(_, k_tile), tAsA(_, pipe));
//     }
//     --k_tile_count;
//     if (k_tile_count > 0) {
//       k_tile++;
//     }
//   }

//   ThrMMA thr_mma = mma.get_thread_slice(threadIdx.x);
//   cute::Tensor tCsA = thr_mma.partition_A(sA); // (MMA, MMA_M, MMA_K, PIPE)
//   cute::Tensor tCsB = thr_mma.partition_B(sB); // (MMA, MMA_N, MMA_K, PIPE)
//   cute::Tensor tCgC = thr_mma.partition_C(gC);

//   cute::Tensor tCrC = thr_mma.make_fragment_C(tCgC);
//   clear(tCrC);

//   cute::Tensor tCrA = thr_mma.make_fragment_A(tCsA);
//   cute::Tensor tCrB = thr_mma.make_fragment_B(tCsB);

//   auto write_state = cutlass::PipelineState<K_PIPE_MAX>();
//   auto read_state = cutlass::PipelineState<K_PIPE_MAX>();

//   CUTE_NO_UNROLL
//   while (k_tile_count > -K_PIPE_MAX) {
//     int read_pipe = read_state.index(); // initialized to 0
//     // wait on the producer bar of read_pipe to finish writing
//     ProducerBarType::wait(&producer_mbar[read_pipe], read_state.phase());
//     warpgroup_arrive();
//     gemm(mma, tCrA(_, _, _, read_pipe), tCrB(_, _, _, read_pipe), tCrC);
//     warpgroup_commit_batch();

//     warpgroup_wait<0>();

//     ConsumerBarType::arrive(&consumer_mbar[read_pipe]); // send a signal to
//     the
//     ++read_state;
//     if ((warp_idx == 0) && lane_predicate) {
//       // after we have consumed the current iteration of read_piep
//       int write_pipe = write_state.index();
//       ConsumerBarType::wait(
//           &consumer_mbar[write_pipe],
//           write_state.phase()); // wait for the consumer barrier at current
//                                 // iteration to complete
//       // after Consumer is done using this pipe slot, we load in a new copy
//       // using the special TransactionBarrierType
//       ProducerBarType::arrive_and_expect_tx(&producer_mbar[write_pipe],
//                                             kTmaTransactionbytes);
//       copy(tma_a.with(producer_mbar[write_pipe]), tAgA(_, k_tile),
//            tAsA(_, write_pipe)); // write into this pipe index shared memory
//       copy(tma_b.with(producer_mbar[write_pipe]), tBgB(_, k_tile),
//            tBsB(_, write_pipe));
//       ++write_state;
//     }
//     k_tile_count--;
//     if (k_tile_count > 0) {
//       k_tile++;
//     }
//   }
//   axpby(alpha, tCrC, beta, tCgC);
// }

// template <class TA, class TB, class TC, class Alpha, class Beta>
// void h100_gemm_nt(int m, int n, int k, const TA *A, int ldA, const TB *B,
//                   int ldB, const TC *C, int ldC, Alpha alpha, Beta beta) {
//   auto M = int(m);
//   auto N = int(n);
//   auto K = int(k);
//   auto problem_shape = make_shape(M, N, K);

//   auto strideA = make_stride(1, ldA);
//   auto strideB = make_stride(1, ldB);
//   auto strideC = make_stride(1, ldC);

//   auto bM = Int<128>{};
//   auto bN = Int<128>{};
//   auto bK = Int<64>{};

//   auto cta_tiler = make_shape(bM, bN, bK);
//   auto bP = Int<3>{};

//   auto sA_layout = tile_to_shape(GMMA::Layout_SW128_Atom<TA,
//   GMMA::Major::MN>{},
//                                  make_shape(bM, bK, bP));
//   auto sB_layout = tile_to_shape(GMMA::Layout_SW128_Atom<TB,
//   GMMA::Major::MN>{},
//                                  make_shape(bN, bK, bP));
//   auto dC = make_stride(Int<1>{}, ldC);

//   TiledMMA tiled_mma = make_tiled_mma(
//       SM90_64x64x16_F16F16F16_SS<GMMA::Major::MN, GMMA::Major::MN>{});

//   // global memory tensors here to help make tma atom
//   cute::Tensor mA = make_tensor(A, make_shape(M, K), strideA);
//   cute::Tensor mB = make_tensor(B, make_shape(N, K), strideB);

//   auto tma_a = make_tma_atom(SM90_TMA_LOAD{}, mA, sA_layout(_, _, 0),
//                              make_shape(bM, bK), Layout<_1>{});
//   auto tma_b = make_tma_atom(SM90_TMA_LOAD{}, mB, sB_layout(_, _, 0),
//                              make_shape(bN, bK), Layout<_1>{});
//   int sMemSize = int(
//       sizeof(SharedStorage<TA, TB, decltype(sA_layout),
//       decltype(sB_layout)>));
//   dim3 dimBlock(size(tiled_mma));
//   dim3 dimCluster(2, 1, 1);
//   dim3 dimGrid(round_up(size(ceil_div(M, bM)), dimCluster.x),
//                round_up(size(ceil_div(N, bN)), dimCluster.y));
//   cutlass::ClusterLaunchParams params = {dimGrid, dimBlock, dimCluster,
//                                          sMemSize};
//   void const *kernel_ptr = reinterpret_cast<void const *>(
//       &wgmma_90<decltype(problem_shape), decltype(cta_tiler), TA,
//                 decltype(sA_layout), decltype(tma_a), TB,
//                 decltype(sB_layout), decltype(tma_b), TC, decltype(dC),
//                 decltype(tiled_mma), Alpha, Beta>);
//   CUTE_CHECK_ERROR(cudaFuncSetAttribute(
//       kernel_ptr, cudaFuncAttributeMaxDynamicSharedMemorySize, sMemSize));
//   cutlass::launch_kernel_on_cluster(
//       params, kernel_ptr, problem_shape, cta_tiler, A, sA_layout, tma_a, B,
//       sB_layout, tma_b, C, dC, tiled_mma, alpha, beta);
// }

int main() {
  // printf("Beginning WGMMA program \n");
  // cute::half_t *A = (cute::half_t *)malloc(sizeof(cute::half_t) * 1024 *
  // 2048); cute::half_t *B = (cute::half_t *)malloc(sizeof(cute::half_t) * 2048
  // * 2048); cute::half_t *C = (cute::half_t *)malloc(sizeof(cute::half_t) *
  // 1024 * 2048); cute::half_t *A_d = nullptr; cute::half_t *B_d = nullptr;
  // cute::half_t *C_d = nullptr;
  // CUDA_CHECK(cudaMalloc((void **)&A_d, sizeof(cute::half_t) * 1024 * 2048));
  // CUDA_CHECK(cudaMalloc((void **)&B_d, sizeof(cute::half_t) * 2048 * 2048));
  // CUDA_CHECK(cudaMalloc((void **)&C_d, sizeof(cute::half_t) * 1024 * 2048));

  // //   CUDA_CHECK(
  // //       cudaMemcpy(A_d, A, sizeof(__half) * 1024 * 2048,
  // //       cudaMemcpyHostToDevice));
  // //   CUDA_CHECK(
  // //       cudaMemcpy(B_d, B, sizeof(__half) * 2048 * 2048,
  // //       cudaMemcpyHostToDevice));
  // //   CUDA_CHECK(
  // //       cudaMemcpy(C_d, C, sizeof(__half) * 1024 * 2048,
  // //       cudaMemcpyHostToDevice));

  // cute::half_t alpha = cute::half_t(1.0f);
  // cute::half_t beta = cute::half_t(1.0f);
  // h100_gemm_nt<cute::half_t, cute::half_t, cute::half_t, cute::half_t,
  //              cute::half_t>(1024, 2048, 2048, A_d, 1024, B_d, 2048, C_d,
  //              1024,
  //                            alpha, beta);
  // printf("WGMMA program completed \n");
  // CUDA_CHECK(cudaFree(A_d));
  // CUDA_CHECK(cudaFree(B_d));
  // CUDA_CHECK(cudaFree(C_d));
  return 0;
}
// #endif
