#include "cute/arch/copy_sm90_tma.hpp"
#include "cute/atom/mma_atom.hpp"
#include "cute/config.hpp"
#include "cute/container/tuple.hpp"
#include "cute/layout.hpp"
#include "cute/numeric/numeric_types.hpp"
#include "cute/pointer.hpp"
#include "cute/tensor_impl.hpp"
#include "cute/util/type_traits.hpp"
#include "cutlass/arch/memory.h"
#include "cutlass/detail/helper_macros.hpp"
#include "cutlass/numeric_conversion.h"
#include "kernel.h"
#include <cute/algorithm/gemm.hpp>
#include <cute/algorithm/tensor_algorithms.hpp>
#include <cute/arch/cluster_sm90.hpp>
#include <cute/atom/copy_traits_sm90_tma.hpp>
#include <cute/atom/mma_traits_sm90_gmma.hpp>
#include <cute/tensor.hpp>
#include <cutlass/arch/barrier.h>
#include <cutlass/arch/mma_sm90.h>
#include <cutlass/bfloat16.h>
#include <cutlass/cluster_launch.hpp>
#include <cutlass/cutlass.h>
#include <cutlass/epilogue/thread/activation.h>
#include <cutlass/pipeline/sm90_pipeline.hpp>
#include <stdexcept>
using namespace cute;
using namespace cutlass;
/*
In the basic elementwise activation function, we want to define typenames for
the output_t, compute_t, input_t, as well as the number of elements that are
computed out
*/
// SWIGLU performs EOP3(EOP1(A @ B0),  EOP2(A @ B1))

// base class for the dual epilogue function between matrices, that will also
// perform the actual one

template <typename ElementOutput_, int Count,
          typename ElementAccumulator_ = ElementOutput_,
          typename ElementCompute_ = ElementOutput_,
          FloatRoundStyle round = FloatRoundStyle::round_to_nearest>
class LeftSiluAndMul {

public:
  using ElementOutput = ElementOutput_;
  using ElementAccumulator = ElementAccumulator_;
  using ElementCompute = ElementCompute_;

  static int const kCount = Count;
  using ArrayAccumulator = Array<ElementAccumulator, kCount>;
  using ArrayCompute = Array<ElementCompute, kCount>;
  using ArrayOutput = Array<ElementOutput, kCount>;

  static FloatRoundStyle const kRound = round;

  struct Params {};

public:
  CUTLASS_HOST_DEVICE
  LeftSiluAndMul(Params const &) {};

  CUTLASS_HOST_DEVICE
  ArrayOutput operator()(ArrayAccumulator const &lhs,
                         ArrayAccumulator const &rhs) const {
    NumericArrayConverter<ElementCompute, ElementAccumulator, kCount, kRound>
        accum_to_compute;
    NumericArrayConverter<ElementOutput, ElementCompute, kCount, kRound>
        compute_to_output;

    ArrayCompute conv_lhs = accum_to_compute(lhs);
    ArrayCompute conv_rhs = accum_to_compute(rhs);

    cutlass::epilogue::thread::SiLu<ArrayCompute> silu;
    cutlass::multiplies<ArrayCompute> mul;

    return compute_to_output(mul(silu(conv_lhs), rhs));
  }

  CUTLASS_HOST_DEVICE
  ElementOutput operator()(ElementAccumulator const &lhs,
                           ElementAccumulator const &rhs) const {
    NumericConverter<ElementCompute, ElementAccumulator, kRound>
        accum_to_compute;
    NumericConverter<ElementAccumulator, ElementOutput, kRound>
        compute_to_output;

    ElementCompute conv_lhs = accum_to_compute(lhs);
    ElementCompute conv_rhs = accum_to_compute(rhs);

    cutlass::epilogue::thread::SiLu<ElementCompute> silu;
    cutlass::multiplies<ElementCompute> mul;

    return compute_to_output(mul(silu(conv_lhs), rhs));
  }
};

CUTLASS_HOST_DEVICE bool aligned_128_check(void *ptr) {
  return reinterpret_cast<uintptr_t>(ptr) % 16 == 0;
}

template <class ProblemShape, class TA, class TB1, class TB2, class StrideA,
          class StrideB1, class StrideB2>
CUTLASS_HOST_DEVICE bool can_implement(ProblemShape const &problem_shape,
                                       StrideA dA, StrideB1 dB1, StrideB2 dB2) {
  constexpr int tma_alignment_bits = 128;

  auto [B, M, N, K] = problem_shape;

  bool implementable = true;
  constexpr int min_tma_aligned_elements_A =
      tma_alignment_bits / cutlass::sizeof_bits<TA>::value;
  implementable = implementable &&
                  cutlass::detail::check_alignment<min_tma_aligned_elements_A>(
                      cute::make_shape(M, K, B), StrideA{});
  constexpr int min_tma_aligned_elements_B =
      tma_alignment_bits / cutlass::sizeof_bits<TB1>::value;
  implementable = implementable &&
                  cutlass::detail::check_alignment<min_tma_aligned_elements_B>(
                      cute::make_shape(N, K), StrideB1{});
  constexpr int min_tma_aligned_elements_B2 =
      tma_alignment_bits / cutlass::sizeof_bits<TB2>::value;
  implementable = implementable &&
                  cutlass::detail::check_alignment<min_tma_aligned_elements_B2>(
                      cute::make_shape(N, K), StrideB2{});

  return implementable;
}
template <class ClusterShape>
CUTLASS_DEVICE bool is_same_row_or_col(int dst_block_id, dim3 block_id,
                                       ClusterShape cluster_shape) {
  return (((dst_block_id % cute::size<0>(cluster_shape)) == block_id.x) ||
          (((dst_block_id / cute::size<0>(cluster_shape)) == block_id.y)));
}
template <class ElemA, class ElemB1, class ElemB2, class SmemLayoutA,
          class SmemLayoutB1, class SmemLayoutB2>
struct SharedStorage {
  // reuse this across the kernel
  array_aligned<ElemA, cosize_v<SmemLayoutA>, 128> sMemA;
  array_aligned<ElemB1, cosize_v<SmemLayoutB1>, 128> sMemB1;
  array_aligned<ElemB2, cosize_v<SmemLayoutB2>, 128> sMemB2;
  alignas(16) uint64_t
      tma_barrier[size<2>(SmemLayoutA{})]; // size of pipes to load into
  alignas(16) uint64_t mma_barrier[size<2>(SmemLayoutA{})];
};

// Alpha, Beta are implicitly 1
template <class ProblemShape, class CTATilerA, class CTATilerB, class CTATilerC,
          class TA, class SmemLayoutA, class TmaA, class TB1,
          class SmemLayoutB1, class TmaB1, class TB2, class SmemLayoutB2,
          class TmaB2, class TC, class CStride, class TiledMMA, class Alpha,
          class Beta>
__global__ inline __launch_bounds__(
    decltype(size(TiledMMA{}))::
        value) void kernel_swiglu(ProblemShape shape_BMNK, CTATilerA ctaA,
                                  CTATilerB ctaB, CTATilerC ctaC, TA *A,
                                  SmemLayoutA sA_layout,
                                  __grid_constant__ TmaA const tma_a, TB1 *B1,
                                  SmemLayoutB1 sB1_layout,
                                  __grid_constant__ TmaB1 const tma_b1, TB2 *B2,
                                  SmemLayoutB2 sB2_layout,
                                  __grid_constant__ TmaB2 const tma_b2, TC *C,
                                  CStride dC, TiledMMA mma, Alpha alpha,
                                  Beta beta, TC *residual) {
  CUTE_STATIC_ASSERT_V(congruent(select<1, 2>(shape_BMNK), select<0, 1>(dC)));
  auto [B, M, N, K] = shape_BMNK;
  auto bM = get<0>(ctaA);
  auto [bN, bK] = ctaB;

  // Get TMA tensor views - atom was created from full 3D tensor
  // Pass 3D shape to match the atom's tensor rank, then slice to current batch
  // The tile shape is 2D, so TMA operations will be 2D
  cute::Tensor mA = tma_a.get_tma_tensor(make_shape(M, K, B));
  cute::Tensor mB1 = tma_b1.get_tma_tensor(make_shape(N, K));
  cute::Tensor mB2 = tma_b2.get_tma_tensor(make_shape(N, K));
  cute::Tensor mC = make_tensor(make_gmem_ptr(C), make_shape(M, N, B), dC);

  // Extract 2D CTA tiler for tiling the 2D TMA tensor

  // Tile the TMA tensor view (gives us TMA-compatible coordinate system)
  // Note: The TMA descriptor base pointer points to the full array,
  // Batch is handled via grid launch (blockIdx.z), each CTA processes one batch
  // The TMA descriptor was created with base=A, so offsets work correctly

  // Create 3D tensor for batch-aware C indexing

  // auto cta_tiler = make_shape(bM, bN, bK, Int<1>{});
  //
  // cute::Tensor gA = local_tile(mA, ctaA, make_coord(blockIdx.x, _,
  // blockIdx.z),
  //                              Step<_1, _1, _1>{})(
  //     _, _, 0, _); // (bM, bK, 1, k) -> (bM, bK, k)
  auto ctaA_2D = make_shape(bM, bK); // 2D tiler from 3D ctaA
  cute::Tensor gA = local_tile(mA, ctaA, make_coord(blockIdx.x, _, blockIdx.z),
                               Step<_1, _1, _1>{})(_, _, 0, _); // (bM, bK, k)
  cute::Tensor gB1 = local_tile(mB1, ctaB, make_coord(blockIdx.y, _),
                                Step<_1, _1>{}); // (1, N, K, k)
  cute::Tensor gB2 =
      local_tile(mB2, ctaB, make_coord(blockIdx.y, _), Step<_1, _1>{});
  cute::Tensor gC =
      local_tile(mC, ctaC, make_coord(blockIdx.x, blockIdx.y, blockIdx.z),
                 Step<_1, _1, _1>{})(_, _, 0); // -> (bM, bN)

  // cute::Tensor gC_mnl = local_tile(mC, make_tile(bM, bN, bK),
  //                                  make_coord(_, _, _), Step<_1, _1, X>{});
  // cute::Tensor gC = gC_mnl(_, _, blockIdx.x, blockIdx.y, blockIdx.z);
  extern __shared__ char shared_memory[];
  using SharedStorage =
      SharedStorage<TA, TB1, TB2, SmemLayoutA, SmemLayoutB1, SmemLayoutB2>;
  SharedStorage &storage = *reinterpret_cast<SharedStorage *>(shared_memory);

  cute::Tensor sA = make_tensor(make_smem_ptr(storage.sMemA.begin()),
                                SmemLayoutA{}); // (bK, bM, pipe)
  cute::Tensor sB1 = make_tensor(make_smem_ptr(storage.sMemB1.begin()),
                                 SmemLayoutB1{}); // (bK, bN, pipe)
  cute::Tensor sB2 = make_tensor(make_smem_ptr(storage.sMemB2.begin()),
                                 SmemLayoutB2{}); // (bK, bN, pipe)

  ThrMMA mmaC =
      mma.get_thread_slice(threadIdx.x); // (MMA, MMA_M, MMA_N, pipe) because
                                         // that will be the shape constructed

  cute::Tensor tCsA = mmaC.partition_A(sA);   // (MMA, MMA_M, MMA_K, pipe)
  cute::Tensor tCgA = mmaC.partition_A(gA);   // (MMA, MMA_M, MMA_K, k)
  cute::Tensor tCsB1 = mmaC.partition_B(sB1); // (MMA, MMA_N, MMA_K, pipe)
  cute::Tensor tCgB1 = mmaC.partition_B(gB1); // (MMA, MMA_N, MMA_K)
  cute::Tensor tCsB2 = mmaC.partition_B(sB2);
  cute::Tensor tCgB2 = mmaC.partition_B(gB2);
  cute::Tensor tCgC = mmaC.partition_C(gC);

  cute::Tensor tCrA = mmaC.make_fragment_A(tCsA); // (MMA, MMA_M, MMA_K, pipe)
  cute::Tensor tCrB1 = mmaC.make_fragment_B(tCsB1);
  cute::Tensor tCrB2 = mmaC.make_fragment_B(tCsB2);
  cute::Tensor tCrC1 = mmaC.make_fragment_C(tCgC);
  cute::Tensor tCrC2 = mmaC.make_fragment_C(tCgC);
  cute::Tensor tCrC = mmaC.make_fragment_C(tCgC);

  CUTE_STATIC_ASSERT_V(rank(tCgA) == Int<4>{});
  CUTE_STATIC_ASSERT_V(rank(tCsA) == Int<4>{});
  // if (cute::thread0()) {
  //   print(gA);
  //   print("\n");
  //   print(gB1);
  //   print("\n");
  //   print(gB2);
  //   print("\n");
  //   print(gC);
  //   print("\n");

  //   print(tCsA);
  //   print("\n");
  //   print(tCgA);
  //   print("\n");
  //   print(tCsB1);
  //   print("\n");
  //   print(tCgB1);
  //   print("\n");
  //   print(tCsB2);
  //   print("\n");
  //   print(tCgC);
  //   print("\n");
  //   print(tCrC);
  //   print("\n");
  // }
  // cute::cluster_sync();

  // auto vmnk_shape = mma.thr_layout_vmnk_;

  clear(tCrC1);
  clear(tCrC2);
  clear(tCrC);
  dim3 cluster_dims = cute::cluster_shape();
  dim3 block_id(cute::block_id_in_cluster());
  auto cluster_coord = make_coord(block_id.x, block_id.y, block_id.z);
  auto cluster_layout =
      make_layout(make_shape(cluster_dims.x, cluster_dims.y, cluster_dims.z));
  uint2 cluster_coord_2D = {block_rank_in_cluster() % cluster_dims.x,
                            block_rank_in_cluster() / cluster_dims.x};
  auto tma_a_block = tma_a.get_slice(cluster_coord_2D.y);
  auto tma_b1_block = tma_b1.get_slice(cluster_coord_2D.x);
  auto tma_b2_block = tma_b2.get_slice(cluster_coord_2D.x);
  // auto [tAgA, tAsA] = tma_partition(
  //     tma_a, get<1>(cluster_coord), make_layout(size<1>(cluster_layout)),
  //     group_modes<0, 3>(tCsA),
  //     group_modes<0, 3>(tCgA)); // (TMA_TILE, k), (TMA_TILE, P)
  cute::Tensor tAgA = tma_a_block.partition_S(gA); // (CPY, CPY_M, CPY_K, k)
  cute::Tensor tAsA = tma_a_block.partition_D(sA); // (CPY, CPY_M, CPY_K, pipe)

  cute::Tensor tB1gB1 = tma_b1_block.partition_S(gB1);
  cute::Tensor tB1sB1 = tma_b1_block.partition_D(sB1);
  cute::Tensor tB2gB2 = tma_b2_block.partition_S(gB2);
  cute::Tensor tB2sB2 = tma_b2_block.partition_D(sB2);

  // auto [tB1gB1, tB1sB1] = tma_partition(
  //     tma_b1, get<0>(cluster_coord), make_layout(size<0>(cluster_layout)),
  //     group_modes<0, 3>(tCsB1), group_modes<0, 3>(tCgB1));
  // auto [tB2gB2, tB2sB2] = tma_partition(
  //     tma_b2, get<0>(cluster_coord), make_layout(size<0>(cluster_layout)),
  //     group_modes<0, 3>(tCsB2), group_modes<0, 3>(tCgB2));
  // auto [tAgA, tAsA] =
  //     tma_partition(tma_a, Int<0>{}, Layout<_1>{}, group_modes<0, 3>(tCsA),
  //                   group_modes<0, 3>(tCgA)); // (TMA_TILE, k), (TMA_TILE, P)
  // assert(size<1>(tAgA) == cute::ceil_div(K, bK));
  // auto [tB1gB1, tB1sB1] =
  //     tma_partition(tma_b1, Int<0>{}, Layout<_1>{}, group_modes<0, 3>(tCsB1),
  //                   group_modes<0, 3>(tCgB1));
  // auto [tB2gB2, tB2sB2] =
  //     tma_partition(tma_b2, Int<0>{}, Layout<_1>{}, group_modes<0, 3>(tCsB2),
  //                   group_modes<0, 3>(tCgB2));

  // start the copies g -> s copies here + initialize barrier
  // Use the smem layout pipe dimension as the K pipeline depth
  auto K_PIPE_MAX = size<2>(SmemLayoutA{});
  int num_tiles = size<3>(tAgA);
  int k_tile = 0;
  // if (cute::thread0()) {
  //   printf("%d,\n", tiles_remaining);
  // }
  // Expected bytes per operand (per CTA) for a single pipe slot
  uint32_t kTmaTransactionBytes = static_cast<uint32_t>(
      cutlass::bits_to_bytes(size<0>(sA) * size<1>(sA) *
                             cutlass::sizeof_bits<TA>::value) +
      cutlass::bits_to_bytes(size<0>(sB1) * size<1>(sB1) *
                             cutlass::sizeof_bits<TB1>::value) +
      cutlass::bits_to_bytes(size<0>(sB2) * size<1>(sB2) *
                             cutlass::sizeof_bits<TB2>::value));
  // uint32_t tx_bytes_A = uint32_t(size(tensor<0>(tAsA)) * sizeof(TA));
  // uint32_t tx_bytes_B1 = uint32_t(size(tensor<0>(tB1sB1)) * sizeof(TB1));
  // uint32_t tx_bytes_B2 = uint32_t(size(tensor<0>(tB2sB2)) * sizeof(TB2));
  // int kTmaTransactionBytes = tx_bytes_A + tx_bytes_B1 + tx_bytes_B2;
  int warp_idx = cutlass::canonical_warp_idx_sync();
  int lane_predicate = elect_one_sync();

  uint64_t *tma_barrier = storage.tma_barrier;
  uint64_t *mma_barrier = storage.mma_barrier;
  auto bid = cute::block_id_in_cluster();
  // auto multicast_mask_a =
  //     cute::create_tma_multicast_mask<1>(cluster_layout, cluster_coord);
  // auto multicast_mask_b =
  //     cute::create_tma_multicast_mask<0>(cluster_layout, cluster_coord);

  // Gate which CTAs issue multicast copies:
  //  - A across N: only CTAs with block_id.y == 0 issue A copies
  //  - B across M: only CTAs with block_id.x == 0 issue B copies

  using ProducerBarrier = cutlass::arch::ClusterTransactionBarrier;
  using ConsumerBarrier = cutlass::arch::ClusterBarrier;
  // Compute arrival counts per CTA, based on which operand(s) this CTA will
  // produce
  int consumer_parts = 128;
  bool signaling_thread = true;
  int dst_block_id = 0;
  if (size(cluster_layout) > 1) {
    consumer_parts = (size<0>(cluster_layout) + size<1>(cluster_layout) - 1);
    int thread_wg_idx = threadIdx.x % 128;
    auto [signaling_thread_, dst_block_id_] =
        cutlass::detail::spread_arrivals_to_warpgroup(thread_wg_idx, warp_idx);
    signaling_thread = signaling_thread_;
    dst_block_id = dst_block_id_;
    // for sm_90 h100, we always use warpgroups
    // we map different threads inside a warpgroup to signal different
    // mma-barriers across CTAs this way each warpgroup, which is itself a
    // CTA, can send signals to all the other rows and columns inside the
    signaling_thread &= dst_block_id < size(cluster_layout);
    signaling_thread &= is_same_row_or_col(dst_block_id, bid, cluster_layout);
  }
  // need to also set up a signaling thread in multicast for consumers

  // reference:
  // https://github.com/NVIDIA/cutlass/blob/f7b19de32c5d1f3cedfc735c2849f12b537522ee/include/cutlass/pipeline/sm90_pipeline.hpp#L250
  CUTE_UNROLL
  for (int pipe = 0; pipe < K_PIPE_MAX; pipe++) {
    if (warp_idx == 0 && lane_predicate) {
      ProducerBarrier::init(&tma_barrier[pipe], 1);
      ConsumerBarrier::init(&mma_barrier[pipe], consumer_parts);
    }
  }
  // cute::cluster_sync();
  if (size(cluster_layout) > 1) {
    cluster_sync();
  } else {
    __syncthreads();
  }
  // we already partitioned the global/shared tensors across either the M or N
  // dimensions, using the cluster layout and coord now we need to create the
  // masks to indicate which CTAs on the same M or N dimension are participating

  // w
  uint16_t mcast_mask_a = 1;
  uint16_t mcast_mask_b = 1;
  if (size(cluster_layout) > 1) {
    for (int n = 0; n < size<1>(cluster_layout); ++n) {
      mcast_mask_a |= (uint16_t(1))
                      << cluster_layout(cluster_coord_2D.x, n, Int<0>{});
    }

    for (int m = 0; m < size<0>(cluster_layout); ++m) {
      mcast_mask_b |= (uint16_t(1))
                      << cluster_layout(m, cluster_coord_2D.y, Int<0>{});
    }
  }

  CUTE_UNROLL
  for (int pipe = 0; pipe < K_PIPE_MAX; pipe++) {
    if (warp_idx == 0 && lane_predicate) {
      if (pipe < size<3>(tAgA)) {
        // Begin this producer phase and register the first expected chunk,
        // then add remaining chunks. Using arrive_and_expect_tx avoids phase
        // glitches.
        ProducerBarrier::arrive_and_expect_tx(&tma_barrier[pipe],
                                              kTmaTransactionBytes);

        // ProducerBarrier::expect_transaction(&tma_barrier[pipe], tx_bytes_B1);
        // ProducerBarrier::expect_transaction(&tma_barrier[pipe], tx_bytes_B2);
        copy(tma_a.with(tma_barrier[pipe], mcast_mask_a), tAgA(_, _, _, pipe),
             tAsA(_, _, _, pipe));
        copy(tma_b1.with(tma_barrier[pipe], mcast_mask_b),
             tB1gB1(_, _, _, pipe), tB1sB1(_, _, _, pipe));
        copy(tma_b2.with(tma_barrier[pipe], mcast_mask_b),
             tB2gB2(_, _, _, pipe), tB2sB2(_, _, _, pipe));
      } else {
        ProducerBarrier::arrive(&tma_barrier[pipe]);
      }
    }
  }
  k_tile += K_PIPE_MAX;
  int tiles_processed = 0;

  auto writeState = cutlass::PipelineState<K_PIPE_MAX>{};
  auto readState = cutlass::PipelineState<K_PIPE_MAX>{};
  CUTE_NO_UNROLL
  while (tiles_processed < size<3>(tAgA)) {
    // wait first on the consumer here to finish
    int read_index = readState.index();

    // cluster_sync();
    ProducerBarrier::wait(&tma_barrier[read_index], readState.phase());
    // once it's in the shared memory
    warpgroup_arrive();
    cute::gemm(mma, tCrA(_, _, _, read_index), tCrB1(_, _, _, read_index),
               tCrC1);
    cute::gemm(mma, tCrA(_, _, _, read_index), tCrB2(_, _, _, read_index),
               tCrC2);
    warpgroup_commit_batch();
    warpgroup_wait<0>();
    // Only a single thread per CTA should signal completion, and it must
    // remote-arrive into the producer CTA barrier(s) so producers can safely
    // overwrite.
    if (size(cluster_layout) > 1) {
      ConsumerBarrier::arrive(&mma_barrier[read_index], dst_block_id,
                              signaling_thread);
    } else {
      ConsumerBarrier::arrive(&mma_barrier[read_index]);
    }
    ++tiles_processed;
    ++readState;
    if (warp_idx == 0 && lane_predicate) {
      // write state
      int write_index = writeState.index();
      if (k_tile < num_tiles) {
        // Only CTAs that issue copies need to wait for consumers
        ConsumerBarrier::wait(&mma_barrier[write_index], writeState.phase());

        // consumer is finished consuming using the
        // mma_barrier at this point, check
        //  with phase
        // Begin next producer phase and register the first expected chunk,
        // then add remaining chunks.
        ProducerBarrier::arrive_and_expect_tx(&tma_barrier[write_index],
                                              kTmaTransactionBytes);

        // ProducerBarrier::expect_transaction(&tma_barrier[write_index],
        //                                     tx_bytes_B1);
        // ProducerBarrier::expect_transaction(&tma_barrier[write_index],
        //                                     tx_bytes_B2);
        copy(tma_a.with(tma_barrier[write_index], mcast_mask_a),
             tAgA(_, _, _, k_tile), tAsA(_, _, _, write_index));
        copy(tma_b1.with(tma_barrier[write_index], mcast_mask_b),
             tB1gB1(_, _, _, k_tile), tB1sB1(_, _, _, write_index));
        copy(tma_b2.with(tma_barrier[write_index], mcast_mask_b),
             tB2gB2(_, _, _, k_tile), tB2sB2(_, _, _, write_index));
        ++k_tile;
      } else {
        ProducerBarrier::arrive(&tma_barrier[write_index]);
      }
      ++writeState;
    }
  }
  // if (threadIdx.x == 0 && blockIdx.z == 0 && blockIdx.x == 1 &&
  //     blockIdx.y == 7) {
  //   print_tensor(sA(_, _, 0));
  // }
  // predication for r -> g store: derive per-element global coords directly
  // from the same tiling by partitioning an identity tensor over mC
  auto mn_id = make_identity_tensor(make_shape(M, N)); // (M,N) -> (2)
  auto cta_mn =
      local_tile(mn_id, make_tile(bM, bN), make_coord(blockIdx.x, blockIdx.y),
                 Step<_1, _1>{});         // (bM,bN)
  auto tCc_mn = mmaC.partition_C(cta_mn); // (vec, thr_m, thr_n)

  using FragTypeAcc = remove_cvref_t<decltype(tCrC1(0))>;
  cutlass::epilogue::thread::SiLu<FragTypeAcc> silu;
  cutlass::multiplies<FragTypeAcc> mul;
  cutlass::NumericConverter<TC, FragTypeAcc> converter;

  if (residual != nullptr) {
    // if (cute::thread0()) {
    //   printf("Residual path\n");
    // }
    cute::Tensor mRes = make_tensor(make_gmem_ptr(residual), mC.layout());
    cute::Tensor gRes =
        local_tile(mRes, make_tile(bM, bN, _1{}),
                   make_tile(blockIdx.x, blockIdx.y, blockIdx.z))(_, _, 0);
    cute::Tensor rRes = mmaC.partition_C(gRes); // local thread view
    CUTE_UNROLL
    for (int i = 0; i < size(tCrC); ++i) {
      bool pred = get<0>(tCc_mn(i)) < M && get<1>(tCc_mn(i)) < N;
      FragTypeAcc val = mul(silu(tCrC1(i)), tCrC2(i));
      if (pred) {
        TC res_val = rRes(i);
        TC out_val = converter.convert(val) + res_val;
        cutlass::arch::global_store<TC, sizeof(TC)>(out_val, &tCgC(i), pred);
      }
    }
  } else {
    CUTE_UNROLL
    for (int i = 0; i < size(tCrC); ++i) {
      bool pred = get<0>(tCc_mn(i)) < M && get<1>(tCc_mn(i)) < N;
      // FragTypeAcc val = tCrC1(i);
      FragTypeAcc val = mul(silu(tCrC1(i)), tCrC2(i));
      cutlass::arch::global_store<TC, sizeof(TC)>(converter.convert(val),
                                                  &tCgC(i), pred);
    }
  }
}

template <class TA, class TB, class TC, class Alpha, class Beta>
void cutlass_swiglu(int b, int m, int n, int k, TA *A, TB *B1, TB *B2, TC *C,
                    Alpha alpha, Beta beta, cudaStream_t stream,
                    TC *residual = nullptr) {
  NvtxRange range("swiglu");
  auto p_shape = make_shape(b, m, n, k);
  auto bM = Int<64>{};
  auto bN = Int<64>{};
  auto bK = Int<32>{};

  if (n % 64 != 0) {
    throw std::runtime_error("swiglu.cu: swiglu n must be divisible by 64");
  }
  if (k % 32 != 0) {
    throw std::runtime_error("swiglu.cu: swiglu k must be divisible by 32");
  }
  // m - which is always sequence length will never necessarily be divisibly by
  // 64
  auto dA = make_stride(k, Int<1>{}, m * k);
  auto dB1 = make_stride(k, Int<1>{});
  auto dB2 = make_stride(k, Int<1>{});
  auto dC = make_stride(n, _1{}, m * n);

  bool implementable =
      can_implement<decltype(p_shape), TA, TB, TB, decltype(dA), decltype(dB1),
                    decltype(dB2)>(p_shape, dA, dB1, dB2);
  if (!implementable) {
    printf("Error while executing kernel in %s, %d - not implementable",
           __FILE__, __LINE__);
    return;
  }
  auto ctaA = make_shape(bM, bK, Int<1>{});
  auto ctaB = make_shape(bN, bK);
  auto ctaC = make_shape(bM, bN, Int<1>{});
  auto P = Int<3>{};

  auto sMemA = tile_to_shape(GMMA::Layout_K_SW64_Atom<TA>{},
                             make_shape(bM, bK, P), Step<_2, _1, _3>{});
  auto sMemB1 = tile_to_shape(GMMA::Layout_SW64_Atom<TB, GMMA::Major::K>{},
                              make_shape(bN, bK, P), Step<_2, _1, _3>{});
  auto sMemB2 = tile_to_shape(GMMA::Layout_SW64_Atom<TB, GMMA::Major::K>{},
                              make_shape(bN, bK, P), Step<_2, _1, _3>{});

  cute::Tensor mA = make_tensor(A, make_shape(m, k, b), dA);

  // cute::Tensor mA_2D =
  //     make_tensor(A, make_shape(b * m, k), make_stride(k, Int<1>{}));
  cute::Tensor mB1 = make_tensor(make_gmem_ptr(B1), make_shape(n, k), dB1);
  cute::Tensor mB2 = make_tensor(make_gmem_ptr(B2), make_shape(n, k), dB2);

  // Copy_Atom tma_a =
  //     make_tma_atom(SM90_TMA_LOAD{}, mA, sMemA(_, _, 0), make_shape(bM,
  //     bK));
  // Copy_Atom tma_b1 =
  //     make_tma_atom(SM90_TMA_LOAD{}, mB1, sMemB1(_, _, 0), make_shape(bN,
  //     bK));
  // Copy_Atom tma_b2 =
  //     make_tma_atom(SM90_TMA_LOAD{}, mB2, sMemB2(_, _, 0), make_shape(bN,
  //     bK));
  // Create TMA atom from full 3D tensor but with 2D tile shape
  // This allows batch-aware base pointer while keeping descriptor 2D
  TiledMMA tiled_mma = make_tiled_mma(
      SM90_64x64x16_F32BF16BF16_SS<GMMA::Major::K, GMMA::Major::K>{});
  using SharedStorage = SharedStorage<TA, TB, TB, decltype(sMemA),
                                      decltype(sMemB1), decltype(sMemB2)>;
  int smem_size = int(sizeof(SharedStorage));
  dim3 blockDims(size(tiled_mma));

  dim3 clusterDims(1, 1, 1);
  // if (m > 64) {
  //   clusterDims = dim3(2, 2, 1);
  // }
  cute::Layout cluster_layout = make_layout(clusterDims);
  TiledCopy tma_a = make_tma_copy(SM90_TMA_LOAD_MULTICAST{}, mA, sMemA(_, _, 0),
                                  make_shape(bM, bK), clusterDims.y);
  TiledCopy tma_b1 =
      make_tma_copy(SM90_TMA_LOAD_MULTICAST{}, mB1, sMemB1(_, _, 0),
                    make_shape(bN, bK), clusterDims.x);
  TiledCopy tma_b2 =
      make_tma_copy(SM90_TMA_LOAD_MULTICAST{}, mB2, sMemB2(_, _, 0),
                    make_shape(bN, bK), clusterDims.x);
  dim3 gridDims(round_up(cute::ceil_div(m, bM), clusterDims.x),
                round_up(cute::ceil_div(n, bN), clusterDims.y),
                round_up(b, clusterDims.z));
  cutlass::ClusterLaunchParams params = {gridDims, blockDims, clusterDims,
                                         smem_size, stream};
  void const *kernel_ptr = reinterpret_cast<void const *>(
      &kernel_swiglu<decltype(p_shape), decltype(ctaA), decltype(ctaB),
                     decltype(ctaC), TA, decltype(sMemA), decltype(tma_a), TB,
                     decltype(sMemB1), decltype(tma_b1), TB, decltype(sMemB2),
                     decltype(tma_b2), TC, decltype(dC), decltype(tiled_mma),
                     Alpha, Beta>);
  CUTE_CHECK_ERROR(cudaFuncSetAttribute(
      kernel_ptr, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));

  CUTE_CHECK_ERROR(cudaFuncSetAttribute(
      kernel_ptr, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
  cutlass::Status status = cutlass::launch_kernel_on_cluster(
      params, kernel_ptr, p_shape, ctaA, ctaB, ctaC, A, sMemA, tma_a, B1,
      sMemB1, tma_b1, B2, sMemB2, tma_b2, C, dC, tiled_mma, alpha, beta,
      residual);
  CUDA_SYNC_DEBUG();
  CUDA_CHECK(cudaGetLastError());
  if (status != cutlass::Status::kSuccess) {
    printf("Error while executing kernel in %s, %d", __FILE__, __LINE__);
  }

  // printf("gridDims: %d, %d, %d\n", gridDims.x, gridDims.y, gridDims.z);
}

void swiglu(custom::Tensor &input, custom::Tensor &gate_weight,
            custom::Tensor &linear_weight, custom::Tensor &output,
            std::optional<custom::Tensor> &residual, cudaStream_t stream) {

  // input has shape (B, S, D_IN), but needs to be transposed to (S, D_IN, B)
  // gate_weight has shape (D_OUT, D_IN)
  if (!(input.dtype == TensorDType::BF16 &&
        gate_weight.dtype == TensorDType::BF16 &&
        linear_weight.dtype == TensorDType::BF16)) {
    throw std::runtime_error("swiglu.cu: swiglu expects input and weights use BF16 dtype");
  }
  if (!aligned_128_check(input.get_data<cute::bfloat16_t>())) {
    throw std::runtime_error("swiglu.cu: swiglu input tensor must be 16-byte aligned");
  }
  if (!aligned_128_check(gate_weight.get_data<cute::bfloat16_t>())) {
    throw std::runtime_error(
        "swiglu.cu: swiglu gate_weight tensor must be 16-byte aligned");
  }
  if (!aligned_128_check(linear_weight.get_data<cute::bfloat16_t>())) {
    throw std::runtime_error(
        "swiglu.cu: swiglu linear_weight tensor must be 16-byte aligned");
  }
  if (!aligned_128_check(output.get_data<cute::bfloat16_t>())) {
    throw std::runtime_error("swiglu.cu: swiglu output tensor must be 16-byte aligned");
  }
  int B = input.shape[0];
  int S = input.shape[1];
  int D_IN = input.shape[2];
  int D_OUT = gate_weight.shape[0];

  float alpha = 1.0f;
  float beta = 0.0f;
  void *residual_ptr = nullptr;
  if (residual.has_value()) {
    if (residual->dtype == TensorDType::FP32) {
      residual_ptr = residual->get_data<float>();
    } else if (residual->dtype == TensorDType::BF16) {
      residual_ptr = residual->get_data<cute::bfloat16_t>();
    } else {
      throw std::runtime_error(
          "swiglu.cu: swiglu residual tensor must be FP32 or BF16 dtype");
    }
  }
  if (output.dtype == TensorDType::FP32) {
    cutlass_swiglu<cute::bfloat16_t, cute::bfloat16_t, float, float, float>(
        B, S, D_OUT, D_IN, input.get_data<cute::bfloat16_t>(),
        gate_weight.get_data<cute::bfloat16_t>(),
        linear_weight.get_data<cute::bfloat16_t>(), output.get_data<float>(),
        alpha, beta, stream, reinterpret_cast<float *>(residual_ptr));
  } else if (output.dtype == TensorDType::BF16) {
    cutlass_swiglu<cute::bfloat16_t, cute::bfloat16_t, cute::bfloat16_t, float,
                   float>(B, S, D_OUT, D_IN, input.get_data<cute::bfloat16_t>(),
                          gate_weight.get_data<cute::bfloat16_t>(),
                          linear_weight.get_data<cute::bfloat16_t>(),
                          output.get_data<cute::bfloat16_t>(), alpha, beta,
                          stream,
                          reinterpret_cast<cute::bfloat16_t *>(residual_ptr));
  } else {
    throw std::runtime_error("swiglu.cu: swiglu output tensor must be FP32 or BF16 dtype");
  }
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaDeviceSynchronize());
}
