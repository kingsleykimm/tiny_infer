#include "../utils/utils.h"
#include "cute/algorithm/tensor_algorithms.hpp"
#include "cute/arch/copy_sm90_tma.hpp"
#include "cute/config.hpp"
#include "cute/layout.hpp"
#include "cute/numeric/numeric_types.hpp"
#include "cute/tensor_impl.hpp"
#include "cutlass/detail/helper_macros.hpp"
#include "cutlass/numeric_conversion.h"
#include "kernel.h"
#include <cute/algorithm/gemm.hpp>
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

template <class ElemA, class ElemB1, class ElemB2, class SmemLayoutA,
          class SmemLayoutB1, class SmemLayoutB2>
struct SharedStorage {
  // reuse this across the kernel
  array_aligned<ElemA, cosize_v<SmemLayoutA>, 128> sMemA;
  array_aligned<ElemB1, cosize_v<SmemLayoutB1>, 128> sMemB1;
  array_aligned<ElemB2, cosize_v<SmemLayoutB2>, 128> sMemB2;

  uint64_t tma_barrier[size<2>(SmemLayoutA{})]; // size of pipes to load into
  uint64_t mma_barrier[size<2>(SmemLayoutA{})];
};

// Alpha, Beta are implicitly 1
template <class ProblemShape, class CTATilerA, class CTATilerB, class CTATilerC,
          class TA, class SmemLayoutA, class TmaA, class TB1,
          class SmemLayoutB1, class TmaB1, class TB2, class SmemLayoutB2,
          class TmaB2, class TC, class CStride, class TiledMMA, class Alpha,
          class Beta>
__global__ inline __launch_bounds__(decltype(size(
    TiledMMA{}))::value) void kernel_swiglu(ProblemShape shape_BMNK,
                                            CTATilerA ctaA, CTATilerB ctaB,
                                            CTATilerC ctaC, TA *A,
                                            SmemLayoutA sA_layout,
                                            __grid_constant__ const TmaA tma_a,
                                            TB1 *B1, SmemLayoutB1 sB1_layout,
                                            __grid_constant__ const TmaB1
                                                tma_b1,
                                            TB2 *B2, SmemLayoutB2 sB2_layout,
                                            __grid_constant__ const TmaB2
                                                tma_b2,
                                            TC *C, CStride dC, TiledMMA mma,
                                            Alpha alpha, Beta beta) {
  CUTE_STATIC_ASSERT_V(congruent(select<1, 2>(shape_BMNK), select<0, 1>(dC)));
  auto [B, M, N, K] = shape_BMNK;
  auto bM = get<0>(ctaA);
  auto [bN, bK] = ctaB;
  cute::Tensor mA = tma_a.get_tma_tensor(make_shape(M, K, B));
  cute::Tensor mB1 = tma_b1.get_tma_tensor(make_shape(N, K));
  cute::Tensor mB2 = tma_b2.get_tma_tensor(make_shape(N, K));
  cute::Tensor mC = make_tensor(make_gmem_ptr(C), make_shape(M, N, B), dC);

  // auto cta_tiler = make_shape(bM, bN, bK, Int<1>{});
  //
  cute::Tensor gA = local_tile(mA, ctaA, make_coord(blockIdx.x, _, blockIdx.z),
                               Step<_1, _1, _1>{})(
      _, _, 0, _); // (bM, bK, 1, k) -> (bM, bK, k)
  cute::Tensor gB1 = local_tile(mB1, ctaB, make_coord(blockIdx.y, _),
                                Step<_1, _1>{}); // (1, N, K, k)
  cute::Tensor gB2 =
      local_tile(mB2, ctaB, make_coord(blockIdx.y, _), Step<_1, _1>{});
  cute::Tensor gC =
      local_tile(mC, ctaC, make_coord(blockIdx.x, blockIdx.y, blockIdx.z),
                 Step<_1, _1, _1>{})(_, _, 0); //  (M, N)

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
#if 1
  if (cute::thread0()) {
    print(gA);
    print("\n");
    print(gB1);
    print("\n");
    print(gB2);
    print("\n");
    print(gC);
    print("\n");

    print(tCsA);
    print("\n");
    print(tCsB1);
    print("\n");
    print(tCsB2);
    print("\n");
    print(tCgC);
    print("\n");
    print_tensor(make_identity_tensor(shape(tCgC)));
  }
#endif

  // auto vmnk_shape = mma.thr_layout_vmnk_;

  clear(tCrC1);
  clear(tCrC2);
  clear(tCrC);
  dim3 block_id(cute::block_id_in_cluster());
  // auto cluster_coord = make_coord(block_id.x, block_id.y, block_id.z);
  // auto cluster_layout = make_layout(make_shape(Int<4>{}, Int<4>{},
  // Int<1>{})); auto [tAgA, tAsA] =
  //     tma_partition(tma_a, get<2>(cluster_coord), get<2>(cluster_layout),
  //                   group_modes<0, 3>(tCsA),
  //                   group_modes<0, 3>(tCgA)); // (TMA_TILE, k), (TMA_TILE, P)
  // auto [tB1gB1, tB1sB1] =
  //     tma_partition(tma_b1, get<1>(cluster_coord), get<1>(cluster_layout),
  //                   group_modes<0, 3>(tCsB1), group_modes<0, 3>(tCgB1));
  // auto [tB2gB2, tB2sB2] =
  //     tma_partition(tma_b2, get<1>(cluster_coord), get<1>(cluster_layout),
  // group_modes<0, 3>(tCsB2), group_modes<0, 3>(tCgB2));
  auto [tAgA, tAsA] =
      tma_partition(tma_a, Int<0>{}, Layout<_1>{}, group_modes<0, 3>(tCsA),
                    group_modes<0, 3>(tCgA)); // (TMA_TILE, k), (TMA_TILE, P)
  assert(size<1>(tAgA) == cute::ceil_div(K, bK));
  auto [tB1gB1, tB1sB1] =
      tma_partition(tma_b1, Int<0>{}, Layout<_1>{}, group_modes<0, 3>(tCsB1),
                    group_modes<0, 3>(tCgB1));
  auto [tB2gB2, tB2sB2] =
      tma_partition(tma_b2, Int<0>{}, Layout<_1>{}, group_modes<0, 3>(tCsB2),
                    group_modes<0, 3>(tCgB2));

  // start the copies g -> s copies here + initialize barrier
  // Use the smem layout pipe dimension as the K pipeline depth
  auto K_PIPE_MAX = size<2>(SmemLayoutA{});
  int tiles_remaining = size<1>(tAgA);
  int tiles_loaded = min(tiles_remaining, K_PIPE_MAX);
  int k_tile = 0;
  // if (cute::thread0()) {
  //   printf("%d,\n", tiles_remaining);
  // }
  // Expected total bytes for A/B1/B2 TMA loads into a single pipe slot
  uint32_t kTmaTransactionBytes =
      uint32_t(sizeof(make_tensor_like(tensor<0>(tAsA))) +
               sizeof(make_tensor_like(tensor<0>(tB1sB1))) +
               sizeof(make_tensor_like(tensor<0>(tB2sB2))));

  int warp_idx = cutlass::canonical_warp_idx_sync();
  int lane_predicate = elect_one_sync();

  uint64_t *tma_barrier = storage.tma_barrier;
  uint64_t *mma_barrier = storage.mma_barrier;

  using ProducerBarrier = cutlass::arch::ClusterTransactionBarrier;
  using ConsumerBarrier = cutlass::arch::ClusterBarrier;
  CUTE_UNROLL
  for (int pipe = 0; pipe < K_PIPE_MAX; pipe++) {
    if (warp_idx == 0 && lane_predicate) {
      ProducerBarrier::init(&tma_barrier[pipe], 1);
      ConsumerBarrier::init(&mma_barrier[pipe], 128); // wg size
    }
  }

  cluster_sync();
  // auto multicast_mask_a =
  //     cute::create_tma_multicast_mask<1>(cluster_layout, cluster_coord);
  // auto multicast_mask_b =
  //     cute::create_tma_multicast_mask<0>(cluster_layout, cluster_coord);
  CUTE_UNROLL
  for (int pipe = 0; pipe < tiles_loaded; pipe++) {
    if (warp_idx == 0 && lane_predicate) {
      if (k_tile < size<1>(tAgA)) {
        ProducerBarrier::arrive_and_expect_tx(&tma_barrier[pipe],
                                              kTmaTransactionBytes);
        copy(tma_a.with(tma_barrier[pipe]), tAgA(_, k_tile), tAsA(_, pipe));
        copy(tma_b1.with(tma_barrier[pipe]), tB1gB1(_, k_tile),
             tB1sB1(_, pipe));
        copy(tma_b2.with(tma_barrier[pipe]), tB2gB2(_, k_tile),
             tB2sB2(_, pipe));
      } else {
        ProducerBarrier::arrive(&tma_barrier[pipe]);
      }
      ++k_tile;
    }
  }
  int tiles_processed = 0;
  tiles_remaining -= tiles_loaded;

  auto writeState = cutlass::PipelineState<K_PIPE_MAX>{};
  auto readState = cutlass::PipelineState<K_PIPE_MAX>{};

  auto silu_and_mul = [](auto lhs, auto rhs) {
    cutlass::epilogue::thread::SiLu<float> silu;
    cutlass::multiplies<float> mul;
    float val = mul(silu(lhs), rhs);
    return TC(val);
    // cutlass::NumericConverter<TC, float> converter;
    // return converter(val);
  };
  CUTE_NO_UNROLL
  while (tiles_processed < size<1>(tAgA)) {
    // wait first on the consumer here to finish
    int read_index = readState.index();
    ProducerBarrier::wait(&tma_barrier[read_index], readState.phase());
    // once it's in the shared memory
    warpgroup_arrive();
    cute::gemm(mma, tCrA(_, _, _, read_index), tCrB1(_, _, _, read_index),
               tCrC1);
    cute::gemm(mma, tCrA(_, _, _, read_index), tCrB2(_, _, _, read_index),
               tCrC2);
    warpgroup_commit_batch();
    warpgroup_wait<0>();
    ConsumerBarrier::arrive(&mma_barrier[read_index]);
    ++tiles_processed;
    ++readState;
    if (warp_idx == 0 && lane_predicate) {
      // write state
      int write_index = writeState.index();
      if (tiles_remaining > 0) {
        ConsumerBarrier::wait(
            &mma_barrier[write_index],
            writeState.phase()); // consumer is finished consuming using the
                                 // mma_barrier at this point, check with phase
        ProducerBarrier::arrive_and_expect_tx(&tma_barrier[write_index],
                                              kTmaTransactionBytes);
        copy(tma_a.with(tma_barrier[write_index]), tAgA(_, k_tile),
             tAsA(_, write_index));
        copy(tma_b1.with(tma_barrier[write_index]), tB1gB1(_, k_tile),
             tB1sB1(_, write_index));
        copy(tma_b2.with(tma_barrier[write_index]), tB2gB2(_, k_tile),
             tB2sB2(_, write_index));
        ++k_tile;
        --tiles_remaining;

      } else {
        ProducerBarrier::arrive(&tma_barrier[write_index]);
      }
      ++writeState;
    }
  }
  // predication for r -> g store: derive per-element global coords directly
  // from the same tiling by partitioning an identity tensor over mC

  auto predicator = make_tensor<bool>(
      make_shape(size<0>(tCgC), size<1>(tCgC), size<2>(tCgC)));
  CUTE_UNROLL
  for (int mma = 0; mma < size<0>(tCgC); ++mma) {
    auto layout_C_TV = mmaC.get_layoutC_TV();
    auto layoutC_TV_tensor = make_counting_tensor(layout_C_TV);
    CUTE_UNROLL
    for (int i = 0; i < size<1>(tCgC); ++i) {
      CUTE_UNROLL
      for (int j = 0; j < size<2>(tCgC); ++j) {
        auto mn_coord = layoutC_TV_tensor(make_coord(threadIdx.x, mma));
        predicator(mma, i, j) = get<0>(mn_coord) < M * N;
      }
    }
  }
  // #if 1
  // if (cute::thread0()) {
  //   print("\n");
  //   print_tensor(predicator);
  //   print("\n");
  // }
  // #endif
  copy_if(predicator, tCrC2, tCgC);
}

template <class TA, class TB, class TC, class Alpha, class Beta>
void cutlass_swiglu(int b, int m, int n, int k, TA *A, TB *B1, TB *B2, TC *C,
                    Alpha alpha, Beta beta, cudaStream_t stream) {
  auto p_shape = make_shape(b, m, n, k);
  auto bM = Int<64>{};
  auto bN = Int<64>{};
  auto bK = Int<32>{};

  auto dA = make_stride(k, Int<1>{}, m * k);
  auto dB1 = make_stride(k, Int<1>{});
  auto dB2 = make_stride(k, Int<1>{});
  auto dC = make_stride(Int<1>{}, m, m * n);

  auto ctaA = make_shape(bM, bK, Int<1>{});
  auto ctaB = make_shape(bN, bK);
  auto ctaC = make_shape(bM, bN, Int<1>{});
  auto P = Int<1>{};

  auto sMemA =
      tile_to_shape(GMMA::Layout_K_SW64_Atom<TA>{}, make_shape(bM, bK, P));
  auto sMemB1 = tile_to_shape(GMMA::Layout_SW64_Atom<TB, GMMA::Major::K>{},
                              make_shape(bN, bK, P));
  auto sMemB2 = tile_to_shape(GMMA::Layout_SW64_Atom<TB, GMMA::Major::K>{},
                              make_shape(bN, bK, P));

  cute::Tensor mA = make_tensor(make_gmem_ptr(A), make_shape(m, k, b), dA);
  cute::Tensor mB1 = make_tensor(make_gmem_ptr(B1), make_shape(n, k), dB1);
  cute::Tensor mB2 = make_tensor(make_gmem_ptr(B2), make_shape(n, k), dB2);

  auto cluster_layout = make_layout(make_shape(4, 4, 1)); // M, N, 1
  Copy_Atom tma_a =
      make_tma_atom(SM90_TMA_LOAD{}, mA, sMemA(_, _, 0), make_shape(bM, bK));
  Copy_Atom tma_b1 =
      make_tma_atom(SM90_TMA_LOAD{}, mB1, sMemB1(_, _, 0), make_shape(bN, bK));
  Copy_Atom tma_b2 =
      make_tma_atom(SM90_TMA_LOAD{}, mB2, sMemB2(_, _, 0), make_shape(bN, bK));
  // Copy_Atom tma_a = make_tma_atom(SM90_TMA_LOAD_MULTICAST{}, mA, sMemA(_, _,
  // 0),
  //                                 make_shape(bM, bK),
  //                                 size<1>(cluster_layout));
  // Copy_Atom tma_b1 = make_tma_atom(SM90_TMA_LOAD_MULTICAST{}, mB1, sMemB1(_,
  // _, 0),
  //                                  make_shape(bN, bK),
  //                                  size<0>(cluster_layout));
  // Copy_Atom tma_b2 = make_tma_atom(SM90_TMA_LOAD_MULTICAST{}, mB2, sMemB2(_,
  // _, 0),
  //                                  make_shape(bN, bK),
  //                                  size<0>(cluster_layout));

  TiledMMA tiled_mma = make_tiled_mma(
      SM90_64x64x16_F32BF16BF16_SS<GMMA::Major::K, GMMA::Major::K>{});
  using SharedStorage = SharedStorage<TA, TB, TB, decltype(sMemA),
                                      decltype(sMemB1), decltype(sMemB2)>;
  dim3 blockDims(size(tiled_mma));
  dim3 clusterDims(1, 1, 1);
  dim3 gridDims(round_up(cute::ceil_div(m, bM), clusterDims.x),
                round_up(cute::ceil_div(n, bN), clusterDims.y),
                round_up(b, clusterDims.z));
  int smem_size = int(sizeof(SharedStorage));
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
  cutlass::Status status = cutlass::launch_kernel_on_cluster(
      params, kernel_ptr, p_shape, ctaA, ctaB, ctaC, A, sMemA, tma_a, B1,
      sMemB1, tma_b1, B2, sMemB2, tma_b2, C, dC, tiled_mma, alpha, beta);
  CUTE_CHECK_LAST();

  if (status != cutlass::Status::kSuccess) {
    printf("Error while executing kernel in %s, %d", __FILE__, __LINE__);
  }
}

void swiglu(custom::Tensor &input, custom::Tensor &gate_weight,
            custom::Tensor &linear_weight, custom::Tensor &output,
            cudaStream_t stream) {

  // input has shape (B, S, D_IN), but needs to be transposed to (S, D_IN, B)
  // gate_weight has shape (D_OUT, D_IN)
  assert(input.dtype == TensorDType::BF16 &&
         gate_weight.dtype == TensorDType::BF16 &&
         linear_weight.dtype == TensorDType::BF16 &&
         output.dtype == TensorDType::BF16);
  int B = input.shape[0];
  int S = input.shape[1];
  int D_IN = input.shape[2];
  int D_OUT = gate_weight.shape[0];
  float alpha = 1.0f;
  float beta = 0.0f;

  cutlass_swiglu<cute::bfloat16_t, cute::bfloat16_t, cute::bfloat16_t, float,
                 float>(B, S, D_OUT, D_IN, input.get_data<cute::bfloat16_t>(),
                        gate_weight.get_data<cute::bfloat16_t>(),
                        linear_weight.get_data<cute::bfloat16_t>(),
                        output.get_data<cute::bfloat16_t>(), alpha, beta,
                        stream);
  CUDA_CHECK(cudaGetLastError());
}
