#include "../utils/utils.h"
#include "cute/algorithm/functional.hpp"
#include "cute/algorithm/tensor_algorithms.hpp"
#include "cute/arch/copy_sm90_tma.hpp"
#include "cute/layout.hpp"
#include "cutlass/detail/helper_macros.hpp"
#include "cutlass/epilogue/thread/linear_combination_sigmoid.h"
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
  array_aligned<ElemA, cosize_v<SmemLayoutA>> sMemA;
  array_aligned<ElemB1, cosize_v<SmemLayoutB1>> sMemB1;
  array_aligned<ElemB2, cosize_v<SmemLayoutB2>> sMemB2;

  uint64_t tma_barrier[size<2>(SmemLayoutA{})]; // size of pipes to load into
  uint64_t mma_barrier[size<2>(SmemLayoutA{})];
};

// Alpha, Beta are implicitly 1
template <class ProblemShape, class CTATiler, class TA, class SmemLayoutA,
          class TmaA, class TB1, class SmemLayoutB1, class TmaB1, class TB2,
          class SmemLayoutB2, class TmaB2, class TC, class CStride,
          class TiledMMA, class Alpha, class Beta>
__global__ inline __launch_bounds__(decltype(size(
    TiledMMA{}))::value) void kernel_swiglu(ProblemShape shape_BMNK,
                                            CTATiler cta_tiler, TA *A,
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

  auto [B, M, N, K] = shape_BMNK;

  cute::Tensor mA = tma_a.get_tma_tensor(make_shape(B, M, K));
  cute::Tensor mB1 = tma_b1.get_tma_tensor(make_shape(B, N, K));
  cute::Tensor mB2 = tma_b2.get_tma_tensor(make_shape(B, N, K));
  cute::Tensor mC = make_tensor(make_gmem_ptr(C), make_shape(B, M, N), dC);

  auto cta_coord = make_coord(blockIdx.z, blockIdx.x, blockIdx.y, _);
  // cta_tiler has shape (1, bM, bN, bK)
  //
  cute::Tensor gA = local_tile(mA, cta_tiler, cta_coord, Step<_1, _1, X, _1>{})(
      0, _, _, _); // (1, M, K, k)
  cute::Tensor gB1 =
      local_tile(mB1, cta_tiler, cta_coord,
                 Step<_1, X, _1, _1>{})(0, _, _, _); // (1, N, K, k)
  cute::Tensor gB2 =
      local_tile(mB2, cta_tiler, cta_coord, Step<_1, X, _1, _1>{})(0, _, _, _);
  cute::Tensor gC = local_tile(mC, cta_tiler, cta_coord,
                               Step<_1, _1, _1, X>{})(0, _, _); //  (M, N)

  extern __shared__ char shared_memory[];
  using SharedStorage =
      SharedStorage<TA, TB1, TB2, SmemLayoutA, SmemLayoutB1, SmemLayoutB2>;
  SharedStorage &storage = *reinterpret_cast<SharedStorage *>(shared_memory);

  cute::Tensor sA = make_tensor(make_smem_ptr(storage.sMemA.data()),
                                SmemLayoutA{}); // (bM, bK, pipe)
  cute::Tensor sB1 = make_tensor(make_smem_ptr(storage.sMemB1.data()),
                                 SmemLayoutB1{}); // (bN, bK, pipe)
  cute::Tensor sB2 =
      make_tensor(make_smem_ptr(storage.sMemB2.data()), SmemLayoutB2{});

  ThrMMA mmaC =
      mma.get_slice(threadIdx.x); // (MMA, MMA_M, MMA_N, pipe) because that will
                                  // be the shape constructed
  cute::Tensor tCsA = mmaC.partition_A(sA);   // (MMA, MMA_M, MMA_K, pipe)
  cute::Tensor tCgA = mmaC.partition_A(gA);   // (MMA, MMA_M, MMA_K)
  cute::Tensor tCsB1 = mmaC.partition_B(sB1); // (MMA, MMA_N, MMA_K, pipe)
  cute::Tensor tCgB1 = mmaC.partition_B(gB1); // (MMA, MMA_N, MMA_K)
  cute::Tensor tCsB2 = mmaC.partition_B(sB2);
  cute::Tensor tCgB2 = mmaC.partition_B(gB2);
  cute::Tensor tCgC = mmaC.partition_C(gC);

  cute::Tensor tCrA = mmaC.make_fragment_A(tCsA); // (MMA, MMA_M, MMA_N, pipe)
  cute::Tensor tCrB1 = mmaC.make_fragment_B(tCsB1);
  cute::Tensor tCrB2 = mmaC.make_fragment_B(tCsB2);
  cute::Tensor tCrC1 = mmaC.make_fragment_C(tCgC);
  cute::Tensor tCrC2 = mmaC.make_fragment_C(tCgC);
  // cute::Tensor tCrC = mmaC.make_fragment_C(tCgC);

  auto vmnk_shape = mmaC.thr_vmnk_;

  clear(tCrC1);
  clear(tCrC2);
  // clear(tCrC);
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
      tma_partition(tma_a, Int<0>{}, Layout<_1>{}, group_modes<0, 2>(sA),
                    group_modes<0, 2>(gA)); // (TMA_TILE, k), (TMA_TILE, P)
  auto [tB1gB1, tB1sB1] =
      tma_partition(tma_b1, Int<0>{}, Layout<_1>{}, group_modes<0, 2>(sB1),
                    group_modes<0, 2>(gB1));
  auto [tB2gB2, tB2sB2] =
      tma_partition(tma_b2, Int<0>{}, Layout<_1>{}, group_modes<0, 2>(sB2),
                    group_modes<0, 2>(gB2));

  // start the copies g -> s copies here + initialize barrier
  auto K_PIPE_MAX = size<1>(tAsA);
  auto K_TILES = size<1>(tAgA);
  int k_tile = 0;
  uint32_t kTmaTransactionBytes = sizeof(TA) * CUTE_STATIC_V(size<0>(tAsA)) +
                                  sizeof(TB1) * CUTE_STATIC_V(size<0>(tB1sB1)) +
                                  sizeof(TB2) * CUTE_STATIC_V(size<0>(tB2sB2));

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
  for (int pipe = 0; pipe < K_PIPE_MAX; pipe++) {
    if (warp_idx == 0 && lane_predicate) {

      ProducerBarrier::arrive_and_expect_tx(&tma_barrier[pipe],
                                            kTmaTransactionBytes);
      copy(tma_a.with(tma_barrier[pipe]), tAgA(_, k_tile), tAsA(_, k_tile));
      copy(tma_b1.with(tma_barrier[pipe]), tB1gB1(_, k_tile),
           tB1sB1(_, k_tile));
      copy(tma_b2.with(tma_barrier[pipe]), tB2gB2(_, k_tile),
           tB2sB2(_, k_tile));
      if (K_TILES > 0) {
        k_tile++;
      }
      K_TILES--;
    }
  }

  auto writeState = cutlass::PipelineState<K_PIPE_MAX>{};
  auto readState = cutlass::PipelineState<K_PIPE_MAX>{};

  auto silu_and_mul = [](auto lhs, auto rhs) {
    cutlass::epilogue::thread::SiLu<TC> silu;
    cutlass::multiplies<TC> mul;
    return mul(silu(lhs), rhs);
  };
  CUTE_NO_UNROLL
  while (K_TILES > -K_PIPE_MAX) {
    // wait first on the consumer here to finish
    int read_index = readState.index();
    ProducerBarrier::wait(&tma_barrier[read_index], readState.phase());
    // once it's in the shared memory
    warpgroup_arrive();
    cute::gemm(mmaC, tCrA(_, _, _, read_index), tCrB1(_, _, _, read_index),
               tCrC1);
    cute::gemm(mmaC, tCrA(_, _, _, read_index), tCrB2(_, _, _, read_index),
               tCrC2);
    warpgroup_commit_batch();
    warpgroup_wait<0>();
    ConsumerBarrier::arrive(&mma_barrier[read_index]);
    ++readState;
    if (warp_idx == 0 && lane_predicate) {
      // write state
      int write_index = writeState.index();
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
      ++writeState;
    }
    if (K_TILES > 0) {
      k_tile++;
    }
    K_TILES--;
  }
  cute::transform(tCrC1, tCrC2, tCgC, silu_and_mul);
}

template <class TA, class TB, class TC, class Alpha, class Beta>
void cutlass_swiglu(int b, int m, int n, int k, TA *A, TB *B1, TB *B2, TC *C,
                    Alpha alpha, Beta beta, cudaStream_t stream) {
  auto p_shape = make_shape(b, m, n, k);
  auto bM = Int<128>{};
  auto bN = Int<128>{};
  auto bK = Int<64>{};

  // all C-major
  auto dA = make_stride(b * m, 1, m);
  auto dB1 = make_stride(b * n, 1, n);
  auto dB2 = make_stride(b * n, 1, n);
  auto dC = make_stride(b * m, 1, m);

  auto cta_tiler = make_shape(Int<1>{}, bM, bN, bK);
  auto P = Int<4>{};

  auto sMemA = tile_to_shape(GMMA::Layout_SW128_Atom<TA, GMMA::Major::MN>{},
                             make_shape(bM, bK, P));
  auto sMemB1 = tile_to_shape(GMMA::Layout_SW128_Atom<TB, GMMA::Major::MN>{},
                              make_shape(bN, bK, P));
  auto sMemB2 = tile_to_shape(GMMA::Layout_SW128_Atom<TB, GMMA::Major::MN>{},
                              make_shape(bN, bK, P));

  cute::Tensor mA = make_tensor(A, make_shape(b, m, k), dA);
  cute::Tensor mB1 = make_tensor(B1, make_shape(b, n, k), dB1);
  cute::Tensor mB2 = make_tensor(B2, make_shape(b, n, k), dB2);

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
      SM90_64x64x16_F32BF16BF16_SS<GMMA::Major::MN, GMMA::Major::MN>{});
  using SharedStorage = SharedStorage<TA, TB, TB, decltype(sMemA),
                                      decltype(sMemB1), decltype(sMemB2)>;
  dim3 blockDims(size(tiled_mma));
  dim3 clusterDims(4, 4, 1);
  dim3 gridDims(round_up(cute::ceil_div(m, bM), clusterDims.x),
                round_up(cute::ceil_div(n, bN), clusterDims.y),
                round_up(b, clusterDims.z));
  int smem_size = int(sizeof(SharedStorage));
  cutlass::ClusterLaunchParams params = {gridDims, blockDims, clusterDims,
                                         smem_size, stream};

  void const *kernel_ptr = reinterpret_cast<void const *>(
      &kernel_swiglu<decltype(p_shape), decltype(cta_tiler), TA,
                     decltype(sMemA), decltype(tma_a), TB, decltype(sMemB1),
                     decltype(tma_b1), TB, decltype(sMemB2), decltype(tma_b2),
                     TC, decltype(dC), decltype(tiled_mma), Alpha, Beta>);
  CUTE_CHECK_ERROR(cudaFuncSetAttribute(
      kernel_ptr, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));
  cutlass::Status status = cutlass::launch_kernel_on_cluster(
      params, kernel_ptr, p_shape, cta_tiler, A, sMemA, tma_a, B1, sMemB1,
      tma_b1, B2, sMemB2, tma_b2, C, dC, tiled_mma, alpha, beta);
  CUTE_CHECK_LAST();

  if (status != cutlass::Status::kSuccess) {
    printf("Error while executing kernel in %s, %d", __FILE__, __LINE__);
  }
}

void swiglu(custom::Tensor &input, custom::Tensor &gate_weight,
            custom::Tensor &linear_weight, custom::Tensor &output,
            cudaStream_t stream) {

  // input has shape (B, S, D_IN)
  // gate_weight has shape (D_IN, D_OUT)
  assert(input.dtype == TensorDType::BF16 &&
         gate_weight.dtype == TensorDType::BF16 &&
         linear_weight.dtype == TensorDType::BF16 &&
         output.dtype == TensorDType::BF16);
  int B = input.shape[0];
  int S = input.shape[1];
  int D_IN = input.shape[2];
  int D_OUT = gate_weight.shape[1];
  float alpha = 1.0f;
  float beta = 0.0f;

  cutlass_swiglu<cutlass::bfloat16_t, cutlass::bfloat16_t, float, float, float>(
      B, S, D_OUT, D_IN, input.get_data<cutlass::bfloat16_t>(),
      gate_weight.get_data<cutlass::bfloat16_t>(),
      linear_weight.get_data<cutlass::bfloat16_t>(), output.get_data<float>(),
      alpha, beta, stream);
  CUDA_CHECK(cudaGetLastError());
}