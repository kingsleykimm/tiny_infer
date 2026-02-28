#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cute/arch/cluster_sm90.hpp>
#include <cute/arch/copy_sm90_tma.hpp>
#include <cute/arch/mma_sm90_gmma.hpp>
#include <cute/atom/mma_atom.hpp>
#include <cute/atom/mma_traits_sm90_gmma.hpp>
#include <cute/config.hpp>
#include <cute/tensor.hpp>
#include <cute/util/type_traits.hpp>
#include <cutlass/arch/barrier.h>
#include <cutlass/arch/memory.h>
#include <cutlass/cluster_launch.hpp>
#include <cutlass/cutlass.h>
#include <cutlass/fast_math.h>
#include <cutlass/numeric_conversion.h>
#include <cutlass/numeric_size.h>
#include <cutlass/pipeline/sm90_pipeline.hpp>
#include <tiny_infer/kernels/common/sm90_utils.cuh>
#include <tiny_infer/kernels/hopper_softmax.hpp>
#include <tiny_infer/utils/dtype.h>
#include <tiny_infer/utils/error.hpp>
#include <tiny_infer/utils/tensor.h>
#include <tiny_infer/utils/utils.h>

using namespace tiny_infer::kernels::hopper_softmax_impl;

namespace tiny_infer {
namespace kernels {
namespace hopper_attention_impl {

struct SoftmaxParams {
  float scale_softmax_log2;
  float scale_softmax;
};

template <class TQ, class TK, class TV, class TP, class SMemLayoutQ, class SmemLayoutK, class SmemLayoutV,
          class SmemLayoutP>
struct SharedStorage {

  cute::array_aligned<TQ, cute::cosize_v<SMemLayoutQ>, 128> Q_arr;
  cute::array_aligned<TK, cute::cosize_v<SmemLayoutK>, 128> K_arr;
  cute::array_aligned<TV, cute::cosize_v<SmemLayoutV>, 128> V_arr;
  cute::array_aligned<TP, cute::cosize_v<SmemLayoutP>, 128> P_arr;

  alignas(16) uint64_t tma_barrier[cute::size<2>(SmemLayoutK{}) + cute::_1{}];
  alignas(16) uint64_t mma_barrier[cute::size<2>(SmemLayoutK{}) + cute::_1{}];
};

template <class Shape_MNKB, class HeadShapes, class CTA_Tiler, class TQ, class SmemLayoutQ, class TK, class SmemLayoutK,
          class TV, class SmemLayoutV, class TO, class TMA_Q, class TMA_K, class TMA_V, class TiledMMAQK,
          class TiledMMAPV, class StrideO, class TP, class TMACopyType, class SmemLayoutP>
__global__ void __launch_bounds__(decltype(cute::size(TiledMMAQK{}))::value)
    device_attention_bf16_fp32(Shape_MNKB p_shape, HeadShapes head_shapes, CTA_Tiler cta_tiler, const TQ *Q_ptr,
                               SmemLayoutQ sQ_layout, CUTE_GRID_CONSTANT TMA_Q const tma_load_q, const TK *K_ptr,
                               SmemLayoutK sK_layout, CUTE_GRID_CONSTANT TMA_K const tma_load_k, const TV *V_ptr,
                               SmemLayoutV sV_layout, CUTE_GRID_CONSTANT TMA_V const tma_load_v, TO *O_ptr,
                               SmemLayoutP sP_layout, TiledMMAQK tiled_mma_qk, TiledMMAPV tiled_mma_pv, StrideO dO,
                               float *lse, float scale) {
  auto [M, N, K, B] = p_shape; // B = batch_size * num_heads
  auto [num_q_heads, num_k_heads] = head_shapes;
  auto [bM, bN, bK, bB] = cta_tiler;
  cute::Tensor mQ = tma_load_q.get_tma_tensor(cute::make_shape(M, K, B));
  cute::Tensor mK = tma_load_k.get_tma_tensor(cute::make_shape(N, K, B / num_q_heads * num_k_heads));
  cute::Tensor mV = tma_load_v.get_tma_tensor(cute::make_shape(K, N, B / num_q_heads * num_k_heads));
  cute::Tensor mO = cute::make_tensor(cute::make_gmem_ptr(O_ptr), cute::make_shape(M, K, B), dO);
  // (bM, bK, bL, k) -> (bM, bK, k)

  int batch_size = B / num_q_heads;
  int batch_idx = blockIdx.z / num_q_heads; // (batch_size * num_q_heads) / num_q_heads
                                            // floor div = current batch_idx
  int q_head_idx = blockIdx.z;
  int k_head_idx = (blockIdx.z % num_q_heads) / (num_q_heads / num_k_heads) + batch_idx * num_k_heads;
  // in the case of GQA, the numerator gets the current q_head, and then we
  // divide by the multiple,
  cute::Tensor gQ =
      cute::local_tile(mQ, cute::make_tile(cute::get<0>(cta_tiler), cute::get<2>(cta_tiler), cute::get<3>(cta_tiler)),
                       cute::make_coord(blockIdx.x, cute::_, q_head_idx))(cute::_, cute::_, 0, cute::_);
  // (bN, bK, bL, n_tiles) -> (bN, bK, n_tiles), with tiler (bN, bK, bB)
  // (bN, bK, n_tiles, k_tiles )
  cute::Tensor gK_nk =
      cute::local_tile(mK, cute::take<1, 4>(cta_tiler),
                       cute::make_coord(cute::_, cute::_, k_head_idx))(cute::_, cute::_, 0, cute::_, cute::_);

  cute::Tensor gV_kn =
      cute::local_tile(mV, cute::take<1, 4>(cta_tiler), cute::make_coord(blockIdx.y, cute::_, k_head_idx))(
          cute::_, cute::_, 0,
          cute::_); // (bK, bN, bL, n_tiles, k_tiles) -> (bK, bN, n_tiles, k_tiles)

  cute::Tensor gO =
      cute::local_tile(mO, cute::make_tile(cute::get<0>(cta_tiler), cute::get<2>(cta_tiler), cute::get<3>(cta_tiler)),
                       cute::make_coord(blockIdx.x, blockIdx.y, q_head_idx))(cute::_, cute::_, 0); // bM, bK
  using SS = SharedStorage<TQ, TK, TV, TP, SmemLayoutQ, SmemLayoutK, SmemLayoutV, SmemLayoutP>;
  extern __shared__ char storage[];
  SS &ss = *reinterpret_cast<SS *>(storage);

  uint64_t *tma_barrier = ss.tma_barrier;
  uint64_t *mma_barrier = ss.mma_barrier;

  cute::Tensor sQ = cute::make_tensor(cute::make_smem_ptr(ss.Q_arr.data()), sQ_layout);
  cute::Tensor sK = cute::make_tensor(cute::make_smem_ptr(ss.K_arr.data()), sK_layout);
  cute::Tensor sV = cute::make_tensor(cute::make_smem_ptr(ss.V_arr.data()), sV_layout);
  cute::Tensor sP = cute::make_tensor(cute::make_smem_ptr(ss.P_arr.data()), sP_layout);

  auto cluster_shape =
      cute::make_layout(cute::make_shape(cute::cluster_shape().x, cute::cluster_shape().y, cute::cluster_shape().z));
  int cta_id = cute::block_rank_in_cluster();
  dim3 cluster_coord = cute::block_id_in_cluster();

  uint2 mapped_cluster_coord = {cta_id % cute::cluster_shape().x, cta_id / cute::cluster_shape().x};

  auto tma_block_q = tma_load_q.get_slice(mapped_cluster_coord.y); // tma_q all share the same x / m dim
  auto tma_block_k = tma_load_k.get_slice(mapped_cluster_coord.x);
  auto tma_block_v = tma_load_v.get_slice(mapped_cluster_coord.x);

  cute::Tensor tQgQ = tma_block_q.partition_S(gQ); // (CPY, CPY_M, CPY_K, K_TILES)
  cute::Tensor tQsQ = tma_block_q.partition_D(sQ); // (CPY, CPY_M, CPY_K, PIPE)
  // initialize barriers

  using ProducerBarrier = cutlass::arch::ClusterTransactionBarrier;
  using ConsumerBarrier = cutlass::arch::ClusterBarrier;

  auto K_PIPE_MAX = cute::size<3>(tQsQ);
  auto NUM_TILES = cute::size<3>(tQgQ);

  bool lane_pred = cute::elect_one_sync();
  int warp_idx = cutlass::canonical_warp_idx_sync();

  uint16_t mcast_mask_q = 0;
  uint16_t mcast_mask_k = 0; // shared with v as well
  constexpr int qKTMaTransBytes =
      cutlass::bits_to_bytes(cute::size<0>(sQ) * cute::size<1>(sQ) * cutlass::sizeof_bits<TQ>::value) +
      cutlass::bits_to_bytes(cute::size<0>(sK) * cute::size<1>(sK) * cutlass::sizeof_bits<TK>::value);
  constexpr int vTmaTransBytes =
      cutlass::bits_to_bytes(cute::size<0>(sV) * cute::size<1>(sV) * cutlass::sizeof_bits<TV>::value);

  for (int n = 0; n < cute::size<1>(cluster_shape); ++n) {
    mcast_mask_q |= uint16_t(1) << cluster_shape(mapped_cluster_coord.x, n, cute::_0{});
  }

  for (int m = 0; m < cute::size<0>(cluster_shape); ++m) {
    mcast_mask_k |= uint16_t(1) << cluster_shape(m, mapped_cluster_coord.y, cute::_0{});
  }
  bool signalling_thread = true;
  int dst_cta_id = 0;
  if (cute::is_same_v<TMACopyType, cute::SM90_TMA_LOAD_MULTICAST> == true) {
    auto [signalling_thread_, dst_cta_id_] = cutlass::detail::spread_arrivals_to_warpgroup(threadIdx.x % 128, warp_idx);
    signalling_thread = signalling_thread_;
    dst_cta_id = dst_cta_id_;
    signalling_thread &= dst_cta_id < cute::size(cluster_shape);
    signalling_thread &= is_same_row_or_col(dst_cta_id, cute::block_id_in_cluster(), cluster_shape);
  }

  SoftmaxParams softmax_params{std::log2f(expf(1 / sqrtf(K))), 1 / sqrtf(K)};
  using Fusion = hopper_softmax_impl::CausalFusion;
  using SoftmaxT = hopper_softmax_impl::Softmax<TP, Fusion, SoftmaxParams>;
  SoftmaxT softmax(softmax_params);
  cute::ThrMMA mmaQK = tiled_mma_qk.get_thread_slice(threadIdx.x);
  cute::ThrMMA mmaPV = tiled_mma_pv.get_thread_slice(threadIdx.x);
  cute::Tensor tQrQ = mmaQK.partition_fragment_A(sQ); // (VEC, THR_M, THR_K, PIPE)
  cute::Tensor tKrK = mmaQK.partition_fragment_B(sK); // (VEC, THR_N, THR_K, PIPE)
  cute::Tensor tPsP = mmaQK.partition_C(sP);
  cute::Tensor tPrP = mmaQK.make_fragment_C(tPsP);
  cute::Tensor tOgO = mmaPV.partition_C(gO);
  cute::Tensor tOrO = mmaPV.make_fragment_C(tOgO);
  cute::Tensor tOrO_buffer = cute::make_fragment_like(tOrO);
  // cute::Tensor tOgO = mmaPV.partition_C(gO);

  // make identity tensor
  cute::Tensor mPcP = cute::make_identity_tensor(cute::make_shape(M, N));
  cute::Tensor gPcP = cute::local_tile(mPcP, cute::make_tile(bM, bN), cute::make_coord(blockIdx.x, cute::_));

  auto state = softmax.init(tOrO, tiled_mma_pv);
  cute::clear(tOrO);
  for (int n_tile = 0; n_tile < cute::ceil_div(N, bN); ++n_tile) {
    cute::clear(tPrP);
    int k_tma_count = 0;
    // int n_tile = blockIdx.y;
    cute::Tensor gK_k = gK_nk(cute::_, cute::_, n_tile, cute::_); // (bN, bK, k_tiles)
    cute::Tensor gV = gV_kn(cute::_, cute::_, n_tile);            // (bK, bN), where N is the inner dimension
    cute::Tensor tKgK = tma_block_k.partition_S(gK_k);            // (CPY, CPY_N, CPY_K, k_tiles)
    cute::Tensor tKsK = tma_block_k.partition_D(sK);              // (CPY, CPY_N, CPY_k ,pipe)
    cute::Tensor tVgV = tma_block_v.partition_S(gV);              // (CPY, CPY_N, CPY_K)
    cute::Tensor tVsV = tma_block_v.partition_D(sV);              // (CPY, CPY_N, CPY_K, pipe)
    // right now sV is in shape (bN, bK), so we stride it
    cute::Tensor tOsV = mmaPV.partition_B(sV);
    cute::Tensor tVrV = mmaPV.make_fragment_B(tOsV); // (THR, M_N, M_K)
    cute::Tensor tPcP = mmaQK.partition_C(gPcP(cute::_, cute::_, n_tile));
    // clear(tOrO_tmp_buffer);
    CUTE_UNROLL
    for (int pipe = 0; pipe < cute::size<2>(sQ) + cute::_1{}; ++pipe) {
      if (warp_idx == 0 && lane_pred) {
        // construct mask here
        int consumer_count = cute::size<0>(cluster_shape) + cute::size<1>(cluster_shape) - 1;
        ProducerBarrier::init(&tma_barrier[pipe], 1);
        ConsumerBarrier::init(&mma_barrier[pipe], consumer_count);
      }
    }
    cute::cluster_sync();

    // if (cute::thread0()) {
    // }
    //   printf("mcast_mask_q: %d\n", mcast_mask_q);
    //   printf("mcast_mask_k: %d\n", mcast_mask_k);
    for (int pipe = 0; pipe < K_PIPE_MAX; ++pipe) {
      if (warp_idx == 0 && lane_pred) {
        if (pipe < NUM_TILES) {
          ProducerBarrier::arrive_and_expect_tx(&tma_barrier[pipe], qKTMaTransBytes);
          cute::copy(tma_load_q.with(tma_barrier[pipe], mcast_mask_q), tQgQ(cute::_, cute::_, cute::_, pipe),
                     tQsQ(cute::_, cute::_, cute::_, pipe));
          cute::copy(tma_load_k.with(tma_barrier[pipe], mcast_mask_k), tKgK(cute::_, cute::_, cute::_, pipe),
                     tKsK(cute::_, cute::_, cute::_, pipe));
        } else {
          ProducerBarrier::arrive(&tma_barrier[pipe]);
        }
      }
    }
    k_tma_count += K_PIPE_MAX;
    int tiles_processed = 0;
    cutlass::PipelineState readState = cutlass::PipelineState<K_PIPE_MAX>{};
    cutlass::PipelineState writeState = cutlass::PipelineState<K_PIPE_MAX>{};
    // if (cute::thread0()) {
    //   print(NUM_TILES);
    //   print("\n");
    // }
    while (tiles_processed < NUM_TILES) {
      int read_index = readState.index();
      ProducerBarrier::wait(&tma_barrier[read_index], readState.phase());
      cute::warpgroup_arrive();
      cute::gemm(tiled_mma_qk, tQrQ(cute::_, cute::_, cute::_, read_index), tKrK(cute::_, cute::_, cute::_, read_index),
                 tPrP);
      cute::warpgroup_commit_batch();
      cute::warpgroup_wait<0>();

      ConsumerBarrier::arrive(&mma_barrier[read_index], dst_cta_id, signalling_thread);
      tiles_processed++;
      ++readState;

      if (warp_idx == 0 && lane_pred) {
        int write_index = writeState.index();
        if (k_tma_count < NUM_TILES) {
          // more tma tiles left to copy over
          ConsumerBarrier::wait(&mma_barrier[write_index], writeState.phase());
          ProducerBarrier::arrive_and_expect_tx(&tma_barrier[write_index], qKTMaTransBytes);
          cute::copy(tma_load_q.with(tma_barrier[write_index], mcast_mask_q),
                     tQgQ(cute::_, cute::_, cute::_, k_tma_count), tQsQ(cute::_, cute::_, cute::_, write_index));
          cute::copy(tma_load_k.with(tma_barrier[write_index], mcast_mask_k),
                     tKgK(cute::_, cute::_, cute::_, k_tma_count), tKsK(cute::_, cute::_, cute::_, write_index));
          k_tma_count++;
        } else {
          ProducerBarrier::arrive(&tma_barrier[write_index]);
        }
        ++writeState;
      }
    }
    // need to drain out the consumer barrier and producerbarriers?

    warpgroup_fence_operand(tPrP);
    // softmax.step(tPrP, mmaQK, tPcP, state, p_shape);
    if (warp_idx == 0 && lane_pred) {
      ProducerBarrier::arrive_and_expect_tx(&tma_barrier[K_PIPE_MAX], vTmaTransBytes);
      cute::copy(tma_load_v.with(tma_barrier[K_PIPE_MAX], mcast_mask_k), tVgV, tVsV);
    }
    auto layout_acc_input =
        c_layout_to_a_layout(tPrP.layout(), cute::shape<1>(typename decltype(mmaPV)::AtomLayoutA_TV{}));
    static_assert(decltype(cute::size<1>(layout_acc_input) == cute::_1{})::value);
    cute::Tensor acc_P_output = cute::make_tensor(tPrP.data(), layout_acc_input);
    cute::Tensor acc_P_input = cute::make_fragment_like<TV>(layout_acc_input);
    // Device-safe max( N - M, 0 ) for KV-cache decode diagonal offset.
    int diag_offset = N - M;
    if (diag_offset < 0)
      diag_offset = 0; // (seq_k - seq_q)
    auto masking_shape = cute::make_shape(M, N, diag_offset);
    softmax.step_interleave_begin(tPrP, tiled_mma_qk, tPcP, state, tOrO, tiled_mma_pv, masking_shape, true);
    CUTE_UNROLL
    for (int i = 0; i < cute::size(acc_P_input); ++i) {
      acc_P_input(i) = static_cast<TV>(acc_P_output(i));
    }
    // perform the PV multiplication
    ProducerBarrier::wait(&tma_barrier[K_PIPE_MAX], 0);

    CUTE_STATIC_ASSERT(cute::rank(acc_P_input) == cute::Int<3>{});

    CUTE_STATIC_ASSERT(cute::rank(acc_P_input) == cute::Int<3>{});
    CUTE_STATIC_ASSERT(cute::rank(tVrV) == cute::Int<3>{});
    cute::clear(tOrO_buffer);
    cute::warpgroup_arrive();
    cute::gemm(tiled_mma_pv, acc_P_input, tVrV, tOrO_buffer);
    cute::warpgroup_commit_batch();
    cute::warpgroup_wait<0>();

    warpgroup_fence_operand(tOrO_buffer);
    for (int o_ind = 0; o_ind < cute::size(tOrO); o_ind++) {
      tOrO(o_ind) += tOrO_buffer(o_ind);
    }
  }

  // if (cute::thread0()) {
  //   print_tensor(tOrO);
  // }
  cute::Tensor mLse = cute::make_tensor(cute::make_gmem_ptr(&lse[0]), cute::make_shape(M, N, B),
                                        cute::make_stride(cute::_1{}, cute::_0{}, M));
  cute::Tensor gLse =
      cute::local_tile(mLse, cute::make_tile(bM, cute::_1{}, cute::_1{}), cute::make_coord(cute::_, cute::_, cute::_))(
          cute::_, cute::_, cute::_0{}, blockIdx.x, cute::_0{}, blockIdx.z);
  CUTE_STATIC_ASSERT(cute::rank(gLse) == 2);
  CUTE_STATIC_ASSERT(cute::size<1>(gLse) == 1);
  // once gLse is of shape (M, 1), then we can partition according to the thrmma
  // to get our thread local slice of the M
  cute::Tensor tOgLse = mmaQK.partition_C(gLse); // (VEC, VEC_M, VEC_N = 1)
  cute::Tensor lse_output = softmax.tail(state, tOrO, tiled_mma_pv);
  // if (cute::thread0()) {
  //   print_tensor(lse_output);
  // }
  // each thread has their own disjoint copy of rLse, but we only want threads
  // that have N = 0 in acc_layout_mn to store

  cute::Tensor cO = cute::make_identity_tensor(cute::make_shape(bM, bN));
  cute::Tensor tOcO = mmaQK.partition_C(cO); // (vec, v_m, v_n) -> (bM, bN)

  if (cute::get<1>(tOcO(cute::_0{})) == 0) { // if first value has bN = 0, so we avoid repeated stores
    auto tOgLse_mn = cute::make_tensor(tOgLse.data(), layout_acc_mn(tiled_mma_qk, tOgLse.layout()));
    auto tOcO_mn = cute::make_tensor(tOcO.data(), layout_acc_mn(tiled_mma_qk, tOcO.layout()));
    for (int m = 0; m < cute::size<0>(tOgLse_mn); m++) {
      bool pred = cute::get<0>(tOcO_mn(m, cute::_0{})) + blockIdx.x * bM < M;
      if (pred) {
        tOgLse_mn(m, cute::_0{}) = lse_output(m);
      }
    }
  }
  auto mO_id = cute::make_identity_tensor(cute::make_shape(M, K));
  auto gO_id = cute::local_tile(mO_id, cute::make_tile(bM, bK), cute::make_coord(blockIdx.x, blockIdx.y),
                                cute::Step<cute::_1, cute::_1>{});
  auto rO_id = mmaPV.partition_C(gO_id);

  // if (cute::thread0()) {
  //   print_tensor(rO_id);
  //   print_tensor(tOrO);
  // }

  cutlass::NumericConverter<TO, TP> converter;
  CUTE_UNROLL
  for (int ind = 0; ind < cute::size(tOrO); ++ind) {
    auto global_O_coord = rO_id(ind);
    bool pred = cute::get<0>(global_O_coord) < M && cute::get<1>(global_O_coord) < K;
    cutlass::arch::global_store<TO, sizeof(TO)>(converter(tOrO(ind)), &tOgO(ind), pred);
  }
}

template <class TQ, class TK, class TV, class TO>
void kernel_attention(TQ *Query, TK *Key, TV *Value, TO *Output, float *lse, int B, int num_q_heads, int num_k_heads,
                      int M, int K, int N, cudaStream_t stream) {
  NvtxRange range("hopper_attention");
  HOST_ASSERT(num_q_heads >= num_k_heads && num_q_heads % num_k_heads == 0,
              "hopper_attention.cu: kernel_attention expects num_q_heads >= num_k_heads and divisible");
  auto bM = cute::Int<64>{};
  auto bN = cute::Int<32>{};
  auto bK = cute::Int<32>{};
  float scale = static_cast<float>(sqrt(K));
  auto p_shape = cute::make_shape(M, N, K, B * num_q_heads);
  auto head_shapes = cute::make_tuple(num_q_heads, num_k_heads);
  auto cta_tiler = cute::make_shape(bM, bN, bK, cute::_1{});
  // make tensors have shape (X, K, num_heads * batch), so blockIdx.z is also
  // this batch
  auto dQ = cute::make_stride(K, cute::Int<1>{}, M * K);
  auto dK = cute::make_stride(K, cute::Int<1>{}, N * K);
  auto dV = cute::make_stride(cute::_1{}, K, N * K);
  auto dO = cute::make_stride(K, cute::_1{}, M * K);
  auto mQ = cute::make_tensor(Query, cute::make_shape(M, K, B * num_q_heads), dQ);
  auto mK = cute::make_tensor(Key, cute::make_shape(N, K, B * num_k_heads), dK);
  auto mV = cute::make_tensor(Value, cute::make_shape(K, N, B * num_k_heads), dV);

  auto P = cute::Int<1>{};
  auto sMemQ = cute::tile_to_shape(cute::GMMA::Layout_K_SW64_Atom<TQ>{}, cute::make_shape(bM, bK, P),
                                   cute::Step<cute::_2, cute::_1, cute::_3>{});
  auto sMemK = cute::tile_to_shape(cute::GMMA::Layout_K_SW64_Atom<TK>{}, cute::make_shape(bN, bK, P),
                                   cute::Step<cute::_2, cute::_1, cute::_3>{});
  auto sMemV = cute::tile_to_shape(cute::GMMA::Layout_MN_SW64_Atom<TV>{}, cute::make_shape(bK, bN),
                                   cute::Step<cute::_2, cute::_1>{});
  auto sMemP = cute::tile_to_shape(cute::GMMA::Layout_K_SW64_Atom<float>{}, cute::make_shape(bM, bN),
                                   cute::Step<cute::_2, cute::_1>{});

  auto ctaQ = cute::make_tile(bM, bK, 1); // used for O as well
  auto ctaK = cute::make_tile(bN, bK, 1); // used for V as well

  using TMACopyQ = cute::SM90_TMA_LOAD_MULTICAST;
  using TMACopyK = cute::SM90_TMA_LOAD_MULTICAST;

  const auto cluster_layout = cute::make_shape(cute::Int<1>{}, cute::Int<1>{}, cute::Int<1>{});
  cute::TiledCopy tma_q = cute::make_tma_copy(TMACopyQ{}, mQ, sMemQ(cute::_, cute::_, 0), cute::make_shape(bM, bK),
                                              cute::size<0>(cluster_layout)); // tma axis is along M dimension
  cute::TiledCopy tma_k = cute::make_tma_copy(TMACopyK{}, mK, sMemK(cute::_, cute::_, 0), cute::make_shape(bN, bK),
                                              cute::size<1>(cluster_layout));
  cute::TiledCopy tma_v =
      cute::make_tma_copy(TMACopyK{}, mV, sMemV, cute::make_shape(bK, bN), cute::size<1>(cluster_layout));

  constexpr auto tiled_mma_qk = cute::make_tiled_mma(
      cute::SM90_64x16x16_F32BF16BF16_SS<cute::GMMA::Major::K, cute::GMMA::Major::K>{}); // QK^T atom - Q: (M,
                                                                                         // K), K: (N, K)
  constexpr auto tiled_mma_pv =
      cute::make_tiled_mma(cute::SM90_64x16x16_F32BF16BF16_RS<cute::GMMA::Major::K, cute::GMMA::Major::MN>{});
  CUTE_STATIC_ASSERT(cute::size(tiled_mma_pv) == cute::size(tiled_mma_qk));
  using SharedStorage_ =
      SharedStorage<TQ, TK, TV, float, decltype(sMemQ), decltype(sMemK), decltype(sMemV), decltype(sMemP)>;
  int smem_size = int(sizeof(SharedStorage_));
  dim3 blockDims(cute::size(tiled_mma_qk));
  dim3 clusterDims(cute::size<0>(cluster_layout), cute::size<1>(cluster_layout), cute::size<2>(cluster_layout));
  dim3 gridDims(cute::round_up(cute::ceil_div(M, bM), clusterDims.x),
                cute::round_up(cute::ceil_div(K, bK), clusterDims.y), cute::round_up(B * num_q_heads, clusterDims.z));
  cutlass::ClusterLaunchParams params = {gridDims, blockDims, clusterDims, smem_size, stream};
  const void *kernel_ptr = reinterpret_cast<const void *>(
      &device_attention_bf16_fp32<decltype(p_shape), decltype(head_shapes), decltype(cta_tiler), TQ, decltype(sMemQ),
                                  TK, decltype(sMemK), TV, decltype(sMemV), TO, decltype(tma_q), decltype(tma_k),
                                  decltype(tma_v), decltype(tiled_mma_qk), decltype(tiled_mma_pv), decltype(dO), float,
                                  TMACopyQ, decltype(sMemP)>);

  CUTE_CHECK_ERROR(cudaFuncSetAttribute(kernel_ptr, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));
  cutlass::launch_kernel_on_cluster(params, kernel_ptr, p_shape, head_shapes, cta_tiler, Query, sMemQ, tma_q, Key,
                                    sMemK, tma_k, Value, sMemV, tma_v, Output, sMemP, tiled_mma_qk, tiled_mma_pv, dO,
                                    lse, scale);
  CUDA_SYNC_DEBUG();
  CUDA_CHECK(cudaGetLastError());

  // CUDA_CHECK(cudaDeviceSynchronize());
}

inline void cutlass_attention_bf16_fp32(at::Tensor &Query, at::Tensor &Key, at::Tensor &Value,
                                        at::Tensor &O, at::Tensor &lse, cudaStream_t stream) {
  int B = Query.size(0);
  int num_q_heads = Query.size(1);
  int num_k_heads = Key.size(1);
  int M = Query.size(2);
  int K = Query.size(3);
  int N = Key.size(2);
  HOST_ASSERT(dtype_of(Query) == c10::ScalarType::BFloat16 && dtype_of(Key) == c10::ScalarType::BFloat16 && dtype_of(Value) == c10::ScalarType::BFloat16 &&
                  dtype_of(O) == c10::ScalarType::BFloat16 && dtype_of(lse) == c10::ScalarType::Float,
              "hopper_attention.cu: cutlass_attention_bf16_fp32 expects BF16 Q/K/V/O and FP32 lse tensors");

  kernel_attention(Query.data_ptr<cute::bfloat16_t>(), Key.data_ptr<cute::bfloat16_t>(),
                   Value.data_ptr<cute::bfloat16_t>(), O.data_ptr<cute::bfloat16_t>(), lse.data_ptr<float>(), B,
                   num_q_heads, num_k_heads, M, K, N, stream);
  CUDA_CHECK(cudaGetLastError());
}

} // namespace hopper_attention_impl
} // namespace kernels
} // namespace tiny_infer

// should taken in padding mask
