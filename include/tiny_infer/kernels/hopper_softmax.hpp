#pragma once
#include <cute/tensor.hpp>
#include <cutlass/cutlass.h>

#include <cute/algorithm/fill.hpp>
#include <cute/algorithm/tensor_algorithms.hpp>
#include <cute/config.hpp>
#include <cute/numeric/integer_sequence.hpp>
#include <cute/tensor_impl.hpp>
#include <cutlass/detail/helper_macros.hpp>

namespace tiny_infer {
namespace kernels {
namespace hopper_softmax_impl {

/* C_Layout is (VEC, MMA1_THR_M, MMA1_THR_N, Rest...)
 AValueShape is the number of values each thread computes
 this function shuffles the C Register Fragment Tile Layout so that the first
 dimension matches the value size of A (VEC_C, MMA1_Thr_M, MMA1_Thr_N, Rest..)
 -> (VEC_A, MMA1_Thr_M, MMA2_Thr_K) the key is that the first two strides remain
 the same, so we still walk along values in a tile the same way, and along the
 M_tile in the same way, since this is the A layout so the M dimension should be
 transferred over, as it is not the inner dimension. If this was to B, we would
 just keep the n layout stride the same.

 If VEC_C > VEC_A, then we push those into the inner (K) dimension tiling, since
 that's the only place left to put it. The (2, 1) dimension is also the slowest
 dimension.
*/
template<typename CLayout, typename AValueShape>
CUTE_DEVICE auto constexpr c_layout_to_a_layout(CLayout const& c, AValueShape const& a) {
  return cute::make_layout(
    cute::make_shape(a, cute::shape<1>(c), cute::make_shape(cute::shape<2>(c), cute::size<0>(c) / cute::size(a))),
    cute::make_stride(cute::stride<0>(c), cute::stride<1>(c), cute::make_stride(cute::stride<2>(c), cute::size<2>(a) * cute::stride<0,2>(c))));
}

template<typename T, typename Fn>
CUTE_DEVICE constexpr typename T::value_type reduce(T const& t, Fn fn) {
  if constexpr (decltype(cute::size(t) % cute::_2{} == cute::_0{})::value)  {
    auto partial = cute::make_tensor<typename T::value_type>(cute::size(t) / cute::_2{});
    CUTE_UNROLL
    for (int i = 0; i < cute::size(partial); i++) {
      partial(i) = fn(t(i), t(i + cute::size(partial)));
    }
    return reduce(partial, fn);
  } else {
    auto result = t(cute::_0{});
    CUTE_UNROLL
    for (int i = 1; i < cute::size(t); i++) {
      result = fn(result, t(i));
    }
    return result;
  }
}


template<typename Threshold, typename Source, typename Reference>
inline auto __device__ constexpr layout_separate(Threshold const& thr,
        Source const& src, Reference const& ref) {
    auto lt = cute::filter(cute::transform_layout(src, ref, [&](auto const& s, auto const& r) {
        if constexpr(decltype(r < thr)::value) {
            return s;
        } else {
            return cute::make_layout(cute::_1{}, cute::_0{});
        }
    }));
    auto ge = cute::filter(cute::transform_layout(src, ref, [&](auto const& s, auto const& r) {
        if constexpr(decltype(r >= thr)::value) {
            return s;
        } else {
            return cute::make_layout(cute::_1{}, cute::_0{});
        }
    }));
    return cute::make_layout(lt, ge);
}

// the reference layout here is how the per-thread value are tiled in the A
// operand - the strides are purposefully built so that the strides that are
// less than M are the ones that walk the M-axis, while ones greater than M must
// walk the K-axis. Regardless, it gives the per-thread value layout in acc as
// the replacement. this creates two disjoint layouts that both still have the
// TV mapping to the specific value, it's just in either M or K now.
template <typename TiledMma, typename Acc>
inline auto __device__ constexpr layout_op_mk_v(TiledMma const &tiled_mma,
                                                Acc const &acc) {
  return layout_separate(cute::get<0>(typename TiledMma::Shape_MNK{}), cute::get<0>(acc),
                         cute::stride<1>(typename TiledMma::LayoutA_TV{}));
}

template <typename TiledMma, typename Acc>
inline auto __device__ constexpr tensor_op_mk_v(TiledMma const &tiled_mma,
                                                Acc &&acc) {
  return cute::make_tensor(acc.data(), layout_op_mk_v(tiled_mma, acc.layout()));
}

// TV_layouts are rank 2 with (Threads, Values) -> (M, K) output space
template <class Element, class Accumulator, class OperandLayout_TV>
CUTE_DEVICE auto make_acc_into_op(Accumulator const &acc,
                                  OperandLayout_TV const &operand_layout_tv) {
  cute::Tensor operand = cute::make_fragment_like<Element>(
      c_layout_to_a_layout(acc.layout(), cute::shape<1>(operand_layout_tv)));
  cute::Tensor operand_as_acc = cute::make_tensor(operand.data(), acc.layout());

  cute::copy(acc,
       operand_as_acc); // first copy accumulator tensor into the operand_as_acc
                        // shell, which has shape (VEC, THR_M, THR_N, Rest)
  // could add FP8 support later
}

// (acc_to_op) rewrite the layout of the tPrP accumulator register into the A
// operator register format

template<typename TiledMma, typename Acc>
inline auto __device__ constexpr layout_acc_mn(TiledMma const& tiled_mma, Acc const& acc) {
    auto separated = layout_separate(cute::get<0>(typename TiledMma::Shape_MNK{}),
            cute::get<0>(acc), cute::stride<1>(typename TiledMma::LayoutC_TV{}));
    auto V_M = cute::get<0>(separated);
    auto V_N = cute::get<1>(separated);
    return cute::make_layout(cute::make_layout(V_M, cute::get<1>(acc)), cute::make_layout(V_N, cute::get<2>(acc)));
}
template <typename TiledMMA>
CUTE_DEVICE auto constexpr reduction_target_n(TiledMMA const &tiled_mma) {
  auto separated =
      layout_separate(cute::get<0>(typename TiledMMA::Shape_MNK{}),
                      cute::make_layout(cute::shape<0>(typename TiledMMA::LayoutC_TV{})),
                      cute::stride<0>(typename TiledMMA::LayoutC_TV{}));
  // again performs a split, but this time splits the thread axis of the
  // TiledMMA atom across M, and then returns the filtered layouts inside
  // LayoutC_threads that describe how to move in N
  return cute::get<1>(separated);
}

struct CausalFusion {

  template <class AccQK, class IndexQK, class ProblemSize>
  CUTE_DEVICE void before_softmax(AccQK &acc_qk, IndexQK const &index_qk,
                                  ProblemSize const &problem_size) {
    auto N_q = cute::get<0>(problem_size);
    auto N_k = cute::get<1>(problem_size);
    int diag_offset = 0;
    if constexpr (decltype(cute::rank(problem_size))::value >= 3) {
      diag_offset = static_cast<int>(cute::get<2>(problem_size));
    }
    CUTE_UNROLL
    for (int i = 0; i < cute::size(acc_qk); ++i) {
      auto pos = index_qk(i);
      // pos = (q_idx, k_idx) in the local (M, N) tile coordinate system.
      // Apply diagonal offset so causal comparisons are in global coordinates.
      int q_idx = static_cast<int>(cute::get<0>(pos));
      int k_idx = static_cast<int>(cute::get<1>(pos));
      if ((q_idx + diag_offset) < k_idx || q_idx >= static_cast<int>(N_q) ||
          k_idx >= static_cast<int>(N_k)) {
        acc_qk(i) = -INFINITY;
      }
    }
  }
};



template <class ElementAccumulator, class Fusion, class Params> struct Softmax {

  Params const &params;
  CUTE_DEVICE Softmax(Params const &params) : params(params) {}

  using SumType = float;
  using MaxType = ElementAccumulator;

  template <class AccPV, class TiledMMAPV>
  CUTE_DEVICE auto init(AccPV const &acc_pv, TiledMMAPV const &tiled_mma_pv) {
    cute::Tensor s_max = cute::make_fragment_like<MaxType>(cute::size<0>(layout_acc_mn(tiled_mma_pv, acc_pv.layout())));
    cute::Tensor a_sum = cute::make_fragment_like<SumType>(s_max);
    cute::fill(s_max, -INFINITY);
    cute::fill(a_sum, float(0));
    return cute::make_tuple(s_max, a_sum);
  }

  CUTE_DEVICE float overload_exp2(float f) { return ::exp2f(f); }

  // CUTE_DEVICE cute::half_t overload_exp2(cute::half_t f) {
  //   auto a = f.raw();
  //   decltype(a) d;
  //   asm("ex2.approx.f16 %0, %1;" : "=h"(d) : "h"(a));
  //   return cute::half_t::bitcast(d);
  // }

  CUTE_DEVICE float overload_max(float a, float b) { return ::max(a, b); }

  CUTE_DEVICE cute::half_t overload_max(cute::half_t a, cute::half_t b) {
    return cute::half_t{__hmax_nan(a.to_half(), b.to_half())};
  }

  CUTE_DEVICE half overload_to_native(cute::half_t f) { return f.to_half(); }
  CUTE_DEVICE float overload_to_native(float f) { return f; }

  template <class AccQK, class TiledMMAQK, class CountQK, class State,
            class ProblemShape>
  CUTE_DEVICE auto step(AccQK &acc_qk, TiledMMAQK const &tiled_mma_qk,
                        CountQK const &count_qk, State &state,
                        ProblemShape const &problem_shape) {
    Fusion{}.before_softmax(acc_qk, count_qk, problem_shape);
    cute::Tensor acc_qk_mn = cute::make_tensor(
        acc_qk.data(),
        layout_acc_mn(tiled_mma_qk,
                      acc_qk.layout())); // acc_qk with new layout split (V_M,
                                         // THR_M), (V_N, THR_N)
    auto reduction_target_qk = reduction_target_n(
        tiled_mma_qk); // only has the N strides of threads in C_TV
    constexpr int red_rank = decltype(cute::rank(reduction_target_qk))::value;

    auto &s_max = cute::get<0>(state);
    auto &a_sum = cute::get<1>(state);

    // so the whole point of doing mn separation was to be able to accurately
    // index into the (m, n) coords of acc_qk here
    CUTE_UNROLL
    for (int i = 0; i < cute::size<0>(acc_qk_mn); ++i) {
      s_max(i) = acc_qk_mn(i, 0);
    } // initialize max buffers with first value from each row
    CUTE_UNROLL
    for (int j = 1; j < cute::size<1>(acc_qk_mn); ++j) {
      CUTE_UNROLL
      for (int i = 0; i < cute::size<0>(acc_qk_mn); ++i) {
        s_max(i) = overload_max(s_max(i), acc_qk_mn(i, j));
      }
    }
    // now our thread specfiic s_maxes are filled, so now we perform per-row
    // maxes across threads, across strides, so that at the end of the for_each
    // the s_max(i) holds row wise max
    cute::for_each(cute::make_seq<red_rank>{},
             [&](auto r) { // for each of the N strides of threads in C_TV
               CUTE_UNROLL
               for (int j = 1; j < cute::shape<r>(reduction_target_qk);
                    j *=
                    2) { // this is now walking the thread reduction per rank
                 CUTE_UNROLL
                 for (int i = 0; i < cute::size<0>(acc_qk_mn); ++i) {
                   s_max(i) = overload_max(
                       s_max(i), MaxType{__shfl_xor_sync(
                                     uint32_t(-1), overload_to_native(s_max(i)),
                                     cute::stride<r>(reduction_target_qk) *
                                         j)}); // using a xor sync with
                 }
               }
             });
    // butterfly reduction is beautiful
    CUTE_UNROLL
    for (int i = 0; i < cute::size<0>(acc_qk_mn); ++i) {
      MaxType local_max = s_max(i) == static_cast<MaxType>(-INFINITY)
                              ? static_cast<MaxType>(0)
                              : s_max(i);
      MaxType scale = static_cast<MaxType>(
          params.scale_softmax_log2); // log2(exp(1 / d_head))) I guess using
                                      // log2 is more stable huh?
      MaxType scale_max =
          scale * local_max; // now it's scale down but in the log

      CUTE_UNROLL
      for (int j = 0; j < cute::size<1>(acc_qk_mn); ++j) {
        acc_qk_mn(i, j) = overload_exp2(scale * acc_qk_mn(i, j) - scale_max);
      }
    }
    CUTE_UNROLL
    for (int i = 0; i < cute::size<0>(acc_qk_mn); ++i) {
      a_sum(i) += SumType{reduce(acc_qk_mn(i, cute::_), cute::plus{})};
    }
  }

  // step_interleave_begin should happen before the second gemm - here we are processing the maxes of acc_qk, but not applying softmax yet, only aplying the online multiplication
  template <class AccQK, class TiledMMAQK,
            class CountQK, class State, class AccPV, class TiledMMAPV,
            class ProblemShape>
  CUTE_DEVICE auto
  step_interleave_begin(AccQK &acc_qk, TiledMMAQK const &tiled_mma_qk,
                        CountQK const &count_qk, State &state, AccPV &acc_pv,
                        TiledMMAPV const &tiled_mma_pv,
                        ProblemShape const &problem_shape, bool kUseFusion = true) {
    if (kUseFusion) {
      Fusion{}.before_softmax(acc_qk, count_qk, problem_shape);
    }
    cute::Tensor acc_qk_mn = cute::make_tensor(
        acc_qk.data(),
        layout_acc_mn(tiled_mma_qk,
                      acc_qk.layout())); // (V_M, THR_M) x (V_N, THR_N)
    cute::Tensor acc_pv_mn = cute::make_tensor(
        acc_pv.data(), layout_acc_mn(tiled_mma_pv, acc_pv.layout()));


    auto reduction_target_qk = reduction_target_n(tiled_mma_qk);
    constexpr int red_rank = decltype(cute::rank(reduction_target_qk))::value;

    static_assert(cute::size<0>(acc_qk_mn) == cute::size<0>(acc_pv_mn));

    auto &s_max = cute::get<0>(state);
    auto &a_sum = cute::get<1>(state);

    // we are going to now process acc_qk_mn and acc_pv_mn simultaneously - we
    // can update our row maxes and row sums inside pv, while keeping the old
    // maxes to perform online softmax
    cute::Tensor s_max_prev = cute::make_fragment_like(s_max);
    CUTE_UNROLL
    for (int i = 0; i < cute::size<0>(acc_qk_mn); ++i) {
      s_max_prev(i) = s_max(i);
    }

    // per-thread value reduction
    CUTE_UNROLL
    for (int j = 0; j < cute::size<1>(acc_qk_mn); ++j) {
      CUTE_UNROLL
      for (int i = 0; i < cute::size<0>(acc_qk_mn); ++i) {
        s_max(i) = overload_max(s_max(i), acc_qk_mn(i, j));
      }
    }

    cute::for_each(cute::make_seq<red_rank>{}, [&](auto r) {
      // perform butterfly reduction by XORing across powers of 2
      CUTE_UNROLL
      for (int j = 1; j < cute::size<r>(reduction_target_qk); j *= 2) {
        CUTE_UNROLL
        for (int i = 0; i < cute::size<0>(acc_qk_mn); ++i) {
          s_max(i) = MaxType{overload_max(
              s_max(i),
              __shfl_xor_sync(uint32_t(-1), overload_to_native(s_max(i)),
                              cute::stride<r>(reduction_target_qk) * j))};
        }
      }
    });


    // now maxes are updated, so we need to perform an update on the acc_pv_mn
    // matrix using online softmax
    CUTE_UNROLL
    for (int i = 0; i < cute::size<0>(acc_pv_mn); ++i) {

      float s_max_cur = s_max(i) == -INFINITY ? 0.0f : s_max(i);
      float scale = ::exp2f((s_max_prev(i) - s_max_cur) * params.scale_softmax_log2);
      a_sum(i) *= scale; // this is the lse on P tile
      CUTE_UNROLL
      for (int j = 0; j < cute::size<1>(acc_pv_mn); ++j) {
        acc_pv_mn(i, j) *= scale; // correction
      }
    }

    // once maxes have been processed and updated, we can now perform softmax on P and update our sums
    CUTE_UNROLL
    for (int i = 0; i < cute::size<0>(acc_qk_mn); ++i) {
      float local_max = (s_max(i) == -INFINITY) ? 0.f : s_max(i);
      float scale_max = local_max * params.scale_softmax_log2;
      CUTE_UNROLL
      for(int j = 0; j < cute::size<1>(acc_qk_mn); ++j) {
        acc_qk_mn(i, j) = ::exp2f(params.scale_softmax_log2 * acc_qk_mn(i, j) - scale_max);
        a_sum(i) += acc_qk_mn(i, j);
      }
    }

    // now we can multiply on V
  } 

  template <typename State, typename Acc, typename TiledMMA>
  CUTLASS_DEVICE auto tail(State &state, Acc  &acc_pv,
                        TiledMMA const &tiled_mma_pv) {

    auto acc_pv_mn = cute::make_tensor(acc_pv.data(),
                                 layout_acc_mn(tiled_mma_pv, acc_pv.layout()));
    auto &s_max = cute::get<0>(state);
    auto &a_sum = cute::get<1>(state);

    auto reduction_target = reduction_target_n(
        tiled_mma_pv); // how the threads walk along the N stride
    constexpr int red_rank = decltype(cute::rank(reduction_target))::value;
    // finally we perform the sum reduction across all threads for each row
    cute::for_each(cute::make_seq<red_rank>{}, [&](auto r) {
      CUTE_UNROLL
      for (int j = 1; j < cute::size<r>(reduction_target); j *= 2) {
        CUTE_UNROLL
        for (int i = 0; i < cute::size<0>(acc_pv_mn); ++i) {
          a_sum(i) = a_sum(i) + __shfl_xor_sync(uint32_t(-1), a_sum(i),
                                              cute::stride<r>(reduction_target) * j);
        }
      }
    });
    cute::Tensor acc_mn = cute::make_tensor(acc_pv.data(),
                                layout_acc_mn(tiled_mma_pv, acc_pv.layout()));
    cute::Tensor lse = cute::make_fragment_like(a_sum);

    CUTE_UNROLL
    for (int i = 0; i < cute::size<0>(acc_pv_mn); ++i) {
      float sum = a_sum(i);
      float denom = (sum == 0.f || sum != sum) ? 1.f : 1.0f / sum;
      lse(i) = (sum == 0.f || sum != sum)
                   ? INFINITY
                   : s_max(i) * params.scale_softmax + __logf(sum);
      CUTE_UNROLL
      for (int j = 0; j < cute::size<1>(acc_pv_mn); ++j) {
        acc_pv_mn(i, j) *= denom;
      }
    }
    return lse;
  }
};

}  // namespace hopper_softmax_impl
}  // namespace kernels
}  // namespace tiny_infer