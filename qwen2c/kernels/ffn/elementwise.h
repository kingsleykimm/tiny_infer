/***************************************************************************************************
 * Copyright (c) 2017 - 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: BSD-3-Clause
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice, this
 * list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from
 * this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 *
 **************************************************************************************************/
#pragma once

#include "cutlass/detail/helper_macros.hpp"
#include "cutlass/epilogue/thread/activation.h"
#include "cutlass/epilogue/thread/linear_combination.h"
#include "cutlass/numeric_conversion.h"
#include <cutlass/cutlass.h>
using namespace cutlass;


/*
In the basic elementwise activation function, we want to define typenames for the output_t, compute_t, input_t, 
as well as the number of elements that are computed out
*/
template<
typename ElementOutput_,
int computeCount,
typename ElementAccumulator_ = ElementOutput_,
typename ElementCompute_ = ElementOutput_,
FloatRoundStyle Round = FloatRoundStyle::round_to_nearest
>
class SwiGLUThread {
    public:
        using ElementOutput = ElementOutput_;
        using ElementAccumulator = ElementAccumulator_;
        using ElementCompute = ElementCompute_;

        static int const kCount = computeCount;
        using FragmentOutput = Array<ElementOutput, kCount>;
        using FragmentAccumulator = Array<ElementOutput, kCount>;
        using FragmentCompute = Array<ElementOutput, kCount>;

        static FloatRoundStyle const kRound = Round;
        struct Params{};
        ElementCompute alpha;
        ElementCompute beta;

        CUTLASS_HOST_DEVICE 
        SwiGLUThread(Params const&) {};

        CUTLASS_HOST_DEVICE
        FragmentOutput operator()(
            FragmentAccumulator const& lhs,
            FragmentAccumulator const& rhs
        ) {
            // convert from accumulator to compute
            NumericArrayConverter<ElementCompute, ElementAccumulator, kCount, Round> accum_to_compute;
            // convert from compute to output
            NumericArrayConverter<ElementOutput, ElementCompute, kCount, Round> compute_to_output;

            FragmentCompute compute_lhs = accum_to_compute(lhs);
            FragmentCompute compute_rhs = accum_to_compute(rhs);
            
            // remember to use Array<> types for fragments, and that Arrays are also typenames that can be passed in
            epilogue::thread::SiLu<FragmentCompute> silu;
            multiplies<FragmentCompute> mul;
            return compute_to_output(mul(silu(compute_lhs), compute_rhs));
        }

        CUTLASS_HOST_DEVICE
        ElementOutput operator()(
            ElementAccumulator const& lhs,
            ElementAccumulator const& rhs) const {
                NumericConverter<ElementCompute, ElementAccumulator, Round> accum_to_compute;
                NumericConverter<ElementOutput, ElementCompute, Round> compute_to_output;
                ElementCompute compute_lhs = accum_to_compute(lhs);
                ElementCompute compute_rhs = accum_to_compute(rhs);

                epilogue::thread::SiLu<ElementCompute> silu;
                multiplies<ElementCompute> mul;
                auto silu_lhs = silu(compute_lhs);
                return compute_to_output(mul(silu_lhs, compute_rhs));
          }
        
        /*
        We need to assert false here to show that we don't need threadblock partitioning across the k-dimension
        Normally if the k dimension is large enough, threadblocks will partition work and calculate individual matmul outputs and then perform
        a serial reduction at the end. With elementwise, we are not dependent on outputs of other blocks
        */
        CUTLASS_HOST_DEVICE
        void set_k_partition(int k_partition, int k_partition_count) {
            assert (false);
        }
};