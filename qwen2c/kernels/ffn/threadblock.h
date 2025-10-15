#pragma once

#include "../../utils/cutlass_common.h"
#include <cutlass/gemm/threadblock/mma_base.h>

using namespace cutlass;
/*
Going off the Cutlass examples, it seems like most cutlass kernels are built into three levels
Device - the actual device call, which sets up the kernel templates and also calls the kernel function
Kernel - now we're inside cuda source code, and we're setting up the tiles for both threadblock and warps
threadblock - most of the heavy lifting. we're setting up the tiling and structure for CUDA cores and SIMT math instructions
thread - lowest level of granularity; mostly just putting in 
*/



/*
From CutLASS examples:
Template for a double buffered threadblock-scoped GEMM kernel
*/

template <
typename Shape_,
typename Policy0_,
typename Policy1_,
int Stages, // number of pipeline stages to use in Efficient GEMM
typename Enable = bool>
struct DualMmaBase {
    public:
        using Shape = Shape_;
        using Policy0 = Policy0_;
        using Policy1 = Policy1_;
        using 

};

