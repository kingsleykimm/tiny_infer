#pragma once

#include <tiny_infer/utils/cublas_common.h>
#include <tiny_infer/utils/tensor.h>
#include <tiny_infer/utils/utils.h>


#define WARPSIZE 32

// ============================================================================
// Unified Kernel API (Header-Only)
// ============================================================================

#include <tiny_infer/kernels/addition.cuh>
#include <tiny_infer/kernels/attention.cuh>
#include <tiny_infer/kernels/cast.cuh>
#include <tiny_infer/kernels/embedding.cuh>
#include <tiny_infer/kernels/hopper_attention.cuh>
#include <tiny_infer/kernels/mark_seen.cuh>
#include <tiny_infer/kernels/matmul.cuh>
#include <tiny_infer/kernels/rmsnorm.cuh>
#include <tiny_infer/kernels/rope.cuh>
#include <tiny_infer/kernels/softmax.cuh>
#include <tiny_infer/kernels/swiglu.cuh>
#include <tiny_infer/kernels/layout.cuh>
#include <tiny_infer/kernels/conv1d.cuh>
#include <tiny_infer/kernels/gdn_helpers.cuh>
#include <tiny_infer/jit/api.hpp>
#include <tiny_infer/all2all/all2all.hpp>
#include <tiny_infer/kernels/topk.cuh>
// All2All kernel implementations (compiled by nvcc)
#include <tiny_infer/kernels/all2all/a2a_dispatch_send.cuh>
#include <tiny_infer/kernels/all2all/a2a_dispatch_recv.cuh>
#include <tiny_infer/kernels/all2all/a2a_combine_send.cuh>
#include <tiny_infer/kernels/all2all/a2a_combine_recv.cuh>