#include "kernel.h"
#include <climits>
#include <cute/tensor.hpp>
#include <cutlass/cutlass.h>
#include <random>

using namespace cute;
using namespace cutlass;

#define MAX_K 32

// this is the for (B, N, C) with larger C - cast this last softmax to float for
// precision

inline __device__ uint32_t float_radix_key(float x) {
  // from GPT - this sets up a one to one mapping between uint32_t and float
  // that we map to in order to carry out a radix select / sort
  if (__isnan(x)) {
    return 0;
  }
  uint32_t as_uint = __float_as_uint(x);

  // to preserve order, if the sign bit is on, we invert all bits, else invert
  // sign bit when positive number
  uint32_t mask = (0x80000000 & as_uint) ? 0xffffffff : 0x80000000;
  return as_uint ^ mask;
}

inline __device__ float reverse_radix_key(uint32_t x) {
  // so if the number was negative, then its sign bit is 0, and we need to flip
  // all bits again if the number was positive, it's sign bit is 1, and we just
  // need to flip its sign bit

  uint32_t mask = (0x80000000 & x) ? 0x80000000 : 0xffffffff;
  uint32_t reversed = x ^ mask;
  float result = __uint_as_float(reversed);
  if (__isnan(result)) {
    return INFINITY;
  }
  return result;
}
template <typename T> __device__ T swap(T x, int mask, int dir) {
  // get correspondin element to x in butterfly diagram
  T y = __shfl_xor_sync(0xffffffff, x, mask);
  // return smaller or larger value based on direction of swap
  return x < y == dir ? y : x;
}

template <typename T> __device__ T reverse_swap(T x, int mask, int dir) {
  T y = __shfl_xor_sync(0xffffffff, x, mask);
  return x > y == dir ? x : y;
}

// this function selects the k-th smallest value in the input array
template <typename T>
inline __device__ void
radix_select(T *input, int top_k, uint32_t *radix_vals, bool *seen_tokens,
             uint32_t *radix_vals_copy, int *counts, int *radix_state,
             float *top_k_threshold, int C, float repetition_penalty) {
  int tid = threadIdx.x;
  int inWarpIdx = threadIdx.x % 32;
  int warpIdx = threadIdx.x / 32;
  float vals[MAX_K];
#pragma unroll
  for (int r_ind = 0; r_ind < top_k; r_ind++) {
    vals[r_ind] = -INFINITY;
  }
  tid = threadIdx.x;
  while (tid < C) { // find the top-k greatest values
    float v = to_compute<T>(input[tid]);
    if (seen_tokens[tid]) {
      v = (v > 0) ? v * repetition_penalty : v / repetition_penalty;
    }
    int min_pos = 0;
    float min_val = vals[min_pos];
#pragma unroll
    for (int k = 0; k < top_k; k++) {
      if (vals[k] < min_val) {
        min_val = vals[k];
        min_pos = k;
      }
    }
    if (v > min_val) {
      vals[min_pos] = v;
    }
    tid += blockDim.x;
  }
  int casted_keys[MAX_K];
#pragma unroll
  for (int k = 0; k < top_k; k++) {
    casted_keys[k] = float_radix_key(vals[k]);
  }
  int smem_offset = threadIdx.x * top_k;
#pragma unroll
  for (int k = 0; k < top_k; k++) {
    radix_vals[smem_offset + k] = UINT32_MAX - casted_keys[k];
  }

  // radix select
  constexpr int R = 4;
  constexpr int iters = 32 / R;
  int cur_arr_size = blockDim.x * top_k; // starting array size, will decrease
  int cur_k = top_k;
#pragma unroll
  for (int iter = 0; iter < iters && cur_arr_size > 0; iter++) {
    // each thread placed in top_k elements into the shared memory arr, so
    // we're going to first get the values

    // this bitonic sort performs a descending order sort, but we're looking for
    // the cur_kth smallest value in this block
    if (cur_arr_size <= 32) {
      if (warpIdx == 0) {
        uint32_t x = inWarpIdx < cur_arr_size
                         ? (iter % 2 == 0) ? radix_vals[inWarpIdx]
                                           : radix_vals_copy[inWarpIdx]
                         : UINT32_MAX; // set this to smallest possible values,
                                       // since it wil sort indescending
        for (int i = 0; (1 << i) <= warpSize; i++) {
          for (int j = 0; j <= i; j++) {
            int mask = 1 << (i - j);
            int dir;
            if (1 << i == warpSize) {
              dir = (inWarpIdx >> (i - j)) & 1;
            } else {
              dir = (inWarpIdx >> (i + 1)) & 1 ^ (inWarpIdx >> (i - j)) & 1;
            }
            x = swap(x, mask, dir);
          }
        }
        // if cur_k = 2, cur_arr_size = 20, then we're looking for the 2nd
        // smallest value, which is
        if (inWarpIdx == cur_k - 1) {
          uint32_t kth_int = UINT32_MAX - x;
          top_k_threshold[0] = reverse_radix_key(kth_int);
        }
      }
      // All threads must exit the loop together - use shared memory flag
      cur_arr_size = 0; // Now ALL threads set this, so they all exit the loop
    } else {

      if (threadIdx.x < 16) {
        counts[threadIdx.x] = 0;
      }
      __syncthreads();
      int shift = 32 - R * (iter + 1);
      uint32_t mask = ((1u << R) - 1) << shift;
      for (int idx = threadIdx.x; idx < cur_arr_size; idx += blockDim.x) {
        uint32_t key =
            (((iter % 2 == 0) ? radix_vals[idx] : radix_vals_copy[idx]) &
             mask) >>
            shift;
        atomicAdd(&counts[key], 1);
      }
      __syncthreads();
      // now we need to find the current counts
      // sum is radix_state[0], bucket is radix_state[1]
      if (threadIdx.x == 0) {
        radix_state[0] = 0;
        radix_state[1] = -1;
        for (int count = 0; count < 16; count++) {
          radix_state[0] += counts[count];
          if (radix_state[0] >= cur_k) {
            radix_state[1] = count;
            radix_state[0] -= counts[count]; // we need this later
            break;
          }
        }
        radix_state[2] = 0;
        // then collect all the values inside this bucket
      }
      __syncthreads();

      for (int idx = threadIdx.x; idx < cur_arr_size; idx += blockDim.x) {
        uint32_t radix_val;
        if (iter % 2 ==
            0) { // read from radix_vals on evens, radix_vals_copy on odds
          radix_val = radix_vals[idx];
        } else {
          radix_val = radix_vals_copy[idx];
        }
        uint32_t key = (radix_val & mask) >> (shift);
        if (key == radix_state[1]) {
          // feed into new arr
          int new_arr_idx = atomicAdd(&radix_state[2], 1);
          if (iter % 2 == 0) {
            radix_vals_copy[new_arr_idx] = radix_val;
          } else {
            radix_vals[new_arr_idx] = radix_val;
          }
        }
      }

      cur_arr_size = counts[radix_state[1]];
      cur_k -= radix_state[0];
    }
    __syncthreads();
  }
  // we are finished with the iterations (8 times), so it
  if (cur_arr_size > 32) {
    if (threadIdx.x == 0) {
      uint32_t x = UINT32_MAX - radix_vals[0];
      top_k_threshold[0] = reverse_radix_key(x);
    }
  }
}

template <typename T>
__global__ void greedy_decode_kernel(T *input, uint32_t *output,
                                     bool *seen_tokens, int C, size_t cur_token,
                                     size_t total_tokens, int total_batch_size,
                                     float repetition_penalty) {
  using compute_T = compute_t_t<T>;
  int tid = threadIdx.x;
  extern __shared__ char sharedMem[];
  float *maxes = reinterpret_cast<float *>(sharedMem);
  int *indices =
      reinterpret_cast<int *>(sharedMem + (blockDim.x / 32) * sizeof(float));

  if (tid < blockDim.x / 32) {
    maxes[tid] = -INFINITY;
  }
  __syncthreads();
  int batch_idx = blockIdx.x;
  int warpIdx = threadIdx.x / 32;
  if (batch_idx < total_batch_size) {
    input += C * batch_idx;
    output += batch_idx * total_tokens + cur_token;
    float threadMax = -INFINITY;
    int threadInd = -1;
    while (tid < C) {
      float val = to_compute(input[tid]);
      if (seen_tokens[tid]) {
        val = (val > 0) ? val * repetition_penalty : val / repetition_penalty;
      }
      if (val > threadMax) {
        threadMax = val;
        threadInd = tid;
      }
      tid += blockDim.x;
    }
    for (int off = 1; off < blockDim.x / 32; off *= 2) {
      int other_ind = __shfl_xor_sync(uint32_t(-1), threadInd, off);
      float other_max = __shfl_xor_sync(uint32_t(-1), threadMax, off);
      if (other_max > threadMax) {
        threadInd = other_ind;
        threadMax = other_max;
      }
    }
    int inWarpIdx = threadIdx.x % 32;
    // now all threads in a warp have each other
    if (inWarpIdx == 0) {
      maxes[warpIdx] = threadMax;
      indices[warpIdx] = threadInd;
    }
    __syncthreads();
    if (warpIdx == 0) {
      for (int i = 1; i < blockDim.x / 32; i++) {
        int other_ind = indices[i];
        float other_max = maxes[i];
        if (other_max > threadMax) {
          threadMax = other_max;
          threadInd = other_ind;
        }
      }
      if (inWarpIdx == 0) {
        output[0] = threadInd;
      }
    }
  }
}

template <typename T>
inline __device__ T *register_smem_pointer(char *sMem, size_t nelem,
                                           size_t &offset) {
  T *new_pointer = reinterpret_cast<T *>(sMem + offset);
  offset += nelem * sizeof(T);
  return new_pointer;
}

template <typename T>
__global__ void
softmax_argmax_kernel(T *input, uint32_t *output, bool *seen_tokens, float *rng,
                      int C, int total_batch_size, size_t cur_token,
                      size_t total_tokens, float *logprobs = nullptr,
                      float temperature = 1.0f, int top_k = 0,
                      float top_p = 0.0f, float repetition_penalty = 1.0f,
                      bool store_probs = false) {
  using compute_T = compute_t_t<T>;
  extern __shared__ char sharedMemory[];
  size_t smem_byte_offset = 0;
  float *rowSums = register_smem_pointer<float>(sharedMemory, blockDim.x / 32,
                                                smem_byte_offset);
  float *rowMaxes = register_smem_pointer<float>(sharedMemory, blockDim.x / 32,
                                                 smem_byte_offset);

  uint32_t *radix_vals = register_smem_pointer<uint32_t>(
      sharedMemory, top_k * blockDim.x, smem_byte_offset);
  uint32_t *radix_vals_copy = register_smem_pointer<uint32_t>(
      sharedMemory, top_k * blockDim.x, smem_byte_offset);
  int *counts = register_smem_pointer<int>(sharedMemory, 16, smem_byte_offset);
  int *radix_state =
      register_smem_pointer<int>(sharedMemory, 3, smem_byte_offset);
  float *top_k_threshold =
      register_smem_pointer<float>(sharedMemory, 1, smem_byte_offset);
  float *top_k_probs =
      register_smem_pointer<float>(sharedMemory, top_k, smem_byte_offset);
  int *top_k_ind =
      register_smem_pointer<int>(sharedMemory, 1, smem_byte_offset);
  int *top_k_indices =
      register_smem_pointer<int>(sharedMemory, top_k, smem_byte_offset);
  if (threadIdx.x < blockDim.x / 32) {
    rowSums[threadIdx.x] = 0;
    rowMaxes[threadIdx.x] = -INFINITY;
    top_k_threshold[0] = -INFINITY;
    top_k_ind[0] = 0;
  }
  __syncthreads();
  int tid = threadIdx.x;
  int batch_idx = blockIdx.x; // (out of batch_idx * seq_len)
  int warpIdx = tid / 32;
  int inWarpIdx = tid % 32;
  float threadMax = -INFINITY;
  float threadSum = 0;
  if (batch_idx < total_batch_size) {
    input += C * batch_idx;
    output += batch_idx * total_tokens + cur_token;
    seen_tokens += batch_idx * C;
    if (logprobs != nullptr) {
      logprobs += C * batch_idx;
    }
    rng += batch_idx;

    tid = threadIdx.x;
    // post warp reductions, every thread now contains the sequence wise max
    // if top k, we perform heap-wise reductions and

    if (top_k > 0) {
      // perform heap-wise reductions and keep track of the top k values
      radix_select(input, top_k, radix_vals, seen_tokens, radix_vals_copy,
                   counts, radix_state, top_k_threshold, C, repetition_penalty);
      __syncthreads();
    }
    while (tid < C) {
      float logit = to_compute<T>(input[tid]);
      if (seen_tokens[tid]) {
        logit *= repetition_penalty;
      }
      if (logit >= top_k_threshold[0]) { // the issue here is that if the
        threadMax = fmaxf(threadMax, logit);
        input[tid] = from_compute<T>(logit);
      } else {
        input[tid] = from_compute<T>(-INFINITY);
      }
      tid += blockDim.x;
    }
    for (int offset = 1; offset < 32; offset *= 2) {
      threadMax =
          fmaxf(threadMax, __shfl_xor_sync(uint32_t(-1), threadMax, offset));
    }
    // each thread now contains the max across this warp
    if (inWarpIdx == 0) {
      rowMaxes[warpIdx] = threadMax;
    }
    __syncthreads();
    /// let one warp perform the reduction and then sync so that all other warp
    if (warpIdx == 0) {
      float maxVal = rowMaxes[inWarpIdx];
      for (int offset = 1; offset < blockDim.x / 32; offset *= 2) {
        maxVal = fmaxf(maxVal, __shfl_xor_sync(uint32_t(-1), maxVal, offset));
      }
      rowMaxes[threadIdx.x] = maxVal;
    }
    // so now rowMaxes[0] contains the max across the block, we perform softmax
    // to get the output, which is actually just the token
    __syncthreads();
    float rowMax = rowMaxes[0];

    tid = threadIdx.x;
    while (tid < C) {
      float norm_val = expf((to_compute<T>(input[tid]) - rowMax) / temperature);
      threadSum += norm_val;
      tid += blockDim.x;
    }
    for (int offset = 1; offset < blockDim.x / 32; offset *= 2) {
      threadSum += __shfl_xor_sync(uint32_t(-1), threadSum, offset);
    }
    if (inWarpIdx == 0) {
      rowSums[warpIdx] = threadSum;
    }
    __syncthreads();

    if (warpIdx == 0) {
      float sumVal = rowSums[threadIdx.x];
      for (int offset = 1; offset < blockDim.x / 32; offset *= 2) {
        sumVal += __shfl_xor_sync(uint32_t(-1), sumVal, offset);
      }
      rowSums[threadIdx.x] = sumVal;
    }
    __syncthreads();
    float rowSum = rowSums[0];
    tid = threadIdx.x;
    if (top_k > 0 || top_p > 0.0f) {
      tid = threadIdx.x;
      // use top_k_probs, since it will be filled

      while (tid < C) {
        float logit = to_compute<T>(input[tid]);
        if (logit >= top_k_threshold[0]) {
          // this is a safe conclusion since when top_k all non top_k are
          // zeroed out
          // if (blockIdx.x == gridDim.x - 1) {
          //   printf("logit value: %f, tid: %d\n", val, tid);
          // }
          float final_prob = expf((logit - rowMax) / temperature);
          int arr_ind = atomicAdd(&top_k_ind[0], 1);
          if (arr_ind < top_k) {
            top_k_probs[arr_ind] = final_prob;
            top_k_indices[arr_ind] = tid;
          }
        }
        tid += blockDim.x;
      }
      __syncthreads();
      if (top_p > 0.0f) {
        // only sort in descending order when top_p is on
        // now softmax is done, we need to perform top-p (nucleus sampling) by
        // sorting nonzero probabilities descending and then writing a CDF scan
        // + sampling kernel. Luckliy MAX_K is bounded by 32, so we can find
        // perform sorting + scan reductions inside a single warp. another thing
        // we could do is set up a second kernel here that performs each top_p +
        // sampling as a warp reduction.

        // perform bitonic sort on the top_k_probs, sorting indices as well and
        // then perform CDF
        if (warpIdx == 0) {
          float x = inWarpIdx < top_k ? top_k_probs[inWarpIdx] : -INFINITY;
          int index = inWarpIdx < top_k ? top_k_indices[inWarpIdx] : -1;
          // odd-even merge sort
          for (int i = 0; (1 << i) <= warpSize; i++) {
            for (int j = 0; j <= i; j++) {
              int mask = 1 << (i - j);
              int dir;
              if (1 << i == warpSize) {
                dir = (inWarpIdx >> (i - j)) & 1;
              } else {
                dir = (inWarpIdx >> (i + 1)) & 1 ^ (inWarpIdx >> (i - j)) & 1;
              }
              float y = __shfl_xor_sync(0xffffffff, x, mask);
              int index_y = __shfl_xor_sync(0xffffffff, index, mask);
              index = x < y == dir ? index : index_y;
              x = x < y == dir ? x : y;
            }
          }
          if (inWarpIdx < top_k) {
            top_k_probs[inWarpIdx] = x;
            top_k_indices[inWarpIdx] = index;
          }

          if (threadIdx.x == 0) {

            // if (blockIdx.x == gridDim.x - 1) {
            //   printf("top_k_ind %d\n", top_k_ind[0]);

            //   printf("top k probs: ");
            //   for (int i = 0; i < top_k; i++) {
            //     printf("%f ", top_k_probs[i]);
            //   }
            //   printf("\n");
            //   printf("top k indices: ");
            //   for (int i = 0; i < top_k; i++) {
            //     printf("%d ", top_k_indices[i]);
            //   }
            //   printf("\n");
            // }
            float top_p_threshold = rowSum * top_p;
            // bitonic sort impl sorts in ascending order, so we just walk down
            // from largest values
            float acc = 0.0f;
            int threshold_ind =
                top_k - 1; // Default to all elements if threshold not reached
            for (int i = 0; i < top_k; i++) {
              acc += top_k_probs[i];
              if (acc >= top_p_threshold) {
                threshold_ind = i;
                break;
              }
            }

            // Sample within the nucleus
            float u = rng[0];
            float threshold = acc * u;
            acc = 0.0f;
            int selected =
                top_k_indices[threshold_ind]; // Fallback to highest prob

            for (int i = 0; i < threshold_ind + 1; i++) {
              acc += top_k_probs[i];
              if (acc >= threshold) {
                selected = top_k_indices[i];
                break;
              }
            }

            output[0] = selected;
          }
        }
      } else {
        // top-k only (no top-p): sample uniformly within the top-k distribution
        if (warpIdx == 0) {
          // Kogge-Stone parallel prefix sum to build CDF
          for (int offset = 1; offset < warpSize; offset <<= 1) {
            uint32_t mask = __ballot_sync(
                uint32_t(-1), threadIdx.x >= offset && threadIdx.x < top_k);
            float lower_val =
                __shfl_down_sync(mask, top_k_probs[threadIdx.x], offset);
            top_k_probs[threadIdx.x] += lower_val;
          }

          if (threadIdx.x == 0) {
            // top_k_probs[top_k - 1] now contains sum of all top-k probs
            float top_k_sum = top_k_probs[top_k - 1];
            float u = rng[0];
            float threshold = top_k_sum * u; // Sample within top-k mass only
            int selected = -1;
            bool found = false;
            // int selected =
            //     top_k_indices[top_k - 1]; // Fallback to last (highest CDF)
            for (int i = 0; i < top_k; i++) {
              if (top_k_probs[i] >= threshold) {
                selected = top_k_indices[i];
                found = true;
                break;
              }
            }
            // if (blockIdx.x == gridDim.x - 1) {
            //   if (!found) {
            //     printf("no token found for threshold %f\n", threshold);
            //   }
            // }

            output[0] = selected;
          }
        }
      }
    } else {
      // normal sampling, with full CDF TODO:
    }
    if (logprobs != nullptr) {
      tid = threadIdx.x;
      while (tid < C) {
        logprobs[tid] = to_compute<T>(input[tid]) - rowMax - logf(rowSum);
        tid += blockDim.x;
      }
    }
  }
}

template <typename T>
__global__ void softmax_last_dim_2d(T *A, size_t B, size_t D, size_t BB,
                                    size_t BD) {
  extern __shared__ compute_t_t<T> sMem[];
  compute_t_t<T> *denoms = sMem;
  compute_t_t<T> *maxes = sMem + BB;

  int cBatch = blockIdx.x;

  int blockRow = threadIdx.x / BD;
  int blockCol = threadIdx.x % warpSize;
  if (blockCol == 0) {
    denoms[blockRow] = 0.0f;
    maxes[blockRow] = std::numeric_limits<compute_t_t<T>>::lowest();
  }
  __syncthreads();
  A += (cBatch * BB) * D;
  // structure - use warp reductions instead of shared memory
  // online softmax - old max and new max
  size_t row = cBatch * BB + blockRow;

  int lane = threadIdx.x % warpSize;
  for (int i = 0; i < D; i += BD) {
    int col = i + blockCol;
    // unsigned col_lanes = __ballot_sync(0xffffffff, col < D);
    // if (col_lanes) {
    compute_t_t<T> threadVal =
        (row < B && col < D) ? to_compute<T>(A[blockRow * D + blockCol + i])
                             : std::numeric_limits<compute_t_t<T>>::lowest();

    compute_t_t<T> max_val = threadVal;

    for (int offset = BD >> 1; offset > 0; offset >>= 1) {
      compute_t_t<T> other = __shfl_down_sync(0xffffffff, max_val, offset);
      max_val = max(other, max_val);
    }
    // so only thread 0 contains max_val

    compute_t_t<T> old_max = maxes[blockRow];
    compute_t_t<T> new_max = max(max_val, old_max);
    new_max = __shfl_sync(0xffffffff, new_max, 0);
    float sum = (row < B && col < D) ? expf(threadVal - new_max) : 0;
    for (int offset = BD >> 1; offset > 0; offset >>= 1) {
      sum += __shfl_down_sync(0xffffffff, sum, offset);
    }
    if (lane == 0) { // only one thread shuold update the denoms / maxes
      denoms[blockRow] = denoms[blockRow] * expf(old_max - new_max) + sum;
      maxes[blockRow] = new_max;
      // }
    }
    __syncwarp();
  }
  __syncthreads();

  for (int i = 0; i < D; i += BD) {
    if (row < B && blockCol + i < D) {
      A[blockRow * D + blockCol + i] = from_compute<T>(
          (expf(to_compute(A[blockRow * D + blockCol + i]) - maxes[blockRow]) /
           denoms[blockRow]));
    }
  }
}

inline __device__ size_t out_idx_to_in_idx(size_t out_idx, const size_t *shape,
                                           const size_t *strides, int dim,
                                           int ndim) {
  size_t in_idx = 0;

  for (int i = ndim - 1; i >= 0; --i) {
    if (i == dim)
      continue;
    size_t offset = out_idx % shape[i];
    in_idx += offset * strides[i];
    out_idx /= shape[i];
  }
  return in_idx;
}

template <typename T, const int B1, const int B2>
__global__ void softmax_last_dim(T *A, const size_t *shape,
                                 const size_t *strides, int dim, int ndim) {
  // slightly different approach
  // set block y dimension across the reduce_dim
  T denoms[B1] = {0};
  T maxes[B1] = {-INFINITY};
  size_t reduce_dim = shape[dim];
  size_t outIdx =
      blockIdx.x; // from the blockIdx, we get the current output dimension -
                  // all threads in a block will work together to reduce
  size_t inIdx = out_idx_to_in_idx(outIdx, shape, strides, dim, ndim);
  int tx = threadIdx.x;

  int blockRow = tx / B2;
  int blockCol = tx % B2;

  for (size_t i = 0; i < reduce_dim; i += B2) {
  }
}

// 2D Softmax (B, D) dimensions
template <typename T>
void softmax(T *A, int dim, int ndim, const size_t *shape,
             const size_t *strides, int device, cudaStream_t stream) {

  // for general n-dim approach, to ensure accesses are coalesced, make a mini
  // kernel that performs a transpose first perform a hybrid approach that will
  // use heuristics to use transpose on a case by case basis, accounting for
  // bandwidth
  // when the reduce_size can fit into shared memory, we can perform online
  // softmax with a fused transpose
  NvtxRange range("softmax");
  if (dim == ndim - 1) {
    // dimension padding as well
    size_t B = 1;
    for (int i = 0; i < ndim - 1; ++i) {
      B *= shape[i];
    }
    const size_t D = shape[ndim - 1];
    const size_t BB = std::min<size_t>(B, static_cast<size_t>(16));
    const size_t BD = std::min<size_t>(D, static_cast<size_t>(WARPSIZE));
    size_t sMemSize = BB * 2 * sizeof(compute_t_t<T>);
    dim3 block(BB * BD);
    dim3 grid((B + BB - 1) / BB);
    // printf("Softmax launch config === \n");
    // printf("B : %zu, D: %zu, BB: %zu, BD: %zu \n", B, D, BB, BD);
    // printf("sMemSize: %zu \n", sMemSize);
    // printf("Kernel launched \n");
    softmax_last_dim_2d<T><<<grid, block, sMemSize, stream>>>(A, B, D, BB, BD);
    CUDA_SYNC_DEBUG();
    // printf("Kernel finished");
  } else if (ndim > 2) {
    if (dim == ndim - 1) {
      // perform strided 1 direct softmax
    } else {
      // perform a transpose fused kernel
    }
  }
}

template <typename T>
void vocab_softmax(T *input, uint32_t *output, bool *seen_tokens, int C,
                   int total_batch_size, size_t cur_token, size_t total_tokens,
                   float *logprobs = nullptr, float temperature = 1.0f,
                   int top_k = 0, float top_p = 0.0f,
                   float repetition_penalty = 1.0f,
                   cudaStream_t stream = nullptr) {
  NvtxRange range("vocab_softmax");
  if (top_k > MAX_K) {
    throw std::runtime_error("softmax.cu: top_k is greater than MAX_K");
  }
  if (top_p > 0.0f && top_k == 0) {
    throw std::runtime_error(
        "softmax.cu: top_p is greater than 0.0f but top_k is 0, top_p "
        "requires top_k to be active");
  }
  if (top_p == 0.0f && top_k == 0 || top_p < 0.0f || top_p > 1.0f ||
      top_k < 0) {
    throw std::runtime_error(
        "softmax.cu: top_p must be between 0.0f and 1.0f, and top_k "
        "must be greater than 0");
  }
  dim3 block(1024);
  dim3 grid(total_batch_size);
  float recip_repetition_penalty = 1.0f / repetition_penalty;
  using compute_T = compute_t_t<T>;
  int sMemSize = sizeof(float) * (block.x / 32) * 2 +
                 sizeof(uint32_t) * (block.x * top_k) * 2 + sizeof(int) * 16 +
                 sizeof(int) * 3 + sizeof(float) * top_k + sizeof(int) * top_k +
                 sizeof(int) * 1 + sizeof(float) * 1;
  // printf("Softmax launch config === \n");
  // printf(
  //     "C: %d, total_batch_size: %d, temperature: %f, top_k: %d, top_p: %f
  //     \n", C, total_batch_size, temperature, top_k, top_p);
  // printf("Kernel launched \n");

  auto seed = std::chrono::system_clock::now().time_since_epoch().count();
  std::mt19937 gen(seed); // should change this to a configurable variable later
  std::uniform_real_distribution<float> dis(0.0f, 1.0f);
  std::vector<float> rng_sequences(total_batch_size);
  for (auto &r : rng_sequences) {
    r = dis(gen);
  }
  float *rng_sequences_d;
  CUDA_CHECK(cudaMallocAsync(&rng_sequences_d, total_batch_size * sizeof(float),
                             stream));
  CUDA_CHECK(cudaMemcpyAsync(rng_sequences_d, rng_sequences.data(),
                             total_batch_size * sizeof(float),
                             cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaFuncSetAttribute(softmax_argmax_kernel<T>,
                                  cudaFuncAttributeMaxDynamicSharedMemorySize,
                                  sMemSize));
  softmax_argmax_kernel<T><<<grid, block, sMemSize, stream>>>(
      input, output, seen_tokens, rng_sequences_d, C, total_batch_size,
      cur_token, total_tokens, logprobs, temperature, top_k, top_p,
      recip_repetition_penalty);
  CUDA_SYNC_DEBUG();
  CUDA_CHECK(cudaPeekAtLastError());
  CUDA_CHECK(cudaFreeAsync(rng_sequences_d, stream));
}

template <typename T>
void greedy_decode(T *input, uint32_t *output, bool *seen_tokens, int C,
                   int total_batch_size, size_t cur_token, size_t total_tokens,
                   float repetition_penalty, cudaStream_t stream = nullptr) {
  NvtxRange range("greedy_decode");
  dim3 block(1024);
  dim3 grid(total_batch_size);
  int sMemSize = sizeof(float) * 1024 / 32 + sizeof(int) * 1024 / 32;
  float recip_repetition_penalty = 1.0f / repetition_penalty;
  greedy_decode_kernel<T><<<grid, block, sMemSize, stream>>>(
      input, output, seen_tokens, C, cur_token, total_tokens, total_batch_size,
      recip_repetition_penalty);
  CUDA_SYNC_DEBUG();
  CUDA_CHECK(cudaPeekAtLastError());
}

/*
For softmax, tensor should already be on device at this point, throw error if
not
*/
void softmax(custom::Tensor &inp, int dim, cudaStream_t stream) {
  if (inp.device <= -1) {
    throw std::runtime_error(
        "softmax.cu: softmax expects a tensor on device memory");
  }
  if (dim < 0) {
    dim += inp.ndim;
  }
  if (dim < 0 || dim > inp.ndim - 1) {
    throw std::runtime_error("softmax.cu: softmax dimension out of range");
  }
  if (inp.dtype == TensorDType::FP32) {
    softmax<float>(inp.get_data<float>(), dim, inp.ndim, &(inp.shape[0]),
                   &(inp.strides[0]), inp.device, stream);
  } else if (inp.dtype == TensorDType::BF16) {
    softmax<__nv_bfloat16>(inp.get_data<__nv_bfloat16>(), dim, inp.ndim,
                           &(inp.shape[0]), &(inp.strides[0]), inp.device,
                           stream);
  }
}

// only performs on the last token slice, even though inp is size (batch_size,
// seq_len, vocab_size) eventually seq_len = 1 with kv_caching, but to allow
// both cases, we just always slice last_token, since this doesn't affect
// seq_len = 1 cases

// out is size (batch_size, max_tokens)
void vocab_softmax(custom::Tensor &inp, custom::Tensor &out,
                   custom::Tensor &seen_tokens, size_t cur_token,
                   std::optional<custom::Tensor> logprobs, float temperature,
                   bool greedy, int top_k, float top_p,
                   float repetition_penalty, cudaStream_t stream) {
  if (inp.device <= -1 || out.device <= -1) {
    throw std::runtime_error(
        "softmax.cu: vocab_softmax expects tensors on device memory");
  }
  int C = inp.shape[inp.ndim - 1];
  int total_batch_size = inp.shape[0];
  size_t total_tokens = out.shape[1];
  custom::Tensor last_token_slice = inp[{":", -1}];

  if (inp.dtype == TensorDType::FP32) {
    if (out.dtype != TensorDType::INT32) {
      throw std::runtime_error(
          "softmax.cu: greedy vocab_softmax expects INT32 output tensors");
    }
    if (greedy) {
      greedy_decode(last_token_slice.get_data<float>(),
                    out.get_data<uint32_t>(), seen_tokens.get_data<bool>(), C,
                    total_batch_size, cur_token, total_tokens,
                    repetition_penalty, stream);
    } else {
      if (logprobs.has_value()) {
        vocab_softmax<float>(
            last_token_slice.get_data<float>(), out.get_data<uint32_t>(),
            seen_tokens.get_data<bool>(), C, total_batch_size, cur_token,
            total_tokens, logprobs->get_data<float>(), temperature, top_k,
            top_p, repetition_penalty, stream);
      } else {
        vocab_softmax<float>(last_token_slice.get_data<float>(),
                             out.get_data<uint32_t>(),
                             seen_tokens.get_data<bool>(), C, total_batch_size,
                             cur_token, total_tokens, nullptr, temperature,
                             top_k, top_p, repetition_penalty, stream);
      }
    }
  } else if (inp.dtype == TensorDType::BF16) {
    if (out.dtype != TensorDType::INT32) {
      throw std::runtime_error(
          "softmax.cu: greedy vocab_softmax expects INT32 output tensors");
    }
    if (greedy) {
      greedy_decode(last_token_slice.get_data<__nv_bfloat16>(),
                    out.get_data<uint32_t>(), seen_tokens.get_data<bool>(), C,
                    cur_token, total_tokens, total_batch_size,
                    repetition_penalty, stream);
    } else {
      if (logprobs.has_value()) {
        vocab_softmax<__nv_bfloat16>(last_token_slice.get_data<__nv_bfloat16>(),
                                     out.get_data<uint32_t>(),
                                     seen_tokens.get_data<bool>(), C, cur_token,
                                     total_tokens, total_batch_size,
                                     logprobs->get_data<float>(), temperature,
                                     top_k, top_p, repetition_penalty, stream);
      } else {
        vocab_softmax<__nv_bfloat16>(
            last_token_slice.get_data<__nv_bfloat16>(),
            out.get_data<uint32_t>(), seen_tokens.get_data<bool>(), C,
            cur_token, total_tokens, total_batch_size, nullptr, temperature,
            top_k, top_p, repetition_penalty, stream);
      }
    }
  } else {
    throw std::runtime_error(
        "softmax.cu: vocab_softmax only supports FP32 or BF16 input tensors");
  }
}