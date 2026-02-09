/*
 * FP8 GEMM Testing Harness for sm90_fp8_gemm_1d2d kernel
 *
 * Tests the FP8 GEMM kernel for:
 * - Normal: standard A @ B^T GEMM
 * - Batched: batched GEMM where each batch is a group
 * - MGroupedContiguous: MoE-style grouped GEMM with contiguous token layout
 * - MGroupedMasked: MoE-style grouped GEMM with masked layout (for CUDA graphs)
 *
 * Usage:
 *   ./test_fp8 --type <normal|batched|contiguous|masked> [options]
 *
 * Examples:
 *   ./test_fp8 --type normal
 *   ./test_fp8 --type normal --m 512 --n 1024 --k 256
 *   ./test_fp8 --type batched --m 256 --n 512 --k 128 --groups 4
 *   ./test_fp8 --type contiguous --m 1024 --n 512 --k 256 --groups 8
 *   ./test_fp8 --type masked --m 256 --n 512 --k 128 --groups 4
 */

#include <chrono>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include <c10/core/ScalarType.h>
#include <c10/core/TensorOptions.h>
#include <torch/torch.h>

#include "test_utils.h"
#include <tiny_infer/jit/api.hpp>
#include <tiny_infer/jit/compiler.hpp>
#include <tiny_infer/jit/impls/sm90_fp8_gemm_1d2d.hpp>
#include <tiny_infer/utils/dtype.h>
#include <tiny_infer/utils/tensor.h>
#include <tiny_infer/utils/types.h>

using test_utils::check_tensor_close;
using test_utils::from_torch_tensor;
using test_utils::inspect_tensor;
using test_utils::shape_to_string;

// ============================================================================
// Test shape definitions
// ============================================================================

struct TestShape {
  int64_t M, N, K;
  int num_groups;
  const char *description;
};

// Normal GEMM shapes (no grouping)
static const std::vector<TestShape> normal_shapes = {
    {128, 128, 128, 1, "Small square (128x128x128)"},
    {256, 256, 256, 1, "Medium square (256x256x256)"},
    {512, 512, 512, 1, "Large square (512x512x512)"},
    {128, 4096, 1024, 1, "LLM-like narrow M (128x4096x1024)"},
    {256, 4096, 1024, 1, "LLM-like medium M (256x4096x1024)"},
    {512, 4096, 1024, 1, "LLM-like wide M (512x4096x1024)"},
    {128, 8192, 1024, 1, "Wide N (128x8192x1024)"},
    {256, 1024, 256, 1, "Small K (256x1024x256)"},
    {256, 1024, 512, 1, "Medium K (256x1024x512)"},
    {256, 1024, 1024, 1, "Large K (256x1024x1024)"},
};

// Batched GEMM shapes (each batch is a separate GEMM)
static const std::vector<TestShape> batched_shapes = {
    {128, 256, 128, 2, "2 batches (128x256x128)"},
    {256, 512, 256, 4, "4 batches (256x512x256)"},
    {128, 1024, 256, 8, "8 batches (128x1024x256)"},
    {256, 512, 512, 4, "4 batches large K (256x512x512)"},
};

// Grouped contiguous GEMM shapes (MoE with contiguous token layout)
static const std::vector<TestShape> contiguous_shapes = {
    {1024, 512, 256, 4, "4 groups (1024x512x256)"},
    {2048, 512, 256, 8, "8 groups (2048x512x256)"},
    {4096, 1024, 512, 16, "16 groups (4096x1024x512)"},
};

// Grouped masked GEMM shapes (MoE with fixed-size masked layout for CUDA graphs)
static const std::vector<TestShape> masked_shapes = {
    {256, 512, 256, 4, "4 groups masked (256x512x256)"},
    {256, 512, 256, 8, "8 groups masked (256x512x256)"},
    {512, 1024, 512, 4, "4 groups large masked (512x1024x512)"},
};

// ============================================================================
// Test configuration
// ============================================================================

struct TestConfig {
  GemmType gemm_type = GemmType::Normal;
  int64_t M = 0;
  int64_t N = 0;
  int64_t K = 0;
  int num_groups = 1;
  bool run_all_shapes = true;
  bool verbose = false;
  float atol = 1e-1f; // FP8 has limited precision
  float rtol = 1e-1f;
};

// ============================================================================
// Argument parsing
// ============================================================================

void print_usage(const char *program_name) {
  std::cout << "FP8 GEMM Testing Harness for sm90_fp8_gemm_1d2d kernel\n\n";
  std::cout << "Usage: " << program_name << " --type <normal|batched|contiguous|masked> [options]\n\n";
  std::cout << "Options:\n";
  std::cout << "  --type <type>     GEMM type: normal, batched, contiguous, or masked (required)\n";
  std::cout << "  --m <M>           M dimension (default: run all default shapes)\n";
  std::cout << "  --n <N>           N dimension (must be multiple of 128)\n";
  std::cout << "  --k <K>           K dimension (must be multiple of 128)\n";
  std::cout << "  --groups <G>      Number of groups/batches (default: 1)\n";
  std::cout << "  --atol <tol>      Absolute tolerance (default: 0.1)\n";
  std::cout << "  --rtol <tol>      Relative tolerance (default: 0.1)\n";
  std::cout << "  --verbose         Print detailed output\n";
  std::cout << "  --help            Show this help message\n\n";
  std::cout << "Examples:\n";
  std::cout << "  " << program_name << " --type normal\n";
  std::cout << "  " << program_name << " --type normal --m 512 --n 1024 --k 256\n";
  std::cout << "  " << program_name << " --type batched --m 256 --n 512 --k 128 --groups 4\n";
  std::cout << "  " << program_name << " --type contiguous --m 2048 --n 512 --k 256 --groups 8\n";
  std::cout << "  " << program_name << " --type masked --m 256 --n 512 --k 128 --groups 4\n";
}

bool parse_args(int argc, char **argv, TestConfig &config) {
  bool type_specified = false;

  for (int i = 1; i < argc; i++) {
    std::string arg = argv[i];

    if (arg == "--help" || arg == "-h") {
      print_usage(argv[0]);
      return false;
    } else if (arg == "--type" && i + 1 < argc) {
      std::string type_str = argv[++i];
      if (type_str == "normal") {
        config.gemm_type = GemmType::Normal;
      } else if (type_str == "batched") {
        config.gemm_type = GemmType::Batched;
      } else if (type_str == "contiguous") {
        config.gemm_type = GemmType::MGroupedContiguous;
      } else if (type_str == "masked") {
        config.gemm_type = GemmType::MGroupedMasked;
      } else {
        std::cerr << "Error: Invalid type '" << type_str << "'. Use normal, batched, contiguous, or masked.\n";
        return false;
      }
      type_specified = true;
    } else if (arg == "--m" && i + 1 < argc) {
      config.M = std::stoll(argv[++i]);
      config.run_all_shapes = false;
    } else if (arg == "--n" && i + 1 < argc) {
      config.N = std::stoll(argv[++i]);
      config.run_all_shapes = false;
    } else if (arg == "--k" && i + 1 < argc) {
      config.K = std::stoll(argv[++i]);
      config.run_all_shapes = false;
    } else if (arg == "--groups" && i + 1 < argc) {
      config.num_groups = std::stoi(argv[++i]);
    } else if (arg == "--atol" && i + 1 < argc) {
      config.atol = std::stof(argv[++i]);
    } else if (arg == "--rtol" && i + 1 < argc) {
      config.rtol = std::stof(argv[++i]);
    } else if (arg == "--verbose") {
      config.verbose = true;
    } else {
      std::cerr << "Error: Unknown argument '" << arg << "'\n";
      print_usage(argv[0]);
      return false;
    }
  }

  if (!type_specified) {
    std::cerr << "Error: --type is required\n";
    print_usage(argv[0]);
    return false;
  }

  if (!config.run_all_shapes) {
    if (config.M <= 0 || config.N <= 0 || config.K <= 0) {
      std::cerr << "Error: M, N, K must all be specified and positive\n";
      return false;
    }
    if (config.N % 128 != 0 || config.K % 128 != 0) {
      std::cerr << "Error: N and K must be multiples of 128 for FP8 block scaling\n";
      return false;
    }
  }

  return true;
}

const char *gemm_type_to_string(GemmType type) {
  switch (type) {
  case GemmType::Normal:
    return "Normal";
  case GemmType::Batched:
    return "Batched";
  case GemmType::MGroupedMasked:
    return "MGroupedMasked";
  case GemmType::MGroupedContiguous:
    return "MGroupedContiguous";
  default:
    return "Unknown";
  }
}

// ============================================================================
// Reference computation
// ============================================================================

// Compute reference BF16 matmul result for all GEMM types
// For grouped/batched types, computes per-group A[g] @ B[g]^T and concatenates
torch::Tensor compute_reference(
    const torch::Tensor &A_bf16,
    const torch::Tensor &B_bf16,
    GemmType gemm_type,
    int64_t M,
    int num_groups) {

  if (gemm_type == GemmType::Normal) {
    return torch::mm(A_bf16, B_bf16.t());
  }

  // For Batched, MGroupedContiguous, and MGroupedMasked:
  // A is (num_groups * M, K), B is (num_groups, N, K)
  // Reference: per-group matmul and concatenate
  std::vector<torch::Tensor> group_results;
  for (int g = 0; g < num_groups; g++) {
    auto A_group = A_bf16.slice(0, g * M, (g + 1) * M);
    auto B_group = B_bf16[g]; // (N, K)
    group_results.push_back(torch::mm(A_group, B_group.t()));
  }
  return torch::cat(group_results, 0);
}

// ============================================================================
// Test functions for each GEMM type
// ============================================================================

bool test_fp8_normal(int64_t M, int64_t N, int64_t K, float atol, float rtol, bool verbose) {
  std::cout << "\n=== Testing FP8 Normal GEMM: M=" << M << ", N=" << N << ", K=" << K << " ===\n";

  try {
    torch::Device device = torch::kCUDA;
    torch::TensorOptions bf16_options = torch::TensorOptions().dtype(torch::kBFloat16).device(device);
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

    // Generate random BF16 inputs
    torch::Tensor A_bf16 = torch::randn({M, K}, bf16_options);
    torch::Tensor B_bf16 = torch::randn({N, K}, bf16_options);

    // Reference: A @ B^T
    torch::Tensor reference = compute_reference(A_bf16, B_bf16, GemmType::Normal, M, 1);

    // Quantize to FP8
    Major sfa_major = Major::K;
    auto [A_fp8, sfa] = test_utils::quantize_fp8_1d_block(A_bf16, sfa_major, device);
    auto [B_fp8, sfb] = test_utils::quantize_fp8_2d_block(B_bf16, device);

    if (verbose) {
      std::cout << "A_bf16 shape: " << shape_to_string(A_bf16.sizes().vec()) << "\n";
      std::cout << "B_bf16 shape: " << shape_to_string(B_bf16.sizes().vec()) << "\n";
      std::cout << "A_fp8 shape: " << shape_to_string(A_fp8.sizes().vec()) << "\n";
      std::cout << "B_fp8 shape: " << shape_to_string(B_fp8.sizes().vec()) << "\n";
      std::cout << "sfa shape: " << shape_to_string(sfa.sizes().vec()) << "\n";
      std::cout << "sfb shape: " << shape_to_string(sfb.sizes().vec()) << "\n";
    }

    // Build custom tensors
    custom::Tensor A_custom = from_torch_tensor(A_fp8);
    A_custom.dtype = TensorDType::FP8;
    A_custom.major = Major::K;

    custom::Tensor sfa_custom = from_torch_tensor(sfa);
    sfa_custom.dtype = TensorDType::FP32;
    sfa_custom.major = sfa_major;

    custom::Tensor B_custom = from_torch_tensor(B_fp8);
    B_custom.dtype = TensorDType::FP8;
    B_custom.major = Major::K;

    custom::Tensor sfb_custom = from_torch_tensor(sfb);
    sfb_custom.dtype = TensorDType::FP32;
    sfb_custom.major = Major::K;

    torch::Tensor D_torch = torch::empty({M, N}, bf16_options);
    custom::Tensor D_custom = from_torch_tensor(D_torch);
    D_custom.dtype = TensorDType::BF16;
    D_custom.major = Major::K;

    // Call the API
    std::pair<custom::Tensor&, custom::Tensor&> act = {A_custom, sfa_custom};
    std::pair<custom::Tensor&, custom::Tensor&> weight = {B_custom, sfb_custom};
    GemmType type = GemmType::Normal;
    std::string compiled_dims = "";

    auto start = std::chrono::high_resolution_clock::now();
    fp8_gemm(act, weight, D_custom, type, compiled_dims, nullptr, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
    std::cout << "Kernel execution time: " << duration.count() << " us\n";

    bool passed = check_tensor_close<__nv_bfloat16>(reference, D_custom, atol, rtol);
    CUDA_CHECK(cudaStreamDestroy(stream));
    return passed;

  } catch (const std::exception &e) {
    std::cerr << "\033[0;31mError: " << e.what() << "\033[0m\n";
    return false;
  }
}

bool test_fp8_batched(int64_t M, int64_t N, int64_t K, int num_groups, float atol, float rtol, bool verbose) {
  std::cout << "\n=== Testing FP8 Batched GEMM: M=" << M << ", N=" << N << ", K=" << K
            << ", Batches=" << num_groups << " ===\n";

  try {
    torch::Device device = torch::kCUDA;
    torch::TensorOptions bf16_options = torch::TensorOptions().dtype(torch::kBFloat16).device(device);
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

    // Batched: A is (num_groups * M, K), B is (num_groups, N, K)
    // Each batch g computes: A[g*M:(g+1)*M, :] @ B[g, :, :]^T
    torch::Tensor A_bf16 = torch::randn({num_groups * M, K}, bf16_options);
    torch::Tensor B_bf16 = torch::randn({num_groups, N, K}, bf16_options);

    // Reference: per-batch matmul
    torch::Tensor reference = compute_reference(A_bf16, B_bf16, GemmType::Batched, M, num_groups);

    // Quantize A to FP8 with 1D block scaling
    Major sfa_major = Major::K;
    auto [A_fp8, sfa] = test_utils::quantize_fp8_1d_block(A_bf16, sfa_major, device);

    // Quantize B to FP8 with 2D block scaling (reshape to 2D first)
    torch::Tensor B_2d = B_bf16.reshape({num_groups * N, K});
    auto [B_fp8, sfb] = test_utils::quantize_fp8_2d_block(B_2d, device);

    if (verbose) {
      std::cout << "A_bf16 shape: " << shape_to_string(A_bf16.sizes().vec()) << "\n";
      std::cout << "B_bf16 shape: " << shape_to_string(B_bf16.sizes().vec()) << "\n";
      std::cout << "A_fp8 shape: " << shape_to_string(A_fp8.sizes().vec()) << "\n";
      std::cout << "B_fp8 shape: " << shape_to_string(B_fp8.sizes().vec()) << "\n";
      std::cout << "sfa shape: " << shape_to_string(sfa.sizes().vec()) << "\n";
      std::cout << "sfb shape: " << shape_to_string(sfb.sizes().vec()) << "\n";
    }

    // Build custom tensors
    int64_t output_M = num_groups * M;

    custom::Tensor A_custom = from_torch_tensor(A_fp8);
    A_custom.dtype = TensorDType::FP8;
    A_custom.major = Major::K;

    custom::Tensor sfa_custom = from_torch_tensor(sfa);
    sfa_custom.dtype = TensorDType::FP32;
    sfa_custom.major = sfa_major;

    // B needs to be seen as (num_groups, N, K) for the kernel
    // Reshape B_fp8 back to 3D for proper stride info
    torch::Tensor B_fp8_3d = B_fp8.reshape({num_groups, N, K});
    custom::Tensor B_custom = from_torch_tensor(B_fp8_3d);
    B_custom.dtype = TensorDType::FP8;
    B_custom.major = Major::K;

    custom::Tensor sfb_custom = from_torch_tensor(sfb);
    sfb_custom.dtype = TensorDType::FP32;
    sfb_custom.major = Major::K;

    torch::Tensor D_torch = torch::empty({output_M, N}, bf16_options);
    custom::Tensor D_custom = from_torch_tensor(D_torch);
    D_custom.dtype = TensorDType::BF16;
    D_custom.major = Major::K;

    // For batched GEMM, we call the kernel directly since the fp8_gemm API
    // wrapper does not currently handle the Batched type.
    // The batched case is like contiguous but the scheduler uses
    // GemmType::Batched logic to stride over fixed-size batch blocks.
    std::string compiled_dims = "";

    GemmConfig gemm_config = search_configs(
        GemmType::Batched,
        M, N, K,
        num_groups,
        A_custom.major, B_custom.major, D_custom.major,
        A_custom.dtype, D_custom.dtype,
        device_prop->get_num_sms());

    // Transform sfa to MN-major for the kernel
    custom::Tensor sfa_mn_major = transform_sf_layout_mn(sfa_custom, stream);

    size_t non_contig_A_stride = A_custom.major == Major::K ? A_custom.stride(0) : A_custom.stride(1);
    size_t non_contig_B_stride = B_custom.major == Major::K ? B_custom.stride(0) : B_custom.stride(1);
    size_t non_contig_D_stride = D_custom.major == Major::K ? D_custom.stride(0) : D_custom.stride(1);

    CUtensorMap a_tensor_map = make_tma_a_desc(A_custom, A_custom.major, num_groups, gemm_config.block_m, gemm_config.block_k,
        non_contig_A_stride, gemm_config.smem_config.swizzle_a_mode, ti_align(gemm_config.block_k, 64));
    CUtensorMap b_tensor_map = make_tma_b_desc(B_custom, B_custom.major, num_groups, gemm_config.block_n, gemm_config.block_k,
        non_contig_B_stride, gemm_config.smem_config.swizzle_b_mode, ti_align(gemm_config.block_k, 64));
    CUtensorMap d_tensor_map = make_tma_d_desc(D_custom, D_custom.major, num_groups, gemm_config.block_m, gemm_config.block_n,
        non_contig_D_stride, gemm_config.smem_config.swizzle_cd_mode, ti_align(gemm_config.block_n, 64));
    CUtensorMap sfa_tensor_map = make_tma_sf_desc(sfa_mn_major, sfa_mn_major.major, num_groups, gemm_config.block_m, gemm_config.block_k);

    LaunchConfig launch_config = {
        dim3(gemm_config.num_math_threads + gemm_config.num_tma_threads, 1, 1),
        dim3(gemm_config.num_sms),
        stream,
        gemm_config.smem_config.smem_size,
        gemm_config.num_tma_multicast
    };

    const SM90_FP8_GEMM1D2D_Runtime::Args args = {
        static_cast<uint32_t>(num_groups),
        static_cast<uint32_t>(M), static_cast<uint32_t>(N), static_cast<uint32_t>(K),
        compiled_dims,
        sfb_custom.major,
        a_tensor_map, b_tensor_map, d_tensor_map, sfa_tensor_map,
        sfb_custom.get_data<float>(), nullptr,
        gemm_config, GemmType::Batched,
        launch_config,
    };

    const std::string& code = LaunchRuntime<SM90_FP8_GEMM1D2D_Runtime>::generate(args);
    std::shared_ptr<KernelRuntime> runtime = compiler->build("sm90_fp8_batched_gemm_1d2d", code);

    auto start = std::chrono::high_resolution_clock::now();
    LaunchRuntime<SM90_FP8_GEMM1D2D_Runtime>::launch(runtime, args);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
    std::cout << "Kernel execution time: " << duration.count() << " us\n";

    bool passed = check_tensor_close<__nv_bfloat16>(reference, D_custom, atol, rtol);
    CUDA_CHECK(cudaStreamDestroy(stream));
    return passed;

  } catch (const std::exception &e) {
    std::cerr << "\033[0;31mError: " << e.what() << "\033[0m\n";
    return false;
  }
}

bool test_fp8_grouped_contiguous(int64_t M, int64_t N, int64_t K, int num_groups, float atol, float rtol, bool verbose) {
  std::cout << "\n=== Testing FP8 Grouped Contiguous GEMM: M=" << M << ", N=" << N << ", K=" << K
            << ", Groups=" << num_groups << " ===\n";

  try {
    torch::Device device = torch::kCUDA;
    torch::TensorOptions bf16_options = torch::TensorOptions().dtype(torch::kBFloat16).device(device);
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

    // Contiguous: A is (M, K) where M is total tokens across all groups
    // B is (num_groups, N, K), one weight per group
    // M must be divisible by num_groups for the reference computation
    int64_t total_M = M;
    int64_t per_group_M = total_M / num_groups;

    torch::Tensor A_bf16 = torch::randn({total_M, K}, bf16_options);
    torch::Tensor B_bf16 = torch::randn({num_groups, N, K}, bf16_options);

    // Reference: per-group matmul
    torch::Tensor reference = compute_reference(A_bf16, B_bf16, GemmType::MGroupedContiguous, per_group_M, num_groups);

    // Quantize to FP8
    Major sfa_major = Major::K;
    auto [A_fp8, sfa] = test_utils::quantize_fp8_1d_block(A_bf16, sfa_major, device);
    torch::Tensor B_2d = B_bf16.reshape({num_groups * N, K});
    auto [B_fp8, sfb] = test_utils::quantize_fp8_2d_block(B_2d, device);

    if (verbose) {
      std::cout << "A_bf16 shape: " << shape_to_string(A_bf16.sizes().vec()) << "\n";
      std::cout << "B_bf16 shape: " << shape_to_string(B_bf16.sizes().vec()) << "\n";
      std::cout << "A_fp8 shape: " << shape_to_string(A_fp8.sizes().vec()) << "\n";
      std::cout << "B_fp8 shape: " << shape_to_string(B_fp8.sizes().vec()) << "\n";
      std::cout << "sfa shape: " << shape_to_string(sfa.sizes().vec()) << "\n";
      std::cout << "sfb shape: " << shape_to_string(sfb.sizes().vec()) << "\n";
    }

    // Build custom tensors
    custom::Tensor A_custom = from_torch_tensor(A_fp8);
    A_custom.dtype = TensorDType::FP8;
    A_custom.major = Major::K;

    custom::Tensor sfa_custom = from_torch_tensor(sfa);
    sfa_custom.dtype = TensorDType::FP32;
    sfa_custom.major = sfa_major;

    torch::Tensor B_fp8_3d = B_fp8.reshape({num_groups, N, K});
    custom::Tensor B_custom = from_torch_tensor(B_fp8_3d);
    B_custom.dtype = TensorDType::FP8;
    B_custom.major = Major::K;

    custom::Tensor sfb_custom = from_torch_tensor(sfb);
    sfb_custom.dtype = TensorDType::FP32;
    sfb_custom.major = Major::K;

    torch::Tensor D_torch = torch::empty({total_M, N}, bf16_options);
    custom::Tensor D_custom = from_torch_tensor(D_torch);
    D_custom.dtype = TensorDType::BF16;
    D_custom.major = Major::K;

    // Generate contiguous grouped layout: maps each row to its group index
    torch::Tensor grouped_layout_tensor = test_utils::generate_contiguous_grouped_layout(total_M, num_groups, device);
    int *grouped_layout = grouped_layout_tensor.data_ptr<int>();

    // Call the API
    std::pair<custom::Tensor&, custom::Tensor&> act = {A_custom, sfa_custom};
    std::pair<custom::Tensor&, custom::Tensor&> weight = {B_custom, sfb_custom};
    GemmType type = GemmType::MGroupedContiguous;
    std::string compiled_dims = "";

    auto start = std::chrono::high_resolution_clock::now();
    fp8_gemm(act, weight, D_custom, type, compiled_dims, grouped_layout, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
    std::cout << "Kernel execution time: " << duration.count() << " us\n";

    bool passed = check_tensor_close<__nv_bfloat16>(reference, D_custom, atol, rtol);
    CUDA_CHECK(cudaStreamDestroy(stream));
    return passed;

  } catch (const std::exception &e) {
    std::cerr << "\033[0;31mError: " << e.what() << "\033[0m\n";
    return false;
  }
}

bool test_fp8_grouped_masked(int64_t M, int64_t N, int64_t K, int num_groups, float atol, float rtol, bool verbose) {
  std::cout << "\n=== Testing FP8 Grouped Masked GEMM: M=" << M << ", N=" << N << ", K=" << K
            << ", Groups=" << num_groups << " ===\n";

  try {
    torch::Device device = torch::kCUDA;
    torch::TensorOptions bf16_options = torch::TensorOptions().dtype(torch::kBFloat16).device(device);
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

    // Masked: A is (num_groups * max_M, K) with max_M rows per group
    // B is (num_groups, N, K)
    // Each group may use fewer than max_M rows (specified by grouped_layout)
    int64_t max_M = M;
    int64_t total_M = num_groups * max_M;

    torch::Tensor A_bf16 = torch::randn({total_M, K}, bf16_options);
    torch::Tensor B_bf16 = torch::randn({num_groups, N, K}, bf16_options);

    // Generate masked grouped layout: per-group valid row counts
    torch::Tensor grouped_layout_tensor = test_utils::generate_masked_grouped_layout(max_M, num_groups, device);

    // Reference: compute per-group matmuls using the full max_M rows
    // (the mask determines which rows are valid, but we compute all for reference)
    torch::Tensor reference = compute_reference(A_bf16, B_bf16, GemmType::MGroupedMasked, max_M, num_groups);

    // Quantize to FP8
    Major sfa_major = Major::K;
    auto [A_fp8, sfa] = test_utils::quantize_fp8_1d_block(A_bf16, sfa_major, device);
    torch::Tensor B_2d = B_bf16.reshape({num_groups * N, K});
    auto [B_fp8, sfb] = test_utils::quantize_fp8_2d_block(B_2d, device);

    if (verbose) {
      std::cout << "A_bf16 shape: " << shape_to_string(A_bf16.sizes().vec()) << "\n";
      std::cout << "B_bf16 shape: " << shape_to_string(B_bf16.sizes().vec()) << "\n";
      std::cout << "A_fp8 shape: " << shape_to_string(A_fp8.sizes().vec()) << "\n";
      std::cout << "B_fp8 shape: " << shape_to_string(B_fp8.sizes().vec()) << "\n";
      std::cout << "sfa shape: " << shape_to_string(sfa.sizes().vec()) << "\n";
      std::cout << "sfb shape: " << shape_to_string(sfb.sizes().vec()) << "\n";
      std::cout << "grouped_layout shape: " << shape_to_string(grouped_layout_tensor.sizes().vec()) << "\n";
    }

    // Build custom tensors
    custom::Tensor A_custom = from_torch_tensor(A_fp8);
    A_custom.dtype = TensorDType::FP8;
    A_custom.major = Major::K;

    custom::Tensor sfa_custom = from_torch_tensor(sfa);
    sfa_custom.dtype = TensorDType::FP32;
    sfa_custom.major = sfa_major;

    torch::Tensor B_fp8_3d = B_fp8.reshape({num_groups, N, K});
    custom::Tensor B_custom = from_torch_tensor(B_fp8_3d);
    B_custom.dtype = TensorDType::FP8;
    B_custom.major = Major::K;

    custom::Tensor sfb_custom = from_torch_tensor(sfb);
    sfb_custom.dtype = TensorDType::FP32;
    sfb_custom.major = Major::K;

    torch::Tensor D_torch = torch::empty({total_M, N}, bf16_options);
    custom::Tensor D_custom = from_torch_tensor(D_torch);
    D_custom.dtype = TensorDType::BF16;
    D_custom.major = Major::K;

    int *grouped_layout = grouped_layout_tensor.data_ptr<int>();

    // Call the API
    std::pair<custom::Tensor&, custom::Tensor&> act = {A_custom, sfa_custom};
    std::pair<custom::Tensor&, custom::Tensor&> weight = {B_custom, sfb_custom};
    GemmType type = GemmType::MGroupedMasked;
    std::string compiled_dims = "";

    auto start = std::chrono::high_resolution_clock::now();
    fp8_gemm(act, weight, D_custom, type, compiled_dims, grouped_layout, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);
    std::cout << "Kernel execution time: " << duration.count() << " us\n";

    // For masked GEMM, only compare the valid rows per group
    // The masked layout tells us how many rows are valid for each group
    torch::Tensor layout_cpu = grouped_layout_tensor.cpu();
    auto layout_accessor = layout_cpu.accessor<int32_t, 1>();

    bool all_passed = true;
    for (int g = 0; g < num_groups; g++) {
      int valid_rows = layout_accessor[g];
      int64_t group_offset = g * max_M;

      torch::Tensor ref_group = reference.slice(0, group_offset, group_offset + valid_rows);
      torch::Tensor out_group = D_torch.slice(0, group_offset, group_offset + valid_rows);

      bool group_pass = torch::allclose(ref_group, out_group, rtol, atol);
      if (!group_pass) {
        std::cout << "\033[0;31mGroup " << g << " FAILED (valid_rows=" << valid_rows << ")\033[0m\n";
        auto diff = torch::abs(ref_group - out_group);
        std::cout << "\033[0;31mMax diff: " << diff.max().item().toFloat()
                  << ", Mean diff: " << diff.mean().item().toFloat() << "\033[0m\n";
        all_passed = false;
      } else {
        std::cout << "\033[0;32mGroup " << g << " passed (valid_rows=" << valid_rows << ")\033[0m\n";
      }
    }

    CUDA_CHECK(cudaStreamDestroy(stream));
    return all_passed;

  } catch (const std::exception &e) {
    std::cerr << "\033[0;31mError: " << e.what() << "\033[0m\n";
    return false;
  }
}

// ============================================================================
// Main
// ============================================================================

int main(int argc, char **argv) {
  TestConfig config;

  if (!parse_args(argc, argv, config)) {
    return 1;
  }

  if (!torch::cuda::is_available()) {
    std::cerr << "Error: CUDA is not available\n";
    return 1;
  }

  std::cout << "============================================\n";
  std::cout << "FP8 GEMM Testing Harness\n";
  std::cout << "GEMM Type: " << gemm_type_to_string(config.gemm_type) << "\n";
  std::cout << "============================================\n";

  int passed = 0, failed = 0;
  Compiler::init_static_vars(get_env<std::string>("LIBRARY_ROOT_PATH", ""), get_env<std::string>("CUDA_HOME_PATH"));

  auto run_test = [&](const TestShape &shape) {
    bool result = false;

    switch (config.gemm_type) {
    case GemmType::Normal:
      result = test_fp8_normal(shape.M, shape.N, shape.K, config.atol, config.rtol, config.verbose);
      break;
    case GemmType::Batched:
      result = test_fp8_batched(shape.M, shape.N, shape.K, shape.num_groups, config.atol, config.rtol, config.verbose);
      break;
    case GemmType::MGroupedContiguous:
      result = test_fp8_grouped_contiguous(shape.M, shape.N, shape.K, shape.num_groups, config.atol, config.rtol, config.verbose);
      break;
    case GemmType::MGroupedMasked:
      result = test_fp8_grouped_masked(shape.M, shape.N, shape.K, shape.num_groups, config.atol, config.rtol, config.verbose);
      break;
    }

    if (result) {
      passed++;
    } else {
      failed++;
    }
  };

  if (config.run_all_shapes) {
    const std::vector<TestShape> *shapes = nullptr;

    switch (config.gemm_type) {
    case GemmType::Normal:
      shapes = &normal_shapes;
      break;
    case GemmType::Batched:
      shapes = &batched_shapes;
      break;
    case GemmType::MGroupedContiguous:
      shapes = &contiguous_shapes;
      break;
    case GemmType::MGroupedMasked:
      shapes = &masked_shapes;
      break;
    }

    for (const auto &shape : *shapes) {
      run_test(shape);
    }
  } else {
    TestShape shape = {config.M, config.N, config.K, config.num_groups, "Custom shape"};
    run_test(shape);
  }

  std::cout << "\n============================================\n";
  std::cout << "Test Summary\n";
  std::cout << "============================================\n";
  std::cout << "Passed: " << passed << "\n";
  std::cout << "Failed: " << failed << "\n";

  if (failed > 0) {
    std::cout << "\033[0;31mSome tests FAILED\033[0m\n";
    return 1;
  } else {
    std::cout << "\033[0;32mAll tests PASSED\033[0m\n";
    return 0;
  }
}
