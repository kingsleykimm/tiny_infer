/*
 * FP8 GEMM Testing Harness for sm90_fp8_gemm_1d2d kernel
 *
 * Usage:
 *   ./test_fp8 --type <normal|masked|contiguous> [--m M] [--n N] [--k K] [--groups G]
 *
 * Examples:
 *   ./test_fp8 --type normal --m 512 --n 1024 --k 256
 *   ./test_fp8 --type masked --m 256 --n 512 --k 128 --groups 4
 *   ./test_fp8 --type contiguous --m 1024 --n 512 --k 256 --groups 8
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
#include <tiny_infer/jit/impls/sm90_fp8_gemm_1d2d.hpp>
#include <tiny_infer/utils/dtype.h>
#include <tiny_infer/utils/tensor.h>
#include <tiny_infer/utils/types.h>

// Default test shapes aligned to 128 for FP8 block scaling
struct TestShape {
  int64_t M, N, K;
  int num_groups;
  const char *description;
};

static const std::vector<TestShape> default_shapes = {
    // Small shapes
    {128, 128, 128, 1, "Small square (128x128x128)"},
    {256, 256, 256, 1, "Medium square (256x256x256)"},
    {512, 512, 512, 1, "Large square (512x512x512)"},

    // Rectangular shapes (typical LLM dimensions)
    {128, 4096, 1024, 1, "LLM-like narrow M (128x4096x1024)"},
    {256, 4096, 1024, 1, "LLM-like medium M (256x4096x1024)"},
    {512, 4096, 1024, 1, "LLM-like wide M (512x4096x1024)"},

    // Very wide N (attention projections)
    {128, 8192, 1024, 1, "Wide N (128x8192x1024)"},

    // Different K sizes
    {256, 1024, 256, 1, "Small K (256x1024x256)"},
    {256, 1024, 512, 1, "Medium K (256x1024x512)"},
    {256, 1024, 1024, 1, "Large K (256x1024x1024)"},
};

static const std::vector<TestShape> grouped_shapes = {
    // Grouped GEMM shapes (for MoE)
    {1024, 512, 256, 4, "4 groups (1024x512x256)"},
    {2048, 512, 256, 8, "8 groups (2048x512x256)"},
    {4096, 1024, 512, 16, "16 groups (4096x1024x512)"},
};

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

void print_usage(const char *program_name) {
  std::cout << "FP8 GEMM Testing Harness for sm90_fp8_gemm_1d2d kernel\n\n";
  std::cout << "Usage: " << program_name << " --type <normal|masked|contiguous> [options]\n\n";
  std::cout << "Options:\n";
  std::cout << "  --type <type>     GEMM type: normal, masked, or contiguous (required)\n";
  std::cout << "  --m <M>           M dimension (default: run all default shapes)\n";
  std::cout << "  --n <N>           N dimension (must be multiple of 128)\n";
  std::cout << "  --k <K>           K dimension (must be multiple of 128)\n";
  std::cout << "  --groups <G>      Number of groups for grouped GEMM (default: 1)\n";
  std::cout << "  --atol <tol>      Absolute tolerance (default: 0.1)\n";
  std::cout << "  --rtol <tol>      Relative tolerance (default: 0.1)\n";
  std::cout << "  --verbose         Print detailed output\n";
  std::cout << "  --help            Show this help message\n\n";
  std::cout << "Examples:\n";
  std::cout << "  " << program_name << " --type normal\n";
  std::cout << "  " << program_name << " --type normal --m 512 --n 1024 --k 256\n";
  std::cout << "  " << program_name << " --type masked --groups 4\n";
  std::cout << "  " << program_name << " --type contiguous --m 2048 --n 512 --k 256 --groups 8\n";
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
      } else if (type_str == "masked") {
        config.gemm_type = GemmType::MGroupedMasked;
      } else if (type_str == "contiguous") {
        config.gemm_type = GemmType::MGroupedContiguous;
      } else {
        std::cerr << "Error: Invalid type '" << type_str << "'. Use normal, masked, or contiguous.\n";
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

  // Validate dimensions if specified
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
  case GemmType::MGroupedMasked:
    return "MGroupedMasked";
  case GemmType::MGroupedContiguous:
    return "MGroupedContiguous";
  case GemmType::Batched:
    return "Batched";
  default:
    return "Unknown";
  }
}

// Test a single FP8 GEMM configuration
bool test_fp8_gemm(int64_t M, int64_t N, int64_t K, GemmType gemm_type, int num_groups, float atol, float rtol,
                   bool verbose) {
  std::cout << "\n=== Testing FP8 GEMM: M=" << M << ", N=" << N << ", K=" << K
            << ", Type=" << gemm_type_to_string(gemm_type) << ", Groups=" << num_groups << " ===\n";

  try {
    torch::Device device = torch::kCUDA;
    torch::TensorOptions bf16_options = torch::TensorOptions().dtype(torch::kBFloat16).device(device);
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

    // Generate random input tensors in BF16
    torch::Tensor A_bf16, B_bf16;
    torch::Tensor reference;

    if (gemm_type == GemmType::Normal) {
      // Normal GEMM: A is (M, K), B is (N, K)
      A_bf16 = torch::randn({M, K}, bf16_options);
      B_bf16 = torch::randn({N, K}, bf16_options);
      // Reference: A @ B.T in BF16
      reference = torch::mm(A_bf16, B_bf16.t());
    } else if (gemm_type == GemmType::MGroupedContiguous) {
      // Grouped contiguous: A is (M * num_groups, K), B is (num_groups, N, K)
      A_bf16 = torch::randn({M * num_groups, K}, bf16_options);
      B_bf16 = torch::randn({num_groups, N, K}, bf16_options);
      // Reference: compute per-group matmuls and concatenate
      std::vector<torch::Tensor> group_results;
      for (int g = 0; g < num_groups; g++) {
        auto A_group = A_bf16.slice(0, g * M, (g + 1) * M);
        auto B_group = B_bf16[g]; // (N, K)
        group_results.push_back(torch::mm(A_group, B_group.t()));
      }
      reference = torch::cat(group_results, 0);
    } else if (gemm_type == GemmType::MGroupedMasked) {
      // Grouped masked: A is (num_groups * max_M, K), B is (num_groups, N, K)
      A_bf16 = torch::randn({num_groups * M, K}, bf16_options);
      B_bf16 = torch::randn({num_groups, N, K}, bf16_options);
      // Reference: compute per-group matmuls
      std::vector<torch::Tensor> group_results;
      for (int g = 0; g < num_groups; g++) {
        auto A_group = A_bf16.slice(0, g * M, (g + 1) * M);
        auto B_group = B_bf16[g];
        group_results.push_back(torch::mm(A_group, B_group.t()));
      }
      reference = torch::cat(group_results, 0);
    }

    // Quantize A to FP8 with 1D block scaling
    Major sfa_major = Major::MN;
    auto [A_fp8, sfa] = test_utils::quantize_fp8_1d_block(A_bf16, sfa_major, device);

    // Quantize B to FP8 with 2D block scaling
    // For grouped case, reshape B to 2D first
    torch::Tensor B_for_quant = (gemm_type == GemmType::Normal) ? B_bf16 : B_bf16.reshape({num_groups * N, K});
    auto [B_fp8, sfb] = test_utils::quantize_fp8_2d_block(B_for_quant, device);

    if (verbose) {
      std::cout << "A_bf16 shape: " << test_utils::shape_to_string(A_bf16.sizes().vec()) << "\n";
      std::cout << "B_bf16 shape: " << test_utils::shape_to_string(B_bf16.sizes().vec()) << "\n";
      std::cout << "A_fp8 shape: " << test_utils::shape_to_string(A_fp8.sizes().vec()) << "\n";
      std::cout << "B_fp8 shape: " << test_utils::shape_to_string(B_fp8.sizes().vec()) << "\n";
      std::cout << "sfa shape: " << test_utils::shape_to_string(sfa.sizes().vec()) << "\n";
      std::cout << "sfb shape: " << test_utils::shape_to_string(sfb.sizes().vec()) << "\n";
    }

    // Create custom tensors for the kernel

    int64_t output_M = gemm_type == GemmType::Normal ? M : M * num_groups;
    custom::Tensor A_custom = test_utils::from_torch_tensor(A_fp8);
    A_custom.dtype = TensorDType::FP8;
    A_custom.major = Major::K; // Row-major

    custom::Tensor B_custom = test_utils::from_torch_tensor(B_fp8);
    B_custom.dtype = TensorDType::FP8;
    B_custom.major = Major::K; // Row-major

    custom::Tensor sfa_custom = test_utils::from_torch_tensor(sfa);
    sfa_custom.dtype = TensorDType::FP32;
    sfa_custom.major = sfa_major;

    custom::Tensor sfb_custom = test_utils::from_torch_tensor(sfb);
    sfb_custom.dtype = TensorDType::FP32;
    sfb_custom.major = Major::K; // K-major for 2D block scaling

    // Create output tensor
    torch::Tensor D_torch = torch::empty({output_M, N}, bf16_options);
    custom::Tensor D_custom = test_utils::from_torch_tensor(D_torch);
    D_custom.dtype = TensorDType::BF16;
    D_custom.major = Major::K;

    // Generate grouped layout if needed
    torch::Tensor grouped_layout_tensor;
    int *grouped_layout = nullptr;

    if (gemm_type == GemmType::MGroupedContiguous) {
      grouped_layout_tensor = test_utils::generate_contiguous_grouped_layout(output_M, num_groups, device);
      grouped_layout = grouped_layout_tensor.data_ptr<int>();
    } else if (gemm_type == GemmType::MGroupedMasked) {
      grouped_layout_tensor = test_utils::generate_masked_grouped_layout(M, num_groups, device);
      grouped_layout = grouped_layout_tensor.data_ptr<int>();
    }

    printf("Constructed tensors \n");
    // Run the kernel
    std::string compiled_dims = ""; // Dynamic dimensions
    auto start = std::chrono::high_resolution_clock::now();

    if (gemm_type == GemmType::Normal) {
      sm90_fp8_gemm_1d2d(A_custom, B_custom, sfa_custom, sfb_custom, D_custom, gemm_type, compiled_dims, stream);
    } else if (gemm_type == GemmType::MGroupedContiguous) {
      sm90_fp8_grouped_gemm_1d2d_contiguous(A_custom, B_custom, sfa_custom, sfb_custom, D_custom, gemm_type,
                                            compiled_dims, grouped_layout, stream);
    } else if (gemm_type == GemmType::MGroupedMasked) {
      sm90_fp8_grouped_gemm_1d2d_masked(A_custom, B_custom, sfa_custom, sfb_custom, D_custom, gemm_type, compiled_dims,
                                        grouped_layout, stream);
    }

    CUDA_CHECK(cudaStreamSynchronize(stream));
    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::microseconds>(end - start);

    std::cout << "Kernel execution time: " << duration.count() << " us\n";

    // Compare results
    bool passed = test_utils::check_tensor_close<__nv_bfloat16>(reference, D_custom, atol, rtol);

    CUDA_CHECK(cudaStreamDestroy(stream));

    return passed;

  } catch (const std::exception &e) {
    std::cerr << "\033[0;31mError: " << e.what() << "\033[0m\n";
    return false;
  }
}

int main(int argc, char **argv) {
  TestConfig config;

  if (!parse_args(argc, argv, config)) {
    return 1;
  }

  // Check CUDA availability
  if (!torch::cuda::is_available()) {
    std::cerr << "Error: CUDA is not available\n";
    return 1;
  }

  std::cout << "============================================\n";
  std::cout << "FP8 GEMM Testing Harness\n";
  std::cout << "GEMM Type: " << gemm_type_to_string(config.gemm_type) << "\n";
  std::cout << "============================================\n";

  int passed = 0, failed = 0;
  Compiler::init_static_vars(get_env<fs::path>("LIBRARY_ROOT_PATH", ""), get_env<fs::path>("CUDA_HOME_PATH"));

  if (config.run_all_shapes) {
    // Run all default shapes
    const auto &shapes = (config.gemm_type == GemmType::Normal) ? default_shapes : grouped_shapes;

    for (const auto &shape : shapes) {
      int groups = (config.gemm_type == GemmType::Normal) ? 1 : shape.num_groups;
      bool result =
          test_fp8_gemm(shape.M, shape.N, shape.K, config.gemm_type, groups, config.atol, config.rtol, config.verbose);

      if (result) {
        passed++;
      } else {
        failed++;
      }
    }
  } else {
    // Run single specified shape
    bool result = test_fp8_gemm(config.M, config.N, config.K, config.gemm_type, config.num_groups, config.atol,
                                config.rtol, config.verbose);

    if (result) {
      passed++;
    } else {
      failed++;
    }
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
