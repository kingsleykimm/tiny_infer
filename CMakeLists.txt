cmake_minimum_required(VERSION 3.18)

# MUST set CUDA architecture BEFORE project() to take effect
# 90a = Hopper with accelerated features (TMA, wgmma, etc.)
set(CMAKE_CUDA_ARCHITECTURES 90a)

# Project name and languages
project(tiny_infer LANGUAGES CXX CUDA)

# Generate compile_commands.json for clangd
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Set C++ standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Debug options
option(CUDA_DEBUG_SYNC "Add cudaDeviceSynchronize after kernel launches for debugging" OFF)
if(CUDA_DEBUG_SYNC)
  add_compile_definitions(CUDA_DEBUG_SYNC=1)
  add_compile_definitions(DEBUG)
endif()

# Output directories
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})


# Use pre-built tokenizers-cpp library (built separately in run_cmake.sh)
set(TOKENIZER_CPP_PATH ${CMAKE_SOURCE_DIR}/third_party/tokenizers-cpp)

# Check if pre-built library exists
set(TOKENIZERS_PREBUILT_DIR ${TOKENIZER_CPP_PATH}/build_tokenizers)
if(EXISTS ${TOKENIZERS_PREBUILT_DIR}/libtokenizers_cpp.a)
    message(STATUS "Using pre-built tokenizers-cpp from ${TOKENIZERS_PREBUILT_DIR}")
    
    # Create imported library target
    add_library(tokenizers_cpp STATIC IMPORTED)
    set_target_properties(tokenizers_cpp PROPERTIES
        IMPORTED_LOCATION ${TOKENIZERS_PREBUILT_DIR}/libtokenizers_cpp.a
        INTERFACE_INCLUDE_DIRECTORIES ${TOKENIZER_CPP_PATH}/include
    )
else()
    message(STATUS "Pre-built tokenizers-cpp not found, building from source")
    add_subdirectory(${TOKENIZER_CPP_PATH} tokenizers EXCLUDE_FROM_ALL)
endif()

# Find CUDA
find_package(CUDAToolkit REQUIRED COMPONENTS cudart cublas cublasLt nvml cuda_driver nvrtc nvJitLink)

# Fallback: manually locate cudadevrt if CMake didn’t define CUDA::cudadevrt
if(NOT TARGET CUDA::cudadevrt)
  find_library(CUDA_cudadevrt_LIBRARY
    NAMES cudadevrt
    HINTS ${CUDAToolkit_LIBRARY_DIR} ${CMAKE_CUDA_IMPLICIT_LINK_DIRECTORIES})
  if(NOT CUDA_cudadevrt_LIBRARY)
    message(FATAL_ERROR "cudadevrt library not found")
  endif()
  add_library(CUDA::cudadevrt STATIC IMPORTED GLOBAL)
  set_target_properties(CUDA::cudadevrt PROPERTIES
    IMPORTED_LOCATION "${CUDA_cudadevrt_LIBRARY}")
endif()
# Detect GPU compute capability
if(NOT DEFINED GPU_COMPUTE_CAPABILITY)
    execute_process(
        COMMAND nvidia-smi --query-gpu=compute_cap --format=csv,noheader
        OUTPUT_VARIABLE GPU_COMPUTE_CAP_OUTPUT
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    string(REPLACE "." "" GPU_COMPUTE_CAPABILITY ${GPU_COMPUTE_CAP_OUTPUT})
    string(STRIP "${GPU_COMPUTE_CAPABILITY}" GPU_COMPUTE_CAPABILITY)
    # Get first GPU if multiple
    string(REGEX MATCH "^[0-9]+" GPU_COMPUTE_CAPABILITY "${GPU_COMPUTE_CAPABILITY}")
endif()

message(STATUS "GPU Compute Capability: ${GPU_COMPUTE_CAPABILITY}")

# # Set CUDA architectures
# if(GPU_COMPUTE_CAPABILITY)
#     set(CMAKE_CUDA_ARCHITECTURES ${GPU_COMPUTE_CAPABILITY})
# endif()

# CMAKE_CUDA_ARCHITECTURES is set before project() at the top of this file
# set(TORCH_CUDA_ARCH_LIST 90)
# Compiler flags
# set(CMAKE_CXX_FLAGS_RELEASE "-Ofast -march=native")
# set(CMAKE_CXX_FLAGS_DEBUG "-g -O0")

# Reduce template error verbosity (GCC/Clang)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -ftemplate-backtrace-limit=5 -fexceptions -Wno-return-type")

# Use the correct GCC runtime library path (needed for __cxa_call_terminate symbol)
# Get the GCC installation directory from the compiler
execute_process(
    COMMAND ${CMAKE_CXX_COMPILER} -print-file-name=libstdc++.so
    OUTPUT_VARIABLE GCC_LIBSTDCXX_PATH
    OUTPUT_STRIP_TRAILING_WHITESPACE
)
get_filename_component(GCC_LIB_DIR ${GCC_LIBSTDCXX_PATH} DIRECTORY)
message(STATUS "GCC library directory: ${GCC_LIB_DIR}")

# Add rpath and link directory for GCC's libstdc++
set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -L${GCC_LIB_DIR} -Wl,-rpath,${GCC_LIB_DIR}")
link_directories(${GCC_LIB_DIR})

# CUDA flags
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --threads=0 --use_fast_math -Xcompiler -fPIC -Xcompiler -fexceptions")
set(CMAKE_CUDA_HOST_LINK_LAUNCHER "${CMAKE_CXX_COMPILER}")
set(TORCH_CUDA_ARCH_LIST "9.0a")
# set(CMAKE_CUDA_FLAGS_RELEASE "-O3")
set(CMAKE_CUDA_FLAGS_DEBUG "-g -O3")

# Precision setting (default to BF16)
set(PRECISION "BF16" CACHE STRING "Precision mode: FP32, FP16, or BF16")
set_property(CACHE PRECISION PROPERTY STRINGS FP32 FP16 BF16)

if(PRECISION STREQUAL "FP32")
    add_compile_definitions(ENABLE_FP32)
elseif(PRECISION STREQUAL "FP16")
    add_compile_definitions(ENABLE_FP16)
else()
    add_compile_definitions(ENABLE_BF16)
endif()

# Include directories
# - include/ contains all public headers (tiny_infer library)
# - src/ contains implementation files
include_directories(
    ${CMAKE_SOURCE_DIR}/include
    ${CUDAToolkit_INCLUDE_DIRS}
)

# Add CUDA include paths explicitly for IntelliSense
include_directories(SYSTEM
    ${CUDAToolkit_INCLUDE_DIRS}
)

# Check for OpenMP
find_package(OpenMP)
if(OpenMP_CXX_FOUND)
    message(STATUS "✓ OpenMP found")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS}")
else()
    message(STATUS "✗ OpenMP not found")
endif()

# Check for NCCL (multi-GPU support)
find_library(NCCL_LIBRARY nccl)
if(NCCL_LIBRARY)
    message(STATUS "✓ NCCL found, enabling multi-GPU support")
    add_compile_definitions(MULTI_GPU)
    set(NCCL_LIBRARIES ${NCCL_LIBRARY})
else()
    message(STATUS "✗ NCCL not found, disabling multi-GPU support")
    set(NCCL_LIBRARIES "")
endif()

# Check for MPI
find_package(MPI)
if(MPI_CXX_FOUND)
    message(STATUS "✓ MPI found")
    include_directories(${MPI_CXX_INCLUDE_DIRS})
    add_compile_definitions(USE_MPI)
    set(MPI_LIBRARIES ${MPI_CXX_LIBRARIES})
else()
    message(STATUS "✗ MPI not found")
    set(MPI_LIBRARIES "")
endif()


# cuDNN support (optional, disabled by default)
option(USE_CUDNN "Enable cuDNN for flash attention" OFF)
if(USE_CUDNN)
    find_path(CUDNN_FRONTEND_INCLUDE_DIR 
        NAMES cudnn_frontend.h
        PATHS 
            $ENV{HOME}/cudnn-frontend/include
            ${CMAKE_SOURCE_DIR}/cudnn-frontend/include
    )
    
    find_library(CUDNN_LIBRARY cudnn)
    
    if(CUDNN_FRONTEND_INCLUDE_DIR AND CUDNN_LIBRARY)
        message(STATUS "✓ cuDNN found, will run with flash-attention")
        include_directories(${CUDNN_FRONTEND_INCLUDE_DIR})
        add_compile_definitions(ENABLE_CUDNN)
        set(CUDNN_LIBRARIES ${CUDNN_LIBRARY})
    else()
        message(WARNING "✗ cuDNN not found. See the README for install instructions")
        set(CUDNN_LIBRARIES "")
    endif()
else()
    message(STATUS "→ cuDNN is manually disabled by default, use -DUSE_CUDNN=ON to enable")
    set(CUDNN_LIBRARIES "")
endif()

option(USE_CUTLASS "Enable CUTLASS kernels" ON)
option(CUTLASS_FETCH "Download CUTLASS automatically when CUTLASS_ROOT is not provided" ON)
set(CUTLASS_ROOT "" CACHE PATH "Path to an existing CUTLASS checkout (leave empty to auto-fetch)")
set(CUTLASS_TAG "v4.2.0" CACHE STRING "Cutlass git tag or branch to fetch when CUTLASS_FETCH=ON")

if(USE_CUTLASS)
    set(_cutlass_use_fetch FALSE)
    if(CUTLASS_ROOT)
        if(IS_ABSOLUTE "${CUTLASS_ROOT}")
            set(_cutlass_root_path "${CUTLASS_ROOT}")
        else()
            get_filename_component(_cutlass_root_path "${CUTLASS_ROOT}" ABSOLUTE BASE_DIR "${CMAKE_BINARY_DIR}")
        endif()

        if(EXISTS "${_cutlass_root_path}/include/cutlass/cutlass.h")
            set(_cutlass_dir "${_cutlass_root_path}")
        elseif(CUTLASS_FETCH)
            message(WARNING "CUTLASS_ROOT (${_cutlass_root_path}) is invalid, falling back to FetchContent into ${CMAKE_BINARY_DIR}/_deps")
            set(_cutlass_use_fetch TRUE)
        else()
            message(FATAL_ERROR "CUTLASS_ROOT (${_cutlass_root_path}) does not contain include/cutlass/cutlass.h")
        endif()
    elseif(CUTLASS_FETCH)
        set(_cutlass_use_fetch TRUE)
    else()
        message(FATAL_ERROR "USE_CUTLASS is ON but CUTLASS_ROOT is empty and CUTLASS_FETCH is OFF")
    endif()

    if(NOT _cutlass_use_fetch)
        message(STATUS "Using CUTLASS from CUTLASS_ROOT=${_cutlass_dir}")

        # Copy CUTE/CUTLASS headers into include/tiny_infer/ for JIT compilation
        set(JIT_INCLUDE_DIR "${CMAKE_SOURCE_DIR}/include")
        set(CUTE_DST "${JIT_INCLUDE_DIR}/cute")
        set(CUTLASS_DST "${JIT_INCLUDE_DIR}/cutlass")

        if(NOT EXISTS "${CUTE_DST}" OR NOT EXISTS "${CUTLASS_DST}")
            message(STATUS "Copying CUTE/CUTLASS headers to ${JIT_INCLUDE_DIR} for JIT compilation")
            file(COPY "${_cutlass_dir}/include/cute" DESTINATION "${JIT_INCLUDE_DIR}")
            file(COPY "${_cutlass_dir}/include/cutlass" DESTINATION "${JIT_INCLUDE_DIR}")
        endif()
    else()
        include(FetchContent)

        set(CUTLASS_ENABLE_HEADERS_ONLY ON CACHE BOOL "" FORCE)
        set(CUTLASS_ENABLE_LIBRARY OFF CACHE BOOL "" FORCE)
        set(CUTLASS_ENABLE_TOOLS OFF CACHE BOOL "" FORCE)
        set(CUTLASS_ENABLE_PROFILER OFF CACHE BOOL "" FORCE)
        set(CUTLASS_ENABLE_EXAMPLES OFF CACHE BOOL "" FORCE)
        set(CUTLASS_ENABLE_TESTS OFF CACHE BOOL "" FORCE)
        
        FetchContent_Declare(
            cutlass
            GIT_REPOSITORY https://github.com/NVIDIA/cutlass.git
            GIT_TAG ${CUTLASS_TAG}
            GIT_SHALLOW TRUE
            UPDATE_DISCONNECTED FALSE
        )
        FetchContent_MakeAvailable(cutlass)
        set(_cutlass_dir "${cutlass_SOURCE_DIR}")
        message(STATUS "Using CUTLASS from ${_cutlass_dir}")

        # Copy CUTE/CUTLASS headers into include/tiny_infer/ for JIT compilation
        # This mirrors DeepGEMM's approach of bundling these headers with the library
        set(JIT_INCLUDE_DIR "${CMAKE_SOURCE_DIR}/include/")
        set(CUTE_DST "${JIT_INCLUDE_DIR}/cute")
        set(CUTLASS_DST "${JIT_INCLUDE_DIR}/cutlass")

        if(NOT EXISTS "${CUTE_DST}" OR NOT EXISTS "${CUTLASS_DST}")
            message(STATUS "Copying CUTE/CUTLASS headers to ${JIT_INCLUDE_DIR} for JIT compilation")
            file(COPY "${_cutlass_dir}/include/cute" DESTINATION "${JIT_INCLUDE_DIR}")
            file(COPY "${_cutlass_dir}/include/cutlass" DESTINATION "${JIT_INCLUDE_DIR}")
        endif()
    endif()

    set(CUTLASS_INCLUDE_DIRS
        ${_cutlass_dir}/include
        ${_cutlass_dir}/tools/util/include
    )
else()
    set(CUTLASS_INCLUDE_DIRS "")
endif()

# libtorch detection and auto-download
set(TORCH_VERSION 2.9.0)

include(FetchContent)

set(_libtorch_manual_root ${CMAKE_BINARY_DIR}/_deps/libtorch)
if(EXISTS ${_libtorch_manual_root}/share/cmake/Torch/TorchConfig.cmake)
    message(STATUS "Detected manual libtorch installation at ${_libtorch_manual_root}")
    set(Torch_DIR ${_libtorch_manual_root}/share/cmake/Torch CACHE PATH "libtorch directory")
    list(PREPEND CMAKE_PREFIX_PATH ${_libtorch_manual_root}/share/cmake/Torch)
    list(PREPEND CMAKE_PREFIX_PATH ${_libtorch_manual_root})
endif()

if(NOT DEFINED TORCH_VARIANT)
    set(_gpu_capability 0)
    if(DEFINED GPU_COMPUTE_CAPABILITY AND GPU_COMPUTE_CAPABILITY)
        string(REGEX MATCH "^[0-9]+" _cap_match "${GPU_COMPUTE_CAPABILITY}")
        if(_cap_match)
            set(_gpu_capability ${_cap_match})
        endif()
    endif()

    # GPU_COMPUTE_CAPABILITY can be "90a", "90", or "900" - normalize to 2-digit
    # Compare against 2-digit values (90=Hopper, 80=Ampere, 70=Volta)
    if(_gpu_capability GREATER_EQUAL 90)
        set(TORCH_VARIANT cu128)
    elseif(_gpu_capability GREATER_EQUAL 80)
        set(TORCH_VARIANT cu122)
    elseif(_gpu_capability GREATER_EQUAL 70)
        set(TORCH_VARIANT cu121)
    else()
        set(TORCH_VARIANT cpu)
    endif()
    message(STATUS "Auto-detected TORCH_VARIANT=${TORCH_VARIANT} from GPU capability ${_gpu_capability}")
endif()

set(TORCH_ARCHIVE libtorch-${TORCH_VARIANT}-shared-with-deps-${TORCH_VERSION}.zip)
set(TORCH_URL https://download.pytorch.org/libtorch/${TORCH_VARIANT}/${TORCH_ARCHIVE})

find_package(Torch QUIET)

if(NOT Torch_FOUND)
    message(STATUS "libtorch (${TORCH_VERSION}, ${TORCH_VARIANT}) not found locally; downloading ${TORCH_ARCHIVE}")

    set(_libtorch_root ${CMAKE_BINARY_DIR}/third_party/libtorch)
    set(_libtorch_archive ${_libtorch_root}/${TORCH_ARCHIVE})
    set(_libtorch_unpack ${_libtorch_root}/libtorch)

    file(MAKE_DIRECTORY ${_libtorch_root})

    if(NOT EXISTS ${_libtorch_archive})
        message(STATUS "Fetching ${TORCH_URL}")
        file(DOWNLOAD ${TORCH_URL} ${_libtorch_archive} SHOW_PROGRESS)
    endif()

    if(NOT EXISTS ${_libtorch_unpack}/share/cmake/Torch/TorchConfig.cmake)
        message(STATUS "Extracting ${TORCH_ARCHIVE}")
        set(_libtorch_extract_args xzf)
        if(TORCH_ARCHIVE MATCHES "\\.zip$")
            set(_libtorch_extract_args xvf)
        endif()
        execute_process(
            COMMAND ${CMAKE_COMMAND} -E tar ${_libtorch_extract_args} ${_libtorch_archive}
            WORKING_DIRECTORY ${_libtorch_root}
            RESULT_VARIABLE _torch_extract_res
        )
        if(_torch_extract_res)
            message(FATAL_ERROR "Failed to extract ${TORCH_ARCHIVE}")
        endif()
    endif()

    set(Torch_DIR ${_libtorch_unpack}/share/cmake/Torch CACHE PATH "libtorch directory")
    list(PREPEND CMAKE_PREFIX_PATH ${_libtorch_unpack}/share/cmake/Torch)
    list(PREPEND CMAKE_PREFIX_PATH ${_libtorch_unpack})
    find_package(Torch REQUIRED)
endif()

if(DEFINED Torch_DIR AND Torch_DIR)
    message(STATUS "Using libtorch from ${Torch_DIR}")
else()
    message(STATUS "Using libtorch from system search paths")
endif()

if(DEFINED Torch_VERSION)
    set(TORCH_VERSION ${Torch_VERSION})
endif()

if(NOT DEFINED TORCH_VARIANT)
    set(TORCH_VARIANT "custom")
endif()

# Collect library sources from src/tiny_infer/
file(GLOB_RECURSE TINY_INFER_SOURCES CONFIGURE_DEPENDS
    src/*.cu 
    src/*.cpp
)

# add dependency
include(FetchContent)

FetchContent_Declare(
  fmt
  GIT_REPOSITORY https://github.com/fmtlib/fmt
  GIT_TAG        e69e5f977d458f2650bb346dadf2ad30c5320281) # 10.2.1
FetchContent_MakeAvailable(fmt)

# minja - lightweight Jinja2 template engine for HuggingFace chat templates
# (minja brings nlohmann_json as a dependency)
# Disable minja tests/examples so configure does not require extra Python deps (e.g., aiofiles)
set(MINJA_TEST_ENABLED OFF CACHE BOOL "" FORCE)
set(MINJA_EXAMPLE_ENABLED OFF CACHE BOOL "" FORCE)
set(MINJA_FUZZTEST_ENABLED OFF CACHE BOOL "" FORCE)
set(MINJA_USE_VENV OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
    minja
    GIT_REPOSITORY https://github.com/google/minja.git
    GIT_TAG main
    GIT_SHALLOW TRUE
    UPDATE_DISCONNECTED TRUE
)
FetchContent_GetProperties(minja)
if(NOT minja_POPULATED)
    FetchContent_Populate(minja)
    add_subdirectory(${minja_SOURCE_DIR} ${minja_BINARY_DIR} EXCLUDE_FROM_ALL)
endif()

# Create static library for tiny_infer
add_library(tiny_infer STATIC ${TINY_INFER_SOURCES})
target_include_directories(tiny_infer PUBLIC 
    ${CMAKE_SOURCE_DIR}/include
    ${TORCH_INCLUDE_DIRS}
    ${TOKENIZER_CPP_PATH}/include
)
target_compile_definitions(tiny_infer PUBLIC ${TORCH_DEFINITIONS} FMT_HEADER_ONLY)
target_link_libraries(tiny_infer PUBLIC ${TORCH_LIBRARIES}
CUDA::cudart CUDA::cudadevrt CUDA::cuda_driver CUDA::nvrtc CUDA::nvJitLink ${MPI_LIBRARIES} tokenizers_cpp minja stdc++ gcc_s )
set_target_properties(tiny_infer PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON)

if(USE_CUTLASS)
    target_include_directories(tiny_infer PUBLIC ${CUTLASS_INCLUDE_DIRS})
    target_compile_definitions(tiny_infer PUBLIC USE_CUTLASS)
endif()


# Set properties for object library to ensure proper compilation flags
# set_target_properties(tiny_infer_objs PROPERTIES
#     POSITION_INDEPENDENT_CODE ON
#     CXX_STANDARD 17
#     CUDA_SEPARABLE_COMPILATION ON
#     CUDA_RESOLVE_DEVICE_SYMBOLS ON
# )

# Collect test sources
file(GLOB TEST_CPP CONFIGURE_DEPENDS "test/*.cpp")
file(GLOB TEST_CU CONFIGURE_DEPENDS "test/*.cu")
file(GLOB TEST_CPP_SUBDIR CONFIGURE_DEPENDS "test/test_cpp/*.cpp")
file(GLOB TEST_CU_SUBDIR CONFIGURE_DEPENDS "test/test_cpp/*.cu")
set(TEST_SOURCES ${TEST_CPP} ${TEST_CU} ${TEST_CPP_SUBDIR} ${TEST_CU_SUBDIR})

# Create test executables
foreach(TEST_SOURCE ${TEST_SOURCES})
    get_filename_component(TEST_NAME ${TEST_SOURCE} NAME_WE)
    
    # Add executable with CUDA support
    add_executable(${TEST_NAME} ${TEST_SOURCE})

    # Force CUDA compilation for test_cpp/*.cpp files since they include CUDA headers
    if(TEST_SOURCE MATCHES "test_cpp/.*\\.cpp$")
        set_source_files_properties(${TEST_SOURCE} PROPERTIES LANGUAGE CUDA)
        set_target_properties(${TEST_NAME} PROPERTIES
            CUDA_SEPARABLE_COMPILATION ON
            CUDA_RESOLVE_DEVICE_SYMBOLS ON)
    elseif(TEST_SOURCE MATCHES "\\.cu$")
        set_target_properties(${TEST_NAME} PROPERTIES
            CUDA_SEPARABLE_COMPILATION ON
            CUDA_RESOLVE_DEVICE_SYMBOLS ON)
    endif()

    # Add include directories for test utilities
    target_include_directories(${TEST_NAME} PRIVATE
        ${CMAKE_SOURCE_DIR}/test/test_cpp
    )

    # Link CUDA libraries
    target_link_libraries(${TEST_NAME} PRIVATE
        tiny_infer
        CUDA::cudart
        CUDA::cudadevrt
        CUDA::cublas
        CUDA::cublasLt
        CUDA::nvml
        CUDA::nvtx3
        CUDA::cuda_driver
        ${NCCL_LIBRARIES}
        ${MPI_LIBRARIES}
        ${CUDNN_LIBRARIES}
        ${TORCH_LIBRARIES}
        stdc++
        
        gcc_s
        m
    )
        
    # Set CUDA properties
    # set_target_properties(${TEST_NAME} PROPERTIES
    #     CUDA_SEPARABLE_COMPILATION ON
    #     CUDA_RESOLVE_DEVICE_SYMBOLS ON
    # )
    
    # Enable CUDA language for the test file
    # set_source_files_properties(${TEST_SOURCE} PROPERTIES LANGUAGE CUDA)
endforeach()

# Add run_qwen2 executable if it exists
if(EXISTS ${CMAKE_SOURCE_DIR}/run_qwen2.cpp)
    add_executable(run_qwen2 run_qwen2.cpp)
    target_include_directories(run_qwen2 PRIVATE ${TOKENIZER_CPP_PATH}/include)
    target_link_libraries(run_qwen2 PRIVATE
        tiny_infer
        CUDA::cudart
        CUDA::cublas
        CUDA::cublasLt
        CUDA::nvml
        CUDA::cuda_driver
        ${NCCL_LIBRARIES}
        ${MPI_LIBRARIES}
        ${CUDNN_LIBRARIES}
        ${TORCH_LIBRARIES}
        tokenizers_cpp
        stdc++
        gcc_s
        
        m
    )
 
    set_source_files_properties(run_qwen2.cpp PROPERTIES LANGUAGE CUDA)
    set_target_properties(run_qwen2 PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
        CUDA_RESOLVE_DEVICE_SYMBOLS ON
    )
endif()

# Architecture is set via CMAKE_CUDA_ARCHITECTURES at top of file
# string(APPEND CMAKE_CUDA_FLAGS " -arch=sm_90a")

# Print configuration summary
message(STATUS "--------------------------------------------")
message(STATUS "Configuration Summary:")
message(STATUS "  Build type: ${CMAKE_BUILD_TYPE}")
message(STATUS "  Precision: ${PRECISION}")
message(STATUS "  CUDA Toolkit: ${CUDAToolkit_VERSION}")
message(STATUS "  CUDA Architectures: ${CMAKE_CUDA_ARCHITECTURES}")
message(STATUS "  OpenMP: ${OpenMP_CXX_FOUND}")
message(STATUS "  NCCL: ${NCCL_LIBRARY}")
message(STATUS "  MPI: ${MPI_CXX_FOUND}")
message(STATUS "  cuDNN: ${USE_CUDNN}")
message(STATUS "  libtorch version: ${TORCH_VERSION}")
message(STATUS "  libtorch variant: ${TORCH_VARIANT}")
message(STATUS "  Torch_DIR: ${Torch_DIR}")
message(STATUS "--------------------------------------------")
