cmake_minimum_required(VERSION 3.18)

# Project name and languages
project(qwen2c LANGUAGES CXX CUDA)

# Generate compile_commands.json for clangd
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Set C++ standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Output directories
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})

# Find CUDA
find_package(CUDAToolkit REQUIRED)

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

# Set CUDA architectures
if(GPU_COMPUTE_CAPABILITY)
    set(CMAKE_CUDA_ARCHITECTURES ${GPU_COMPUTE_CAPABILITY})
endif()

# Compiler flags
set(CMAKE_CXX_FLAGS_RELEASE "-Ofast -march=native")
set(CMAKE_CXX_FLAGS_DEBUG "-g -O0")

# CUDA flags
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} --threads=0 --use_fast_math -Xcompiler -fPIC")
set(CMAKE_CUDA_FLAGS_RELEASE "-O3")
set(CMAKE_CUDA_FLAGS_DEBUG "-g -G -O0")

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
include_directories(
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/qwen2c
    ${CUDAToolkit_INCLUDE_DIRS}
)

# Add CUDA include paths explicitly for IntelliSense
include_directories(SYSTEM
    ${CUDAToolkit_INCLUDE_DIRS}
    /usr/local/cuda/include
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

file(GLOB_RECURSE QWEN2C_SOURCES qwen2c/*.cu qwen2c/*.cpp)

# Qwen2c library sources
set(QWEN2C_SOURCES ${QWEN2C_SOURCES})

# Create object library for qwen2c sources
add_library(qwen2c_objs OBJECT ${QWEN2C_SOURCES})
target_include_directories(qwen2c_objs PUBLIC ${CMAKE_SOURCE_DIR}/qwen2c)

# Set properties for object library to ensure proper compilation flags
set_target_properties(qwen2c_objs PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CXX_STANDARD 17
)

# Collect test sources
file(GLOB TEST_SOURCES "test/*.cpp")

# Create test executables
foreach(TEST_SOURCE ${TEST_SOURCES})
    get_filename_component(TEST_NAME ${TEST_SOURCE} NAME_WE)
    
    # Add executable with CUDA support
    add_executable(${TEST_NAME} ${TEST_SOURCE})
    
    # Link qwen2c objects
    target_link_libraries(${TEST_NAME} PRIVATE qwen2c_objs)
    
    # Link CUDA libraries
    target_link_libraries(${TEST_NAME} PRIVATE
        CUDA::cudart
        CUDA::cublas
        CUDA::cublasLt
        CUDA::nvml
        ${NCCL_LIBRARIES}
        ${MPI_LIBRARIES}
        ${CUDNN_LIBRARIES}
    )
    
    # Add math library
    target_link_libraries(${TEST_NAME} PRIVATE m)
    
    # Set CUDA properties
    set_target_properties(${TEST_NAME} PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
        CUDA_RESOLVE_DEVICE_SYMBOLS ON
    )
    
    # Enable CUDA language for the test file
    set_source_files_properties(${TEST_SOURCE} PROPERTIES LANGUAGE CUDA)
endforeach()

# Add run_qwen2 executable if it exists
if(EXISTS ${CMAKE_SOURCE_DIR}/run_qwen2.cpp)
    add_executable(run_qwen2 run_qwen2.cpp)
    target_link_libraries(run_qwen2 PRIVATE qwen2c_objs)
    target_link_libraries(run_qwen2 PRIVATE
        CUDA::cudart
        CUDA::cublas
        CUDA::cublasLt
        CUDA::nvml
        ${NCCL_LIBRARIES}
        ${MPI_LIBRARIES}
        ${CUDNN_LIBRARIES}
        m
    )
    set_source_files_properties(run_qwen2.cpp PROPERTIES LANGUAGE CUDA)
    set_target_properties(run_qwen2 PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
        CUDA_RESOLVE_DEVICE_SYMBOLS ON
    )
endif()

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
message(STATUS "--------------------------------------------")
