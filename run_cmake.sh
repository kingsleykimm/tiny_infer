#!/bin/bash
# Script to build the project using CMake and generate compile_commands.json

set -e

source .env

# === Build tokenizers-cpp separately with compatible GCC ===
echo -e "${BLUE}=== Building tokenizers-cpp separately ===${NC}"
TOKENIZERS_DIR="${PWD}/third_party/tokenizers-cpp"

if [ ! -f "${TOKENIZERS_DIR}/build_tokenizers/libtokenizers_cpp.a" ]; then
    echo -e "${GREEN}Building tokenizers-cpp with system GCC (for Rust compatibility)...${NC}"
    
    # Save current directory
    ORIGINAL_DIR="${PWD}"
    
    # Use system GCC for Rust compatibility
    source /etc/profile.d/lmod.sh 2>/dev/null || true
    module purge
    module load gcc/11.4.0 rust cmake
    cd "${TOKENIZERS_DIR}"
    
    # Build tokenizers-cpp
    if [ -f Makefile ]; then
        make clean 2>/dev/null || true
    fi
    
    cmake -B build_tokenizers -DCMAKE_BUILD_TYPE=Release
    cmake --build build_tokenizers -j$(nproc)
    
    cd "${ORIGINAL_DIR}"
    echo -e "${GREEN}✓ tokenizers-cpp built successfully${NC}"
else
    echo -e "${GREEN}✓ tokenizers-cpp already built${NC}"
fi

# === Now load modules for main build ===
source /etc/profile.d/lmod.sh 2>/dev/null || true
module load gcc/14.2.0 
module load ninja 

# === Force CUDA 12.9 - override any module system variables ===
export CUDA_HOME=/localtmp/cuda-12.9
export CUDA_PATH=$CUDA_HOME
export CUDA_ROOT=$CUDA_HOME
export CUDACXX=$CUDA_HOME/bin/nvcc
export PATH=$CUDA_HOME/bin:$PATH

# Unset any conflicting variables from module system
unset CUDA_DIR
unset CUDAToolkit_ROOT

# Colors for output
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${BLUE}=== Building qwen2.c with CMake ===${NC}"
echo -e "${GREEN}Using CUDA: $(which nvcc)${NC}"
echo -e "${GREEN}CUDA version: $(nvcc --version | grep release)${NC}"

# Create build directory
BUILD_DIR="build_cmake"
if [ ! -d "$BUILD_DIR" ]; then
    echo -e "${GREEN}Creating build directory: $BUILD_DIR${NC}"
    mkdir -p "$BUILD_DIR"
fi

cd "$BUILD_DIR"

CMAKE_PATH=/sw/ubuntu2204/ebu082025/software/common/compiler/gcc/14.2.0/cmake/3.31.3/bin/cmake

# Enable ccache for faster rebuilds
if command -v ccache &> /dev/null; then
    echo -e "${GREEN}Using ccache for faster compilation${NC}"
    export CCACHE_BASEDIR=$PWD/..
    CCACHE_FLAGS="-DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache"
else
    echo -e "${YELLOW}ccache not found - consider installing for faster rebuilds${NC}"
    CCACHE_FLAGS=""
fi

# Configure CMake with compile_commands.json generation
echo -e "${GREEN}Configuring CMake with Ninja...${NC}"
$CMAKE_PATH .. \
    -G Ninja \
    $CCACHE_FLAGS \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES=90a \
    -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
    -DCMAKE_CUDA_COMPILER=$CUDA_HOME/bin/nvcc \
    -DCUDAToolkit_ROOT=$CUDA_HOME \
    -DCUDA_TOOLKIT_ROOT_DIR=$CUDA_HOME \
    -DCUDAToolkit_INCLUDE_DIRS=$CUDA_HOME/include \
    -DCMAKE_CUDA_COMPILER_TOOLKIT_ROOT=$CUDA_HOME \
    -DUSE_CUTLASS=ON \
    -DCUTLASS_NVCC_ARCHS=90a \
    -DGPU_COMPUTE_CAPABILITY=90a \
    -DCUTLASS_ENABLE_TOOLS=OFF \
    -DCUTLASS_ENABLE_LIBRARY=OFF \
    -DCUTLASS_ENABLE_EXAMPLES=OFF \
    -DCUTLASS_ENABLE_TESTS=OFF \
    -DCUTLASS_ENABLE_HEADERS_ONLY=ON \
    -DMPI_CXX_FOUND=FALSE \
    -DCUDA_DEBUG_SYNC=OFF \
    -DPRECISION=${PRECISION:-BF16}

# # Build
# echo -e "${GREEN}Building with Ninja...${NC}"
# # Limit to 75% of cores to avoid overloading the system
# NJOBS=$(($(nproc) * 3 / 4))
# [ $NJOBS -lt 1 ] && NJOBS=1
# ninja -j${NJOBS}

# # Copy compile_commands.json to root
# if [ -f "compile_commands.json" ]; then
#     echo -e "${GREEN}Copying compile_commands.json to project root...${NC}"
#     cp compile_commands.json ..
#     echo -e "${GREEN}✓ compile_commands.json generated successfully${NC}"
# else
#     echo -e "${YELLOW}⚠ Warning: compile_commands.json not found${NC}"
#     exit 1
# fi

echo -e "${BLUE}=== Build complete ===${NC}"
echo -e "${YELLOW}Note: Restart your IDE or clangd to pick up the new compile_commands.json${NC}"
